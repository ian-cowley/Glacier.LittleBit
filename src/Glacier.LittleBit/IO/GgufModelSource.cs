namespace Glacier.LittleBit.IO;

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;
using Glacier.LittleBit.Format;
using Glacier.Quant.Kernels;

/// <summary>
/// Standalone zero-dependency GGUF v2/v3 reader mapping tensors to canonical names
/// and dequantizing F32, F16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, and BF16 into row-major FP32.
/// </summary>
public sealed unsafe class GgufModelSource : IModelSource
{
    private enum GgufValueType : uint
    {
        Uint8 = 0,
        Int8 = 1,
        Uint16 = 2,
        Int16 = 3,
        Uint32 = 4,
        Int32 = 5,
        Float32 = 6,
        Bool = 7,
        String = 8,
        Array = 9,
        Uint64 = 10,
        Int64 = 11,
        Float64 = 12
    }

    public enum GgmlType : uint
    {
        F32 = 0,
        F16 = 1,
        Q4_0 = 2,
        Q8_0 = 8,
        Q4_K = 12,
        Q5_K = 13,
        Q6_K = 14,
        BF16 = 30
    }

    private sealed record TensorEntry(string Name, int Rows, int Cols, GgmlType Type, ulong Offset);

    private readonly MemoryMappedFile _mmf;
    private readonly MemoryMappedViewAccessor _accessor;
    private readonly byte* _basePtr;
    private readonly long _fileLength;
    private readonly ulong _dataStartOffset;
    private readonly Dictionary<string, object> _metadata = new(StringComparer.Ordinal);
    private readonly Dictionary<string, TensorEntry> _tensors = new(StringComparer.Ordinal);
    private bool _disposed;

    public GltbModelConfig Config { get; }
    public GltbTokenizerData Tokenizer { get; }

    public GgufModelSource(string filePath)
    {
        ArgumentException.ThrowIfNullOrEmpty(filePath);
        if (!File.Exists(filePath))
            throw new FileNotFoundException($"GGUF file not found: '{filePath}'.", filePath);

        var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        _fileLength = fs.Length;
        if (_fileLength < 24)
            throw new InvalidDataException($"File '{filePath}' is too small ({_fileLength} bytes) to be GGUF.");

        _mmf = MemoryMappedFile.CreateFromFile(fs, null, 0, MemoryMappedFileAccess.Read, HandleInheritability.None, leaveOpen: false);
        try
        {
            _accessor = _mmf.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            byte* pBase = null;
            _accessor.SafeMemoryMappedViewHandle.AcquirePointer(ref pBase);
            _basePtr = pBase;

            byte* ptr = _basePtr;
            byte* endPtr = _basePtr + _fileLength;

            uint magic = ReadU32(ref ptr, endPtr);
            if (magic != 0x46554747u)
                throw new InvalidDataException($"Invalid GGUF magic: 0x{magic:X8}.");

            uint version = ReadU32(ref ptr, endPtr);
            if (version != 2 && version != 3)
                throw new NotSupportedException($"Unsupported GGUF version: {version}.");

            ulong tensorCount = ReadU64(ref ptr, endPtr);
            ulong kvCount = ReadU64(ref ptr, endPtr);

            uint alignment = 32;
            for (ulong i = 0; i < kvCount; i++)
            {
                string key = ReadString(ref ptr, endPtr);
                var valType = (GgufValueType)ReadU32(ref ptr, endPtr);
                object val = ReadValue(ref ptr, endPtr, valType, 0);
                _metadata[key] = val;

                if (key == "general.alignment")
                {
                    uint a = ConvertToUInt32(val, 32);
                    if (a > 0) alignment = a;
                }
            }

            for (ulong i = 0; i < tensorCount; i++)
            {
                string rawName = ReadString(ref ptr, endPtr);
                uint nDims = ReadU32(ref ptr, endPtr);
                if (nDims == 0 || nDims > 4)
                    throw new InvalidDataException($"Tensor '{rawName}' has unsupported nDims={nDims}.");

                ulong[] dims = new ulong[nDims];
                for (uint d = 0; d < nDims; d++)
                    dims[d] = ReadU64(ref ptr, endPtr);

                var type = (GgmlType)ReadU32(ref ptr, endPtr);
                ulong offset = ReadU64(ref ptr, endPtr);

                string? canonical = MapGgufNameToCanonical(rawName);
                if (canonical is null) continue;

                // GGML stores [ne0 = cols (fastest), ne1 = rows].
                int cols = checked((int)dims[0]);
                int rows = nDims >= 2 ? checked((int)dims[1]) : 1;
                _tensors[canonical] = new TensorEntry(canonical, rows, cols, type, offset);
            }

            ulong headerBytes = (ulong)(ptr - _basePtr);
            ulong rem = headerBytes % alignment;
            _dataStartOffset = rem == 0 ? headerBytes : headerBytes + (alignment - rem);

            Config = BuildConfig(filePath);
            Tokenizer = BuildTokenizer();
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public bool HasTensor(string canonicalName)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _tensors.ContainsKey(canonicalName);
    }

    public (int Rows, int Cols) GetShape(string canonicalName)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_tensors.TryGetValue(canonicalName, out var t))
            throw new KeyNotFoundException($"Tensor '{canonicalName}' not found in GGUF.");
        return (t.Rows, t.Cols);
    }

    public float[] ReadTensorF32(string canonicalName)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_tensors.TryGetValue(canonicalName, out var t))
            throw new KeyNotFoundException($"Tensor '{canonicalName}' not found in GGUF.");

        long elemCount = checked((long)t.Rows * t.Cols);
        long rowBytes = GetRowByteSize(t.Type, t.Cols);
        ulong totalBytes = checked((ulong)t.Rows * (ulong)rowBytes);
        ulong start = _dataStartOffset + t.Offset;
        if (start > (ulong)_fileLength || totalBytes > (ulong)_fileLength - start)
            throw new InvalidDataException($"GGUF tensor '{canonicalName}' exceeds file length.");

        byte* srcBase = _basePtr + start;
        float[] dst = new float[checked((int)elemCount)];

        fixed (float* pDst = dst)
        {
            if (t.Rows >= 16 && elemCount >= 65_536L)
            {
                nint srcAddr = (nint)srcBase;
                nint dstAddr = (nint)pDst;
                GgmlType type = t.Type;
                int cols = t.Cols;
                Parallel.ForEach(Partitioner.Create(0, t.Rows), range =>
                {
                    byte* sp = (byte*)srcAddr;
                    float* dp = (float*)dstAddr;
                    for (int r = range.Item1; r < range.Item2; r++)
                        DequantizeRow(type, sp + (long)r * rowBytes, dp + (long)r * cols, cols);
                });
            }
            else
            {
                for (int r = 0; r < t.Rows; r++)
                {
                    DequantizeRow(t.Type, srcBase + (long)r * rowBytes, pDst + (long)r * t.Cols, t.Cols);
                }
            }
        }

        return dst;
    }

    private GltbModelConfig BuildConfig(string filePath)
    {
        string archStr = GetMetaString("general.architecture", "llama").ToLowerInvariant();
        GltbArchitecture arch = archStr switch
        {
            "llama" => GltbArchitecture.Llama,
            "qwen2" => GltbArchitecture.Qwen2,
            "qwen3" => GltbArchitecture.Qwen3,
            _ => throw new NotSupportedException($"Unsupported GGUF architecture '{archStr}'. Supported: llama, qwen2, qwen3.")
        };

        int hidden = (int)GetMetaUInt32($"{archStr}.embedding_length", 4096);
        int intermediate = (int)GetMetaUInt32($"{archStr}.feed_forward_length", 11008);
        int layers = (int)GetMetaUInt32($"{archStr}.block_count", 32);
        int heads = (int)GetMetaUInt32($"{archStr}.attention.head_count", 32);
        int kvHeads = (int)GetMetaUInt32($"{archStr}.attention.head_count_kv", (uint)heads);
        uint keyLen = GetMetaUInt32($"{archStr}.attention.key_length", 0);
        int headDim = keyLen > 0 ? (int)keyLen : hidden / Math.Max(1, heads);
        int maxPos = (int)GetMetaUInt32($"{archStr}.context_length", 32768);

        if (hidden <= 0)
            throw new InvalidDataException($"Invalid GGUF {archStr}.embedding_length ({hidden}): must be > 0.");
        if (intermediate <= 0)
            throw new InvalidDataException($"Invalid GGUF {archStr}.feed_forward_length ({intermediate}): must be > 0.");
        if (layers <= 0)
            throw new InvalidDataException($"Invalid GGUF {archStr}.block_count ({layers}): must be > 0.");
        if (heads <= 0)
            throw new InvalidDataException($"Invalid GGUF {archStr}.attention.head_count ({heads}): must be > 0.");
        if (kvHeads <= 0)
            throw new InvalidDataException($"Invalid GGUF {archStr}.attention.head_count_kv ({kvHeads}): must be > 0.");
        if (heads < kvHeads || (heads % kvHeads) != 0)
            throw new InvalidDataException($"Invalid GGUF GQA head ratio: {archStr}.attention.head_count ({heads}) must be a positive multiple of head_count_kv ({kvHeads}).");
        if (headDim <= 0)
            throw new InvalidDataException($"Invalid GGUF head_dim ({headDim}): must be > 0.");
        if (maxPos <= 0)
            throw new InvalidDataException($"Invalid GGUF {archStr}.context_length ({maxPos}): must be > 0.");
        float rmsEps = GetMetaFloat($"{archStr}.attention.layer_norm_rms_epsilon", 1e-6f);
        if (!float.IsFinite(rmsEps) || rmsEps <= 0.0f)
            throw new InvalidDataException($"Invalid GGUF {archStr}.attention.layer_norm_rms_epsilon: must be finite and > 0.");

        float ropeTheta = GetMetaFloat($"{archStr}.rope.freq_base", 10000.0f);
        if (!float.IsFinite(ropeTheta) || ropeTheta <= 0.0f)
            throw new InvalidDataException($"Invalid GGUF {archStr}.rope.freq_base: must be finite and > 0.");

        float freqScale = 1.0f;
        string rawScalingType = GetMetaString($"{archStr}.rope.scaling.type", "").Trim().ToLowerInvariant();
        string? ropeScalingType = string.IsNullOrEmpty(rawScalingType) ? null : rawScalingType;
        string scaleKey = $"{archStr}.rope.scaling.factor";
        float scaleFactor = GetMetaFloat(scaleKey, 1.0f);
        if (!float.IsFinite(scaleFactor) || (_metadata.ContainsKey(scaleKey) && scaleFactor <= 0.0f))
            throw new InvalidDataException($"Invalid GGUF {scaleKey}: must be finite and > 0.");
        if (scaleFactor <= 0.0f) scaleFactor = 1.0f;

        int origCtx = (int)GetMetaUInt32($"{archStr}.rope.scaling.original_context_length", 0);
        float betaFast = GetMetaFloat($"{archStr}.rope.scaling.beta_fast", 32.0f);
        if (!float.IsFinite(betaFast) || betaFast <= 0.0f)
            throw new InvalidDataException($"Invalid GGUF {archStr}.rope.scaling.beta_fast: must be finite and > 0.");

        float betaSlow = GetMetaFloat($"{archStr}.rope.scaling.beta_slow", 1.0f);
        if (!float.IsFinite(betaSlow) || betaSlow <= 0.0f)
            throw new InvalidDataException($"Invalid GGUF {archStr}.rope.scaling.beta_slow: must be finite and > 0.");

        float attnFactor = GetMetaFloat($"{archStr}.rope.scaling.attn_factor", 0.0f);
        if (!float.IsFinite(attnFactor) || attnFactor < 0.0f)
            throw new InvalidDataException($"Invalid GGUF {archStr}.rope.scaling.attn_factor: must be finite and >= 0.");

        if (string.Equals(ropeScalingType, "linear", StringComparison.OrdinalIgnoreCase))
        {
            freqScale = 1.0f / scaleFactor;
        }
        else if (string.Equals(ropeScalingType, "yarn", StringComparison.OrdinalIgnoreCase))
        {
            // YaRN applies non-uniform NTK wavelength ramping + attention mscale; never divide all frequencies linearly by factor.
            freqScale = 1.0f;
            if (origCtx <= 0)
                origCtx = maxPos;
            if (attnFactor <= 0.0f)
                attnFactor = scaleFactor > 1.0f ? (0.1f * MathF.Log(scaleFactor) + 1.0f) : 1.0f;
        }

        if (attnFactor <= 0.0f)
            attnFactor = 1.0f;

        int vocabSize = _tensors.TryGetValue(CanonicalNames.TokenEmbd, out var emb)
            ? emb.Rows
            : (_metadata.TryGetValue("tokenizer.ggml.tokens", out var tokObj) && tokObj is List<object> tokList ? tokList.Count : 32000);
        if (vocabSize <= 0)
            throw new InvalidDataException($"Invalid GGUF vocab_size ({vocabSize}): must be > 0.");

        int bos = _metadata.ContainsKey("tokenizer.ggml.bos_token_id")
            ? (int)GetMetaUInt32("tokenizer.ggml.bos_token_id", 1)
            : -1;
        int eos = _metadata.ContainsKey("tokenizer.ggml.eos_token_id")
            ? (int)GetMetaUInt32("tokenizer.ggml.eos_token_id", 2)
            : -1;

        bool hasQkvBias = HasTensor(CanonicalNames.LayerAttnQBias(0)) ||
                          HasTensor(CanonicalNames.LayerAttnKBias(0)) ||
                          HasTensor(CanonicalNames.LayerAttnVBias(0));
        bool hasQkNorm = HasTensor(CanonicalNames.LayerAttnQNorm(0)) ||
                         HasTensor(CanonicalNames.LayerAttnKNorm(0));

        return new GltbModelConfig
        {
            Architecture = arch,
            ModelName = GetMetaString("general.name", Path.GetFileNameWithoutExtension(filePath)),
            VocabSize = vocabSize,
            HiddenSize = hidden,
            IntermediateSize = intermediate,
            NumLayers = layers,
            NumAttentionHeads = heads,
            NumKeyValueHeads = kvHeads,
            HeadDim = headDim,
            MaxPositionEmbeddings = maxPos,
            RmsNormEps = rmsEps,
            RopeTheta = ropeTheta,
            RopeFreqScale = freqScale,
            RopeLayout = arch == GltbArchitecture.Llama ? GltbRopeLayout.Interleaved : GltbRopeLayout.NeoX,
            RopeScalingType = ropeScalingType,
            RopeScalingFactor = scaleFactor,
            RopeOriginalContextLength = origCtx,
            RopeYarnBetaFast = betaFast,
            RopeYarnBetaSlow = betaSlow,
            RopeYarnAttnFactor = attnFactor,
            HasQkvBias = hasQkvBias,
            HasQkNorm = hasQkNorm,
            TiedEmbeddings = !HasTensor(CanonicalNames.Output),
            BosTokenId = bos,
            EosTokenIds = eos >= 0 ? [eos] : []
        };
    }

    private GltbTokenizerData BuildTokenizer()
    {
        string[] tokens = [];
        if (_metadata.TryGetValue("tokenizer.ggml.tokens", out var tokObj) && tokObj is List<object> tokList)
        {
            tokens = new string[tokList.Count];
            for (int i = 0; i < tokList.Count; i++)
                tokens[i] = tokList[i]?.ToString() ?? string.Empty;
        }

        float[]? scores = null;
        if (_metadata.TryGetValue("tokenizer.ggml.scores", out var scObj) && scObj is List<object> scList)
        {
            scores = new float[scList.Count];
            for (int i = 0; i < scList.Count; i++)
                scores[i] = Convert.ToSingle(scList[i]);
        }

        string[]? merges = null;
        if (_metadata.TryGetValue("tokenizer.ggml.merges", out var mObj) && mObj is List<object> mList)
        {
            merges = new string[mList.Count];
            for (int i = 0; i < mList.Count; i++)
                merges[i] = mList[i]?.ToString() ?? string.Empty;
        }

        Dictionary<string, int>? addedTokens = null;
        if (_metadata.TryGetValue("tokenizer.ggml.token_type", out var ttObj) && ttObj is List<object> ttList)
        {
            addedTokens = new Dictionary<string, int>(StringComparer.Ordinal);
            int lim = Math.Min(tokens.Length, ttList.Count);
            for (int i = 0; i < lim; i++)
            {
                int ttype = Convert.ToInt32(ttList[i]);
                // Token types 3 (CONTROL) and 4 (USER_DEFINED) act as special/added tokens.
                if ((ttype == 3 || ttype == 4) && !string.IsNullOrEmpty(tokens[i]))
                    addedTokens[tokens[i]] = i;
            }
            if (addedTokens.Count == 0) addedTokens = null;
        }

        return new GltbTokenizerData
        {
            Tokens = tokens,
            Scores = scores,
            Merges = merges,
            ModelType = GetMetaString("tokenizer.ggml.model", "gpt2"),
            AddedTokens = addedTokens,
            ChatTemplate = _metadata.TryGetValue("tokenizer.chat_template", out var ct) ? ct?.ToString() : null,
            AddBosToken = GetMetaBool("tokenizer.ggml.add_bos_token", false),
            AddEosToken = GetMetaBool("tokenizer.ggml.add_eos_token", false)
        };
    }

    internal static string? MapGgufNameToCanonical(string raw)
    {
        return raw switch
        {
            "token_embd.weight" => CanonicalNames.TokenEmbd,
            "output_norm.weight" => CanonicalNames.OutputNorm,
            "output.weight" => CanonicalNames.Output,
            _ => MapGgufLayerName(raw)
        };
    }

    private static string? MapGgufLayerName(string raw)
    {
        if (!raw.StartsWith("blk.", StringComparison.Ordinal)) return null;
        int dot = raw.IndexOf('.', 4);
        if (dot <= 4) return null;
        if (!int.TryParse(raw.AsSpan(4, dot - 4), out int layer)) return null;
        string rest = raw.Substring(dot + 1);
        return rest switch
        {
            "attn_norm.weight" => CanonicalNames.LayerAttnNorm(layer),
            "attn_q.weight" => CanonicalNames.LayerAttnQ(layer),
            "attn_k.weight" => CanonicalNames.LayerAttnK(layer),
            "attn_v.weight" => CanonicalNames.LayerAttnV(layer),
            "attn_q.bias" => CanonicalNames.LayerAttnQBias(layer),
            "attn_k.bias" => CanonicalNames.LayerAttnKBias(layer),
            "attn_v.bias" => CanonicalNames.LayerAttnVBias(layer),
            "attn_q_norm.weight" => CanonicalNames.LayerAttnQNorm(layer),
            "attn_k_norm.weight" => CanonicalNames.LayerAttnKNorm(layer),
            "attn_output.weight" => CanonicalNames.LayerAttnOutput(layer),
            "ffn_norm.weight" => CanonicalNames.LayerFfnNorm(layer),
            "ffn_gate.weight" => CanonicalNames.LayerFfnGate(layer),
            "ffn_up.weight" => CanonicalNames.LayerFfnUp(layer),
            "ffn_down.weight" => CanonicalNames.LayerFfnDown(layer),
            _ => null
        };
    }

    private static long GetRowByteSize(GgmlType type, int cols)
    {
        if (cols <= 0)
            throw new InvalidDataException($"Invalid GGUF tensor column count ({cols}): must be > 0.");

        switch (type)
        {
            case GgmlType.F32:
                return (long)cols * 4;
            case GgmlType.F16 or GgmlType.BF16:
                return (long)cols * 2;
            case GgmlType.Q4_0:
                if (cols % 32 != 0)
                    throw new InvalidDataException($"GGUF Q4_0 tensor requires column count ({cols}) divisible by 32.");
                return (long)(cols / 32) * 18;
            case GgmlType.Q8_0:
                if (cols % 32 != 0)
                    throw new InvalidDataException($"GGUF Q8_0 tensor requires column count ({cols}) divisible by 32.");
                return (long)(cols / 32) * 34;
            case GgmlType.Q4_K:
                if (cols % 256 != 0)
                    throw new InvalidDataException($"GGUF Q4_K tensor requires column count ({cols}) divisible by 256.");
                return (long)(cols / 256) * 144;
            case GgmlType.Q5_K:
                if (cols % 256 != 0)
                    throw new InvalidDataException($"GGUF Q5_K tensor requires column count ({cols}) divisible by 256.");
                return (long)(cols / 256) * 176;
            case GgmlType.Q6_K:
                if (cols % 256 != 0)
                    throw new InvalidDataException($"GGUF Q6_K tensor requires column count ({cols}) divisible by 256.");
                return (long)(cols / 256) * 210;
            default:
                throw new NotSupportedException($"Unsupported GGML type {type}.");
        }
    }

    private static void DequantizeRow(GgmlType type, byte* src, float* dst, int cols)
    {
        switch (type)
        {
            case GgmlType.F32:
                Buffer.MemoryCopy(src, dst, (long)cols * 4, (long)cols * 4);
                break;

            case GgmlType.F16:
            {
                Half* h = (Half*)src;
                for (int i = 0; i < cols; i++) dst[i] = (float)h[i];
                break;
            }

            case GgmlType.BF16:
            {
                ushort* b = (ushort*)src;
                for (int i = 0; i < cols; i++) dst[i] = BitConverter.UInt32BitsToSingle((uint)b[i] << 16);
                break;
            }

            case GgmlType.Q4_0:
            {
                int nb = cols / 32;
                for (int i = 0; i < nb; i++)
                {
                    byte* blk = src + i * 18;
                    float d = (float)(*(Half*)blk);
                    byte* qs = blk + 2;
                    float* dOut = dst + i * 32;
                    for (int l = 0; l < 16; l++)
                    {
                        byte v = qs[l];
                        dOut[l] = ((v & 0x0F) - 8) * d;
                        dOut[l + 16] = ((v >> 4) - 8) * d;
                    }
                }
                break;
            }

            case GgmlType.Q8_0:
                SimdQuantizer.DequantizeRowQ8_0(
                    new ReadOnlySpan<BlockQ8_0>(src, cols / BlockQ8_0.BlockSize),
                    new Span<float>(dst, cols));
                break;

            case GgmlType.Q4_K:
                SimdQuantizer.DequantizeRowQ4_K(
                    new ReadOnlySpan<BlockQ4_K>(src, cols / BlockQ4_K.BlockSize),
                    new Span<float>(dst, cols));
                break;

            case GgmlType.Q5_K:
            {
                int nb = cols / 256;
                for (int i = 0; i < nb; i++)
                {
                    byte* blk = src + i * 176;
                    float d = (float)(*(Half*)blk);
                    float min = (float)(*(Half*)(blk + 2));
                    byte* scales = blk + 4;
                    byte* qh = blk + 16;
                    byte* ql = blk + 48;
                    float* pOut = dst + i * 256;

                    int isIdx = 0;
                    byte u1 = 1;
                    byte u2 = 2;
                    for (int j = 0; j < 256; j += 64)
                    {
                        GetScaleMinK4(isIdx + 0, scales, out byte sc0, out byte m0);
                        float d1 = d * sc0;
                        float m1 = min * m0;
                        GetScaleMinK4(isIdx + 1, scales, out byte sc1, out byte m1Val);
                        float d2 = d * sc1;
                        float m2 = min * m1Val;

                        for (int l = 0; l < 32; l++)
                        {
                            int q0 = (ql[l] & 0x0F) + ((qh[l] & u1) != 0 ? 16 : 0);
                            *pOut++ = d1 * q0 - m1;
                        }
                        for (int l = 0; l < 32; l++)
                        {
                            int q1 = (ql[l] >> 4) + ((qh[l] & u2) != 0 ? 16 : 0);
                            *pOut++ = d2 * q1 - m2;
                        }

                        ql += 32;
                        isIdx += 2;
                        u1 <<= 2;
                        u2 <<= 2;
                    }
                }
                break;
            }

            case GgmlType.Q6_K:
            {
                int nb = cols / 256;
                for (int i = 0; i < nb; i++)
                {
                    byte* blk = src + i * 210;
                    byte* ql = blk;
                    byte* qh = blk + 128;
                    sbyte* sc = (sbyte*)(blk + 192);
                    float d = (float)(*(Half*)(blk + 208));
                    float* pOut = dst + i * 256;

                    for (int n = 0; n < 256; n += 128)
                    {
                        for (int l = 0; l < 32; l++)
                        {
                            int isIdx = l / 16;
                            sbyte q1 = (sbyte)(((ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32);
                            sbyte q2 = (sbyte)(((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32);
                            sbyte q3 = (sbyte)(((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                            sbyte q4 = (sbyte)(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);

                            pOut[l + 0] = d * sc[isIdx + 0] * q1;
                            pOut[l + 32] = d * sc[isIdx + 2] * q2;
                            pOut[l + 64] = d * sc[isIdx + 4] * q3;
                            pOut[l + 96] = d * sc[isIdx + 6] * q4;
                        }
                        pOut += 128;
                        ql += 64;
                        qh += 32;
                        sc += 8;
                    }
                }
                break;
            }

            default:
                throw new NotSupportedException($"Unsupported GGML type {type}.");
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GetScaleMinK4(int j, byte* q, out byte d, out byte m)
    {
        if (j < 4)
        {
            d = (byte)(q[j] & 63);
            m = (byte)(q[j + 4] & 63);
        }
        else
        {
            d = (byte)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
            m = (byte)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
        }
    }

    private string GetMetaString(string key, string fallback) =>
        _metadata.TryGetValue(key, out var val) && val is string s ? s : fallback;

    private uint GetMetaUInt32(string key, uint fallback) =>
        _metadata.TryGetValue(key, out var val) ? ConvertToUInt32(val, fallback) : fallback;

    private float GetMetaFloat(string key, float fallback)
    {
        if (_metadata.TryGetValue(key, out var val))
        {
            if (val is float f) return f;
            if (val is double d) return (float)d;
        }
        return fallback;
    }

    private bool GetMetaBool(string key, bool fallback)
    {
        if (_metadata.TryGetValue(key, out var val))
        {
            if (val is bool b) return b;
            if (val is uint u) return u != 0;
            if (val is int i) return i != 0;
        }
        return fallback;
    }

    private static uint ConvertToUInt32(object val, uint fallback) => val switch
    {
        uint u => u,
        int i when i >= 0 => (uint)i,
        ulong ul when ul <= uint.MaxValue => (uint)ul,
        long l when l >= 0 && l <= uint.MaxValue => (uint)l,
        _ => fallback
    };

    private static void EnsureReadable(byte* ptr, byte* endPtr, ulong bytes)
    {
        if ((ulong)(endPtr - ptr) < bytes)
            throw new EndOfStreamException("Unexpected end of GGUF file.");
    }

    private static byte ReadU8(ref byte* ptr, byte* endPtr) { EnsureReadable(ptr, endPtr, 1); return *ptr++; }
    private static sbyte ReadI8(ref byte* ptr, byte* endPtr) { EnsureReadable(ptr, endPtr, 1); return (sbyte)*ptr++; }
    private static ushort ReadU16(ref byte* ptr, byte* endPtr) { EnsureReadable(ptr, endPtr, 2); ushort v = *(ushort*)ptr; ptr += 2; return v; }
    private static short ReadI16(ref byte* ptr, byte* endPtr) { EnsureReadable(ptr, endPtr, 2); short v = *(short*)ptr; ptr += 2; return v; }
    private static uint ReadU32(ref byte* ptr, byte* endPtr) { EnsureReadable(ptr, endPtr, 4); uint v = *(uint*)ptr; ptr += 4; return v; }
    private static int ReadI32(ref byte* ptr, byte* endPtr) { EnsureReadable(ptr, endPtr, 4); int v = *(int*)ptr; ptr += 4; return v; }
    private static ulong ReadU64(ref byte* ptr, byte* endPtr) { EnsureReadable(ptr, endPtr, 8); ulong v = *(ulong*)ptr; ptr += 8; return v; }
    private static long ReadI64(ref byte* ptr, byte* endPtr) { EnsureReadable(ptr, endPtr, 8); long v = *(long*)ptr; ptr += 8; return v; }
    private static float ReadF32(ref byte* ptr, byte* endPtr) { EnsureReadable(ptr, endPtr, 4); float v = *(float*)ptr; ptr += 4; return v; }
    private static double ReadF64(ref byte* ptr, byte* endPtr) { EnsureReadable(ptr, endPtr, 8); double v = *(double*)ptr; ptr += 8; return v; }

    private static string ReadString(ref byte* ptr, byte* endPtr)
    {
        ulong len = ReadU64(ref ptr, endPtr);
        if (len > 4UL * 1024 * 1024)
            throw new InvalidDataException($"GGUF string length {len} exceeds 4 MB limit.");
        EnsureReadable(ptr, endPtr, len);
        string s = Encoding.UTF8.GetString(ptr, (int)len);
        ptr += len;
        return s;
    }

    private static object ReadValue(ref byte* ptr, byte* endPtr, GgufValueType type, int depth)
    {
        if (depth > 4) throw new InvalidDataException("GGUF metadata array nesting depth exceeded.");

        return type switch
        {
            GgufValueType.Uint8 => ReadU8(ref ptr, endPtr),
            GgufValueType.Int8 => ReadI8(ref ptr, endPtr),
            GgufValueType.Uint16 => ReadU16(ref ptr, endPtr),
            GgufValueType.Int16 => ReadI16(ref ptr, endPtr),
            GgufValueType.Uint32 => ReadU32(ref ptr, endPtr),
            GgufValueType.Int32 => ReadI32(ref ptr, endPtr),
            GgufValueType.Float32 => ReadF32(ref ptr, endPtr),
            GgufValueType.Bool => ReadU8(ref ptr, endPtr) != 0,
            GgufValueType.String => ReadString(ref ptr, endPtr),
            GgufValueType.Uint64 => ReadU64(ref ptr, endPtr),
            GgufValueType.Int64 => ReadI64(ref ptr, endPtr),
            GgufValueType.Float64 => ReadF64(ref ptr, endPtr),
            GgufValueType.Array => ReadArray(ref ptr, endPtr, depth + 1),
            _ => throw new InvalidDataException($"Unsupported GGUF metadata value type: {(uint)type}.")
        };
    }

    private static List<object> ReadArray(ref byte* ptr, byte* endPtr, int depth)
    {
        var elemType = (GgufValueType)ReadU32(ref ptr, endPtr);
        ulong count = ReadU64(ref ptr, endPtr);
        if (count > 2_000_000)
            throw new InvalidDataException($"GGUF array count {count} exceeds limit.");
        var list = new List<object>((int)Math.Min(count, 65536));
        for (ulong i = 0; i < count; i++)
            list.Add(ReadValue(ref ptr, endPtr, elemType, depth));
        return list;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (_basePtr != null)
        {
            try
            {
                _accessor.SafeMemoryMappedViewHandle.ReleasePointer();
            }
            catch (Exception ex) when (ex is ObjectDisposedException or InvalidOperationException)
            {
                // View handle may already be released/disposed during teardown.
                System.Diagnostics.Debug.WriteLine($"GgufModelSource ReleasePointer ignored: {ex.Message}");
            }
        }
        _accessor.Dispose();
        _mmf.Dispose();
    }
}
