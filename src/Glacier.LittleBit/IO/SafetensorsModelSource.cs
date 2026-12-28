namespace Glacier.LittleBit.IO;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Glacier.LittleBit.Format;

/// <summary>
/// Reads HuggingFace Safetensors directories (<c>config.json</c>, <c>model.safetensors</c> or sharded
/// <c>model.safetensors.index.json</c>, and optional <c>tokenizer.json</c>), converting F32/F16/BF16 weights to row-major FP32.
/// </summary>
public sealed class SafetensorsModelSource : IModelSource
{
    private readonly record struct ShardTensorLocation(
        string FilePath,
        string Dtype,
        int Rows,
        int Cols,
        long FileDataOffset,
        long ByteLength);

    private readonly string _directory;
    private readonly Dictionary<string, ShardTensorLocation> _tensors = new(StringComparer.Ordinal);
    private bool _disposed;

    public GltbModelConfig Config { get; }
    public GltbTokenizerData Tokenizer { get; }

    public SafetensorsModelSource(string directoryPath, string? singleShardFileName = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(directoryPath);
        _directory = Path.GetFullPath(directoryPath);
        if (!Directory.Exists(_directory))
            throw new DirectoryNotFoundException($"HuggingFace model directory not found: '{_directory}'.");

        string configPath = Path.Combine(_directory, "config.json");
        if (!File.Exists(configPath))
            throw new FileNotFoundException($"Missing config.json in '{_directory}'.", configPath);

        IndexTensors(singleShardFileName);
        Config = ParseConfig(_directory, configPath, Path.Combine(_directory, "generation_config.json"), HasTensor);
        Tokenizer = ParseTokenizer(_directory, Config);
    }

    public bool HasTensor(string canonicalName)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _tensors.ContainsKey(canonicalName);
    }

    public (int Rows, int Cols) GetShape(string canonicalName)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_tensors.TryGetValue(canonicalName, out var loc))
            throw new KeyNotFoundException($"Tensor '{canonicalName}' not found in Safetensors source '{_directory}'.");
        return (loc.Rows, loc.Cols);
    }

    public unsafe float[] ReadTensorF32(string canonicalName)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_tensors.TryGetValue(canonicalName, out var loc))
            throw new KeyNotFoundException($"Tensor '{canonicalName}' not found in Safetensors source '{_directory}'.");

        int elemCount = checked(loc.Rows * loc.Cols);
        byte[] raw = new byte[checked((int)loc.ByteLength)];
        using (var fs = new FileStream(loc.FilePath, FileMode.Open, FileAccess.Read, FileShare.Read, 1024 * 1024))
        {
            fs.Seek(loc.FileDataOffset, SeekOrigin.Begin);
            int read = fs.ReadAtLeast(raw, raw.Length, throwOnEndOfStream: false);
            if (read < raw.Length)
                throw new EndOfStreamException($"Unexpected EOF reading tensor '{canonicalName}' from '{loc.FilePath}'.");
        }

        float[] output = new float[elemCount];
        string dtype = loc.Dtype.ToUpperInvariant();
        switch (dtype)
        {
            case "F32":
                MemoryMarshal.Cast<byte, float>(raw.AsSpan()).Slice(0, elemCount).CopyTo(output);
                break;

            case "F16":
            {
                var halves = MemoryMarshal.Cast<byte, Half>(raw.AsSpan());
                for (int i = 0; i < elemCount; i++)
                    output[i] = (float)halves[i];
                break;
            }

            case "BF16":
            {
                var bfloat = MemoryMarshal.Cast<byte, ushort>(raw.AsSpan());
                for (int i = 0; i < elemCount; i++)
                    output[i] = BitConverter.UInt32BitsToSingle((uint)bfloat[i] << 16);
                break;
            }

            case "F64":
            {
                var doubles = MemoryMarshal.Cast<byte, double>(raw.AsSpan());
                for (int i = 0; i < elemCount; i++)
                    output[i] = (float)doubles[i];
                break;
            }

            default:
                throw new NotSupportedException($"Unsupported Safetensors dtype '{loc.Dtype}' for tensor '{canonicalName}'.");
        }

        return output;
    }

    internal static string ResolveContainedShardPath(string baseDirectory, string relativeShardPath)
    {
        if (string.IsNullOrWhiteSpace(relativeShardPath) || relativeShardPath.IndexOf('\0') >= 0)
            throw new InvalidDataException("Safetensors shard path cannot be empty or contain null characters.");

        string normalizedRelativePath = relativeShardPath.Replace('\\', '/');
        if (Path.IsPathRooted(relativeShardPath) || Path.IsPathRooted(normalizedRelativePath) || normalizedRelativePath.StartsWith('/'))
            throw new InvalidDataException($"Safetensors shard path '{relativeShardPath}' must be relative to the model directory.");

        string rawBaseFull = Path.GetFullPath(baseDirectory);
        string canonicalBaseFull = rawBaseFull;
        if (Directory.Exists(rawBaseFull))
        {
            FileSystemInfo? baseTarget = Directory.ResolveLinkTarget(rawBaseFull, returnFinalTarget: true);
            if (baseTarget != null)
                canonicalBaseFull = Path.GetFullPath(baseTarget.FullName);
        }

        string normalizedRawBase = Path.TrimEndingDirectorySeparator(rawBaseFull) + Path.DirectorySeparatorChar;
        string normalizedCanonicalBase = Path.TrimEndingDirectorySeparator(canonicalBaseFull) + Path.DirectorySeparatorChar;
        StringComparison cmp = OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;

        string fullCandidate = Path.GetFullPath(Path.Combine(normalizedRawBase, normalizedRelativePath));
        if (!fullCandidate.StartsWith(normalizedRawBase, cmp))
            throw new InvalidDataException($"Safetensors shard path '{relativeShardPath}' escapes model directory.");

        // Guard against intermediate directory symlinks/junctions escaping the model directory.
        string? curDir = Path.GetDirectoryName(fullCandidate);
        string rawBaseTrimmed = Path.TrimEndingDirectorySeparator(rawBaseFull);
        while (!string.IsNullOrEmpty(curDir) && !string.Equals(Path.TrimEndingDirectorySeparator(curDir), rawBaseTrimmed, cmp))
        {
            if (new DirectoryInfo(curDir).LinkTarget != null)
            {
                FileSystemInfo? dirTarget = Directory.ResolveLinkTarget(curDir, returnFinalTarget: true);
                string resolvedDir = Path.TrimEndingDirectorySeparator(Path.GetFullPath(dirTarget?.FullName ?? curDir)) + Path.DirectorySeparatorChar;
                if (!resolvedDir.StartsWith(normalizedCanonicalBase, cmp) &&
                    !string.Equals(resolvedDir, normalizedCanonicalBase, cmp))
                {
                    throw new InvalidDataException($"Safetensors shard path '{relativeShardPath}' traverses a symlink outside model directory.");
                }
            }
            curDir = Path.GetDirectoryName(curDir);
        }

        // Guard against file symlinks escaping the model directory.
        if (new FileInfo(fullCandidate).LinkTarget != null)
        {
            FileSystemInfo? fileTarget = File.ResolveLinkTarget(fullCandidate, returnFinalTarget: true);
            if (fileTarget == null)
                throw new InvalidDataException($"Safetensors shard path '{relativeShardPath}' is an unresolvable symlink.");

            string resolvedTarget = Path.GetFullPath(fileTarget.FullName);
            if (!resolvedTarget.StartsWith(normalizedCanonicalBase, cmp))
                throw new InvalidDataException($"Safetensors shard path '{relativeShardPath}' resolves outside model directory.");
        }

        return fullCandidate;
    }

    private void IndexTensors(string? singleShardFileName)
    {
        var shardPaths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        if (!string.IsNullOrEmpty(singleShardFileName))
        {
            string p = ResolveContainedShardPath(_directory, singleShardFileName);
            if (!File.Exists(p))
                throw new FileNotFoundException($"Safetensors shard not found: '{p}'.", p);
            shardPaths.Add(p);
        }
        else
        {
            string indexPath = Path.Combine(_directory, "model.safetensors.index.json");
            string singlePath = Path.Combine(_directory, "model.safetensors");
            if (File.Exists(indexPath))
            {
                using var doc = JsonDocument.Parse(File.ReadAllBytes(indexPath));
                if (doc.RootElement.TryGetProperty("weight_map", out var weightMap))
                {
                    foreach (var prop in weightMap.EnumerateObject())
                    {
                        string? shardRel = prop.Value.GetString();
                        if (shardRel != null)
                            shardPaths.Add(ResolveContainedShardPath(_directory, shardRel));
                    }
                }
            }
            else if (File.Exists(singlePath))
            {
                shardPaths.Add(singlePath);
            }
            else
            {
                foreach (string f in Directory.GetFiles(_directory, "*.safetensors"))
                    shardPaths.Add(f);
            }
        }

        if (shardPaths.Count == 0)
            throw new FileNotFoundException($"No .safetensors files found in '{_directory}'.");

        foreach (string shardPath in shardPaths)
            ReadShardHeader(shardPath);
    }

    private void ReadShardHeader(string shardPath)
    {
        using var fs = new FileStream(shardPath, FileMode.Open, FileAccess.Read, FileShare.Read);
        Span<byte> lenBuf = stackalloc byte[8];
        if (fs.ReadAtLeast(lenBuf, 8, throwOnEndOfStream: false) < 8)
            throw new EndOfStreamException($"Failed to read header length from '{shardPath}'.");

        ulong headerLen = BinaryPrimitives.ReadUInt64LittleEndian(lenBuf);
        if (headerLen == 0 || headerLen > 256UL * 1024 * 1024)
            throw new InvalidDataException($"Invalid Safetensors header size ({headerLen}) in '{shardPath}'.");

        byte[] headerBytes = new byte[(int)headerLen];
        if (fs.ReadAtLeast(headerBytes, headerBytes.Length, throwOnEndOfStream: false) < headerBytes.Length)
            throw new EndOfStreamException($"Truncated Safetensors header in '{shardPath}'.");

        long fileLength = fs.Length;
        long baseDataOffset = 8L + (long)headerLen;
        using var doc = JsonDocument.Parse(headerBytes);

        foreach (var prop in doc.RootElement.EnumerateObject())
        {
            if (prop.Name == "__metadata__") continue;

            string? canonical = MapHuggingFaceKeyToCanonical(prop.Name);
            if (canonical is null) continue;

            var obj = prop.Value;
            string dtype = obj.GetProperty("dtype").GetString() ?? "F32";
            var shapeArr = obj.GetProperty("shape");
            int dimsCount = shapeArr.GetArrayLength();
            int rows;
            int cols;
            if (dimsCount == 1)
            {
                rows = 1;
                cols = shapeArr[0].GetInt32();
            }
            else if (dimsCount == 2)
            {
                rows = shapeArr[0].GetInt32();
                cols = shapeArr[1].GetInt32();
            }
            else
            {
                throw new InvalidDataException($"Tensor '{prop.Name}' has unsupported rank {dimsCount}.");
            }

            if (rows <= 0 || cols <= 0)
                throw new InvalidDataException($"Tensor '{prop.Name}' in '{shardPath}' has invalid shape {rows}x{cols}: must be > 0.");

            var offsets = obj.GetProperty("data_offsets");
            if (offsets.ValueKind != JsonValueKind.Array || offsets.GetArrayLength() != 2 ||
                !offsets[0].TryGetInt64(out long start) || !offsets[1].TryGetInt64(out long end))
            {
                throw new InvalidDataException($"Tensor '{prop.Name}' in '{shardPath}' has malformed data_offsets.");
            }

            if (start < 0 || end < start)
                throw new InvalidDataException($"Tensor '{prop.Name}' in '{shardPath}' has invalid data_offsets [{start}, {end}].");

            long byteLen = end - start;
            if (start > fileLength - baseDataOffset || byteLen > fileLength - baseDataOffset - start)
                throw new InvalidDataException($"Tensor '{prop.Name}' in '{shardPath}' data_offsets [{start}, {end}] exceed file length ({fileLength}).");

            long elemSize = dtype.ToUpperInvariant() switch
            {
                "F32" => 4L,
                "F16" or "BF16" => 2L,
                "F64" => 8L,
                _ => throw new NotSupportedException($"Unsupported Safetensors dtype '{dtype}' for tensor '{prop.Name}'.")
            };

            long elemCount = (long)rows * cols;
            if (elemCount > long.MaxValue / elemSize)
                throw new InvalidDataException($"Tensor '{prop.Name}' in '{shardPath}' element byte count overflows 64-bit bounds.");

            long expectedBytes = elemCount * elemSize;
            if (byteLen < expectedBytes)
                throw new InvalidDataException($"Tensor '{prop.Name}' in '{shardPath}' data length ({byteLen}) is smaller than expected ({expectedBytes}) for {dtype} {rows}x{cols}.");

            _tensors[canonical] = new ShardTensorLocation(
                shardPath,
                dtype,
                rows,
                cols,
                baseDataOffset + start,
                byteLen);
        }
    }

    internal static GltbModelConfig ParseConfig(string directory, string configPath, string genConfigPath, Func<string, bool> hasTensor)
    {
        ArgumentException.ThrowIfNullOrEmpty(directory);
        ArgumentException.ThrowIfNullOrEmpty(configPath);
        ArgumentNullException.ThrowIfNull(hasTensor);

        using var doc = JsonDocument.Parse(File.ReadAllBytes(configPath));
        var root = doc.RootElement;

        string modelType = GetString(root, "model_type", "llama").ToLowerInvariant();
        GltbArchitecture arch = modelType switch
        {
            "llama" => GltbArchitecture.Llama,
            "qwen2" => GltbArchitecture.Qwen2,
            "qwen3" => GltbArchitecture.Qwen3,
            _ => throw new NotSupportedException($"Unsupported model_type '{modelType}'. Supported architectures: llama, qwen2, qwen3.")
        };

        int vocabSize = GetInt(root, "vocab_size", 32000);
        int hiddenSize = GetInt(root, "hidden_size", 4096);
        int intermediateSize = GetInt(root, "intermediate_size", 11008);
        int numLayers = GetInt(root, "num_hidden_layers", 32);
        int numHeads = GetInt(root, "num_attention_heads", 32);
        int numKvHeads = GetInt(root, "num_key_value_heads", numHeads);
        int headDim = GetInt(root, "head_dim", hiddenSize / Math.Max(1, numHeads));
        int maxPos = GetInt(root, "max_position_embeddings", 32768);
        float rmsEps = GetFloat(root, "rms_norm_eps", 1e-6f);
        float ropeTheta = GetFloat(root, "rope_theta", 10000.0f);

        if (vocabSize <= 0)
            throw new InvalidDataException($"Invalid Safetensors config.json vocab_size ({vocabSize}): must be > 0.");
        if (hiddenSize <= 0)
            throw new InvalidDataException($"Invalid Safetensors config.json hidden_size ({hiddenSize}): must be > 0.");
        if (intermediateSize <= 0)
            throw new InvalidDataException($"Invalid Safetensors config.json intermediate_size ({intermediateSize}): must be > 0.");
        if (numLayers <= 0)
            throw new InvalidDataException($"Invalid Safetensors config.json num_hidden_layers ({numLayers}): must be > 0.");
        if (numHeads <= 0)
            throw new InvalidDataException($"Invalid Safetensors config.json num_attention_heads ({numHeads}): must be > 0.");
        if (numKvHeads <= 0)
            throw new InvalidDataException($"Invalid Safetensors config.json num_key_value_heads ({numKvHeads}): must be > 0.");
        if (numHeads < numKvHeads || (numHeads % numKvHeads) != 0)
            throw new InvalidDataException($"Invalid Safetensors GQA head ratio: num_attention_heads ({numHeads}) must be a positive multiple of num_key_value_heads ({numKvHeads}).");
        if (headDim <= 0)
            throw new InvalidDataException($"Invalid Safetensors config.json head_dim ({headDim}): must be > 0.");
        if (maxPos <= 0)
            throw new InvalidDataException($"Invalid Safetensors config.json max_position_embeddings ({maxPos}): must be > 0.");
        if (!float.IsFinite(rmsEps) || rmsEps <= 0.0f)
            throw new InvalidDataException($"Invalid Safetensors config.json rms_norm_eps ({rmsEps}): must be finite and > 0.");
        if (!float.IsFinite(ropeTheta) || ropeTheta <= 0.0f)
            throw new InvalidDataException($"Invalid Safetensors config.json rope_theta ({ropeTheta}): must be finite and > 0.");

        float ropeFreqScale = 1.0f;
        string? ropeScalingType = null;
        float ropeScalingFactor = 1.0f;
        int ropeOrigCtx = 0;
        float ropeBetaFast = 32.0f;
        float ropeBetaSlow = 1.0f;
        float ropeAttnFactor = 1.0f;

        if (root.TryGetProperty("rope_scaling", out var ropeScaling) && ropeScaling.ValueKind == JsonValueKind.Object)
        {
            string? rawType = GetStringOrNull(ropeScaling, "rope_type") ?? GetStringOrNull(ropeScaling, "type");
            ropeScalingType = string.IsNullOrWhiteSpace(rawType) ? null : rawType.Trim().ToLowerInvariant();
            ropeScalingFactor = GetFloat(ropeScaling, "factor", 1.0f);
            if (!float.IsFinite(ropeScalingFactor) || ropeScalingFactor <= 0.0f)
                throw new InvalidDataException($"Invalid Safetensors config.json rope_scaling.factor ({ropeScalingFactor}): must be finite and > 0.");
            ropeOrigCtx = GetInt(ropeScaling, "original_max_position_embeddings",
                GetInt(ropeScaling, "original_context_length", 0));
            ropeBetaFast = GetFloat(ropeScaling, "beta_fast", 32.0f);
            if (!float.IsFinite(ropeBetaFast) || ropeBetaFast <= 0.0f)
                throw new InvalidDataException($"Invalid Safetensors config.json rope_scaling.beta_fast ({ropeBetaFast}): must be finite and > 0.");
            ropeBetaSlow = GetFloat(ropeScaling, "beta_slow", 1.0f);
            if (!float.IsFinite(ropeBetaSlow) || ropeBetaSlow <= 0.0f)
                throw new InvalidDataException($"Invalid Safetensors config.json rope_scaling.beta_slow ({ropeBetaSlow}): must be finite and > 0.");
            float rawAttnFactor = GetFloat(ropeScaling, "attention_factor", 0.0f);
            if (!float.IsFinite(rawAttnFactor) || rawAttnFactor < 0.0f)
                throw new InvalidDataException($"Invalid Safetensors config.json rope_scaling.attention_factor ({rawAttnFactor}): must be finite and >= 0.");
            float rawMscale = GetFloat(ropeScaling, "mscale", 1.0f);
            if (!float.IsFinite(rawMscale) || rawMscale < 0.0f)
                throw new InvalidDataException($"Invalid Safetensors config.json rope_scaling.mscale ({rawMscale}): must be finite and >= 0.");

            if (string.Equals(ropeScalingType, "linear", StringComparison.OrdinalIgnoreCase))
            {
                ropeFreqScale = 1.0f / ropeScalingFactor;
                ropeAttnFactor = rawAttnFactor > 0.0f ? rawAttnFactor : 1.0f;
            }
            else if (string.Equals(ropeScalingType, "yarn", StringComparison.OrdinalIgnoreCase))
            {
                // YaRN keeps high-frequency local dims unscaled; do not divide RopeFreqScale uniformly by factor.
                ropeFreqScale = 1.0f;
                if (ropeOrigCtx <= 0)
                    ropeOrigCtx = maxPos;
                if (rawAttnFactor > 0.0f)
                {
                    ropeAttnFactor = rawAttnFactor;
                }
                else if (ropeScalingFactor > 1.0f)
                {
                    float mscale = rawMscale > 0.0f ? rawMscale : 1.0f;
                    ropeAttnFactor = 0.1f * mscale * MathF.Log(ropeScalingFactor) + 1.0f;
                }
                else
                {
                    ropeAttnFactor = 1.0f;
                }
            }
            else if (rawAttnFactor > 0.0f)
            {
                ropeAttnFactor = rawAttnFactor;
            }
        }

        bool tied = GetBool(root, "tie_word_embeddings", false) || !hasTensor(CanonicalNames.Output);
        int bosTokenId = GetInt(root, "bos_token_id", -1);
        var eosList = new List<int>(ParseIntOrArray(root, "eos_token_id"));

        if (!string.IsNullOrEmpty(genConfigPath) && File.Exists(genConfigPath))
        {
            using var genDoc = JsonDocument.Parse(File.ReadAllBytes(genConfigPath));
            if (bosTokenId < 0)
                bosTokenId = GetInt(genDoc.RootElement, "bos_token_id", -1);
            foreach (int id in ParseIntOrArray(genDoc.RootElement, "eos_token_id"))
            {
                if (!eosList.Contains(id))
                    eosList.Add(id);
            }
        }
        int[] eosTokenIds = eosList.ToArray();

        bool hasQkvBias = hasTensor(CanonicalNames.LayerAttnQBias(0)) ||
                          hasTensor(CanonicalNames.LayerAttnKBias(0)) ||
                          hasTensor(CanonicalNames.LayerAttnVBias(0));
        bool hasQkNorm = hasTensor(CanonicalNames.LayerAttnQNorm(0)) ||
                         hasTensor(CanonicalNames.LayerAttnKNorm(0));

        string modelName = Path.GetFileName(Path.GetFullPath(directory).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));

        return new GltbModelConfig
        {
            Architecture = arch,
            ModelName = modelName,
            VocabSize = vocabSize,
            HiddenSize = hiddenSize,
            IntermediateSize = intermediateSize,
            NumLayers = numLayers,
            NumAttentionHeads = numHeads,
            NumKeyValueHeads = numKvHeads,
            HeadDim = headDim,
            MaxPositionEmbeddings = maxPos,
            RmsNormEps = rmsEps,
            RopeTheta = ropeTheta,
            RopeFreqScale = ropeFreqScale,
            RopeLayout = GltbRopeLayout.NeoX, // HuggingFace Safetensors uses split-half NeoX layout across Llama/Qwen2/Qwen3.
            RopeScalingType = ropeScalingType,
            RopeScalingFactor = ropeScalingFactor,
            RopeOriginalContextLength = ropeOrigCtx,
            RopeYarnBetaFast = ropeBetaFast,
            RopeYarnBetaSlow = ropeBetaSlow,
            RopeYarnAttnFactor = ropeAttnFactor,
            HasQkvBias = hasQkvBias,
            HasQkNorm = hasQkNorm,
            TiedEmbeddings = tied,
            BosTokenId = bosTokenId,
            EosTokenIds = eosTokenIds
        };
    }

    internal static GltbTokenizerData ParseTokenizer(string directory, GltbModelConfig config)
    {
        string tokPath = Path.Combine(directory, "tokenizer.json");
        string tokCfgPath = Path.Combine(directory, "tokenizer_config.json");

        string? chatTemplate = null;
        bool addBos = config.Architecture == GltbArchitecture.Llama;
        bool addEos = false;

        if (File.Exists(tokCfgPath))
        {
            using var cfgDoc = JsonDocument.Parse(File.ReadAllBytes(tokCfgPath));
            var root = cfgDoc.RootElement;
            if (root.TryGetProperty("chat_template", out var ct) && ct.ValueKind == JsonValueKind.String)
                chatTemplate = ct.GetString();
            addBos = GetBool(root, "add_bos_token", addBos);
            addEos = GetBool(root, "add_eos_token", addEos);
        }

        if (!File.Exists(tokPath))
        {
            return new GltbTokenizerData
            {
                Tokens = [],
                ModelType = "gpt2",
                ChatTemplate = chatTemplate,
                AddBosToken = addBos,
                AddEosToken = addEos
            };
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(tokPath));
        var rootEl = doc.RootElement;

        var idToToken = new Dictionary<int, string>();
        var idToScore = new Dictionary<int, float>();
        var addedTokens = new Dictionary<string, int>(StringComparer.Ordinal);
        string[]? merges = null;
        string modelType = "gpt2";

        if (rootEl.TryGetProperty("model", out var modelEl))
        {
            if (modelEl.TryGetProperty("vocab", out var vocabEl))
            {
                if (vocabEl.ValueKind == JsonValueKind.Object)
                {
                    foreach (var entry in vocabEl.EnumerateObject())
                    {
                        if (entry.Value.TryGetInt32(out int id))
                            idToToken[id] = entry.Name;
                    }
                }
                else if (vocabEl.ValueKind == JsonValueKind.Array)
                {
                    int idx = 0;
                    foreach (var item in vocabEl.EnumerateArray())
                    {
                        if (item.ValueKind == JsonValueKind.Array && item.GetArrayLength() >= 1)
                        {
                            string tok = item[0].GetString() ?? string.Empty;
                            idToToken[idx] = tok;
                            if (item.GetArrayLength() >= 2 && item[1].TryGetSingle(out float sc))
                                idToScore[idx] = sc;
                            idx++;
                        }
                    }
                }
            }

            if (modelEl.TryGetProperty("scores", out var scoresEl) && scoresEl.ValueKind == JsonValueKind.Array)
            {
                int idx = 0;
                foreach (var item in scoresEl.EnumerateArray())
                {
                    if (item.TryGetSingle(out float sc))
                        idToScore[idx] = sc;
                    idx++;
                }
            }

            if (modelEl.TryGetProperty("merges", out var mergesEl) && mergesEl.ValueKind == JsonValueKind.Array)
            {
                var mergeList = new List<string>(mergesEl.GetArrayLength());
                foreach (var item in mergesEl.EnumerateArray())
                {
                    if (item.ValueKind == JsonValueKind.String)
                    {
                        mergeList.Add(item.GetString() ?? string.Empty);
                    }
                    else if (item.ValueKind == JsonValueKind.Array && item.GetArrayLength() == 2)
                    {
                        string a = item[0].GetString() ?? string.Empty;
                        string b = item[1].GetString() ?? string.Empty;
                        mergeList.Add($"{a} {b}");
                    }
                }
                merges = mergeList.ToArray();
            }

            string? mType = GetStringOrNull(modelEl, "type");
            if (string.Equals(mType, "Unigram", StringComparison.OrdinalIgnoreCase))
                modelType = "llama";
        }

        if (rootEl.TryGetProperty("added_tokens", out var addedEl) && addedEl.ValueKind == JsonValueKind.Array)
        {
            foreach (var item in addedEl.EnumerateArray())
            {
                if (item.TryGetProperty("id", out var idEl) && idEl.TryGetInt32(out int id) &&
                    item.TryGetProperty("content", out var contentEl) && contentEl.ValueKind == JsonValueKind.String)
                {
                    string content = contentEl.GetString() ?? string.Empty;
                    idToToken[id] = content;
                    addedTokens[content] = id;
                }
            }
        }

        int maxId = -1;
        foreach (int id in idToToken.Keys)
        {
            if (id > maxId) maxId = id;
        }
        int totalVocab = Math.Max(config.VocabSize, maxId + 1);
        string[] tokens = new string[totalVocab];
        Array.Fill(tokens, string.Empty);
        foreach (var (id, tok) in idToToken)
        {
            if ((uint)id < (uint)tokens.Length)
                tokens[id] = tok;
        }

        float[]? scores = null;
        if (idToScore.Count > 0)
        {
            scores = new float[totalVocab];
            foreach (var (id, sc) in idToScore)
            {
                if ((uint)id < (uint)scores.Length)
                    scores[id] = sc;
            }
        }

        // Detect SentencePiece metaspace vs byte-level GPT-2 BPE.
        if (rootEl.TryGetProperty("pre_tokenizer", out var preEl) &&
            preEl.ToString().Contains("Metaspace", StringComparison.OrdinalIgnoreCase))
        {
            modelType = "llama";
        }
        else if (rootEl.TryGetProperty("decoder", out var decEl) &&
                 decEl.ToString().Contains("Metaspace", StringComparison.OrdinalIgnoreCase))
        {
            modelType = "llama";
        }

        return new GltbTokenizerData
        {
            Tokens = tokens,
            Scores = scores,
            Merges = merges,
            ModelType = modelType,
            AddedTokens = addedTokens.Count > 0 ? addedTokens : null,
            ChatTemplate = chatTemplate,
            AddBosToken = addBos,
            AddEosToken = addEos
        };
    }

    internal static string? MapHuggingFaceKeyToCanonical(string hfName)
    {
        return hfName switch
        {
            "model.embed_tokens.weight" => CanonicalNames.TokenEmbd,
            "model.norm.weight" => CanonicalNames.OutputNorm,
            "lm_head.weight" => CanonicalNames.Output,
            _ => MapLayerKey(hfName)
        };
    }

    private static string? MapLayerKey(string hfName)
    {
        const string prefix = "model.layers.";
        if (!hfName.StartsWith(prefix, StringComparison.Ordinal))
            return null;

        int dotIdx = hfName.IndexOf('.', prefix.Length);
        if (dotIdx <= prefix.Length) return null;
        if (!int.TryParse(hfName.AsSpan(prefix.Length, dotIdx - prefix.Length), out int layer))
            return null;

        string rest = hfName.Substring(dotIdx + 1);
        return rest switch
        {
            "input_layernorm.weight" => CanonicalNames.LayerAttnNorm(layer),
            "self_attn.q_proj.weight" => CanonicalNames.LayerAttnQ(layer),
            "self_attn.k_proj.weight" => CanonicalNames.LayerAttnK(layer),
            "self_attn.v_proj.weight" => CanonicalNames.LayerAttnV(layer),
            "self_attn.q_proj.bias" => CanonicalNames.LayerAttnQBias(layer),
            "self_attn.k_proj.bias" => CanonicalNames.LayerAttnKBias(layer),
            "self_attn.v_proj.bias" => CanonicalNames.LayerAttnVBias(layer),
            "self_attn.q_norm.weight" => CanonicalNames.LayerAttnQNorm(layer),
            "self_attn.k_norm.weight" => CanonicalNames.LayerAttnKNorm(layer),
            "self_attn.o_proj.weight" => CanonicalNames.LayerAttnOutput(layer),
            "post_attention_layernorm.weight" => CanonicalNames.LayerFfnNorm(layer),
            "mlp.gate_proj.weight" => CanonicalNames.LayerFfnGate(layer),
            "mlp.up_proj.weight" => CanonicalNames.LayerFfnUp(layer),
            "mlp.down_proj.weight" => CanonicalNames.LayerFfnDown(layer),
            _ => null
        };
    }

    private static string GetString(JsonElement el, string prop, string fallback) =>
        el.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.String ? (v.GetString() ?? fallback) : fallback;

    private static string? GetStringOrNull(JsonElement el, string prop) =>
        el.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;

    private static int GetInt(JsonElement el, string prop, int fallback) =>
        el.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out int val) ? val : fallback;

    private static float GetFloat(JsonElement el, string prop, float fallback) =>
        el.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetSingle(out float val) ? val : fallback;

    private static bool GetBool(JsonElement el, string prop, bool fallback) =>
        el.TryGetProperty(prop, out var v) && (v.ValueKind == JsonValueKind.True || v.ValueKind == JsonValueKind.False)
            ? v.GetBoolean()
            : fallback;

    private static int[] ParseIntOrArray(JsonElement el, string prop)
    {
        if (!el.TryGetProperty(prop, out var v)) return [];
        if (v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out int single))
            return [single];
        if (v.ValueKind == JsonValueKind.Array)
        {
            var list = new List<int>(v.GetArrayLength());
            foreach (var item in v.EnumerateArray())
            {
                if (item.TryGetInt32(out int id))
                    list.Add(id);
            }
            return list.ToArray();
        }
        return [];
    }

    public void Dispose()
    {
        _disposed = true;
    }
}
