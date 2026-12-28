namespace Glacier.LittleBit.Training;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.IO;

/// <summary>
/// Streaming, Native-AOT-safe exporter producing SamsungLabs LittleBit-2 HuggingFace Safetensors checkpoints
/// (<c>model.safetensors</c> or sharded <c>model-00001-of-000NN.safetensors</c> + <c>model.safetensors.index.json</c>,
/// <c>config.json</c>, <c>littlebit_config.json</c>, <c>generation_config.json</c>, <c>tokenizer.json</c>, <c>tokenizer_config.json</c>)
/// directly convertible via <see cref="LittleBitCheckpointConverter.ConvertToGltb"/>.
/// </summary>
public sealed class SafetensorsCheckpointExporter : IDisposable
{
    private sealed record ShardTensorEntry(string Name, string Dtype, int[] Shape, long Start, long End);

    private readonly string _outputDir;
    private readonly GltbModelConfig _config;
    private readonly GltbTokenizerData _tokenizer;
    private readonly QatDistillationOptions _options;
    private readonly long _maxShardBytes;

    private readonly List<(string TempBinPath, List<ShardTensorEntry> Entries, long TotalBytes)> _shards = [];
    private FileStream? _activeTempStream;
    private string? _activeTempPath;
    private List<ShardTensorEntry>? _activeEntries;
    private long _activeBytes;
    private bool _finished;
    private bool _disposed;

    public SafetensorsCheckpointExporter(
        string outputDir,
        GltbModelConfig config,
        GltbTokenizerData tokenizer,
        QatDistillationOptions options)
    {
        ArgumentException.ThrowIfNullOrEmpty(outputDir);
        _config = config ?? throw new ArgumentNullException(nameof(config));
        _tokenizer = tokenizer ?? throw new ArgumentNullException(nameof(tokenizer));
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _outputDir = Path.GetFullPath(outputDir);
        _maxShardBytes = Math.Max(1024L, options.MaxShardBytes);

        Directory.CreateDirectory(_outputDir);
        StartNewShard();
    }

    public void WriteDenseFromSource(IModelSource source)
    {
        ArgumentNullException.ThrowIfNull(source);

        WriteDenseTensorChunked(source, CanonicalNames.TokenEmbd, "model.embed_tokens.weight");

        float[] norm = source.ReadTensorF32(CanonicalNames.OutputNorm);
        WriteTensorF32("model.norm.weight", [norm.Length], norm);

        if (!_config.TiedEmbeddings && source.HasTensor(CanonicalNames.Output))
            WriteDenseTensorChunked(source, CanonicalNames.Output, "lm_head.weight");
    }

    public void WriteTransformerBlock(TransformerAutodiffBlock block, IModelSource? source = null)
    {
        ArgumentNullException.ThrowIfNull(block);
        int l = block.LayerIndex;
        bool permuteLlamaQk = _config.Architecture == GltbArchitecture.Llama && _config.RopeLayout == GltbRopeLayout.Interleaved;

        WriteTensorF32($"model.layers.{l}.input_layernorm.weight", [block.AttnNorm.Length], block.AttnNorm);
        WriteTensorF32($"model.layers.{l}.post_attention_layernorm.weight", [block.FfnNorm.Length], block.FfnNorm);

        if (block.QNorm != null)
            WriteTensorF32($"model.layers.{l}.self_attn.q_norm.weight", [block.QNorm.Length], block.QNorm);
        if (block.KNorm != null)
            WriteTensorF32($"model.layers.{l}.self_attn.k_norm.weight", [block.KNorm.Length], block.KNorm);

        WriteProjection(l, "self_attn.q_proj", block.ProjQ, permuteLlamaQk ? _config.NumAttentionHeads : 0);
        WriteProjection(l, "self_attn.k_proj", block.ProjK, permuteLlamaQk ? _config.NumKeyValueHeads : 0);
        WriteProjection(l, "self_attn.v_proj", block.ProjV, 0);
        WriteProjection(l, "self_attn.o_proj", block.ProjO, 0);
        WriteProjection(l, "mlp.gate_proj", block.ProjGate, 0);
        WriteProjection(l, "mlp.up_proj", block.ProjUp, 0);
        WriteProjection(l, "mlp.down_proj", block.ProjDown, 0);
    }

    public void Finish()
    {
        if (_finished) return;
        _finished = true;
        CloseActiveShard();

        int shardCount = _shards.Count;
        var weightMap = new Dictionary<string, string>(StringComparer.Ordinal);
        long totalTensorDataBytes = 0;
        Span<byte> lenPrefix = stackalloc byte[8];

        for (int i = 0; i < shardCount; i++)
        {
            string shardFileName = shardCount == 1
                ? "model.safetensors"
                : $"model-{i + 1:D5}-of-{shardCount:D5}.safetensors";
            string shardPath = Path.Combine(_outputDir, shardFileName);

            var (tmpPath, entries, dataBytes) = _shards[i];
            totalTensorDataBytes += dataBytes;

            foreach (var e in entries)
                weightMap[e.Name] = shardFileName;

            byte[] headerBytes = BuildSafetensorsHeaderJson(entries);
            BinaryPrimitives.WriteUInt64LittleEndian(lenPrefix, (ulong)headerBytes.Length);

            using (var outFs = new FileStream(shardPath, FileMode.Create, FileAccess.Write, FileShare.None, 4 * 1024 * 1024))
            {
                outFs.Write(lenPrefix);
                outFs.Write(headerBytes);
                using var tmpFs = new FileStream(tmpPath, FileMode.Open, FileAccess.Read, FileShare.Read, 4 * 1024 * 1024);
                tmpFs.CopyTo(outFs);
            }

            File.Delete(tmpPath);
        }

        if (shardCount > 1)
            WriteIndexJson(totalTensorDataBytes, weightMap);

        WriteConfigJson();
        WriteLittleBitConfigJson();
        WriteGenerationConfigJson();
        WriteTokenizerFiles();
    }

    private void WriteDenseTensorChunked(IModelSource source, string canonicalName, string hfName)
    {
        var (rows, cols) = source.GetShape(canonicalName);
        float[] f32 = source.ReadTensorF32(canonicalName);

        if (_options.ExportDenseHint == GltbTensorKind.F32)
        {
            WriteTensorF32(hfName, [rows, cols], f32);
            return;
        }

        long byteCount = checked((long)rows * cols * 2L);
        EnsureShardCapacity(byteCount);

        const int ChunkRows = 4096;
        Half[] halfBuf = new Half[checked(Math.Min(ChunkRows, rows) * cols)];
        long start = _activeBytes;

        for (int r = 0; r < rows; r += ChunkRows)
        {
            int curRows = Math.Min(ChunkRows, rows - r);
            int elems = curRows * cols;
            int srcOff = r * cols;
            for (int i = 0; i < elems; i++)
                halfBuf[i] = (Half)Math.Clamp(f32[srcOff + i], -65504.0f, 65504.0f);

            WriteBytesToActiveShard(MemoryMarshal.AsBytes(halfBuf.AsSpan(0, elems)));
        }

        long end = _activeBytes;
        _activeEntries!.Add(new ShardTensorEntry(hfName, "F16", [rows, cols], start, end));
    }

    private void WriteProjection(int layer, string hfProj, LittleBit2LatentLinear proj, int permuteHeadsToNeoX)
    {
        string prefix = $"model.layers.{layer}.{hfProj}.";

        if (proj.Bias != null)
        {
            float[] bias = permuteHeadsToNeoX > 0
                ? PermuteVectorInterleavedToNeoX(proj.Bias, permuteHeadsToNeoX, _config.HeadDim)
                : proj.Bias;
            WriteTensorF32(prefix + "bias", [bias.Length], bias);
        }

        for (int p = 0; p < proj.Paths.Count; p++)
        {
            string suf = p == 0 ? string.Empty : "_R";
            var (uBits, vBits, h, g, ell) = proj.ExportRawPath(p);
            int rows = proj.Rows;
            int cols = proj.Cols;
            int rank = proj.Paths[p].Rank;

            if (permuteHeadsToNeoX > 0)
            {
                uBits = PermuteRowsInterleavedToNeoX(uBits, rows, (rank + 63) >> 6, permuteHeadsToNeoX, _config.HeadDim);
                h = PermuteVectorInterleavedToNeoX(h, permuteHeadsToNeoX, _config.HeadDim);
            }

            int[] uPacked = PackSamsungBits(uBits, rows, rank, out int uWords32);
            int[] vPacked = PackSamsungBits(vBits, rank, cols, out int vWords32);

            WriteTensorI32(prefix + $"U{suf}_packed", [rows, uWords32], uPacked);
            WriteTensorI32(prefix + $"V{suf}_packed", [rank, vWords32], vPacked);
            WriteTensorI64(prefix + $"U{suf}_shape", [2], [rows, rank]);
            WriteTensorI64(prefix + $"V{suf}_shape", [2], [rank, cols]);

            float[] u1 = h;
            float[] u2 = new float[rank];
            float[] v1 = new float[rank];
            float[] v2 = g;
            for (int k = 0; k < rank; k++)
            {
                float e = ell[k];
                float mag = MathF.Sqrt(MathF.Abs(e));
                u2[k] = mag;
                v1[k] = e >= 0.0f ? mag : -mag;
            }

            WriteTensorF32(prefix + $"u1{suf}", [1, rows], u1);
            WriteTensorF32(prefix + $"u2{suf}", [1, rank], u2);
            WriteTensorF32(prefix + $"v1{suf}", [1, rank], v1);
            WriteTensorF32(prefix + $"v2{suf}", [1, cols], v2);
        }
    }

    private static int[] PackSamsungBits(ulong[] ltb2Bits, int rows, int width, out int words32)
    {
        int stride64 = (width + 63) >> 6;
        words32 = (width + 31) >> 5;
        int[] packed = new int[checked(rows * words32)];

        // LittleBitCheckpointConverter inverts uint32 words via (~word) to map (+1->0, -1->1) -> (+1->1, -1->0).
        for (int r = 0; r < rows; r++)
        {
            int srcOff = r * stride64;
            int dstOff = r * words32;
            for (int w32 = 0; w32 < words32; w32++)
            {
                int w64 = w32 >> 1;
                ulong word64 = ltb2Bits[srcOff + w64];
                uint srcU32 = (w32 & 1) == 0 ? (uint)(word64 & 0xFFFF_FFFFUL) : (uint)(word64 >> 32);
                packed[dstOff + w32] = unchecked((int)~srcU32);
            }
        }
        return packed;
    }

    private static float[] PermuteVectorInterleavedToNeoX(float[] src, int nHeads, int headDim)
    {
        if (nHeads * headDim != src.Length) return src;
        float[] dst = new float[src.Length];
        int half = headDim / 2;
        for (int h = 0; h < nHeads; h++)
        {
            int off = h * headDim;
            for (int i = 0; i < half; i++)
            {
                dst[off + i] = src[off + 2 * i];
                dst[off + half + i] = src[off + 2 * i + 1];
            }
        }
        return dst;
    }

    private static ulong[] PermuteRowsInterleavedToNeoX(ulong[] src, int rows, int stride64, int nHeads, int headDim)
    {
        if (nHeads * headDim != rows) return src;
        ulong[] dst = new ulong[src.Length];
        int half = headDim / 2;
        for (int h = 0; h < nHeads; h++)
        {
            int rowBase = h * headDim;
            for (int i = 0; i < half; i++)
            {
                Array.Copy(src, (rowBase + 2 * i) * stride64, dst, (rowBase + i) * stride64, stride64);
                Array.Copy(src, (rowBase + 2 * i + 1) * stride64, dst, (rowBase + half + i) * stride64, stride64);
            }
        }
        return dst;
    }

    private void WriteTensorF32(string name, int[] shape, ReadOnlySpan<float> values)
    {
        ReadOnlySpan<byte> bytes = MemoryMarshal.AsBytes(values);
        EnsureShardCapacity(bytes.Length);
        long start = _activeBytes;
        WriteBytesToActiveShard(bytes);
        _activeEntries!.Add(new ShardTensorEntry(name, "F32", shape, start, _activeBytes));
    }

    private void WriteTensorI32(string name, int[] shape, ReadOnlySpan<int> values)
    {
        ReadOnlySpan<byte> bytes = MemoryMarshal.AsBytes(values);
        EnsureShardCapacity(bytes.Length);
        long start = _activeBytes;
        WriteBytesToActiveShard(bytes);
        _activeEntries!.Add(new ShardTensorEntry(name, "I32", shape, start, _activeBytes));
    }

    private void WriteTensorI64(string name, int[] shape, ReadOnlySpan<long> values)
    {
        ReadOnlySpan<byte> bytes = MemoryMarshal.AsBytes(values);
        EnsureShardCapacity(bytes.Length);
        long start = _activeBytes;
        WriteBytesToActiveShard(bytes);
        _activeEntries!.Add(new ShardTensorEntry(name, "I64", shape, start, _activeBytes));
    }

    private void EnsureShardCapacity(long nextTensorBytes)
    {
        if (_activeBytes > 0 && _activeBytes + nextTensorBytes > _maxShardBytes)
        {
            CloseActiveShard();
            StartNewShard();
        }
    }

    private void StartNewShard()
    {
        string tmpPath = Path.Combine(_outputDir, $".shard_{_shards.Count:D5}.bin.tmp");
        _activeTempPath = tmpPath;
        _activeTempStream = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, 4 * 1024 * 1024);
        _activeEntries = [];
        _activeBytes = 0;
    }

    private void CloseActiveShard()
    {
        if (_activeTempStream == null || _activeTempPath == null || _activeEntries == null)
            return;

        _activeTempStream.Flush();
        _activeTempStream.Dispose();
        _shards.Add((_activeTempPath, _activeEntries, _activeBytes));
        _activeTempStream = null;
        _activeTempPath = null;
        _activeEntries = null;
        _activeBytes = 0;
    }

    private void WriteBytesToActiveShard(ReadOnlySpan<byte> bytes)
    {
        _activeTempStream!.Write(bytes);
        _activeBytes += bytes.Length;
    }

    private static byte[] BuildSafetensorsHeaderJson(List<ShardTensorEntry> entries)
    {
        using var ms = new MemoryStream();
        using (var w = new Utf8JsonWriter(ms))
        {
            w.WriteStartObject();
            w.WriteStartObject("__metadata__");
            w.WriteString("format", "pt");
            w.WriteEndObject();

            foreach (var e in entries)
            {
                w.WriteStartObject(e.Name);
                w.WriteString("dtype", e.Dtype);
                w.WriteStartArray("shape");
                for (int i = 0; i < e.Shape.Length; i++)
                    w.WriteNumberValue(e.Shape[i]);
                w.WriteEndArray();
                w.WriteStartArray("data_offsets");
                w.WriteNumberValue(e.Start);
                w.WriteNumberValue(e.End);
                w.WriteEndArray();
                w.WriteEndObject();
            }

            w.WriteEndObject();
        }
        return ms.ToArray();
    }

    private void WriteIndexJson(long totalSize, Dictionary<string, string> weightMap)
    {
        using var fs = new FileStream(Path.Combine(_outputDir, "model.safetensors.index.json"), FileMode.Create, FileAccess.Write);
        using var w = new Utf8JsonWriter(fs, new JsonWriterOptions { Indented = true });
        w.WriteStartObject();
        w.WriteStartObject("metadata");
        w.WriteNumber("total_size", totalSize);
        w.WriteEndObject();
        w.WriteStartObject("weight_map");
        foreach (var (k, v) in weightMap)
            w.WriteString(k, v);
        w.WriteEndObject();
        w.WriteEndObject();
    }

    private void WriteConfigJson()
    {
        string modelType = _config.Architecture switch
        {
            GltbArchitecture.Llama => "llama",
            GltbArchitecture.Qwen2 => "qwen2",
            GltbArchitecture.Qwen3 => "qwen3",
            _ => "llama"
        };

        using var fs = new FileStream(Path.Combine(_outputDir, "config.json"), FileMode.Create, FileAccess.Write);
        using var w = new Utf8JsonWriter(fs, new JsonWriterOptions { Indented = true });
        w.WriteStartObject();
        w.WriteString("model_type", modelType);
        w.WriteNumber("vocab_size", _config.VocabSize);
        w.WriteNumber("hidden_size", _config.HiddenSize);
        w.WriteNumber("intermediate_size", _config.IntermediateSize);
        w.WriteNumber("num_hidden_layers", _config.NumLayers);
        w.WriteNumber("num_attention_heads", _config.NumAttentionHeads);
        w.WriteNumber("num_key_value_heads", _config.NumKeyValueHeads);
        w.WriteNumber("head_dim", _config.HeadDim);
        w.WriteNumber("max_position_embeddings", _config.MaxPositionEmbeddings);
        w.WriteNumber("rms_norm_eps", _config.RmsNormEps);
        w.WriteNumber("rope_theta", _config.RopeTheta);
        w.WriteBoolean("tie_word_embeddings", _config.TiedEmbeddings);
        if (_config.BosTokenId >= 0) w.WriteNumber("bos_token_id", _config.BosTokenId);
        if (_config.EosTokenIds.Length == 1)
            w.WriteNumber("eos_token_id", _config.EosTokenIds[0]);
        else if (_config.EosTokenIds.Length > 1)
        {
            w.WriteStartArray("eos_token_id");
            foreach (int id in _config.EosTokenIds) w.WriteNumberValue(id);
            w.WriteEndArray();
        }
        if (!string.IsNullOrEmpty(_config.RopeScalingType))
        {
            w.WriteStartObject("rope_scaling");
            w.WriteString("rope_type", _config.RopeScalingType);
            w.WriteNumber("factor", _config.RopeScalingFactor);
            if (_config.RopeOriginalContextLength > 0)
                w.WriteNumber("original_max_position_embeddings", _config.RopeOriginalContextLength);
            w.WriteNumber("beta_fast", _config.RopeYarnBetaFast);
            w.WriteNumber("beta_slow", _config.RopeYarnBetaSlow);
            w.WriteNumber("attention_factor", _config.RopeYarnAttnFactor);
            w.WriteEndObject();
        }
        w.WriteNumber("eff_bit", _options.TargetBpw);
        w.WriteEndObject();
    }

    private void WriteLittleBitConfigJson()
    {
        using var fs = new FileStream(Path.Combine(_outputDir, "littlebit_config.json"), FileMode.Create, FileAccess.Write);
        using var w = new Utf8JsonWriter(fs, new JsonWriterOptions { Indented = true });
        w.WriteStartObject();
        w.WriteString("quant_func", "SmoothSign");
        w.WriteNumber("eff_bit", _options.TargetBpw);
        w.WriteNumber("split_dim", 1024);
        w.WriteBoolean("residual", _options.UseResidualCompensation);
        w.WriteNumber("kv_factor", 1.0);
        w.WriteNumber("min_split_dim", 8);
        w.WriteString("quant_mod", "LittleBitLinear");
        w.WriteBoolean("use_itq", true);
        w.WriteNumber("itq_n_iter", _options.InitEncoderOptions?.JointItqIterations ?? 30);
        w.WriteBoolean("qat_distilled", true);
        w.WriteEndObject();
    }

    private void WriteGenerationConfigJson()
    {
        using var fs = new FileStream(Path.Combine(_outputDir, "generation_config.json"), FileMode.Create, FileAccess.Write);
        using var w = new Utf8JsonWriter(fs, new JsonWriterOptions { Indented = true });
        w.WriteStartObject();
        if (_config.BosTokenId >= 0) w.WriteNumber("bos_token_id", _config.BosTokenId);
        if (_config.EosTokenIds.Length == 1)
            w.WriteNumber("eos_token_id", _config.EosTokenIds[0]);
        else if (_config.EosTokenIds.Length > 1)
        {
            w.WriteStartArray("eos_token_id");
            foreach (int id in _config.EosTokenIds) w.WriteNumberValue(id);
            w.WriteEndArray();
        }
        w.WriteEndObject();
    }

    private void WriteTokenizerFiles()
    {
        using (var fs = new FileStream(Path.Combine(_outputDir, "tokenizer_config.json"), FileMode.Create, FileAccess.Write))
        using (var w = new Utf8JsonWriter(fs, new JsonWriterOptions { Indented = true }))
        {
            w.WriteStartObject();
            if (!string.IsNullOrEmpty(_tokenizer.ChatTemplate))
                w.WriteString("chat_template", _tokenizer.ChatTemplate);
            w.WriteBoolean("add_bos_token", _tokenizer.AddBosToken);
            w.WriteBoolean("add_eos_token", _tokenizer.AddEosToken);
            w.WriteEndObject();
        }

        using (var fs = new FileStream(Path.Combine(_outputDir, "tokenizer.json"), FileMode.Create, FileAccess.Write))
        using (var w = new Utf8JsonWriter(fs))
        {
            w.WriteStartObject();
            w.WriteString("version", "1.0");

            if (_tokenizer.AddedTokens != null && _tokenizer.AddedTokens.Count > 0)
            {
                w.WriteStartArray("added_tokens");
                foreach (var (tok, id) in _tokenizer.AddedTokens)
                {
                    w.WriteStartObject();
                    w.WriteNumber("id", id);
                    w.WriteString("content", tok);
                    w.WriteBoolean("special", true);
                    w.WriteEndObject();
                }
                w.WriteEndArray();
            }

            if (string.Equals(_tokenizer.ModelType, "llama", StringComparison.OrdinalIgnoreCase) &&
                (_tokenizer.Merges == null || _tokenizer.Merges.Length == 0))
            {
                w.WriteStartObject("pre_tokenizer");
                w.WriteString("type", "Metaspace");
                w.WriteEndObject();
            }

            w.WriteStartObject("model");
            bool isUnigram = string.Equals(_tokenizer.ModelType, "llama", StringComparison.OrdinalIgnoreCase) &&
                             (_tokenizer.Merges == null || _tokenizer.Merges.Length == 0);
            w.WriteString("type", isUnigram ? "Unigram" : "BPE");

            w.WriteStartObject("vocab");
            var seenTokens = new HashSet<string>(StringComparer.Ordinal);
            for (int id = 0; id < _tokenizer.Tokens.Length; id++)
            {
                string tok = _tokenizer.Tokens[id] ?? string.Empty;
                if (tok.Length == 0 || !seenTokens.Add(tok)) continue;
                w.WriteNumber(tok, id);
            }
            w.WriteEndObject();

            if (_tokenizer.Scores != null && _tokenizer.Scores.Length > 0)
            {
                w.WriteStartArray("scores");
                for (int i = 0; i < _tokenizer.Scores.Length; i++)
                    w.WriteNumberValue(_tokenizer.Scores[i]);
                w.WriteEndArray();
            }

            if (_tokenizer.Merges != null)
            {
                w.WriteStartArray("merges");
                for (int i = 0; i < _tokenizer.Merges.Length; i++)
                    w.WriteStringValue(_tokenizer.Merges[i]);
                w.WriteEndArray();
            }

            w.WriteEndObject();
            w.WriteEndObject();
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try
        {
            _activeTempStream?.Dispose();
        }
        catch (Exception ex) when (ex is IOException or ObjectDisposedException)
        {
            System.Diagnostics.Debug.WriteLine($"SafetensorsCheckpointExporter stream dispose ignored: {ex.Message}");
        }
        if (_activeTempPath != null && File.Exists(_activeTempPath))
        {
            try
            {
                File.Delete(_activeTempPath);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                System.Diagnostics.Debug.WriteLine($"SafetensorsCheckpointExporter temp shard delete ignored: {ex.Message}");
            }
        }
        foreach (var (tmpPath, _, _) in _shards)
        {
            if (File.Exists(tmpPath))
            {
                try
                {
                    File.Delete(tmpPath);
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    System.Diagnostics.Debug.WriteLine($"SafetensorsCheckpointExporter shard delete ignored: {ex.Message}");
                }
            }
        }
    }
}
