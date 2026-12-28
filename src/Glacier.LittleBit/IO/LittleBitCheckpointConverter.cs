namespace Glacier.LittleBit.IO;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;
using Glacier.LittleBit.Format;
using Glacier.Quant.Kernels;

/// <summary>
/// Converts pre-trained / QAT-distilled SamsungLabs LittleBit-2 HuggingFace Safetensors checkpoints
/// (<c>U_packed</c>, <c>V_packed</c>, <c>u1/u2/v1/v2</c>, plus optional <c>_R</c> residual path)
/// losslessly into standalone <c>.gltb</c> containers without re-running SVD/ITQ.
/// </summary>
public static class LittleBitCheckpointConverter
{
    private const string SentinelLayer0QPacked = "model.layers.0.self_attn.q_proj.U_packed";

    private sealed record RawTensorLocation(
        string FilePath,
        string Dtype,
        int[] Shape,
        long FileDataOffset,
        long ByteLength);

    /// <summary>
    /// Detects whether <paramref name="path"/> is a SamsungLabs LittleBit-2 safetensors checkpoint directory.
    /// </summary>
    public static bool IsLittleBitCheckpoint(string path)
    {
        if (string.IsNullOrEmpty(path) || !Directory.Exists(path))
            return false;

        string dir = Path.GetFullPath(path);
        string configPath = Path.Combine(dir, "config.json");
        if (!File.Exists(configPath))
            return false;

        if (File.Exists(Path.Combine(dir, "littlebit_config.json")))
            return true;

        try
        {
            foreach (string shardPath in DiscoverShardPaths(dir))
            {
                if (HeaderContainsKey(shardPath, SentinelLayer0QPacked))
                    return true;
            }
        }
        catch (Exception ex) when (ex is IOException or JsonException or InvalidDataException)
        {
            return false;
        }

        return false;
    }

    /// <summary>
    /// Converts a SamsungLabs LittleBit-2 safetensors checkpoint directory into a standalone <c>.gltb</c> file.
    /// </summary>
    public static GltbModelConfig ConvertToGltb(
        string checkpointDir,
        string outputGltbPath,
        GltbTensorKind embedQuantKind = GltbTensorKind.Q8_0Aligned,
        GltbTensorKind lmHeadQuantKind = GltbTensorKind.Q8_0Aligned,
        Action<string, int, int, int, int, double>? onTensorConverted = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(checkpointDir);
        ArgumentException.ThrowIfNullOrEmpty(outputGltbPath);

        string dir = Path.GetFullPath(checkpointDir);
        if (!Directory.Exists(dir))
            throw new DirectoryNotFoundException($"Checkpoint directory not found: '{dir}'.");

        string configPath = Path.Combine(dir, "config.json");
        if (!File.Exists(configPath))
            throw new FileNotFoundException($"Missing config.json in '{dir}'.", configPath);

        var rawTensors = IndexAllRawTensors(dir);
        if (!rawTensors.ContainsKey(SentinelLayer0QPacked))
            throw new InvalidDataException($"Directory '{dir}' does not appear to be a SamsungLabs LittleBit-2 checkpoint (missing '{SentinelLayer0QPacked}').");

        bool HasCanonical(string canonicalName)
        {
            string? hfKey = MapCanonicalToRawPresenceKey(canonicalName);
            return hfKey != null && rawTensors.ContainsKey(hfKey);
        }

        var cfg = SafetensorsModelSource.ParseConfig(dir, configPath, Path.Combine(dir, "generation_config.json"), HasCanonical);
        var tokenizer = SafetensorsModelSource.ParseTokenizer(dir, cfg);
        double targetBpw = ReadOptionalEffBit(dir, configPath);

        string? outDir = Path.GetDirectoryName(Path.GetFullPath(outputGltbPath));
        if (!string.IsNullOrEmpty(outDir))
            Directory.CreateDirectory(outDir);

        long totalBodyModelBits = 0;
        long totalBodyElements = 0;

        using var writer = new GltbWriter(outputGltbPath);

        // 1. Token embeddings (streamed in chunks to avoid allocating full FP32 vocab matrix)
        WriteStreamedDenseTensor(rawTensors, writer, "model.embed_tokens.weight", CanonicalNames.TokenEmbd, embedQuantKind);

        // 2. Output norm
        CopyFloatTensor(rawTensors, writer, "model.norm.weight", CanonicalNames.OutputNorm, required: true);

        // 3. Output / lm_head (unless tied)
        if (!cfg.TiedEmbeddings && rawTensors.TryGetValue("lm_head.weight", out _))
            WriteStreamedDenseTensor(rawTensors, writer, "lm_head.weight", CanonicalNames.Output, lmHeadQuantKind);

        // 4. Transformer layers
        (string HfProj, Func<int, string> CanonicalName)[] projections =
        [
            ("self_attn.q_proj", CanonicalNames.LayerAttnQ),
            ("self_attn.k_proj", CanonicalNames.LayerAttnK),
            ("self_attn.v_proj", CanonicalNames.LayerAttnV),
            ("self_attn.o_proj", CanonicalNames.LayerAttnOutput),
            ("mlp.gate_proj", CanonicalNames.LayerFfnGate),
            ("mlp.up_proj", CanonicalNames.LayerFfnUp),
            ("mlp.down_proj", CanonicalNames.LayerFfnDown)
        ];

        for (int l = 0; l < cfg.NumLayers; l++)
        {
            CopyFloatTensor(rawTensors, writer, $"model.layers.{l}.input_layernorm.weight", CanonicalNames.LayerAttnNorm(l), required: true);
            CopyFloatTensor(rawTensors, writer, $"model.layers.{l}.post_attention_layernorm.weight", CanonicalNames.LayerFfnNorm(l), required: true);
            CopyFloatTensor(rawTensors, writer, $"model.layers.{l}.self_attn.q_proj.bias", CanonicalNames.LayerAttnQBias(l), required: false);
            CopyFloatTensor(rawTensors, writer, $"model.layers.{l}.self_attn.k_proj.bias", CanonicalNames.LayerAttnKBias(l), required: false);
            CopyFloatTensor(rawTensors, writer, $"model.layers.{l}.self_attn.v_proj.bias", CanonicalNames.LayerAttnVBias(l), required: false);
            CopyFloatTensor(rawTensors, writer, $"model.layers.{l}.self_attn.q_norm.weight", CanonicalNames.LayerAttnQNorm(l), required: false);
            CopyFloatTensor(rawTensors, writer, $"model.layers.{l}.self_attn.k_norm.weight", CanonicalNames.LayerAttnKNorm(l), required: false);

            foreach (var (hfProj, canonicalFn) in projections)
            {
                string canonical = canonicalFn(l);
                string prefix = $"model.layers.{l}.{hfProj}.";

                LittleBit2Path primary = ReadLittleBitPath(rawTensors, prefix, isResidual: false);
                LittleBit2Path? residual = rawTensors.ContainsKey(prefix + "U_R_packed")
                    ? ReadLittleBitPath(rawTensors, prefix, isResidual: true)
                    : null;

                var tensor = new LittleBit2Tensor(primary.Rows, primary.Cols, primary, residual);
                writer.WriteLittleBit2Tensor(canonical, tensor);

                totalBodyModelBits += tensor.Primary.TotalModelBits + (tensor.Residual?.TotalModelBits ?? 0L);
                totalBodyElements += (long)tensor.Rows * tensor.Cols;

                onTensorConverted?.Invoke(
                    canonical,
                    tensor.Rows,
                    tensor.Cols,
                    tensor.Primary.Rank,
                    tensor.Residual?.Rank ?? 0,
                    tensor.EffectiveBitsPerWeight);
            }
        }

        double actualBodyBpw = totalBodyElements > 0 ? (double)totalBodyModelBits / totalBodyElements : 0.0;
        var finalConfig = cfg with
        {
            TargetBpw = targetBpw > 0.0 ? targetBpw : actualBodyBpw,
            ActualBodyBpw = actualBodyBpw,
            EmbedQuantKind = embedQuantKind,
            LmHeadQuantKind = cfg.TiedEmbeddings ? embedQuantKind : lmHeadQuantKind
        };

        writer.Finish(finalConfig, tokenizer);
        return finalConfig;
    }

    private static LittleBit2Path ReadLittleBitPath(
        Dictionary<string, RawTensorLocation> rawTensors,
        string prefix,
        bool isResidual)
    {
        string suf = isResidual ? "_R" : string.Empty;
        string uPackKey = prefix + "U" + suf + "_packed";
        string vPackKey = prefix + "V" + suf + "_packed";
        string uShapeKey = prefix + "U" + suf + "_shape";
        string vShapeKey = prefix + "V" + suf + "_shape";

        if (!rawTensors.TryGetValue(uPackKey, out var uLoc))
            throw new KeyNotFoundException($"Missing packed tensor '{uPackKey}'.");
        if (!rawTensors.TryGetValue(vPackKey, out var vLoc))
            throw new KeyNotFoundException($"Missing packed tensor '{vPackKey}'.");

        if (uLoc.Shape.Length != 2 || vLoc.Shape.Length != 2)
            throw new InvalidDataException($"Packed tensors '{uPackKey}'/'{vPackKey}' must be 2D.");

        int rows = uLoc.Shape[0];
        int uWords32 = uLoc.Shape[1];
        int rank = vLoc.Shape[0];
        int vWords32 = vLoc.Shape[1];

        if (rawTensors.TryGetValue(uShapeKey, out var uShapeLoc))
        {
            long[] uDims = ReadInt64Array(uShapeLoc);
            if (uDims.Length != 2 || uDims[0] != rows || uDims[1] != rank)
                throw new InvalidDataException($"Shape mismatch on '{uShapeKey}': [{string.Join(',', uDims)}] vs U_packed/V_packed ({rows}, {rank}).");
        }

        int cols;
        if (rawTensors.TryGetValue(vShapeKey, out var vShapeLoc))
        {
            long[] vDims = ReadInt64Array(vShapeLoc);
            if (vDims.Length != 2 || vDims[0] != rank)
                throw new InvalidDataException($"Shape mismatch on '{vShapeKey}': [{string.Join(',', vDims)}] vs rank {rank}.");
            cols = checked((int)vDims[1]);
        }
        else
        {
            cols = checked((int)GetElementCount(RequireTensor(rawTensors, prefix + "v2" + suf).Shape));
        }

        double[] u1 = ReadDoubles(RequireTensor(rawTensors, prefix + "u1" + suf), rows);
        double[] u2 = ReadDoubles(RequireTensor(rawTensors, prefix + "u2" + suf), rank);
        double[] v1 = ReadDoubles(RequireTensor(rawTensors, prefix + "v1" + suf), rank);
        double[] v2 = ReadDoubles(RequireTensor(rawTensors, prefix + "v2" + suf), cols);

        int expectedUWords32 = (rank + 31) >> 5;
        int expectedVWords32 = (cols + 31) >> 5;
        if (uWords32 != expectedUWords32)
            throw new InvalidDataException($"Unexpected {uPackKey} column word count {uWords32}; expected {expectedUWords32} for rank={rank}.");
        if (vWords32 != expectedVWords32)
            throw new InvalidDataException($"Unexpected {vPackKey} column word count {vWords32}; expected {expectedVWords32} for cols={cols}.");

        ulong[] uBits = ConvertSamsungPackedBits(uLoc, rows, rank, uWords32);
        ulong[] vBits = ConvertSamsungPackedBits(vLoc, rank, cols, vWords32);

        double[] ell = new double[rank];
        for (int k = 0; k < rank; k++)
            ell[k] = v1[k] * u2[k];

        return PackWithSignedBalancedScales(rows, cols, rank, uBits, vBits, u1, v2, ell);
    }

    private static ulong[] ConvertSamsungPackedBits(RawTensorLocation loc, int rows, int width, int words32)
    {
        if (!string.Equals(loc.Dtype, "I32", StringComparison.OrdinalIgnoreCase) &&
            !string.Equals(loc.Dtype, "U32", StringComparison.OrdinalIgnoreCase))
        {
            throw new NotSupportedException($"Expected I32/U32 dtype for packed tensor in '{loc.FilePath}', got '{loc.Dtype}'.");
        }

        long expectedBytes = (long)rows * words32 * sizeof(uint);
        if (loc.ByteLength < expectedBytes)
            throw new InvalidDataException($"Packed tensor byte length {loc.ByteLength} is smaller than expected {expectedBytes}.");

        byte[] raw = ReadRawBytes(loc);
        ReadOnlySpan<uint> srcU32 = MemoryMarshal.Cast<byte, uint>(raw.AsSpan()).Slice(0, checked(rows * words32));
        return LittleBit2SamsungCodec.FromSamsungPackedBits(srcU32, rows, width);
    }

    private static LittleBit2Path PackWithSignedBalancedScales(
        int rows,
        int cols,
        int rank,
        ulong[] uBits,
        ulong[] vBits,
        double[] h,
        double[] g,
        double[] ell)
        => LittleBit2SamsungCodec.PackSignedBalancedPath(rows, cols, rank, uBits, vBits, h, g, ell);

    private static void WriteStreamedDenseTensor(
        Dictionary<string, RawTensorLocation> rawTensors,
        GltbWriter writer,
        string hfName,
        string canonicalName,
        GltbTensorKind quantKind)
    {
        var loc = RequireTensor(rawTensors, hfName);
        if (loc.Shape.Length != 2)
            throw new InvalidDataException($"Expected 2D dense tensor '{hfName}', got rank {loc.Shape.Length}.");

        int rows = loc.Shape[0];
        int cols = loc.Shape[1];

        if (quantKind == GltbTensorKind.F32)
        {
            float[] allF32 = ReadFloats(loc);
            writer.WriteFloatTensor(canonicalName, rows, cols, allF32);
            return;
        }

        if (quantKind != GltbTensorKind.Q8_0Aligned && quantKind != GltbTensorKind.Q4_0Aligned)
            throw new NotSupportedException($"Unsupported dense tensor quant kind {quantKind} for '{canonicalName}'.");

        long dstRowBytes = quantKind == GltbTensorKind.Q8_0Aligned
            ? GpuQuantBlocks.GetQ8RowByteCount(cols)
            : GpuQuantBlocks.GetQ4RowByteCount(cols);
        long totalDstBytes = checked((long)rows * dstRowBytes);
        byte[] dst = new byte[checked((int)totalDstBytes)];

        int elemBytes = GetScalarByteSize(loc.Dtype);
        long srcRowBytes = (long)cols * elemBytes;

        const int ChunkRows = 4096;
        int maxChunkRows = Math.Min(ChunkRows, rows);
        byte[] srcBuf = new byte[checked((int)((long)maxChunkRows * srcRowBytes))];
        float[] f32Buf = new float[checked(maxChunkRows * cols)];

        using (var fs = new FileStream(loc.FilePath, FileMode.Open, FileAccess.Read, FileShare.Read, 1024 * 1024))
        {
            fs.Seek(loc.FileDataOffset, SeekOrigin.Begin);
            for (int r = 0; r < rows; r += ChunkRows)
            {
                int curRows = Math.Min(ChunkRows, rows - r);
                int curSrcBytes = checked((int)((long)curRows * srcRowBytes));
                if (fs.ReadAtLeast(srcBuf.AsSpan(0, curSrcBytes), curSrcBytes, throwOnEndOfStream: false) < curSrcBytes)
                    throw new EndOfStreamException($"Unexpected EOF reading '{hfName}' from '{loc.FilePath}'.");

                int elemCount = checked(curRows * cols);
                DecodeScalarSpanToFloat(srcBuf.AsSpan(0, curSrcBytes), loc.Dtype, f32Buf.AsSpan(0, elemCount));

                int dstOffset = checked((int)((long)r * dstRowBytes));
                int curDstBytes = checked((int)((long)curRows * dstRowBytes));
                if (quantKind == GltbTensorKind.Q8_0Aligned)
                    GpuQuantBlocks.QuantizeQ8_0Aligned(f32Buf.AsSpan(0, elemCount), curRows, cols, dst.AsSpan(dstOffset, curDstBytes));
                else
                    GpuQuantBlocks.QuantizeQ4_0Aligned(f32Buf.AsSpan(0, elemCount), curRows, cols, dst.AsSpan(dstOffset, curDstBytes));
            }
        }

        writer.WriteTensor(canonicalName, quantKind, rows, cols, dst);
    }

    private static void CopyFloatTensor(
        Dictionary<string, RawTensorLocation> rawTensors,
        GltbWriter writer,
        string hfName,
        string canonicalName,
        bool required)
    {
        if (!rawTensors.TryGetValue(hfName, out var loc))
        {
            if (required)
                throw new KeyNotFoundException($"Required tensor '{hfName}' missing from LittleBit checkpoint.");
            return;
        }

        var (rows, cols) = loc.Shape.Length switch
        {
            1 => (1, loc.Shape[0]),
            2 => (loc.Shape[0], loc.Shape[1]),
            _ => throw new InvalidDataException($"Expected 1D/2D tensor '{hfName}', got rank {loc.Shape.Length}.")
        };

        float[] vals = ReadFloats(loc);
        writer.WriteFloatTensor(canonicalName, rows, cols, vals);
    }

    private static string? MapCanonicalToRawPresenceKey(string canonical)
    {
        if (canonical == CanonicalNames.TokenEmbd) return "model.embed_tokens.weight";
        if (canonical == CanonicalNames.OutputNorm) return "model.norm.weight";
        if (canonical == CanonicalNames.Output) return "lm_head.weight";

        if (!canonical.StartsWith("blk.", StringComparison.Ordinal))
            return null;

        int dot = canonical.IndexOf('.', 4);
        if (dot <= 4 || !int.TryParse(canonical.AsSpan(4, dot - 4), out int layer))
            return null;

        string suffix = canonical.Substring(dot + 1);
        return suffix switch
        {
            "attn_norm" => $"model.layers.{layer}.input_layernorm.weight",
            "ffn_norm" => $"model.layers.{layer}.post_attention_layernorm.weight",
            "attn_q_norm" => $"model.layers.{layer}.self_attn.q_norm.weight",
            "attn_k_norm" => $"model.layers.{layer}.self_attn.k_norm.weight",
            "attn_q_bias" => $"model.layers.{layer}.self_attn.q_proj.bias",
            "attn_k_bias" => $"model.layers.{layer}.self_attn.k_proj.bias",
            "attn_v_bias" => $"model.layers.{layer}.self_attn.v_proj.bias",
            "attn_q" => $"model.layers.{layer}.self_attn.q_proj.U_packed",
            "attn_k" => $"model.layers.{layer}.self_attn.k_proj.U_packed",
            "attn_v" => $"model.layers.{layer}.self_attn.v_proj.U_packed",
            "attn_output" => $"model.layers.{layer}.self_attn.o_proj.U_packed",
            "ffn_gate" => $"model.layers.{layer}.mlp.gate_proj.U_packed",
            "ffn_up" => $"model.layers.{layer}.mlp.up_proj.U_packed",
            "ffn_down" => $"model.layers.{layer}.mlp.down_proj.U_packed",
            _ => null
        };
    }

    private static double ReadOptionalEffBit(string dir, string configPath)
    {
        string lbCfg = Path.Combine(dir, "littlebit_config.json");
        if (File.Exists(lbCfg))
        {
            using var doc = JsonDocument.Parse(File.ReadAllBytes(lbCfg));
            if (doc.RootElement.TryGetProperty("eff_bit", out var el) && el.ValueKind == JsonValueKind.Number && el.TryGetDouble(out double v) && v > 0.0)
                return v;
        }

        using (var doc = JsonDocument.Parse(File.ReadAllBytes(configPath)))
        {
            if (doc.RootElement.TryGetProperty("eff_bit", out var el) && el.ValueKind == JsonValueKind.Number && el.TryGetDouble(out double v) && v > 0.0)
                return v;
        }

        return 0.0;
    }

    private static HashSet<string> DiscoverShardPaths(string dir)
    {
        var shardPaths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        string indexPath = Path.Combine(dir, "model.safetensors.index.json");
        string singlePath = Path.Combine(dir, "model.safetensors");

        if (File.Exists(indexPath))
        {
            using var doc = JsonDocument.Parse(File.ReadAllBytes(indexPath));
            if (doc.RootElement.TryGetProperty("weight_map", out var weightMap))
            {
                foreach (var prop in weightMap.EnumerateObject())
                {
                    string? rel = prop.Value.GetString();
                    if (rel != null)
                        shardPaths.Add(SafetensorsModelSource.ResolveContainedShardPath(dir, rel));
                }
            }
        }
        else if (File.Exists(singlePath))
        {
            shardPaths.Add(singlePath);
        }
        else
        {
            foreach (string f in Directory.GetFiles(dir, "*.safetensors"))
                shardPaths.Add(f);
        }

        return shardPaths;
    }

    private static bool HeaderContainsKey(string shardPath, string key)
    {
        using var doc = ReadHeaderJson(shardPath, out _);
        return doc.RootElement.TryGetProperty(key, out _);
    }

    private static Dictionary<string, RawTensorLocation> IndexAllRawTensors(string dir)
    {
        var shardPaths = DiscoverShardPaths(dir);
        if (shardPaths.Count == 0)
            throw new FileNotFoundException($"No .safetensors files found in '{dir}'.");

        var tensors = new Dictionary<string, RawTensorLocation>(StringComparer.Ordinal);
        foreach (string shardPath in shardPaths)
        {
            using var doc = ReadHeaderJson(shardPath, out long baseDataOffset);
            foreach (var prop in doc.RootElement.EnumerateObject())
            {
                if (prop.Name == "__metadata__") continue;

                var obj = prop.Value;
                string dtype = obj.GetProperty("dtype").GetString() ?? "F32";
                var shapeEl = obj.GetProperty("shape");
                int rank = shapeEl.GetArrayLength();
                int[] shape = new int[rank];
                for (int i = 0; i < rank; i++)
                    shape[i] = shapeEl[i].GetInt32();

                var offsets = obj.GetProperty("data_offsets");
                long start = offsets[0].GetInt64();
                long end = offsets[1].GetInt64();

                tensors[prop.Name] = new RawTensorLocation(
                    shardPath,
                    dtype,
                    shape,
                    baseDataOffset + start,
                    end - start);
            }
        }

        return tensors;
    }

    private static JsonDocument ReadHeaderJson(string shardPath, out long baseDataOffset)
    {
        using var fs = new FileStream(shardPath, FileMode.Open, FileAccess.Read, FileShare.Read);
        Span<byte> lenBuf = stackalloc byte[8];
        if (fs.ReadAtLeast(lenBuf, 8, throwOnEndOfStream: false) < 8)
            throw new EndOfStreamException($"Failed to read header length from '{shardPath}'.");

        ulong headerLen = System.Buffers.Binary.BinaryPrimitives.ReadUInt64LittleEndian(lenBuf);
        if (headerLen == 0 || headerLen > 256UL * 1024 * 1024)
            throw new InvalidDataException($"Invalid Safetensors header size ({headerLen}) in '{shardPath}'.");

        byte[] headerBytes = new byte[(int)headerLen];
        if (fs.ReadAtLeast(headerBytes, headerBytes.Length, throwOnEndOfStream: false) < headerBytes.Length)
            throw new EndOfStreamException($"Truncated Safetensors header in '{shardPath}'.");

        baseDataOffset = 8L + (long)headerLen;
        return JsonDocument.Parse(headerBytes);
    }

    private static RawTensorLocation RequireTensor(Dictionary<string, RawTensorLocation> tensors, string name)
    {
        if (!tensors.TryGetValue(name, out var loc))
            throw new KeyNotFoundException($"Required LittleBit tensor '{name}' missing.");
        return loc;
    }

    private static long GetElementCount(int[] shape)
    {
        long n = 1;
        for (int i = 0; i < shape.Length; i++)
            n = checked(n * shape[i]);
        return n;
    }

    private static byte[] ReadRawBytes(RawTensorLocation loc)
    {
        byte[] raw = new byte[checked((int)loc.ByteLength)];
        using var fs = new FileStream(loc.FilePath, FileMode.Open, FileAccess.Read, FileShare.Read, 256 * 1024);
        fs.Seek(loc.FileDataOffset, SeekOrigin.Begin);
        if (fs.ReadAtLeast(raw, raw.Length, throwOnEndOfStream: false) < raw.Length)
            throw new EndOfStreamException($"Unexpected EOF reading tensor from '{loc.FilePath}'.");
        return raw;
    }

    private static long[] ReadInt64Array(RawTensorLocation loc)
    {
        byte[] raw = ReadRawBytes(loc);
        int count = checked((int)GetElementCount(loc.Shape));
        long[] dst = new long[count];
        if (string.Equals(loc.Dtype, "I64", StringComparison.OrdinalIgnoreCase))
        {
            MemoryMarshal.Cast<byte, long>(raw.AsSpan()).Slice(0, count).CopyTo(dst);
            return dst;
        }
        if (string.Equals(loc.Dtype, "I32", StringComparison.OrdinalIgnoreCase))
        {
            var src = MemoryMarshal.Cast<byte, int>(raw.AsSpan());
            for (int i = 0; i < count; i++) dst[i] = src[i];
            return dst;
        }
        throw new NotSupportedException($"Expected I64/I32 shape tensor in '{loc.FilePath}', got '{loc.Dtype}'.");
    }

    private static float[] ReadFloats(RawTensorLocation loc)
    {
        byte[] raw = ReadRawBytes(loc);
        int elemCount = checked((int)GetElementCount(loc.Shape));
        float[] dst = new float[elemCount];
        DecodeScalarSpanToFloat(raw, loc.Dtype, dst);
        return dst;
    }

    private static double[] ReadDoubles(RawTensorLocation loc, int expectedElements)
    {
        long elemCount = GetElementCount(loc.Shape);
        if (elemCount != expectedElements)
            throw new InvalidDataException($"Scale tensor in '{loc.FilePath}' has {elemCount} elements; expected {expectedElements}.");

        byte[] raw = ReadRawBytes(loc);
        double[] dst = new double[expectedElements];
        string dt = loc.Dtype.ToUpperInvariant();
        switch (dt)
        {
            case "F32":
            {
                var src = MemoryMarshal.Cast<byte, float>(raw.AsSpan());
                for (int i = 0; i < expectedElements; i++) dst[i] = src[i];
                break;
            }
            case "F16":
            {
                var src = MemoryMarshal.Cast<byte, Half>(raw.AsSpan());
                for (int i = 0; i < expectedElements; i++) dst[i] = (double)src[i];
                break;
            }
            case "BF16":
            {
                var src = MemoryMarshal.Cast<byte, ushort>(raw.AsSpan());
                for (int i = 0; i < expectedElements; i++)
                    dst[i] = BitConverter.UInt32BitsToSingle((uint)src[i] << 16);
                break;
            }
            case "F64":
            {
                MemoryMarshal.Cast<byte, double>(raw.AsSpan()).Slice(0, expectedElements).CopyTo(dst);
                break;
            }
            default:
                throw new NotSupportedException($"Unsupported scale dtype '{loc.Dtype}' in '{loc.FilePath}'.");
        }

        return dst;
    }

    private static int GetScalarByteSize(string dtype) => dtype.ToUpperInvariant() switch
    {
        "BF16" or "F16" => 2,
        "F32" or "I32" or "U32" => 4,
        "F64" or "I64" => 8,
        _ => throw new NotSupportedException($"Unsupported Safetensors dtype '{dtype}'.")
    };

    private static void DecodeScalarSpanToFloat(ReadOnlySpan<byte> raw, string dtype, Span<float> dst)
    {
        int elemCount = dst.Length;
        switch (dtype.ToUpperInvariant())
        {
            case "F32":
                MemoryMarshal.Cast<byte, float>(raw).Slice(0, elemCount).CopyTo(dst);
                break;
            case "F16":
            {
                var src = MemoryMarshal.Cast<byte, Half>(raw);
                for (int i = 0; i < elemCount; i++) dst[i] = (float)src[i];
                break;
            }
            case "BF16":
            {
                var src = MemoryMarshal.Cast<byte, ushort>(raw);
                for (int i = 0; i < elemCount; i++)
                    dst[i] = BitConverter.UInt32BitsToSingle((uint)src[i] << 16);
                break;
            }
            case "F64":
            {
                var src = MemoryMarshal.Cast<byte, double>(raw);
                for (int i = 0; i < elemCount; i++) dst[i] = (float)src[i];
                break;
            }
            default:
                throw new NotSupportedException($"Unsupported Safetensors float dtype '{dtype}'.");
        }
    }
}
