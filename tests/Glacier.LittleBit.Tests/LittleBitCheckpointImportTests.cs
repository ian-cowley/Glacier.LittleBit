namespace Glacier.LittleBit.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.IO;
using Glacier.LittleBit.Runtime;
using Glacier.Quant.Kernels;
using Xunit;

public sealed class LittleBitCheckpointImportTests : IDisposable
{
    private readonly string _tempRoot = Path.Combine(Path.GetTempPath(), $"glacier_lbit_import_{Guid.NewGuid():N}");

    private sealed record SamsungPathData(
        int Rows,
        int Cols,
        int Rank,
        sbyte[] Uq, // [Rows, Rank] values in {-1, +1}
        sbyte[] Vq, // [Rank, Cols] values in {-1, +1}
        float[] U1,
        float[] U2,
        float[] V1,
        float[] V2);

    private sealed record SamsungLinearData(SamsungPathData Primary, SamsungPathData Residual);

    private sealed record SamsungModelData(
        int VocabSize,
        int HiddenSize,
        int IntermediateSize,
        int NumLayers,
        int NumHeads,
        int NumKvHeads,
        int HeadDim,
        float RmsEps,
        float RopeTheta,
        float[] EmbedTokens,
        float[] OutputNorm,
        float[] LmHead,
        SamsungLayerData[] Layers);

    private sealed record SamsungLayerData(
        float[] AttnNorm,
        float[] FfnNorm,
        float[] QNorm,
        float[] KNorm,
        SamsungLinearData Q,
        SamsungLinearData K,
        SamsungLinearData V,
        SamsungLinearData O,
        SamsungLinearData Gate,
        SamsungLinearData Up,
        SamsungLinearData Down);

    public static IEnumerable<object[]> AllHardwareAdapters() => GpuKernelParityTests.AllHardwareAdapters();

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_tempRoot))
                Directory.Delete(_tempRoot, recursive: true);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Best-effort temp directory cleanup.
            System.Diagnostics.Debug.WriteLine($"Temp directory cleanup ignored: {ex.Message}");
        }
    }

    [Fact]
    public void LittleBitCheckpointConverter_MatchesSamsungForwardFormula_IncludingNegativeScalesAndOddRanks()
    {
        string hfDir = Path.Combine(_tempRoot, "samsung_lb2_unit");
        string gltbPath = Path.Combine(_tempRoot, "samsung_lb2_unit.gltb");

        var model = CreateSyntheticSamsungCheckpoint(hfDir, seed: 1337);
        Assert.True(LittleBitCheckpointConverter.IsLittleBitCheckpoint(hfDir));

        var cfg = LittleBitCheckpointConverter.ConvertToGltb(hfDir, gltbPath);
        Assert.Equal(GltbArchitecture.Qwen3, cfg.Architecture);
        Assert.True(cfg.HasQkNorm);
        Assert.False(cfg.TiedEmbeddings);
        Assert.Equal([63, 62], cfg.EosTokenIds);

        using var reader = new GltbReader(gltbPath);
        var rng = new Random(99);

        for (int l = 0; l < model.NumLayers; l++)
        {
            var layer = model.Layers[l];
            VerifyProjection(reader, CanonicalNames.LayerAttnQ(l), layer.Q, rng);
            VerifyProjection(reader, CanonicalNames.LayerAttnK(l), layer.K, rng);
            VerifyProjection(reader, CanonicalNames.LayerAttnV(l), layer.V, rng);
            VerifyProjection(reader, CanonicalNames.LayerAttnOutput(l), layer.O, rng);
            VerifyProjection(reader, CanonicalNames.LayerFfnGate(l), layer.Gate, rng);
            VerifyProjection(reader, CanonicalNames.LayerFfnUp(l), layer.Up, rng);
            VerifyProjection(reader, CanonicalNames.LayerFfnDown(l), layer.Down, rng);
        }
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [MemberData(nameof(AllHardwareAdapters))]
    public void LittleBitCheckpointConverter_ConvertedQwen3_MatchesCpuReferenceOnBothGpus(int adapterIndex, string adapterName)
    {
        string hfDir = Path.Combine(_tempRoot, $"samsung_lb2_gpu_{adapterIndex}");
        string gltbPath = Path.Combine(_tempRoot, $"samsung_lb2_gpu_{adapterIndex}.gltb");

        var model = CreateSyntheticSamsungCheckpoint(hfDir, seed: 4242);
        var cfg = LittleBitCheckpointConverter.ConvertToGltb(hfDir, gltbPath);

        using var backend = new D3D12LittleBitBackend(adapterIndex.ToString());
        int[] prompt = [1, 5, 11, 23];

        foreach (KvCacheMode kvMode in new[] { KvCacheMode.Fp16, KvCacheMode.Q4_0 })
        {
            using var runner = GltbGpuRunner.Load(gltbPath, backend, ownsBackend: false, maxSeqLen: 32, kvMode: kvMode);
            var cpuRef = new SamsungCpuReferenceForward(model, kvMode);

            float[] gpuLogits = new float[cfg.VocabSize];
            float[] cpuLogits = new float[cfg.VocabSize];

            for (int pos = 0; pos < prompt.Length; pos++)
            {
                int gpuArgmax = runner.ForwardToken(prompt[pos], pos, gpuLogits);
                int cpuArgmax = cpuRef.ForwardToken(prompt[pos], pos, cpuLogits);

                float maxDiff = 0.0f;
                for (int v = 0; v < cfg.VocabSize; v++)
                    maxDiff = Math.Max(maxDiff, MathF.Abs(cpuLogits[v] - gpuLogits[v]));

                Assert.True(maxDiff < 2e-2f, $"[{adapterName}] Samsung LB2 Qwen3 {kvMode} pos={pos} maxDiff={maxDiff}");
                Assert.Equal(cpuArgmax, gpuArgmax);
            }
        }
    }

    private static void VerifyProjection(GltbReader reader, string canonicalName, SamsungLinearData refLin, Random rng)
    {
        LittleBit2Tensor ltb2 = reader.ReadLittleBit2Tensor(canonicalName);
        int rows = refLin.Primary.Rows;
        int cols = refLin.Primary.Cols;

        Assert.Equal(rows, ltb2.Rows);
        Assert.Equal(cols, ltb2.Cols);
        Assert.Equal(refLin.Primary.Rank, ltb2.Primary.Rank);
        Assert.NotNull(ltb2.Residual);
        Assert.Equal(refLin.Residual.Rank, ltb2.Residual!.Rank);

        float[] x = new float[cols];
        for (int j = 0; j < cols; j++)
            x[j] = (float)(rng.NextDouble() * 2.0 - 1.0);

        float[] actualY = new float[rows];
        LittleBit2Quantizer.MatVecMul(ltb2, x, actualY);

        float[] expectedY = SamsungLinearForward(refLin, x);

        float maxAbsDiff = 0.0f;
        for (int i = 0; i < rows; i++)
            maxAbsDiff = Math.Max(maxAbsDiff, MathF.Abs(expectedY[i] - actualY[i]));

        Assert.True(maxAbsDiff < 1e-3f, $"Projection '{canonicalName}' maxAbsDiff={maxAbsDiff} >= 1e-3f.");
    }

    private static float[] SamsungLinearForward(SamsungLinearData lin, ReadOnlySpan<float> x)
    {
        float[] y = new float[lin.Primary.Rows];
        AccumulateSamsungPath(lin.Primary, x, y);
        AccumulateSamsungPath(lin.Residual, x, y);
        return y;
    }

    private static void AccumulateSamsungPath(SamsungPathData p, ReadOnlySpan<float> x, float[] y)
    {
        // Formula: ((((x * v2) @ Vq^T) * (v1 * u2)) @ Uq^T) * u1
        double[] z = new double[p.Rank];
        for (int k = 0; k < p.Rank; k++)
        {
            double acc = 0.0;
            int vRow = k * p.Cols;
            for (int j = 0; j < p.Cols; j++)
                acc += ((double)x[j] * p.V2[j]) * p.Vq[vRow + j];
            z[k] = acc * ((double)p.V1[k] * p.U2[k]);
        }

        for (int i = 0; i < p.Rows; i++)
        {
            double acc = 0.0;
            int uRow = i * p.Rank;
            for (int k = 0; k < p.Rank; k++)
                acc += z[k] * p.Uq[uRow + k];
            y[i] += (float)(acc * p.U1[i]);
        }
    }

    private static SamsungModelData CreateSyntheticSamsungCheckpoint(string dir, int seed)
    {
        Directory.CreateDirectory(dir);
        const int vocab = 64;
        const int hidden = 64;
        const int interm = 128;
        const int layers = 2;
        const int nHeads = 4;
        const int nKvHeads = 2;
        const int headDim = 16;
        const int qDim = nHeads * headDim;
        const int kvDim = nKvHeads * headDim;
        const int attnRank = 24; // non-32, non-64 aligned
        const int ffnRank = 40;  // non-32, non-64 aligned
        const float rmsEps = 1e-6f;
        const float ropeTheta = 1000000.0f;

        var rng = new Random(seed);
        var tensors = new List<(string Name, string Dtype, int[] Shape, byte[] Data)>();

        float[] embed = RandomBf16Array(rng, vocab * hidden, 0.1f);
        float[] outNorm = RandomPositiveBf16Array(rng, hidden, 0.8f, 1.2f);
        float[] lmHead = RandomBf16Array(rng, vocab * hidden, 0.1f);

        tensors.Add(("model.embed_tokens.weight", "BF16", [vocab, hidden], ToBf16Bytes(embed)));
        tensors.Add(("model.norm.weight", "BF16", [hidden], ToBf16Bytes(outNorm)));
        tensors.Add(("lm_head.weight", "BF16", [vocab, hidden], ToBf16Bytes(lmHead)));

        var layerList = new SamsungLayerData[layers];
        for (int l = 0; l < layers; l++)
        {
            float[] attnNorm = RandomPositiveBf16Array(rng, hidden, 0.8f, 1.2f);
            float[] ffnNorm = RandomPositiveBf16Array(rng, hidden, 0.8f, 1.2f);
            float[] qNorm = RandomPositiveBf16Array(rng, headDim, 0.8f, 1.2f);
            float[] kNorm = RandomPositiveBf16Array(rng, headDim, 0.8f, 1.2f);

            tensors.Add(($"model.layers.{l}.input_layernorm.weight", "BF16", [hidden], ToBf16Bytes(attnNorm)));
            tensors.Add(($"model.layers.{l}.post_attention_layernorm.weight", "BF16", [hidden], ToBf16Bytes(ffnNorm)));
            tensors.Add(($"model.layers.{l}.self_attn.q_norm.weight", "BF16", [headDim], ToBf16Bytes(qNorm)));
            tensors.Add(($"model.layers.{l}.self_attn.k_norm.weight", "BF16", [headDim], ToBf16Bytes(kNorm)));

            var qLin = AddSamsungLinear(tensors, $"model.layers.{l}.self_attn.q_proj.", qDim, hidden, attnRank, rng);
            var kLin = AddSamsungLinear(tensors, $"model.layers.{l}.self_attn.k_proj.", kvDim, hidden, attnRank, rng);
            var vLin = AddSamsungLinear(tensors, $"model.layers.{l}.self_attn.v_proj.", kvDim, hidden, attnRank, rng);
            var oLin = AddSamsungLinear(tensors, $"model.layers.{l}.self_attn.o_proj.", hidden, qDim, attnRank, rng);
            var gLin = AddSamsungLinear(tensors, $"model.layers.{l}.mlp.gate_proj.", interm, hidden, ffnRank, rng);
            var uLin = AddSamsungLinear(tensors, $"model.layers.{l}.mlp.up_proj.", interm, hidden, ffnRank, rng);
            var dLin = AddSamsungLinear(tensors, $"model.layers.{l}.mlp.down_proj.", hidden, interm, ffnRank, rng);

            layerList[l] = new SamsungLayerData(attnNorm, ffnNorm, qNorm, kNorm, qLin, kLin, vLin, oLin, gLin, uLin, dLin);
        }

        WriteSafetensorsFile(Path.Combine(dir, "model.safetensors"), tensors);

        File.WriteAllText(Path.Combine(dir, "config.json"), JsonSerializer.Serialize(new
        {
            model_type = "qwen3",
            vocab_size = vocab,
            hidden_size = hidden,
            intermediate_size = interm,
            num_hidden_layers = layers,
            num_attention_heads = nHeads,
            num_key_value_heads = nKvHeads,
            head_dim = headDim,
            max_position_embeddings = 1024,
            rms_norm_eps = rmsEps,
            rope_theta = ropeTheta,
            tie_word_embeddings = false,
            bos_token_id = 0,
            eos_token_id = 63
        }));

        File.WriteAllText(Path.Combine(dir, "generation_config.json"), JsonSerializer.Serialize(new
        {
            bos_token_id = 0,
            eos_token_id = new[] { 63, 62 }
        }));

        File.WriteAllText(Path.Combine(dir, "littlebit_config.json"), JsonSerializer.Serialize(new
        {
            quant_func = "SmoothSign",
            eff_bit = 0.55,
            residual = true
        }));

        var tokVocab = new Dictionary<string, int>();
        for (int i = 0; i < vocab; i++)
            tokVocab[$"tok{i}"] = i;

        File.WriteAllText(Path.Combine(dir, "tokenizer.json"), JsonSerializer.Serialize(new
        {
            model = new { type = "BPE", vocab = tokVocab, merges = Array.Empty<string>() }
        }));

        return new SamsungModelData(
            vocab,
            hidden,
            interm,
            layers,
            nHeads,
            nKvHeads,
            headDim,
            rmsEps,
            ropeTheta,
            embed,
            outNorm,
            lmHead,
            layerList);
    }

    private static SamsungLinearData AddSamsungLinear(
        List<(string Name, string Dtype, int[] Shape, byte[] Data)> tensors,
        string prefix,
        int rows,
        int cols,
        int rank,
        Random rng)
    {
        var pri = CreateSamsungPath(tensors, prefix, isResidual: false, rows, cols, rank, rng);
        var res = CreateSamsungPath(tensors, prefix, isResidual: true, rows, cols, rank, rng);
        return new SamsungLinearData(pri, res);
    }

    private static SamsungPathData CreateSamsungPath(
        List<(string Name, string Dtype, int[] Shape, byte[] Data)> tensors,
        string prefix,
        bool isResidual,
        int rows,
        int cols,
        int rank,
        Random rng)
    {
        string suf = isResidual ? "_R" : string.Empty;

        sbyte[] uq = new sbyte[rows * rank];
        sbyte[] vq = new sbyte[rank * cols];
        for (int i = 0; i < uq.Length; i++) uq[i] = rng.Next(2) == 0 ? (sbyte)1 : (sbyte)-1;
        for (int i = 0; i < vq.Length; i++) vq[i] = rng.Next(2) == 0 ? (sbyte)1 : (sbyte)-1;

        // Deliberately include negative scales AND wide magnitude spread (>1000x) across factors
        // while keeping effective product realistic (~0.02/sqrt(rank)) so Q4_0 KV step stays well-behaved.
        float[] u1 = RandomSignedScaleBf16(rng, rows, minMag: 0.0005f, maxMag: 0.004f);
        float[] v2 = RandomSignedScaleBf16(rng, cols, minMag: 0.5f, maxMag: 3.5f);
        float[] u2 = RandomSignedScaleBf16(rng, rank, minMag: 0.01f, maxMag: 0.08f);
        float[] v1 = RandomSignedScaleBf16(rng, rank, minMag: 0.2f, maxMag: 1.5f);

        int uWords32 = (rank + 31) >> 5;
        int vWords32 = (cols + 31) >> 5;
        int[] uPacked = SamsungBinaryPack(uq, rows, rank);
        int[] vPacked = SamsungBinaryPack(vq, rank, cols);

        tensors.Add((prefix + "U" + suf + "_packed", "I32", [rows, uWords32], MemoryMarshal.AsBytes(uPacked.AsSpan()).ToArray()));
        tensors.Add((prefix + "U" + suf + "_shape", "I64", [2], MemoryMarshal.AsBytes<long>([rows, rank]).ToArray()));
        tensors.Add((prefix + "V" + suf + "_packed", "I32", [rank, vWords32], MemoryMarshal.AsBytes(vPacked.AsSpan()).ToArray()));
        tensors.Add((prefix + "V" + suf + "_shape", "I64", [2], MemoryMarshal.AsBytes<long>([rank, cols]).ToArray()));

        tensors.Add((prefix + "u1" + suf, "BF16", [1, rows], ToBf16Bytes(u1)));
        tensors.Add((prefix + "u2" + suf, "BF16", [1, rank], ToBf16Bytes(u2)));
        tensors.Add((prefix + "v1" + suf, "BF16", [1, rank], ToBf16Bytes(v1)));
        tensors.Add((prefix + "v2" + suf, "BF16", [1, cols], ToBf16Bytes(v2)));

        return new SamsungPathData(rows, cols, rank, uq, vq, u1, u2, v1, v2);
    }

    private static int[] SamsungBinaryPack(sbyte[] signs, int rows, int cols)
    {
        // Exact port of SamsungLabs/LittleBit/quantization/utils/binary_packer.py:
        // Pad with +1 (-> bit 0), LSB-first, +1 -> bit 0, -1 -> bit 1.
        int wordsPerRow = (cols + 31) / 32;
        int[] packed = new int[rows * wordsPerRow];
        for (int r = 0; r < rows; r++)
        {
            int srcRow = r * cols;
            int dstRow = r * wordsPerRow;
            for (int c = 0; c < cols; c++)
            {
                if (signs[srcRow + c] < 0)
                    packed[dstRow + (c >> 5)] |= 1 << (c & 31);
            }
        }
        return packed;
    }

    private static float RoundToBf16(float v)
    {
        uint bits = BitConverter.SingleToUInt32Bits(v);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return BitConverter.UInt32BitsToSingle(bits & 0xFFFF0000u);
    }

    private static byte[] ToBf16Bytes(float[] vals)
    {
        byte[] bytes = new byte[vals.Length * 2];
        var dst = MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
        for (int i = 0; i < vals.Length; i++)
            dst[i] = (ushort)(BitConverter.SingleToUInt32Bits(vals[i]) >> 16);
        return bytes;
    }

    private static float[] RandomBf16Array(Random rng, int len, float amp)
    {
        float[] a = new float[len];
        for (int i = 0; i < len; i++)
            a[i] = RoundToBf16((float)(rng.NextDouble() * 2.0 - 1.0) * amp);
        return a;
    }

    private static float[] RandomPositiveBf16Array(Random rng, int len, float minVal, float maxVal)
    {
        float[] a = new float[len];
        for (int i = 0; i < len; i++)
            a[i] = RoundToBf16(minVal + (float)rng.NextDouble() * (maxVal - minVal));
        return a;
    }

    private static float[] RandomSignedScaleBf16(Random rng, int len, float minMag, float maxMag)
    {
        float[] a = new float[len];
        for (int i = 0; i < len; i++)
        {
            float mag = minMag + (float)rng.NextDouble() * (maxMag - minMag);
            if (rng.Next(2) == 0) mag = -mag;
            a[i] = RoundToBf16(mag);
        }
        return a;
    }

    private static void WriteSafetensorsFile(string path, List<(string Name, string Dtype, int[] Shape, byte[] Data)> tensors)
    {
        var header = new Dictionary<string, object>();
        long offset = 0;
        foreach (var (name, dtype, shape, data) in tensors)
        {
            header[name] = new
            {
                dtype,
                shape,
                data_offsets = new[] { offset, offset + data.Length }
            };
            offset += data.Length;
        }

        byte[] json = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(header));
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        Span<byte> lenBuf = stackalloc byte[8];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(lenBuf, (ulong)json.Length);
        fs.Write(lenBuf);
        fs.Write(json);
        foreach (var (_, _, _, data) in tensors)
            fs.Write(data);
    }

    private sealed class SamsungCpuReferenceForward
    {
        private readonly SamsungModelData _m;
        private readonly KvCacheMode _kvMode;
        private readonly float[][,] _kCache;
        private readonly float[][,] _vCache;

        public SamsungCpuReferenceForward(SamsungModelData model, KvCacheMode kvMode)
        {
            _m = model;
            _kvMode = kvMode;
            _kCache = new float[model.NumLayers][,];
            _vCache = new float[model.NumLayers][,];
            for (int l = 0; l < model.NumLayers; l++)
            {
                _kCache[l] = new float[32, model.NumKvHeads * model.HeadDim];
                _vCache[l] = new float[32, model.NumKvHeads * model.HeadDim];
            }
        }

        public int ForwardToken(int tokenId, int pos, Span<float> logitsOut)
        {
            int h = _m.HiddenSize;
            int qDim = _m.NumHeads * _m.HeadDim;
            int kvDim = _m.NumKvHeads * _m.HeadDim;
            int interm = _m.IntermediateSize;

            float[] x = new float[h];
            Array.Copy(_m.EmbedTokens, tokenId * h, x, 0, h);

            float[] xNorm = new float[h];
            float[] attnOut = new float[qDim];

            for (int l = 0; l < _m.NumLayers; l++)
            {
                var lw = _m.Layers[l];
                RmsNorm(x, lw.AttnNorm, xNorm, _m.RmsEps);

                float[] q = SamsungLinearForward(lw.Q, xNorm);
                float[] k = SamsungLinearForward(lw.K, xNorm);
                float[] v = SamsungLinearForward(lw.V, xNorm);

                RmsNormHeads(q, lw.QNorm, _m.NumHeads, _m.HeadDim, _m.RmsEps);
                RmsNormHeads(k, lw.KNorm, _m.NumKvHeads, _m.HeadDim, _m.RmsEps);

                ApplyNeoXRope(q, _m.NumHeads, _m.HeadDim, pos, _m.RopeTheta);
                ApplyNeoXRope(k, _m.NumKvHeads, _m.HeadDim, pos, _m.RopeTheta);

                if (_kvMode == KvCacheMode.Fp16)
                {
                    for (int i = 0; i < kvDim; i++)
                    {
                        _kCache[l][pos, i] = (float)(Half)k[i];
                        _vCache[l][pos, i] = (float)(Half)v[i];
                    }
                }
                else
                {
                    QuantizeDequantizeQ4Kv(k, _kCache[l], pos, _m.NumKvHeads, _m.HeadDim);
                    QuantizeDequantizeQ4Kv(v, _vCache[l], pos, _m.NumKvHeads, _m.HeadDim);
                }

                int grpSize = _m.NumHeads / _m.NumKvHeads;
                float scale = 1.0f / MathF.Sqrt(_m.HeadDim);
                for (int head = 0; head < _m.NumHeads; head++)
                {
                    int hKv = head / grpSize;
                    float[] scores = new float[pos + 1];
                    float maxS = float.NegativeInfinity;
                    for (int t = 0; t <= pos; t++)
                    {
                        float dot = 0.0f;
                        for (int d = 0; d < _m.HeadDim; d++)
                            dot += q[head * _m.HeadDim + d] * _kCache[l][t, hKv * _m.HeadDim + d];
                        scores[t] = dot * scale;
                        if (scores[t] > maxS) maxS = scores[t];
                    }

                    double sumExp = 0.0;
                    for (int t = 0; t <= pos; t++)
                    {
                        scores[t] = MathF.Exp(scores[t] - maxS);
                        sumExp += scores[t];
                    }

                    for (int d = 0; d < _m.HeadDim; d++)
                    {
                        double acc = 0.0;
                        for (int t = 0; t <= pos; t++)
                            acc += (scores[t] / sumExp) * _vCache[l][t, hKv * _m.HeadDim + d];
                        attnOut[head * _m.HeadDim + d] = (float)acc;
                    }
                }

                float[] oProj = SamsungLinearForward(lw.O, attnOut);
                for (int i = 0; i < h; i++) x[i] += oProj[i];

                RmsNorm(x, lw.FfnNorm, xNorm, _m.RmsEps);
                float[] gate = SamsungLinearForward(lw.Gate, xNorm);
                float[] up = SamsungLinearForward(lw.Up, xNorm);
                for (int i = 0; i < interm; i++)
                {
                    float g = gate[i];
                    gate[i] = (g / (1.0f + MathF.Exp(-g))) * up[i];
                }
                float[] down = SamsungLinearForward(lw.Down, gate);
                for (int i = 0; i < h; i++) x[i] += down[i];
            }

            RmsNorm(x, _m.OutputNorm, xNorm, _m.RmsEps);
            for (int r = 0; r < _m.VocabSize; r++)
            {
                double sum = 0.0;
                int off = r * h;
                for (int c = 0; c < h; c++) sum += _m.LmHead[off + c] * xNorm[c];
                logitsOut[r] = (float)sum;
            }

            int best = 0;
            for (int i = 1; i < _m.VocabSize; i++)
                if (logitsOut[i] > logitsOut[best]) best = i;
            return best;
        }

        private static void RmsNorm(float[] x, float[] w, float[] dst, float eps)
        {
            double ss = 0.0;
            for (int i = 0; i < x.Length; i++) ss += x[i] * x[i];
            float inv = 1.0f / MathF.Sqrt((float)(ss / x.Length) + eps);
            for (int i = 0; i < x.Length; i++) dst[i] = x[i] * inv * w[i];
        }

        private static void RmsNormHeads(float[] x, float[] w, int nHeads, int headDim, float eps)
        {
            for (int h = 0; h < nHeads; h++)
            {
                int off = h * headDim;
                double ss = 0.0;
                for (int d = 0; d < headDim; d++) ss += x[off + d] * x[off + d];
                float inv = 1.0f / MathF.Sqrt((float)(ss / headDim) + eps);
                for (int d = 0; d < headDim; d++) x[off + d] = x[off + d] * inv * w[d];
            }
        }

        private static void ApplyNeoXRope(float[] vec, int nHeads, int headDim, int pos, float theta)
        {
            int half = headDim / 2;
            for (int h = 0; h < nHeads; h++)
            {
                int off = h * headDim;
                for (int i = 0; i < half; i++)
                {
                    float freq = 1.0f / MathF.Pow(theta, (2.0f * i) / headDim);
                    float ang = pos * freq;
                    float c = MathF.Cos(ang);
                    float s = MathF.Sin(ang);
                    float v0 = vec[off + i];
                    float v1 = vec[off + i + half];
                    vec[off + i] = v0 * c - v1 * s;
                    vec[off + i + half] = v0 * s + v1 * c;
                }
            }
        }

        private static void QuantizeDequantizeQ4Kv(float[] src, float[,] cache, int pos, int nHeadsKv, int headDim)
        {
            for (int h = 0; h < nHeadsKv; h++)
            {
                int hOff = h * headDim;
                for (int blk = 0; blk < headDim; blk += 32)
                {
                    int len = Math.Min(32, headDim - blk);
                    float amax = 0.0f;
                    for (int i = 0; i < len; i++)
                        amax = Math.Max(amax, MathF.Abs(src[hOff + blk + i]));
                    float d = (float)(Half)Math.Clamp(amax / 7.0f, 0.0f, 65504.0f);
                    float invD = d > 0.0f ? 1.0f / d : 0.0f;
                    for (int i = 0; i < len; i++)
                    {
                        int q = d > 0.0f ? Math.Clamp((int)MathF.Round(src[hOff + blk + i] * invD) + 8, 0, 15) : 8;
                        cache[pos, hOff + blk + i] = (q - 8) * d;
                    }
                }
            }
        }
    }
}
