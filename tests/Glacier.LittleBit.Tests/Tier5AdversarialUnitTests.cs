namespace Glacier.LittleBit.Tests;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.LittleBit.Encoder;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.IO;
using Glacier.LittleBit.Runtime;
using Glacier.LittleBit.Training;
using Glacier.Quant.Kernels;
using Xunit;

public sealed class Tier5AdversarialUnitTests
{
    private static string? TryGetPreferredGpuQuery()
    {
        var devices = D3D12ComputeDevice.EnumerateDevices();
        if (devices.Count == 0)
            return null;
        foreach (var d in devices)
        {
            if (d.Name.Contains("4060", StringComparison.OrdinalIgnoreCase))
                return d.AdapterIndex.ToString();
        }
        return devices[0].AdapterIndex.ToString();
    }

    private sealed class GltbDequantSource : IModelSource
    {
        private readonly GltbReader _reader;
        public GltbModelConfig Config => _reader.Config;
        public GltbTokenizerData Tokenizer => _reader.Tokenizer;

        public GltbDequantSource(string path) => _reader = new GltbReader(path);
        public bool HasTensor(string canonicalName) => _reader.HasTensor(canonicalName);
        public (int Rows, int Cols) GetShape(string canonicalName)
        {
            var e = _reader.GetEntry(canonicalName);
            return (e.Rows, e.Cols);
        }

        public float[] ReadTensorF32(string canonicalName)
        {
            var e = _reader.GetEntry(canonicalName);
            if (e.Kind == GltbTensorKind.LittleBit2)
            {
                var ltb = _reader.ReadLittleBit2Tensor(canonicalName);
                float[] dst = new float[checked(e.Rows * e.Cols)];
                LittleBit2Quantizer.Dequantize(ltb, dst);
                return dst;
            }
            return _reader.ReadFloatTensor(canonicalName);
        }

        public void Dispose() => _reader.Dispose();
    }

    private sealed class SyntheticSource : IModelSource
    {
        private readonly Dictionary<string, (int Rows, int Cols, float[] Data)> _tensors = new(StringComparer.Ordinal);
        public GltbModelConfig Config { get; }
        public GltbTokenizerData Tokenizer { get; }

        public SyntheticSource(GltbModelConfig config, GltbTokenizerData tokenizer)
        {
            Config = config;
            Tokenizer = tokenizer;
        }

        public void AddTensor(string name, int rows, int cols, float[] data)
        {
            Assert.Equal(rows * cols, data.Length);
            _tensors[name] = (rows, cols, data);
        }

        public bool HasTensor(string canonicalName) => _tensors.ContainsKey(canonicalName);
        public (int Rows, int Cols) GetShape(string canonicalName)
        {
            var t = _tensors[canonicalName];
            return (t.Rows, t.Cols);
        }

        public float[] ReadTensorF32(string canonicalName) => (float[])_tensors[canonicalName].Data.Clone();
        public void Dispose() { }
    }

    private static float[] MakeDeterministicArray(int len, int seed, float scale)
    {
        var rng = new Random(seed);
        float[] a = new float[len];
        for (int i = 0; i < len; i++)
            a[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
        return a;
    }

    private static float[] MakeNormWeights(int len, int seed)
    {
        var rng = new Random(seed);
        float[] a = new float[len];
        for (int i = 0; i < len; i++)
            a[i] = 0.85f + (float)(rng.NextDouble() * 0.3);
        return a;
    }

    private static GltbTokenizerData CreateTinyTokenizer(int vocabSize)
    {
        string[] tokens = new string[vocabSize];
        for (int i = 0; i < vocabSize; i++)
            tokens[i] = $"t{i}";
        tokens[0] = "<unk>";
        tokens[1] = "<bos>";
        tokens[2] = "<eos>";
        return new GltbTokenizerData
        {
            Tokens = tokens,
            Merges = [],
            ModelType = "llama",
            AddedTokens = new Dictionary<string, int>(StringComparer.Ordinal)
            {
                ["<unk>"] = 0,
                ["<bos>"] = 1,
                ["<eos>"] = 2
            }
        };
    }

    private static SyntheticSource CreateTransformerSource(
        int seed,
        int numLayers = 1,
        int vocab = 32,
        int hidden = 32,
        int inter = 64,
        int heads = 4,
        int kvHeads = 2,
        int maxPos = 128,
        string? ropeScalingType = null,
        float ropeScalingFactor = 1.0f,
        int ropeOriginalCtx = 0,
        float ropeYarnBetaFast = 32.0f,
        float ropeYarnBetaSlow = 1.0f,
        float ropeYarnAttnFactor = 1.0f)
    {
        int headDim = hidden / heads;
        int qDim = heads * headDim;
        int kvDim = kvHeads * headDim;

        var cfg = new GltbModelConfig
        {
            Architecture = GltbArchitecture.Qwen3,
            ModelName = "tier5-synth",
            VocabSize = vocab,
            HiddenSize = hidden,
            IntermediateSize = inter,
            NumLayers = numLayers,
            NumAttentionHeads = heads,
            NumKeyValueHeads = kvHeads,
            HeadDim = headDim,
            MaxPositionEmbeddings = maxPos,
            RmsNormEps = 1e-6f,
            RopeTheta = 10000.0f,
            RopeFreqScale = 1.0f,
            RopeLayout = GltbRopeLayout.NeoX,
            RopeScalingType = ropeScalingType,
            RopeScalingFactor = ropeScalingFactor,
            RopeOriginalContextLength = ropeOriginalCtx,
            RopeYarnBetaFast = ropeYarnBetaFast,
            RopeYarnBetaSlow = ropeYarnBetaSlow,
            RopeYarnAttnFactor = ropeYarnAttnFactor,
            HasQkvBias = false,
            HasQkNorm = true,
            TiedEmbeddings = false,
            BosTokenId = 1,
            EosTokenIds = [2]
        };

        var src = new SyntheticSource(cfg, CreateTinyTokenizer(vocab));
        src.AddTensor(CanonicalNames.TokenEmbd, vocab, hidden, MakeDeterministicArray(vocab * hidden, seed + 1, 0.25f));
        src.AddTensor(CanonicalNames.OutputNorm, hidden, 1, MakeNormWeights(hidden, seed + 2));
        src.AddTensor(CanonicalNames.Output, vocab, hidden, MakeDeterministicArray(vocab * hidden, seed + 3, 0.2f));

        for (int l = 0; l < numLayers; l++)
        {
            int ls = seed + 100 * (l + 1);
            src.AddTensor(CanonicalNames.LayerAttnNorm(l), hidden, 1, MakeNormWeights(hidden, ls + 1));
            src.AddTensor(CanonicalNames.LayerFfnNorm(l), hidden, 1, MakeNormWeights(hidden, ls + 2));
            src.AddTensor(CanonicalNames.LayerAttnQNorm(l), headDim, 1, MakeNormWeights(headDim, ls + 3));
            src.AddTensor(CanonicalNames.LayerAttnKNorm(l), headDim, 1, MakeNormWeights(headDim, ls + 4));
            src.AddTensor(CanonicalNames.LayerAttnQ(l), qDim, hidden, MakeDeterministicArray(qDim * hidden, ls + 5, 0.25f));
            src.AddTensor(CanonicalNames.LayerAttnK(l), kvDim, hidden, MakeDeterministicArray(kvDim * hidden, ls + 6, 0.25f));
            src.AddTensor(CanonicalNames.LayerAttnV(l), kvDim, hidden, MakeDeterministicArray(kvDim * hidden, ls + 7, 0.25f));
            src.AddTensor(CanonicalNames.LayerAttnOutput(l), hidden, qDim, MakeDeterministicArray(hidden * qDim, ls + 8, 0.25f));
            src.AddTensor(CanonicalNames.LayerFfnGate(l), inter, hidden, MakeDeterministicArray(inter * hidden, ls + 9, 0.2f));
            src.AddTensor(CanonicalNames.LayerFfnUp(l), inter, hidden, MakeDeterministicArray(inter * hidden, ls + 10, 0.2f));
            src.AddTensor(CanonicalNames.LayerFfnDown(l), hidden, inter, MakeDeterministicArray(hidden * inter, ls + 11, 0.2f));
        }
        return src;
    }

    private static LittleBit2Tensor EncodeExactishLittleBit2(float[] weights, int rows, int cols, int rank, int seed)
    {
        using var encoder = new LittleBit2GpuEncoder(backend: null);
        var (tensor, _) = encoder.EncodeMatrix("w", weights, rows, cols, new EncoderOptions
        {
            ExplicitRank = rank,
            UseResidualCompensation = false,
            AdmmIterations = 4,
            JointItqIterations = 10,
            UseGpu = false,
            Seed = seed
        });
        return tensor;
    }

    private static void WriteSyntheticGltbFromSource(
        SyntheticSource src,
        string path,
        GltbTensorKind embedKind = GltbTensorKind.F32,
        GltbTensorKind headKind = GltbTensorKind.F32,
        int ltbRank = 24)
    {
        var cfg = src.Config with
        {
            EmbedQuantKind = embedKind,
            LmHeadQuantKind = headKind
        };
        using var writer = new GltbWriter(path);
        WriteFloatOrQ8(writer, CanonicalNames.TokenEmbd, cfg.VocabSize, cfg.HiddenSize, src.ReadTensorF32(CanonicalNames.TokenEmbd), embedKind);
        writer.WriteFloatTensor(CanonicalNames.OutputNorm, cfg.HiddenSize, 1, src.ReadTensorF32(CanonicalNames.OutputNorm));
        if (!cfg.TiedEmbeddings)
            WriteFloatOrQ8(writer, CanonicalNames.Output, cfg.VocabSize, cfg.HiddenSize, src.ReadTensorF32(CanonicalNames.Output), headKind);

        int qDim = cfg.NumAttentionHeads * cfg.HeadDim;
        int kvDim = cfg.NumKeyValueHeads * cfg.HeadDim;
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            writer.WriteFloatTensor(CanonicalNames.LayerAttnNorm(l), cfg.HiddenSize, 1, src.ReadTensorF32(CanonicalNames.LayerAttnNorm(l)));
            writer.WriteFloatTensor(CanonicalNames.LayerFfnNorm(l), cfg.HiddenSize, 1, src.ReadTensorF32(CanonicalNames.LayerFfnNorm(l)));
            if (cfg.HasQkNorm)
            {
                writer.WriteFloatTensor(CanonicalNames.LayerAttnQNorm(l), cfg.HeadDim, 1, src.ReadTensorF32(CanonicalNames.LayerAttnQNorm(l)));
                writer.WriteFloatTensor(CanonicalNames.LayerAttnKNorm(l), cfg.HeadDim, 1, src.ReadTensorF32(CanonicalNames.LayerAttnKNorm(l)));
            }
            writer.WriteLittleBit2Tensor(CanonicalNames.LayerAttnQ(l), EncodeExactishLittleBit2(src.ReadTensorF32(CanonicalNames.LayerAttnQ(l)), qDim, cfg.HiddenSize, ltbRank, 11 + l));
            writer.WriteLittleBit2Tensor(CanonicalNames.LayerAttnK(l), EncodeExactishLittleBit2(src.ReadTensorF32(CanonicalNames.LayerAttnK(l)), kvDim, cfg.HiddenSize, ltbRank, 12 + l));
            writer.WriteLittleBit2Tensor(CanonicalNames.LayerAttnV(l), EncodeExactishLittleBit2(src.ReadTensorF32(CanonicalNames.LayerAttnV(l)), kvDim, cfg.HiddenSize, ltbRank, 13 + l));
            writer.WriteLittleBit2Tensor(CanonicalNames.LayerAttnOutput(l), EncodeExactishLittleBit2(src.ReadTensorF32(CanonicalNames.LayerAttnOutput(l)), cfg.HiddenSize, qDim, ltbRank, 14 + l));
            writer.WriteLittleBit2Tensor(CanonicalNames.LayerFfnGate(l), EncodeExactishLittleBit2(src.ReadTensorF32(CanonicalNames.LayerFfnGate(l)), cfg.IntermediateSize, cfg.HiddenSize, ltbRank, 15 + l));
            writer.WriteLittleBit2Tensor(CanonicalNames.LayerFfnUp(l), EncodeExactishLittleBit2(src.ReadTensorF32(CanonicalNames.LayerFfnUp(l)), cfg.IntermediateSize, cfg.HiddenSize, ltbRank, 16 + l));
            writer.WriteLittleBit2Tensor(CanonicalNames.LayerFfnDown(l), EncodeExactishLittleBit2(src.ReadTensorF32(CanonicalNames.LayerFfnDown(l)), cfg.HiddenSize, cfg.IntermediateSize, ltbRank, 17 + l));
        }
        writer.Finish(cfg, src.Tokenizer);
    }

    private static void WriteFloatOrQ8(GltbWriter writer, string name, int rows, int cols, float[] data, GltbTensorKind kind)
    {
        if (kind == GltbTensorKind.Q8_0Aligned)
        {
            byte[] q8 = GpuQuantBlocks.QuantizeQ8_0Aligned(data, rows, cols);
            writer.WriteTensor(name, kind, rows, cols, q8);
        }
        else if (kind == GltbTensorKind.F16)
        {
            byte[] f16 = GpuQuantBlocks.ConvertFloatToF16Bytes(data);
            writer.WriteTensor(name, kind, rows, cols, f16);
        }
        else
        {
            writer.WriteFloatTensor(name, rows, cols, data);
        }
    }

    // 1. GAP-01: YaRN RoPE parity across ReferenceTransformerEvaluator, TransformerAutodiffBlock, and GltbGpuRunner
    [Fact]
    [Trait("Hardware", "Gpu")]
    public void Training_YarnRope_ReferenceMatchesGpuRunner_AndAutodiffParity()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "gltb_t5_yarn_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            using var yarnSrc = CreateTransformerSource(
                seed: 707, numLayers: 1, vocab: 32, hidden: 32, inter: 64, heads: 4, kvHeads: 2, maxPos: 64,
                ropeScalingType: "yarn", ropeScalingFactor: 4.0f, ropeOriginalCtx: 16,
                ropeYarnBetaFast: 32.0f, ropeYarnBetaSlow: 1.0f, ropeYarnAttnFactor: 1.25f);
            using var noYarnSrc = CreateTransformerSource(
                seed: 707, numLayers: 1, vocab: 32, hidden: 32, inter: 64, heads: 4, kvHeads: 2, maxPos: 64,
                ropeScalingType: null);

            int[] tokens = [1, 3, 5, 7, 9, 11, 13, 15];
            using var yarnEval = new ReferenceTransformerEvaluator(yarnSrc);
            using var noYarnEval = new ReferenceTransformerEvaluator(noYarnSrc);

            float[] yarnAllLogits = yarnEval.ComputeSequenceLogits(tokens);
            float[] noYarnAllLogits = noYarnEval.ComputeSequenceLogits(tokens);
            float maxYarnDiff = 0.0f;
            for (int i = 0; i < yarnAllLogits.Length; i++)
                maxYarnDiff = Math.Max(maxYarnDiff, MathF.Abs(yarnAllLogits[i] - noYarnAllLogits[i]));
            Assert.True(maxYarnDiff > 1e-3f, $"Expected YaRN RoPE to affect ReferenceTransformerEvaluator logits, got maxDiff={maxYarnDiff}");

            // Autodiff RoPE YaRN finite-difference gradient check
            const int seq = 4, hq = 2, hkv = 1, hd = 8;
            float[] q0 = MakeDeterministicArray(seq * hq * hd, 901, 0.5f);
            float[] k0 = MakeDeterministicArray(seq * hkv * hd, 902, 0.5f);
            float[] dQOut = MakeDeterministicArray(seq * hq * hd, 903, 0.4f);
            float[] dKOut = MakeDeterministicArray(seq * hkv * hd, 904, 0.4f);
            var (yLow, yHigh, yInv, yAttn) = GltbGpuRunner.ComputeYarnParameters(yarnSrc.Config);

            float[] dQAnalytic = (float[])dQOut.Clone();
            float[] dKAnalytic = (float[])dKOut.Clone();
            TransformerAutodiffBlock.ApplyRopeBackward(
                dQAnalytic, dKAnalytic, seq, hq, hkv, hd,
                yarnSrc.Config.RopeTheta, yarnSrc.Config.RopeFreqScale, GltbRopeLayout.NeoX, startPos: 3,
                yLow, yHigh, yInv, yAttn);

            float LossFor(float[] qArr, float[] kArr)
            {
                float[] qc = (float[])qArr.Clone();
                float[] kc = (float[])kArr.Clone();
                TransformerAutodiffBlock.ApplyRopeForward(
                    qc, kc, seq, hq, hkv, hd,
                    yarnSrc.Config.RopeTheta, yarnSrc.Config.RopeFreqScale, GltbRopeLayout.NeoX, startPos: 3,
                    yLow, yHigh, yInv, yAttn);
                double sum = 0.0;
                for (int idx = 0; idx < qc.Length; idx++) sum += qc[idx] * dQOut[idx];
                for (int idx = 0; idx < kc.Length; idx++) sum += kc[idx] * dKOut[idx];
                return (float)sum;
            }

            const float eps = 1e-3f;
            float maxGradErr = 0.0f;
            for (int idx = 0; idx < q0.Length; idx += 5)
            {
                float orig = q0[idx];
                q0[idx] = orig + eps;
                float lp = LossFor(q0, k0);
                q0[idx] = orig - eps;
                float lm = LossFor(q0, k0);
                q0[idx] = orig;
                float num = (lp - lm) / (2.0f * eps);
                maxGradErr = Math.Max(maxGradErr, MathF.Abs(dQAnalytic[idx] - num));
            }
            for (int idx = 0; idx < k0.Length; idx += 3)
            {
                float orig = k0[idx];
                k0[idx] = orig + eps;
                float lp = LossFor(q0, k0);
                k0[idx] = orig - eps;
                float lm = LossFor(q0, k0);
                k0[idx] = orig;
                float num = (lp - lm) / (2.0f * eps);
                maxGradErr = Math.Max(maxGradErr, MathF.Abs(dKAnalytic[idx] - num));
            }
            Assert.True(maxGradErr < 1e-3f, $"YaRN ApplyRopeBackward gradient mismatch: maxErr={maxGradErr}");

            // Parity between ReferenceTransformerEvaluator (on exact dequantized GLTB weights) and GltbGpuRunner
            string? gpu = TryGetPreferredGpuQuery();
            if (gpu != null)
            {
                string gltbPath = Path.Combine(tmpDir, "yarn_test.gltb");
                WriteSyntheticGltbFromSource(yarnSrc, gltbPath, GltbTensorKind.Q8_0Aligned, GltbTensorKind.Q8_0Aligned, ltbRank: 32);
                using var runner = GltbGpuRunner.Load(gltbPath, gpu, maxSeqLen: 64, KvCacheMode.Fp16);
                using var gltbSrc = new GltbDequantSource(gltbPath);
                using var gltbRef = new ReferenceTransformerEvaluator(gltbSrc);
                float[] refAll = gltbRef.ComputeSequenceLogits(tokens);
                ReadOnlySpan<float> refLast = refAll.AsSpan((tokens.Length - 1) * yarnSrc.Config.VocabSize, yarnSrc.Config.VocabSize);

                float[] gpuLast = new float[yarnSrc.Config.VocabSize];
                for (int t = 0; t < tokens.Length; t++)
                    runner.ForwardToken(tokens[t], t, gpuLast, computeLogits: t == tokens.Length - 1);

                float maxGpuVsRef = 0.0f;
                for (int v = 0; v < gpuLast.Length; v++)
                    maxGpuVsRef = Math.Max(maxGpuVsRef, MathF.Abs(gpuLast[v] - refLast[v]));
                Assert.True(maxGpuVsRef < 0.05f, $"YaRN GPU vs Reference last-token logit maxDiff={maxGpuVsRef}");
            }
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    // 2. GAP-02: HeadDim > 512 and invalid GQA head ratios fail fast
    [Fact]
    [Trait("Hardware", "Gpu")]
    public void Gpu_AttentionGqa_RejectsHeadDimOver512_AndInvalidGqaRatio()
    {
        string? gpu = TryGetPreferredGpuQuery();
        if (gpu == null) return;

        string tmpDir = Path.Combine(Path.GetTempPath(), "gltb_t5_gqa_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            static void WriteMinimalWithCfg(string path, int heads, int kvHeads, int headDim)
            {
                int hidden = Math.Max(heads * headDim, 8);
                using var writer = new GltbWriter(path);
                writer.WriteFloatTensor(CanonicalNames.TokenEmbd, 4, hidden, new float[4 * hidden]);
                writer.WriteFloatTensor(CanonicalNames.OutputNorm, hidden, 1, new float[hidden]);
                writer.Finish(new GltbModelConfig
                {
                    Architecture = GltbArchitecture.Llama,
                    ModelName = "bad-gqa",
                    VocabSize = 4,
                    HiddenSize = hidden,
                    IntermediateSize = hidden,
                    NumLayers = 1,
                    NumAttentionHeads = heads,
                    NumKeyValueHeads = kvHeads,
                    HeadDim = headDim,
                    MaxPositionEmbeddings = 16,
                    TiedEmbeddings = true,
                    EmbedQuantKind = GltbTensorKind.F32,
                    LmHeadQuantKind = GltbTensorKind.F32
                }, CreateTinyTokenizer(4));
            }

            string badHeadDimPath = Path.Combine(tmpDir, "hd520.gltb");
            WriteMinimalWithCfg(badHeadDimPath, heads: 1, kvHeads: 1, headDim: 520);
            Assert.Throws<NotSupportedException>(() => GltbGpuRunner.Load(badHeadDimPath, gpu, maxSeqLen: 16));

            string badRatioPath = Path.Combine(tmpDir, "ratio5_2.gltb");
            WriteMinimalWithCfg(badRatioPath, heads: 5, kvHeads: 2, headDim: 8);
            Assert.Throws<InvalidDataException>(() => GltbGpuRunner.Load(badRatioPath, gpu, maxSeqLen: 16));

            string invertedRatioPath = Path.Combine(tmpDir, "ratio2_4.gltb");
            WriteMinimalWithCfg(invertedRatioPath, heads: 2, kvHeads: 4, headDim: 8);
            Assert.Throws<InvalidDataException>(() => GltbGpuRunner.Load(invertedRatioPath, gpu, maxSeqLen: 16));

            // Direct D3D12LittleBitBackend dispatch guard check
            using var backend = new D3D12LittleBitBackend(gpu);
            using var dummy = backend.CreateBuffer(64);
            Assert.Throws<NotSupportedException>(() =>
                backend.DispatchAttentionGqa(KvCacheMode.Fp16, dummy, dummy, dummy, dummy, nHeadsQ: 2, nHeadsKv: 2, headDim: 520, maxSeqLen: 16, pos: 0, attnScale: 0.1f));
            Assert.Throws<InvalidDataException>(() =>
                backend.DispatchAttentionGqa(KvCacheMode.Fp16, dummy, dummy, dummy, dummy, nHeadsQ: 5, nHeadsKv: 2, headDim: 8, maxSeqLen: 16, pos: 0, attnScale: 0.1f));
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    // 3. GAP-03: GPU encoder rejects NaN/Inf weights and invalid/non-finite columnScales
    [Fact]
    [Trait("Hardware", "Gpu")]
    public void Encoder_GpuPath_RejectsNonFiniteWeightsAndColumnScales()
    {
        string? gpu = TryGetPreferredGpuQuery();
        if (gpu == null) return;

        using var backend = new D3D12LittleBitBackend(gpu);
        using var encoder = new LittleBit2GpuEncoder(backend);
        const int rows = 256;
        const int cols = 256;
        var opts = new EncoderOptions { TargetBpw = 1.0, UseGpu = true, AdmmIterations = 1, JointItqIterations = 2 };

        float[] wNan = MakeDeterministicArray(rows * cols, 42, 0.5f);
        wNan[5] = float.NaN;
        Assert.Throws<ArgumentException>(() => encoder.EncodeMatrix("w_nan", wNan, rows, cols, opts));

        float[] wInf = MakeDeterministicArray(rows * cols, 42, 0.5f);
        wInf[5] = float.PositiveInfinity;
        Assert.Throws<ArgumentException>(() => encoder.EncodeMatrix("w_inf", wInf, rows, cols, opts));

        float[] wFinite = MakeDeterministicArray(rows * cols, 42, 0.5f);
        float[] colNan = Enumerable.Repeat(1.0f, cols).ToArray();
        colNan[3] = float.NaN;
        Assert.Throws<ArgumentException>(() => encoder.EncodeMatrix("col_nan", wFinite, rows, cols, opts, colNan));

        float[] colNeg = Enumerable.Repeat(1.0f, cols).ToArray();
        colNeg[4] = -1.0f;
        Assert.Throws<ArgumentException>(() => encoder.EncodeMatrix("col_neg", wFinite, rows, cols, opts, colNeg));
    }

    // 4. GAP-04: D3D12EncoderBackend recovers cleanly after AbortBatch / exception between BeginBatch and EndBatch
    [Fact]
    [Trait("Hardware", "Gpu")]
    public void Gpu_EncoderBackend_BatchStateRecoversAfterExceptionInBatch()
    {
        string? gpu = TryGetPreferredGpuQuery();
        if (gpu == null) return;

        using var backend = new D3D12LittleBitBackend(gpu);
        using var enc = new D3D12EncoderBackend(backend.ComputeDevice);

        float[] data = Enumerable.Repeat(3.0f, 64).ToArray();
        using var buf = enc.UploadFloats(data);

        enc.BeginBatch();
        try
        {
            enc.ZeroU32InBatch(buf, 64);
            // Calling synchronous download inside an open batch throws InvalidOperationException
            Assert.Throws<InvalidOperationException>(() => enc.DownloadFloats(buf, data));
            throw new InvalidOperationException("Simulated mid-batch failure.");
        }
        catch (InvalidOperationException)
        {
            enc.AbortBatch();
        }

        // Subsequent batch must succeed without "batch is already open" or poisoned command list
        enc.BeginBatch();
        enc.ZeroU32InBatch(buf, 64);
        enc.EndBatch(wait: true);

        float[] verify = new float[64];
        enc.DownloadFloats(buf, verify);
        Assert.All(verify, v => Assert.Equal(0.0f, v));
    }

    // 5. GAP-05: AdmmCoordDescentGlobal (rank > 6144) completes fast without hang/TDR and produces valid finite parity
    [Fact]
    [Trait("Hardware", "Gpu")]
    public void Encoder_AdmmGlobalThreshold_RankAbove6144_CompletesFastWithFiniteParity()
    {
        string? gpu = TryGetPreferredGpuQuery();
        if (gpu == null) return;

        using var backend = new D3D12LittleBitBackend(gpu);
        using var encoder = new LittleBit2GpuEncoder(backend);

        const int rows = 6272;
        const int cols = 6272;
        float[] weights = MakeDeterministicArray(rows * cols, 555, 0.05f);

        var sw = Stopwatch.StartNew();
        var (tensor, report) = encoder.EncodeMatrix("admm_global.weight", weights, rows, cols, new EncoderOptions
        {
            TargetBpw = 1.97,
            ExplicitRank = 6150,
            UseResidualCompensation = false,
            JointItqIterations = 0,
            AdmmIterations = 1,
            SvdOversampling = 0,
            UseFastGpuPolarSqrtInit = true,
            UseGpu = true
        });
        sw.Stop();

        Assert.True(sw.Elapsed < TimeSpan.FromSeconds(45), $"AdmmCoordDescentGlobal took {sw.Elapsed.TotalSeconds:F1}s (expected < 45s).");
        Assert.Equal(6150, tensor.Primary.Rank);
        Assert.True(double.IsFinite(report.RelativeFrobeniusError) && report.RelativeFrobeniusError >= 0.0 && report.RelativeFrobeniusError < 1.0,
            $"Invalid relative Frobenius error: {report.RelativeFrobeniusError}");
    }

    // 6. GAP-08: ReferenceTransformerEvaluator.GenerateGreedy validates prompt length vs MaxPositionEmbeddings upfront
    [Fact]
    public void Training_GenerateGreedy_HandlesPromptLongerThanMaxPositionEmbeddings()
    {
        using var src = CreateTransformerSource(seed: 108, maxPos: 4);
        using var evaluator = new ReferenceTransformerEvaluator(src);
        var tok = new SimpleBpeTokenizer(src.Tokenizer, src.Config);

        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            evaluator.GenerateGreedy("t3 t4 t5 t6 t7 t8 t9 t10", tok, maxTokens: 4));
        Assert.Contains("MaxPositionEmbeddings", ex.Message, StringComparison.Ordinal);

        // Prompt exactly equal to maxPos with maxTokens > 0 also fails cleanly upfront
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            evaluator.GenerateGreedy("t3 t4 t5 t6", tok, maxTokens: 2));
    }

    // 7. GAP-06 & GAP-14: QatDistillationTrainer UseGpuGemm parity, SteMode coverage, and TopBlocksLogitKl > 1
    [Fact]
    [Trait("Hardware", "Gpu")]
    public void Training_QatDistillation_GpuGemm_AndSteModes_AndTopBlocksKl()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "gltb_t5_qat_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            using var src = CreateTransformerSource(seed: 202, numLayers: 3, vocab: 32, hidden: 64, inter: 128, heads: 4, kvHeads: 2, maxPos: 64);
            var calSeqs = new List<int[]> { new[] { 1, 3, 4, 5, 6, 7, 8, 9 } };
            var initEnc = new EncoderOptions { TargetBpw = 1.0, UseGpu = false, AdmmIterations = 1, JointItqIterations = 4, Seed = 42 };

            // TopBlocksLogitKl = 2 vs TopBlocksLogitKl = 1 must produce different updates on block nLayers - 2 (layer 1)
            string kl1Dir = Path.Combine(tmpDir, "kl1");
            string kl2Dir = Path.Combine(tmpDir, "kl2");
            var repKl1 = QatDistillationTrainer.TrainAndExport(src, kl1Dir, new QatDistillationOptions
            {
                Mode = QatTrainingMode.StreamedBlockWise,
                Steps = 3,
                WarmupSteps = 0,
                TopBlocksLogitKl = 1,
                KdAlpha = 0.5f,
                UseGpuGemm = false,
                CalibrationTokenSequences = calSeqs,
                InitEncoderOptions = initEnc
            });
            var repKl2 = QatDistillationTrainer.TrainAndExport(src, kl2Dir, new QatDistillationOptions
            {
                Mode = QatTrainingMode.StreamedBlockWise,
                Steps = 3,
                WarmupSteps = 0,
                TopBlocksLogitKl = 2,
                KdAlpha = 0.5f,
                UseGpuGemm = false,
                CalibrationTokenSequences = calSeqs,
                InitEncoderOptions = initEnc
            });

            Assert.Equal(3, repKl2.LayerReports.Count);
            Assert.NotEqual(repKl1.LayerReports[1].FinalLoss, repKl2.LayerReports[1].FinalLoss);

            // SteMode.TanhApprox and SteMode.Unbounded finite training
            foreach (SteMode ste in new[] { SteMode.TanhApprox, SteMode.Unbounded })
            {
                string steDir = Path.Combine(tmpDir, "ste_" + ste);
                var repSte = QatDistillationTrainer.TrainAndExport(src, steDir, new QatDistillationOptions
                {
                    Mode = QatTrainingMode.StreamedBlockWise,
                    SteMode = ste,
                    Steps = 3,
                    UseGpuGemm = false,
                    CalibrationTokenSequences = calSeqs,
                    InitEncoderOptions = initEnc
                });
                Assert.True(double.IsFinite(repSte.FinalLoss));
            }

            // UseGpuGemm parity vs CPU
            string? gpu = TryGetPreferredGpuQuery();
            if (gpu != null)
            {
                using var backend = new D3D12LittleBitBackend(gpu);
                string cpuDir = Path.Combine(tmpDir, "gemm_cpu");
                string gpuDir = Path.Combine(tmpDir, "gemm_gpu");
                var repCpu = QatDistillationTrainer.TrainAndExport(src, cpuDir, new QatDistillationOptions
                {
                    Mode = QatTrainingMode.StreamedBlockWise,
                    Steps = 4,
                    UseGpuGemm = false,
                    CalibrationTokenSequences = calSeqs,
                    InitEncoderOptions = initEnc
                });
                var repGpu = QatDistillationTrainer.TrainAndExport(src, gpuDir, new QatDistillationOptions
                {
                    Mode = QatTrainingMode.StreamedBlockWise,
                    Steps = 4,
                    UseGpuGemm = true,
                    CalibrationTokenSequences = calSeqs,
                    InitEncoderOptions = initEnc
                }, backend);

                Assert.True(double.IsFinite(repGpu.FinalLoss));
                double diff = Math.Abs(repCpu.FinalLoss - repGpu.FinalLoss);
                Assert.True(diff < 1e-2, $"UseGpuGemm vs CPU FinalLoss mismatch: cpu={repCpu.FinalLoss}, gpu={repGpu.FinalLoss}");
            }
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    // 8. GAP-07: UseFastGpuPolarSqrtInit across square, tall, and wide matrices matches GPU SVD
    [Fact]
    [Trait("Hardware", "Gpu")]
    public void Encoder_FastGpuPolarSqrtInit_SquareTallWide_MatchesSvd()
    {
        string? gpu = TryGetPreferredGpuQuery();
        if (gpu == null) return;

        using var backend = new D3D12LittleBitBackend(gpu);
        using var encoder = new LittleBit2GpuEncoder(backend);

        foreach (var (rows, cols) in new[] { (256, 256), (512, 256), (256, 512) })
        {
            float[] w = MakeDeterministicArray(rows * cols, 800 + rows + cols, 0.25f);
            var (tSvd, rSvd) = encoder.EncodeMatrix("svd", w, rows, cols, new EncoderOptions
            {
                TargetBpw = 0.75,
                SvdOversampling = 0,
                UseFastGpuPolarSqrtInit = false,
                JointItqIterations = 5,
                AdmmIterations = 1,
                UseGpu = true
            });
            var (tPolar, rPolar) = encoder.EncodeMatrix("polar", w, rows, cols, new EncoderOptions
            {
                TargetBpw = 0.75,
                SvdOversampling = 0,
                UseFastGpuPolarSqrtInit = true,
                JointItqIterations = 5,
                AdmmIterations = 1,
                UseGpu = true
            });

            Assert.True(double.IsFinite(rPolar.RelativeFrobeniusError));
            Assert.All(tPolar.Primary.RowScales, h => Assert.True(float.IsFinite((float)h)));
            double delta = Math.Abs(rPolar.RelativeFrobeniusError - rSvd.RelativeFrobeniusError);
            Assert.True(delta <= 0.02, $"FastGpuPolarSqrtInit vs SVD error delta {delta:F4} > 0.02 for {rows}x{cols}");
        }
    }

    // 9. GAP-09: GpuQuantBlocks boundary rows <= 0 and non-finite inputs
    [Fact]
    public void Format_GpuQuantBlocks_BoundaryRowsAndNonFiniteValues()
    {
        float[] valid = new float[32];
        byte[] dummy = new byte[64];

        var exQ8 = Assert.Throws<ArgumentOutOfRangeException>(() => GpuQuantBlocks.QuantizeQ8_0Aligned(valid, 0, 32));
        Assert.Equal("rows", exQ8.ParamName);
        Assert.Throws<ArgumentOutOfRangeException>(() => GpuQuantBlocks.QuantizeQ8_0Aligned(valid, -1, 32));

        var exDQ8 = Assert.Throws<ArgumentOutOfRangeException>(() => GpuQuantBlocks.DequantizeQ8_0Aligned(dummy, 0, 32, valid));
        Assert.Equal("rows", exDQ8.ParamName);
        Assert.Throws<ArgumentOutOfRangeException>(() => GpuQuantBlocks.DequantizeQ8_0Aligned(dummy, -1, 32, valid));

        var exQ4 = Assert.Throws<ArgumentOutOfRangeException>(() => GpuQuantBlocks.QuantizeQ4_0Aligned(valid, 0, 32));
        Assert.Equal("rows", exQ4.ParamName);
        Assert.Throws<ArgumentOutOfRangeException>(() => GpuQuantBlocks.QuantizeQ4_0Aligned(valid, -1, 32));

        var exDQ4 = Assert.Throws<ArgumentOutOfRangeException>(() => GpuQuantBlocks.DequantizeQ4_0Aligned(dummy, 0, 32, valid));
        Assert.Equal("rows", exDQ4.ParamName);
        Assert.Throws<ArgumentOutOfRangeException>(() => GpuQuantBlocks.DequantizeQ4_0Aligned(dummy, -1, 32, valid));

        float[] withInf = Enumerable.Repeat(1.0f, 32).ToArray();
        withInf[0] = float.PositiveInfinity;
        Assert.Throws<ArgumentException>(() => GpuQuantBlocks.QuantizeQ8_0Aligned(withInf, 1, 32));
        Assert.Throws<ArgumentException>(() => GpuQuantBlocks.QuantizeQ4_0Aligned(withInf, 1, 32));

        float[] withNaN = Enumerable.Repeat(1.0f, 32).ToArray();
        withNaN[0] = float.NaN;
        Assert.Throws<ArgumentException>(() => GpuQuantBlocks.QuantizeQ8_0Aligned(withNaN, 1, 32));
        Assert.Throws<ArgumentException>(() => GpuQuantBlocks.QuantizeQ4_0Aligned(withNaN, 1, 32));
    }

    // 10. GAP-10: GltbReader & GltbWriter validation on corrupt headers, short payloads, duplicate names
    [Fact]
    public void Format_GltbReaderAndWriter_RejectsCorruptMetadataAndShortPayloads()
    {
        static MemoryStream BuildRaw(string json, int payloadBytes = 64)
        {
            byte[] jb = Encoding.UTF8.GetBytes(json);
            var ms = new MemoryStream();
            Span<byte> hdr = stackalloc byte[GltbWriter.DataAlignment];
            hdr.Clear();
            BinaryPrimitives.WriteUInt32LittleEndian(hdr[..4], GltbWriter.Magic);
            BinaryPrimitives.WriteUInt32LittleEndian(hdr.Slice(4, 4), GltbWriter.Version);
            BinaryPrimitives.WriteUInt64LittleEndian(hdr.Slice(8, 8), (ulong)(GltbWriter.DataAlignment + payloadBytes));
            BinaryPrimitives.WriteUInt64LittleEndian(hdr.Slice(16, 8), (ulong)jb.Length);
            BinaryPrimitives.WriteUInt64LittleEndian(hdr.Slice(24, 8), GltbWriter.DataAlignment);
            ms.Write(hdr);
            if (payloadBytes > 0) ms.Write(new byte[payloadBytes]);
            ms.Write(jb);
            ms.Seek(0, SeekOrigin.Begin);
            return ms;
        }

        // Duplicate tensor names
        const string dupJson = """
        {"Config":{},"Tokenizer":{},"Tensors":[
          {"Name":"t1","Kind":5,"Rows":2,"Cols":2,"ByteOffset":64,"ByteLength":16},
          {"Name":"t1","Kind":5,"Rows":2,"Cols":2,"ByteOffset":64,"ByteLength":16}
        ]}
        """;
        using (var ms = BuildRaw(dupJson))
            Assert.Throws<InvalidDataException>(() => new GltbReader(ms, leaveOpen: true));

        // Short payload on F32 (Kind=5) and F16 (Kind=4)
        const string shortF32 = """
        {"Config":{},"Tokenizer":{},"Tensors":[{"Name":"t1","Kind":5,"Rows":4,"Cols":4,"ByteOffset":64,"ByteLength":4}]}
        """;
        using (var ms = BuildRaw(shortF32))
        {
            using var r = new GltbReader(ms, leaveOpen: true);
            Assert.Throws<InvalidDataException>(() => r.ReadFloatTensor("t1"));
        }

        const string shortF16 = """
        {"Config":{},"Tokenizer":{},"Tensors":[{"Name":"t1","Kind":4,"Rows":4,"Cols":4,"ByteOffset":64,"ByteLength":4}]}
        """;
        using (var ms = BuildRaw(shortF16))
        {
            using var r = new GltbReader(ms, leaveOpen: true);
            Assert.Throws<InvalidDataException>(() => r.ReadFloatTensor("t1"));
        }

        // Zero structural dimensions
        using (var ms = BuildRaw("""{"Config":{"VocabSize":0},"Tokenizer":{},"Tensors":[]}"""))
            Assert.Throws<InvalidDataException>(() => new GltbReader(ms, leaveOpen: true));
        using (var ms = BuildRaw("""{"Config":{"NumAttentionHeads":0},"Tokenizer":{},"Tensors":[]}"""))
            Assert.Throws<InvalidDataException>(() => new GltbReader(ms, leaveOpen: true));

        // GltbWriter payload mismatch
        using var wMs = new MemoryStream();
        using var writer = new GltbWriter(wMs, leaveOpen: true);
        Assert.Throws<ArgumentException>(() => writer.WriteTensor("t", GltbTensorKind.F32, 4, 4, new byte[4]));
    }

    // 11. GAP-11 & GAP-12: GGUF & Safetensors malformed headers vs valid multi-dtype/sharded decoding
    [Fact]
    public void IO_GgufAndSafetensors_AdversarialMalformedFiles()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "gltb_t5_io_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            // Malformed Safetensors offsets
            static string WriteSafetensors(string path, string headerJson, byte[] payload)
            {
                byte[] hb = Encoding.UTF8.GetBytes(headerJson);
                using var fs = File.Create(path);
                Span<byte> len = stackalloc byte[8];
                BinaryPrimitives.WriteUInt64LittleEndian(len, (ulong)hb.Length);
                fs.Write(len);
                fs.Write(hb);
                fs.Write(payload);
                return path;
            }

            static string CreateMalformedSafetensorsDir(string root, string name, string headerJson, byte[] payload)
            {
                string dir = Path.Combine(root, name);
                Directory.CreateDirectory(dir);
                File.WriteAllText(Path.Combine(dir, "config.json"), """
                {"architectures":["LlamaForCausalLM"],"vocab_size":4,"hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1}
                """);
                WriteSafetensors(Path.Combine(dir, "model.safetensors"), headerJson, payload);
                return dir;
            }

            string invOrder = CreateMalformedSafetensorsDir(tmpDir, "st_inv",
                """{"model.embed_tokens.weight":{"dtype":"F32","shape":[4,4],"data_offsets":[100,50]}}""", new byte[128]);
            Assert.Throws<InvalidDataException>(() => new SafetensorsModelSource(invOrder));

            string negOff = CreateMalformedSafetensorsDir(tmpDir, "st_neg",
                """{"model.embed_tokens.weight":{"dtype":"F32","shape":[4,4],"data_offsets":[-10,20]}}""", new byte[128]);
            Assert.Throws<InvalidDataException>(() => new SafetensorsModelSource(negOff));

            string oobOff = CreateMalformedSafetensorsDir(tmpDir, "st_oob",
                """{"model.embed_tokens.weight":{"dtype":"F32","shape":[4,4],"data_offsets":[0,999999]}}""", new byte[64]);
            Assert.Throws<InvalidDataException>(() => new SafetensorsModelSource(oobOff));

            string shortOff = CreateMalformedSafetensorsDir(tmpDir, "st_short",
                """{"model.embed_tokens.weight":{"dtype":"F32","shape":[4,4],"data_offsets":[0,4]}}""", new byte[64]);
            Assert.Throws<InvalidDataException>(() => new SafetensorsModelSource(shortOff));

            // Valid Safetensors multi-dtype (F16, BF16, F64, 1D) + sharded index.json
            string validDir = Path.Combine(tmpDir, "valid_hf");
            Directory.CreateDirectory(validDir);
            File.WriteAllText(Path.Combine(validDir, "config.json"), """
            {
              "architectures":["LlamaForCausalLM"],
              "vocab_size":4,
              "hidden_size":4,
              "intermediate_size":8,
              "num_hidden_layers":1,
              "num_attention_heads":1,
              "num_key_value_heads":1,
              "max_position_embeddings":16
            }
            """);
            File.WriteAllText(Path.Combine(validDir, "tokenizer.json"), """
            {
              "model":{"type":"BPE","vocab":{"<unk>":0,"a":1,"b":2,"c":3},"merges":[]}
            }
            """);

            byte[] f16Bytes = new byte[4 * 4 * 2];
            for (int i = 0; i < 16; i++)
                BinaryPrimitives.WriteHalfLittleEndian(f16Bytes.AsSpan(i * 2, 2), (Half)(i * 0.25f));

            byte[] bf16Bytes = new byte[4 * 2];
            for (int i = 0; i < 4; i++)
            {
                ushort bf = (ushort)(BitConverter.SingleToUInt32Bits(1.5f + i) >> 16);
                BinaryPrimitives.WriteUInt16LittleEndian(bf16Bytes.AsSpan(i * 2, 2), bf);
            }

            byte[] f64Bytes = new byte[2 * 2 * 8];
            for (int i = 0; i < 4; i++)
                BinaryPrimitives.WriteDoubleLittleEndian(f64Bytes.AsSpan(i * 8, 8), -0.5 + i);

            byte[] shard1Payload = f16Bytes.Concat(bf16Bytes).ToArray();
            string shard1Hdr = $"{{\"model.embed_tokens.weight\":{{\"dtype\":\"F16\",\"shape\":[4,4],\"data_offsets\":[0,{f16Bytes.Length}]}},\"model.norm.weight\":{{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[{f16Bytes.Length},{shard1Payload.Length}]}}}}";
            WriteSafetensors(Path.Combine(validDir, "model-00001-of-00002.safetensors"), shard1Hdr, shard1Payload);

            string shard2Hdr = $"{{\"model.layers.0.self_attn.q_proj.weight\":{{\"dtype\":\"F64\",\"shape\":[2,2],\"data_offsets\":[0,{f64Bytes.Length}]}}}}";
            WriteSafetensors(Path.Combine(validDir, "model-00002-of-00002.safetensors"), shard2Hdr, f64Bytes);

            File.WriteAllText(Path.Combine(validDir, "model.safetensors.index.json"), """
            {
              "weight_map":{
                "model.embed_tokens.weight":"model-00001-of-00002.safetensors",
                "model.norm.weight":"model-00001-of-00002.safetensors",
                "model.layers.0.self_attn.q_proj.weight":"model-00002-of-00002.safetensors"
              }
            }
            """);

            using (var st = new SafetensorsModelSource(validDir))
            {
                float[] emb = st.ReadTensorF32(CanonicalNames.TokenEmbd);
                Assert.Equal(16, emb.Length);
                Assert.Equal(0.75f, emb[3], precision: 3);

                float[] norm = st.ReadTensorF32(CanonicalNames.OutputNorm);
                Assert.Equal(4, norm.Length);
                Assert.Equal(2.5f, norm[1], precision: 2);

                float[] extra = st.ReadTensorF32(CanonicalNames.LayerAttnQ(0));
                Assert.Equal([-0.5f, 0.5f, 1.5f, 2.5f], extra);
            }

            // Malformed GGUF: unaligned Q8_0 cols, unaligned Q4_K cols, NaN metadata
            string badQ8Gguf = WriteSyntheticGguf(
                Path.Combine(tmpDir, "bad_q8.gguf"),
                version: 3,
                "blk.0.attn_q.weight",
                ggmlType: 8, // Q8_0
                dims: [40, 1], // cols=40 (% 32 != 0)
                tensorData: new byte[64],
                extraKv: null);
            using (var g = new GgufModelSource(badQ8Gguf))
                Assert.Throws<InvalidDataException>(() => _ = g.ReadTensorF32(CanonicalNames.LayerAttnQ(0)));

            string badQ4kGguf = WriteSyntheticGguf(
                Path.Combine(tmpDir, "bad_q4k.gguf"),
                version: 3,
                "blk.0.attn_q.weight",
                ggmlType: 12, // Q4_K
                dims: [300, 1], // cols=300 (% 256 != 0)
                tensorData: new byte[256],
                extraKv: null);
            using (var g = new GgufModelSource(badQ4kGguf))
                Assert.Throws<InvalidDataException>(() => _ = g.ReadTensorF32(CanonicalNames.LayerAttnQ(0)));

            string nanMetaGguf = WriteSyntheticGguf(
                Path.Combine(tmpDir, "nan_meta.gguf"),
                version: 3,
                "token_embd.weight",
                ggmlType: 0,
                dims: [4, 4],
                tensorData: new byte[64],
                extraKv: ("llama.rope.scaling.factor", float.NaN));
            Assert.Throws<InvalidDataException>(() => new GgufModelSource(nanMetaGguf));

            string nanEpsGguf = WriteSyntheticGguf(
                Path.Combine(tmpDir, "nan_eps.gguf"),
                version: 3,
                "token_embd.weight",
                ggmlType: 0,
                dims: [4, 4],
                tensorData: new byte[64],
                extraKv: ("llama.attention.layer_norm_rms_epsilon", float.NaN));
            Assert.Throws<InvalidDataException>(() => new GgufModelSource(nanEpsGguf));
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    // 12. GAP-15: GGUF v2 and v3 K-quant dequantization parity (Q4_K, Q5_K, Q6_K)
    [Fact]
    public void IO_GgufKQuantDequantParity_Q4K_Q5K_Q6K()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "gltb_t5_kquant_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            // Q4_K block (144 bytes): d(2) dmin(2) scales(12) qs(128)
            byte[] q4k = new byte[144];
            BinaryPrimitives.WriteHalfLittleEndian(q4k.AsSpan(0, 2), (Half)0.5f);
            BinaryPrimitives.WriteHalfLittleEndian(q4k.AsSpan(2, 2), (Half)0.25f);
            for (int i = 0; i < 12; i++) q4k[4 + i] = (byte)((i * 7 + 3) & 0xFF);
            for (int i = 0; i < 128; i++) q4k[16 + i] = (byte)(((i & 0xF) << 4) | ((i + 5) & 0xF));

            float[] refQ4k = ReferenceDequantizeQ4K(q4k);
            string q4kPath = WriteSyntheticGguf(Path.Combine(tmpDir, "q4k_v2.gguf"), version: 2, "blk.0.attn_q.weight", ggmlType: 12, dims: [256, 1], q4k, null);
            using (var g = new GgufModelSource(q4kPath))
            {
                float[] actual = g.ReadTensorF32(CanonicalNames.LayerAttnQ(0));
                Assert.Equal(256, actual.Length);
                for (int i = 0; i < 256; i++)
                    Assert.Equal(refQ4k[i], actual[i], precision: 4);
            }

            // Q5_K block (176 bytes): d(2) dmin(2) scales(12) qh(32) qs(128)
            byte[] q5k = new byte[176];
            BinaryPrimitives.WriteHalfLittleEndian(q5k.AsSpan(0, 2), (Half)0.5f);
            BinaryPrimitives.WriteHalfLittleEndian(q5k.AsSpan(2, 2), (Half)0.125f);
            for (int i = 0; i < 12; i++) q5k[4 + i] = (byte)((i * 5 + 9) & 0xFF);
            for (int i = 0; i < 32; i++) q5k[16 + i] = (byte)(i * 13);
            for (int i = 0; i < 128; i++) q5k[48 + i] = (byte)((i * 17) & 0xFF);

            float[] refQ5k = ReferenceDequantizeQ5K(q5k);
            string q5kPath = WriteSyntheticGguf(Path.Combine(tmpDir, "q5k_v3.gguf"), version: 3, "blk.0.attn_q.weight", ggmlType: 13, dims: [256, 1], q5k, null);
            using (var g = new GgufModelSource(q5kPath))
            {
                float[] actual = g.ReadTensorF32(CanonicalNames.LayerAttnQ(0));
                Assert.Equal(256, actual.Length);
                for (int i = 0; i < 256; i++)
                    Assert.Equal(refQ5k[i], actual[i], precision: 4);
            }

            // Q6_K block (210 bytes): ql(128) qh(64) scales(16 signed int8) d(2)
            byte[] q6k = new byte[210];
            for (int i = 0; i < 128; i++) q6k[i] = (byte)((i * 11 + 1) & 0xFF);
            for (int i = 0; i < 64; i++) q6k[128 + i] = (byte)((i * 23 + 7) & 0xFF);
            for (int i = 0; i < 16; i++) q6k[192 + i] = (byte)(sbyte)(i - 8);
            BinaryPrimitives.WriteHalfLittleEndian(q6k.AsSpan(208, 2), (Half)0.25f);

            float[] refQ6k = ReferenceDequantizeQ6K(q6k);
            string q6kPath = WriteSyntheticGguf(Path.Combine(tmpDir, "q6k_v3.gguf"), version: 3, "blk.0.attn_q.weight", ggmlType: 14, dims: [256, 1], q6k, null);
            using (var g = new GgufModelSource(q6kPath))
            {
                float[] actual = g.ReadTensorF32(CanonicalNames.LayerAttnQ(0));
                Assert.Equal(256, actual.Length);
                for (int i = 0; i < 256; i++)
                    Assert.Equal(refQ6k[i], actual[i], precision: 4);
            }
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    // 13. GAP-15: Dense Q8/Q4 GEMV with non-4-aligned cols and Ltb2MatVec with dirty padding bits
    [Fact]
    [Trait("Hardware", "Gpu")]
    public void Gpu_DenseAndLtb2Gemv_NonAlignedColsAndDirtyPaddingBits()
    {
        string? gpu = TryGetPreferredGpuQuery();
        if (gpu == null) return;

        using var backend = new D3D12LittleBitBackend(gpu);
        const int rows = 8;

        foreach (int cols in new[] { 125, 126, 127, 129 })
        {
            float[] w = MakeDeterministicArray(rows * cols, 300 + cols, 0.7f);
            float[] x = MakeDeterministicArray(cols, 400 + cols, 0.9f);

            // Q8_0Aligned
            byte[] q8Bytes = GpuQuantBlocks.QuantizeQ8_0Aligned(w, rows, cols);
            float[] q8Deq = new float[rows * cols];
            GpuQuantBlocks.DequantizeQ8_0Aligned(q8Bytes, rows, cols, q8Deq);
            float[] cpuY8 = new float[rows];
            for (int r = 0; r < rows; r++)
            {
                double s = 0.0;
                for (int c = 0; c < cols; c++) s += q8Deq[r * cols + c] * x[c];
                cpuY8[r] = (float)s;
            }

            using var dW8 = backend.UploadBuffer(q8Bytes);
            using var dX = backend.UploadFloatBuffer(x);
            using var dY8 = backend.CreateBuffer((ulong)rows * sizeof(float));
            backend.BeginCommandList();
            backend.DispatchDenseGemv(GltbTensorKind.Q8_0Aligned, dW8, dX, dY8, rows, cols);
            backend.EndAndSubmit(wait: true);
            float[] gpuY8 = new float[rows];
            backend.DownloadFloats(dY8, gpuY8);
            for (int r = 0; r < rows; r++)
                Assert.True(MathF.Abs(cpuY8[r] - gpuY8[r]) <= 1e-4f, $"Q8 GEMV mismatch at cols={cols} row={r}: cpu={cpuY8[r]} gpu={gpuY8[r]}");

            // Q4_0Aligned
            byte[] q4Bytes = GpuQuantBlocks.QuantizeQ4_0Aligned(w, rows, cols);
            float[] q4Deq = new float[rows * cols];
            GpuQuantBlocks.DequantizeQ4_0Aligned(q4Bytes, rows, cols, q4Deq);
            float[] cpuY4 = new float[rows];
            for (int r = 0; r < rows; r++)
            {
                double s = 0.0;
                for (int c = 0; c < cols; c++) s += q4Deq[r * cols + c] * x[c];
                cpuY4[r] = (float)s;
            }

            using var dW4 = backend.UploadBuffer(q4Bytes);
            using var dY4 = backend.CreateBuffer((ulong)rows * sizeof(float));
            backend.BeginCommandList();
            backend.DispatchDenseGemv(GltbTensorKind.Q4_0Aligned, dW4, dX, dY4, rows, cols);
            backend.EndAndSubmit(wait: true);
            float[] gpuY4 = new float[rows];
            backend.DownloadFloats(dY4, gpuY4);
            for (int r = 0; r < rows; r++)
                Assert.True(MathF.Abs(cpuY4[r] - gpuY4[r]) <= 1e-4f, $"Q4 GEMV mismatch at cols={cols} row={r}: cpu={cpuY4[r]} gpu={gpuY4[r]}");
        }

        // Ltb2 with non-64-aligned dims (rows=36, cols=45, rank=12) and dirty padding bits set to 1
        const int lRows = 36, lCols = 45, lRank = 12;
        float[] lw = MakeDeterministicArray(lRows * lCols, 999, 0.5f);
        var ltb = EncodeExactishLittleBit2(lw, lRows, lCols, lRank, 999);

        // Force all padding bits >= rank in UBits and >= cols in VBits to 1
        ulong dirtyUMask = ~((1UL << lRank) - 1UL);
        for (int r = 0; r < lRows; r++)
            ltb.Primary.UBits[r * ltb.Primary.UStrideWords] |= dirtyUMask;

        ulong dirtyVMask = ~((1UL << lCols) - 1UL);
        for (int k = 0; k < lRank; k++)
            ltb.Primary.VBits[k * ltb.Primary.VStrideWords] |= dirtyVMask;

        float[] lx = MakeDeterministicArray(lCols, 1001, 0.8f);
        float[] cpuLy = new float[lRows];
        LittleBit2Quantizer.MatVecMul(ltb, lx, cpuLy);

        var (dLtbBuf, dLtbMat) = backend.UploadStandaloneMatrix(ltb);
        using (dLtbBuf)
        using (var dLx = backend.UploadFloatBuffer(lx))
        using (var dLz = backend.CreateBuffer((ulong)((lRank + 64) * sizeof(float))))
        using (var dLy = backend.CreateBuffer((ulong)lRows * sizeof(float)))
        {
            backend.BeginCommandList();
            backend.DispatchLtb2MatVec(dLtbMat, dLx, dLz, dLy);
            backend.EndAndSubmit(wait: true);
            float[] gpuLy = new float[lRows];
            backend.DownloadFloats(dLy, gpuLy);
            for (int r = 0; r < lRows; r++)
                Assert.True(MathF.Abs(cpuLy[r] - gpuLy[r]) <= 1e-4f, $"Dirty-padding Ltb2 GEMV mismatch row={r}: cpu={cpuLy[r]} gpu={gpuLy[r]}");
        }
    }

    // 14. GAP-13: VramBudgetGuard rejects negative layers, zero heads, and invalid GQA ratio
    [Fact]
    public void Gpu_VramBudgetGuard_RejectsNegativeLayersAndZeroHeads()
    {
        var desc = new GpuDeviceDescriptor
        {
            AdapterIndex = 0,
            Name = "MockGpu",
            DedicatedVideoMemory = 8UL * 1024 * 1024 * 1024,
            SharedSystemMemory = 16UL * 1024 * 1024 * 1024,
            LiveLocalBudget = 7UL * 1024 * 1024 * 1024
        };
        var baseCfg = new GltbModelConfig
        {
            VocabSize = 32,
            HiddenSize = 64,
            IntermediateSize = 128,
            NumLayers = 2,
            NumAttentionHeads = 4,
            NumKeyValueHeads = 2,
            HeadDim = 16,
            TiedEmbeddings = true
        };

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            VramBudgetGuard.EstimateRequirements(baseCfg with { NumLayers = -1 }, [], desc, 64, KvCacheMode.Fp16));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            VramBudgetGuard.EstimateRequirements(baseCfg with { NumAttentionHeads = 0 }, [], desc, 64, KvCacheMode.Fp16));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            VramBudgetGuard.EstimateRequirements(baseCfg with { NumKeyValueHeads = 0 }, [], desc, 64, KvCacheMode.Fp16));
        Assert.Throws<InvalidDataException>(() =>
            VramBudgetGuard.EstimateRequirements(baseCfg with { NumAttentionHeads = 5, NumKeyValueHeads = 2 }, [], desc, 64, KvCacheMode.Fp16));
    }

    // 15. GAP-16: PackWithBalancedScales / PackWithSignedBalancedScales preserve valid products with tiny/huge balanced factors
    [Fact]
    public void Format_PackWithBalancedScales_PreservesValidSmallFactors()
    {
        const int rows = 8, cols = 8, rank = 4;
        double[] h = Enumerable.Repeat(1e-35, rows).ToArray();
        double[] g = Enumerable.Repeat(1e34, cols).ToArray();
        double[] ell = Enumerable.Repeat(1.0, rank).ToArray();
        ulong[] uBits = Enumerable.Repeat(0xFUL, rows).ToArray();
        ulong[] vBits = Enumerable.Repeat(0xFFUL, rank).ToArray();

        // Expected effective scale product per weight: 1e-35 * 1e34 * 1.0 = 0.1
        MethodInfo mSigned = typeof(LittleBitCheckpointConverter).GetMethod(
            "PackWithSignedBalancedScales",
            BindingFlags.Static | BindingFlags.NonPublic)!;
        var path1 = (LittleBit2Path)mSigned.Invoke(null, [rows, cols, rank, uBits, vBits, h, g, ell])!;
        float eff1 = (float)path1.RowScales[0] * (float)path1.ColScales[0] * (float)path1.LatentScales[0];
        Assert.True(eff1 > 0.05f && eff1 < 0.2f, $"Balanced signed scale collapsed unexpectedly: eff={eff1}");

        MethodInfo mUnsigned = typeof(LittleBit2GpuEncoder).GetMethod(
            "PackWithBalancedScales",
            BindingFlags.Static | BindingFlags.NonPublic)!;
        var path2 = (LittleBit2Path)mUnsigned.Invoke(null, [rows, cols, rank, uBits, vBits, h, g, ell])!;
        float eff2 = (float)path2.RowScales[0] * (float)path2.ColScales[0] * (float)path2.LatentScales[0];
        Assert.True(eff2 > 0.05f && eff2 < 0.2f, $"Balanced scale collapsed unexpectedly: eff={eff2}");
    }

    // 16. GAP-15: ModelQualityEvaluator unit coverage across Coding, Instruct, and Perplexity suites
    [Fact]
    [Trait("Hardware", "Gpu")]
    public void Training_ModelQualityEvaluator_EvaluatesCodingAndInstructSuites()
    {
        string? gpu = TryGetPreferredGpuQuery();
        if (gpu == null) return;

        string tmpDir = Path.Combine(Path.GetTempPath(), "gltb_t5_mqe_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            using var src = CreateTransformerSource(seed: 606, numLayers: 1, vocab: 32, hidden: 32, inter: 64, heads: 4, kvHeads: 2, maxPos: 64);
            string gltbPath = Path.Combine(tmpDir, "mqe.gltb");
            WriteSyntheticGltbFromSource(src, gltbPath, GltbTensorKind.Q8_0Aligned, GltbTensorKind.Q8_0Aligned);

            var customPrompts = new EvalPromptCase[]
            {
                new("coding_unit", EvalSuiteKind.Coding, "t3 t4", "t5", ["t6"], []),
                new("instruct_unit", EvalSuiteKind.Instruct, "t7 t8", null, ["t9"], [])
            };

            var repCoding = ModelQualityEvaluator.Evaluate(gltbPath, null, new ModelEvalOptions
            {
                Suite = EvalSuiteKind.Coding,
                DeviceQuery = gpu,
                MaxSeqLen = 64,
                MaxGenerateTokens = 4,
                CustomPrompts = customPrompts
            });
            Assert.Null(repCoding.Perplexity);
            Assert.Single(repCoding.PromptResults);
            Assert.Equal("coding_unit", repCoding.PromptResults[0].Id);

            var repInstruct = ModelQualityEvaluator.Evaluate(gltbPath, null, new ModelEvalOptions
            {
                Suite = EvalSuiteKind.Instruct,
                DeviceQuery = gpu,
                MaxSeqLen = 64,
                MaxGenerateTokens = 4,
                CustomPrompts = customPrompts
            });
            Assert.Null(repInstruct.Perplexity);
            Assert.Single(repInstruct.PromptResults);
            Assert.Equal("instruct_unit", repInstruct.PromptResults[0].Id);
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    // 17. GAP-17: DispatchLtb2MatVecGroup inserts intra-loop Y barrier when two hybrid dispatches alias the same Y buffer
    [Fact]
    [Trait("Hardware", "Gpu")]
    public void Gpu_Ltb2MatVecGroup_BackToBackAliasedSalientY_DoesNotCorrupt()
    {
        string? gpu = TryGetPreferredGpuQuery();
        if (gpu == null) return;

        using var backend = new D3D12LittleBitBackend(gpu);
        const int rows = 32, cols = 32, rank = 4;

        static LittleBit2Tensor MakeZeroPrimaryTensor(int r, int c, int k)
        {
            int uStride = (k + 63) >> 6;
            int vStride = (c + 63) >> 6;
            var p = new LittleBit2Path(r, c, k, new ulong[r * uStride], new ulong[k * vStride], new Half[r], new Half[c], new Half[k]);
            return new LittleBit2Tensor(r, c, p, null);
        }

        Half[] salW1 = new Half[rows * 1];
        Half[] salW2 = new Half[rows * 1];
        for (int r = 0; r < rows; r++)
        {
            salW1[r] = (Half)(0.5f + r * 0.01f);
            salW2[r] = (Half)(1.25f + r * 0.02f);
        }
        var sal1 = new GltbSalientBlock(rows, GltbTensorKind.F16, [0u], MemoryMarshal.AsBytes(salW1.AsSpan()).ToArray());
        var sal2 = new GltbSalientBlock(rows, GltbTensorKind.F16, [1u], MemoryMarshal.AsBytes(salW2.AsSpan()).ToArray());

        var (buf1, mat1) = backend.UploadStandaloneHybridMatrix(MakeZeroPrimaryTensor(rows, cols, rank), sal1);
        var (buf2, mat2) = backend.UploadStandaloneHybridMatrix(MakeZeroPrimaryTensor(rows, cols, rank), sal2);
        using (buf1)
        using (buf2)
        {
            float[] x = Enumerable.Repeat(2.0f, cols).ToArray();
            x[1] = 3.0f;
            using var dX = backend.UploadFloatBuffer(x);
            using var dZ1 = backend.CreateBuffer((ulong)((rank + 64) * sizeof(float)));
            using var dZ2 = backend.CreateBuffer((ulong)((rank + 64) * sizeof(float)));
            using var dY = backend.UploadFloatBuffer(new float[rows]);

            backend.BeginCommandList();
            backend.DispatchLtb2MatVecGroup([
                new Ltb2MatVecDispatch(mat1, dX, dZ1, dY, AccumulateY: true),
                new Ltb2MatVecDispatch(mat2, dX, dZ2, dY, AccumulateY: true)
            ]);
            backend.EndAndSubmit(wait: true);

            float[] actualY = new float[rows];
            backend.DownloadFloats(dY, actualY);
            for (int r = 0; r < rows; r++)
            {
                float expected = (float)salW1[r] * x[0] + (float)salW2[r] * x[1];
                Assert.True(MathF.Abs(expected - actualY[r]) <= 1e-3f,
                    $"Aliased Y mismatch row={r}: expected={expected} actual={actualY[r]}");
            }
        }
    }

    // 18. R2-01: SafetensorsModelSource and GgufModelSource reject invalid config dimensions & hyperparameters
    [Fact]
    public void IO_SafetensorsAndGguf_RejectInvalidConfigDimensionsAndHyperparameters()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "gltb_t5_r2_01_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            static string MakeSafetensorsDir(string root, string name, string configJson)
            {
                string dir = Path.Combine(root, name);
                Directory.CreateDirectory(dir);
                File.WriteAllText(Path.Combine(dir, "config.json"), configJson);
                byte[] hb = Encoding.UTF8.GetBytes("""{"model.embed_tokens.weight":{"dtype":"F32","shape":[4,4],"data_offsets":[0,64]}}""");
                using var fs = File.Create(Path.Combine(dir, "model.safetensors"));
                Span<byte> len = stackalloc byte[8];
                BinaryPrimitives.WriteUInt64LittleEndian(len, (ulong)hb.Length);
                fs.Write(len);
                fs.Write(hb);
                fs.Write(new byte[64]);
                return dir;
            }

            string[] badConfigs =
            [
                """{"model_type":"llama","vocab_size":4,"hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"rms_norm_eps":-1.0}""",
                """{"model_type":"llama","vocab_size":4,"hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"rope_theta":0.0}""",
                """{"model_type":"llama","vocab_size":4,"hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"rope_scaling":{"type":"yarn","factor":-5.0}}""",
                """{"model_type":"llama","vocab_size":4,"hidden_size":20,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":5,"num_key_value_heads":2}""",
                """{"model_type":"llama","vocab_size":0,"hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1}"""
            ];

            for (int i = 0; i < badConfigs.Length; i++)
            {
                string dir = MakeSafetensorsDir(tmpDir, $"bad_st_{i}", badConfigs[i]);
                Assert.Throws<InvalidDataException>(() => new SafetensorsModelSource(dir));
            }

            static string WriteGgufWithUInt32Kvs(string path, params (string Key, uint Value)[] u32Kvs)
            {
                using var fs = File.Create(path);
                using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: true);

                void WriteStr(string s)
                {
                    byte[] b = Encoding.UTF8.GetBytes(s);
                    bw.Write((ulong)b.Length);
                    bw.Write(b);
                }

                bw.Write(0x46554747u); // "GGUF"
                bw.Write(3u);
                bw.Write(1UL);
                bw.Write((ulong)(1 + u32Kvs.Length));

                WriteStr("general.architecture");
                bw.Write(8u); // STRING
                WriteStr("llama");

                foreach (var (k, v) in u32Kvs)
                {
                    WriteStr(k);
                    bw.Write(4u); // UINT32
                    bw.Write(v);
                }

                WriteStr("token_embd.weight");
                bw.Write(2u);
                bw.Write(4UL);
                bw.Write(4UL);
                bw.Write(0u); // F32
                bw.Write(0UL);

                long pos = fs.Position;
                long pad = (32 - (pos % 32)) % 32;
                for (long p = 0; p < pad; p++) bw.Write((byte)0);
                bw.Write(new byte[64]);
                bw.Flush();
                return path;
            }

            string zeroHiddenGguf = WriteGgufWithUInt32Kvs(
                Path.Combine(tmpDir, "zero_hidden.gguf"),
                ("llama.embedding_length", 0u));
            Assert.Throws<InvalidDataException>(() => new GgufModelSource(zeroHiddenGguf));

            string badGqaGguf = WriteGgufWithUInt32Kvs(
                Path.Combine(tmpDir, "bad_gqa.gguf"),
                ("llama.attention.head_count", 5u),
                ("llama.attention.head_count_kv", 2u));
            Assert.Throws<InvalidDataException>(() => new GgufModelSource(badGqaGguf));
        }
        finally
        {
            if (Directory.Exists(tmpDir)) Directory.Delete(tmpDir, recursive: true);
        }
    }

    // 19. R2-02: GltbReader rejects LittleBit2 entry-vs-payload shape mismatch in ReadLittleBit2Tensor and ReadFloatTensor
    [Fact]
    public void Format_GltbReader_RejectsLittleBit2EntryShapeMismatch()
    {
        float[] weights4x4 = MakeDeterministicArray(16, 42, 0.5f);
        var ltb4x4 = EncodeExactishLittleBit2(weights4x4, rows: 4, cols: 4, rank: 2, seed: 42);
        byte[] payloadBytes = ltb4x4.ToBytes();
        int pad = (GltbWriter.DataAlignment - (payloadBytes.Length % GltbWriter.DataAlignment)) % GltbWriter.DataAlignment;
        ulong paddedLen = (ulong)(payloadBytes.Length + pad);

        string json = $$"""
        {"Config":{"VocabSize":4,"HiddenSize":4,"IntermediateSize":8,"NumLayers":1,"NumAttentionHeads":1,"NumKeyValueHeads":1,"HeadDim":4},"Tokenizer":{},"Tensors":[{"Name":"t","Kind":1,"Rows":2,"Cols":2,"ByteOffset":64,"ByteLength":{{payloadBytes.Length}}}]}
        """;
        byte[] jb = Encoding.UTF8.GetBytes(json);

        using var ms = new MemoryStream();
        Span<byte> hdr = stackalloc byte[GltbWriter.DataAlignment];
        hdr.Clear();
        BinaryPrimitives.WriteUInt32LittleEndian(hdr[..4], GltbWriter.Magic);
        BinaryPrimitives.WriteUInt32LittleEndian(hdr.Slice(4, 4), GltbWriter.Version);
        BinaryPrimitives.WriteUInt64LittleEndian(hdr.Slice(8, 8), (ulong)GltbWriter.DataAlignment + paddedLen);
        BinaryPrimitives.WriteUInt64LittleEndian(hdr.Slice(16, 8), (ulong)jb.Length);
        BinaryPrimitives.WriteUInt64LittleEndian(hdr.Slice(24, 8), GltbWriter.DataAlignment);
        ms.Write(hdr);
        ms.Write(payloadBytes);
        if (pad > 0) ms.Write(new byte[pad]);
        ms.Write(jb);
        ms.Seek(0, SeekOrigin.Begin);

        using var reader = new GltbReader(ms, leaveOpen: true);
        Assert.Throws<InvalidDataException>(() => reader.ReadLittleBit2Tensor("t"));
        Assert.Throws<InvalidDataException>(() => reader.ReadFloatTensor("t"));
    }

    private static string WriteSyntheticGguf(
        string path,
        uint version,
        string tensorName,
        uint ggmlType,
        ulong[] dims,
        byte[] tensorData,
        (string Key, float Value)? extraKv)
    {
        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: true);

        void WriteStr(string s)
        {
            byte[] b = Encoding.UTF8.GetBytes(s);
            bw.Write((ulong)b.Length);
            bw.Write(b);
        }

        void WriteStrKv(string k, string v)
        {
            WriteStr(k);
            bw.Write(8u); // GGUF_TYPE_STRING
            WriteStr(v);
        }

        void WriteF32Kv(string k, float v)
        {
            WriteStr(k);
            bw.Write(6u); // GGUF_TYPE_FLOAT32
            bw.Write(v);
        }

        bw.Write(0x46554747u); // "GGUF"
        bw.Write(version);
        if (version >= 2)
        {
            bw.Write(1UL); // tensorCount
            bw.Write(extraKv.HasValue ? 2UL : 1UL); // kvCount
        }
        else
        {
            bw.Write(1u);
            bw.Write(extraKv.HasValue ? 2u : 1u);
        }

        WriteStrKv("general.architecture", "llama");
        if (extraKv is { } kv)
            WriteF32Kv(kv.Key, kv.Value);

        WriteStr(tensorName);
        bw.Write((uint)dims.Length);
        foreach (ulong d in dims) bw.Write(d);
        bw.Write(ggmlType);
        bw.Write(0UL); // offset

        // Align data section to 32 bytes
        long pos = fs.Position;
        long pad = (32 - (pos % 32)) % 32;
        for (long i = 0; i < pad; i++) bw.Write((byte)0);
        bw.Write(tensorData);
        bw.Flush();
        return path;
    }

    private static void GetScaleMinK4(int j, ReadOnlySpan<byte> q, out byte sc, out byte m)
    {
        if (j < 4)
        {
            sc = (byte)(q[j] & 63);
            m = (byte)(q[j + 4] & 63);
        }
        else
        {
            sc = (byte)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
            m = (byte)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
        }
    }

    private static float[] ReferenceDequantizeQ4K(ReadOnlySpan<byte> block)
    {
        float d = (float)BinaryPrimitives.ReadHalfLittleEndian(block[..2]);
        float dmin = (float)BinaryPrimitives.ReadHalfLittleEndian(block.Slice(2, 2));
        ReadOnlySpan<byte> scales = block.Slice(4, 12);
        ReadOnlySpan<byte> qs = block.Slice(16, 128);
        float[] dst = new float[256];
        int isIdx = 0;
        int outIdx = 0;
        for (int j = 0; j < 128; j += 32)
        {
            GetScaleMinK4(isIdx++, scales, out byte sc1, out byte m1);
            float d1 = d * sc1;
            float min1 = dmin * m1;
            GetScaleMinK4(isIdx++, scales, out byte sc2, out byte m2);
            float d2 = d * sc2;
            float min2 = dmin * m2;
            for (int l = 0; l < 32; l++)
                dst[outIdx++] = d1 * (qs[j + l] & 0xF) - min1;
            for (int l = 0; l < 32; l++)
                dst[outIdx++] = d2 * (qs[j + l] >> 4) - min2;
        }
        return dst;
    }

    private static float[] ReferenceDequantizeQ5K(ReadOnlySpan<byte> block)
    {
        float d = (float)BinaryPrimitives.ReadHalfLittleEndian(block[..2]);
        float dmin = (float)BinaryPrimitives.ReadHalfLittleEndian(block.Slice(2, 2));
        ReadOnlySpan<byte> scales = block.Slice(4, 12);
        ReadOnlySpan<byte> qh = block.Slice(16, 32);
        ReadOnlySpan<byte> qs = block.Slice(48, 128);
        float[] dst = new float[256];
        int isIdx = 0;
        int outIdx = 0;
        byte u1 = 1, u2 = 2;
        for (int j = 0; j < 128; j += 32)
        {
            GetScaleMinK4(isIdx++, scales, out byte sc1, out byte m1);
            float d1 = d * sc1;
            float min1 = dmin * m1;
            GetScaleMinK4(isIdx++, scales, out byte sc2, out byte m2);
            float d2 = d * sc2;
            float min2 = dmin * m2;
            for (int l = 0; l < 32; l++)
            {
                int q = (qs[j + l] & 0xF) + ((qh[l] & u1) != 0 ? 16 : 0);
                dst[outIdx++] = d1 * q - min1;
            }
            for (int l = 0; l < 32; l++)
            {
                int q = (qs[j + l] >> 4) + ((qh[l] & u2) != 0 ? 16 : 0);
                dst[outIdx++] = d2 * q - min2;
            }
            u1 <<= 2;
            u2 <<= 2;
        }
        return dst;
    }

    private static float[] ReferenceDequantizeQ6K(ReadOnlySpan<byte> block)
    {
        ReadOnlySpan<byte> ql = block[..128];
        ReadOnlySpan<byte> qh = block.Slice(128, 64);
        ReadOnlySpan<byte> scales = block.Slice(192, 16);
        float d = (float)BinaryPrimitives.ReadHalfLittleEndian(block.Slice(208, 2));
        float[] dst = new float[256];

        for (int n = 0; n < 256; n += 128)
        {
            int qlOff = n >> 1;
            int qhOff = n >> 2;
            int scOff = n >> 4;
            for (int l = 0; l < 32; l++)
            {
                int isIdx = l >> 4;
                int q1 = ((ql[qlOff + l] & 0xF) | (((qh[qhOff + l] >> 0) & 3) << 4)) - 32;
                int q2 = ((ql[qlOff + l + 32] & 0xF) | (((qh[qhOff + l] >> 2) & 3) << 4)) - 32;
                int q3 = ((ql[qlOff + l] >> 4) | (((qh[qhOff + l] >> 4) & 3) << 4)) - 32;
                int q4 = ((ql[qlOff + l + 32] >> 4) | (((qh[qhOff + l] >> 6) & 3) << 4)) - 32;
                dst[n + l + 0] = d * (sbyte)scales[scOff + isIdx + 0] * q1;
                dst[n + l + 32] = d * (sbyte)scales[scOff + isIdx + 2] * q2;
                dst[n + l + 64] = d * (sbyte)scales[scOff + isIdx + 4] * q3;
                dst[n + l + 96] = d * (sbyte)scales[scOff + isIdx + 6] * q4;
            }
        }
        return dst;
    }
}
