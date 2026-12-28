namespace Glacier.LittleBit.Tests;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Linq;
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

public sealed class R2FormatTrainingTests
{
    private sealed class SyntheticModelSource : IModelSource
    {
        private readonly Dictionary<string, (int Rows, int Cols, float[] Data)> _tensors = new(StringComparer.Ordinal);
        public GltbModelConfig Config { get; }
        public GltbTokenizerData Tokenizer { get; }

        public SyntheticModelSource(GltbModelConfig config, GltbTokenizerData tokenizer)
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

    private static SyntheticModelSource CreateTinyTransformerSource(
        int seed,
        GltbArchitecture arch = GltbArchitecture.Qwen3,
        GltbRopeLayout ropeLayout = GltbRopeLayout.NeoX,
        int numLayers = 2,
        int vocabSize = 48,
        int hidden = 32,
        int inter = 64,
        int heads = 4,
        int kvHeads = 2,
        float outlierScale = 1.0f,
        int[]? outlierCols = null,
        bool includeScores = false)
    {
        var rng = new Random(seed);
        int headDim = hidden / heads;
        int qDim = heads * headDim;
        int kvDim = kvHeads * headDim;
        bool hasQkNorm = arch == GltbArchitecture.Qwen3;
        bool hasQkvBias = arch == GltbArchitecture.Qwen2;

        var cfg = new GltbModelConfig
        {
            Architecture = arch,
            ModelName = $"synth-{arch}",
            VocabSize = vocabSize,
            HiddenSize = hidden,
            IntermediateSize = inter,
            NumLayers = numLayers,
            NumAttentionHeads = heads,
            NumKeyValueHeads = kvHeads,
            HeadDim = headDim,
            MaxPositionEmbeddings = 256,
            RmsNormEps = 1e-6f,
            RopeTheta = 10000.0f,
            RopeFreqScale = 1.0f,
            RopeLayout = ropeLayout,
            HasQkvBias = hasQkvBias,
            HasQkNorm = hasQkNorm,
            TiedEmbeddings = false,
            BosTokenId = 1,
            EosTokenIds = [2]
        };

        string[] tokens = new string[vocabSize];
        float[]? scores = includeScores ? new float[vocabSize] : null;
        tokens[0] = "<unk>";
        tokens[1] = "<s>";
        tokens[2] = "</s>";
        for (int i = 3; i < vocabSize; i++)
        {
            tokens[i] = $"t{i}";
            if (scores != null) scores[i] = -0.1f * i;
        }

        var tok = new GltbTokenizerData
        {
            Tokens = tokens,
            Scores = scores,
            Merges = [],
            ModelType = includeScores ? "llama" : "gpt2",
            AddedTokens = new Dictionary<string, int>(StringComparer.Ordinal) { ["<s>"] = 1, ["</s>"] = 2 },
            AddBosToken = true
        };

        var src = new SyntheticModelSource(cfg, tok);
        src.AddTensor(CanonicalNames.TokenEmbd, vocabSize, hidden, RandomArray(rng, vocabSize * hidden, 0.25f));
        src.AddTensor(CanonicalNames.OutputNorm, 1, hidden, OnesPlusNoise(rng, hidden, 0.05f));
        src.AddTensor(CanonicalNames.Output, vocabSize, hidden, RandomArray(rng, vocabSize * hidden, 0.25f));

        for (int l = 0; l < numLayers; l++)
        {
            src.AddTensor(CanonicalNames.LayerAttnNorm(l), 1, hidden, OnesPlusNoise(rng, hidden, 0.05f));
            src.AddTensor(CanonicalNames.LayerFfnNorm(l), 1, hidden, OnesPlusNoise(rng, hidden, 0.05f));

            if (hasQkNorm)
            {
                src.AddTensor(CanonicalNames.LayerAttnQNorm(l), 1, headDim, OnesPlusNoise(rng, headDim, 0.05f));
                src.AddTensor(CanonicalNames.LayerAttnKNorm(l), 1, headDim, OnesPlusNoise(rng, headDim, 0.05f));
            }
            if (hasQkvBias)
            {
                src.AddTensor(CanonicalNames.LayerAttnQBias(l), 1, qDim, RandomArray(rng, qDim, 0.05f));
                src.AddTensor(CanonicalNames.LayerAttnKBias(l), 1, kvDim, RandomArray(rng, kvDim, 0.05f));
                src.AddTensor(CanonicalNames.LayerAttnVBias(l), 1, kvDim, RandomArray(rng, kvDim, 0.05f));
            }

            src.AddTensor(CanonicalNames.LayerAttnQ(l), qDim, hidden, MakeMatrixWithOutliers(rng, qDim, hidden, 0.15f, outlierScale, outlierCols));
            src.AddTensor(CanonicalNames.LayerAttnK(l), kvDim, hidden, MakeMatrixWithOutliers(rng, kvDim, hidden, 0.15f, outlierScale, outlierCols));
            src.AddTensor(CanonicalNames.LayerAttnV(l), kvDim, hidden, MakeMatrixWithOutliers(rng, kvDim, hidden, 0.15f, outlierScale, outlierCols));
            src.AddTensor(CanonicalNames.LayerAttnOutput(l), hidden, qDim, MakeMatrixWithOutliers(rng, hidden, qDim, 0.15f, outlierScale, outlierCols));
            src.AddTensor(CanonicalNames.LayerFfnGate(l), inter, hidden, MakeMatrixWithOutliers(rng, inter, hidden, 0.15f, outlierScale, outlierCols));
            src.AddTensor(CanonicalNames.LayerFfnUp(l), inter, hidden, MakeMatrixWithOutliers(rng, inter, hidden, 0.15f, outlierScale, outlierCols));
            src.AddTensor(CanonicalNames.LayerFfnDown(l), hidden, inter, MakeMatrixWithOutliers(rng, hidden, inter, 0.15f, outlierScale, outlierCols));
        }

        return src;
    }

    private static float[] RandomArray(Random rng, int len, float std)
    {
        float[] a = new float[len];
        for (int i = 0; i < len; i++)
            a[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * std);
        return a;
    }

    private static float[] OnesPlusNoise(Random rng, int len, float noise)
    {
        float[] a = new float[len];
        for (int i = 0; i < len; i++)
            a[i] = 1.0f + (float)((rng.NextDouble() * 2.0 - 1.0) * noise);
        return a;
    }

    private static float[] MakeMatrixWithOutliers(Random rng, int rows, int cols, float std, float outlierScale, int[]? outlierCols)
    {
        float[] w = RandomArray(rng, rows * cols, std);
        if (outlierCols != null && outlierScale > 1.0f)
        {
            foreach (int c in outlierCols)
            {
                if ((uint)c >= (uint)cols) continue;
                for (int r = 0; r < rows; r++)
                    w[r * cols + c] *= outlierScale;
            }
        }
        return w;
    }

    [Fact]
    public void LittleBit2Hybrid_FormatRoundTrip_Preserves16BAlignmentAndExactReconstruction()
    {
        const int rows = 17;
        const int cols = 73;
        var rng = new Random(123);
        float[] full = RandomArray(rng, rows * cols, 0.5f);
        uint[] salientCols = [2u, 11u, 23u, 45u, 70u];
        int k = salientCols.Length;

        Half[] salHalf = new Half[rows * k];
        for (int r = 0; r < rows; r++)
        {
            for (int s = 0; s < k; s++)
            {
                int c = (int)salientCols[s];
                salHalf[r * k + s] = (Half)(full[r * cols + c] * 5.0f);
                full[r * cols + c] = 0.0f;
            }
        }

        LittleBit2Tensor ltb = LittleBit2Quantizer.Quantize(full, rows, cols, new LittleBit2Options { BitsPerWeight = 0.85, Seed = 7 });
        foreach (uint c in salientCols)
        {
            ltb.Primary.ColScales[c] = (Half)0.0f;
            if (ltb.Residual != null) ltb.Residual.ColScales[c] = (Half)0.0f;
        }

        // Also test Q8_0Aligned salient block
        float[] salF32 = RandomArray(rng, rows * k, 1.5f);
        byte[] salQ8 = GpuQuantBlocks.QuantizeQ8_0Aligned(salF32, rows, k);
        var salQ8Block = new GltbSalientBlock(rows, GltbTensorKind.Q8_0Aligned, salientCols, salQ8);

        using var ms = new MemoryStream();
        using (var writer = new GltbWriter(ms, leaveOpen: true))
        {
            writer.WriteLittleBit2HybridTensor("hybrid_f16", ltb, salientCols, salHalf);
            writer.WriteLittleBit2HybridTensor("hybrid_q8", ltb, salQ8Block);
            writer.Finish(new GltbModelConfig
            {
                Architecture = GltbArchitecture.Qwen3,
                ModelName = "hybrid-test",
                VocabSize = 64,
                HiddenSize = 32,
                IntermediateSize = 64,
                NumLayers = 1,
                NumAttentionHeads = 4,
                NumKeyValueHeads = 2,
                HeadDim = 8,
                SalientFraction = (double)k / cols,
                SalientMethod = "WeightRms",
                RopeScalingType = "yarn",
                RopeScalingFactor = 4.0f,
                RopeOriginalContextLength = 32768
            }, new GltbTokenizerData { Tokens = ["a", "b"] });
        }

        ms.Seek(0, SeekOrigin.Begin);
        using var reader = new GltbReader(ms, leaveOpen: true);

        Assert.Equal("yarn", reader.Config.RopeScalingType);
        Assert.Equal(4.0f, reader.Config.RopeScalingFactor);
        Assert.Equal(32768, reader.Config.RopeOriginalContextLength);

        var entry = reader.GetEntry("hybrid_f16");
        Assert.Equal(GltbTensorKind.LittleBit2Hybrid, entry.Kind);
        Assert.Equal(0L, entry.ByteOffset % 64);
        Assert.Equal(0L, entry.ByteLength % 16);
        Assert.Equal(k, entry.SalientCount);
        Assert.Equal(GltbTensorKind.F16, entry.SalientWeightKind);

        // Verify SLT1 header alignment directly in raw bytes
        byte[] rawPayload = reader.ReadTensorBytes("hybrid_f16");
        int ltbLen;
        using (var ltbStream = new MemoryStream(rawPayload))
        {
            LittleBit2Tensor.ReadFrom(ltbStream);
            ltbLen = (int)ltbStream.Position;
        }
        int sltOffset = (ltbLen + 15) & ~15;
        Assert.Equal(GltbSalientBlock.Magic, BinaryPrimitives.ReadUInt32LittleEndian(rawPayload.AsSpan(sltOffset, 4)));
        Assert.Equal((uint)k, BinaryPrimitives.ReadUInt32LittleEndian(rawPayload.AsSpan(sltOffset + 4, 4)));
        Assert.Equal((uint)GltbTensorKind.F16, BinaryPrimitives.ReadUInt32LittleEndian(rawPayload.AsSpan(sltOffset + 8, 4)));

        var (readLtb, readSal) = reader.ReadLittleBit2HybridTensor("hybrid_f16");
        Assert.Equal(ltb.Rows, readLtb.Rows);
        Assert.Equal(ltb.Cols, readLtb.Cols);
        Assert.Equal(salientCols, readSal.ColIndices);
        Assert.Equal(salHalf, readSal.WeightsAsHalf().ToArray());

        float[] expected = LittleBit2Quantizer.Dequantize(ltb);
        for (int r = 0; r < rows; r++)
            for (int s = 0; s < k; s++)
                expected[r * cols + (int)salientCols[s]] += (float)salHalf[r * k + s];

        float[] actual = reader.ReadFloatTensor("hybrid_f16");
        for (int i = 0; i < expected.Length; i++)
            Assert.InRange(MathF.Abs(expected[i] - actual[i]), 0.0f, 1e-6f);

        var (_, readQ8Sal) = reader.ReadLittleBit2HybridTensor("hybrid_q8");
        Assert.Equal(GltbTensorKind.Q8_0Aligned, readQ8Sal.WeightKind);
        float[] q8Float = reader.ReadFloatTensor("hybrid_q8");
        Assert.Equal(rows * cols, q8Float.Length);
    }

    [Fact]
    public void PathB_ModelEncoder_WithSalientColumns_ReducesFrobeniusErrorAndZeroesBaseCols()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "gltb_pathb_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            int[] outliers = [2, 11, 25];
            using var src = CreateTinyTransformerSource(42, hidden: 32, inter: 64, outlierScale: 30.0f, outlierCols: outliers);

            string basePath = Path.Combine(tmpDir, "base.gltb");
            string hybridPath = Path.Combine(tmpDir, "hybrid.gltb");

            var baseReports = new List<LayerEncodeReport>();
            var hybridReports = new List<LayerEncodeReport>();

            ModelEncoder.EncodeModel(src, basePath, new EncoderOptions
            {
                TargetBpw = 0.75,
                UseGpu = false,
                SalientFraction = 0.0
            }, backend: null, onTensorEncoded: r => baseReports.Add(r));

            var hybridCfg = ModelEncoder.EncodeModel(src, hybridPath, new EncoderOptions
            {
                TargetBpw = 0.75,
                UseGpu = false,
                SalientFraction = 0.10,
                SalientMethod = SalientSelectionMethod.WeightRms
            }, backend: null, onTensorEncoded: r => hybridReports.Add(r));

            Assert.Equal(0.10, hybridCfg.SalientFraction, precision: 6);
            Assert.Equal("WeightRms", hybridCfg.SalientMethod);
            Assert.True(hybridCfg.ActualBodyBpw > 0.75);
            Assert.All(hybridReports, r => Assert.True(r.SalientCount >= 3));

            double avgBaseErr = baseReports.Average(r => r.RelativeFrobeniusError);
            double avgHybridErr = hybridReports.Average(r => r.RelativeFrobeniusError);
            Assert.True(avgHybridErr < avgBaseErr * 0.5, $"Expected hybrid error ({avgHybridErr:F4}) << base error ({avgBaseErr:F4}).");

            using var reader = new GltbReader(hybridPath);
            var entry = reader.GetEntry(CanonicalNames.LayerAttnQ(0));
            Assert.Equal(GltbTensorKind.LittleBit2Hybrid, entry.Kind);
            var (ltb, salient) = reader.ReadLittleBit2HybridTensor(CanonicalNames.LayerAttnQ(0));
            foreach (uint c in outliers)
                Assert.Contains(c, salient.ColIndices);
            foreach (uint c in salient.ColIndices)
            {
                Assert.Equal((Half)0.0f, ltb.Primary.ColScales[c]);
                if (ltb.Residual != null)
                    Assert.Equal((Half)0.0f, ltb.Residual.ColScales[c]);
            }
        }
        finally
        {
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void RopeScaling_YarnAndLinear_ParseCorrectlyWithoutDividingYarnFreqScale()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "gltb_yarn_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            string yarnCfgPath = Path.Combine(tmpDir, "config_yarn.json");
            File.WriteAllText(yarnCfgPath, """
            {
              "model_type": "qwen3",
              "vocab_size": 151936,
              "hidden_size": 4096,
              "intermediate_size": 12288,
              "num_hidden_layers": 36,
              "num_attention_heads": 32,
              "num_key_value_heads": 8,
              "head_dim": 128,
              "max_position_embeddings": 131072,
              "rope_theta": 1000000.0,
              "rope_scaling": {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 32768,
                "beta_fast": 32.0,
                "beta_slow": 1.0
              }
            }
            """);

            var yarnCfg = SafetensorsModelSource.ParseConfig(tmpDir, yarnCfgPath, string.Empty, _ => true);
            Assert.Equal("yarn", yarnCfg.RopeScalingType);
            Assert.Equal(1.0f, yarnCfg.RopeFreqScale);
            Assert.Equal(4.0f, yarnCfg.RopeScalingFactor);
            Assert.Equal(32768, yarnCfg.RopeOriginalContextLength);
            Assert.Equal(32.0f, yarnCfg.RopeYarnBetaFast);
            Assert.Equal(1.0f, yarnCfg.RopeYarnBetaSlow);
            Assert.True(yarnCfg.RopeYarnAttnFactor > 1.0f);

            string linearCfgPath = Path.Combine(tmpDir, "config_linear.json");
            File.WriteAllText(linearCfgPath, """
            {
              "model_type": "llama",
              "vocab_size": 32000,
              "hidden_size": 4096,
              "intermediate_size": 11008,
              "num_hidden_layers": 32,
              "num_attention_heads": 32,
              "num_key_value_heads": 32,
              "max_position_embeddings": 8192,
              "rope_scaling": { "type": "linear", "factor": 4.0 }
            }
            """);

            var linearCfg = SafetensorsModelSource.ParseConfig(tmpDir, linearCfgPath, string.Empty, _ => true);
            Assert.Equal("linear", linearCfg.RopeScalingType);
            Assert.Equal(0.25f, linearCfg.RopeFreqScale, precision: 5);

            string realDeepSeekGguf = @"D:\GlacierModels\DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf";
            if (File.Exists(realDeepSeekGguf))
            {
                using var gguf = new GgufModelSource(realDeepSeekGguf);
                Assert.Equal("yarn", gguf.Config.RopeScalingType);
                Assert.Equal(4.0f, gguf.Config.RopeScalingFactor);
                Assert.Equal(32768, gguf.Config.RopeOriginalContextLength);
                Assert.Equal(1.0f, gguf.Config.RopeFreqScale);
            }
        }
        finally
        {
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void AnalyticalGradients_LatentLinear_Loss_And_TransformerBlock_MatchFiniteDifferences()
    {
        const int T = 3;
        const int rows = 8;
        const int cols = 8;
        var rng = new Random(99);
        float[] wInit = RandomArray(rng, rows * cols, 0.4f);
        var ltb = LittleBit2Quantizer.Quantize(wInit, rows, cols, new LittleBit2Options { BitsPerWeight = 1.5, Seed = 9 });
        var lin = LittleBit2LatentLinear.FromLittleBit2Tensor(ltb, bias: RandomArray(rng, rows, 0.1f), latentInitScale: 0.35f);
        lin.UseSoftSignForGradCheck = true;
        lin.SoftSignTemp = 0.8f;

        float[] x = RandomArray(rng, T * cols, 0.7f);
        float[] wProbe = RandomArray(rng, T * rows, 0.5f);

        float EvalLinear()
        {
            float[] y = new float[T * rows];
            lin.Forward(x, T, y, saveForBackward: false);
            double s = 0.0;
            for (int i = 0; i < y.Length; i++) s += y[i] * wProbe[i];
            return (float)s;
        }

        float[] yFwd = new float[T * rows];
        lin.ZeroGrad();
        lin.Forward(x, T, yFwd, saveForBackward: true);
        float[] dX = new float[T * cols];
        lin.Backward(wProbe, dX);

        AssertFiniteDiffMatch(x, dX, EvalLinear, eps: 2e-3f, tol: 5e-3f);
        AssertFiniteDiffMatch(lin.Paths[0].H, lin.Paths[0].GradH, EvalLinear, eps: 2e-3f, tol: 5e-3f);
        AssertFiniteDiffMatch(lin.Paths[0].G, lin.Paths[0].GradG, EvalLinear, eps: 2e-3f, tol: 5e-3f);
        AssertFiniteDiffMatch(lin.Paths[0].Ell, lin.Paths[0].GradEll, EvalLinear, eps: 2e-3f, tol: 5e-3f);
        AssertFiniteDiffMatch(lin.Paths[0].ULat, lin.Paths[0].GradULat, EvalLinear, eps: 2e-3f, tol: 5e-3f);
        AssertFiniteDiffMatch(lin.Paths[0].VLat, lin.Paths[0].GradVLat, EvalLinear, eps: 2e-3f, tol: 5e-3f);

        // DistillationLoss KL + CE finite diff check
        const int vocab = 12;
        float[] sLogits = RandomArray(rng, T * vocab, 1.0f);
        float[] tLogits = RandomArray(rng, T * vocab, 1.0f);
        int[] targets = [2, 5, 9];
        float[] dLogits = new float[T * vocab];
        DistillationLoss.ComputeLogitKlAndCe(sLogits, tLogits, targets, T, vocab, temperature: 2.0f, kdAlpha: 0.7f, dLogits);

        float EvalKl()
        {
            float[] tmp = new float[T * vocab];
            return (float)DistillationLoss.ComputeLogitKlAndCe(sLogits, tLogits, targets, T, vocab, temperature: 2.0f, kdAlpha: 0.7f, tmp);
        }
        AssertFiniteDiffMatch(sLogits, dLogits, EvalKl, eps: 2e-3f, tol: 5e-3f);

        // TransformerAutodiffBlock gradient check wrt X and ProjO.H
        using var src = CreateTinyTransformerSource(77, numLayers: 1, vocabSize: 16, hidden: 16, inter: 32, heads: 4, kvHeads: 2);
        var enc = new LittleBit2GpuEncoder(null);
        var encOpts = new EncoderOptions { TargetBpw = 1.5, UseGpu = false, AdmmIterations = 4, JointItqIterations = 10 };
        LittleBit2LatentLinear MakeProj(string name)
        {
            var (r, c) = src.GetShape(name);
            var (t, _) = enc.EncodeMatrix(name, src.ReadTensorF32(name), r, c, encOpts);
            var mod = LittleBit2LatentLinear.FromLittleBit2Tensor(t, latentInitScale: 0.4f);
            mod.UseSoftSignForGradCheck = true;
            mod.SoftSignTemp = 0.8f;
            return mod;
        }

        var block = new TransformerAutodiffBlock(
            0, src.Config,
            src.ReadTensorF32(CanonicalNames.LayerAttnNorm(0)),
            src.ReadTensorF32(CanonicalNames.LayerFfnNorm(0)),
            src.ReadTensorF32(CanonicalNames.LayerAttnQNorm(0)),
            src.ReadTensorF32(CanonicalNames.LayerAttnKNorm(0)),
            MakeProj(CanonicalNames.LayerAttnQ(0)),
            MakeProj(CanonicalNames.LayerAttnK(0)),
            MakeProj(CanonicalNames.LayerAttnV(0)),
            MakeProj(CanonicalNames.LayerAttnOutput(0)),
            MakeProj(CanonicalNames.LayerFfnGate(0)),
            MakeProj(CanonicalNames.LayerFfnUp(0)),
            MakeProj(CanonicalNames.LayerFfnDown(0)));

        float[] bx = RandomArray(rng, T * 16, 0.6f);
        float[] by = new float[T * 16];
        float[] bProbe = RandomArray(rng, T * 16, 0.5f);
        float[] bdX = new float[T * 16];

        block.ZeroGrad();
        block.Forward(bx, T, by, saveForBackward: true);
        block.Backward(bProbe, bdX);

        float EvalBlock()
        {
            float[] y = new float[T * 16];
            block.Forward(bx, T, y, saveForBackward: false);
            double s = 0.0;
            for (int i = 0; i < y.Length; i++) s += y[i] * bProbe[i];
            return (float)s;
        }

        AssertFiniteDiffMatch(bx, bdX, EvalBlock, eps: 2e-3f, tol: 8e-3f, maxChecks: 8);
        AssertFiniteDiffMatch(block.ProjDown.Paths[0].H, block.ProjDown.Paths[0].GradH, EvalBlock, eps: 2e-3f, tol: 8e-3f, maxChecks: 8);
    }

    private static void AssertFiniteDiffMatch(float[] param, float[] analyticalGrad, Func<float> evalLoss, float eps, float tol, int maxChecks = 16)
    {
        int step = Math.Max(1, param.Length / maxChecks);
        for (int i = 0; i < param.Length; i += step)
        {
            float orig = param[i];
            param[i] = orig + eps;
            float lp = evalLoss();
            param[i] = orig - eps;
            float lm = evalLoss();
            param[i] = orig;

            float numGrad = (lp - lm) / (2.0f * eps);
            float anaGrad = analyticalGrad[i];
            float denom = MathF.Max(1.0f, MathF.Max(MathF.Abs(numGrad), MathF.Abs(anaGrad)));
            float relErr = MathF.Abs(numGrad - anaGrad) / denom;
            Assert.True(relErr < tol, $"Grad mismatch at idx {i}: numerical={numGrad:F6}, analytical={anaGrad:F6}, relErr={relErr:E2}");
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void QatDistillationTrainer_EndToEnd_And_StreamedBlockWise_ConvergeAndConvertToGltb()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "gltb_qat_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            using var src = CreateTinyTransformerSource(55, arch: GltbArchitecture.Qwen3, numLayers: 2, vocabSize: 32, hidden: 32, inter: 64, heads: 4, kvHeads: 2, includeScores: true);
            int[][] calSeqs = [[1, 4, 7, 10, 13, 16, 19, 22], [1, 5, 9, 14, 18, 21, 25, 29]];

            // 1. EndToEnd mode
            string e2eDir = Path.Combine(tmpDir, "ckpt_e2e");
            var e2eReport = QatDistillationTrainer.TrainAndExport(src, e2eDir, new QatDistillationOptions
            {
                Mode = QatTrainingMode.EndToEnd,
                TargetBpw = 1.0,
                Steps = 12,
                WarmupSteps = 2,
                LatentLearningRate = 5e-3f,
                ScaleLearningRate = 3e-3f,
                UseGpuGemm = false,
                CalibrationTokenSequences = calSeqs,
                InitEncoderOptions = new EncoderOptions { TargetBpw = 1.0, UseGpu = false, AdmmIterations = 4, JointItqIterations = 10 }
            });
            Assert.True(e2eReport.FinalLoss < e2eReport.InitialLoss, $"Expected E2E loss drop: {e2eReport.InitialLoss:F5} -> {e2eReport.FinalLoss:F5}");
            Assert.True(LittleBitCheckpointConverter.IsLittleBitCheckpoint(e2eDir));

            // 2. StreamedBlockWise mode + Sharded Safetensors + Interleaved->NeoX + ConvertToGltb
            string streamDir = Path.Combine(tmpDir, "ckpt_stream");
            var streamReport = QatDistillationTrainer.TrainAndExport(src, streamDir, new QatDistillationOptions
            {
                Mode = QatTrainingMode.StreamedBlockWise,
                TargetBpw = 1.0,
                Steps = 12,
                WarmupSteps = 2,
                LatentLearningRate = 5e-3f,
                ScaleLearningRate = 3e-3f,
                MaxShardBytes = 4_096L, // Force multi-shard output + index.json
                UseGpuGemm = false,
                CalibrationTokenSequences = calSeqs,
                InitEncoderOptions = new EncoderOptions { TargetBpw = 1.0, UseGpu = false, AdmmIterations = 4, JointItqIterations = 10 }
            });

            Assert.Equal(2, streamReport.LayerReports.Count);
            Assert.All(streamReport.LayerReports, lr =>
                Assert.True(lr.FinalLoss < lr.InitialLoss, $"Expected layer {lr.LayerIndex} loss drop: {lr.InitialLoss:F5} -> {lr.FinalLoss:F5}"));
            Assert.True(File.Exists(Path.Combine(streamDir, "model.safetensors.index.json")));
            Assert.True(LittleBitCheckpointConverter.IsLittleBitCheckpoint(streamDir));

            string gltbOut = Path.Combine(tmpDir, "student.gltb");
            var convertedCfg = LittleBitCheckpointConverter.ConvertToGltb(streamDir, gltbOut);
            Assert.Equal(2, convertedCfg.NumLayers);
            Assert.Equal(32, convertedCfg.VocabSize);

            using (var reader = new GltbReader(gltbOut))
            {
                Assert.NotNull(reader.Tokenizer.Scores);
                Assert.Equal(32, reader.Tokenizer.Scores!.Length);
                Assert.True(reader.HasTensor(CanonicalNames.LayerAttnQ(0)));
                Assert.True(reader.HasTensor(CanonicalNames.LayerFfnDown(1)));
            }

            // 3. Evaluator unit assertions + GPU round-trip if D3D12 hardware adapter is present
            var (ppl, nll) = ModelQualityEvaluator.ComputePerplexityFromLogits(
                [2.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f],
                [0, 1],
                vocabSize: 3);
            Assert.True(ppl > 1.0 && ppl < 2.0 && double.IsFinite(nll));

            var (passed, score, _) = ModelQualityEvaluator.ScorePromptOutput(
                new EvalPromptCase("json", EvalSuiteKind.Instruct, "p", null, ["\"ok\""], [], RequireJsonObject: true),
                "{\"status\":\"ok\"}");
            Assert.True(passed);
            Assert.True(score > 0.5);

            if (D3D12ComputeDevice.EnumerateDevices().Count > 0)
            {
                using var runner = GltbGpuRunner.Load(gltbOut, maxSeqLen: 64);
                var evalReport = ModelQualityEvaluator.Evaluate(
                    runner,
                    sourceModel: src,
                    new ModelEvalOptions
                    {
                        Suite = EvalSuiteKind.Perplexity,
                        MaxSeqLen = 64,
                        MaxEvalTokens = 12,
                        CustomPerplexityTexts = ["t4 t5 t6 t7 t8 t9 t10"],
                        ComputeSourceComparison = true
                    });
                Assert.NotNull(evalReport.Perplexity);
                Assert.True(double.IsFinite(evalReport.Perplexity!.GltbPerplexity));
                Assert.True(evalReport.Perplexity.SourcePerplexity.HasValue && double.IsFinite(evalReport.Perplexity.SourcePerplexity.Value));
                Assert.True(evalReport.Perplexity.MeanLogitKl.HasValue && double.IsFinite(evalReport.Perplexity.MeanLogitKl.Value));
                Assert.True(evalReport.Perplexity.EvaluatedTokens >= 2);
            }

            // 4. Verify Llama Interleaved -> NeoX export round-trip converts cleanly
            using var llamaSrc = CreateTinyTransformerSource(88, arch: GltbArchitecture.Llama, ropeLayout: GltbRopeLayout.Interleaved, numLayers: 1, vocabSize: 32, hidden: 32, inter: 64, heads: 4, kvHeads: 2);
            string llamaDir = Path.Combine(tmpDir, "ckpt_llama");
            QatDistillationTrainer.TrainAndExport(llamaSrc, llamaDir, new QatDistillationOptions
            {
                Mode = QatTrainingMode.StreamedBlockWise,
                TargetBpw = 1.0,
                Steps = 4,
                UseGpuGemm = false,
                CalibrationTokenSequences = calSeqs,
                InitEncoderOptions = new EncoderOptions { TargetBpw = 1.0, UseGpu = false, AdmmIterations = 2, JointItqIterations = 5 }
            });
            string llamaGltb = Path.Combine(tmpDir, "llama.gltb");
            var llamaCfg = LittleBitCheckpointConverter.ConvertToGltb(llamaDir, llamaGltb);
            Assert.Equal(GltbArchitecture.Llama, llamaCfg.Architecture);
            Assert.Equal(GltbRopeLayout.NeoX, llamaCfg.RopeLayout);
        }
        finally
        {
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void GltbReader_LegacyAndEmptyConfigJson_PreservesNonZeroDefaults()
    {
        byte[] jsonBytes = Encoding.UTF8.GetBytes("{\"Config\":{},\"Tokenizer\":{},\"Tensors\":[]}");
        using var ms = new MemoryStream();
        Span<byte> header = stackalloc byte[GltbWriter.DataAlignment];
        header.Clear();
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(0, 4), GltbWriter.Magic);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(4, 4), GltbWriter.Version);
        BinaryPrimitives.WriteUInt64LittleEndian(header.Slice(8, 8), GltbWriter.DataAlignment);
        BinaryPrimitives.WriteUInt64LittleEndian(header.Slice(16, 8), (ulong)jsonBytes.Length);
        BinaryPrimitives.WriteUInt64LittleEndian(header.Slice(24, 8), GltbWriter.DataAlignment);
        ms.Write(header);
        ms.Write(jsonBytes);
        ms.Seek(0, SeekOrigin.Begin);

        using (var reader = new GltbReader(ms, leaveOpen: true))
        {
            Assert.Equal(1.0f, reader.Config.RopeScalingFactor);
            Assert.Equal(32.0f, reader.Config.RopeYarnBetaFast);
            Assert.Equal(1.0f, reader.Config.RopeYarnBetaSlow);
            Assert.Equal(1.0f, reader.Config.RopeYarnAttnFactor);
            Assert.Equal(1.0f, reader.Config.RopeFreqScale);
            Assert.Equal(10000.0f, reader.Config.RopeTheta);
            Assert.Equal(1e-6f, reader.Config.RmsNormEps);
            Assert.True(reader.Config.MaxPositionEmbeddings > 0);
        }

        string[] legacyModels =
        [
            @"D:\GlacierModels\littlebit\qwen3-8b-0.55bpw.gltb",
            @"D:\GlacierModels\littlebit\qwen3-4b-1.0bpw.gltb"
        ];
        foreach (string modelPath in legacyModels)
        {
            if (!File.Exists(modelPath)) continue;
            using var reader = new GltbReader(modelPath);
            Assert.Equal(1.0f, reader.Config.RopeScalingFactor);
            Assert.Equal(32.0f, reader.Config.RopeYarnBetaFast);
            Assert.Equal(1.0f, reader.Config.RopeYarnBetaSlow);
            Assert.Equal(1.0f, reader.Config.RopeYarnAttnFactor);
            Assert.Equal(1.0f, reader.Config.RopeFreqScale);
            Assert.True(reader.Config.MaxPositionEmbeddings > 0);
            Assert.True(reader.Config.RopeTheta > 0.0f);
            Assert.True(reader.Config.RmsNormEps > 0.0f);
        }
    }

    [Fact]
    public void SafetensorsModelSource_YarnMscaleAndExplicitAttentionFactor_ParseIndependently()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "gltb_yarn_mscale_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            string mscaleOnePath = Path.Combine(tmpDir, "config_mscale_1.json");
            File.WriteAllText(mscaleOnePath, """
            {
              "model_type": "qwen3",
              "vocab_size": 151936,
              "hidden_size": 4096,
              "intermediate_size": 12288,
              "num_hidden_layers": 36,
              "num_attention_heads": 32,
              "num_key_value_heads": 8,
              "head_dim": 128,
              "max_position_embeddings": 131072,
              "rope_scaling": {
                "type": "yarn",
                "factor": 4.0,
                "mscale": 1.0
              }
            }
            """);

            var cfgMscale1 = SafetensorsModelSource.ParseConfig(tmpDir, mscaleOnePath, string.Empty, _ => true);
            Assert.Equal("yarn", cfgMscale1.RopeScalingType);
            Assert.Equal(1.0f, cfgMscale1.RopeFreqScale);
            Assert.Equal(0.1f * MathF.Log(4.0f) + 1.0f, cfgMscale1.RopeYarnAttnFactor, precision: 5);

            string mscaleTwoPath = Path.Combine(tmpDir, "config_mscale_2.json");
            File.WriteAllText(mscaleTwoPath, """
            {
              "model_type": "qwen3",
              "vocab_size": 151936,
              "hidden_size": 4096,
              "intermediate_size": 12288,
              "num_hidden_layers": 36,
              "num_attention_heads": 32,
              "num_key_value_heads": 8,
              "head_dim": 128,
              "max_position_embeddings": 131072,
              "rope_scaling": {
                "rope_type": "yarn",
                "factor": 4.0,
                "mscale": 2.0
              }
            }
            """);

            var cfgMscale2 = SafetensorsModelSource.ParseConfig(tmpDir, mscaleTwoPath, string.Empty, _ => true);
            Assert.Equal(0.1f * 2.0f * MathF.Log(4.0f) + 1.0f, cfgMscale2.RopeYarnAttnFactor, precision: 5);

            string explicitAttnPath = Path.Combine(tmpDir, "config_explicit_attn.json");
            File.WriteAllText(explicitAttnPath, """
            {
              "model_type": "qwen3",
              "vocab_size": 151936,
              "hidden_size": 4096,
              "intermediate_size": 12288,
              "num_hidden_layers": 36,
              "num_attention_heads": 32,
              "num_key_value_heads": 8,
              "head_dim": 128,
              "max_position_embeddings": 131072,
              "rope_scaling": {
                "rope_type": "yarn",
                "factor": 4.0,
                "mscale": 1.0,
                "attention_factor": 1.25
              }
            }
            """);

            var cfgExplicit = SafetensorsModelSource.ParseConfig(tmpDir, explicitAttnPath, string.Empty, _ => true);
            Assert.Equal(1.25f, cfgExplicit.RopeYarnAttnFactor, precision: 5);
        }
        finally
        {
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void PathB_SalientSelection_ActivationWeightedL2AndWeightMaxAbs_SelectExpectedColumns()
    {
        string tmpDir = Path.Combine(Path.GetTempPath(), "gltb_sal_methods_" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tmpDir);
        try
        {
            // 1. Direct ActivationCalibrator verification: WeightMaxAbs vs WeightRms
            const int rows = 16;
            const int cols = 32;
            float[] weights = new float[rows * cols];
            Array.Fill(weights, 0.1f);
            for (int r = 0; r < rows; r++)
                weights[r * cols + 3] = 4.0f; // RMS = 4.0, MaxAbs = 4.0
            weights[0 * cols + 7] = 10.0f;    // RMS = 2.502, MaxAbs = 10.0

            var emptyCal = new ActivationCalibrator();
            uint[] rmsSel = emptyCal.SelectSalientColumns("w", weights, rows, cols, 1.0 / cols, SalientSelectionMethod.WeightRms);
            uint[] maxAbsSel = emptyCal.SelectSalientColumns("w", weights, rows, cols, 1.0 / cols, SalientSelectionMethod.WeightMaxAbs);
            Assert.Equal([3u], rmsSel);
            Assert.Equal([7u], maxAbsSel);

            // 2. ModelEncoder with SalientSelectionMethod.WeightMaxAbs
            using var maxAbsSrc = CreateTinyTransformerSource(101, numLayers: 1, hidden: 32, inter: 64, heads: 4, kvHeads: 2);
            float[] qMaxAbs = new float[32 * 32];
            Array.Fill(qMaxAbs, 0.1f);
            for (int r = 0; r < 32; r++)
                qMaxAbs[r * 32 + 3] = 4.0f; // RMS = 4.0, MaxAbs = 4.0
            qMaxAbs[0 * 32 + 7] = 10.0f;    // RMS = 1.77, MaxAbs = 10.0
            maxAbsSrc.AddTensor(CanonicalNames.LayerAttnQ(0), 32, 32, qMaxAbs);

            string maxAbsGltb = Path.Combine(tmpDir, "maxabs.gltb");
            var maxAbsCfg = ModelEncoder.EncodeModel(maxAbsSrc, maxAbsGltb, new EncoderOptions
            {
                TargetBpw = 0.75,
                UseGpu = false,
                SalientFraction = 1.0 / 32.0,
                SalientMethod = SalientSelectionMethod.WeightMaxAbs,
                AdmmIterations = 2,
                JointItqIterations = 5
            }, backend: null);
            Assert.Equal("WeightMaxAbs", maxAbsCfg.SalientMethod);

            using (var reader = new GltbReader(maxAbsGltb))
            {
                var (ltb, salient) = reader.ReadLittleBit2HybridTensor(CanonicalNames.LayerAttnQ(0));
                Assert.Equal([7u], salient.ColIndices);
                Assert.Equal((Half)0.0f, ltb.Primary.ColScales[7]);
                if (ltb.Residual != null)
                    Assert.Equal((Half)0.0f, ltb.Residual.ColScales[7]);
            }

            // 3. ActivationWeightedL2 via temp imatrix JSON (both direct calibrator and ModelEncoder)
            float[] imatrixArr = new float[32];
            Array.Fill(imatrixArr, 1.0f);
            imatrixArr[4] = 10000.0f;
            imatrixArr[19] = 10000.0f;

            string imatrixPath = Path.Combine(tmpDir, "imatrix.json");
            File.WriteAllText(imatrixPath, $$"""
            {
              "{{CanonicalNames.LayerAttnQ(0)}}": [{{string.Join(",", imatrixArr.Select(v => v.ToString(System.Globalization.CultureInfo.InvariantCulture)))}}]
            }
            """);

            var imatCal = ActivationCalibrator.Load(imatrixPath);
            Assert.Equal(1, imatCal.LoadedTensorCount);
            float[] uniformWeights = new float[32 * 32];
            Array.Fill(uniformWeights, 0.25f);
            Assert.Equal([4u, 19u], imatCal.SelectSalientColumns(CanonicalNames.LayerAttnQ(0), uniformWeights, 32, 32, 2.0 / 32.0, SalientSelectionMethod.Auto));
            Assert.Equal([4u, 19u], imatCal.SelectSalientColumns(CanonicalNames.LayerAttnQ(0), uniformWeights, 32, 32, 2.0 / 32.0, SalientSelectionMethod.ActivationWeightedL2));

            using var actSrc = CreateTinyTransformerSource(202, numLayers: 1, hidden: 32, inter: 64, heads: 4, kvHeads: 2);
            actSrc.AddTensor(CanonicalNames.LayerAttnQ(0), 32, 32, uniformWeights);

            string actGltb = Path.Combine(tmpDir, "actweighted.gltb");
            var actCfg = ModelEncoder.EncodeModel(actSrc, actGltb, new EncoderOptions
            {
                TargetBpw = 0.75,
                UseGpu = false,
                ImatrixPath = imatrixPath,
                SalientFraction = 2.0 / 32.0,
                SalientMethod = SalientSelectionMethod.ActivationWeightedL2,
                AdmmIterations = 2,
                JointItqIterations = 5
            }, backend: null);
            Assert.Equal("ActivationWeightedL2", actCfg.SalientMethod);

            using (var reader = new GltbReader(actGltb))
            {
                var (ltb, salient) = reader.ReadLittleBit2HybridTensor(CanonicalNames.LayerAttnQ(0));
                Assert.Equal([4u, 19u], salient.ColIndices);
                foreach (uint c in salient.ColIndices)
                {
                    Assert.Equal((Half)0.0f, ltb.Primary.ColScales[c]);
                    if (ltb.Residual != null)
                        Assert.Equal((Half)0.0f, ltb.Residual.ColScales[c]);
                }
            }
        }
        finally
        {
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    [Fact]
    public void DistillationLoss_LargeMargin_AvoidsSoftmaxCollapseAndCancellation()
    {
        float[] zS = [40f, 0f, 0f, 0f];
        float[] zT = [42f, 0f, 0f, 0f];
        int[] targets = [0];
        float[] dLogits = new float[4];

        // 1. Cross-Entropy collapse check at margin +40
        double ceLoss = DistillationLoss.ComputeLogitKlAndCe(
            zS, zT, targets, numTokens: 1, vocabSize: 4, temperature: 1.0f, kdAlpha: 0.0f, dLogits);

        double expectedCe = 3.0 * Math.Exp(-40.0);
        Assert.True(double.IsFinite(ceLoss) && ceLoss > 0.0, $"Expected positive finite CE loss at +40 margin, got {ceLoss}");
        Assert.True(Math.Abs(ceLoss - expectedCe) / expectedCe < 1e-2, $"CE loss {ceLoss} diverged from {expectedCe}");
        Assert.True(dLogits[0] < 0.0f && float.IsFinite(dLogits[0]), $"Expected negative target grad, got {dLogits[0]}");
        float expectedGrad0 = -(float)expectedCe;
        Assert.True(Math.Abs(dLogits[0] - expectedGrad0) / Math.Abs(expectedGrad0) < 1e-2f,
            $"CE grad[0] {dLogits[0]} diverged from {expectedGrad0}");

        // 2. KL divergence & gradient cancellation check at margins +42 / +40
        Array.Clear(dLogits);
        double klLoss = DistillationLoss.ComputeLogitKlAndCe(
            zS, zT, ReadOnlySpan<int>.Empty, numTokens: 1, vocabSize: 4, temperature: 1.0f, kdAlpha: 1.0f, dLogits);

        Assert.True(double.IsFinite(klLoss) && klLoss > 0.0, $"Expected positive finite KL loss, got {klLoss}");
        Assert.True(dLogits[0] < 0.0f && float.IsFinite(dLogits[0]), $"Expected negative KL grad[0], got {dLogits[0]}");
        double gradSum = 0.0;
        for (int i = 0; i < dLogits.Length; i++)
            gradSum += dLogits[i];
        Assert.True(Math.Abs(gradSum) < 1e-18, $"Expected KL logit gradients to sum near zero, got {gradSum}");
    }
}
