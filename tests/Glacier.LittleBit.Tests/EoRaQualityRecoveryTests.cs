namespace Glacier.LittleBit.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using Glacier.LittleBit.Encoder;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.IO;
using Glacier.LittleBit.Runtime;
using Glacier.LittleBit.Training;
using Glacier.Quant.Calibration;
using Glacier.Quant.Kernels;
using Xunit;

public sealed class EoRaQualityRecoveryTests : IDisposable
{
    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), $"glacier_lbit_eora_{Guid.NewGuid():N}");

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_tempDir))
                Directory.Delete(_tempDir, recursive: true);
        }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    [Fact]
    public void EoRaCalibrateMatrix_RecoversOver50PercentOutMse_OnSub1BpwLittleBit2Weights()
    {
        // Realistic structured transformer activation distribution (top-16 principal modes carry ~80% energy,
        // matching real LLM hidden-state covariance spectra) on <1 bpw (0.75 bpw) LittleBit-2 weights.
        const int rows = 128;
        const int cols = 256;
        const int numTokens = 96;
        const int eoraRank = 16;

        var rng = new Random(2026);
        float[] wOrig = new float[rows * cols];
        for (int i = 0; i < wOrig.Length; i++)
            wOrig[i] = NextGaussian(rng) * 0.08f;

        // Quantize to ~0.75 bpw LittleBit-2 (CPU encoder, zero GPU!)
        var encOpts = new EncoderOptions
        {
            TargetBpw = 0.75,
            UseResidualCompensation = true,
            JointItqIterations = 8,
            AdmmIterations = 4,
            CalibrationAlpha = 0.0f,
            UseGpu = false,
            Seed = 42
        };
        using var encoder = new LittleBit2GpuEncoder(backend: null);
        var (ltb, report) = encoder.EncodeMatrix("blk.0.ffn_down", wOrig, rows, cols, encOpts);
        Assert.True(report.EffectiveBpw < 1.0, $"Expected <1 bpw LittleBit-2 encoding, got {report.EffectiveBpw:F3}.");

        // Structured calibration activations with realistic eigenspectrum decay + channel outliers
        float[] basis = new float[eoraRank * cols];
        for (int i = 0; i < basis.Length; i++)
            basis[i] = NextGaussian(rng) / MathF.Sqrt(cols);
        float[] xCal = new float[numTokens * cols];
        for (int t = 0; t < numTokens; t++)
        {
            for (int k = 0; k < eoraRank; k++)
            {
                float coeff = NextGaussian(rng) * (4.5f / MathF.Sqrt(k + 1.0f));
                for (int c = 0; c < cols; c++)
                    xCal[t * cols + c] += coeff * basis[k * cols + c];
            }
            for (int c = 0; c < cols; c++)
                xCal[t * cols + c] += NextGaussian(rng) * 0.08f;
        }
        var dataset = new CalibrationDataset(numTokens, cols, xCal);

        // Zero-backprop closed-form EoRA-Eig calibration
        EoRaAdapter adapter = EoRaModelCalibrator.CalibrateMatrix(wOrig, ltb, salient: null, dataset, eoraRank, damping: 1e-5f);
        Assert.True(adapter.OutputMseReductionPercent >= 50.0,
            $"Expected >= 50% OutMSE recovery on <1 bpw LittleBit-2 without QAT, got {adapter.OutputMseReductionPercent:F2}%.");
        Assert.True(adapter.CompensatedOutputMse < adapter.BaselineOutputMse * 0.5);

        // Verify LittleBit2EoRaLinear.Forward matches dense (W_hat + B*A) * x identically
        float[] wHat = new float[rows * cols];
        LittleBit2Quantizer.Dequantize(ltb, wHat);
        float[] deltaW = new float[rows * cols];
        adapter.ReconstructDeltaWeights(deltaW);

        var fusedLinear = new LittleBit2EoRaLinear(ltb, adapter);
        float[] yFused = new float[rows];
        float[] yOrig = new float[rows];
        float[] yQuantOnly = new float[rows];
        double mseBefore = 0.0;
        double mseAfter = 0.0;
        float maxFusedVsDenseDiff = 0.0f;

        for (int t = 0; t < 16; t++)
        {
            ReadOnlySpan<float> xt = xCal.AsSpan(t * cols, cols);
            fusedLinear.Forward(xt, yFused);
            LittleBit2Quantizer.MatVecMul(ltb, xt, yQuantOnly);

            for (int r = 0; r < rows; r++)
            {
                float origVal = 0.0f;
                float denseFused = 0.0f;
                int ro = r * cols;
                for (int c = 0; c < cols; c++)
                {
                    origVal += wOrig[ro + c] * xt[c];
                    denseFused += (wHat[ro + c] + deltaW[ro + c]) * xt[c];
                }
                yOrig[r] = origVal;
                maxFusedVsDenseDiff = Math.Max(maxFusedVsDenseDiff, Math.Abs(yFused[r] - denseFused));
                double d0 = origVal - yQuantOnly[r];
                double d1 = origVal - yFused[r];
                mseBefore += d0 * d0;
                mseAfter += d1 * d1;
            }
        }

        Assert.True(maxFusedVsDenseDiff < 1e-3f, $"Fused MatVec+EoRA diverged from dense W_hat+BA by {maxFusedVsDenseDiff}.");
        double empiricalRecovery = (1.0 - mseAfter / mseBefore) * 100.0;
        Assert.True(empiricalRecovery >= 50.0, $"Empirical forward recovery was {empiricalRecovery:F2}%, expected >= 50%.");
    }

    [Fact]
    public void ModelEncoder_WithEoRaRank_ProducesSidecarAndReducesEndToEndLogitKlWithoutQat()
    {
        Directory.CreateDirectory(_tempDir);
        string gltbPath = Path.Combine(_tempDir, "tiny_sub1bpw.gltb");
        string sidecarPath = gltbPath + ".eora";

        var source = new SyntheticMemoryModelSource(numLayers: 2, hidden: 64, inter: 128, vocab: 48, nHeads: 4, nKv: 2, seed: 77);
        int[][] calSeqs =
        [
            [1, 3, 7, 11, 15, 2, 9, 14, 5, 19, 23, 4],
            [2, 6, 10, 18, 22, 8, 12, 16, 20, 24, 28, 30],
            [4, 9, 13, 17, 21, 25, 29, 33, 37, 41, 1, 7],
            [5, 11, 17, 23, 29, 35, 41, 3, 9, 15, 21, 27],
        ];

        var encOpts = new EncoderOptions
        {
            TargetBpw = 0.75,
            UseResidualCompensation = true,
            JointItqIterations = 6,
            AdmmIterations = 3,
            CalibrationAlpha = 0.0f,
            EmbeddingQuantKind = GltbTensorKind.F32,
            LmHeadQuantKind = GltbTensorKind.F32,
            UseGpu = false,
            Seed = 42,
            EoRaRank = 16,
            EoRaDamping = 1e-5f,
            EoRaCalibrationTokenSequences = calSeqs
        };

        var cfg = ModelEncoder.EncodeModel(source, gltbPath, encOpts, backend: null);
        Assert.True(cfg.ActualBodyBpw < 1.0, $"Expected <1 bpw body, got {cfg.ActualBodyBpw:F3}.");
        Assert.True(File.Exists(sidecarPath), "Expected ModelEncoder to write companion .gltb.eora sidecar.");

        using (var reader = new GltbEoRaSidecarReader(sidecarPath))
        {
            Assert.Equal(cfg.NumLayers * 7, reader.Adapters.Count);
            Assert.True(reader.Metadata.MeanOutputMseReductionPercent >= 40.0,
                $"Expected >= 40% mean OutMSE recovery across all 14 linear projections, got {reader.Metadata.MeanOutputMseReductionPercent:F2}%.");
            Assert.Equal(48, reader.Metadata.CalibrationTokenCount);
        }

        // End-to-end teacher vs <1 bpw LittleBit2 vs <1 bpw LittleBit2 + EoRA logit KL verification on CPU!
        using var teacher = new ReferenceTransformerEvaluator(source);
        int[] evalSeq = [1, 3, 7, 11, 15, 2, 9, 14, 5, 19, 23, 4];
        float[] refLogits = teacher.ComputeSequenceLogits(evalSeq);
        float[] baseLogits = GltbEoRaCpuEvaluator.ComputeSequenceLogits(gltbPath, evalSeq, eoraSidecarPath: null);
        float[] eoraLogits = GltbEoRaCpuEvaluator.ComputeSequenceLogits(gltbPath, evalSeq, eoraSidecarPath: sidecarPath);

        double klBefore = MeanSequenceKl(refLogits, baseLogits, evalSeq.Length, cfg.VocabSize);
        double klAfter = MeanSequenceKl(refLogits, eoraLogits, evalSeq.Length, cfg.VocabSize);
        Assert.True(double.IsFinite(klBefore) && double.IsFinite(klAfter));
        Assert.True(klAfter < klBefore * 0.65,
            $"Expected EoRA-Eig sidecar to cut end-to-end KL by >=35% (before={klBefore:F5}, after={klAfter:F5}).");

        // Also verify GltbGpuRunner.Load(..., eoraSidecarPath) cleanly activates & executes residual-add hooks!
        using var mockBackend = new CpuCapturingMockBackend(cfg.VocabSize);
        using var runner = GltbGpuRunner.Load(gltbPath, mockBackend, ownsBackend: false, maxSeqLen: 32, kvMode: KvCacheMode.Fp16, eoraSidecarPath: sidecarPath);
        Assert.True(runner.HasEoRaAdapters);
        Assert.Equal(cfg.NumLayers * 7, runner.EoRaAdapters!.TotalAdapters);

        float[] stepLogits = new float[cfg.VocabSize];
        int tok = runner.ForwardToken(evalSeq[0], 0, stepLogits);
        Assert.InRange(tok, 0, cfg.VocabSize - 1);
        Assert.True(mockBackend.UpdateBufferCalls >= cfg.NumLayers * 7,
            $"Expected GPU runner to apply EoRA residual updates across all {cfg.NumLayers * 7} projections, observed {mockBackend.UpdateBufferCalls}.");

        runner.PrefillTokens(evalSeq.AsSpan(0, 4), startPos: 1, stepLogits, computeLastLogits: true);
        Assert.True(mockBackend.UpdateBufferCalls >= cfg.NumLayers * 14);
    }

    [Fact]
    public void GltbEoRaSidecar_RoundTripAndFailClosedValidation()
    {
        Directory.CreateDirectory(_tempDir);
        string path = Path.Combine(_tempDir, "test.gltb.eora");

        var adapter = new EoRaAdapter(
            rows: 16,
            cols: 32,
            rank: 4,
            factorB: Enumerable.Range(0, 64).Select(i => (Half)(i * 0.01f - 0.3f)).ToArray(),
            factorA: Enumerable.Range(0, 128).Select(i => (Half)(i * 0.005f - 0.2f)).ToArray(),
            topEigenvalues: [10.0, 5.0, 2.0, 1.0],
            baselineOutputMse: 1.0,
            compensatedOutputMse: 0.25);

        using (var w = new GltbEoRaSidecarWriter(path))
        {
            w.WriteAdapter("blk.0.ffn_down", adapter);
            w.Finish(new GltbEoRaModelMetadata { ModelName = "unit", NumLayers = 1, Rank = 4, CalibrationTokenCount = 32 });
        }

        using (var r = new GltbEoRaSidecarReader(path))
        {
            Assert.True(r.HasAdapter("blk.0.ffn_down"));
            Assert.False(r.HasAdapter("blk.0.missing"));
            var loaded = r.ReadAdapter("blk.0.ffn_down");
            Assert.Equal(adapter.Rows, loaded.Rows);
            Assert.Equal(adapter.Cols, loaded.Cols);
            Assert.Equal(adapter.Rank, loaded.Rank);
            Assert.Equal(adapter.FactorB, loaded.FactorB);
            Assert.Equal(adapter.FactorA, loaded.FactorA);
            Assert.Equal(adapter.TopEigenvalues, loaded.TopEigenvalues);
            Assert.InRange(loaded.OutputMseReductionPercent, 74.99, 75.01);
        }

        // Corrupt magic must fail closed
        byte[] badMagic = File.ReadAllBytes(path);
        badMagic[0] ^= 0xFF;
        Assert.Throws<InvalidDataException>(() => new GltbEoRaSidecarReader(new MemoryStream(badMagic)));

        // Truncated stream must fail closed
        Assert.Throws<InvalidDataException>(() => new GltbEoRaSidecarReader(new MemoryStream(new byte[16])));

        // Non-finite FP16 adapter weight must fail closed on write
        Half[] badB = (Half[])adapter.FactorB.Clone();
        badB[3] = Half.NaN;
        var badAdapter = new EoRaAdapter(16, 32, 4, badB, adapter.FactorA, adapter.TopEigenvalues, 1.0, 0.25);
        using var ms = new MemoryStream();
        using var wBad = new GltbEoRaSidecarWriter(ms, leaveOpen: true);
        Assert.Throws<ArgumentException>(() => wBad.WriteAdapter("bad", badAdapter));
    }

    private static float NextGaussian(Random rng)
    {
        double u1 = Math.Max(1e-12, rng.NextDouble());
        double u2 = rng.NextDouble();
        return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
    }

    private static double MeanSequenceKl(float[] refLogits, float[] testLogits, int seqLen, int vocab)
    {
        double total = 0.0;
        for (int t = 0; t < seqLen; t++)
        {
            int off = t * vocab;
            double maxR = double.NegativeInfinity, maxT = double.NegativeInfinity;
            for (int v = 0; v < vocab; v++)
            {
                if (refLogits[off + v] > maxR) maxR = refLogits[off + v];
                if (testLogits[off + v] > maxT) maxT = testLogits[off + v];
            }
            double sumR = 0.0, sumT = 0.0;
            for (int v = 0; v < vocab; v++)
            {
                sumR += Math.Exp(refLogits[off + v] - maxR);
                sumT += Math.Exp(testLogits[off + v] - maxT);
            }
            double logZr = maxR + Math.Log(sumR);
            double logZt = maxT + Math.Log(sumT);
            double kl = 0.0;
            for (int v = 0; v < vocab; v++)
            {
                double lr = refLogits[off + v] - logZr;
                double lt = testLogits[off + v] - logZt;
                double pr = Math.Exp(lr);
                kl += pr * (lr - lt);
            }
            total += Math.Max(0.0, kl);
        }
        return total / seqLen;
    }

    private sealed class SyntheticMemoryModelSource : IModelSource
    {
        private readonly Dictionary<string, (int Rows, int Cols, float[] Data)> _tensors = new(StringComparer.Ordinal);
        public GltbModelConfig Config { get; }
        public GltbTokenizerData Tokenizer { get; }

        public SyntheticMemoryModelSource(int numLayers, int hidden, int inter, int vocab, int nHeads, int nKv, int seed)
        {
            var rng = new Random(seed);
            int headDim = hidden / nHeads;
            int kvDim = nKv * headDim;
            Config = new GltbModelConfig
            {
                Architecture = GltbArchitecture.Llama,
                ModelName = "synthetic-eora-test",
                VocabSize = vocab,
                HiddenSize = hidden,
                IntermediateSize = inter,
                NumLayers = numLayers,
                NumAttentionHeads = nHeads,
                NumKeyValueHeads = nKv,
                HeadDim = headDim,
                MaxPositionEmbeddings = 128,
                RmsNormEps = 1e-6f,
                RopeTheta = 10000.0f,
                RopeLayout = GltbRopeLayout.NeoX,
                TiedEmbeddings = false
            };

            string[] tokens = Enumerable.Range(0, vocab).Select(i => $"tok{i}").ToArray();
            Tokenizer = new GltbTokenizerData { Tokens = tokens, ModelType = "gpt2" };

            // Structured low-rank-dominant embeddings so hidden states have realistic covariance decay
            float[] embBasis = RandMatrix(rng, 12, hidden, 0.35f);
            float[] emb = new float[vocab * hidden];
            for (int v = 0; v < vocab; v++)
            {
                for (int k = 0; k < 12; k++)
                {
                    float c = NextGaussian(rng) * (2.5f / MathF.Sqrt(k + 1.0f));
                    for (int d = 0; d < hidden; d++)
                        emb[v * hidden + d] += c * embBasis[k * hidden + d];
                }
                for (int d = 0; d < hidden; d++)
                    emb[v * hidden + d] += NextGaussian(rng) * 0.05f;
            }
            Add(CanonicalNames.TokenEmbd, vocab, hidden, emb);
            Add(CanonicalNames.OutputNorm, hidden, 1, Enumerable.Repeat(1.0f, hidden).ToArray());
            Add(CanonicalNames.Output, vocab, hidden, RandMatrix(rng, vocab, hidden, 0.12f));

            for (int l = 0; l < numLayers; l++)
            {
                Add(CanonicalNames.LayerAttnNorm(l), hidden, 1, Enumerable.Repeat(1.0f, hidden).ToArray());
                Add(CanonicalNames.LayerFfnNorm(l), hidden, 1, Enumerable.Repeat(1.0f, hidden).ToArray());
                Add(CanonicalNames.LayerAttnQ(l), hidden, hidden, RandMatrix(rng, hidden, hidden, 0.10f));
                Add(CanonicalNames.LayerAttnK(l), kvDim, hidden, RandMatrix(rng, kvDim, hidden, 0.10f));
                Add(CanonicalNames.LayerAttnV(l), kvDim, hidden, RandMatrix(rng, kvDim, hidden, 0.10f));
                Add(CanonicalNames.LayerAttnOutput(l), hidden, hidden, RandMatrix(rng, hidden, hidden, 0.10f));
                Add(CanonicalNames.LayerFfnGate(l), inter, hidden, RandMatrix(rng, inter, hidden, 0.10f));
                Add(CanonicalNames.LayerFfnUp(l), inter, hidden, RandMatrix(rng, inter, hidden, 0.10f));
                Add(CanonicalNames.LayerFfnDown(l), hidden, inter, RandMatrix(rng, hidden, inter, 0.10f));
            }
        }

        private void Add(string name, int r, int c, float[] data) => _tensors[name] = (r, c, data);
        private static float[] RandMatrix(Random rng, int r, int c, float scale)
        {
            float[] m = new float[r * c];
            for (int i = 0; i < m.Length; i++) m[i] = NextGaussian(rng) * scale;
            return m;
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

    private sealed class CpuCapturingMockBackend : ILittleBitBackend
    {
        private readonly int _vocabSize;
        public int UpdateBufferCalls { get; private set; }
        public GpuDeviceDescriptor DeviceDescriptor { get; } = new()
        {
            AdapterIndex = 0,
            Name = "CpuMockEoRa",
            DedicatedVideoMemory = 8UL * 1024 * 1024 * 1024,
            SharedSystemMemory = 16UL * 1024 * 1024 * 1024,
            LiveLocalBudget = 7UL * 1024 * 1024 * 1024
        };

        public CpuCapturingMockBackend(int vocabSize) => _vocabSize = vocabSize;

        public IGpuTensorBuffer CreateBuffer(ulong byteSize) => new MemBuffer(byteSize);
        public IGpuTensorBuffer UploadBuffer(ReadOnlySpan<byte> data) => new MemBuffer((ulong)Math.Max(16, data.Length));
        public IGpuTensorBuffer UploadFloatBuffer(ReadOnlySpan<float> data) => new MemBuffer((ulong)Math.Max(16, data.Length * sizeof(float)));
        public void DownloadFloats(IGpuTensorBuffer buffer, Span<float> dst)
        {
            var mb = (MemBuffer)buffer;
            int n = Math.Min(dst.Length, mb.Floats.Length);
            mb.Floats.AsSpan(0, n).CopyTo(dst);
            if (n < dst.Length) dst.Slice(n).Clear();
        }
        public uint DownloadSingleUInt32(IGpuTensorBuffer buffer) => 0u;
        public void UpdateBuffer(IGpuTensorBuffer dst, ReadOnlySpan<byte> data)
        {
            UpdateBufferCalls++;
            var mb = (MemBuffer)dst;
            var srcF = MemoryMarshal.Cast<byte, float>(data);
            int n = Math.Min(srcF.Length, mb.Floats.Length);
            srcF.Slice(0, n).CopyTo(mb.Floats);
        }

        public IGpuPackedLayer UploadLayer(LittleBit2Tensor q, LittleBit2Tensor k, LittleBit2Tensor v, LittleBit2Tensor o, LittleBit2Tensor gate, LittleBit2Tensor up, LittleBit2Tensor down, ReadOnlySpan<float> attnNorm, ReadOnlySpan<float> ffnNorm, ReadOnlySpan<float> qBias, ReadOnlySpan<float> kBias, ReadOnlySpan<float> vBias, ReadOnlySpan<float> qNorm, ReadOnlySpan<float> kNorm) => new MemLayer();
        public (IGpuTensorBuffer Buffer, IGpuLittleBitMatrix Matrix) UploadStandaloneMatrix(LittleBit2Tensor tensor) => (new MemBuffer(64), new MemMat(tensor.Rows, tensor.Cols));
        public IGpuPackedLayer UploadHybridLayer(LittleBit2Tensor q, GltbSalientBlock? qSalient, LittleBit2Tensor k, GltbSalientBlock? kSalient, LittleBit2Tensor v, GltbSalientBlock? vSalient, LittleBit2Tensor o, GltbSalientBlock? oSalient, LittleBit2Tensor gate, GltbSalientBlock? gateSalient, LittleBit2Tensor up, GltbSalientBlock? upSalient, LittleBit2Tensor down, GltbSalientBlock? downSalient, ReadOnlySpan<float> attnNorm, ReadOnlySpan<float> ffnNorm, ReadOnlySpan<float> qBias, ReadOnlySpan<float> kBias, ReadOnlySpan<float> vBias, ReadOnlySpan<float> qNorm, ReadOnlySpan<float> kNorm) => new MemLayer();
        public (IGpuTensorBuffer Buffer, IGpuLittleBitMatrix Matrix) UploadStandaloneHybridMatrix(LittleBit2Tensor tensor, GltbSalientBlock? salient) => (new MemBuffer(64), new MemMat(tensor.Rows, tensor.Cols));
        public void DispatchSalientMatVec(PackedSalientOffsets salient, IGpuTensorBuffer layerBuffer, IGpuTensorBuffer x, IGpuTensorBuffer y, bool accumulateY = true) { }
        public void DispatchSalientMatMulBatch(PackedSalientOffsets salient, IGpuTensorBuffer layerBuffer, IGpuTensorBuffer x, IGpuTensorBuffer y, int batchSize, bool accumulateY = true) { }
        public void BeginCommandList() { }
        public void EndAndSubmit(bool wait = true) { }
        public void Synchronize() { }
        public void Barrier() { }
        public void Barrier(IGpuTensorBuffer buffer) { }
        public void Barrier(ReadOnlySpan<IGpuTensorBuffer> buffers) { }
        public void DispatchLtb2MatVec(IGpuLittleBitMatrix matrix, IGpuTensorBuffer x, IGpuTensorBuffer zScratch, IGpuTensorBuffer y, IGpuPackedLayer? ownerLayer = null, uint biasByteOffset = 0, bool hasBias = false, bool accumulateY = false) { }
        public void DispatchLtb2MatVecGroup(ReadOnlySpan<Ltb2MatVecDispatch> dispatches) { }
        public void DispatchRmsNormHeadsRoPE(IGpuTensorBuffer q, IGpuTensorBuffer k, IGpuTensorBuffer normWeights, ulong qNormByteOffset, ulong kNormByteOffset, bool hasQNorm, bool hasKNorm, int nHeadsQ, int nHeadsKv, int headDim, float eps, int pos, float ropeTheta, float freqScale, GltbRopeLayout layout) { }
        public void DispatchRmsNormHeadsRoPE(IGpuTensorBuffer q, IGpuTensorBuffer k, IGpuTensorBuffer normWeights, ulong qNormByteOffset, ulong kNormByteOffset, bool hasQNorm, bool hasKNorm, int nHeadsQ, int nHeadsKv, int headDim, float eps, int pos, float ropeTheta, float freqScale, GltbRopeLayout layout, float yarnLow, float yarnHigh, float yarnInvFactor, float yarnAttnFactor) { }
        public void DispatchDenseGemv(GltbTensorKind kind, IGpuTensorBuffer weight, IGpuTensorBuffer x, IGpuTensorBuffer y, int rows, int cols)
        {
            var mb = (MemBuffer)y;
            if (mb.Floats.Length >= _vocabSize) mb.Floats[3] = 5.0f;
        }
        public void DispatchEmbedLookup(GltbTensorKind kind, IGpuTensorBuffer embd, int tokenId, IGpuTensorBuffer dst, int hiddenSize) { }
        public void DispatchRmsNorm(IGpuTensorBuffer x, IGpuTensorBuffer weight, ulong weightByteOffset, IGpuTensorBuffer dst, int size, float eps) { }
        public void DispatchRmsNormHeads(IGpuTensorBuffer x, IGpuTensorBuffer weight, ulong weightByteOffset, int nHeads, int headDim, float eps) { }
        public void DispatchRoPE(IGpuTensorBuffer q, IGpuTensorBuffer k, int nHeadsQ, int nHeadsKv, int headDim, int pos, float ropeTheta, float freqScale, GltbRopeLayout layout) { }
        public void DispatchRoPE(IGpuTensorBuffer q, IGpuTensorBuffer k, int nHeadsQ, int nHeadsKv, int headDim, int pos, float ropeTheta, float freqScale, GltbRopeLayout layout, float yarnLow, float yarnHigh, float yarnInvFactor, float yarnAttnFactor) { }
        public void DispatchKvCacheStore(KvCacheMode mode, IGpuTensorBuffer k, IGpuTensorBuffer v, IGpuTensorBuffer kCache, IGpuTensorBuffer vCache, int nHeadsKv, int headDim, int maxSeqLen, int pos) { }
        public void DispatchAttentionGqa(KvCacheMode mode, IGpuTensorBuffer q, IGpuTensorBuffer kCache, IGpuTensorBuffer vCache, IGpuTensorBuffer attnOut, int nHeadsQ, int nHeadsKv, int headDim, int maxSeqLen, int pos, float attnScale) { }
        public void DispatchSwiGLU(IGpuTensorBuffer gate, IGpuTensorBuffer up, IGpuTensorBuffer dst, int size) { }
        public void DispatchVecAdd(IGpuTensorBuffer src, IGpuTensorBuffer dst, int size) { }
        public void DispatchArgMax(IGpuTensorBuffer logits, IGpuTensorBuffer bestTokenOut, int size) { }
        public void DispatchEmbedLookupBatch(GltbTensorKind kind, IGpuTensorBuffer embd, IGpuTensorBuffer tokenIds, IGpuTensorBuffer dst, int batchSize, int hiddenSize, int tokenOffset = 0) { }
        public void DispatchRmsNormBatch(IGpuTensorBuffer x, IGpuTensorBuffer weight, ulong weightByteOffset, IGpuTensorBuffer dst, int size, int batchSize, float eps, ulong srcByteOffset = 0, ulong dstByteOffset = 0) { }
        public void DispatchRmsNormHeadsBatch(IGpuTensorBuffer x, IGpuTensorBuffer weight, ulong weightByteOffset, int nHeads, int headDim, int batchSize, float eps) { }
        public void DispatchLtb2MatMulBatch(IGpuLittleBitMatrix matrix, IGpuTensorBuffer x, IGpuTensorBuffer zScratch, IGpuTensorBuffer y, int batchSize, IGpuPackedLayer? ownerLayer = null, uint biasByteOffset = 0, bool hasBias = false, bool accumulateY = false) { }
        public void DispatchRoPEBatch(IGpuTensorBuffer q, IGpuTensorBuffer k, int nHeadsQ, int nHeadsKv, int headDim, int startPos, int batchSize, float ropeTheta, float freqScale, GltbRopeLayout layout) { }
        public void DispatchRoPEBatch(IGpuTensorBuffer q, IGpuTensorBuffer k, int nHeadsQ, int nHeadsKv, int headDim, int startPos, int batchSize, float ropeTheta, float freqScale, GltbRopeLayout layout, float yarnLow, float yarnHigh, float yarnInvFactor, float yarnAttnFactor) { }
        public void DispatchKvCacheStoreBatch(KvCacheMode mode, IGpuTensorBuffer k, IGpuTensorBuffer v, IGpuTensorBuffer kCache, IGpuTensorBuffer vCache, int nHeadsKv, int headDim, int maxSeqLen, int startPos, int batchSize) { }
        public void DispatchAttentionGqaBatch(KvCacheMode mode, IGpuTensorBuffer q, IGpuTensorBuffer kCache, IGpuTensorBuffer vCache, IGpuTensorBuffer attnOut, int nHeadsQ, int nHeadsKv, int headDim, int maxSeqLen, int startPos, int batchSize, float attnScale) { }
        public void DispatchSwiGLUBatch(IGpuTensorBuffer gate, IGpuTensorBuffer up, IGpuTensorBuffer dst, int size, int batchSize) { }
        public void DispatchVecAddBatch(IGpuTensorBuffer src, IGpuTensorBuffer dst, int size, int batchSize) { }
        public void DispatchTiledGemm(IGpuTensorBuffer a, IGpuTensorBuffer b, IGpuTensorBuffer c, int m, int n, int k, bool transA = false, bool transB = false, bool subtractMode = false) { }
        public void DispatchColScale(IGpuTensorBuffer w, IGpuTensorBuffer scales, int rows, int cols) { }
        public void ComputeLittleBit2ResidualOnGpu(LittleBit2Path primary, IGpuTensorBuffer wTarget, int rows, int cols) { }
        public bool TryComputePolarTransposeOnGpu(ReadOnlySpan<float> mRowMajor, int r, Span<float> rOutRowMajor, int maxSteps = 18) => false;
        public void Dispose() { }

        private sealed class MemBuffer : IGpuTensorBuffer
        {
            public ulong ByteLength { get; }
            public float[] Floats { get; }
            public MemBuffer(ulong byteLength) { ByteLength = byteLength; Floats = new float[Math.Max(4, (int)(byteLength / 4))]; }
            public void Dispose() { }
        }
        private sealed record MemMat(int Rows, int Cols) : IGpuLittleBitMatrix { public PackedPathOffsets Primary => default; public PackedPathOffsets? Residual => null; }
        private sealed class MemLayer : IGpuPackedLayer
        {
            public IGpuTensorBuffer LayerBuffer { get; } = new MemBuffer(64);
            public IGpuLittleBitMatrix AttnQ { get; } = new MemMat(64, 64);
            public IGpuLittleBitMatrix AttnK { get; } = new MemMat(32, 64);
            public IGpuLittleBitMatrix AttnV { get; } = new MemMat(32, 64);
            public IGpuLittleBitMatrix AttnOutput { get; } = new MemMat(64, 64);
            public IGpuLittleBitMatrix FfnGate { get; } = new MemMat(128, 64);
            public IGpuLittleBitMatrix FfnUp { get; } = new MemMat(128, 64);
            public IGpuLittleBitMatrix FfnDown { get; } = new MemMat(64, 128);
            public uint AttnNormOffset => 0; public uint FfnNormOffset => 0; public uint QBiasOffset => 0; public uint KBiasOffset => 0; public uint VBiasOffset => 0; public uint QNormOffset => 0; public uint KNormOffset => 0;
            public bool HasQBias => false; public bool HasKBias => false; public bool HasVBias => false; public bool HasQNorm => false; public bool HasKNorm => false;
            public void Dispose() { }
        }
    }
}
