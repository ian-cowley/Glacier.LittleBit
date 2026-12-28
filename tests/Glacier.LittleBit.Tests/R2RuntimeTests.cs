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
using Glacier.Quant.Kernels;
using Xunit;

[CollectionDefinition("R2RuntimeGpu", DisableParallelization = true)]
public sealed class R2RuntimeGpuCollection
{
}

[Collection("R2RuntimeGpu")]
public sealed class R2RuntimeTests
{
    private static List<GpuDeviceDescriptor> GetHardwareGpus() =>
        D3D12ComputeDevice.EnumerateDevices().ToList();

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void SalientCol_Gemv_And_Gemm_Parity_AcrossGpus()
    {
        var gpus = GetHardwareGpus();
        Assert.NotEmpty(gpus);

        int[] salientCounts = [1, 17, 51, 81, 300];
        GltbTensorKind[] salientKinds = [GltbTensorKind.F16, GltbTensorKind.Q8_0Aligned];
        int[] batchSizes = [1, 2, 16, 19, 32];
        const int rows = 131;
        const int cols = 512;

        foreach (var gpu in gpus)
        {
            using var backend = new D3D12LittleBitBackend(gpu.AdapterIndex.ToString());
            var rng = new Random(1001 + gpu.AdapterIndex);

            foreach (var salKind in salientKinds)
            {
                float tol = salKind == GltbTensorKind.F16 ? 2e-3f : 1e-3f;

                foreach (int salCount in salientCounts)
                {
                    var (ltb, salient, fullW) = CreateSyntheticHybridMatrix(rows, cols, rank: 65, salCount, salKind, includeResidual: true, rng);

                    var (dBuf, dMat) = backend.UploadStandaloneHybridMatrix(ltb, salient);
                    using (dBuf)
                    {
                        Assert.NotNull(salient);
                        Assert.NotNull(dMat.Salient);
                        Assert.Equal(salCount, dMat.Salient!.Value.SalientCount);

                        // 1. Standalone Salient GEMV (accumulateY = false and true)
                        float[] xVec = CreateRandomFloats(cols, rng, scale: 0.7f);
                        float[] yInit = CreateRandomFloats(rows, rng, scale: 0.3f);

                        float[] cpuSalOnly = CpuSalientMatMul(salient, fullW, xVec, rows, cols, batchSize: 1, null);
                        float[] cpuSalAccum = CpuSalientMatMul(salient, fullW, xVec, rows, cols, batchSize: 1, yInit);

                        using var dX = backend.UploadFloatBuffer(xVec);
                        using var dY = backend.UploadFloatBuffer(yInit);
                        using var dZ = backend.CreateBuffer(256UL * sizeof(float));

                        backend.BeginCommandList();
                        backend.DispatchSalientMatVec(dMat.Salient.Value, dBuf, dX, dY, accumulateY: false);
                        backend.EndAndSubmit(wait: true);
                        float[] gpuOut = new float[rows];
                        backend.DownloadFloats(dY, gpuOut);
                        AssertMaxDiff(cpuSalOnly, gpuOut, tol, $"GPU[{gpu.AdapterIndex}] SalientGemv({salKind}, k={salCount}, acc=false)");

                        backend.UpdateBuffer(dY, MemoryMarshal.AsBytes(yInit.AsSpan()));
                        backend.BeginCommandList();
                        backend.DispatchSalientMatVec(dMat.Salient.Value, dBuf, dX, dY, accumulateY: true);
                        backend.EndAndSubmit(wait: true);
                        backend.DownloadFloats(dY, gpuOut);
                        AssertMaxDiff(cpuSalAccum, gpuOut, tol, $"GPU[{gpu.AdapterIndex}] SalientGemv({salKind}, k={salCount}, acc=true)");

                        // 2. Full Hybrid MatVec (Primary + Residual + Salient)
                        float[] cpuFull = CpuMatMul(fullW, xVec, rows, cols, batchSize: 1, yInit);
                        backend.UpdateBuffer(dY, MemoryMarshal.AsBytes(yInit.AsSpan()));
                        backend.BeginCommandList();
                        backend.DispatchLtb2MatVec(dMat, dX, dZ, dY, accumulateY: true);
                        backend.EndAndSubmit(wait: true);
                        backend.DownloadFloats(dY, gpuOut);
                        AssertMaxDiff(cpuFull, gpuOut, tol, $"GPU[{gpu.AdapterIndex}] HybridMatVec({salKind}, k={salCount}, acc=true)");

                        // 3. Batched Salient GEMM and Full Hybrid GEMM across batchSizes
                        foreach (int batch in batchSizes)
                        {
                            float[] xBatch = CreateRandomFloats(batch * cols, rng, scale: 0.5f);
                            float[] yBatchInit = CreateRandomFloats(batch * rows, rng, scale: 0.25f);
                            float[] cpuBatchSal = CpuSalientMatMul(salient, fullW, xBatch, rows, cols, batch, yBatchInit);
                            float[] cpuBatchFull = CpuMatMul(fullW, xBatch, rows, cols, batch, yBatchInit);
                            float[] gpuBatchOut = new float[batch * rows];

                            using var dXB = backend.UploadFloatBuffer(xBatch);
                            using var dYB = backend.UploadFloatBuffer(yBatchInit);
                            using var dZB = backend.CreateBuffer((ulong)batch * 256UL * sizeof(float));

                            backend.BeginCommandList();
                            backend.DispatchSalientMatMulBatch(dMat.Salient.Value, dBuf, dXB, dYB, batch, accumulateY: true);
                            backend.EndAndSubmit(wait: true);
                            backend.DownloadFloats(dYB, gpuBatchOut);
                            AssertMaxDiff(cpuBatchSal, gpuBatchOut, tol, $"GPU[{gpu.AdapterIndex}] SalientGemm({salKind}, k={salCount}, B={batch})");

                            backend.UpdateBuffer(dYB, MemoryMarshal.AsBytes(yBatchInit.AsSpan()));
                            backend.BeginCommandList();
                            backend.DispatchLtb2MatMulBatch(dMat, dXB, dZB, dYB, batch, accumulateY: true);
                            backend.EndAndSubmit(wait: true);
                            backend.DownloadFloats(dYB, gpuBatchOut);
                            AssertMaxDiff(cpuBatchFull, gpuBatchOut, tol, $"GPU[{gpu.AdapterIndex}] HybridGemm({salKind}, k={salCount}, B={batch})");
                        }
                    }
                }
            }

            // 4. DispatchLtb2MatVecGroup (mixed hybrid + non-hybrid + bias + residual)
            {
                var (ltb0, sal0, w0) = CreateSyntheticHybridMatrix(rows, cols, rank: 64, salientCount: 51, GltbTensorKind.F16, includeResidual: true, rng);
                var (ltb1, _, w1) = CreateSyntheticHybridMatrix(rows, cols, rank: 64, salientCount: 0, GltbTensorKind.F16, includeResidual: true, rng);
                var (ltb2, sal2, w2) = CreateSyntheticHybridMatrix(rows, cols, rank: 64, salientCount: 81, GltbTensorKind.Q8_0Aligned, includeResidual: true, rng);

                float[] attnNorm = CreateRandomFloats(cols, rng, 0.5f);
                float[] ffnNorm = CreateRandomFloats(cols, rng, 0.5f);
                float[] qBias = CreateRandomFloats(rows, rng, 0.2f);
                float[] kBias = CreateRandomFloats(rows, rng, 0.2f);
                float[] vBias = CreateRandomFloats(rows, rng, 0.2f);

                // Use UploadHybridLayer with 7 matrices (Q/K/V have mixed hybrid/non-hybrid + bias)
                var (ltbO, _, _) = CreateSyntheticHybridMatrix(cols, rows, rank: 64, 0, GltbTensorKind.F16, true, rng);
                var (ltbG, _, _) = CreateSyntheticHybridMatrix(rows, cols, rank: 64, 0, GltbTensorKind.F16, true, rng);
                var (ltbU, _, _) = CreateSyntheticHybridMatrix(rows, cols, rank: 64, 0, GltbTensorKind.F16, true, rng);
                var (ltbD, _, _) = CreateSyntheticHybridMatrix(cols, rows, rank: 64, 0, GltbTensorKind.F16, true, rng);

                using var layer = backend.UploadHybridLayer(
                    ltb0, sal0,
                    ltb1, null,
                    ltb2, sal2,
                    ltbO, null,
                    ltbG, null,
                    ltbU, null,
                    ltbD, null,
                    attnNorm, ffnNorm,
                    qBias, kBias, vBias,
                    [], []);

                float[] x = CreateRandomFloats(cols, rng, 0.6f);
                using var dX = backend.UploadFloatBuffer(x);
                using var dZ0 = backend.CreateBuffer(256UL * sizeof(float));
                using var dZ1 = backend.CreateBuffer(256UL * sizeof(float));
                using var dZ2 = backend.CreateBuffer(256UL * sizeof(float));
                using var dY0 = backend.CreateBuffer((ulong)rows * sizeof(float));
                using var dY1 = backend.CreateBuffer((ulong)rows * sizeof(float));
                using var dY2 = backend.CreateBuffer((ulong)rows * sizeof(float));

                Span<Ltb2MatVecDispatch> group =
                [
                    new Ltb2MatVecDispatch(layer.AttnQ, dX, dZ0, dY0, layer, layer.QBiasOffset, HasBias: true, AccumulateY: false),
                    new Ltb2MatVecDispatch(layer.AttnK, dX, dZ1, dY1, layer, layer.KBiasOffset, HasBias: true, AccumulateY: false),
                    new Ltb2MatVecDispatch(layer.AttnV, dX, dZ2, dY2, layer, layer.VBiasOffset, HasBias: true, AccumulateY: false)
                ];

                backend.BeginCommandList();
                backend.DispatchLtb2MatVecGroup(group);
                backend.EndAndSubmit(wait: true);

                float[] gpu0 = new float[rows];
                float[] gpu1 = new float[rows];
                float[] gpu2 = new float[rows];
                backend.DownloadFloats(dY0, gpu0);
                backend.DownloadFloats(dY1, gpu1);
                backend.DownloadFloats(dY2, gpu2);

                AssertMaxDiff(CpuMatMul(w0, x, rows, cols, 1, qBias), gpu0, 2e-3f, $"GPU[{gpu.AdapterIndex}] Group Q");
                AssertMaxDiff(CpuMatMul(w1, x, rows, cols, 1, kBias), gpu1, 1e-3f, $"GPU[{gpu.AdapterIndex}] Group K");
                AssertMaxDiff(CpuMatMul(w2, x, rows, cols, 1, vBias), gpu2, 2e-3f, $"GPU[{gpu.AdapterIndex}] Group V");
            }
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void YarnRope_SingleAndBatch_MatchesCpuReference_AcrossGpus()
    {
        var gpus = GetHardwareGpus();
        Assert.NotEmpty(gpus);

        int[] headDims = [64, 128, 320];
        GltbRopeLayout[] layouts = [GltbRopeLayout.NeoX, GltbRopeLayout.Interleaved];

        foreach (var gpu in gpus)
        {
            using var backend = new D3D12LittleBitBackend(gpu.AdapterIndex.ToString());
            var rng = new Random(2026 + gpu.AdapterIndex);

            foreach (int headDim in headDims)
            {
                foreach (var layout in layouts)
                {
                    const int nHeadsQ = 4;
                    const int nHeadsKv = 2;
                    const int pos = 4096;
                    const int shortPos = 16;
                    const int batchSize = 19;
                    const float theta = 1000000.0f;
                    const float freqScale = 1.0f;
                    const float eps = 1e-6f;

                    var cfg = new GltbModelConfig
                    {
                        HeadDim = headDim,
                        MaxPositionEmbeddings = 131072,
                        RopeTheta = theta,
                        RopeFreqScale = freqScale,
                        RopeLayout = layout,
                        RopeScalingType = "yarn",
                        RopeScalingFactor = 4.0f,
                        RopeOriginalContextLength = 32768,
                        RopeYarnBetaFast = 32.0f,
                        RopeYarnBetaSlow = 1.0f,
                        RopeYarnAttnFactor = 1.1386294f
                    };

                    var (yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor) = GltbGpuRunner.ComputeYarnParameters(cfg);
                    Assert.True(yarnInvFactor < 0.999999f);
                    Assert.True(yarnAttnFactor > 1.0f);

                    // 1. Single-token DispatchRoPE + DispatchRmsNormHeadsRoPE
                    float[] qInit = CreateRandomFloats(nHeadsQ * headDim, rng, 1.0f);
                    float[] kInit = CreateRandomFloats(nHeadsKv * headDim, rng, 1.0f);
                    float[] normW = CreateRandomFloats(headDim * 2, rng, 1.0f);

                    float[] qCpu = (float[])qInit.Clone();
                    float[] kCpu = (float[])kInit.Clone();
                    CpuRmsNormHeads(qCpu, normW.AsSpan(0, headDim), nHeadsQ, headDim, eps);
                    CpuRmsNormHeads(kCpu, normW.AsSpan(headDim, headDim), nHeadsKv, headDim, eps);
                    CpuYarnRope(qCpu, kCpu, nHeadsQ, nHeadsKv, headDim, pos, 1, theta, freqScale, layout, yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor);

                    using (var dQ = backend.UploadFloatBuffer(qInit))
                    using (var dK = backend.UploadFloatBuffer(kInit))
                    using (var dNorm = backend.UploadFloatBuffer(normW))
                    {
                        backend.BeginCommandList();
                        backend.DispatchRmsNormHeadsRoPE(
                            dQ, dK, dNorm,
                            qNormByteOffset: 0UL,
                            kNormByteOffset: (ulong)headDim * sizeof(float),
                            hasQNorm: true,
                            hasKNorm: true,
                            nHeadsQ, nHeadsKv, headDim, eps, pos, theta, freqScale, layout,
                            yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor);
                        backend.EndAndSubmit(wait: true);

                        float[] qGpu = new float[qInit.Length];
                        float[] kGpu = new float[kInit.Length];
                        backend.DownloadFloats(dQ, qGpu);
                        backend.DownloadFloats(dK, kGpu);

                        AssertMaxDiff(qCpu, qGpu, 1.5e-3f, $"GPU[{gpu.AdapterIndex}] YarnRmsNormHeadsRoPE Q hd={headDim} {layout}");
                        AssertMaxDiff(kCpu, kGpu, 1.5e-3f, $"GPU[{gpu.AdapterIndex}] YarnRmsNormHeadsRoPE K hd={headDim} {layout}");
                    }

                    // 1b. Tight tolerance check at short position (pos = 16)
                    {
                        float[] qCpuShort = (float[])qInit.Clone();
                        float[] kCpuShort = (float[])kInit.Clone();
                        CpuYarnRope(qCpuShort, kCpuShort, nHeadsQ, nHeadsKv, headDim, shortPos, 1, theta, freqScale, layout, yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor);

                        using var dQS = backend.UploadFloatBuffer(qInit);
                        using var dKS = backend.UploadFloatBuffer(kInit);
                        backend.BeginCommandList();
                        backend.DispatchRoPE(dQS, dKS, nHeadsQ, nHeadsKv, headDim, shortPos, theta, freqScale, layout, yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor);
                        backend.EndAndSubmit(wait: true);

                        float[] qGpuShort = new float[qInit.Length];
                        float[] kGpuShort = new float[kInit.Length];
                        backend.DownloadFloats(dQS, qGpuShort);
                        backend.DownloadFloats(dKS, kGpuShort);
                        AssertMaxDiff(qCpuShort, qGpuShort, 5e-5f, $"GPU[{gpu.AdapterIndex}] YarnRoPE shortPos Q hd={headDim} {layout}");
                        AssertMaxDiff(kCpuShort, kGpuShort, 5e-5f, $"GPU[{gpu.AdapterIndex}] YarnRoPE shortPos K hd={headDim} {layout}");
                    }

                    // 2. Non-YaRN bypass parity (exact match vs original overload)
                    {
                        float[] qA = (float[])qInit.Clone();
                        float[] kA = (float[])kInit.Clone();
                        using var dQA = backend.UploadFloatBuffer(qA);
                        using var dKA = backend.UploadFloatBuffer(kA);
                        using var dQB = backend.UploadFloatBuffer(qA);
                        using var dKB = backend.UploadFloatBuffer(kA);

                        backend.BeginCommandList();
                        backend.DispatchRoPE(dQA, dKA, nHeadsQ, nHeadsKv, headDim, pos, theta, freqScale, layout);
                        backend.DispatchRoPE(dQB, dKB, nHeadsQ, nHeadsKv, headDim, pos, theta, freqScale, layout, 0.0f, 1.0f, 1.0f, 1.0f);
                        backend.EndAndSubmit(wait: true);

                        float[] outQA = new float[qA.Length], outQB = new float[qA.Length];
                        float[] outKA = new float[kA.Length], outKB = new float[kA.Length];
                        backend.DownloadFloats(dQA, outQA);
                        backend.DownloadFloats(dQB, outQB);
                        backend.DownloadFloats(dKA, outKA);
                        backend.DownloadFloats(dKB, outKB);

                        AssertMaxDiff(outQA, outQB, 1e-6f, $"GPU[{gpu.AdapterIndex}] NonYarnBypass Q hd={headDim} {layout}");
                        AssertMaxDiff(outKA, outKB, 1e-6f, $"GPU[{gpu.AdapterIndex}] NonYarnBypass K hd={headDim} {layout}");
                    }

                    // 3. Batched DispatchRoPEBatch
                    {
                        float[] qBatchInit = CreateRandomFloats(batchSize * nHeadsQ * headDim, rng, 1.0f);
                        float[] kBatchInit = CreateRandomFloats(batchSize * nHeadsKv * headDim, rng, 1.0f);
                        float[] qBatchCpu = (float[])qBatchInit.Clone();
                        float[] kBatchCpu = (float[])kBatchInit.Clone();
                        CpuYarnRope(qBatchCpu, kBatchCpu, nHeadsQ, nHeadsKv, headDim, pos, batchSize, theta, freqScale, layout, yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor);

                        using var dQB = backend.UploadFloatBuffer(qBatchInit);
                        using var dKB = backend.UploadFloatBuffer(kBatchInit);
                        backend.BeginCommandList();
                        backend.DispatchRoPEBatch(dQB, dKB, nHeadsQ, nHeadsKv, headDim, pos, batchSize, theta, freqScale, layout, yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor);
                        backend.EndAndSubmit(wait: true);

                        float[] qBatchGpu = new float[qBatchInit.Length];
                        float[] kBatchGpu = new float[kBatchInit.Length];
                        backend.DownloadFloats(dQB, qBatchGpu);
                        backend.DownloadFloats(dKB, kBatchGpu);

                        AssertMaxDiff(qBatchCpu, qBatchGpu, 1.5e-3f, $"GPU[{gpu.AdapterIndex}] YarnRoPEBatch Q hd={headDim} {layout}");
                        AssertMaxDiff(kBatchCpu, kBatchGpu, 1.5e-3f, $"GPU[{gpu.AdapterIndex}] YarnRoPEBatch K hd={headDim} {layout}");
                    }
                }
            }
        }
    }

    [Fact]
    public void VramBudgetGuard_LittleBit2Hybrid_AccountsWeightsPaddingAndEnforcesBudget()
    {
        var rng = new Random(77);
        var (ltbF16, salF16, _) = CreateSyntheticHybridMatrix(256, 256, rank: 65, salientCount: 51, GltbTensorKind.F16, includeResidual: true, rng);
        var (ltbQ8, salQ8, _) = CreateSyntheticHybridMatrix(256, 256, rank: 65, salientCount: 51, GltbTensorKind.Q8_0Aligned, includeResidual: false, rng);

        string tempPath = Path.Combine(Path.GetTempPath(), $"r2_vram_{Guid.NewGuid():N}.gltb");
        try
        {
            var cfg = new GltbModelConfig
            {
                Architecture = GltbArchitecture.Qwen3,
                ModelName = "hybrid-vram-test",
                VocabSize = 64,
                HiddenSize = 256,
                IntermediateSize = 256,
                NumLayers = 1,
                NumAttentionHeads = 4,
                NumKeyValueHeads = 2,
                HeadDim = 64,
                MaxPositionEmbeddings = 2048,
                TiedEmbeddings = true,
                EmbedQuantKind = GltbTensorKind.Q8_0Aligned,
                LmHeadQuantKind = GltbTensorKind.Q8_0Aligned
            };

            using (var writer = new GltbWriter(tempPath))
            {
                byte[] embBytes = GpuQuantBlocks.QuantizeQ8_0Aligned(CreateRandomFloats(64 * 256, rng, 0.1f), 64, 256);
                writer.WriteTensor(CanonicalNames.TokenEmbd, GltbTensorKind.Q8_0Aligned, 64, 256, embBytes);
                writer.WriteFloatTensor(CanonicalNames.OutputNorm, 1, 256, CreateRandomFloats(256, rng, 1.0f));
                writer.WriteLittleBit2HybridTensor(CanonicalNames.LayerAttnQ(0), ltbF16, salF16!);
                writer.WriteLittleBit2HybridTensor(CanonicalNames.LayerAttnK(0), ltbQ8, salQ8!);
                writer.Finish(cfg, new GltbTokenizerData { Tokens = Enumerable.Range(0, 64).Select(i => $"t{i}").ToArray() });
            }

            using var reader = new GltbReader(tempPath);
            var qEntry = reader.GetEntry(CanonicalNames.LayerAttnQ(0));
            var kEntry = reader.GetEntry(CanonicalNames.LayerAttnK(0));

            // F16 salientCount = 51 -> 8 - (51 & 7) = 5 Halfs = 10 bytes per row -> 256 * 10 = 2560 bytes extra pad
            ulong expectedF16SalPad = 256UL * 10UL;
            ulong rawHybridLen = (ulong)(qEntry.ByteLength + kEntry.ByteLength);

            var generousDevice = new GpuDeviceDescriptor
            {
                AdapterIndex = 0,
                Name = "TestGPU",
                DedicatedVideoMemory = 8UL << 30,
                SharedSystemMemory = 8UL << 30,
                LiveLocalBudget = 8UL << 30
            };
            var est = VramBudgetGuard.EstimateRequirements(reader.Config, reader.Tensors, generousDevice, 512, KvCacheMode.Fp16);

            Assert.True(est.BodyWeightsBytes >= rawHybridLen + expectedF16SalPad);
            Assert.True(est.FitsInBudget);

            ulong tinyBudget = (est.TotalRequiredBytes / 2) + (384UL * 1024 * 1024);
            var tinyDevice = new GpuDeviceDescriptor
            {
                AdapterIndex = 0,
                Name = "TinyGPU",
                DedicatedVideoMemory = tinyBudget,
                SharedSystemMemory = 0UL,
                LiveLocalBudget = tinyBudget
            };
            Assert.Throws<VramBudgetExceededException>(() =>
                VramBudgetGuard.ValidateOrThrow(reader.Config, reader.Tensors, tinyDevice, 512, KvCacheMode.Fp16));
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void GltbGpuRunner_TiedEmbeddings_MismatchLmHeadKind_UsesEmbedQuantKind()
    {
        var gpus = GetHardwareGpus();
        Assert.NotEmpty(gpus);

        string tempPath = Path.Combine(Path.GetTempPath(), $"r2_tied_{Guid.NewGuid():N}.gltb");
        try
        {
            var rng = new Random(404);
            const int vocab = 64;
            const int hidden = 64;
            const int interm = 64;
            const int heads = 2;
            const int kvHeads = 2;
            const int headDim = 32;

            float[] embF32 = CreateRandomFloats(vocab * hidden, rng, 0.25f);
            byte[] embQ4 = GpuQuantBlocks.QuantizeQ4_0Aligned(embF32, vocab, hidden);
            float[] embDequant = new float[vocab * hidden];
            GpuQuantBlocks.DequantizeQ4_0Aligned(embQ4, vocab, hidden, embDequant);

            var cfg = new GltbModelConfig
            {
                Architecture = GltbArchitecture.Qwen3,
                ModelName = "tied-mismatch-test",
                VocabSize = vocab,
                HiddenSize = hidden,
                IntermediateSize = interm,
                NumLayers = 1,
                NumAttentionHeads = heads,
                NumKeyValueHeads = kvHeads,
                HeadDim = headDim,
                MaxPositionEmbeddings = 128,
                RmsNormEps = 1e-6f,
                RopeTheta = 10000.0f,
                RopeLayout = GltbRopeLayout.NeoX,
                TiedEmbeddings = true,
                EmbedQuantKind = GltbTensorKind.Q4_0Aligned,
                // Deliberately mismatched LmHeadQuantKind to verify defensive _lmHeadQuantKind fix
                LmHeadQuantKind = GltbTensorKind.Q8_0Aligned
            };

            using (var writer = new GltbWriter(tempPath))
            {
                writer.WriteTensor(CanonicalNames.TokenEmbd, GltbTensorKind.Q4_0Aligned, vocab, hidden, embQ4);
                writer.WriteFloatTensor(CanonicalNames.OutputNorm, 1, hidden, Enumerable.Repeat(1.0f, hidden).ToArray());

                writer.WriteFloatTensor(CanonicalNames.LayerAttnNorm(0), 1, hidden, Enumerable.Repeat(1.0f, hidden).ToArray());
                writer.WriteFloatTensor(CanonicalNames.LayerFfnNorm(0), 1, hidden, Enumerable.Repeat(1.0f, hidden).ToArray());

                static LittleBit2Tensor MakeZeroOrSmall(int r, int c, Random rnd) =>
                    LittleBit2Quantizer.Quantize(CreateRandomFloats(r * c, rnd, 0.05f), r, c, new LittleBit2Options
                    {
                        Rank = 16,
                        UseResidualCompensation = false,
                        JointItqIterations = 2
                    });

                writer.WriteLittleBit2Tensor(CanonicalNames.LayerAttnQ(0), MakeZeroOrSmall(heads * headDim, hidden, rng));
                writer.WriteLittleBit2Tensor(CanonicalNames.LayerAttnK(0), MakeZeroOrSmall(kvHeads * headDim, hidden, rng));
                writer.WriteLittleBit2Tensor(CanonicalNames.LayerAttnV(0), MakeZeroOrSmall(kvHeads * headDim, hidden, rng));
                writer.WriteLittleBit2Tensor(CanonicalNames.LayerAttnOutput(0), MakeZeroOrSmall(hidden, heads * headDim, rng));
                writer.WriteLittleBit2Tensor(CanonicalNames.LayerFfnGate(0), MakeZeroOrSmall(interm, hidden, rng));
                writer.WriteLittleBit2Tensor(CanonicalNames.LayerFfnUp(0), MakeZeroOrSmall(interm, hidden, rng));
                writer.WriteLittleBit2Tensor(CanonicalNames.LayerFfnDown(0), MakeZeroOrSmall(hidden, interm, rng));

                writer.Finish(cfg, new GltbTokenizerData { Tokens = Enumerable.Range(0, vocab).Select(i => $"t{i}").ToArray() });
            }

            using var runner = GltbGpuRunner.Load(tempPath, gpus[0].AdapterIndex.ToString(), maxSeqLen: 64, kvMode: KvCacheMode.Fp16);
            float[] logitsSingle = new float[vocab];
            int argSingle = runner.ForwardToken(tokenId: 5, pos: 0, logitsSingle, computeLogits: true);
            Assert.True(argSingle >= 0 && argSingle < vocab);
            Assert.All(logitsSingle, v => Assert.True(float.IsFinite(v)));

            float[] logitsPrefill = new float[vocab];
            runner.PrefillTokens([5, 11, 17], startPos: 0, logitsPrefill, computeLastLogits: true);
            Assert.All(logitsPrefill, v => Assert.True(float.IsFinite(v)));
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void ModelEncoder_HybridRoundtrip_GltbGpuRunner_LogitParity()
    {
        var gpus = GetHardwareGpus();
        Assert.NotEmpty(gpus);

        GltbTensorKind[] salientKinds = [GltbTensorKind.F16, GltbTensorKind.Q8_0Aligned];
        foreach (var salKind in salientKinds)
        {
            string tempPath = Path.Combine(Path.GetTempPath(), $"r2_roundtrip_{salKind}_{Guid.NewGuid():N}.gltb");
            try
            {
                using var source = new SyntheticTinyModelSource(
                    seed: 900 + (int)salKind,
                    vocabSize: 64,
                    hiddenSize: 128,
                    intermediateSize: 256,
                    numLayers: 2,
                    numHeads: 4,
                    numKvHeads: 2,
                    headDim: 32,
                    useYarn: true,
                    hasQkNorm: true,
                    hasQkvBias: true,
                    tiedEmbeddings: false);

                var encOpts = new EncoderOptions
                {
                    TargetBpw = 1.0,
                    UseResidualCompensation = true,
                    JointItqIterations = 5,
                    AdmmIterations = 2,
                    CalibrationAlpha = 0.0f,
                    SalientFraction = 0.03,
                    SalientMethod = SalientSelectionMethod.WeightRms,
                    SalientWeightKind = salKind,
                    UseGpu = false,
                    Seed = 42
                };

                var cfg = ModelEncoder.EncodeModel(source, tempPath, encOpts, backend: null);
                Assert.True(cfg.SalientFraction > 0.0);

                // Compute CPU reference logits from dequantized .gltb weights
                int[] promptTokens = [1, 7, 15, 29];
                float[] cpuLogits = ComputeCpuGltbForwardLogits(tempPath, promptTokens);

                foreach (var gpu in gpus)
                {
                    using var runner = GltbGpuRunner.Load(tempPath, gpu.AdapterIndex.ToString(), maxSeqLen: 128, kvMode: KvCacheMode.Fp16);

                    // 1. Token-by-token ForwardToken
                    float[] gpuSingleLogits = new float[cfg.VocabSize];
                    int gpuArgSingle = -1;
                    for (int p = 0; p < promptTokens.Length; p++)
                    {
                        gpuArgSingle = runner.ForwardToken(
                            promptTokens[p],
                            p,
                            p == promptTokens.Length - 1 ? gpuSingleLogits : default,
                            computeLogits: p == promptTokens.Length - 1);
                    }

                    // 2. Batched PrefillTokens
                    float[] gpuBatchLogits = new float[cfg.VocabSize];
                    runner.PrefillTokens(promptTokens, startPos: 0, gpuBatchLogits, computeLastLogits: true);

                    AssertMaxDiff(cpuLogits, gpuSingleLogits, 5e-3f, $"GPU[{gpu.AdapterIndex}] HybridRoundtrip({salKind}) Single vs CPU");
                    AssertMaxDiff(cpuLogits, gpuBatchLogits, 5e-3f, $"GPU[{gpu.AdapterIndex}] HybridRoundtrip({salKind}) Prefill vs CPU");
                    Assert.Equal(ArgMax(cpuLogits), gpuArgSingle);
                    Assert.Equal(ArgMax(cpuLogits), ArgMax(gpuBatchLogits));
                }
            }
            finally
            {
                if (File.Exists(tempPath)) File.Delete(tempPath);
            }
        }
    }

    private static (LittleBit2Tensor Tensor, GltbSalientBlock? Salient, float[] FullWeight) CreateSyntheticHybridMatrix(
        int rows,
        int cols,
        int rank,
        int salientCount,
        GltbTensorKind salientKind,
        bool includeResidual,
        Random rng)
    {
        float[] w = CreateRandomFloats(rows * cols, rng, 0.2f);
        uint[] salCols = [];
        GltbSalientBlock? salient = null;

        if (salientCount > 0)
        {
            var chosen = new SortedSet<int>();
            while (chosen.Count < salientCount)
                chosen.Add(rng.Next(cols));
            salCols = chosen.Select(c => (uint)c).ToArray();

            if (salientKind == GltbTensorKind.F16)
            {
                Half[] halves = new Half[rows * salientCount];
                for (int r = 0; r < rows; r++)
                {
                    for (int s = 0; s < salientCount; s++)
                    {
                        int col = (int)salCols[s];
                        Half hw = (Half)w[r * cols + col];
                        halves[r * salientCount + s] = hw;
                        w[r * cols + col] = 0.0f;
                    }
                }
                salient = new GltbSalientBlock(rows, GltbTensorKind.F16, salCols, MemoryMarshal.AsBytes(halves.AsSpan()).ToArray());
            }
            else
            {
                float[] salF32 = new float[rows * salientCount];
                for (int r = 0; r < rows; r++)
                {
                    for (int s = 0; s < salientCount; s++)
                    {
                        int col = (int)salCols[s];
                        salF32[r * salientCount + s] = w[r * cols + col];
                        w[r * cols + col] = 0.0f;
                    }
                }
                byte[] q8 = GpuQuantBlocks.QuantizeQ8_0Aligned(salF32, rows, salientCount);
                salient = new GltbSalientBlock(rows, GltbTensorKind.Q8_0Aligned, salCols, q8);
            }
        }

        var ltb = LittleBit2Quantizer.Quantize(w, rows, cols, new LittleBit2Options
        {
            Rank = rank,
            UseResidualCompensation = includeResidual,
            JointItqIterations = 2
        });
        for (int s = 0; s < salCols.Length; s++)
        {
            int col = (int)salCols[s];
            ltb.Primary.ColScales[col] = (Half)0.0f;
            if (ltb.Residual is { } res)
                res.ColScales[col] = (Half)0.0f;
        }

        // Reconstruct exact effective matrix = Dequant(ltb) + Dequant(salient)
        float[] full = new float[rows * cols];
        LittleBit2Quantizer.Dequantize(ltb, full);
        if (salient != null)
        {
            if (salient.WeightKind == GltbTensorKind.F16)
            {
                var halves = salient.WeightsAsHalf();
                for (int r = 0; r < rows; r++)
                    for (int s = 0; s < salientCount; s++)
                        full[r * cols + (int)salCols[s]] += (float)halves[r * salientCount + s];
            }
            else
            {
                float[] deq = new float[rows * salientCount];
                GpuQuantBlocks.DequantizeQ8_0Aligned(salient.WeightBytes, rows, salientCount, deq);
                for (int r = 0; r < rows; r++)
                    for (int s = 0; s < salientCount; s++)
                        full[r * cols + (int)salCols[s]] += deq[r * salientCount + s];
            }
        }

        return (ltb, salient, full);
    }

    private static float[] CpuSalientMatMul(
        GltbSalientBlock salient,
        float[] fullW,
        float[] x,
        int rows,
        int cols,
        int batchSize,
        float[]? initialY)
    {
        float[] y = initialY != null ? (float[])initialY.Clone() : new float[batchSize * rows];
        uint[] salCols = salient.ColIndices;
        int k = salient.SalientCount;
        float[] salWeights = new float[rows * k];
        if (salient.WeightKind == GltbTensorKind.F16)
        {
            var halves = salient.WeightsAsHalf();
            for (int i = 0; i < salWeights.Length; i++) salWeights[i] = (float)halves[i];
        }
        else
        {
            GpuQuantBlocks.DequantizeQ8_0Aligned(salient.WeightBytes, rows, k, salWeights);
        }

        for (int t = 0; t < batchSize; t++)
        {
            for (int r = 0; r < rows; r++)
            {
                double acc = 0.0;
                for (int s = 0; s < k; s++)
                    acc += salWeights[r * k + s] * x[t * cols + (int)salCols[s]];
                y[t * rows + r] += (float)acc;
            }
        }
        _ = fullW;
        return y;
    }

    private static float[] CpuMatMul(float[] w, float[] x, int rows, int cols, int batchSize, float[]? biasOrInitialY)
    {
        float[] y = new float[batchSize * rows];
        for (int t = 0; t < batchSize; t++)
        {
            for (int r = 0; r < rows; r++)
            {
                double acc = 0.0;
                int wOff = r * cols;
                int xOff = t * cols;
                for (int c = 0; c < cols; c++)
                    acc += w[wOff + c] * x[xOff + c];
                float baseVal = biasOrInitialY == null
                    ? 0.0f
                    : (biasOrInitialY.Length == rows ? biasOrInitialY[r] : biasOrInitialY[t * rows + r]);
                y[t * rows + r] = baseVal + (float)acc;
            }
        }
        return y;
    }

    private static void CpuRmsNormHeads(float[] x, ReadOnlySpan<float> w, int nHeads, int headDim, float eps)
    {
        for (int h = 0; h < nHeads; h++)
        {
            int off = h * headDim;
            double sumSq = 0.0;
            for (int d = 0; d < headDim; d++)
                sumSq += (double)x[off + d] * x[off + d];
            float rrms = 1.0f / MathF.Sqrt((float)(sumSq / headDim) + eps);
            for (int d = 0; d < headDim; d++)
                x[off + d] = x[off + d] * rrms * w[d];
        }
    }

    private static void CpuYarnRope(
        float[] q,
        float[] k,
        int nHeadsQ,
        int nHeadsKv,
        int headDim,
        int startPos,
        int batchSize,
        float theta,
        float freqScale,
        GltbRopeLayout layout,
        float yarnLow,
        float yarnHigh,
        float yarnInvFactor,
        float yarnAttnFactor)
    {
        int halfDim = headDim / 2;
        for (int t = 0; t < batchSize; t++)
        {
            int pos = startPos + t;
            void ApplyHeads(float[] arr, int nHeads)
            {
                for (int h = 0; h < nHeads; h++)
                {
                    int baseIdx = (t * nHeads + h) * headDim;
                    for (int i = 0; i < halfDim; i++)
                    {
                        float freq = (1.0f / MathF.Pow(theta, (2.0f * i) / headDim)) * freqScale;
                        if (yarnInvFactor < 0.999999f)
                        {
                            float denom = MathF.Max(yarnHigh - yarnLow, 1e-4f);
                            float ramp = Math.Clamp((i - yarnLow) / denom, 0.0f, 1.0f);
                            freq *= (1.0f - ramp) + ramp * yarnInvFactor;
                        }
                        float angle = pos * freq;
                        float c = MathF.Cos(angle) * yarnAttnFactor;
                        float s = MathF.Sin(angle) * yarnAttnFactor;
                        int idx0 = layout == GltbRopeLayout.NeoX ? baseIdx + i : baseIdx + 2 * i;
                        int idx1 = layout == GltbRopeLayout.NeoX ? baseIdx + i + halfDim : baseIdx + 2 * i + 1;
                        float v0 = arr[idx0];
                        float v1 = arr[idx1];
                        arr[idx0] = v0 * c - v1 * s;
                        arr[idx1] = v0 * s + v1 * c;
                    }
                }
            }

            ApplyHeads(q, nHeadsQ);
            ApplyHeads(k, nHeadsKv);
        }
    }

    private static float[] ComputeCpuGltbForwardLogits(string gltbPath, int[] tokens)
    {
        using var reader = new GltbReader(gltbPath);
        var cfg = reader.Config;
        int h = cfg.HiddenSize;
        int qDim = cfg.NumAttentionHeads * cfg.HeadDim;
        int kvDim = cfg.NumKeyValueHeads * cfg.HeadDim;
        int inter = cfg.IntermediateSize;
        int seqLen = tokens.Length;
        float attnScale = 1.0f / MathF.Sqrt(cfg.HeadDim);

        float[] emb = reader.ReadFloatTensor(CanonicalNames.TokenEmbd);
        float[] outNorm = reader.ReadFloatTensor(CanonicalNames.OutputNorm);
        float[] lmHead = !cfg.TiedEmbeddings && reader.HasTensor(CanonicalNames.Output)
            ? reader.ReadFloatTensor(CanonicalNames.Output)
            : emb;

        var (yLow, yHigh, yInv, yAttn) = GltbGpuRunner.ComputeYarnParameters(cfg);

        float[] x = new float[seqLen * h];
        for (int t = 0; t < seqLen; t++)
            emb.AsSpan(tokens[t] * h, h).CopyTo(x.AsSpan(t * h, h));

        for (int l = 0; l < cfg.NumLayers; l++)
        {
            float[] attnNorm = reader.ReadFloatTensor(CanonicalNames.LayerAttnNorm(l));
            float[] ffnNorm = reader.ReadFloatTensor(CanonicalNames.LayerFfnNorm(l));
            float[] wQ = reader.ReadFloatTensor(CanonicalNames.LayerAttnQ(l));
            float[] wK = reader.ReadFloatTensor(CanonicalNames.LayerAttnK(l));
            float[] wV = reader.ReadFloatTensor(CanonicalNames.LayerAttnV(l));
            float[] wO = reader.ReadFloatTensor(CanonicalNames.LayerAttnOutput(l));
            float[] wGate = reader.ReadFloatTensor(CanonicalNames.LayerFfnGate(l));
            float[] wUp = reader.ReadFloatTensor(CanonicalNames.LayerFfnUp(l));
            float[] wDown = reader.ReadFloatTensor(CanonicalNames.LayerFfnDown(l));

            float[]? qBias = reader.HasTensor(CanonicalNames.LayerAttnQBias(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnQBias(l)) : null;
            float[]? kBias = reader.HasTensor(CanonicalNames.LayerAttnKBias(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnKBias(l)) : null;
            float[]? vBias = reader.HasTensor(CanonicalNames.LayerAttnVBias(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnVBias(l)) : null;
            float[]? qNorm = reader.HasTensor(CanonicalNames.LayerAttnQNorm(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnQNorm(l)) : null;
            float[]? kNorm = reader.HasTensor(CanonicalNames.LayerAttnKNorm(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnKNorm(l)) : null;

            float[] xNorm = CpuRmsNormBatch(x, attnNorm, seqLen, h, cfg.RmsNormEps);
            float[] q = CpuMatMul(wQ, xNorm, qDim, h, seqLen, qBias);
            float[] k = CpuMatMul(wK, xNorm, kvDim, h, seqLen, kBias);
            float[] v = CpuMatMul(wV, xNorm, kvDim, h, seqLen, vBias);

            for (int t = 0; t < seqLen; t++)
            {
                if (qNorm != null)
                {
                    float[] qTok = q.AsSpan(t * qDim, qDim).ToArray();
                    CpuRmsNormHeads(qTok, qNorm, cfg.NumAttentionHeads, cfg.HeadDim, cfg.RmsNormEps);
                    qTok.CopyTo(q.AsSpan(t * qDim, qDim));
                }
                if (kNorm != null)
                {
                    float[] kTok = k.AsSpan(t * kvDim, kvDim).ToArray();
                    CpuRmsNormHeads(kTok, kNorm, cfg.NumKeyValueHeads, cfg.HeadDim, cfg.RmsNormEps);
                    kTok.CopyTo(k.AsSpan(t * kvDim, kvDim));
                }
            }

            CpuYarnRope(q, k, cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.HeadDim, 0, seqLen, cfg.RopeTheta, cfg.RopeFreqScale, cfg.RopeLayout, yLow, yHigh, yInv, yAttn);

            float[] attnOut = new float[seqLen * qDim];
            int groupSize = cfg.NumAttentionHeads / cfg.NumKeyValueHeads;
            for (int t = 0; t < seqLen; t++)
            {
                for (int head = 0; head < cfg.NumAttentionHeads; head++)
                {
                    int hKv = head / groupSize;
                    float[] scores = new float[t + 1];
                    float maxS = float.NegativeInfinity;
                    for (int s = 0; s <= t; s++)
                    {
                        double dot = 0.0;
                        for (int d = 0; d < cfg.HeadDim; d++)
                            dot += q[(t * cfg.NumAttentionHeads + head) * cfg.HeadDim + d] * k[(s * cfg.NumKeyValueHeads + hKv) * cfg.HeadDim + d];
                        scores[s] = (float)dot * attnScale;
                        if (scores[s] > maxS) maxS = scores[s];
                    }
                    double sumExp = 0.0;
                    for (int s = 0; s <= t; s++)
                    {
                        scores[s] = MathF.Exp(scores[s] - maxS);
                        sumExp += scores[s];
                    }
                    for (int d = 0; d < cfg.HeadDim; d++)
                    {
                        double val = 0.0;
                        for (int s = 0; s <= t; s++)
                            val += (scores[s] / sumExp) * v[(s * cfg.NumKeyValueHeads + hKv) * cfg.HeadDim + d];
                        attnOut[(t * cfg.NumAttentionHeads + head) * cfg.HeadDim + d] = (float)val;
                    }
                }
            }

            x = CpuMatMul(wO, attnOut, h, qDim, seqLen, x);
            float[] fNorm = CpuRmsNormBatch(x, ffnNorm, seqLen, h, cfg.RmsNormEps);
            float[] gate = CpuMatMul(wGate, fNorm, inter, h, seqLen, null);
            float[] up = CpuMatMul(wUp, fNorm, inter, h, seqLen, null);
            for (int i = 0; i < gate.Length; i++)
                gate[i] = (gate[i] / (1.0f + MathF.Exp(-gate[i]))) * up[i];
            x = CpuMatMul(wDown, gate, h, inter, seqLen, x);
        }

        float[] lastX = x.AsSpan((seqLen - 1) * h, h).ToArray();
        float[] lastNorm = CpuRmsNormBatch(lastX, outNorm, 1, h, cfg.RmsNormEps);
        return CpuMatMul(lmHead, lastNorm, cfg.VocabSize, h, 1, null);
    }

    private static float[] CpuRmsNormBatch(float[] x, float[] w, int batch, int size, float eps)
    {
        float[] dst = new float[batch * size];
        for (int t = 0; t < batch; t++)
        {
            int off = t * size;
            double sumSq = 0.0;
            for (int i = 0; i < size; i++)
                sumSq += (double)x[off + i] * x[off + i];
            float rrms = 1.0f / MathF.Sqrt((float)(sumSq / size) + eps);
            for (int i = 0; i < size; i++)
                dst[off + i] = x[off + i] * rrms * w[i];
        }
        return dst;
    }

    private static float[] CreateRandomFloats(int count, Random rng, float scale)
    {
        float[] arr = new float[count];
        for (int i = 0; i < count; i++)
            arr[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
        return arr;
    }

    private static void AssertMaxDiff(float[] expected, float[] actual, float tolerance, string label)
    {
        Assert.Equal(expected.Length, actual.Length);
        float maxDiff = 0.0f;
        int worstIdx = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"{label}: non-finite actual[{i}]={actual[i]}");
            float d = MathF.Abs(expected[i] - actual[i]);
            if (d > maxDiff)
            {
                maxDiff = d;
                worstIdx = i;
            }
        }
        if (maxDiff > tolerance)
        {
            Assert.Fail($"{label}: maxDiff={maxDiff:E3} > tol={tolerance:E3} at idx={worstIdx} (exp={expected[worstIdx]}, act={actual[worstIdx]}).");
        }
    }

    private static int ArgMax(float[] values)
    {
        int best = 0;
        float bestVal = float.NegativeInfinity;
        for (int i = 0; i < values.Length; i++)
        {
            if (values[i] > bestVal)
            {
                bestVal = values[i];
                best = i;
            }
        }
        return best;
    }

    private sealed class SyntheticTinyModelSource : IModelSource
    {
        private readonly Dictionary<string, (int Rows, int Cols, float[] Data)> _tensors = new(StringComparer.Ordinal);

        public GltbModelConfig Config { get; }
        public GltbTokenizerData Tokenizer { get; }

        public SyntheticTinyModelSource(
            int seed,
            int vocabSize,
            int hiddenSize,
            int intermediateSize,
            int numLayers,
            int numHeads,
            int numKvHeads,
            int headDim,
            bool useYarn,
            bool hasQkNorm,
            bool hasQkvBias,
            bool tiedEmbeddings)
        {
            var rng = new Random(seed);
            int qDim = numHeads * headDim;
            int kvDim = numKvHeads * headDim;

            Config = new GltbModelConfig
            {
                Architecture = GltbArchitecture.Qwen3,
                ModelName = "synthetic-r2-tiny",
                VocabSize = vocabSize,
                HiddenSize = hiddenSize,
                IntermediateSize = intermediateSize,
                NumLayers = numLayers,
                NumAttentionHeads = numHeads,
                NumKeyValueHeads = numKvHeads,
                HeadDim = headDim,
                MaxPositionEmbeddings = 8192,
                RmsNormEps = 1e-6f,
                RopeTheta = 1000000.0f,
                RopeFreqScale = 1.0f,
                RopeLayout = GltbRopeLayout.NeoX,
                RopeScalingType = useYarn ? "yarn" : null,
                RopeScalingFactor = useYarn ? 4.0f : 1.0f,
                RopeOriginalContextLength = useYarn ? 2048 : 0,
                RopeYarnBetaFast = 32.0f,
                RopeYarnBetaSlow = 1.0f,
                RopeYarnAttnFactor = useYarn ? 1.1386f : 1.0f,
                HasQkvBias = hasQkvBias,
                HasQkNorm = hasQkNorm,
                TiedEmbeddings = tiedEmbeddings,
                BosTokenId = 0,
                EosTokenIds = [1]
            };

            Tokenizer = new GltbTokenizerData
            {
                Tokens = Enumerable.Range(0, vocabSize).Select(i => $"w{i}").ToArray(),
                ModelType = "gpt2"
            };

            Add(CanonicalNames.TokenEmbd, vocabSize, hiddenSize, CreateRandomFloats(vocabSize * hiddenSize, rng, 0.25f));
            Add(CanonicalNames.OutputNorm, 1, hiddenSize, CreateRandomFloats(hiddenSize, rng, 0.5f).Select(v => MathF.Abs(v) + 0.5f).ToArray());
            if (!tiedEmbeddings)
                Add(CanonicalNames.Output, vocabSize, hiddenSize, CreateRandomFloats(vocabSize * hiddenSize, rng, 0.2f));

            for (int l = 0; l < numLayers; l++)
            {
                Add(CanonicalNames.LayerAttnNorm(l), 1, hiddenSize, CreateRandomFloats(hiddenSize, rng, 0.3f).Select(v => MathF.Abs(v) + 0.5f).ToArray());
                Add(CanonicalNames.LayerFfnNorm(l), 1, hiddenSize, CreateRandomFloats(hiddenSize, rng, 0.3f).Select(v => MathF.Abs(v) + 0.5f).ToArray());
                Add(CanonicalNames.LayerAttnQ(l), qDim, hiddenSize, CreateRandomFloats(qDim * hiddenSize, rng, 0.15f));
                Add(CanonicalNames.LayerAttnK(l), kvDim, hiddenSize, CreateRandomFloats(kvDim * hiddenSize, rng, 0.15f));
                Add(CanonicalNames.LayerAttnV(l), kvDim, hiddenSize, CreateRandomFloats(kvDim * hiddenSize, rng, 0.15f));
                Add(CanonicalNames.LayerAttnOutput(l), hiddenSize, qDim, CreateRandomFloats(hiddenSize * qDim, rng, 0.15f));
                Add(CanonicalNames.LayerFfnGate(l), intermediateSize, hiddenSize, CreateRandomFloats(intermediateSize * hiddenSize, rng, 0.15f));
                Add(CanonicalNames.LayerFfnUp(l), intermediateSize, hiddenSize, CreateRandomFloats(intermediateSize * hiddenSize, rng, 0.15f));
                Add(CanonicalNames.LayerFfnDown(l), hiddenSize, intermediateSize, CreateRandomFloats(hiddenSize * intermediateSize, rng, 0.15f));

                if (hasQkvBias)
                {
                    Add(CanonicalNames.LayerAttnQBias(l), 1, qDim, CreateRandomFloats(qDim, rng, 0.1f));
                    Add(CanonicalNames.LayerAttnKBias(l), 1, kvDim, CreateRandomFloats(kvDim, rng, 0.1f));
                    Add(CanonicalNames.LayerAttnVBias(l), 1, kvDim, CreateRandomFloats(kvDim, rng, 0.1f));
                }

                if (hasQkNorm)
                {
                    Add(CanonicalNames.LayerAttnQNorm(l), 1, headDim, CreateRandomFloats(headDim, rng, 0.3f).Select(v => MathF.Abs(v) + 0.5f).ToArray());
                    Add(CanonicalNames.LayerAttnKNorm(l), 1, headDim, CreateRandomFloats(headDim, rng, 0.3f).Select(v => MathF.Abs(v) + 0.5f).ToArray());
                }
            }
        }

        private void Add(string name, int rows, int cols, float[] data) => _tensors[name] = (rows, cols, data);

        public bool HasTensor(string canonicalName) => _tensors.ContainsKey(canonicalName);

        public (int Rows, int Cols) GetShape(string canonicalName)
        {
            var t = _tensors[canonicalName];
            return (t.Rows, t.Cols);
        }

        public float[] ReadTensorF32(string canonicalName) => (float[])_tensors[canonicalName].Data.Clone();

        public void Dispose()
        {
        }
    }
}
