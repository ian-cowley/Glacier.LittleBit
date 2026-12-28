namespace Glacier.LittleBit.Tests;

using System;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.IO;
using Glacier.LittleBit.Runtime;
using Glacier.Quant.Kernels;
using Xunit;

public sealed class R1KernelTests
{
    private const string ModelQ8 = @"D:\GlacierModels\littlebit\qwen3-8b-0.55bpw.gltb";
    private const string ModelQ4 = @"D:\GlacierModels\littlebit\qwen3-8b-0.55bpw-q4eh.gltb";

    [Theory]
    [Trait("Hardware", "Gpu")]
    [InlineData("4060")]
    [InlineData("890m")]
    public void Ltb2Gemv_Load4_Fused_And_Group_MatchCpuReference(string deviceQuery)
    {
        if (!OperatingSystem.IsWindows()) return;
        using var backend = TryCreateBackend(deviceQuery);
        if (backend is null) return;

        // Test odd uWords (rank=64 -> 1 word, rank=192 -> 3 words), odd vWords (cols=320 -> 5 words),
        // and non-multiple-of-4 tail elements (cols=300, rank=67).
        var shapes = new (int Rows, int Cols, int Rank, bool Residual)[]
        {
            (128, 320, 64, false),
            (131, 300, 67, true),
            (256, 512, 192, true)
        };

        var rng = new Random(101);
        foreach (var (rows, cols, rank, residual) in shapes)
        {
            var tensor = MakeRandomTensor(rows, cols, rank, residual, rng);
            float[] x = MakeRandomFloats(cols, rng);
            float[] yInit = MakeRandomFloats(rows, rng);
            float[] cpuY = new float[rows];
            LittleBit2Quantizer.MatVecMul(tensor, x, cpuY);
            for (int i = 0; i < rows; i++) cpuY[i] += yInit[i];

            var (dMatBuf, dMat) = backend.UploadStandaloneMatrix(tensor);
            using (dMatBuf)
            using (var dX = backend.UploadFloatBuffer(x))
            using (var dZSmall = backend.CreateBuffer((ulong)rank * sizeof(float)))
            using (var dZFused = backend.CreateBuffer((ulong)(((rank + 3) & ~3) * (residual ? 2 : 1)) * sizeof(float)))
            using (var dY = backend.UploadFloatBuffer(yInit))
            using (var dYFused = backend.UploadFloatBuffer(yInit))
            {
                // 1) Legacy 1x-rank dZ fallback path
                backend.BeginCommandList();
                backend.DispatchLtb2MatVec(dMat, dX, dZSmall, dY, accumulateY: true);
                backend.EndAndSubmit(wait: true);

                float[] gpuY = new float[rows];
                backend.DownloadFloats(dY, gpuY);
                AssertMaxDiff(cpuY, gpuY, 1e-3f, $"{deviceQuery} legacy Ltb2 {rows}x{cols} r={rank} res={residual}");

                // 2) Fused Stage1+Stage2 path
                backend.BeginCommandList();
                backend.DispatchLtb2MatVec(dMat, dX, dZFused, dYFused, accumulateY: true);
                backend.EndAndSubmit(wait: true);

                float[] gpuYFused = new float[rows];
                backend.DownloadFloats(dYFused, gpuYFused);
                AssertMaxDiff(cpuY, gpuYFused, 1e-3f, $"{deviceQuery} fused Ltb2 {rows}x{cols} r={rank} res={residual}");
            }
        }

        // 3) DispatchLtb2MatVecGroup with 3 independent projections & 3 separate zScratch buffers
        int gRows = 128, gCols = 300, gRank = 67;
        var m0 = MakeRandomTensor(gRows, gCols, gRank, true, rng);
        var m1 = MakeRandomTensor(gRows, gCols, gRank, true, rng);
        var m2 = MakeRandomTensor(gRows, gCols, gRank, false, rng);
        float[] gx = MakeRandomFloats(gCols, rng);
        float[] c0 = new float[gRows], c1 = new float[gRows], c2 = new float[gRows];
        LittleBit2Quantizer.MatVecMul(m0, gx, c0);
        LittleBit2Quantizer.MatVecMul(m1, gx, c1);
        LittleBit2Quantizer.MatVecMul(m2, gx, c2);

        var (b0, dm0) = backend.UploadStandaloneMatrix(m0);
        var (b1, dm1) = backend.UploadStandaloneMatrix(m1);
        var (b2, dm2) = backend.UploadStandaloneMatrix(m2);
        using (b0) using (b1) using (b2)
        using (var dGx = backend.UploadFloatBuffer(gx))
        using (var dz0 = backend.CreateBuffer(256UL * sizeof(float)))
        using (var dz1 = backend.CreateBuffer(256UL * sizeof(float)))
        using (var dz2 = backend.CreateBuffer(256UL * sizeof(float)))
        using (var dy0 = backend.CreateBuffer((ulong)gRows * sizeof(float)))
        using (var dy1 = backend.CreateBuffer((ulong)gRows * sizeof(float)))
        using (var dy2 = backend.CreateBuffer((ulong)gRows * sizeof(float)))
        {
            backend.BeginCommandList();
            backend.DispatchLtb2MatVecGroup(
            [
                new Ltb2MatVecDispatch(dm0, dGx, dz0, dy0),
                new Ltb2MatVecDispatch(dm1, dGx, dz1, dy1),
                new Ltb2MatVecDispatch(dm2, dGx, dz2, dy2)
            ]);
            backend.EndAndSubmit(wait: true);

            float[] o0 = new float[gRows], o1 = new float[gRows], o2 = new float[gRows];
            backend.DownloadFloats(dy0, o0);
            backend.DownloadFloats(dy1, o1);
            backend.DownloadFloats(dy2, o2);
            AssertMaxDiff(c0, o0, 1e-3f, $"{deviceQuery} group[0]");
            AssertMaxDiff(c1, o1, 1e-3f, $"{deviceQuery} group[1]");
            AssertMaxDiff(c2, o2, 1e-3f, $"{deviceQuery} group[2]");
        }
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [InlineData("4060")]
    [InlineData("890m")]
    public void DenseGemv_Q8AndQ4_Load4FastPath_And_ScalarFallback_MatchCpu(string deviceQuery)
    {
        if (!OperatingSystem.IsWindows()) return;
        using var backend = TryCreateBackend(deviceQuery);
        if (backend is null) return;

        var rng = new Random(202);
        // cols=128 & 512 hit (blocks_per_row % 4 == 0) Load4 fast path;
        // cols=96 & 100 hit (blocks_per_row % 4 != 0) scalar fallback + partial block tail.
        foreach (int cols in new[] { 96, 100, 128, 512 })
        {
            int rows = 67;
            float[] w = MakeRandomFloats(rows * cols, rng);
            float[] x = MakeRandomFloats(cols, rng);

            byte[] q8Bytes = GpuQuantBlocks.QuantizeQ8_0Aligned(w, rows, cols);
            float[] q8Dequant = new float[rows * cols];
            GpuQuantBlocks.DequantizeQ8_0Aligned(q8Bytes, rows, cols, q8Dequant);
            float[] cpuQ8 = CpuMatVec(q8Dequant, x, rows, cols);

            byte[] q4Bytes = GpuQuantBlocks.QuantizeQ4_0Aligned(w, rows, cols);
            float[] q4Dequant = new float[rows * cols];
            GpuQuantBlocks.DequantizeQ4_0Aligned(q4Bytes, rows, cols, q4Dequant);
            float[] cpuQ4 = CpuMatVec(q4Dequant, x, rows, cols);

            using var dQ8 = backend.UploadBuffer(q8Bytes);
            using var dQ4 = backend.UploadBuffer(q4Bytes);
            using var dX = backend.UploadFloatBuffer(x);
            using var dY = backend.CreateBuffer((ulong)rows * sizeof(float));

            backend.BeginCommandList();
            backend.DispatchDenseGemv(GltbTensorKind.Q8_0Aligned, dQ8, dX, dY, rows, cols);
            backend.EndAndSubmit(wait: true);
            float[] gpuQ8 = new float[rows];
            backend.DownloadFloats(dY, gpuQ8);
            AssertMaxDiff(cpuQ8, gpuQ8, 1e-3f, $"{deviceQuery} Q8 cols={cols}");

            backend.BeginCommandList();
            backend.DispatchDenseGemv(GltbTensorKind.Q4_0Aligned, dQ4, dX, dY, rows, cols);
            backend.EndAndSubmit(wait: true);
            float[] gpuQ4 = new float[rows];
            backend.DownloadFloats(dY, gpuQ4);
            AssertMaxDiff(cpuQ4, gpuQ4, 1e-3f, $"{deviceQuery} Q4 cols={cols}");
        }
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [InlineData("4060")]
    [InlineData("890m")]
    public void FusedRmsNormHeadsRoPE_MatchesSeparateDispatches(string deviceQuery)
    {
        if (!OperatingSystem.IsWindows()) return;
        using var backend = TryCreateBackend(deviceQuery);
        if (backend is null) return;

        var rng = new Random(303);
        int nHeadsQ = 8, nHeadsKv = 2, headDim = 128, pos = 17;
        float eps = 1e-6f, theta = 1_000_000f, scale = 1.0f;

        foreach (var layout in new[] { GltbRopeLayout.NeoX, GltbRopeLayout.Interleaved })
        foreach (bool qkNorm in new[] { false, true })
        {
            float[] qInit = MakeRandomFloats(nHeadsQ * headDim, rng);
            float[] kInit = MakeRandomFloats(nHeadsKv * headDim, rng);
            float[] normW = MakeRandomFloats(headDim * 2, rng);

            using var dW = backend.UploadFloatBuffer(normW);
            using var dQRef = backend.UploadFloatBuffer(qInit);
            using var dKRef = backend.UploadFloatBuffer(kInit);
            using var dQFused = backend.UploadFloatBuffer(qInit);
            using var dKFused = backend.UploadFloatBuffer(kInit);

            ulong qOff = 0UL;
            ulong kOff = (ulong)headDim * sizeof(float);

            backend.BeginCommandList();
            if (qkNorm)
            {
                backend.DispatchRmsNormHeads(dQRef, dW, qOff, nHeadsQ, headDim, eps);
                backend.DispatchRmsNormHeads(dKRef, dW, kOff, nHeadsKv, headDim, eps);
                backend.Barrier([dQRef, dKRef]);
            }
            backend.DispatchRoPE(dQRef, dKRef, nHeadsQ, nHeadsKv, headDim, pos, theta, scale, layout);
            backend.EndAndSubmit(wait: true);

            backend.BeginCommandList();
            backend.DispatchRmsNormHeadsRoPE(dQFused, dKFused, dW, qOff, kOff, qkNorm, qkNorm, nHeadsQ, nHeadsKv, headDim, eps, pos, theta, scale, layout);
            backend.EndAndSubmit(wait: true);

            float[] qRef = new float[qInit.Length], qFused = new float[qInit.Length];
            float[] kRef = new float[kInit.Length], kFused = new float[kInit.Length];
            backend.DownloadFloats(dQRef, qRef);
            backend.DownloadFloats(dQFused, qFused);
            backend.DownloadFloats(dKRef, kRef);
            backend.DownloadFloats(dKFused, kFused);

            AssertMaxDiff(qRef, qFused, 1e-4f, $"{deviceQuery} Q {layout} qkNorm={qkNorm}");
            AssertMaxDiff(kRef, kFused, 1e-4f, $"{deviceQuery} K {layout} qkNorm={qkNorm}");
        }
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [InlineData("4060", KvCacheMode.Fp16)]
    [InlineData("4060", KvCacheMode.Q4_0)]
    [InlineData("890m", KvCacheMode.Fp16)]
    [InlineData("890m", KvCacheMode.Q4_0)]
    public void BatchedPrefillKernels_MatchSequentialSingleTokenOutputs(string deviceQuery, KvCacheMode kvMode)
    {
        if (!OperatingSystem.IsWindows()) return;
        using var backend = TryCreateBackend(deviceQuery);
        if (backend is null) return;

        var rng = new Random(404);
        int batchSize = 19;
        int startPos = 5;
        int maxSeqLen = 64;
        int hidden = 256;
        int nHeadsQ = 4, nHeadsKv = 2, headDim = 64;
        int qDim = nHeadsQ * headDim, kvDim = nHeadsKv * headDim;

        // 1. Ltb2MatMulBatch (odd stride + residual + accumulateY)
        if (kvMode == KvCacheMode.Fp16)
        {
            var ltbMat = MakeRandomTensor(hidden, hidden, 67, residual: true, rng);
            float[] xBatch = MakeRandomFloats(batchSize * hidden, rng);
            float[] yInit = MakeRandomFloats(batchSize * hidden, rng);
            float[] cpuY = new float[batchSize * hidden];
            LittleBit2Quantizer.MatMul(ltbMat, xBatch, batchSize, cpuY);
            for (int i = 0; i < cpuY.Length; i++) cpuY[i] += yInit[i];

            var (dMatBuf, dMat) = backend.UploadStandaloneMatrix(ltbMat);
            using (dMatBuf)
            using (var dXB = backend.UploadFloatBuffer(xBatch))
            using (var dZB = backend.CreateBuffer((ulong)batchSize * 128UL * sizeof(float)))
            using (var dYB = backend.UploadFloatBuffer(yInit))
            {
                backend.BeginCommandList();
                backend.DispatchLtb2MatMulBatch(dMat, dXB, dZB, dYB, batchSize, accumulateY: true);
                backend.EndAndSubmit(wait: true);

                float[] gpuY = new float[batchSize * hidden];
                backend.DownloadFloats(dYB, gpuY);
                AssertMaxDiff(cpuY, gpuY, 1e-3f, $"{deviceQuery} Ltb2MatMulBatch");
            }
        }

        // 2. Causal AttentionGqaBatch vs sequential KvCacheStore + AttentionGqa
        {
            float[] qAll = MakeRandomFloats((startPos + batchSize) * qDim, rng);
            float[] kAll = MakeRandomFloats((startPos + batchSize) * kvDim, rng);
            float[] vAll = MakeRandomFloats((startPos + batchSize) * kvDim, rng);
            float attnScale = 1.0f / MathF.Sqrt(headDim);

            var dummyCfg = new GltbModelConfig
            {
                NumAttentionHeads = nHeadsQ,
                NumKeyValueHeads = nHeadsKv,
                HeadDim = headDim,
                NumLayers = 1
            };
            ulong kvBytes = VramBudgetGuard.ComputePerLayerKvBytes(dummyCfg, maxSeqLen, kvMode) / 2UL;

            using var kCacheSeq = backend.CreateBuffer(kvBytes);
            using var vCacheSeq = backend.CreateBuffer(kvBytes);
            using var kCacheBat = backend.CreateBuffer(kvBytes);
            using var vCacheBat = backend.CreateBuffer(kvBytes);

            float[] seqOut = new float[batchSize * qDim];
            using (var dQ1 = backend.CreateBuffer((ulong)qDim * sizeof(float)))
            using (var dK1 = backend.CreateBuffer((ulong)kvDim * sizeof(float)))
            using (var dV1 = backend.CreateBuffer((ulong)kvDim * sizeof(float)))
            using (var dO1 = backend.CreateBuffer((ulong)qDim * sizeof(float)))
            {
                for (int p = 0; p < startPos + batchSize; p++)
                {
                    backend.UpdateBuffer(dQ1, MemoryMarshal.AsBytes(qAll.AsSpan(p * qDim, qDim)));
                    backend.UpdateBuffer(dK1, MemoryMarshal.AsBytes(kAll.AsSpan(p * kvDim, kvDim)));
                    backend.UpdateBuffer(dV1, MemoryMarshal.AsBytes(vAll.AsSpan(p * kvDim, kvDim)));
                    backend.BeginCommandList();
                    backend.DispatchKvCacheStore(kvMode, dK1, dV1, kCacheSeq, vCacheSeq, nHeadsKv, headDim, maxSeqLen, p);
                    if (p >= startPos)
                    {
                        backend.Barrier([kCacheSeq, vCacheSeq]);
                        backend.DispatchAttentionGqa(kvMode, dQ1, kCacheSeq, vCacheSeq, dO1, nHeadsQ, nHeadsKv, headDim, maxSeqLen, p, attnScale);
                    }
                    backend.EndAndSubmit(wait: true);
                    if (p >= startPos)
                        backend.DownloadFloats(dO1, seqOut.AsSpan((p - startPos) * qDim, qDim));
                }
            }

            float[] batOut = new float[batchSize * qDim];
            using (var dKPrefix = backend.CreateBuffer((ulong)kvDim * sizeof(float)))
            using (var dVPrefix = backend.CreateBuffer((ulong)kvDim * sizeof(float)))
            using (var dQB = backend.UploadFloatBuffer(qAll.AsSpan(startPos * qDim, batchSize * qDim)))
            using (var dKB = backend.UploadFloatBuffer(kAll.AsSpan(startPos * kvDim, batchSize * kvDim)))
            using (var dVB = backend.UploadFloatBuffer(vAll.AsSpan(startPos * kvDim, batchSize * kvDim)))
            using (var dOB = backend.CreateBuffer((ulong)batchSize * (ulong)qDim * sizeof(float)))
            {
                for (int p = 0; p < startPos; p++)
                {
                    backend.UpdateBuffer(dKPrefix, MemoryMarshal.AsBytes(kAll.AsSpan(p * kvDim, kvDim)));
                    backend.UpdateBuffer(dVPrefix, MemoryMarshal.AsBytes(vAll.AsSpan(p * kvDim, kvDim)));
                    backend.BeginCommandList();
                    backend.DispatchKvCacheStore(kvMode, dKPrefix, dVPrefix, kCacheBat, vCacheBat, nHeadsKv, headDim, maxSeqLen, p);
                    backend.EndAndSubmit(wait: true);
                }

                backend.BeginCommandList();
                backend.DispatchKvCacheStoreBatch(kvMode, dKB, dVB, kCacheBat, vCacheBat, nHeadsKv, headDim, maxSeqLen, startPos, batchSize);
                backend.Barrier([kCacheBat, vCacheBat]);
                backend.DispatchAttentionGqaBatch(kvMode, dQB, kCacheBat, vCacheBat, dOB, nHeadsQ, nHeadsKv, headDim, maxSeqLen, startPos, batchSize, attnScale);
                backend.EndAndSubmit(wait: true);
                backend.DownloadFloats(dOB, batOut);
            }

            AssertMaxDiff(seqOut, batOut, 1e-4f, $"{deviceQuery} AttentionGqaBatch {kvMode}");
        }

        // 3. Elementwise & Norm & RoPE & Embed batched kernels vs sequential single-token dispatches
        if (kvMode == KvCacheMode.Fp16)
        {
            // EmbedLookupBatch (Q8_0Aligned & Q4_0Aligned)
            int vocab = 32;
            int[] tokIds = [0, 3, 7, 15, 31];
            float[] embWeights = MakeRandomFloats(vocab * hidden, rng);
            byte[] embQ8 = GpuQuantBlocks.QuantizeQ8_0Aligned(embWeights, vocab, hidden);
            using (var dEmb = backend.UploadBuffer(embQ8))
            using (var dIds = backend.UploadBuffer(MemoryMarshal.AsBytes(tokIds.AsSpan())))
            using (var dSeq = backend.CreateBuffer((ulong)hidden * sizeof(float)))
            using (var dBat = backend.CreateBuffer((ulong)tokIds.Length * (ulong)hidden * sizeof(float)))
            {
                float[] seqEmb = new float[tokIds.Length * hidden];
                for (int t = 0; t < tokIds.Length; t++)
                {
                    backend.BeginCommandList();
                    backend.DispatchEmbedLookup(GltbTensorKind.Q8_0Aligned, dEmb, tokIds[t], dSeq, hidden);
                    backend.EndAndSubmit(wait: true);
                    backend.DownloadFloats(dSeq, seqEmb.AsSpan(t * hidden, hidden));
                }

                backend.BeginCommandList();
                backend.DispatchEmbedLookupBatch(GltbTensorKind.Q8_0Aligned, dEmb, dIds, dBat, tokIds.Length, hidden);
                backend.EndAndSubmit(wait: true);
                float[] batEmb = new float[tokIds.Length * hidden];
                backend.DownloadFloats(dBat, batEmb);
                AssertMaxDiff(seqEmb, batEmb, 1e-5f, $"{deviceQuery} EmbedLookupQ8Batch");
            }

            byte[] embQ4 = GpuQuantBlocks.QuantizeQ4_0Aligned(embWeights, vocab, hidden);
            using (var dEmbQ4 = backend.UploadBuffer(embQ4))
            using (var dIdsQ4 = backend.UploadBuffer(MemoryMarshal.AsBytes(tokIds.AsSpan())))
            using (var dSeqQ4 = backend.CreateBuffer((ulong)hidden * sizeof(float)))
            using (var dBatQ4 = backend.CreateBuffer((ulong)tokIds.Length * (ulong)hidden * sizeof(float)))
            {
                float[] seqEmbQ4 = new float[tokIds.Length * hidden];
                for (int t = 0; t < tokIds.Length; t++)
                {
                    backend.BeginCommandList();
                    backend.DispatchEmbedLookup(GltbTensorKind.Q4_0Aligned, dEmbQ4, tokIds[t], dSeqQ4, hidden);
                    backend.EndAndSubmit(wait: true);
                    backend.DownloadFloats(dSeqQ4, seqEmbQ4.AsSpan(t * hidden, hidden));
                }

                backend.BeginCommandList();
                backend.DispatchEmbedLookupBatch(GltbTensorKind.Q4_0Aligned, dEmbQ4, dIdsQ4, dBatQ4, tokIds.Length, hidden);
                backend.EndAndSubmit(wait: true);
                float[] batEmbQ4 = new float[tokIds.Length * hidden];
                backend.DownloadFloats(dBatQ4, batEmbQ4);
                AssertMaxDiff(seqEmbQ4, batEmbQ4, 1e-5f, $"{deviceQuery} EmbedLookupQ4Batch");
            }

            // RmsNormBatch, RmsNormHeadsBatch, RoPEBatch, SwiGLUBatch, VecAddBatch
            float[] normW = MakeRandomFloats(hidden, rng);
            float[] headW = MakeRandomFloats(headDim, rng);
            float[] xIn = MakeRandomFloats(batchSize * hidden, rng);
            float[] upIn = MakeRandomFloats(batchSize * hidden, rng);
            float[] qIn = MakeRandomFloats(batchSize * qDim, rng);
            float[] kIn = MakeRandomFloats(batchSize * kvDim, rng);

            using var dNormW = backend.UploadFloatBuffer(normW);
            using var dHeadW = backend.UploadFloatBuffer(headW);
            using var dXBat = backend.UploadFloatBuffer(xIn);
            using var dDstBat = backend.CreateBuffer((ulong)batchSize * (ulong)hidden * sizeof(float));
            using var dUpBat = backend.UploadFloatBuffer(upIn);
            using var dQBat = backend.UploadFloatBuffer(qIn);
            using var dKBat = backend.UploadFloatBuffer(kIn);

            backend.BeginCommandList();
            backend.DispatchRmsNormBatch(dXBat, dNormW, 0UL, dDstBat, hidden, batchSize, 1e-6f);
            backend.Barrier(dDstBat);
            backend.DispatchSwiGLUBatch(dDstBat, dUpBat, dDstBat, hidden, batchSize);
            backend.Barrier(dDstBat);
            backend.DispatchVecAddBatch(dUpBat, dDstBat, hidden, batchSize);
            backend.DispatchRmsNormHeadsBatch(dQBat, dHeadW, 0UL, nHeadsQ, headDim, batchSize, 1e-6f);
            backend.Barrier(dQBat);
            backend.DispatchRoPEBatch(dQBat, dKBat, nHeadsQ, nHeadsKv, headDim, startPos, batchSize, 10000f, 1.0f, GltbRopeLayout.NeoX);
            backend.EndAndSubmit(wait: true);

            float[] batDstOut = new float[batchSize * hidden];
            float[] batQOut = new float[batchSize * qDim];
            float[] batKOut = new float[batchSize * kvDim];
            backend.DownloadFloats(dDstBat, batDstOut);
            backend.DownloadFloats(dQBat, batQOut);
            backend.DownloadFloats(dKBat, batKOut);

            float[] seqDstOut = new float[batchSize * hidden];
            float[] seqQOut = new float[batchSize * qDim];
            float[] seqKOut = new float[batchSize * kvDim];
            using var dX1 = backend.CreateBuffer((ulong)hidden * sizeof(float));
            using var dDst1 = backend.CreateBuffer((ulong)hidden * sizeof(float));
            using var dUp1 = backend.CreateBuffer((ulong)hidden * sizeof(float));
            using var dQ1b = backend.CreateBuffer((ulong)qDim * sizeof(float));
            using var dK1b = backend.CreateBuffer((ulong)kvDim * sizeof(float));

            for (int t = 0; t < batchSize; t++)
            {
                backend.UpdateBuffer(dX1, MemoryMarshal.AsBytes(xIn.AsSpan(t * hidden, hidden)));
                backend.UpdateBuffer(dUp1, MemoryMarshal.AsBytes(upIn.AsSpan(t * hidden, hidden)));
                backend.UpdateBuffer(dQ1b, MemoryMarshal.AsBytes(qIn.AsSpan(t * qDim, qDim)));
                backend.UpdateBuffer(dK1b, MemoryMarshal.AsBytes(kIn.AsSpan(t * kvDim, kvDim)));

                backend.BeginCommandList();
                backend.DispatchRmsNorm(dX1, dNormW, 0UL, dDst1, hidden, 1e-6f);
                backend.Barrier(dDst1);
                backend.DispatchSwiGLU(dDst1, dUp1, dDst1, hidden);
                backend.Barrier(dDst1);
                backend.DispatchVecAdd(dUp1, dDst1, hidden);
                backend.DispatchRmsNormHeads(dQ1b, dHeadW, 0UL, nHeadsQ, headDim, 1e-6f);
                backend.Barrier(dQ1b);
                backend.DispatchRoPE(dQ1b, dK1b, nHeadsQ, nHeadsKv, headDim, startPos + t, 10000f, 1.0f, GltbRopeLayout.NeoX);
                backend.EndAndSubmit(wait: true);

                backend.DownloadFloats(dDst1, seqDstOut.AsSpan(t * hidden, hidden));
                backend.DownloadFloats(dQ1b, seqQOut.AsSpan(t * qDim, qDim));
                backend.DownloadFloats(dK1b, seqKOut.AsSpan(t * kvDim, kvDim));
            }

            AssertMaxDiff(seqDstOut, batDstOut, 1e-4f, $"{deviceQuery} RmsNorm+SwiGLU+VecAddBatch");
            AssertMaxDiff(seqQOut, batQOut, 1e-4f, $"{deviceQuery} RmsNormHeads+RoPEBatch Q");
            AssertMaxDiff(seqKOut, batKOut, 1e-4f, $"{deviceQuery} RoPEBatch K");
        }
    }

    [Fact]
    public void VramBudgetGuard_AccountsOddStridePadding_And_Batch32Scratch()
    {
        var cfg = new GltbModelConfig
        {
            VocabSize = 151936,
            HiddenSize = 4096,
            IntermediateSize = 12288,
            NumLayers = 2,
            NumAttentionHeads = 32,
            NumKeyValueHeads = 8,
            HeadDim = 128,
            MaxPositionEmbeddings = 4096
        };

        // Rank 64 => uWords = 1 (odd -> +8 B/row); cols 320 => vWords = 5 (odd -> +8 B/rank).
        var oddTensors = new[]
        {
            new GltbTensorEntry { Name = "blk.0.attn_q.weight", Kind = GltbTensorKind.LittleBit2, Rows = 1000, Cols = 320, ByteLength = 100_000, PrimaryRank = 64, ResidualRank = 64 }
        };
        var evenTensors = new[]
        {
            new GltbTensorEntry { Name = "blk.0.attn_q.weight", Kind = GltbTensorKind.LittleBit2, Rows = 1000, Cols = 256, ByteLength = 100_000, PrimaryRank = 128, ResidualRank = 128 }
        };
        var dev = new GpuDeviceDescriptor
        {
            AdapterIndex = 0,
            Name = "Test GPU",
            DedicatedVideoMemory = 8UL * 1024 * 1024 * 1024,
            LiveLocalBudget = 7_500_000_000UL,
            IsUnifiedMemoryApu = false
        };

        var estOdd = VramBudgetGuard.EstimateRequirements(cfg, oddTensors, dev, 2048, KvCacheMode.Fp16);
        var estEven = VramBudgetGuard.EstimateRequirements(cfg, evenTensors, dev, 2048, KvCacheMode.Fp16);
        ulong expectedOddPad = 2UL * (1000UL * 8UL + 64UL * 8UL);
        Assert.Equal(100_000UL + 512UL + expectedOddPad, estOdd.BodyWeightsBytes);
        Assert.Equal(100_000UL + 512UL, estEven.BodyWeightsBytes);

        var estB1 = VramBudgetGuard.EstimateRequirements(cfg, evenTensors, dev, 2048, KvCacheMode.Fp16, prefillBatchSize: 1);
        var estB32 = VramBudgetGuard.EstimateRequirements(cfg, evenTensors, dev, 2048, KvCacheMode.Fp16, prefillBatchSize: 32);
        Assert.True(estB32.ActivationScratchBytes > estB1.ActivationScratchBytes);

        if (File.Exists(ModelQ8))
        {
            using var reader = new GltbReader(ModelQ8);
            var rtx4060Sim = new GpuDeviceDescriptor
            {
                AdapterIndex = 0,
                Name = "RTX 4060 Sim",
                DedicatedVideoMemory = 8_342_470_656UL,
                LiveLocalBudget = 7_537_164_288UL, // ~6804 MiB usable after 384 MiB reserve
                LiveLocalUsage = 0UL,
                IsUnifiedMemoryApu = false
            };
            var estModel = VramBudgetGuard.ValidateOrThrow(reader.Config, reader.Tensors, rtx4060Sim, 4096, KvCacheMode.Fp16);
            Assert.True(estModel.FitsInBudget);
        }
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [InlineData("4060", ModelQ8, KvCacheMode.Fp16)]
    [InlineData("4060", ModelQ4, KvCacheMode.Fp16)]
    [InlineData("4060", ModelQ8, KvCacheMode.Q4_0)]
    [InlineData("890m", ModelQ8, KvCacheMode.Fp16)]
    [InlineData("890m", ModelQ4, KvCacheMode.Fp16)]
    public void Runner_PrefillTokens_MatchesSequentialForwardToken_And_Contract1(string deviceQuery, string modelPath, KvCacheMode kvMode)
    {
        if (!OperatingSystem.IsWindows() || !File.Exists(modelPath)) return;

        int[] tokens;
        float[] seqLogits;
        int seqLastTok;
        int split;

        using (var seqRunner = GltbGpuRunner.Load(modelPath, deviceQuery, maxSeqLen: 512, kvMode))
        {
            Assert.Equal(seqRunner.MaxSeqLen, seqRunner.MaxContextLength);
            Assert.NotNull(seqRunner.Config);
            Assert.NotNull(seqRunner.Tokenizer);

            tokens = seqRunner.Tokenizer.Encode(
                "Explain matrix multiplication on modern GPUs in clear technical detail across multiple sentences so the prompt exceeds thirty-two tokens easily for chunked prefill testing.");
            if (tokens.Length <= GltbGpuRunner.PrefillBatchSize)
            {
                int[] padded = new int[40];
                for (int i = 0; i < padded.Length; i++)
                    padded[i] = tokens[i % tokens.Length];
                tokens = padded;
            }

            seqLogits = new float[seqRunner.Config.VocabSize];
            seqLastTok = -1;
            for (int i = 0; i < tokens.Length; i++)
                seqLastTok = seqRunner.ForwardToken(tokens[i], i, seqLogits, computeLogits: i == tokens.Length - 1);

            split = tokens.Length - 7;
        }

        using (var batRunner = GltbGpuRunner.Load(modelPath, deviceQuery, maxSeqLen: 512, kvMode))
        {
            float[] batLogits = new float[batRunner.Config.VocabSize];
            batRunner.PrefillTokens(tokens.AsSpan(0, split), startPos: 0, default, computeLastLogits: false);
            batRunner.PrefillTokens(tokens.AsSpan(split), startPos: split, batLogits, computeLastLogits: true);

            int batLastTok = batRunner.SampleNextToken(batLogits, temperature: 0.0f, topP: 1.0f, topK: 0, repetitionPenalty: 1.0f, tokens);
            Assert.Equal(seqLastTok, batLastTok);
            float tol = kvMode == KvCacheMode.Fp16 ? 1e-2f : 2.5f;
            AssertMaxDiff(seqLogits, batLogits, tol, $"{deviceQuery} {Path.GetFileName(modelPath)} {kvMode}");
        }
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [InlineData("4060")]
    [InlineData("890m")]
    public void RmsNormHeadsRoPE_GqaLargeQ_And_HeadDim320Fallback_MatchSeparateDispatches(string deviceQuery)
    {
        if (!OperatingSystem.IsWindows()) return;
        using var backend = TryCreateBackend(deviceQuery);
        if (backend is null) return;

        var rng = new Random(505);
        foreach (var (nHeadsQ, nHeadsKv, headDim) in new[] { (128, 2, 256), (8, 2, 320) })
        {
            foreach (var layout in new[] { GltbRopeLayout.NeoX, GltbRopeLayout.Interleaved })
            {
                float[] qInit = MakeRandomFloats(nHeadsQ * headDim, rng);
                float[] kInit = MakeRandomFloats(nHeadsKv * headDim, rng);
                float[] normW = MakeRandomFloats(headDim * 2, rng);

                using var dW = backend.UploadFloatBuffer(normW);
                using var dQRef = backend.UploadFloatBuffer(qInit);
                using var dKRef = backend.UploadFloatBuffer(kInit);
                using var dQFused = backend.UploadFloatBuffer(qInit);
                using var dKFused = backend.UploadFloatBuffer(kInit);

                ulong qOff = 0UL;
                ulong kOff = (ulong)headDim * sizeof(float);

                backend.BeginCommandList();
                backend.DispatchRmsNormHeads(dQRef, dW, qOff, nHeadsQ, headDim, 1e-6f);
                backend.DispatchRmsNormHeads(dKRef, dW, kOff, nHeadsKv, headDim, 1e-6f);
                backend.Barrier([dQRef, dKRef]);
                backend.DispatchRoPE(dQRef, dKRef, nHeadsQ, nHeadsKv, headDim, 13, 1_000_000f, 1.0f, layout);
                backend.EndAndSubmit(wait: true);

                backend.BeginCommandList();
                backend.DispatchRmsNormHeadsRoPE(dQFused, dKFused, dW, qOff, kOff, true, true, nHeadsQ, nHeadsKv, headDim, 1e-6f, 13, 1_000_000f, 1.0f, layout);
                backend.EndAndSubmit(wait: true);

                float[] qRef = new float[qInit.Length], qFused = new float[qInit.Length];
                float[] kRef = new float[kInit.Length], kFused = new float[kInit.Length];
                backend.DownloadFloats(dQRef, qRef);
                backend.DownloadFloats(dQFused, qFused);
                backend.DownloadFloats(dKRef, kRef);
                backend.DownloadFloats(dKFused, kFused);

                AssertMaxDiff(qRef, qFused, 1e-4f, $"{deviceQuery} Q hDim={headDim} {layout}");
                AssertMaxDiff(kRef, kFused, 1e-4f, $"{deviceQuery} K hDim={headDim} {layout}");
            }
        }
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [InlineData("4060")]
    [InlineData("890m")]
    public void Ltb2_HasBias_And_BatchEdgeShapes_MatchCpuReference(string deviceQuery)
    {
        if (!OperatingSystem.IsWindows()) return;
        using var backend = TryCreateBackend(deviceQuery);
        if (backend is null) return;

        var rng = new Random(606);

        // 1. Standalone DispatchLtb2MatMulBatch across odd shapes, tight zScratch, res=false/true, accumulateY=false/true
        var batchCases = new (int Rows, int Cols, int Rank, int Batch, bool Residual, bool AccumulateY)[]
        {
            (129, 64, 64, 17, false, false),
            (129, 64, 64, 17, true, true),
            (129, 96, 1, 17, false, false),
            (129, 96, 1, 16, true, true),
            (300, 64, 1, 17, false, true),
            (300, 128, 67, 17, true, false)
        };

        foreach (var (rows, cols, rank, batch, residual, accumulateY) in batchCases)
        {
            var tensor = MakeRandomTensor(rows, cols, rank, residual, rng);
            float[] xBatch = MakeRandomFloats(batch * cols, rng);
            float[] yInit = MakeRandomFloats(batch * rows, rng);
            float[] cpuY = new float[batch * rows];
            LittleBit2Quantizer.MatMul(tensor, xBatch, batch, cpuY);
            if (accumulateY)
            {
                for (int i = 0; i < cpuY.Length; i++) cpuY[i] += yInit[i];
            }

            var (dMatBuf, dMat) = backend.UploadStandaloneMatrix(tensor);
            using (dMatBuf)
            using (var dXB = backend.UploadFloatBuffer(xBatch))
            using (var dZB = backend.CreateBuffer((ulong)batch * (ulong)rank * sizeof(float)))
            using (var dYB = backend.UploadFloatBuffer(yInit))
            {
                backend.BeginCommandList();
                backend.DispatchLtb2MatMulBatch(dMat, dXB, dZB, dYB, batch, accumulateY: accumulateY);
                backend.EndAndSubmit(wait: true);

                float[] gpuY = new float[batch * rows];
                backend.DownloadFloats(dYB, gpuY);
                AssertMaxDiff(cpuY, gpuY, 1e-3f, $"{deviceQuery} MatMulBatch {rows}x{cols} r={rank} b={batch} res={residual} acc={accumulateY}");
            }
        }

        // 2. hasBias: true on both DispatchLtb2MatVec (fused & legacy) and DispatchLtb2MatMulBatch via UploadLayer
        int d = 128, r = 64, bLen = 17;
        var tq = MakeRandomTensor(d, d, r, true, rng);
        var tk = MakeRandomTensor(d, d, r, true, rng);
        var tv = MakeRandomTensor(d, d, r, false, rng);
        var to = MakeRandomTensor(d, d, r, true, rng);
        var tg = MakeRandomTensor(d, d, r, false, rng);
        var tu = MakeRandomTensor(d, d, r, false, rng);
        var td = MakeRandomTensor(d, d, r, false, rng);
        float[] norm = MakeRandomFloats(d, rng);
        float[] qBias = MakeRandomFloats(d, rng);

        using var layer = backend.UploadLayer(tq, tk, tv, to, tg, tu, td, norm, norm, qBias, [], [], [], []);
        float[] xSingle = MakeRandomFloats(d, rng);
        float[] yInitSingle = MakeRandomFloats(d, rng);
        float[] cpuBiasSingle = new float[d];
        LittleBit2Quantizer.MatVecMul(tq, xSingle, cpuBiasSingle);
        for (int i = 0; i < d; i++) cpuBiasSingle[i] += qBias[i] + yInitSingle[i];

        using (var dX1 = backend.UploadFloatBuffer(xSingle))
        using (var dZ1 = backend.CreateBuffer((ulong)r * 2UL * sizeof(float)))
        using (var dZ1Leg = backend.CreateBuffer((ulong)r * sizeof(float)))
        using (var dY1 = backend.UploadFloatBuffer(yInitSingle))
        using (var dY1Leg = backend.UploadFloatBuffer(yInitSingle))
        {
            backend.BeginCommandList();
            backend.DispatchLtb2MatVec(layer.AttnQ, dX1, dZ1, dY1, layer, layer.QBiasOffset, hasBias: true, accumulateY: true);
            backend.EndAndSubmit(wait: true);
            float[] gpuY1 = new float[d];
            backend.DownloadFloats(dY1, gpuY1);
            AssertMaxDiff(cpuBiasSingle, gpuY1, 1e-3f, $"{deviceQuery} fused hasBias");

            backend.BeginCommandList();
            backend.DispatchLtb2MatVec(layer.AttnQ, dX1, dZ1Leg, dY1Leg, layer, layer.QBiasOffset, hasBias: true, accumulateY: true);
            backend.EndAndSubmit(wait: true);
            float[] gpuY1Leg = new float[d];
            backend.DownloadFloats(dY1Leg, gpuY1Leg);
            AssertMaxDiff(cpuBiasSingle, gpuY1Leg, 1e-3f, $"{deviceQuery} legacy hasBias");
        }

        float[] xBat = MakeRandomFloats(bLen * d, rng);
        float[] yInitBat = MakeRandomFloats(bLen * d, rng);
        float[] cpuBiasBat = new float[bLen * d];
        LittleBit2Quantizer.MatMul(tq, xBat, bLen, cpuBiasBat);
        for (int t = 0; t < bLen; t++)
            for (int i = 0; i < d; i++)
                cpuBiasBat[t * d + i] += qBias[i] + yInitBat[t * d + i];

        using (var dXB = backend.UploadFloatBuffer(xBat))
        using (var dZB = backend.CreateBuffer((ulong)bLen * (ulong)r * sizeof(float)))
        using (var dYB = backend.UploadFloatBuffer(yInitBat))
        {
            backend.BeginCommandList();
            backend.DispatchLtb2MatMulBatch(layer.AttnQ, dXB, dZB, dYB, bLen, layer, layer.QBiasOffset, hasBias: true, accumulateY: true);
            backend.EndAndSubmit(wait: true);
            float[] gpuYB = new float[bLen * d];
            backend.DownloadFloats(dYB, gpuYB);
            AssertMaxDiff(cpuBiasBat, gpuYB, 1e-3f, $"{deviceQuery} batch hasBias");
        }
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [InlineData("4060")]
    [InlineData("890m")]
    public void Ltb2_151936x4096_CompletesWithoutHang_And_MatchesCpuParity(string deviceQuery)
    {
        if (!OperatingSystem.IsWindows()) return;
        using var backend = TryCreateBackend(deviceQuery);
        if (backend is null) return;

        const int rows = 151936;
        const int cols = 4096;
        const int rank = 256;
        var rng = new Random(707);
        var tensor = MakeRandomTensor(rows, cols, rank, residual: true, rng);
        float[] x = MakeRandomFloats(cols, rng);
        float[] cpuY = new float[rows];
        LittleBit2Quantizer.MatVecMul(tensor, x, cpuY);

        var (dMatBuf, dMat) = backend.UploadStandaloneMatrix(tensor);
        using (dMatBuf)
        using (var dX = backend.UploadFloatBuffer(x))
        using (var dZSmall = backend.CreateBuffer((ulong)rank * sizeof(float)))
        using (var dZFused = backend.CreateBuffer((ulong)rank * 2UL * sizeof(float)))
        using (var dY = backend.CreateBuffer((ulong)rows * sizeof(float)))
        {
            backend.BeginCommandList();
            backend.DispatchLtb2MatVec(dMat, dX, dZSmall, dY);
            backend.EndAndSubmit(wait: true);

            float[] gpuY = new float[rows];
            backend.DownloadFloats(dY, gpuY);
            AssertMaxDiff(cpuY, gpuY, 1e-3f, $"{deviceQuery} 151936x4096 legacy");

            backend.BeginCommandList();
            backend.DispatchLtb2MatVec(dMat, dX, dZFused, dY);
            backend.EndAndSubmit(wait: true);
            backend.DownloadFloats(dY, gpuY);
            AssertMaxDiff(cpuY, gpuY, 1e-3f, $"{deviceQuery} 151936x4096 fused");
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void SampleNextToken_TopKZero_IsFast_And_Correct()
    {
        if (!OperatingSystem.IsWindows() || !File.Exists(ModelQ4)) return;

        using var runner = GltbGpuRunner.Load(ModelQ4, "4060", maxSeqLen: 128, KvCacheMode.Fp16);
        int vocab = runner.Config.VocabSize;
        float[] logits = new float[vocab];
        for (int i = 0; i < vocab; i++)
            logits[i] = i * 1e-4f;

        // Warmup JIT
        _ = runner.SampleNextToken((float[])logits.Clone(), temperature: 0.8f, topP: 0.9f, topK: 0, repetitionPenalty: 1.0f, [], new Random(1));

        var sw = System.Diagnostics.Stopwatch.StartNew();
        int tok = runner.SampleNextToken((float[])logits.Clone(), temperature: 0.8f, topP: 0.9f, topK: 0, repetitionPenalty: 1.0f, [], new Random(42));
        sw.Stop();

        Assert.InRange(tok, 0, vocab - 1);
        Assert.True(sw.Elapsed.TotalMilliseconds < 50.0, $"SampleNextToken(topK=0) took {sw.Elapsed.TotalMilliseconds:F2} ms >= 50 ms");

        // Repetition penalty + greedy argmax check
        float[] penLogits = (float[])logits.Clone();
        int greedyBefore = runner.SampleNextToken(penLogits, 0.0f, 1.0f, 0, 1.0f, []);
        Assert.Equal(vocab - 1, greedyBefore);
        int greedyAfter = runner.SampleNextToken(penLogits, 0.0f, 1.0f, 0, 2.0f, [vocab - 1]);
        Assert.Equal(vocab - 2, greedyAfter);
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [InlineData("4060")]
    [InlineData("890m")]
    public void Ltb2MatMulBatch_RecycledSmallZScratch_WithResidual_CompletesAndMatchesCpu(string deviceQuery)
    {
        if (!OperatingSystem.IsWindows()) return;
        using var backend = TryCreateBackend(deviceQuery);
        if (backend is null) return;

        var rng = new Random(999);
        var keepAlive = new System.Collections.Generic.List<IDisposable>();
        try
        {
            var t0 = MakeRandomTensor(300, 300, 1, residual: false, rng);
            var (mb0, mat0) = backend.UploadStandaloneMatrix(t0);
            keepAlive.Add(mb0);

            var disposedZs = new System.Collections.Generic.List<IGpuTensorBuffer>();
            foreach (int b in new[] { 1, 16, 17, 32 })
            {
                foreach (bool accY in new[] { false, true })
                {
                    float[] x0 = MakeRandomFloats(b * 300, rng);
                    float[] y0Init = MakeRandomFloats(b * 300, rng);
                    var dx0 = backend.UploadFloatBuffer(x0);
                    var dy0 = backend.UploadFloatBuffer(y0Init);
                    var z0 = backend.CreateBuffer((ulong)b * sizeof(float));
                    keepAlive.Add(dx0);
                    keepAlive.Add(dy0);
                    disposedZs.Add(z0);

                    backend.BeginCommandList();
                    backend.DispatchLtb2MatMulBatch(mat0, dx0, z0, dy0, b, accumulateY: accY);
                    backend.EndAndSubmit(wait: true);

                    float[] gpuY0 = new float[b * 300];
                    backend.DownloadFloats(dy0, gpuY0);
                }
            }

            foreach (var z in disposedZs)
                z.Dispose();

            // Now allocate t1 (300x300, rank=1, res=True), x1, z1 (256 B), y1 and run b=16 accY=false
            var t1 = MakeRandomTensor(300, 300, 1, residual: true, rng);
            float[] x1 = MakeRandomFloats(16 * 300, rng);
            float[] cpuY1 = new float[16 * 300];
            LittleBit2Quantizer.MatMul(t1, x1, 16, cpuY1);

            var (mb1, mat1) = backend.UploadStandaloneMatrix(t1);
            using (mb1)
            using (var dx1 = backend.UploadFloatBuffer(x1))
            using (var dz1 = backend.CreateBuffer(16UL * sizeof(float)))
            using (var dy1 = backend.CreateBuffer(16UL * 300UL * sizeof(float)))
            {
                backend.BeginCommandList();
                backend.DispatchLtb2MatMulBatch(mat1, dx1, dz1, dy1, 16, accumulateY: false);
                backend.EndAndSubmit(wait: true);

                float[] gpuY1 = new float[16 * 300];
                backend.DownloadFloats(dy1, gpuY1);
                AssertMaxDiff(cpuY1, gpuY1, 1e-3f, $"{deviceQuery} recycled z1 residual=true b=16");
            }
        }
        finally
        {
            foreach (var d in keepAlive)
                d.Dispose();
        }
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [InlineData("4060", 16UL * sizeof(float))]
    [InlineData("890m", 16UL * sizeof(float))]
    [InlineData("890m", 4096UL)]
    [InlineData("890m", 65536UL)]
    public void Ltb2MatMulBatch_RecycledZScratch_SizeProbe(string deviceQuery, ulong zBytes)
    {
        if (!OperatingSystem.IsWindows()) return;
        using var backend = TryCreateBackend(deviceQuery);
        if (backend is null) return;

        var rng = new Random(999);
        var keepAlive = new System.Collections.Generic.List<IDisposable>();
        try
        {
            var t0 = MakeRandomTensor(300, 300, 1, residual: false, rng);
            var (mb0, mat0) = backend.UploadStandaloneMatrix(t0);
            keepAlive.Add(mb0);

            var disposedZs = new System.Collections.Generic.List<IGpuTensorBuffer>();
            foreach (int b in new[] { 1, 16, 17, 32 })
            {
                foreach (bool accY in new[] { false, true })
                {
                    float[] x0 = MakeRandomFloats(b * 300, rng);
                    float[] y0Init = MakeRandomFloats(b * 300, rng);
                    var dx0 = backend.UploadFloatBuffer(x0);
                    var dy0 = backend.UploadFloatBuffer(y0Init);
                    var z0 = backend.CreateBuffer(zBytes);
                    keepAlive.Add(dx0);
                    keepAlive.Add(dy0);
                    disposedZs.Add(z0);

                    backend.BeginCommandList();
                    backend.DispatchLtb2MatMulBatch(mat0, dx0, z0, dy0, b, accumulateY: accY);
                    backend.EndAndSubmit(wait: true);

                    float[] gpuY0 = new float[b * 300];
                    backend.DownloadFloats(dy0, gpuY0);
                }
            }

            foreach (var z in disposedZs)
                z.Dispose();

            var t1 = MakeRandomTensor(300, 300, 1, residual: true, rng);
            float[] x1 = MakeRandomFloats(16 * 300, rng);
            float[] cpuY1 = new float[16 * 300];
            LittleBit2Quantizer.MatMul(t1, x1, 16, cpuY1);

            var (mb1, mat1) = backend.UploadStandaloneMatrix(t1);
            using (mb1)
            using (var dx1 = backend.UploadFloatBuffer(x1))
            using (var dz1 = backend.CreateBuffer(zBytes))
            using (var dy1 = backend.CreateBuffer(16UL * 300UL * sizeof(float)))
            {
                backend.BeginCommandList();
                backend.DispatchLtb2MatMulBatch(mat1, dx1, dz1, dy1, 16, accumulateY: false);
                backend.EndAndSubmit(wait: true);

                float[] gpuY1 = new float[16 * 300];
                backend.DownloadFloats(dy1, gpuY1);
                AssertMaxDiff(cpuY1, gpuY1, 1e-3f, $"{deviceQuery} recycled zBytes={zBytes}");
            }
        }
        finally
        {
            foreach (var d in keepAlive)
                d.Dispose();
        }
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [InlineData("4060")]
    [InlineData("890m")]
    public void Ltb2MatMulBatch_AdversarialRecycleMatrix_MatchesCpuReference(string deviceQuery)
    {
        if (!OperatingSystem.IsWindows()) return;
        using var backend = TryCreateBackend(deviceQuery);
        if (backend is null) return;

        var rng = new Random(1234);
        int[] rowsArr = [129, 257, 300];
        int[] colsArr = [64, 65, 96, 160, 192, 193, 257, 300, 513];
        int[] rankArr = [1, 64, 65, 192, 193, 257];
        int[] batchArr = [1, 16, 17, 32];

        int count = 0;
        foreach (int r in rowsArr)
        foreach (int c in colsArr)
        foreach (int k in rankArr)
        {
            if (k > Math.Min(r, c)) continue;
            foreach (bool res in new[] { false, true })
            {
                var tensor = MakeRandomTensor(r, c, k, res, rng);
                var (mb, mat) = backend.UploadStandaloneMatrix(tensor);
                using (mb)
                {
                    foreach (int b in batchArr)
                    {
                        float[] x = MakeRandomFloats(b * c, rng);
                        float[] yInit = MakeRandomFloats(b * r, rng);
                        float[] cpuNoAcc = new float[b * r];
                        LittleBit2Quantizer.MatMul(tensor, x, b, cpuNoAcc);

                        using var dx = backend.UploadFloatBuffer(x);
                        using var dz = backend.CreateBuffer((ulong)b * (ulong)k * sizeof(float));

                        foreach (bool accY in new[] { false, true })
                        {
                            using var dy = backend.UploadFloatBuffer(yInit);
                            backend.BeginCommandList();
                            backend.DispatchLtb2MatMulBatch(mat, dx, dz, dy, b, accumulateY: accY);
                            backend.EndAndSubmit(wait: true);

                            float[] gpuY = new float[b * r];
                            backend.DownloadFloats(dy, gpuY);

                            float[] expected = accY ? new float[b * r] : cpuNoAcc;
                            if (accY)
                            {
                                for (int i = 0; i < expected.Length; i++)
                                    expected[i] = cpuNoAcc[i] + yInit[i];
                            }

                            AssertMaxDiff(expected, gpuY, 1e-3f, $"{deviceQuery} case={count} r={r} c={c} k={k} res={res} b={b} accY={accY}");
                            count++;
                        }
                    }
                }
            }
        }
    }

    private static D3D12LittleBitBackend? TryCreateBackend(string deviceQuery)
    {
        try
        {
            return new D3D12LittleBitBackend(deviceQuery);
        }
        catch (Exception ex) when (ex is ArgumentException or DllNotFoundException or PlatformNotSupportedException or InvalidOperationException or COMException)
        {
            System.Diagnostics.Debug.WriteLine($"TryCreateBackend('{deviceQuery}') skipped: {ex.Message}");
            return null;
        }
    }

    private static LittleBit2Tensor MakeRandomTensor(int rows, int cols, int rank, bool residual, Random rng)
    {
        LittleBit2Path MakePath()
        {
            int uStride = (rank + 63) >> 6;
            int vStride = (cols + 63) >> 6;
            ulong[] uBits = new ulong[rows * uStride];
            ulong[] vBits = new ulong[rank * vStride];
            for (int i = 0; i < uBits.Length; i++) uBits[i] = ((ulong)(uint)rng.Next() << 32) | (uint)rng.Next();
            for (int i = 0; i < vBits.Length; i++) vBits[i] = ((ulong)(uint)rng.Next() << 32) | (uint)rng.Next();
            Half[] h = new Half[rows];
            Half[] g = new Half[cols];
            Half[] ell = new Half[rank];
            for (int i = 0; i < rows; i++) h[i] = (Half)(0.02f + (float)rng.NextDouble() * 0.05f);
            for (int j = 0; j < cols; j++) g[j] = (Half)(0.02f + (float)rng.NextDouble() * 0.05f);
            for (int k = 0; k < rank; k++) ell[k] = (Half)(0.02f + (float)rng.NextDouble() * 0.05f);
            return new LittleBit2Path(rows, cols, rank, uBits, vBits, h, g, ell);
        }

        return new LittleBit2Tensor(rows, cols, MakePath(), residual ? MakePath() : null);
    }

    private static float[] MakeRandomFloats(int count, Random rng)
    {
        float[] arr = new float[count];
        for (int i = 0; i < count; i++)
            arr[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return arr;
    }

    private static float[] CpuMatVec(float[] wRowMajor, float[] x, int rows, int cols)
    {
        float[] y = new float[rows];
        for (int r = 0; r < rows; r++)
        {
            double sum = 0.0;
            int off = r * cols;
            for (int c = 0; c < cols; c++)
                sum += (double)wRowMajor[off + c] * x[c];
            y[r] = (float)sum;
        }
        return y;
    }

    private static void AssertMaxDiff(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, float tolerance, string label)
    {
        Assert.Equal(expected.Length, actual.Length);
        float maxDiff = 0.0f;
        for (int i = 0; i < expected.Length; i++)
        {
            float d = MathF.Abs(expected[i] - actual[i]);
            if (d > maxDiff) maxDiff = d;
        }
        Assert.True(maxDiff <= tolerance, $"{label}: maxDiff={maxDiff} > tolerance={tolerance}");
    }
}
