namespace Glacier.LittleBit.Tests;

using System;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using Glacier.LittleBit.Encoder;
using Glacier.LittleBit.Gpu;
using Glacier.Quant.Kernels;
using Vortice.D3DCompiler;
using Xunit;

public sealed class R4GpuEncoderTests
{
    [Fact]
    public void AllEncoderShaders_CompileStrictlyAsCs50()
    {
        string[] shaders =
        [
            EncoderGpuShaders.TiledGemm,
            EncoderGpuShaders.ColScaleF32,
            EncoderGpuShaders.UnpackLtb2U,
            EncoderGpuShaders.UnpackLtb2V,
            EncoderGpuShaders.NewtonSchulzPrep,
            EncoderGpuShaders.NewtonSchulzPrepStrided,
            EncoderGpuShaders.QdwhBuildAugmentedB,
            EncoderGpuShaders.ScaleF32InPlace,
            EncoderGpuShaders.ZeroU32,
            EncoderGpuShaders.ColScaleStridedF32,
            EncoderGpuShaders.TiledGemmStrided64,
            EncoderGpuShaders.TiledGemmStrided32,
            EncoderGpuShaders.MaxDiagF32,
            EncoderGpuShaders.ApplyShiftDiagonal,
            EncoderGpuShaders.ZeroLowerTriangle,
            EncoderGpuShaders.CopySubmatrixF32,
            EncoderGpuShaders.CholeskyDiagBlock32,
            EncoderGpuShaders.Mgs2Dots,
            EncoderGpuShaders.Mgs2Axpy,
            EncoderGpuShaders.Mgs2NormAndScale,
            EncoderGpuShaders.Mgs2InjectCanonical,
            EncoderGpuShaders.ItqSignAndDiffCount,
            EncoderGpuShaders.PolarRowColAbsReduce,
            EncoderGpuShaders.PolarComputeInvScale,
            EncoderGpuShaders.PolarTransposeScale,
            EncoderGpuShaders.PolarCheckGramError,
            EncoderGpuShaders.PackRowMajorSignBits,
            EncoderGpuShaders.InitInvSqrt,
            EncoderGpuShaders.AbsGemvNormal,
            EncoderGpuShaders.AbsGemvTranspose,
            EncoderGpuShaders.ReduceColsPartials,
            EncoderGpuShaders.VecNormalizeScale,
            EncoderGpuShaders.DotAndScaleDualSvid,
            EncoderGpuShaders.VecMulF32,
            EncoderGpuShaders.BuildScaledSignMatrix,
            EncoderGpuShaders.CreateAdmmCoordDescentShader(2048),
            EncoderGpuShaders.CreateAdmmCoordDescentShader(6144),
            EncoderGpuShaders.AdmmCoordDescentGlobal,
            EncoderGpuShaders.ComputeScaleBalanceFactors,
            EncoderGpuShaders.QuantizeScalesFp16,
            EncoderGpuShaders.TransposePackBits,
            EncoderGpuShaders.FusedFrobeniusErrorSq,
            EncoderGpuShaders.SumSquaresF32
        ];

        foreach (string hlsl in shaders)
        {
            Assert.DoesNotContain("WaveActive", hlsl, StringComparison.Ordinal);
            Assert.DoesNotContain("WaveReadLane", hlsl, StringComparison.Ordinal);
            Assert.DoesNotContain("uint64_t", hlsl, StringComparison.Ordinal);

            if (OperatingSystem.IsWindows())
            {
                var bytecode = Compiler.Compile(hlsl, "main", "r4test.hlsl", "cs_5_0");
                Assert.False(bytecode.IsEmpty);
            }
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void TiledGemmStrided64And32_MatchCpuReference_AllModesAndUnalignedShapes()
    {
        var devices = D3D12ComputeDevice.EnumerateDevices();
        if (devices.Count == 0) return;

        using var backend = new D3D12LittleBitBackend(devices[0].AdapterIndex.ToString());
        using var enc = new D3D12EncoderBackend(backend.ComputeDevice);

        // Test both TiledGemmStrided64 (>=128 and >=32 tiles) and TiledGemmStrided32 (<128)
        (int M, int N, int K)[] shapes =
        [
            (67, 93, 55),     // exercises TiledGemmStrided32, non-multiple of 4
            (137, 193, 71),   // exercises TiledGemmStrided32 (<32 tiles of 64), non-multiple of 4
            (513, 385, 131),  // exercises TiledGemmStrided64, non-multiple of 4
            (512, 512, 128)   // exercises TiledGemmStrided64 Load4/Store4 aligned fast path
        ];

        var rng = new Random(101);
        foreach (var (m, n, k) in shapes)
        {
            foreach (bool transA in new[] { false, true })
            foreach (bool transB in new[] { false, true })
            foreach (int opMode in new[] { 0, 1, 2 })
            {
                int aRows = transA ? k : m;
                int aCols = transA ? m : k;
                int bRows = transB ? n : k;
                int bCols = transB ? k : n;

                // Include non-zero strided offsets to test lda/ldb/ldc & offA/offB/offC
                int offA = (m == 67) ? 3 : 0;
                int offB = (m == 67) ? 5 : 0;
                int offC = (m == 67) ? 7 : 0;
                int lda = aCols + ((m == 67) ? 3 : 0);
                int ldb = bCols + ((m == 67) ? 1 : 0);
                int ldc = n + ((m == 67) ? 2 : 0);

                float[] aHost = MakeRandomMatrix(offA + aRows * lda, rng);
                float[] bHost = MakeRandomMatrix(offB + bRows * ldb, rng);
                float[] cInit = MakeRandomMatrix(offC + m * ldc, rng);
                float[] cGpu = (float[])cInit.Clone();
                float[] cCpu = (float[])cInit.Clone();
                float alpha = 0.75f;

                using var dA = enc.UploadFloats(aHost);
                using var dB = enc.UploadFloats(bHost);
                using var dC = enc.UploadFloats(cGpu);

                try
                {
                    enc.BeginBatch();
                    enc.GemmStridedInBatch(dA, dB, dC, m, n, k, lda, ldb, ldc, offA, offB, offC, transA, transB, opMode, alpha);
                    enc.EndBatch(wait: true);
                    enc.DownloadFloats(dC, cGpu);
                }
                catch (Exception ex)
                {
                    throw new InvalidOperationException(
                        $"GEMM failed at {m}x{n}x{k} trans=({transA},{transB}) op={opMode} off=({offA},{offB},{offC}) ld=({lda},{ldb},{ldc}): {ex.Message}",
                        ex);
                }

                CpuGemmStrided(aHost, bHost, cCpu, m, n, k, lda, ldb, ldc, offA, offB, offC, transA, transB, opMode, alpha);

                float maxErr = 0.0f;
                for (int i = 0; i < m; i++)
                {
                    for (int j = 0; j < n; j++)
                    {
                        float diff = MathF.Abs(cGpu[offC + i * ldc + j] - cCpu[offC + i * ldc + j]);
                        if (diff > maxErr) maxErr = diff;
                    }
                }
                Assert.True(maxErr < 2e-3f, $"GEMM parity failed for {m}x{n}x{k} trans=({transA},{transB}) op={opMode}: maxErr={maxErr}");
            }
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void GpuQrOrthonormalize_ParityAcrossWellIllWideTallUnalignedAndDegenerate()
    {
        var devices = D3D12ComputeDevice.EnumerateDevices();
        if (devices.Count == 0) return;

        using var backend = new D3D12LittleBitBackend(devices[0].AdapterIndex.ToString());
        using var enc = new D3D12EncoderBackend(backend.ComputeDevice);

        // 1. Well-conditioned non-multiple-of-4 (513 x 131) and large rank (768 x 553)
        foreach (var (m, k) in new[] { (513, 131), (768, 553) })
        {
            float[] a = new float[m * k];
            SvdMath.FillStandardNormal(a, seed: 42 + k);
            VerifyGpuQr(enc, a, m, k, tolOrtho: 2e-3, tolRecon: 2e-3);
        }

        // 2. Ill-conditioned matrix (kappa ~ 1e5, triggering Shifted CholeskyQR3)
        {
            int m = 256, k = 64;
            float[] a = new float[m * k];
            SvdMath.FillStandardNormal(a, seed: 99);
            SvdMath.OrthonormalizeRowMajorColumnsInPlace(a, m, k);
            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < k; j++)
                {
                    double sv = Math.Pow(10.0, -5.0 * j / Math.Max(1, k - 1));
                    a[i * k + j] *= (float)sv;
                }
            }
            VerifyGpuQr(enc, a, m, k, tolOrtho: 5e-3, tolRecon: 5e-3);
        }

        // 3. Rank-deficient (duplicate columns) & all-zero matrix (triggering GPU MGS2 fallback)
        {
            int m = 192, k = 48;
            float[] dup = new float[m * k];
            SvdMath.FillStandardNormal(dup, seed: 7);
            for (int i = 0; i < m; i++)
                for (int j = 10; j < 20; j++)
                    dup[i * k + j] = dup[i * k + 9];
            VerifyGpuQrOrthoOnly(enc, dup, m, k, tolOrtho: 5e-3);

            float[] zero = new float[m * k];
            VerifyGpuQrOrthoOnly(enc, zero, m, k, tolOrtho: 1e-4);
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void GpuJointItq_DualSvid_Admm_And_FusedFrobeniusErrorSq_ParityVsCpu()
    {
        var devices = D3D12ComputeDevice.EnumerateDevices();
        if (devices.Count == 0) return;

        using var backend = new D3D12LittleBitBackend(devices[0].AdapterIndex.ToString());
        using var enc = new D3D12EncoderBackend(backend.ComputeDevice);

        // Test rank=193 (exercises GPU Newton-Schulz Polar >128 and non-multiple-of-4)
        int rows = 512, cols = 512, rank = 193;
        float[] wHost = new float[rows * cols];
        SvdMath.FillStandardNormal(wHost, seed: 314);
        for (int i = 0; i < wHost.Length; i++) wHost[i] *= 0.02f;

        // Compare FusedFrobeniusErrorSq vs CPU EvaluatePathErrorSq
        var cpuOpts = new EncoderOptions
        {
            ExplicitRank = rank,
            UseResidualCompensation = false,
            JointItqIterations = 15,
            AdmmIterations = 6,
            UseGpu = false,
            Seed = 42
        };
        var gpuOpts = cpuOpts with { UseGpu = true };

        using var cpuEnc = new LittleBit2GpuEncoder(null);
        using var gpuEnc = new LittleBit2GpuEncoder(backend);

        var (tCpu, rCpu) = cpuEnc.EncodeMatrix("test.mat", wHost, rows, cols, cpuOpts);
        var (tGpu, rGpu) = gpuEnc.EncodeMatrix("test.mat", wHost, rows, cols, gpuOpts);

        Assert.Equal(tCpu.Primary.Rank, tGpu.Primary.Rank);
        Assert.True(Math.Abs(rGpu.RelativeFrobeniusError - rCpu.RelativeFrobeniusError) <= 0.005,
            $"GPU relErr {rGpu.RelativeFrobeniusError:F5} vs CPU {rCpu.RelativeFrobeniusError:F5}");

        // Direct FusedFrobeniusErrorSq vs CPU Dequantize error squared on exact same LittleBit2Path
        int uStrideU32 = tGpu.Primary.UStrideWords * 2;
        int vStrideU32 = tGpu.Primary.VStrideWords * 2;
        uint[] uWords = MemoryMarshal.Cast<ulong, uint>(tGpu.Primary.UBits.AsSpan()).ToArray();
        uint[] vtWords = new uint[cols * uStrideU32];
        for (int j = 0; j < cols; j++)
        {
            for (int k = 0; k < rank; k++)
            {
                bool bit = ((tGpu.Primary.VBits[k * tGpu.Primary.VStrideWords + (j >> 6)] >> (j & 63)) & 1UL) != 0;
                if (bit) vtWords[j * uStrideU32 + (k >> 5)] |= 1u << (k & 31);
            }
        }

        float[] hF = Array.ConvertAll(tGpu.Primary.RowScales, s => (float)s);
        float[] gF = Array.ConvertAll(tGpu.Primary.ColScales, s => (float)s);
        float[] ellF = Array.ConvertAll(tGpu.Primary.LatentScales, s => (float)s);

        using var dW = enc.UploadFloats(wHost);
        var dUBits = enc.RentBuffer((ulong)uWords.Length * sizeof(uint));
        var dVtBits = enc.RentBuffer((ulong)vtWords.Length * sizeof(uint));
        enc.UploadUIntsInto(dUBits, uWords);
        enc.UploadUIntsInto(dVtBits, vtWords);
        using var dH = enc.UploadFloats(hF);
        using var dG = enc.UploadFloats(gF);
        using var dEll = enc.UploadFloats(ellF);
        var dA = enc.RentBuffer((ulong)rows * (ulong)rank * sizeof(float));
        var dBt = enc.RentBuffer((ulong)cols * (ulong)rank * sizeof(float));
        try
        {
            enc.BuildScaledFactorsFromBits(dUBits, dVtBits, dH, dG, dEll, dA, dBt, rows, cols, rank);
            double errSqGpu = enc.FusedFrobeniusErrorSq(dW, dA, dBt, rows, cols, rank);

            float[] deq = new float[rows * cols];
            LittleBit2Quantizer.Dequantize(tGpu, deq);
            double errSqCpu = 0.0;
            for (int i = 0; i < deq.Length; i++)
            {
                double d = (double)wHost[i] - deq[i];
                errSqCpu += d * d;
            }
            double relDiff = Math.Abs(errSqGpu - errSqCpu) / Math.Max(errSqCpu, 1e-12);
            Assert.True(relDiff <= 1e-4, $"FusedFrobeniusErrorSq parity failed: gpu={errSqGpu} cpu={errSqCpu} relDiff={relDiff}");
        }
        finally
        {
            enc.ReturnBuffer(dUBits);
            enc.ReturnBuffer(dVtBits);
            enc.ReturnBuffer(dA);
            enc.ReturnBuffer(dBt);
        }

        // Test JointItq with zero matrix to ensure Polar fallback to CPU SVD is rock-solid
        var dZeroA = enc.UploadFloats(new float[256 * 140]);
        var dZeroBt = enc.UploadFloats(new float[256 * 140]);
        enc.JointItq(dZeroA, dZeroBt, 256, 256, 140, iterations: 3, seed: 5, out var dARotZ, out var dBtRotZ);
        enc.ReturnBuffer(dZeroA);
        enc.ReturnBuffer(dZeroBt);
        enc.ReturnBuffer(dARotZ);
        enc.ReturnBuffer(dBtRotZ);
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void AdmmTier2_RankAbove2048_MonotonicAndClean()
    {
        var devices = D3D12ComputeDevice.EnumerateDevices();
        if (devices.Count == 0) return;

        using var backend = new D3D12LittleBitBackend(devices[0].AdapterIndex.ToString());
        using var enc = new D3D12EncoderBackend(backend.ComputeDevice);

        // Exercises Tier 2 (2048 < rank <= 6144) AdmmCoordDescent6144
        int rows = 2304, cols = 2304, rank = 2100;
        float[] wHost = new float[rows * cols];
        SvdMath.FillStandardNormal(wHost, seed: 55);
        for (int i = 0; i < wHost.Length; i++) wHost[i] *= 0.02f;

        using var dW = enc.UploadFloats(wHost);
        var dA = enc.UploadFloats(MakeRandomMatrix(rows * rank, new Random(1)));
        var dBt = enc.UploadFloats(MakeRandomMatrix(cols * rank, new Random(2)));
        enc.DualSvid(dA, dBt, rows, cols, rank, rank1Iterations: 10, out var dUBits, out var dVtBits, out var dH, out var dG, out var dEll);
        enc.ReturnBuffer(dA);
        enc.ReturnBuffer(dBt);

        var dAInit = enc.RentBuffer((ulong)rows * (ulong)rank * sizeof(float));
        var dBtInit = enc.RentBuffer((ulong)cols * (ulong)rank * sizeof(float));
        enc.BuildScaledFactorsFromBits(dUBits, dVtBits, dH, dG, dEll, dAInit, dBtInit, rows, cols, rank);
        double initErrSq = enc.FusedFrobeniusErrorSq(dW, dAInit, dBtInit, rows, cols, rank);

        enc.RefinePathAdmm(dW, rows, cols, rank, iterations: 3, dUBits, dVtBits, dH, dG, dEll);
        enc.BuildScaledFactorsFromBits(dUBits, dVtBits, dH, dG, dEll, dAInit, dBtInit, rows, cols, rank);
        double finalErrSq = enc.FusedFrobeniusErrorSq(dW, dAInit, dBtInit, rows, cols, rank);

        enc.ReturnBuffer(dAInit);
        enc.ReturnBuffer(dBtInit);
        enc.ReturnBuffer(dUBits);
        enc.ReturnBuffer(dVtBits);
        enc.ReturnBuffer(dH);
        enc.ReturnBuffer(dG);
        enc.ReturnBuffer(dEll);

        Assert.True(double.IsFinite(finalErrSq) && finalErrSq <= initErrSq * 1.001,
            $"Tier2 ADMM error did not stay monotonic: init={initErrSq}, final={finalErrSq}");
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void EncodeMatrix_GpuVsCpu_FullParity_AllOptions_BothLocalGpus()
    {
        var devices = D3D12ComputeDevice.EnumerateDevices();
        if (devices.Count == 0) return;

        int rows = 512, cols = 640;
        float[] w = new float[rows * cols];
        SvdMath.FillStandardNormal(w, seed: 777);
        for (int i = 0; i < w.Length; i++) w[i] *= 0.03f;

        float[] colScales = new float[cols];
        for (int j = 0; j < cols; j++)
            colScales[j] = 0.25f + 2.0f * (j / (float)cols);

        EncoderOptions[] cases =
        [
            new EncoderOptions { TargetBpw = 0.75, UseResidualCompensation = true, RotationMode = LittleBit2RotationMode.JointItq, JointItqIterations = 20, AdmmIterations = 8, UseGpu = true, Seed = 42 },
            new EncoderOptions { TargetBpw = 0.75, UseResidualCompensation = false, RotationMode = LittleBit2RotationMode.RandomOrthogonal, AdmmIterations = 6, UseGpu = true, Seed = 42 },
            new EncoderOptions { TargetBpw = 0.75, UseResidualCompensation = true, RotationMode = LittleBit2RotationMode.None, AdmmIterations = 0, UseGpu = true, Seed = 42 }
        ];

        using var cpuEnc = new LittleBit2GpuEncoder(null);

        foreach (var dev in devices)
        {
            using var backend = new D3D12LittleBitBackend(dev.AdapterIndex.ToString());
            using var gpuEnc = new LittleBit2GpuEncoder(backend);

            foreach (var opt in cases)
            {
                foreach (bool withColScales in new[] { false, true })
                {
                    float[]? scales = withColScales ? colScales : null;
                    var (tCpu, rCpu) = cpuEnc.EncodeMatrix("layer.w", w, rows, cols, opt with { UseGpu = false }, scales);
                    LittleBit2Tensor tGpu;
                    LayerEncodeReport rGpu;
                    try
                    {
                        (tGpu, rGpu) = gpuEnc.EncodeMatrix("layer.w", w, rows, cols, opt, scales);
                    }
                    catch (Exception ex)
                    {
                        throw new InvalidOperationException(
                            $"Failed on [{dev.Name}] mode={opt.RotationMode} res={opt.UseResidualCompensation} admm={opt.AdmmIterations} colScales={withColScales}: {ex.Message}",
                            ex);
                    }

                    Assert.Equal(tCpu.Primary.Rank, tGpu.Primary.Rank);
                    Assert.Equal(tCpu.Residual?.Rank ?? 0, tGpu.Residual?.Rank ?? 0);
                    Assert.All(tGpu.Primary.RowScales, s => Assert.True(Half.IsFinite(s)));
                    Assert.All(tGpu.Primary.ColScales, s => Assert.True(Half.IsFinite(s)));
                    Assert.All(tGpu.Primary.LatentScales, s => Assert.True(Half.IsFinite(s)));

                    if (scales == null)
                    {
                        // Independently verify GPU's reported RelativeFrobeniusError matches exact CPU Dequantize
                        float[] deq = new float[rows * cols];
                        LittleBit2Quantizer.Dequantize(tGpu, deq);
                        double wSq = 0.0, eSq = 0.0;
                        for (int idx = 0; idx < w.Length; idx++)
                        {
                            double wi = w[idx];
                            double di = wi - deq[idx];
                            wSq += wi * wi;
                            eSq += di * di;
                        }
                        double exactRel = Math.Sqrt(eSq / Math.Max(wSq, 1e-30));
                        Assert.True(Math.Abs(rGpu.RelativeFrobeniusError - exactRel) <= 1e-4,
                            $"[{dev.Name}] mode={opt.RotationMode}: reported gpuRel={rGpu.RelativeFrobeniusError:F5} != exactDeq={exactRel:F5}");
                    }

                    Assert.True(
                        rGpu.RelativeFrobeniusError <= rCpu.RelativeFrobeniusError + 0.005 &&
                        Math.Abs(rGpu.RelativeFrobeniusError - rCpu.RelativeFrobeniusError) <= 0.015,
                        $"[{dev.Name}] mode={opt.RotationMode} res={opt.UseResidualCompensation} colScales={withColScales}: gpuRel={rGpu.RelativeFrobeniusError:F5} vs cpuRel={rCpu.RelativeFrobeniusError:F5}");
                }
            }
        }
    }

    private static void VerifyGpuQr(D3D12EncoderBackend enc, float[] aHost, int m, int k, double tolOrtho, double tolRecon)
    {
        using var dQ = enc.UploadFloats(aHost);
        var dR = enc.RentBuffer((ulong)k * (ulong)k * sizeof(float));
        try
        {
            enc.QrOrthonormalize(dQ, m, k, dR);
            float[] qHost = new float[m * k];
            float[] rHost = new float[k * k];
            enc.DownloadFloats(dQ, qHost);
            enc.DownloadFloats(dR, rHost);

            double orthoErrSq = 0.0;
            for (int p = 0; p < k; p++)
            {
                for (int q = 0; q < k; q++)
                {
                    double dot = 0.0;
                    for (int i = 0; i < m; i++)
                        dot += (double)qHost[i * k + p] * qHost[i * k + q];
                    double target = p == q ? 1.0 : 0.0;
                    double d = dot - target;
                    orthoErrSq += d * d;
                }
            }
            double orthoErr = Math.Sqrt(orthoErrSq);
            Assert.True(orthoErr < tolOrtho, $"QR orthogonality failed ({m}x{k}): ||Q^T Q - I||_F = {orthoErr}");

            double diffSq = 0.0, aSq = 0.0;
            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < k; j++)
                {
                    double qr = 0.0;
                    for (int t = 0; t < k; t++)
                        qr += (double)qHost[i * k + t] * rHost[t * k + j];
                    double orig = aHost[i * k + j];
                    double d = qr - orig;
                    diffSq += d * d;
                    aSq += orig * orig;
                }
            }
            double reconErr = aSq > 0.0 ? Math.Sqrt(diffSq / aSq) : 0.0;
            Assert.True(reconErr < tolRecon, $"QR reconstruction failed ({m}x{k}): ||Q R - A||/||A|| = {reconErr}");
        }
        finally
        {
            enc.ReturnBuffer(dR);
        }
    }

    private static void VerifyGpuQrOrthoOnly(D3D12EncoderBackend enc, float[] aHost, int m, int k, double tolOrtho)
    {
        using var dQ = enc.UploadFloats(aHost);
        enc.QrOrthonormalize(dQ, m, k);
        float[] qHost = new float[m * k];
        enc.DownloadFloats(dQ, qHost);

        double orthoErrSq = 0.0;
        for (int p = 0; p < k; p++)
        {
            for (int q = 0; q < k; q++)
            {
                double dot = 0.0;
                for (int i = 0; i < m; i++)
                    dot += (double)qHost[i * k + p] * qHost[i * k + q];
                double d = dot - (p == q ? 1.0 : 0.0);
                orthoErrSq += d * d;
            }
        }
        double orthoErr = Math.Sqrt(orthoErrSq);
        Assert.True(orthoErr < tolOrtho, $"Degenerate QR orthogonality failed ({m}x{k}): {orthoErr}");
    }

    private static float[] MakeRandomMatrix(int count, Random rng)
    {
        float[] arr = new float[count];
        for (int i = 0; i < count; i++)
            arr[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return arr;
    }

    private static void CpuGemmStrided(
        float[] a,
        float[] b,
        float[] c,
        int m,
        int n,
        int k,
        int lda,
        int ldb,
        int ldc,
        int offA,
        int offB,
        int offC,
        bool transA,
        bool transB,
        int opMode,
        float alpha)
    {
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double sum = 0.0;
                for (int p = 0; p < k; p++)
                {
                    float av = transA ? a[offA + p * lda + i] : a[offA + i * lda + p];
                    float bv = transB ? b[offB + j * ldb + p] : b[offB + p * ldb + j];
                    sum += (double)av * bv;
                }
                double scaled = alpha * sum;
                int cIdx = offC + i * ldc + j;
                c[cIdx] = opMode switch
                {
                    1 => (float)(c[cIdx] - scaled),
                    2 => (float)(c[cIdx] + scaled),
                    _ => (float)scaled
                };
            }
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void EncodeMatrix_PageBoundaryAndUnalignedShapes_BothLocalGpus()
    {
        var devices = D3D12ComputeDevice.EnumerateDevices();
        if (devices.Count == 0) return;

        (int Rows, int Cols)[] shapes =
        [
            (512, 516),
            (513, 385),
            (1024, 512)
        ];

        var opts = new EncoderOptions
        {
            TargetBpw = 0.75,
            UseResidualCompensation = true,
            JointItqIterations = 10,
            AdmmIterations = 5,
            CalibrationAlpha = 0.0f,
            UseGpu = true
        };
        var cpuOpts = new EncoderOptions
        {
            TargetBpw = opts.TargetBpw,
            UseResidualCompensation = opts.UseResidualCompensation,
            JointItqIterations = opts.JointItqIterations,
            AdmmIterations = opts.AdmmIterations,
            CalibrationAlpha = opts.CalibrationAlpha,
            UseGpu = false
        };

        foreach (var (rows, cols) in shapes)
        {
            float[] w = MakeRandomMatrix(rows * cols, new Random(123 + rows * 7 + cols));
            for (int i = 0; i < w.Length; i++) w[i] *= 0.02f;

            using var cpuEnc = new LittleBit2GpuEncoder(null);
            var (_, cpuReport) = cpuEnc.EncodeMatrix($"cpu.{rows}x{cols}", w, rows, cols, cpuOpts);

            foreach (var dev in devices)
            {
                using var backend = new D3D12LittleBitBackend(dev.AdapterIndex.ToString());
                using var gpuEnc = new LittleBit2GpuEncoder(backend);
                var (gpuTensor, gpuReport) = gpuEnc.EncodeMatrix($"gpu{dev.AdapterIndex}.{rows}x{cols}", w, rows, cols, opts);

                Assert.Equal(rows, gpuTensor.Rows);
                Assert.Equal(cols, gpuTensor.Cols);
                Assert.True(double.IsFinite(gpuReport.RelativeFrobeniusError));
                double diff = Math.Abs(gpuReport.RelativeFrobeniusError - cpuReport.RelativeFrobeniusError);
                Assert.True(diff <= 0.005,
                    $"Device [{dev.AdapterIndex}] {dev.Name} shape {rows}x{cols} parity diff={diff:F5} " +
                    $"(gpu={gpuReport.RelativeFrobeniusError:F5}, cpu={cpuReport.RelativeFrobeniusError:F5})");
            }
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void GpuPolarQdwh_ConvergesOnIllConditionedAndStructuredMatrices_BothLocalGpus()
    {
        var devices = D3D12ComputeDevice.EnumerateDevices();
        if (devices.Count == 0) return;

        (int Rank, double Kappa, bool CheckExactRef)[] cases =
        [
            (129, 1e4, true),
            (290, 1e4, true),
            (750, 1e4, false),
            (750, 1e6, false),
            (1134, 1e4, false),
            (4096, 1e2, false) // Exercises >65535 1D grid clamping across Polar/QDWH shaders
        ];

        foreach (var dev in devices)
        {
            using var backend = new D3D12LittleBitBackend(dev.AdapterIndex.ToString());
            using var enc = new D3D12EncoderBackend(backend.ComputeDevice);

            foreach (var (rank, kappa, checkExactRef) in cases)
            {
                BuildDenseIllConditionedPolarCase(rank, kappa, seed: 1000 + rank, out float[] mHost, out float[] expectedR);
                using var dM = enc.UploadFloats(mHost);
                var dR = enc.RentBuffer((ulong)rank * (ulong)rank * sizeof(float));
                try
                {
                    bool converged = enc.ComputePolarTransposeQdwh(dM, dR, rank, out float maxGramErr);
                    Assert.True(converged, $"[{dev.Name}] QDWH fell back unexpectedly for rank={rank}, kappa={kappa:E1}, maxGramErr={maxGramErr}");
                    Assert.True(float.IsFinite(maxGramErr) && maxGramErr < 1e-3f,
                        $"[{dev.Name}] QDWH maxGramErr={maxGramErr} >= 1e-3 for rank={rank}, kappa={kappa:E1}");

                    float[] rGpu = new float[rank * rank];
                    enc.DownloadFloats(dR, rGpu);

                    double gramFrobErr = ComputeGramFrobeniusError(rGpu, rank);
                    Assert.True(gramFrobErr < 0.05,
                        $"[{dev.Name}] QDWH ||R^T R - I||_F = {gramFrobErr:E3} >= 0.05 for rank={rank}, kappa={kappa:E1}");

                    double diffSq = 0.0;
                    for (int i = 0; i < rGpu.Length; i++)
                    {
                        double d = (double)rGpu[i] - expectedR[i];
                        diffSq += d * d;
                    }
                    double relPolarDiff = Math.Sqrt(diffSq / rank);
                    double polarTol = kappa >= 1e6 ? 0.05 : 5e-3;
                    Assert.True(relPolarDiff < polarTol,
                        $"[{dev.Name}] QDWH orientation/factor diff ||R_gpu - V U^T||_F/sqrt(r) = {relPolarDiff:E3} >= {polarTol} (rank={rank}, kappa={kappa:E1})");

                    if (checkExactRef)
                    {
                        double[] mDbl = new double[mHost.Length];
                        for (int i = 0; i < mHost.Length; i++) mDbl[i] = mHost[i];
                        SvdMath.ExactSvdSquareOrTall(mDbl, rank, rank, out double[] phi, out _, out double[] psi);
                        double refDiffSq = 0.0;
                        for (int p = 0; p < rank; p++)
                        {
                            for (int q = 0; q < rank; q++)
                            {
                                double dot = 0.0;
                                for (int k = 0; k < rank; k++) dot += psi[p * rank + k] * phi[q * rank + k];
                                double d = rGpu[p * rank + q] - dot;
                                refDiffSq += d * d;
                            }
                        }
                        double refErr = Math.Sqrt(refDiffSq / rank);
                        Assert.True(refErr < 5e-3, $"[{dev.Name}] QDWH vs ExactSvd diff={refErr:E3} for rank={rank}");
                    }
                }
                finally
                {
                    enc.ReturnBuffer(dR);
                }
            }

            // Genuinely zero and rank-deficient matrices must cleanly trigger fallback (converged == false)
            {
                int singRank = 131;
                using var dZero = enc.UploadFloats(new float[singRank * singRank]);
                var dRZ = enc.RentBuffer((ulong)singRank * (ulong)singRank * sizeof(float));
                try
                {
                    bool okZero = enc.ComputePolarTransposeQdwh(dZero, dRZ, singRank, out _);
                    Assert.False(okZero, $"[{dev.Name}] Zero matrix should trigger fallback.");
                }
                finally
                {
                    enc.ReturnBuffer(dRZ);
                }

                float[] rankDef = MakeRandomMatrix(singRank * singRank, new Random(77));
                for (int i = singRank / 2; i < singRank; i++)
                    Array.Copy(rankDef, 0, rankDef, i * singRank, singRank);
                using var dDef = enc.UploadFloats(rankDef);
                var dRD = enc.RentBuffer((ulong)singRank * (ulong)singRank * sizeof(float));
                try
                {
                    bool okDef = enc.ComputePolarTransposeQdwh(dDef, dRD, singRank, out float errDef);
                    Assert.False(okDef, $"[{dev.Name}] Rank-deficient matrix should trigger fallback (got err={errDef}).");
                }
                finally
                {
                    enc.ReturnBuffer(dRD);
                }
            }
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void GpuPolarQdwh_DelocalizedRankDeficient_TriggersFallbackOrOrthogonal_And_JointItqSucceeds_BothLocalGpus()
    {
        var devices = D3D12ComputeDevice.EnumerateDevices();
        if (devices.Count == 0) return;

        int[] ranks = [290, 1134, 4096];

        foreach (var dev in devices)
        {
            using var backend = new D3D12LittleBitBackend(dev.AdapterIndex.ToString());
            using var enc = new D3D12EncoderBackend(backend.ComputeDevice);

            foreach (int rank in ranks)
            {
                foreach (bool useOnesNullProj in new[] { false, true })
                {
                    float[] mHost = BuildDelocalizedRankDeficientMatrix(rank, seed: 3000 + rank + (useOnesNullProj ? 100 : 0), useOnesNullProj);
                    using var dM = enc.UploadFloats(mHost);
                    var dR = enc.RentBuffer((ulong)rank * (ulong)rank * sizeof(float));
                    try
                    {
                        bool converged = enc.ComputePolarTransposeQdwh(dM, dR, rank, out float maxGramErr);
                        if (converged)
                        {
                            float[] rGpu = new float[rank * rank];
                            enc.DownloadFloats(dR, rGpu);
                            double frobErr = ComputeGramFrobeniusError(rGpu, rank);
                            Assert.True(float.IsFinite(maxGramErr) && maxGramErr < 1e-2f,
                                $"[{dev.Name}] rank={rank} onesProj={useOnesNullProj} returned conv=true with maxGramErr={maxGramErr}");
                            Assert.True(frobErr < 0.05,
                                $"[{dev.Name}] rank={rank} onesProj={useOnesNullProj} returned conv=true with non-orthogonal ||R^T R - I||_F={frobErr:E3}");
                        }
                    }
                    finally
                    {
                        enc.ReturnBuffer(dR);
                    }
                }
            }

            // Verify JointItq falls back cleanly to CPU SVD and yields an orthogonal R (preserving A * A^T)
            foreach (int itqRank in new[] { 290, 1134 })
            {
                float[] aHost = BuildDelocalizedRankDeficientMatrix(itqRank, seed: 4100 + itqRank, useOnesNullProj: false);
                float[] btHost = BuildDelocalizedRankDeficientMatrix(itqRank, seed: 4200 + itqRank, useOnesNullProj: true);
                using var dA = enc.UploadFloats(aHost);
                using var dBt = enc.UploadFloats(btHost);
                enc.JointItq(dA, dBt, itqRank, itqRank, itqRank, iterations: 1, seed: 17, out var dARot, out var dBtRot);
                try
                {
                    float[] aRot = new float[itqRank * itqRank];
                    float[] btRot = new float[itqRank * itqRank];
                    enc.DownloadFloats(dARot, aRot);
                    enc.DownloadFloats(dBtRot, btRot);
                    Assert.All(aRot, v => Assert.True(float.IsFinite(v)));
                    Assert.All(btRot, v => Assert.True(float.IsFinite(v)));

                    double relDiff = ComputeRowGramRelativeDiff(aHost, aRot, itqRank, itqRank);
                    Assert.True(relDiff < 1e-3,
                        $"[{dev.Name}] JointItq rank-({itqRank}-1) did not preserve A*A^T (R not orthogonal): relDiff={relDiff:E3}");
                }
                finally
                {
                    enc.ReturnBuffer(dARot);
                    enc.ReturnBuffer(dBtRot);
                }
            }
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void EncodeMatrix_StructuredWeights_FullDefaultConfig_SpeedAndParity_BothLocalGpus()
    {
        var devices = D3D12ComputeDevice.EnumerateDevices();
        if (devices.Count == 0) return;

        const int rows = 4096, cols = 4096;
        float[] w = MakeStructuredWeights(rows, cols, seed: 2026);
        float[] colScales = new float[cols];
        for (int j = 0; j < cols; j++)
            colScales[j] = 0.35f + 1.5f * ((j % 128) / 128.0f);

        var opts = new EncoderOptions
        {
            TargetBpw = 0.75,
            UseResidualCompensation = true,
            RotationMode = LittleBit2RotationMode.JointItq,
            JointItqIterations = 50,
            AdmmIterations = 12,
            CalibrationAlpha = 0.5f,
            UseGpu = true,
            Seed = 42
        };

        foreach (var dev in devices)
        {
            using var backend = new D3D12LittleBitBackend(dev.AdapterIndex.ToString());
            using var gpuEnc = new LittleBit2GpuEncoder(backend);

            // Warmup pipeline cache & buffer pool on a small matrix first so timing reflects steady-state layer encode
            float[] warm = MakeStructuredWeights(256, 256, seed: 1);
            gpuEnc.EncodeMatrix("warm", warm, 256, 256, opts);

            var sw = Stopwatch.StartNew();
            var (tGpu, rGpu) = gpuEnc.EncodeMatrix("model.layers.0.self_attn.q_proj", w, rows, cols, opts, colScales);
            sw.Stop();

            Assert.True(sw.Elapsed.TotalSeconds < 30.0,
                $"[{dev.Name}] 4096x4096 structured full-config encode took {sw.Elapsed.TotalSeconds:F2}s (expected < 30s; previously 89.1s with NS fallback)");

            float[] deq = new float[rows * cols];
            LittleBit2Quantizer.Dequantize(tGpu, deq);
            double wSq = 0.0, eSq = 0.0;
            for (int idx = 0; idx < w.Length; idx++)
            {
                double wi = w[idx];
                double di = wi - deq[idx];
                wSq += wi * wi;
                eSq += di * di;
            }
            double exactRel = Math.Sqrt(eSq / Math.Max(wSq, 1e-30));
            Assert.True(Math.Abs(rGpu.RelativeFrobeniusError - exactRel) <= 1e-4,
                $"[{dev.Name}] reported gpuRel={rGpu.RelativeFrobeniusError:F6} != exactDeq={exactRel:F6}");
            Assert.True(exactRel < 0.12, $"[{dev.Name}] unexpected high rel error on structured weights: {exactRel:F5}");
        }
    }

    private static void BuildDenseIllConditionedPolarCase(int r, double kappa, int seed, out float[] mHost, out float[] expectedR)
    {
        // U = I - 2 u u^T, V = I - 2 v v^T (exact orthogonal matrices constructed in O(r^2))
        double[] u = new double[r];
        double[] v = new double[r];
        var rng = new SvdMath.SplitMix64(seed);
        double uNormSq = 0.0, vNormSq = 0.0;
        for (int i = 0; i < r; i++)
        {
            u[i] = rng.NextStandardNormal();
            v[i] = rng.NextStandardNormal();
            uNormSq += u[i] * u[i];
            vNormSq += v[i] * v[i];
        }
        double invU = 1.0 / Math.Sqrt(uNormSq);
        double invV = 1.0 / Math.Sqrt(vNormSq);
        for (int i = 0; i < r; i++) { u[i] *= invU; v[i] *= invV; }

        double[] sigma = new double[r];
        double logKappa = Math.Log10(kappa);
        for (int k = 0; k < r; k++)
            sigma[k] = Math.Pow(10.0, -logKappa * k / Math.Max(1, r - 1));

        // U * Sigma * V^T = (I - 2 u u^T) * Sigma * (I - 2 v v^T)
        // = Sigma - 2 u (Sigma v)^T - 2 (Sigma u? wait: u * (u^T Sigma) + ...):
        // Specifically: U * Sigma = Sigma - 2 u * (u^T * Sigma) where row i, col k is delta_ik * sigma[k] - 2 * u[i] * u[k] * sigma[k].
        // Then (U * Sigma) * (I - 2 v v^T) = (U * Sigma) - 2 * ((U * Sigma) * v) * v^T.
        double[] usv = new double[r];
        double uDotSigmaV = 0.0;
        for (int k = 0; k < r; k++) uDotSigmaV += u[k] * sigma[k] * v[k];
        for (int i = 0; i < r; i++)
            usv[i] = sigma[i] * v[i] - 2.0 * u[i] * uDotSigmaV;

        mHost = new float[r * r];
        expectedR = new float[r * r];
        double uDotV = 0.0;
        for (int k = 0; k < r; k++) uDotV += u[k] * v[k];

        for (int i = 0; i < r; i++)
        {
            int rowOff = i * r;
            double ui2 = 2.0 * u[i];
            double vi2 = 2.0 * v[i];
            double usvi2 = 2.0 * usv[i];
            for (int j = 0; j < r; j++)
            {
                double val = (i == j ? sigma[i] : 0.0) - ui2 * (u[j] * sigma[j]) - usvi2 * v[j];
                mHost[rowOff + j] = (float)val;

                // Expected Polar(M^T) = V * U^T = (I - 2 v v^T)(I - 2 u u^T)
                double rVal = (i == j ? 1.0 : 0.0) - vi2 * v[j] - 2.0 * u[i] * u[j] + 4.0 * v[i] * uDotV * u[j];
                expectedR[rowOff + j] = (float)rVal;
            }
        }
    }

    private static float[] MakeStructuredWeights(int rows, int cols, int seed)
    {
        // Realistic LLM-like structured weight matrix: low-rank + correlated factors + small Gaussian noise
        const int latent = 64;
        float[] a = new float[rows * latent];
        float[] b = new float[latent * cols];
        SvdMath.FillStandardNormal(a, seed);
        SvdMath.FillStandardNormal(b, seed + 1);

        float[] w = new float[rows * cols];
        SvdMath.FillStandardNormal(w, seed + 2);
        for (int i = 0; i < w.Length; i++) w[i] *= 0.008f;

        float[] decay = new float[latent];
        for (int k = 0; k < latent; k++)
            decay[k] = 0.15f * MathF.Pow(0.92f, k);

        System.Threading.Tasks.Parallel.For(0, rows, i =>
        {
            int wOff = i * cols;
            int aOff = i * latent;
            for (int k = 0; k < latent; k++)
            {
                float ak = a[aOff + k] * decay[k];
                int bOff = k * cols;
                for (int j = 0; j < cols; j++)
                    w[wOff + j] += ak * b[bOff + j];
            }
        });
        return w;
    }

    private static float[] BuildDelocalizedRankDeficientMatrix(int r, int seed, bool useOnesNullProj)
    {
        var rng = new Random(seed);
        float[] m = new float[r * r];
        if (!useOnesNullProj)
        {
            for (int i = 0; i < r; i++)
            {
                int rowOff = i * r;
                long sum = 0;
                for (int j = 0; j < r - 1; j++)
                {
                    int v = rng.Next(-3, 4);
                    m[rowOff + j] = v;
                    sum += v;
                }
                m[rowOff + (r - 1)] = -sum;
            }
        }
        else
        {
            int[] row = new int[r];
            for (int i = 0; i < r; i++)
            {
                int rowOff = i * r;
                long sum = 0;
                for (int j = 0; j < r; j++)
                {
                    int v = rng.Next(-2, 3);
                    row[j] = v;
                    sum += v;
                }
                for (int j = 0; j < r; j++)
                    m[rowOff + j] = (float)((long)row[j] * r - sum);
            }
        }
        return m;
    }

    private static double ComputeGramFrobeniusError(float[] rMat, int r)
    {
        double[] rT = new double[r * r];
        System.Threading.Tasks.Parallel.For(0, r, i =>
        {
            int dstOff = i * r;
            for (int k = 0; k < r; k++)
                rT[dstOff + k] = rMat[k * r + i];
        });

        double[] rowErrSq = new double[r];
        System.Threading.Tasks.Parallel.For(0, r, i =>
        {
            double acc = 0.0;
            int iOff = i * r;
            for (int j = i; j < r; j++)
            {
                double dot = DotDoubleVectorized(rT, iOff, rT, j * r, r);
                double d = dot - (i == j ? 1.0 : 0.0);
                acc += (i == j ? 1.0 : 2.0) * d * d;
            }
            rowErrSq[i] = acc;
        });
        double total = 0.0;
        for (int i = 0; i < r; i++) total += rowErrSq[i];
        return Math.Sqrt(total);
    }

    private static double ComputeRowGramRelativeDiff(float[] a, float[] aRot, int rows, int cols)
    {
        double[] aD = new double[a.Length];
        double[] aRotD = new double[aRot.Length];
        for (int i = 0; i < a.Length; i++)
        {
            aD[i] = a[i];
            aRotD[i] = aRot[i];
        }

        double[] rowDiffSq = new double[rows];
        double[] rowRefSq = new double[rows];
        System.Threading.Tasks.Parallel.For(0, rows, i =>
        {
            double diffAcc = 0.0;
            double refAcc = 0.0;
            int iOff = i * cols;
            for (int p = i; p < rows; p++)
            {
                int pOff = p * cols;
                double gRef = DotDoubleVectorized(aD, iOff, aD, pOff, cols);
                double gRot = DotDoubleVectorized(aRotD, iOff, aRotD, pOff, cols);
                double d = gRot - gRef;
                double w = (i == p) ? 1.0 : 2.0;
                diffAcc += w * d * d;
                refAcc += w * gRef * gRef;
            }
            rowDiffSq[i] = diffAcc;
            rowRefSq[i] = refAcc;
        });
        double totalDiff = 0.0, totalRef = 0.0;
        for (int i = 0; i < rows; i++)
        {
            totalDiff += rowDiffSq[i];
            totalRef += rowRefSq[i];
        }
        return Math.Sqrt(totalDiff / Math.Max(totalRef, 1e-30));
    }

    private static double DotDoubleVectorized(double[] x, int xOff, double[] y, int yOff, int len)
    {
        int w = Vector<double>.Count;
        var vAcc = Vector<double>.Zero;
        int k = 0;
        for (; k <= len - w; k += w)
        {
            var vx = new Vector<double>(x, xOff + k);
            var vy = new Vector<double>(y, yOff + k);
            vAcc += vx * vy;
        }
        double sum = Vector.Sum(vAcc);
        for (; k < len; k++)
            sum += x[xOff + k] * y[yOff + k];
        return sum;
    }
}
