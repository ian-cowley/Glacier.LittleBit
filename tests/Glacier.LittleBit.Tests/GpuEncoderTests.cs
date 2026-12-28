namespace Glacier.LittleBit.Tests;

using System;
using System.Collections.Generic;
using Glacier.LittleBit.Encoder;
using Glacier.LittleBit.Gpu;
using Glacier.Quant.Kernels;
using Xunit;

[Trait("Hardware", "Gpu")]
public sealed class GpuEncoderTests
{
    public static IEnumerable<object[]> AllHardwareAdapters() => GpuKernelParityTests.AllHardwareAdapters();

    [Theory]
    [MemberData(nameof(AllHardwareAdapters))]
    public void TiledGemm_MatchesCpu_AcrossAllTransposeAndSubtractModes(int adapterIndex, string adapterName)
    {
        using var backend = new D3D12LittleBitBackend(adapterIndex.ToString());
        var rng = new Random(404);

        const int m = 73;
        const int n = 91;
        const int k = 117;

        foreach (bool transA in new[] { false, true })
        foreach (bool transB in new[] { false, true })
        foreach (bool subtractMode in new[] { false, true })
        {
            int aRows = transA ? k : m;
            int aCols = transA ? m : k;
            int bRows = transB ? n : k;
            int bCols = transB ? k : n;

            float[] a = RandomArray(rng, aRows * aCols);
            float[] b = RandomArray(rng, bRows * bCols);
            float[] cInit = RandomArray(rng, m * n);
            float[] cpuC = (float[])cInit.Clone();

            for (int i = 0; i < m; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    double sum = 0.0;
                    for (int p = 0; p < k; p++)
                    {
                        float av = transA ? a[p * m + i] : a[i * k + p];
                        float bv = transB ? b[j * k + p] : b[p * n + j];
                        sum += av * bv;
                    }
                    cpuC[i * n + j] = subtractMode ? (float)(cInit[i * n + j] - sum) : (float)sum;
                }
            }

            using var dA = backend.UploadFloatBuffer(a);
            using var dB = backend.UploadFloatBuffer(b);
            using var dC = backend.UploadFloatBuffer(cInit);

            backend.BeginCommandList();
            backend.DispatchTiledGemm(dA, dB, dC, m, n, k, transA, transB, subtractMode);
            backend.EndAndSubmit(wait: true);

            float[] gpuC = new float[m * n];
            backend.DownloadFloats(dC, gpuC);

            float maxDiff = 0.0f;
            for (int idx = 0; idx < gpuC.Length; idx++)
                maxDiff = Math.Max(maxDiff, Math.Abs(cpuC[idx] - gpuC[idx]));

            Assert.True(maxDiff < 1e-4f, $"[{adapterName}] TiledGemm mismatch (tA={transA}, tB={transB}, sub={subtractMode}): {maxDiff}");
        }
    }

    [Theory]
    [MemberData(nameof(AllHardwareAdapters))]
    public void GpuLittleBit2Encoder_MatchesQualityAndFoldsChannelScaling(int adapterIndex, string adapterName)
    {
        using var backend = new D3D12LittleBitBackend(adapterIndex.ToString());
        var rng = new Random(1337);

        const int rows = 256;
        const int cols = 512;
        float[] w = new float[rows * cols];

        // Build low-rank + outlier-column matrix to exercise Joint-ITQ, ADMM, and importance scaling.
        float[] uLat = RandomArray(rng, rows * 24);
        float[] vLat = RandomArray(rng, 24 * cols);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                double sum = 0.0;
                for (int r = 0; r < 24; r++)
                    sum += uLat[i * 24 + r] * vLat[r * cols + j];
                float colBoost = (j % 32 == 0) ? 5.0f : 1.0f;
                w[i * cols + j] = (float)(sum * 0.25 * colBoost + (rng.NextDouble() - 0.5) * 0.02);
            }
        }

        var encoder = new LittleBit2GpuEncoder(backend);
        var noAdmmOpts = new EncoderOptions
        {
            TargetBpw = 0.75,
            UseResidualCompensation = true,
            JointItqIterations = 25,
            AdmmIterations = 0,
            CalibrationAlpha = 0.0f,
            UseGpu = true
        };
        var withAdmmOpts = noAdmmOpts with { AdmmIterations = 6 };

        var (t0, rep0) = encoder.EncodeMatrix("test.no_admm", w, rows, cols, noAdmmOpts);
        var (t1, rep1) = encoder.EncodeMatrix("test.admm", w, rows, cols, withAdmmOpts);

        Assert.True(rep1.RelativeFrobeniusError <= rep0.RelativeFrobeniusError + 1e-5,
            $"[{adapterName}] ADMM increased error: {rep0.RelativeFrobeniusError:F5} -> {rep1.RelativeFrobeniusError:F5}");
        Assert.True(rep1.RelativeFrobeniusError < 0.35, $"[{adapterName}] Relative error unexpectedly high: {rep1.RelativeFrobeniusError:F4}");

        // Verify channel scaling + inverse fold reconstructs original unscaled matrix accurately.
        var cal = ActivationCalibrator.Load(null);
        float[] colScales = cal.GetColumnScalingFactors("test.cal", w, rows, cols, alpha: 0.5f)!;
        Assert.NotNull(colScales);

        var (tCal, repCal) = encoder.EncodeMatrix("test.cal", w, rows, cols, withAdmmOpts with { CalibrationAlpha = 0.5f }, colScales);
        Assert.True(repCal.RelativeFrobeniusError < 0.35, $"[{adapterName}] Calibrated relative error too high: {repCal.RelativeFrobeniusError:F4}");

        // Verify LittleBit2Quantizer CPU MatVecMul and GPU MatVecMul match on calibrated tensor.
        float[] x = RandomArray(rng, cols);
        float[] cpuY = new float[rows];
        LittleBit2Quantizer.MatVecMul(tCal, x, cpuY);

        var (dBuf, dMat) = backend.UploadStandaloneMatrix(tCal);
        using (dBuf)
        using (var dX = backend.UploadFloatBuffer(x))
        using (var dZ = backend.CreateBuffer((ulong)tCal.Primary.Rank * sizeof(float)))
        using (var dY = backend.CreateBuffer((ulong)rows * sizeof(float)))
        {
            backend.BeginCommandList();
            backend.DispatchLtb2MatVec(dMat, dX, dZ, dY);
            backend.EndAndSubmit(wait: true);

            float[] gpuY = new float[rows];
            backend.DownloadFloats(dY, gpuY);

            float maxDiff = 0.0f;
            for (int i = 0; i < rows; i++)
                maxDiff = Math.Max(maxDiff, Math.Abs(cpuY[i] - gpuY[i]));

            Assert.True(maxDiff < 1e-3f, $"[{adapterName}] Calibrated LTB2 parity mismatch: {maxDiff}");
        }
    }

    [Theory]
    [MemberData(nameof(AllHardwareAdapters))]
    public void GpuNewtonSchulzPolar_MatchesExactSvdProcrustes(int adapterIndex, string adapterName)
    {
        const int r = 160;
        var rng = new Random(20261123);

        // Build a well-conditioned dense non-diagonal r x r matrix via diagonal singular values + random Givens mixing.
        double[] mDouble = new double[r * r];
        for (int i = 0; i < r; i++)
            mDouble[i * r + i] = 0.8 + rng.NextDouble() * 0.7;

        for (int step = 0; step < 480; step++)
        {
            int p = rng.Next(r);
            int q = rng.Next(r);
            if (p == q) continue;
            double theta = rng.NextDouble() * Math.PI * 2.0;
            double c = Math.Cos(theta);
            double s = Math.Sin(theta);
            bool leftSide = (step & 1) == 0;
            if (leftSide)
            {
                for (int j = 0; j < r; j++)
                {
                    double a = mDouble[p * r + j];
                    double b = mDouble[q * r + j];
                    mDouble[p * r + j] = c * a - s * b;
                    mDouble[q * r + j] = s * a + c * b;
                }
            }
            else
            {
                for (int i = 0; i < r; i++)
                {
                    double a = mDouble[i * r + p];
                    double b = mDouble[i * r + q];
                    mDouble[i * r + p] = c * a - s * b;
                    mDouble[i * r + q] = s * a + c * b;
                }
            }
        }

        float[] mFloat = new float[r * r];
        for (int i = 0; i < mFloat.Length; i++)
            mFloat[i] = (float)mDouble[i];

        SvdMath.ExactSvdSquareOrTall(mDouble, r, r, out double[] uRowMajor, out _, out double[] vRowMajor);

        // Given M = U * Sigma * V^T, the polar factor of M^T is R_ref = V * U^T.
        float[] rRef = new float[r * r];
        for (int i = 0; i < r; i++)
        {
            for (int j = 0; j < r; j++)
            {
                double sum = 0.0;
                for (int k = 0; k < r; k++)
                    sum += vRowMajor[i * r + k] * uRowMajor[j * r + k];
                rRef[i * r + j] = (float)sum;
            }
        }

        using var backend = new D3D12LittleBitBackend(adapterIndex.ToString());
        float[] rGpu = new float[r * r];
        bool ok = backend.TryComputePolarTransposeOnGpu(mFloat, r, rGpu, maxSteps: 18);
        Assert.True(ok, $"[{adapterName}] TryComputePolarTransposeOnGpu returned false.");

        float maxAbsDiff = 0f;
        for (int i = 0; i < r * r; i++)
            maxAbsDiff = Math.Max(maxAbsDiff, MathF.Abs(rGpu[i] - rRef[i]));
        Assert.True(maxAbsDiff < 1e-3f, $"[{adapterName}] Polar Procrustes maxAbsDiff={maxAbsDiff} >= 1e-3f");

        // Verify orthogonality: ||R^T R - I||_max < 1e-4f.
        float maxOrthoErr = 0f;
        for (int i = 0; i < r; i++)
        {
            for (int j = 0; j < r; j++)
            {
                double dot = 0.0;
                for (int k = 0; k < r; k++)
                    dot += (double)rGpu[k * r + i] * rGpu[k * r + j];
                double expected = (i == j) ? 1.0 : 0.0;
                maxOrthoErr = Math.Max(maxOrthoErr, (float)Math.Abs(dot - expected));
            }
        }
        Assert.True(maxOrthoErr < 1e-4f, $"[{adapterName}] Polar orthogonality error={maxOrthoErr} >= 1e-4f");
    }

    private static float[] RandomArray(Random rng, int len)
    {
        float[] a = new float[len];
        for (int i = 0; i < len; i++)
            a[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return a;
    }
}
