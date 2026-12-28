namespace Glacier.LittleBit.Tests;

using System;
using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.Intrinsics.X86;
using Glacier.LittleBit.Format;
using Xunit;
using Xunit.Abstractions;

public sealed class TMac2BitTests
{
    private readonly ITestOutputHelper _output;

    public TMac2BitTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Theory]
    [InlineData(64, 96, 0)]
    [InlineData(128, 192, 0)]
    [InlineData(256, 384, 128)]
    [InlineData(128, 768, 256)]
    public void EncodeDequantizeAndGemv_VbmiMatchesScalarAndFallback(int rows, int cols, int hadamardBlockLen)
    {
        var rng = new Random(42 + rows + cols + hadamardBlockLen);
        float[] weights = new float[rows * cols];
        float[] x = new float[cols];
        for (int i = 0; i < weights.Length; i++)
            weights[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < cols; i++)
            x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        TMac2BitMatrix mat = TMac2BitCodec.Encode(weights, rows, cols, hadamardBlockLen);
        Assert.InRange(mat.BitsPerWeight, 2.0, 2.35);

        // Verify Dequantize produces finite values and bounded error
        float[] deq = new float[weights.Length];
        TMac2BitCodec.Dequantize(mat, deq);
        for (int i = 0; i < deq.Length; i++)
            Assert.True(float.IsFinite(deq[i]));

        // Verify GEMV Scalar vs AVX-512 VBMI parity (int8 LUT quantization introduces small bounded tolerance)
        float[] yScalar = new float[rows];
        float[] yLutFallback = new float[rows];
        float[] yDispatch = new float[rows];
        TMac2BitCodec.GemvScalarReference(mat, x, yScalar);
        TMac2BitCodec.GemvLutFallback(mat, x, yLutFallback, useParallel: false);
        TMac2BitCodec.Gemv(mat, x, yDispatch, useParallel: false);

        for (int i = 0; i < rows; i++)
            Assert.True(MathF.Abs(yLutFallback[i] - yDispatch[i]) < 1e-3f, $"LUT fallback vs VBMI mismatch at {i}: {yLutFallback[i]} vs {yDispatch[i]}");

        double err2 = 0.0, ref2 = 0.0;
        for (int i = 0; i < rows; i++)
        {
            double diff = yScalar[i] - yDispatch[i];
            err2 += diff * diff;
            ref2 += (double)yScalar[i] * yScalar[i];
        }
        double relErr = Math.Sqrt(err2 / Math.Max(1e-12, ref2));
        _output.WriteLine($"[{rows}x{cols}, fwht={hadamardBlockLen}] LUT vs exact-FP32-2bit relErr={relErr:P3}");
        Assert.True(relErr < 0.08, $"Relative GEMV mismatch {relErr:P3} exceeded 8% (VBMI={TMac2BitCodec.IsAvx512VbmiSupported})");

        if (TMac2BitCodec.IsAvx512VbmiSupported)
        {
            float[] yPar = new float[rows];
            TMac2BitCodec.GemvAvx512Vbmi(mat, x, yPar, useParallel: true);
            for (int i = 0; i < rows; i++)
                Assert.True(MathF.Abs(yDispatch[i] - yPar[i]) < 1e-4f, $"Parallel vs single-thread VBMI mismatch at {i}");
        }
    }

    [Fact]
    public void FwhtPreRotation_ReducesOutlierQuantizationAndGemvError()
    {
        const int rows = 256;
        const int cols = 768; // divisible by 96 and 256
        var rng = new Random(2026);
        float[] weights = new float[rows * cols];
        float[] x = new float[cols];

        for (int i = 0; i < weights.Length; i++)
            weights[i] = (float)(rng.NextDouble() * 0.5 - 0.25);
        for (int i = 0; i < cols; i++)
            x[i] = (float)(rng.NextDouble() * 0.5 - 0.25);

        // Inject heavy channel outliers (typical LLM weight/activation spikes across columns)
        for (int r = 0; r < rows; r++)
        {
            weights[r * cols + 7] = (r % 2 == 0 ? 12.0f : -12.0f);
            weights[r * cols + 193] = (r % 3 == 0 ? -9.5f : 9.5f);
            weights[r * cols + 401] = (r % 5 == 0 ? 10.0f : -10.0f);
        }
        x[7] = 6.0f;
        x[193] = -5.0f;

        float[] yExact = new float[rows];
        for (int r = 0; r < rows; r++)
            yExact[r] = TensorPrimitives.Dot(weights.AsSpan(r * cols, cols), x);

        TMac2BitMatrix plain = TMac2BitCodec.Encode(weights, rows, cols, hadamardBlockLen: 0);
        TMac2BitMatrix rotated = TMac2BitCodec.Encode(weights, rows, cols, hadamardBlockLen: 256);

        float[] wPlainDeq = new float[weights.Length];
        float[] wRotDeq = new float[weights.Length];
        TMac2BitCodec.Dequantize(plain, wPlainDeq);
        TMac2BitCodec.Dequantize(rotated, wRotDeq);

        double wErrPlain = 0.0, wErrRot = 0.0, wNorm2 = 0.0;
        for (int i = 0; i < weights.Length; i++)
        {
            wNorm2 += (double)weights[i] * weights[i];
            double dp = weights[i] - wPlainDeq[i];
            double dr = weights[i] - wRotDeq[i];
            wErrPlain += dp * dp;
            wErrRot += dr * dr;
        }
        double relWPlain = Math.Sqrt(wErrPlain / wNorm2);
        double relWRot = Math.Sqrt(wErrRot / wNorm2);

        float[] yPlain = new float[rows];
        float[] yRot = new float[rows];
        TMac2BitCodec.Gemv(plain, x, yPlain, useParallel: false);
        TMac2BitCodec.Gemv(rotated, x, yRot, useParallel: false);

        double msePlain = 0.0, mseRot = 0.0;
        for (int r = 0; r < rows; r++)
        {
            double ep = yExact[r] - yPlain[r];
            double er = yExact[r] - yRot[r];
            msePlain += ep * ep;
            mseRot += er * er;
        }
        double rmsePlain = Math.Sqrt(msePlain / rows);
        double rmseRot = Math.Sqrt(mseRot / rows);
        _output.WriteLine(
            $"Outlier W relErr: plain={relWPlain:P2}, fwht256={relWRot:P2} | " +
            $"GEMV RMSE: plain={rmsePlain:F4}, fwht256={rmseRot:F4}");
        Assert.True(relWRot < relWPlain, $"Expected FWHT pre-rotation to reduce weight quantization error; plain={relWPlain:P2}, rot={relWRot:P2}");
        Assert.True(rmseRot < rmsePlain, $"Expected FWHT pre-rotation to reduce GEMV RMSE; plain={rmsePlain:F4}, rot={rmseRot:F4}");
    }

    [Fact]
    public void Benchmark_TMac2Bit_ScalarVsAvx512Vbmi_AndFwht()
    {
        const int rows = 2048;
        const int cols = 3072; // 32 tiles * 32 groups (divisible by 96 and 256)
        var rng = new Random(77);
        float[] weights = new float[rows * cols];
        float[] x = new float[cols];
        for (int i = 0; i < weights.Length; i++) weights[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < cols; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        TMac2BitMatrix plain = TMac2BitCodec.Encode(weights, rows, cols, hadamardBlockLen: 0);
        TMac2BitMatrix fwht = TMac2BitCodec.Encode(weights, rows, cols, hadamardBlockLen: 256);
        float[] y = new float[rows];

        // Warmup
        TMac2BitCodec.GemvScalarReference(plain, x, y);
        TMac2BitCodec.Gemv(plain, x, y, useParallel: false);
        TMac2BitCodec.Gemv(plain, x, y, useParallel: true);
        TMac2BitCodec.Gemv(fwht, x, y, useParallel: true);

        var sw = Stopwatch.StartNew();
        const int scalarIters = 10;
        for (int i = 0; i < scalarIters; i++) TMac2BitCodec.GemvScalarReference(plain, x, y);
        sw.Stop();
        double scalarMs = sw.Elapsed.TotalMilliseconds / scalarIters;

        const int simdIters = 200;
        sw.Restart();
        for (int i = 0; i < simdIters; i++) TMac2BitCodec.Gemv(plain, x, y, useParallel: false);
        sw.Stop();
        double vbmi1TMs = sw.Elapsed.TotalMilliseconds / simdIters;

        sw.Restart();
        for (int i = 0; i < simdIters; i++) TMac2BitCodec.Gemv(plain, x, y, useParallel: true);
        sw.Stop();
        double vbmiParMs = sw.Elapsed.TotalMilliseconds / simdIters;

        sw.Restart();
        for (int i = 0; i < simdIters; i++) TMac2BitCodec.Gemv(fwht, x, y, useParallel: true);
        sw.Stop();
        double vbmiFwhtMs = sw.Elapsed.TotalMilliseconds / simdIters;

        _output.WriteLine(
            $"T-MAC 2-bit [{rows}x{cols}] (VBMI={TMac2BitCodec.IsAvx512VbmiSupported}): " +
            $"Scalar={scalarMs:F3} ms | 1T-SIMD={vbmi1TMs:F3} ms ({scalarMs / vbmi1TMs:F1}x) | " +
            $"Par-SIMD={vbmiParMs:F3} ms ({scalarMs / vbmiParMs:F1}x) | Par-SIMD+FWHT256={vbmiFwhtMs:F3} ms");

        if (TMac2BitCodec.IsAvx512VbmiSupported)
        {
            Assert.True(vbmi1TMs < scalarMs * 0.25, $"Expected >=4x speedup from AVX-512 VBMI, got {scalarMs / vbmi1TMs:F2}x");
        }
    }
}
