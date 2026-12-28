namespace Glacier.LittleBit.Tests;

using System;
using System.Collections.Generic;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;
using Glacier.Quant.Kernels;
using Xunit;

[Trait("Hardware", "Gpu")]
public sealed class GpuKernelParityTests
{
    public static IEnumerable<object[]> AllHardwareAdapters()
    {
        if (!OperatingSystem.IsWindows())
            yield break;

        IReadOnlyList<GpuDeviceDescriptor> devices;
        try
        {
            devices = D3D12ComputeDevice.EnumerateDevices();
        }
        catch (Exception ex) when (ex is DllNotFoundException or PlatformNotSupportedException or InvalidOperationException or System.Runtime.InteropServices.COMException)
        {
            System.Diagnostics.Debug.WriteLine($"D3D12 device enumeration skipped: {ex.Message}");
            yield break;
        }

        foreach (var d in devices)
            yield return [d.AdapterIndex, d.Name];
    }

    [Theory]
    [MemberData(nameof(AllHardwareAdapters))]
    public void Ltb2Gemv_MatchesCpuReference_AcrossShapesPathsAndBias(int adapterIndex, string adapterName)
    {
        _ = adapterName;
        using var backend = new D3D12LittleBitBackend(adapterIndex.ToString());

        (int Rows, int Cols, int Rank, bool Residual, bool HasBias)[] cases =
        [
            (256, 256, 32, false, false),
            (256, 256, 32, true, false),
            (512, 1024, 64, true, true),
            (1024, 512, 48, true, false),
            (137, 293, 37, true, true),
        ];

        var rng = new Random(2026);
        foreach (var (rows, cols, rank, residual, hasBias) in cases)
        {
            float[] w = CreateRandomFloats(rng, rows * cols, 0.05f);
            float[] x = CreateRandomFloats(rng, cols, 1.0f);
            float[] bias = hasBias ? CreateRandomFloats(rng, rows, 0.25f) : [];

            var ltb = LittleBit2Quantizer.Quantize(w, rows, cols, new LittleBit2Options
            {
                Rank = rank,
                ResidualRank = rank,
                UseResidualCompensation = residual,
                JointItqIterations = 10,
                Seed = 42
            });

            float[] cpuY = new float[rows];
            LittleBit2Quantizer.MatVecMul(ltb, x, cpuY);
            if (hasBias)
            {
                for (int i = 0; i < rows; i++) cpuY[i] += bias[i];
            }

            using var dX = backend.UploadFloatBuffer(x);
            using var dZ = backend.CreateBuffer((ulong)rank * sizeof(float));
            using var dY = backend.CreateBuffer((ulong)rows * sizeof(float));

            if (hasBias)
            {
                using var layer = backend.UploadLayer(
                    ltb, ltb, ltb, ltb, ltb, ltb, ltb,
                    new float[cols], new float[cols],
                    bias, [], [], [], []);
                backend.BeginCommandList();
                backend.DispatchLtb2MatVec(layer.AttnQ, dX, dZ, dY, layer, layer.QBiasOffset, hasBias: true, accumulateY: false);
                backend.EndAndSubmit(wait: true);
            }
            else
            {
                var (dBuf, dMat) = backend.UploadStandaloneMatrix(ltb);
                using (dBuf)
                {
                    backend.BeginCommandList();
                    backend.DispatchLtb2MatVec(dMat, dX, dZ, dY);
                    backend.EndAndSubmit(wait: true);
                }
            }

            float[] gpuY = new float[rows];
            backend.DownloadFloats(dY, gpuY);

            float maxDiff = 0.0f;
            for (int i = 0; i < rows; i++)
                maxDiff = Math.Max(maxDiff, Math.Abs(cpuY[i] - gpuY[i]));

            Assert.True(maxDiff < 1e-3f, $"[{adapterName}] LTB2 GEMV mismatch for ({rows}x{cols}, r={rank}, res={residual}, bias={hasBias}): maxDiff={maxDiff}");
        }
    }

    [Theory]
    [MemberData(nameof(AllHardwareAdapters))]
    public void DenseGemvAndEmbedLookup_Q8AndQ4_MatchCpuReference(int adapterIndex, string adapterName)
    {
        using var backend = new D3D12LittleBitBackend(adapterIndex.ToString());
        var rng = new Random(77);

        (int Rows, int Cols)[] shapes = [(128, 256), (77, 113)];
        foreach (var (rows, cols) in shapes)
        {
            float[] w = CreateRandomFloats(rng, rows * cols, 0.2f);
            float[] x = CreateRandomFloats(rng, cols, 1.0f);

            foreach (var kind in new[] { GltbTensorKind.Q8_0Aligned, GltbTensorKind.Q4_0Aligned })
            {
                byte[] packed = kind == GltbTensorKind.Q8_0Aligned
                    ? GpuQuantBlocks.QuantizeQ8_0Aligned(w, rows, cols)
                    : GpuQuantBlocks.QuantizeQ4_0Aligned(w, rows, cols);

                float[] dequant = new float[rows * cols];
                if (kind == GltbTensorKind.Q8_0Aligned)
                    GpuQuantBlocks.DequantizeQ8_0Aligned(packed, rows, cols, dequant);
                else
                    GpuQuantBlocks.DequantizeQ4_0Aligned(packed, rows, cols, dequant);

                float[] cpuY = new float[rows];
                for (int r = 0; r < rows; r++)
                {
                    double sum = 0.0;
                    int off = r * cols;
                    for (int c = 0; c < cols; c++)
                        sum += dequant[off + c] * x[c];
                    cpuY[r] = (float)sum;
                }

                using var dW = backend.UploadBuffer(packed);
                using var dX = backend.UploadFloatBuffer(x);
                using var dY = backend.CreateBuffer((ulong)rows * sizeof(float));

                backend.BeginCommandList();
                backend.DispatchDenseGemv(kind, dW, dX, dY, rows, cols);
                backend.EndAndSubmit(wait: true);

                float[] gpuY = new float[rows];
                backend.DownloadFloats(dY, gpuY);

                float maxDiff = 0.0f;
                for (int r = 0; r < rows; r++)
                    maxDiff = Math.Max(maxDiff, Math.Abs(cpuY[r] - gpuY[r]));

                Assert.True(maxDiff < 1e-4f, $"[{adapterName}] {kind} GEMV mismatch ({rows}x{cols}): {maxDiff}");

                // Embedding lookup parity on row tokenId
                int tokenId = rows - 1;
                using var dEmbOut = backend.CreateBuffer((ulong)cols * sizeof(float));
                backend.BeginCommandList();
                backend.DispatchEmbedLookup(kind, dW, tokenId, dEmbOut, cols);
                backend.EndAndSubmit(wait: true);

                float[] gpuEmb = new float[cols];
                backend.DownloadFloats(dEmbOut, gpuEmb);
                float maxEmbDiff = 0.0f;
                for (int c = 0; c < cols; c++)
                    maxEmbDiff = Math.Max(maxEmbDiff, Math.Abs(dequant[tokenId * cols + c] - gpuEmb[c]));

                Assert.True(maxEmbDiff < 1e-6f, $"[{adapterName}] {kind} EmbedLookup mismatch: {maxEmbDiff}");
            }
        }
    }

    [Theory]
    [MemberData(nameof(AllHardwareAdapters))]
    public void ArgMaxShader_MatchesCpuArgMax(int adapterIndex, string adapterName)
    {
        using var backend = new D3D12LittleBitBackend(adapterIndex.ToString());
        var rng = new Random(99);

        foreach (int size in new[] { 256, 513, 32000 })
        {
            float[] logits = CreateRandomFloats(rng, size, 10.0f);
            int expectedIdx = size - 13;
            logits[expectedIdx] = 42.5f;

            using var dLogits = backend.UploadFloatBuffer(logits);
            using var dOut = backend.CreateBuffer(16UL);

            backend.BeginCommandList();
            backend.DispatchArgMax(dLogits, dOut, size);
            backend.EndAndSubmit(wait: true);

            uint actual = backend.DownloadSingleUInt32(dOut);
            Assert.Equal((uint)expectedIdx, actual);
        }
        _ = adapterName;
    }

    private static float[] CreateRandomFloats(Random rng, int count, float scale)
    {
        float[] arr = new float[count];
        for (int i = 0; i < count; i++)
            arr[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
        return arr;
    }
}
