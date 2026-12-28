namespace Glacier.LittleBit.Training;

using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Numerics.Tensors;
using System.Threading;
using System.Threading.Tasks;
using Glacier.LittleBit.Encoder;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;

public enum QatTrainingMode : byte
{
    EndToEnd = 0,
    StreamedBlockWise = 1
}

public enum SteMode : byte
{
    HardTanh = 0,
    Unbounded = 1,
    TanhApprox = 2
}

public sealed record QatDistillationOptions
{
    public double TargetBpw { get; init; } = 1.0;
    public bool UseResidualCompensation { get; init; } = true;
    public QatTrainingMode Mode { get; init; } = QatTrainingMode.StreamedBlockWise;
    public SteMode SteMode { get; init; } = SteMode.HardTanh;
    public float SteClipThreshold { get; init; } = 1.25f;
    public float LatentInitScale { get; init; } = 0.5f;
    public float SoftSignTemp { get; init; } = 0.5f;

    public int Steps { get; init; } = 24;
    public int WarmupSteps { get; init; } = 4;
    public float LatentLearningRate { get; init; } = 2e-3f;
    public float ScaleLearningRate { get; init; } = 1e-3f;
    public float MinLrRatio { get; init; } = 0.1f;
    public float WeightDecay { get; init; } = 1e-4f;
    public float MaxGradNorm { get; init; } = 1.0f;
    public float AdamBeta1 { get; init; } = 0.9f;
    public float AdamBeta2 { get; init; } = 0.999f;
    public float AdamEps { get; init; } = 1e-8f;

    public float DistillTemperature { get; init; } = 2.0f;
    public float KdAlpha { get; init; } = 0.8f;
    public float HiddenMseWeight { get; init; } = 1.0f;
    public float HiddenCosineWeight { get; init; } = 0.5f;
    public int TopBlocksLogitKl { get; init; } = 1;

    public int MaxSeqLen { get; init; } = 128;
    public int BatchTokensLimit { get; init; } = 256;
    public bool UseGpuGemm { get; init; } = true;
    public long MaxShardBytes { get; init; } = 1_500_000_000L;
    public int Seed { get; init; } = 42;

    public EncoderOptions? InitEncoderOptions { get; init; }
    public IReadOnlyList<string>? CalibrationTexts { get; init; }
    public IReadOnlyList<int[]>? CalibrationTokenSequences { get; init; }
    public GltbTensorKind ExportDenseHint { get; init; } = GltbTensorKind.F16;
}

public sealed record QatLayerReport(
    int LayerIndex,
    string Name,
    double InitialLoss,
    double FinalLoss,
    int StepsExecuted,
    double ElapsedMs);

public sealed record QatTrainingReport(
    QatTrainingMode Mode,
    string OutputCheckpointDir,
    double InitialLoss,
    double FinalLoss,
    int TotalSteps,
    double ElapsedSeconds,
    IReadOnlyList<QatLayerReport> LayerReports);

internal static class GemmCompute
{
    private const long GpuMacThreshold = 131_072L;

    public static void Gemm(
        ILittleBitBackend? backend,
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        Span<float> c,
        int m,
        int n,
        int k,
        bool transA = false,
        bool transB = false,
        bool accumulate = false)
    {
        if (m <= 0 || n <= 0 || k <= 0)
        {
            if (!accumulate) c.Slice(0, Math.Max(0, m * n)).Clear();
            return;
        }

        if (backend != null &&
            (long)m * n * k >= GpuMacThreshold &&
            m <= 65535 * 16 &&
            n <= 65535 * 16)
        {
            GemmGpu(backend, a, b, c, m, n, k, transA, transB, accumulate);
            return;
        }

        GemmCpu(a, b, c, m, n, k, transA, transB, accumulate);
    }

    internal static void GemmWithCachedGpuB(
        D3D12EncoderBackend qatEnc,
        ReadOnlySpan<float> a,
        D3D12EncoderBackend.EncoderBuffer dB,
        Span<float> c,
        int m,
        int n,
        int k,
        bool transA = false,
        bool transB = false,
        bool accumulate = false)
    {
        if (m <= 0 || n <= 0 || k <= 0)
        {
            if (!accumulate) c.Slice(0, Math.Max(0, m * n)).Clear();
            return;
        }

        int outLen = checked(m * n);
        var dA = qatEnc.UploadFloats(a.Slice(0, checked(m * k)));
        var dC = qatEnc.RentBuffer((ulong)outLen * sizeof(float));
        try
        {
            qatEnc.BeginBatch();
            qatEnc.GemmStridedInBatch(dA, dB, dC, m, n, k, transA: transA, transB: transB, opMode: 0);
            qatEnc.EndBatch(wait: true);
            DownloadResult(qatEnc, dC, c, outLen, accumulate);
        }
        finally
        {
            qatEnc.ReturnBuffer(dA);
            qatEnc.ReturnBuffer(dC);
        }
    }

    private static void GemmGpu(
        ILittleBitBackend backend,
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        Span<float> c,
        int m,
        int n,
        int k,
        bool transA,
        bool transB,
        bool accumulate)
    {
        int outLen = checked(m * n);
        if (backend is D3D12LittleBitBackend d3d)
        {
            var qatEnc = d3d.GetOrCreateQatEncoderBackend();
            var dA = qatEnc.UploadFloats(a.Slice(0, checked(m * k)));
            var dB = qatEnc.UploadFloats(b.Slice(0, checked(n * k)));
            var dC = qatEnc.RentBuffer((ulong)outLen * sizeof(float));
            try
            {
                qatEnc.BeginBatch();
                qatEnc.GemmStridedInBatch(dA, dB, dC, m, n, k, transA: transA, transB: transB, opMode: 0);
                qatEnc.EndBatch(wait: true);
                DownloadResult(qatEnc, dC, c, outLen, accumulate);
            }
            finally
            {
                qatEnc.ReturnBuffer(dA);
                qatEnc.ReturnBuffer(dB);
                qatEnc.ReturnBuffer(dC);
            }
            return;
        }

        using var aBuf = backend.UploadFloatBuffer(a.Slice(0, checked(m * k)));
        using var bBuf = backend.UploadFloatBuffer(b.Slice(0, checked(n * k)));
        using var cBuf = backend.CreateBuffer((ulong)outLen * sizeof(float));

        backend.BeginCommandList();
        backend.DispatchTiledGemm(aBuf, bBuf, cBuf, m, n, k, transA, transB, subtractMode: false);
        backend.EndAndSubmit(wait: true);

        if (!accumulate)
        {
            backend.DownloadFloats(cBuf, c.Slice(0, outLen));
        }
        else
        {
            float[] tmp = ArrayPool<float>.Shared.Rent(outLen);
            try
            {
                Span<float> tmpSpan = tmp.AsSpan(0, outLen);
                backend.DownloadFloats(cBuf, tmpSpan);
                TensorPrimitives.Add(c.Slice(0, outLen), tmpSpan, c.Slice(0, outLen));
            }
            finally
            {
                ArrayPool<float>.Shared.Return(tmp);
            }
        }
    }

    private static void DownloadResult(
        D3D12EncoderBackend qatEnc,
        D3D12EncoderBackend.EncoderBuffer dC,
        Span<float> c,
        int outLen,
        bool accumulate)
    {
        if (!accumulate)
        {
            qatEnc.DownloadFloats(dC, c.Slice(0, outLen));
            return;
        }

        float[] tmp = ArrayPool<float>.Shared.Rent(outLen);
        try
        {
            Span<float> tmpSpan = tmp.AsSpan(0, outLen);
            qatEnc.DownloadFloats(dC, tmpSpan);
            TensorPrimitives.Add(c.Slice(0, outLen), tmpSpan, c.Slice(0, outLen));
        }
        finally
        {
            ArrayPool<float>.Shared.Return(tmp);
        }
    }

    private static unsafe void GemmCpu(
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        Span<float> c,
        int m,
        int n,
        int k,
        bool transA,
        bool transB,
        bool accumulate)
    {
        int outLen = checked(m * n);
        if (!accumulate)
            c.Slice(0, outLen).Clear();

        long work = (long)m * n * k;
        bool useParallel = (work >= 32_768L && m >= 4) || (m == 1 && transB && (long)n * k >= 131_072L);

        if (!transA && !transB)
        {
            if (useParallel)
            {
                fixed (float* pA = a)
                fixed (float* pB = b)
                fixed (float* pC = c)
                {
                    nint aAddr = (nint)pA;
                    nint bAddr = (nint)pB;
                    nint cAddr = (nint)pC;
                    Parallel.ForEach(Partitioner.Create(0, m), range =>
                    {
                        float* ap = (float*)aAddr;
                        float* bp = (float*)bAddr;
                        float* cp = (float*)cAddr;
                        for (int i = range.Item1; i < range.Item2; i++)
                        {
                            Span<float> cRow = new(cp + (long)i * n, n);
                            int aOff = i * k;
                            for (int p = 0; p < k; p++)
                            {
                                float av = ap[aOff + p];
                                if (av != 0.0f)
                                    TensorPrimitives.MultiplyAdd(new ReadOnlySpan<float>(bp + (long)p * n, n), av, cRow, cRow);
                            }
                        }
                    });
                }
            }
            else
            {
                for (int i = 0; i < m; i++)
                {
                    Span<float> cRow = c.Slice(i * n, n);
                    int aOff = i * k;
                    for (int p = 0; p < k; p++)
                    {
                        float av = a[aOff + p];
                        if (av != 0.0f)
                            TensorPrimitives.MultiplyAdd(b.Slice(p * n, n), av, cRow, cRow);
                    }
                }
            }
            return;
        }

        if (!transA && transB)
        {
            if (m == 1 && useParallel)
            {
                fixed (float* pA = a)
                fixed (float* pB = b)
                fixed (float* pC = c)
                {
                    nint aAddr = (nint)pA;
                    nint bAddr = (nint)pB;
                    nint cAddr = (nint)pC;
                    Parallel.ForEach(Partitioner.Create(0, n), range =>
                    {
                        ReadOnlySpan<float> aRow = new((float*)aAddr, k);
                        float* bp = (float*)bAddr;
                        float* cp = (float*)cAddr;
                        for (int j = range.Item1; j < range.Item2; j++)
                            cp[j] += TensorPrimitives.Dot(aRow, new ReadOnlySpan<float>(bp + (long)j * k, k));
                    });
                }
            }
            else if (useParallel)
            {
                fixed (float* pA = a)
                fixed (float* pB = b)
                fixed (float* pC = c)
                {
                    nint aAddr = (nint)pA;
                    nint bAddr = (nint)pB;
                    nint cAddr = (nint)pC;
                    Parallel.ForEach(Partitioner.Create(0, m), range =>
                    {
                        float* ap = (float*)aAddr;
                        float* bp = (float*)bAddr;
                        float* cp = (float*)cAddr;
                        for (int i = range.Item1; i < range.Item2; i++)
                        {
                            ReadOnlySpan<float> aRow = new(ap + (long)i * k, k);
                            long cOff = (long)i * n;
                            for (int j = 0; j < n; j++)
                                cp[cOff + j] += TensorPrimitives.Dot(aRow, new ReadOnlySpan<float>(bp + (long)j * k, k));
                        }
                    });
                }
            }
            else
            {
                for (int i = 0; i < m; i++)
                {
                    ReadOnlySpan<float> aRow = a.Slice(i * k, k);
                    int cOff = i * n;
                    for (int j = 0; j < n; j++)
                        c[cOff + j] += TensorPrimitives.Dot(aRow, b.Slice(j * k, k));
                }
            }
            return;
        }

        if (transA && !transB)
        {
            if (useParallel)
            {
                fixed (float* pA = a)
                fixed (float* pB = b)
                fixed (float* pC = c)
                {
                    nint aAddr = (nint)pA;
                    nint bAddr = (nint)pB;
                    nint cAddr = (nint)pC;
                    Parallel.ForEach(Partitioner.Create(0, m), range =>
                    {
                        float* ap = (float*)aAddr;
                        float* bp = (float*)bAddr;
                        float* cp = (float*)cAddr;
                        for (int i = range.Item1; i < range.Item2; i++)
                        {
                            Span<float> cRow = new(cp + (long)i * n, n);
                            for (int p = 0; p < k; p++)
                            {
                                float av = ap[(long)p * m + i];
                                if (av != 0.0f)
                                    TensorPrimitives.MultiplyAdd(new ReadOnlySpan<float>(bp + (long)p * n, n), av, cRow, cRow);
                            }
                        }
                    });
                }
            }
            else
            {
                for (int i = 0; i < m; i++)
                {
                    Span<float> cRow = c.Slice(i * n, n);
                    for (int p = 0; p < k; p++)
                    {
                        float av = a[p * m + i];
                        if (av != 0.0f)
                            TensorPrimitives.MultiplyAdd(b.Slice(p * n, n), av, cRow, cRow);
                    }
                }
            }
            return;
        }

        // transA && transB: A is [k x m], B is [n x k]
        float[] aT = ArrayPool<float>.Shared.Rent(checked(m * k));
        try
        {
            for (int p = 0; p < k; p++)
            {
                int srcOff = p * m;
                for (int i = 0; i < m; i++)
                    aT[i * k + p] = a[srcOff + i];
            }

            if (m == 1 && useParallel)
            {
                fixed (float* pA = aT)
                fixed (float* pB = b)
                fixed (float* pC = c)
                {
                    nint aAddr = (nint)pA;
                    nint bAddr = (nint)pB;
                    nint cAddr = (nint)pC;
                    Parallel.ForEach(Partitioner.Create(0, n), range =>
                    {
                        ReadOnlySpan<float> aRow = new((float*)aAddr, k);
                        float* bp = (float*)bAddr;
                        float* cp = (float*)cAddr;
                        for (int j = range.Item1; j < range.Item2; j++)
                            cp[j] += TensorPrimitives.Dot(aRow, new ReadOnlySpan<float>(bp + (long)j * k, k));
                    });
                }
            }
            else if (useParallel)
            {
                fixed (float* pA = aT)
                fixed (float* pB = b)
                fixed (float* pC = c)
                {
                    nint aAddr = (nint)pA;
                    nint bAddr = (nint)pB;
                    nint cAddr = (nint)pC;
                    Parallel.ForEach(Partitioner.Create(0, m), range =>
                    {
                        float* ap = (float*)aAddr;
                        float* bp = (float*)bAddr;
                        float* cp = (float*)cAddr;
                        for (int i = range.Item1; i < range.Item2; i++)
                        {
                            ReadOnlySpan<float> aRow = new(ap + (long)i * k, k);
                            long cOff = (long)i * n;
                            for (int j = 0; j < n; j++)
                                cp[cOff + j] += TensorPrimitives.Dot(aRow, new ReadOnlySpan<float>(bp + (long)j * k, k));
                        }
                    });
                }
            }
            else
            {
                for (int i = 0; i < m; i++)
                {
                    ReadOnlySpan<float> aRow = aT.AsSpan(i * k, k);
                    int cOff = i * n;
                    for (int j = 0; j < n; j++)
                        c[cOff + j] += TensorPrimitives.Dot(aRow, b.Slice(j * k, k));
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(aT);
        }
    }
}
