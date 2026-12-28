namespace Glacier.LittleBit.Training;

using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Numerics;
using System.Numerics.Tensors;
using System.Threading.Tasks;
using Glacier.LittleBit.Gpu;
using Glacier.Quant.Kernels;

/// <summary>
/// Trainable factorized LittleBit-2 linear projection holding latent binary parameters
/// <c>(U_lat, V_lat)</c> and tri-scales <c>(h, g, ell)</c> per path with exact Straight-Through Estimator (STE) gradients.
/// </summary>
public sealed class LittleBit2LatentLinear
{
    public sealed class LatentPath
    {
        public int Rows { get; }
        public int Cols { get; }
        public int Rank { get; }

        public float[] ULat { get; }
        public float[] VLat { get; }
        public float[] H { get; }
        public float[] G { get; }
        public float[] Ell { get; }

        public float[] GradULat { get; }
        public float[] GradVLat { get; }
        public float[] GradH { get; }
        public float[] GradG { get; }
        public float[] GradEll { get; }

        // Forward cache for exact backward
        internal float[]? CachedUb;
        internal float[]? CachedVb;
        internal float[]? CachedXg;
        internal float[]? CachedA;
        internal float[]? CachedZ;
        internal float[]? CachedB;

        // Optional persistent GPU step-scoped buffers
        internal D3D12EncoderBackend.EncoderBuffer? GpuUb;
        internal D3D12EncoderBackend.EncoderBuffer? GpuVb;
        internal D3D12EncoderBackend.EncoderBuffer? GpuDUbGrad;
        internal D3D12EncoderBackend.EncoderBuffer? GpuDVbGrad;
        internal bool GpuGradAccumulated;

        public LatentPath(int rows, int cols, int rank, float[] uLat, float[] vLat, float[] h, float[] g, float[] ell)
        {
            Rows = rows;
            Cols = cols;
            Rank = rank;
            ULat = uLat;
            VLat = vLat;
            H = h;
            G = g;
            Ell = ell;

            GradULat = new float[uLat.Length];
            GradVLat = new float[vLat.Length];
            GradH = new float[h.Length];
            GradG = new float[g.Length];
            GradEll = new float[ell.Length];
        }
    }

    private readonly List<LatentPath> _paths;
    private float[]? _cachedX;
    private int _cachedBatchTokens;
    private bool _gpuStepActive;
    private float[]? _scratchDB;
    private float[]? _scratchDXg;
    private float[]? _scratchDUb;
    private float[]? _scratchDVb;
    private float[]? _scratchDZ;
    private float[]? _scratchDA;

    public int Rows { get; }
    public int Cols { get; }
    public float[]? Bias { get; }
    public float[]? GradBias { get; }
    public SteMode SteMode { get; set; }
    public float SteClipThreshold { get; set; }
    public float SoftSignTemp { get; set; }
    internal bool UseSoftSignForGradCheck { get; set; }

    public IReadOnlyList<LatentPath> Paths => _paths;

    private LittleBit2LatentLinear(
        int rows,
        int cols,
        List<LatentPath> paths,
        float[]? bias,
        SteMode steMode,
        float steClipThreshold,
        float softSignTemp)
    {
        Rows = rows;
        Cols = cols;
        _paths = paths;
        Bias = bias;
        GradBias = bias != null ? new float[bias.Length] : null;
        SteMode = steMode;
        SteClipThreshold = steClipThreshold;
        SoftSignTemp = softSignTemp;
    }

    public static LittleBit2LatentLinear FromLittleBit2Tensor(
        LittleBit2Tensor tensor,
        float[]? bias = null,
        float latentInitScale = 0.5f,
        SteMode steMode = SteMode.HardTanh,
        float steClipThreshold = 1.25f,
        float softSignTemp = 0.5f)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        if (bias != null && bias.Length != tensor.Rows)
            throw new ArgumentException($"Bias length ({bias.Length}) must equal Rows ({tensor.Rows}).", nameof(bias));

        var paths = new List<LatentPath>(tensor.PathCount)
        {
            UnpackPath(tensor.Primary, latentInitScale)
        };
        if (tensor.Residual is { } res)
            paths.Add(UnpackPath(res, latentInitScale));

        float[]? biasCopy = bias != null ? (float[])bias.Clone() : null;
        return new LittleBit2LatentLinear(tensor.Rows, tensor.Cols, paths, biasCopy, steMode, steClipThreshold, softSignTemp);
    }

    public void RegisterParameters(AdamWOptimizer optimizer, float latentWeightDecay, bool trainBias = false)
    {
        ArgumentNullException.ThrowIfNull(optimizer);
        for (int p = 0; p < _paths.Count; p++)
        {
            var path = _paths[p];
            optimizer.Register(path.ULat, path.GradULat, latentWeightDecay, isScale: false);
            optimizer.Register(path.VLat, path.GradVLat, latentWeightDecay, isScale: false);
            optimizer.Register(path.H, path.GradH, 0.0f, isScale: true);
            optimizer.Register(path.G, path.GradG, 0.0f, isScale: true);
            optimizer.Register(path.Ell, path.GradEll, 0.0f, isScale: true);
        }

        if (trainBias && Bias != null && GradBias != null)
            optimizer.Register(Bias, GradBias, 0.0f, isScale: true);
    }

    public void ZeroGrad()
    {
        for (int p = 0; p < _paths.Count; p++)
        {
            var path = _paths[p];
            Array.Clear(path.GradULat);
            Array.Clear(path.GradVLat);
            Array.Clear(path.GradH);
            Array.Clear(path.GradG);
            Array.Clear(path.GradEll);
        }
        if (GradBias != null)
            Array.Clear(GradBias);
    }

    internal void BeginGpuStep(D3D12EncoderBackend qatEnc, bool allocateGradBuffers = true)
    {
        if ((long)Rows * Cols < 65_536L)
            return;

        _gpuStepActive = true;
        for (int p = 0; p < _paths.Count; p++)
        {
            var path = _paths[p];
            int rank = path.Rank;
            float[] ub = EnsureBuf(ref path.CachedUb, Rows * rank);
            float[] vb = EnsureBuf(ref path.CachedVb, rank * Cols);
            BinarizeLatents(path.ULat, ub);
            BinarizeLatents(path.VLat, vb);

            ulong ubBytes = (ulong)Rows * (ulong)rank * sizeof(float);
            ulong vbBytes = (ulong)rank * (ulong)Cols * sizeof(float);
            path.GpuUb ??= qatEnc.RentBuffer(ubBytes);
            path.GpuVb ??= qatEnc.RentBuffer(vbBytes);
            qatEnc.UploadFloatsInto(path.GpuUb, ub);
            qatEnc.UploadFloatsInto(path.GpuVb, vb);

            if (allocateGradBuffers)
            {
                path.GpuDUbGrad ??= qatEnc.RentBuffer(ubBytes);
                path.GpuDVbGrad ??= qatEnc.RentBuffer(vbBytes);
            }
            path.GpuGradAccumulated = false;
        }
    }

    internal void EndGpuStepAndAccumulateGrads(D3D12EncoderBackend qatEnc)
    {
        if (!_gpuStepActive)
            return;

        for (int p = 0; p < _paths.Count; p++)
        {
            var path = _paths[p];
            if (!path.GpuGradAccumulated)
                continue;

            int rank = path.Rank;
            if (path.GpuDUbGrad != null)
            {
                float[] dUb = EnsureBuf(ref _scratchDUb, Rows * rank);
                qatEnc.DownloadFloats(path.GpuDUbGrad, dUb);
                AccumulateSteGrad(path.ULat, path.CachedUb!, dUb, path.GradULat);
            }
            if (path.GpuDVbGrad != null)
            {
                float[] dVb = EnsureBuf(ref _scratchDVb, rank * Cols);
                qatEnc.DownloadFloats(path.GpuDVbGrad, dVb);
                AccumulateSteGrad(path.VLat, path.CachedVb!, dVb, path.GradVLat);
            }
            path.GpuGradAccumulated = false;
        }
    }

    internal void EndGpuSession(D3D12EncoderBackend qatEnc)
    {
        _gpuStepActive = false;
        for (int p = 0; p < _paths.Count; p++)
        {
            var path = _paths[p];
            if (path.GpuUb != null) { qatEnc.ReturnBuffer(path.GpuUb); path.GpuUb = null; }
            if (path.GpuVb != null) { qatEnc.ReturnBuffer(path.GpuVb); path.GpuVb = null; }
            if (path.GpuDUbGrad != null) { qatEnc.ReturnBuffer(path.GpuDUbGrad); path.GpuDUbGrad = null; }
            if (path.GpuDVbGrad != null) { qatEnc.ReturnBuffer(path.GpuDVbGrad); path.GpuDVbGrad = null; }
            path.GpuGradAccumulated = false;
        }
    }

    public void Forward(
        ReadOnlySpan<float> x,
        int batchTokens,
        Span<float> y,
        bool saveForBackward = true,
        ILittleBitBackend? backend = null)
    {
        if (batchTokens <= 0)
            throw new ArgumentOutOfRangeException(nameof(batchTokens));

        int xLen = checked(batchTokens * Cols);
        int yLen = checked(batchTokens * Rows);
        if (x.Length < xLen)
            throw new ArgumentException($"Input x length ({x.Length}) < {xLen}.", nameof(x));
        if (y.Length < yLen)
            throw new ArgumentException($"Output y length ({y.Length}) < {yLen}.", nameof(y));

        ReadOnlySpan<float> xSlice = x.Slice(0, xLen);
        Span<float> ySlice = y.Slice(0, yLen);
        ySlice.Clear();

        if (saveForBackward)
        {
            if (_cachedX == null || _cachedX.Length != xLen)
                _cachedX = new float[xLen];
            xSlice.CopyTo(_cachedX);
            _cachedBatchTokens = batchTokens;
        }

        D3D12EncoderBackend? qatEnc = (_gpuStepActive && backend is D3D12LittleBitBackend d3d)
            ? d3d.GetOrCreateQatEncoderBackend()
            : null;

        if (_paths.Count == 2 && qatEnc != null &&
            _paths[0].GpuVb != null && _paths[0].GpuUb != null &&
            _paths[1].GpuVb != null && _paths[1].GpuUb != null)
        {
            var p0 = _paths[0];
            var p1 = _paths[1];
            int r0 = p0.Rank;
            int r1 = p1.Rank;

            float[] xg0 = EnsureBuf(ref p0.CachedXg, xLen);
            float[] xg1 = EnsureBuf(ref p1.CachedXg, xLen);
            float[] a0 = EnsureBuf(ref p0.CachedA, batchTokens * r0);
            float[] a1 = EnsureBuf(ref p1.CachedA, batchTokens * r1);
            float[] z0 = EnsureBuf(ref p0.CachedZ, batchTokens * r0);
            float[] z1 = EnsureBuf(ref p1.CachedZ, batchTokens * r1);
            float[] b0 = EnsureBuf(ref p0.CachedB, yLen);
            float[] b1 = EnsureBuf(ref p1.CachedB, yLen);

            float[] g0 = p0.G;
            float[] g1 = p1.G;
            for (int t = 0; t < batchTokens; t++)
            {
                int off = t * Cols;
                ReadOnlySpan<float> xRow = xSlice.Slice(off, Cols);
                TensorPrimitives.Multiply(xRow, g0, xg0.AsSpan(off, Cols));
                TensorPrimitives.Multiply(xRow, g1, xg1.AsSpan(off, Cols));
            }

            int sumTr = batchTokens * (r0 + r1);
            float[] packedXg = ArrayPool<float>.Shared.Rent(2 * xLen);
            float[] packedA = ArrayPool<float>.Shared.Rent(sumTr);
            float[] packedB = ArrayPool<float>.Shared.Rent(2 * yLen);
            D3D12EncoderBackend.EncoderBuffer? dXgBoth = null;
            D3D12EncoderBackend.EncoderBuffer? dABoth = null;
            D3D12EncoderBackend.EncoderBuffer? dZBoth = null;
            D3D12EncoderBackend.EncoderBuffer? dBBoth = null;
            try
            {
                xg0.AsSpan(0, xLen).CopyTo(packedXg);
                xg1.AsSpan(0, xLen).CopyTo(packedXg.AsSpan(xLen));
                dXgBoth = qatEnc.UploadFloats(packedXg.AsSpan(0, 2 * xLen));
                dABoth = qatEnc.RentBuffer((ulong)sumTr * sizeof(float));

                qatEnc.BeginBatch();
                qatEnc.GemmStridedInBatch(dXgBoth, p0.GpuVb!, dABoth, batchTokens, r0, Cols, offA: 0, offB: 0, offC: 0, transA: false, transB: true, opMode: 0);
                qatEnc.GemmStridedInBatch(dXgBoth, p1.GpuVb!, dABoth, batchTokens, r1, Cols, offA: xLen, offB: 0, offC: batchTokens * r0, transA: false, transB: true, opMode: 0);
                qatEnc.EndBatch(wait: true);
                qatEnc.DownloadFloats(dABoth, packedA.AsSpan(0, sumTr));
                qatEnc.ReturnBuffer(dXgBoth); dXgBoth = null;
                qatEnc.ReturnBuffer(dABoth); dABoth = null;

                packedA.AsSpan(0, batchTokens * r0).CopyTo(a0);
                packedA.AsSpan(batchTokens * r0, batchTokens * r1).CopyTo(a1);

                float[] ell0 = p0.Ell;
                for (int t = 0; t < batchTokens; t++)
                {
                    int off = t * r0;
                    TensorPrimitives.Multiply(a0.AsSpan(off, r0), ell0, z0.AsSpan(off, r0));
                }
                float[] ell1 = p1.Ell;
                for (int t = 0; t < batchTokens; t++)
                {
                    int off = t * r1;
                    TensorPrimitives.Multiply(a1.AsSpan(off, r1), ell1, z1.AsSpan(off, r1));
                }

                z0.AsSpan(0, batchTokens * r0).CopyTo(packedA);
                z1.AsSpan(0, batchTokens * r1).CopyTo(packedA.AsSpan(batchTokens * r0));
                dZBoth = qatEnc.UploadFloats(packedA.AsSpan(0, sumTr));
                dBBoth = qatEnc.RentBuffer((ulong)(2 * yLen) * sizeof(float));

                qatEnc.BeginBatch();
                qatEnc.GemmStridedInBatch(dZBoth, p0.GpuUb!, dBBoth, batchTokens, Rows, r0, offA: 0, offB: 0, offC: 0, transA: false, transB: true, opMode: 0);
                qatEnc.GemmStridedInBatch(dZBoth, p1.GpuUb!, dBBoth, batchTokens, Rows, r1, offA: batchTokens * r0, offB: 0, offC: yLen, transA: false, transB: true, opMode: 0);
                qatEnc.EndBatch(wait: true);
                qatEnc.DownloadFloats(dBBoth, packedB.AsSpan(0, 2 * yLen));

                packedB.AsSpan(0, yLen).CopyTo(b0);
                packedB.AsSpan(yLen, yLen).CopyTo(b1);

                float[] h0 = p0.H;
                float[] h1 = p1.H;
                for (int t = 0; t < batchTokens; t++)
                {
                    int off = t * Rows;
                    Span<float> yRow = ySlice.Slice(off, Rows);
                    TensorPrimitives.MultiplyAdd(b0.AsSpan(off, Rows), h0, yRow, yRow);
                    TensorPrimitives.MultiplyAdd(b1.AsSpan(off, Rows), h1, yRow, yRow);
                }
            }
            finally
            {
                qatEnc.ReturnBuffer(dXgBoth);
                qatEnc.ReturnBuffer(dABoth);
                qatEnc.ReturnBuffer(dZBoth);
                qatEnc.ReturnBuffer(dBBoth);
                ArrayPool<float>.Shared.Return(packedXg);
                ArrayPool<float>.Shared.Return(packedA);
                ArrayPool<float>.Shared.Return(packedB);
            }
        }
        else
        {
        for (int p = 0; p < _paths.Count; p++)
        {
            var path = _paths[p];
            int rank = path.Rank;

            float[] ub = EnsureBuf(ref path.CachedUb, Rows * rank);
            float[] vb = EnsureBuf(ref path.CachedVb, rank * Cols);
            if (!_gpuStepActive)
            {
                BinarizeLatents(path.ULat, ub);
                BinarizeLatents(path.VLat, vb);
            }

            float[] xg = EnsureBuf(ref path.CachedXg, xLen);
            float[] a = EnsureBuf(ref path.CachedA, batchTokens * rank);
            float[] z = EnsureBuf(ref path.CachedZ, batchTokens * rank);
            float[] b = EnsureBuf(ref path.CachedB, yLen);

            // Xg[t, j] = g[j] * X[t, j]
            float[] g = path.G;
            for (int t = 0; t < batchTokens; t++)
            {
                int off = t * Cols;
                TensorPrimitives.Multiply(xSlice.Slice(off, Cols), g, xg.AsSpan(off, Cols));
            }

            // A = Xg * Vb^T  [T x r]
            if (qatEnc != null && path.GpuVb != null)
                GemmCompute.GemmWithCachedGpuB(qatEnc, xg, path.GpuVb, a, batchTokens, rank, Cols, transA: false, transB: true, accumulate: false);
            else
                GemmCompute.Gemm(backend, xg, vb, a, batchTokens, rank, Cols, transA: false, transB: true, accumulate: false);

            // Z[t, k] = ell[k] * A[t, k]
            float[] ell = path.Ell;
            for (int t = 0; t < batchTokens; t++)
            {
                int off = t * rank;
                TensorPrimitives.Multiply(a.AsSpan(off, rank), ell, z.AsSpan(off, rank));
            }

            // B = Z * Ub^T  [T x m]
            if (qatEnc != null && path.GpuUb != null)
                GemmCompute.GemmWithCachedGpuB(qatEnc, z, path.GpuUb, b, batchTokens, Rows, rank, transA: false, transB: true, accumulate: false);
            else
                GemmCompute.Gemm(backend, z, ub, b, batchTokens, Rows, rank, transA: false, transB: true, accumulate: false);

            // Y += h[i] * B[t, i]
            float[] h = path.H;
            for (int t = 0; t < batchTokens; t++)
            {
                int off = t * Rows;
                Span<float> yRow = ySlice.Slice(off, Rows);
                TensorPrimitives.MultiplyAdd(b.AsSpan(off, Rows), h, yRow, yRow);
            }
        }
        }

        if (Bias != null)
        {
            for (int t = 0; t < batchTokens; t++)
            {
                int off = t * Rows;
                Span<float> yRow = ySlice.Slice(off, Rows);
                TensorPrimitives.Add(yRow, Bias, yRow);
            }
        }
    }

    public void Backward(
        ReadOnlySpan<float> dY,
        Span<float> dX,
        bool accumulateDx = false,
        ILittleBitBackend? backend = null)
    {
        if (_cachedX == null || _cachedBatchTokens <= 0)
            throw new InvalidOperationException("Backward called before Forward(..., saveForBackward: true).");

        int T = _cachedBatchTokens;
        int xLen = checked(T * Cols);
        int yLen = checked(T * Rows);
        if (dY.Length < yLen)
            throw new ArgumentException($"dY length ({dY.Length}) < {yLen}.", nameof(dY));
        if (dX.Length < xLen)
            throw new ArgumentException($"dX length ({dX.Length}) < {xLen}.", nameof(dX));

        ReadOnlySpan<float> dYSlice = dY.Slice(0, yLen);
        Span<float> dXSlice = dX.Slice(0, xLen);
        if (!accumulateDx)
            dXSlice.Clear();

        if (Bias != null && GradBias != null)
        {
            for (int t = 0; t < T; t++)
                TensorPrimitives.Add(GradBias, dYSlice.Slice(t * Rows, Rows), GradBias);
        }

        float[] dB = EnsureBuf(ref _scratchDB, yLen);
        float[] dXg = EnsureBuf(ref _scratchDXg, xLen);

        D3D12EncoderBackend? qatEnc = (_gpuStepActive && backend is D3D12LittleBitBackend d3d)
            ? d3d.GetOrCreateQatEncoderBackend()
            : null;

        if (_paths.Count == 2 && qatEnc != null &&
            _paths[0].GpuUb != null && _paths[0].GpuVb != null && _paths[0].GpuDUbGrad != null && _paths[0].GpuDVbGrad != null &&
            _paths[1].GpuUb != null && _paths[1].GpuVb != null && _paths[1].GpuDUbGrad != null && _paths[1].GpuDVbGrad != null)
        {
            var p0 = _paths[0];
            var p1 = _paths[1];
            int r0 = p0.Rank;
            int r1 = p1.Rank;
            int sumTr = T * (r0 + r1);

            float[] packedDB = ArrayPool<float>.Shared.Rent(2 * yLen);
            float[] packedZ = ArrayPool<float>.Shared.Rent(sumTr);
            float[] packedXg = ArrayPool<float>.Shared.Rent(2 * xLen);
            D3D12EncoderBackend.EncoderBuffer? dBufDB = null;
            D3D12EncoderBackend.EncoderBuffer? dBufZ = null;
            D3D12EncoderBackend.EncoderBuffer? dBufDZ = null;
            D3D12EncoderBackend.EncoderBuffer? dBufDA = null;
            D3D12EncoderBackend.EncoderBuffer? dBufXg = null;
            D3D12EncoderBackend.EncoderBuffer? dBufDXg = null;
            try
            {
                float[] b0 = p0.CachedB!;
                float[] b1 = p1.CachedB!;
                float[] h0 = p0.H;
                float[] h1 = p1.H;
                for (int t = 0; t < T; t++)
                {
                    int off = t * Rows;
                    ReadOnlySpan<float> dyRow = dYSlice.Slice(off, Rows);
                    TensorPrimitives.MultiplyAdd(dyRow, b0.AsSpan(off, Rows), p0.GradH, p0.GradH);
                    TensorPrimitives.Multiply(dyRow, h0, packedDB.AsSpan(off, Rows));
                    TensorPrimitives.MultiplyAdd(dyRow, b1.AsSpan(off, Rows), p1.GradH, p1.GradH);
                    TensorPrimitives.Multiply(dyRow, h1, packedDB.AsSpan(yLen + off, Rows));
                }

                p0.CachedZ!.AsSpan(0, T * r0).CopyTo(packedZ);
                p1.CachedZ!.AsSpan(0, T * r1).CopyTo(packedZ.AsSpan(T * r0));

                dBufDB = qatEnc.UploadFloats(packedDB.AsSpan(0, 2 * yLen));
                dBufZ = qatEnc.UploadFloats(packedZ.AsSpan(0, sumTr));
                dBufDZ = qatEnc.RentBuffer((ulong)sumTr * sizeof(float));

                int uOp0 = p0.GpuGradAccumulated ? 2 : 0;
                int uOp1 = p1.GpuGradAccumulated ? 2 : 0;

                qatEnc.BeginBatch();
                qatEnc.GemmStridedInBatch(dBufDB, dBufZ, p0.GpuDUbGrad!, Rows, r0, T, offA: 0, offB: 0, offC: 0, transA: true, transB: false, opMode: uOp0);
                qatEnc.GemmStridedInBatch(dBufDB, p0.GpuUb!, dBufDZ, T, r0, Rows, offA: 0, offB: 0, offC: 0, transA: false, transB: false, opMode: 0);
                qatEnc.GemmStridedInBatch(dBufDB, dBufZ, p1.GpuDUbGrad!, Rows, r1, T, offA: yLen, offB: T * r0, offC: 0, transA: true, transB: false, opMode: uOp1);
                qatEnc.GemmStridedInBatch(dBufDB, p1.GpuUb!, dBufDZ, T, r1, Rows, offA: yLen, offB: 0, offC: T * r0, transA: false, transB: false, opMode: 0);
                qatEnc.EndBatch(wait: true);
                qatEnc.DownloadFloats(dBufDZ, packedZ.AsSpan(0, sumTr));

                qatEnc.ReturnBuffer(dBufDB); dBufDB = null;
                qatEnc.ReturnBuffer(dBufZ); dBufZ = null;
                qatEnc.ReturnBuffer(dBufDZ); dBufDZ = null;

                float[] a0 = p0.CachedA!;
                float[] ell0 = p0.Ell;
                for (int t = 0; t < T; t++)
                {
                    int off = t * r0;
                    ReadOnlySpan<float> dzRow = packedZ.AsSpan(off, r0);
                    TensorPrimitives.MultiplyAdd(dzRow, a0.AsSpan(off, r0), p0.GradEll, p0.GradEll);
                    TensorPrimitives.Multiply(dzRow, ell0, packedZ.AsSpan(off, r0));
                }

                float[] a1 = p1.CachedA!;
                float[] ell1 = p1.Ell;
                for (int t = 0; t < T; t++)
                {
                    int off = t * r1;
                    ReadOnlySpan<float> dzRow = packedZ.AsSpan(T * r0 + off, r1);
                    TensorPrimitives.MultiplyAdd(dzRow, a1.AsSpan(off, r1), p1.GradEll, p1.GradEll);
                    TensorPrimitives.Multiply(dzRow, ell1, packedZ.AsSpan(T * r0 + off, r1));
                }

                p0.CachedXg!.AsSpan(0, xLen).CopyTo(packedXg);
                p1.CachedXg!.AsSpan(0, xLen).CopyTo(packedXg.AsSpan(xLen));

                dBufDA = qatEnc.UploadFloats(packedZ.AsSpan(0, sumTr));
                dBufXg = qatEnc.UploadFloats(packedXg.AsSpan(0, 2 * xLen));
                dBufDXg = qatEnc.RentBuffer((ulong)(2 * xLen) * sizeof(float));

                qatEnc.BeginBatch();
                qatEnc.GemmStridedInBatch(dBufDA, dBufXg, p0.GpuDVbGrad!, r0, Cols, T, offA: 0, offB: 0, offC: 0, transA: true, transB: false, opMode: uOp0);
                qatEnc.GemmStridedInBatch(dBufDA, p0.GpuVb!, dBufDXg, T, Cols, r0, offA: 0, offB: 0, offC: 0, transA: false, transB: false, opMode: 0);
                qatEnc.GemmStridedInBatch(dBufDA, dBufXg, p1.GpuDVbGrad!, r1, Cols, T, offA: T * r0, offB: xLen, offC: 0, transA: true, transB: false, opMode: uOp1);
                qatEnc.GemmStridedInBatch(dBufDA, p1.GpuVb!, dBufDXg, T, Cols, r1, offA: T * r0, offB: 0, offC: xLen, transA: false, transB: false, opMode: 0);
                qatEnc.EndBatch(wait: true);
                qatEnc.DownloadFloats(dBufDXg, packedXg.AsSpan(0, 2 * xLen));

                float[] g0 = p0.G;
                float[] g1 = p1.G;
                for (int t = 0; t < T; t++)
                {
                    int off = t * Cols;
                    ReadOnlySpan<float> xRow = _cachedX.AsSpan(off, Cols);
                    ReadOnlySpan<float> dxg0 = packedXg.AsSpan(off, Cols);
                    ReadOnlySpan<float> dxg1 = packedXg.AsSpan(xLen + off, Cols);
                    TensorPrimitives.MultiplyAdd(dxg0, xRow, p0.GradG, p0.GradG);
                    TensorPrimitives.MultiplyAdd(dxg1, xRow, p1.GradG, p1.GradG);
                    Span<float> dxRow = dXSlice.Slice(off, Cols);
                    TensorPrimitives.MultiplyAdd(dxg0, g0, dxRow, dxRow);
                    TensorPrimitives.MultiplyAdd(dxg1, g1, dxRow, dxRow);
                }

                p0.GpuGradAccumulated = true;
                p1.GpuGradAccumulated = true;
            }
            finally
            {
                qatEnc.ReturnBuffer(dBufDB);
                qatEnc.ReturnBuffer(dBufZ);
                qatEnc.ReturnBuffer(dBufDZ);
                qatEnc.ReturnBuffer(dBufDA);
                qatEnc.ReturnBuffer(dBufXg);
                qatEnc.ReturnBuffer(dBufDXg);
                ArrayPool<float>.Shared.Return(packedDB);
                ArrayPool<float>.Shared.Return(packedZ);
                ArrayPool<float>.Shared.Return(packedXg);
            }
        }
        else
        {
        for (int p = 0; p < _paths.Count; p++)
        {
            var path = _paths[p];
            int rank = path.Rank;

            float[] ub = path.CachedUb!;
            float[] vb = path.CachedVb!;
            float[] xg = path.CachedXg!;
            float[] a = path.CachedA!;
            float[] z = path.CachedZ!;
            float[] b = path.CachedB!;

            float[] h = path.H;
            float[] g = path.G;
            float[] ell = path.Ell;

            // dH[i] += sum_t dY[t, i] * B[t, i], dB[t, i] = dY[t, i] * h[i]
            for (int t = 0; t < T; t++)
            {
                int off = t * Rows;
                ReadOnlySpan<float> dyRow = dYSlice.Slice(off, Rows);
                TensorPrimitives.MultiplyAdd(dyRow, b.AsSpan(off, Rows), path.GradH, path.GradH);
                TensorPrimitives.Multiply(dyRow, h, dB.AsSpan(off, Rows));
            }

            float[] dZ = EnsureBuf(ref _scratchDZ, T * rank);
            float[] dA = EnsureBuf(ref _scratchDA, T * rank);

            if (qatEnc != null && path.GpuUb != null && path.GpuVb != null && path.GpuDUbGrad != null && path.GpuDVbGrad != null)
            {
                int uOp = path.GpuGradAccumulated ? 2 : 0;

                var dBufDB = qatEnc.UploadFloats(dB.AsSpan(0, yLen));
                var dBufZ = qatEnc.UploadFloats(z.AsSpan(0, T * rank));
                var dBufDZ = qatEnc.RentBuffer((ulong)(T * rank) * sizeof(float));
                try
                {
                    qatEnc.BeginBatch();
                    qatEnc.GemmStridedInBatch(dBufDB, dBufZ, path.GpuDUbGrad, Rows, rank, T, transA: true, transB: false, opMode: uOp);
                    qatEnc.GemmStridedInBatch(dBufDB, path.GpuUb, dBufDZ, T, rank, Rows, transA: false, transB: false, opMode: 0);
                    qatEnc.EndBatch(wait: true);
                    qatEnc.DownloadFloats(dBufDZ, dZ.AsSpan(0, T * rank));
                }
                finally
                {
                    qatEnc.ReturnBuffer(dBufDB);
                    qatEnc.ReturnBuffer(dBufZ);
                    qatEnc.ReturnBuffer(dBufDZ);
                }

                // dEll[k] += sum_t dZ[t, k] * A[t, k], dA[t, k] = dZ[t, k] * ell[k]
                for (int t = 0; t < T; t++)
                {
                    int off = t * rank;
                    ReadOnlySpan<float> dzRow = dZ.AsSpan(off, rank);
                    TensorPrimitives.MultiplyAdd(dzRow, a.AsSpan(off, rank), path.GradEll, path.GradEll);
                    TensorPrimitives.Multiply(dzRow, ell, dA.AsSpan(off, rank));
                }

                var dBufDA = qatEnc.UploadFloats(dA.AsSpan(0, T * rank));
                var dBufXg = qatEnc.UploadFloats(xg.AsSpan(0, xLen));
                var dBufDXg = qatEnc.RentBuffer((ulong)xLen * sizeof(float));
                try
                {
                    qatEnc.BeginBatch();
                    qatEnc.GemmStridedInBatch(dBufDA, dBufXg, path.GpuDVbGrad, rank, Cols, T, transA: true, transB: false, opMode: uOp);
                    qatEnc.GemmStridedInBatch(dBufDA, path.GpuVb, dBufDXg, T, Cols, rank, transA: false, transB: false, opMode: 0);
                    qatEnc.EndBatch(wait: true);
                    qatEnc.DownloadFloats(dBufDXg, dXg.AsSpan(0, xLen));
                }
                finally
                {
                    qatEnc.ReturnBuffer(dBufDA);
                    qatEnc.ReturnBuffer(dBufXg);
                    qatEnc.ReturnBuffer(dBufDXg);
                }

                path.GpuGradAccumulated = true;
            }
            else
            {
                // dUb = dB^T * Z  [Rows x rank]
                float[] dUb = EnsureBuf(ref _scratchDUb, Rows * rank);
                GemmCompute.Gemm(backend, dB, z, dUb, Rows, rank, T, transA: true, transB: false, accumulate: false);
                AccumulateSteGrad(path.ULat, ub, dUb, path.GradULat);

                // dZ = dB * Ub  [T x rank]
                GemmCompute.Gemm(backend, dB, ub, dZ, T, rank, Rows, transA: false, transB: false, accumulate: false);

                // dEll[k] += sum_t dZ[t, k] * A[t, k], dA[t, k] = dZ[t, k] * ell[k]
                for (int t = 0; t < T; t++)
                {
                    int off = t * rank;
                    ReadOnlySpan<float> dzRow = dZ.AsSpan(off, rank);
                    TensorPrimitives.MultiplyAdd(dzRow, a.AsSpan(off, rank), path.GradEll, path.GradEll);
                    TensorPrimitives.Multiply(dzRow, ell, dA.AsSpan(off, rank));
                }

                // dVb = dA^T * Xg  [rank x Cols]
                float[] dVb = EnsureBuf(ref _scratchDVb, rank * Cols);
                GemmCompute.Gemm(backend, dA, xg, dVb, rank, Cols, T, transA: true, transB: false, accumulate: false);
                AccumulateSteGrad(path.VLat, vb, dVb, path.GradVLat);

                // dXg = dA * Vb  [T x Cols]
                GemmCompute.Gemm(backend, dA, vb, dXg, T, Cols, rank, transA: false, transB: false, accumulate: false);
            }

            // dG[j] += sum_t dXg[t, j] * X[t, j], dX[t, j] += dXg[t, j] * g[j]
            for (int t = 0; t < T; t++)
            {
                int off = t * Cols;
                ReadOnlySpan<float> dxgRow = dXg.AsSpan(off, Cols);
                TensorPrimitives.MultiplyAdd(dxgRow, _cachedX.AsSpan(off, Cols), path.GradG, path.GradG);
                Span<float> dxRow = dXSlice.Slice(off, Cols);
                TensorPrimitives.MultiplyAdd(dxgRow, g, dxRow, dxRow);
            }
        }
        }
    }

    public LittleBit2Tensor ToLittleBit2Tensor()
    {
        LittleBit2Path primary = ExportPath(_paths[0]);
        LittleBit2Path? residual = _paths.Count > 1 ? ExportPath(_paths[1]) : null;
        return new LittleBit2Tensor(Rows, Cols, primary, residual);
    }

    public (ulong[] UBits, ulong[] VBits, float[] H, float[] G, float[] Ell) ExportRawPath(int pathIndex)
    {
        var path = _paths[pathIndex];
        ulong[] uBits = PackSigns(path.ULat, path.Rows, path.Rank);
        ulong[] vBits = PackSigns(path.VLat, path.Rank, path.Cols);
        return (uBits, vBits, (float[])path.H.Clone(), (float[])path.G.Clone(), (float[])path.Ell.Clone());
    }

    private LittleBit2Path ExportPath(LatentPath path)
    {
        ulong[] uBits = PackSigns(path.ULat, path.Rows, path.Rank);
        ulong[] vBits = PackSigns(path.VLat, path.Rank, path.Cols);

        Half[] rowScales = new Half[path.Rows];
        Half[] colScales = new Half[path.Cols];
        Half[] latScales = new Half[path.Rank];

        double maxH = MaxAbs(path.H);
        double maxG = MaxAbs(path.G);
        double maxL = MaxAbs(path.Ell);

        if (maxH > 1e-30 && maxG > 1e-30 && maxL > 1e-30)
        {
            double logC = (Math.Log(maxH) + Math.Log(maxG) + Math.Log(maxL)) / 3.0;
            double c = Math.Exp(logC);
            double alpha = c / maxH;
            double beta = c / maxG;
            double gamma = 1.0 / (alpha * beta);

            ConvertToHalfClamped(path.H, alpha, rowScales);
            ConvertToHalfClamped(path.G, beta, colScales);
            ConvertToHalfClamped(path.Ell, gamma, latScales);
        }

        return new LittleBit2Path(path.Rows, path.Cols, path.Rank, uBits, vBits, rowScales, colScales, latScales);
    }

    private unsafe void BinarizeLatents(float[] latents, float[] dst)
    {
        int len = latents.Length;
        if (UseSoftSignForGradCheck)
        {
            float invTemp = 1.0f / Math.Max(SoftSignTemp, 1e-4f);
            if (len >= 65_536)
            {
                Parallel.ForEach(Partitioner.Create(0, len), range =>
                {
                    for (int i = range.Item1; i < range.Item2; i++)
                        dst[i] = MathF.Tanh(latents[i] * invTemp);
                });
            }
            else
            {
                for (int i = 0; i < len; i++)
                    dst[i] = MathF.Tanh(latents[i] * invTemp);
            }
            return;
        }

        if (len >= 65_536)
        {
            Parallel.ForEach(Partitioner.Create(0, len), range =>
            {
                BinarizeSignRange(latents, dst, range.Item1, range.Item2);
            });
        }
        else
        {
            BinarizeSignRange(latents, dst, 0, len);
        }
    }

    private static unsafe void BinarizeSignRange(float[] latents, float[] dst, int start, int end)
    {
        int i = start;
        if (Vector.IsHardwareAccelerated && (end - start) >= Vector<float>.Count)
        {
            var vZero = Vector<float>.Zero;
            var vPos = new Vector<float>(1.0f);
            var vNeg = new Vector<float>(-1.0f);
            fixed (float* pL = latents, pD = dst)
            {
                int vecSize = Vector<float>.Count;
                int limit = end - vecSize;
                for (; i <= limit; i += vecSize)
                {
                    var v = Vector.Load(pL + i);
                    var mask = Vector.GreaterThanOrEqual(v, vZero);
                    Vector.Store(Vector.ConditionalSelect(mask, vPos, vNeg), pD + i);
                }
            }
        }
        for (; i < end; i++)
            dst[i] = latents[i] >= 0.0f ? 1.0f : -1.0f;
    }

    private unsafe void AccumulateSteGrad(float[] latents, float[] binVals, float[] gradBin, float[] gradLat)
    {
        int len = latents.Length;
        if (UseSoftSignForGradCheck || SteMode == SteMode.TanhApprox)
        {
            float invTemp = 1.0f / Math.Max(SoftSignTemp, 1e-4f);
            bool useBin = UseSoftSignForGradCheck;
            if (len >= 65_536)
            {
                Parallel.ForEach(Partitioner.Create(0, len), range =>
                {
                    for (int i = range.Item1; i < range.Item2; i++)
                    {
                        float s = useBin ? binVals[i] : MathF.Tanh(latents[i] * invTemp);
                        gradLat[i] += gradBin[i] * (1.0f - s * s) * invTemp;
                    }
                });
            }
            else
            {
                for (int i = 0; i < len; i++)
                {
                    float s = useBin ? binVals[i] : MathF.Tanh(latents[i] * invTemp);
                    gradLat[i] += gradBin[i] * (1.0f - s * s) * invTemp;
                }
            }
            return;
        }

        if (SteMode == SteMode.Unbounded)
        {
            if (len >= 65_536)
            {
                Parallel.ForEach(Partitioner.Create(0, len), range =>
                {
                    TensorPrimitives.Add(
                        gradLat.AsSpan(range.Item1, range.Item2 - range.Item1),
                        gradBin.AsSpan(range.Item1, range.Item2 - range.Item1),
                        gradLat.AsSpan(range.Item1, range.Item2 - range.Item1));
                });
            }
            else
            {
                TensorPrimitives.Add(gradLat, gradBin, gradLat);
            }
            return;
        }

        float clip = SteClipThreshold;
        if (len >= 65_536)
        {
            Parallel.ForEach(Partitioner.Create(0, len), range =>
            {
                AccumulateHardTanhRange(latents, gradBin, gradLat, clip, range.Item1, range.Item2);
            });
        }
        else
        {
            AccumulateHardTanhRange(latents, gradBin, gradLat, clip, 0, len);
        }
    }

    private static unsafe void AccumulateHardTanhRange(float[] latents, float[] gradBin, float[] gradLat, float clip, int start, int end)
    {
        int i = start;
        if (Vector.IsHardwareAccelerated && (end - start) >= Vector<float>.Count)
        {
            var vClip = new Vector<float>(clip);
            var vZero = Vector<float>.Zero;
            fixed (float* pL = latents, pGB = gradBin, pGL = gradLat)
            {
                int vecSize = Vector<float>.Count;
                int limit = end - vecSize;
                for (; i <= limit; i += vecSize)
                {
                    var lat = Vector.Load(pL + i);
                    var mask = Vector.LessThanOrEqual(Vector.Abs(lat), vClip);
                    var gb = Vector.Load(pGB + i);
                    var gl = Vector.Load(pGL + i);
                    Vector.Store(gl + Vector.ConditionalSelect(mask, gb, vZero), pGL + i);
                }
            }
        }
        for (; i < end; i++)
        {
            if (MathF.Abs(latents[i]) <= clip)
                gradLat[i] += gradBin[i];
        }
    }

    private static LatentPath UnpackPath(LittleBit2Path path, float initScale)
    {
        int rows = path.Rows;
        int cols = path.Cols;
        int rank = path.Rank;

        float[] uLat = new float[rows * rank];
        int uStride = path.UStrideWords;
        for (int r = 0; r < rows; r++)
        {
            int srcOff = r * uStride;
            int dstOff = r * rank;
            for (int k = 0; k < rank; k++)
            {
                bool bit = ((path.UBits[srcOff + (k >> 6)] >> (k & 63)) & 1UL) != 0;
                uLat[dstOff + k] = bit ? initScale : -initScale;
            }
        }

        float[] vLat = new float[rank * cols];
        int vStride = path.VStrideWords;
        for (int k = 0; k < rank; k++)
        {
            int srcOff = k * vStride;
            int dstOff = k * cols;
            for (int c = 0; c < cols; c++)
            {
                bool bit = ((path.VBits[srcOff + (c >> 6)] >> (c & 63)) & 1UL) != 0;
                vLat[dstOff + c] = bit ? initScale : -initScale;
            }
        }

        float[] h = new float[rows];
        for (int i = 0; i < rows; i++) h[i] = (float)path.RowScales[i];

        float[] g = new float[cols];
        for (int j = 0; j < cols; j++) g[j] = (float)path.ColScales[j];

        float[] ell = new float[rank];
        for (int k = 0; k < rank; k++) ell[k] = (float)path.LatentScales[k];

        return new LatentPath(rows, cols, rank, uLat, vLat, h, g, ell);
    }

    private static ulong[] PackSigns(float[] latents, int rows, int width)
    {
        int stride = (width + 63) >> 6;
        ulong[] packed = new ulong[rows * stride];
        for (int r = 0; r < rows; r++)
        {
            int srcOff = r * width;
            int dstOff = r * stride;
            for (int c = 0; c < width; c++)
            {
                if (latents[srcOff + c] >= 0.0f)
                    packed[dstOff + (c >> 6)] |= 1UL << (c & 63);
            }
        }
        return packed;
    }

    private static float[] EnsureBuf(ref float[]? buf, int len)
    {
        if (buf == null || buf.Length != len)
            buf = new float[len];
        return buf;
    }

    private static double MaxAbs(float[] arr)
    {
        double m = 0.0;
        for (int i = 0; i < arr.Length; i++)
        {
            double a = Math.Abs(arr[i]);
            if (a > m) m = a;
        }
        return m;
    }

    private static void ConvertToHalfClamped(float[] src, double mult, Half[] dst)
    {
        const double maxHalf = 65504.0;
        for (int i = 0; i < src.Length; i++)
            dst[i] = (Half)Math.Clamp(src[i] * mult, -maxHalf, maxHalf);
    }
}
