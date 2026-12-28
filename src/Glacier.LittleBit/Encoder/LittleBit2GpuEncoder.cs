namespace Glacier.LittleBit.Encoder;

using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using Glacier.LittleBit.Gpu;
using Glacier.Quant.Kernels;

/// <summary>
/// GPU-accelerated LittleBit-2 encoder performing:
/// 1) Optional activation/channel importance weighting,
/// 2) GPU-accelerated Randomized Truncated SVD,
/// 3) GPU-accelerated Joint-ITQ latent geometry alignment,
/// 4) Dual-SVID rank-1 magnitude extraction + bit packing,
/// 5) Monotonic alternating binary + scale ADMM refinement, and
/// 6) Residual compensation path + zero-overhead inverse column scale folding.
/// </summary>
public sealed class LittleBit2GpuEncoder : IDisposable
{
    private readonly ILittleBitBackend? _backend;
    private D3D12EncoderBackend? _encoderBackend;
    private bool _disposed;

    public LittleBit2GpuEncoder(ILittleBitBackend? backend = null)
    {
        _backend = backend;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _encoderBackend?.Dispose();
        _encoderBackend = null;
    }

    public (LittleBit2Tensor Tensor, LayerEncodeReport Report) EncodeMatrix(
        string tensorName,
        ReadOnlySpan<float> weightsRowMajor,
        int rows,
        int cols,
        EncoderOptions options,
        float[]? columnScales = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentException.ThrowIfNullOrEmpty(tensorName);
        ArgumentNullException.ThrowIfNull(options);
        if (rows <= 0)
            throw new ArgumentOutOfRangeException(nameof(rows), rows, "Rows must be > 0.");
        if (cols <= 0)
            throw new ArgumentOutOfRangeException(nameof(cols), cols, "Cols must be > 0.");
        if (!double.IsFinite(options.TargetBpw) || options.TargetBpw <= 0.0 || options.TargetBpw > 8.0)
            throw new ArgumentOutOfRangeException(nameof(options), "TargetBpw must be a finite value in (0, 8.0].");
        if (options.ExplicitRank is int explicitRank && explicitRank < 1)
            throw new ArgumentOutOfRangeException(nameof(options), explicitRank, "ExplicitRank must be >= 1.");
        if (options.AdmmIterations < 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.AdmmIterations, "AdmmIterations must be >= 0.");
        if (options.JointItqIterations < 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.JointItqIterations, "JointItqIterations must be >= 0.");
        if (!float.IsFinite(options.CalibrationAlpha) || options.CalibrationAlpha < 0.0f)
            throw new ArgumentOutOfRangeException(nameof(options), "CalibrationAlpha must be a finite value >= 0.");
        long expected = (long)rows * cols;
        if (weightsRowMajor.Length != expected)
            throw new ArgumentException($"Weights length ({weightsRowMajor.Length}) does not match {rows}x{cols}.", nameof(weightsRowMajor));
        for (int i = 0; i < weightsRowMajor.Length; i++)
        {
            if (!float.IsFinite(weightsRowMajor[i]))
                throw new ArgumentException($"Input 'weightsRowMajor' contains non-finite value ({weightsRowMajor[i]}) at index {i}.", nameof(weightsRowMajor));
        }
        if (columnScales != null)
        {
            if (columnScales.Length != cols)
                throw new ArgumentException($"Column scales length ({columnScales.Length}) must equal cols ({cols}).", nameof(columnScales));
            for (int j = 0; j < cols; j++)
            {
                if (!float.IsFinite(columnScales[j]) || columnScales[j] <= 0.0f)
                    throw new ArgumentException($"Input 'columnScales' must contain finite positive values (invalid value at index {j}).", nameof(columnScales));
            }
        }

        var sw = Stopwatch.StartNew();

        int primaryRank = options.ExplicitRank ?? LittleBit2Quantizer.ComputeRankForBpw(rows, cols, options.TargetBpw, options.UseResidualCompensation);
        primaryRank = Math.Clamp(primaryRank, 1, Math.Min(rows, cols));

        bool canUseGpu = _backend != null && options.UseGpu && Math.Min(rows, cols) > 128 && (primaryRank + options.SvdOversampling) < Math.Min(rows, cols);

        LittleBit2Tensor encoded;
        double relErr;
        if (!canUseGpu)
        {
            encoded = EncodeCpuPath(weightsRowMajor, rows, cols, primaryRank, options, columnScales);
            relErr = ComputeRelativeFrobeniusError(weightsRowMajor, encoded, rows, cols);
        }
        else if (_backend is D3D12LittleBitBackend d3d)
        {
            _encoderBackend ??= new D3D12EncoderBackend(d3d.ComputeDevice);
            (encoded, relErr) = EncodeGpuPathD3D12(_encoderBackend, weightsRowMajor, rows, cols, primaryRank, options, columnScales);
        }
        else
        {
            encoded = EncodeGpuPath(_backend!, weightsRowMajor, rows, cols, primaryRank, options, columnScales);
            relErr = ComputeRelativeFrobeniusError(weightsRowMajor, encoded, rows, cols);
        }

        sw.Stop();

        var report = new LayerEncodeReport(
            tensorName,
            rows,
            cols,
            encoded.Primary.Rank,
            encoded.Residual?.Rank ?? 0,
            encoded.EffectiveBitsPerWeight,
            relErr,
            sw.Elapsed.TotalMilliseconds);

        return (encoded, report);
    }

    private static LittleBit2Tensor EncodeCpuPath(
        ReadOnlySpan<float> weights,
        int rows,
        int cols,
        int rank,
        EncoderOptions options,
        float[]? columnScales)
    {
        float[] scaled = new float[weights.Length];
        if (columnScales != null)
        {
            weights.CopyTo(scaled);
            Parallel.For(0, rows, i =>
            {
                Span<float> rowSpan = scaled.AsSpan(i * cols, cols);
                TensorPrimitives.Multiply(rowSpan, columnScales, rowSpan);
            });
        }
        else
        {
            weights.CopyTo(scaled);
        }

        if (Math.Min(rows, cols) <= 128)
        {
            var ltbOpts = new LittleBit2Options
            {
                Rank = rank,
                ResidualRank = rank,
                UseResidualCompensation = options.UseResidualCompensation,
                RotationMode = options.RotationMode,
                JointItqIterations = options.JointItqIterations,
                SvdOversampling = options.SvdOversampling,
                PowerIterations = options.PowerIterations,
                Rank1SvdIterations = options.Rank1SvdIterations,
                Seed = options.Seed,
                UseParallel = true
            };

            var tensor = LittleBit2Quantizer.Quantize(scaled, rows, cols, ltbOpts);
            if (options.AdmmIterations > 0)
            {
                var primaryRefined = RefinePathAdmm(null, scaled, null, rows, cols, tensor.Primary, options.AdmmIterations);
                LittleBit2Path? resRefined = null;
                if (tensor.Residual is { } resPath)
                {
                    float[] wPri = new float[scaled.Length];
                    LittleBit2Quantizer.Dequantize(new LittleBit2Tensor(rows, cols, primaryRefined), wPri);
                    for (int i = 0; i < scaled.Length; i++)
                        wPri[i] = scaled[i] - wPri[i];
                    resRefined = RefinePathAdmm(null, wPri, null, rows, cols, resPath, options.AdmmIterations);
                }
                tensor = new LittleBit2Tensor(rows, cols, primaryRefined, resRefined);
            }
            return ApplyInverseColumnScales(tensor, columnScales);
        }

        LittleBit2Path primary = EncodeSinglePathCpu(scaled, rows, cols, rank, options.Seed, options);

        LittleBit2Path? residual = null;
        if (options.UseResidualCompensation)
        {
            float[] wRes = new float[scaled.Length];
            LittleBit2Quantizer.Dequantize(new LittleBit2Tensor(rows, cols, primary), wRes);
            Parallel.For(0, rows, i =>
            {
                int off = i * cols;
                Span<float> resSpan = wRes.AsSpan(off, cols);
                TensorPrimitives.Subtract(scaled.AsSpan(off, cols), resSpan, resSpan);
            });
            residual = EncodeSinglePathCpu(wRes, rows, cols, rank, unchecked(options.Seed + 1), options);
        }

        return ApplyInverseColumnScales(new LittleBit2Tensor(rows, cols, primary, residual), columnScales);
    }

    private static LittleBit2Path EncodeSinglePathCpu(
        float[] wHost,
        int rows,
        int cols,
        int rank,
        int seed,
        EncoderOptions options)
    {
        double wNormSq = ComputeSumOfSquaresParallel(wHost, rows, cols);
        if (Math.Sqrt(wNormSq) <= 1e-12)
        {
            int uStride = (rank + 63) >> 6;
            int vStride = (cols + 63) >> 6;
            ulong[] zeroUBits = new ulong[checked(rows * uStride)];
            ulong[] zeroVBits = new ulong[checked(rank * vStride)];
            Array.Fill(zeroUBits, ulong.MaxValue);
            Array.Fill(zeroVBits, ulong.MaxValue);
            return new LittleBit2Path(rows, cols, rank, zeroUBits, zeroVBits, new Half[rows], new Half[cols], new Half[rank]);
        }

        CpuTruncatedSvd(wHost, rows, cols, rank, options.SvdOversampling, options.PowerIterations, seed, out float[] aFloat, out float[] bFloat);

        float[] aRot;
        float[] bRot;
        switch (options.RotationMode)
        {
            case LittleBit2RotationMode.None:
                aRot = aFloat;
                bRot = bFloat;
                break;

            case LittleBit2RotationMode.RandomOrthogonal:
            {
                double[] rDbl = SvdMath.CreateRandomOrthogonal(rank, seed);
                float[] rFloat = ToFloatArray(rDbl);
                aRot = new float[aFloat.Length];
                bRot = new float[bFloat.Length];
                SvdMath.ParallelSimdGemmNN(aFloat, rows, rank, rFloat, rank, aRot);
                SvdMath.ParallelSimdGemmTN(rFloat, rank, rank, bFloat, cols, bRot);
                break;
            }

            case LittleBit2RotationMode.JointItq:
                CpuJointItq(aFloat, bFloat, rows, cols, rank, options.JointItqIterations, seed, out aRot, out bRot);
                break;

            default:
                throw new ArgumentOutOfRangeException(nameof(options.RotationMode), options.RotationMode, "Unsupported rotation mode.");
        }

        var initialPath = BuildDualSvidPath(aRot, bRot, rows, cols, rank, options.Rank1SvdIterations);
        if (options.AdmmIterations > 0)
            return RefinePathAdmm(null, wHost, null, rows, cols, initialPath, options.AdmmIterations);

        return initialPath;
    }

    private static void CpuTruncatedSvd(
        float[] wHost,
        int m,
        int n,
        int rank,
        int oversampling,
        int powerIterations,
        int seed,
        out float[] aRowMajor,
        out float[] bRowMajor)
    {
        int dMin = Math.Min(m, n);
        int r = Math.Clamp(rank, 1, dMin);
        int k = Math.Min(dMin, checked(r + oversampling));

        if (dMin <= 128 || k >= dMin)
        {
            if (m >= n)
            {
                double[] wD = ToDoubleArray(wHost);
                SvdMath.ExactSvdSquareOrTall(wD, m, n, out double[] u, out double[] sigma, out double[] v);
                BuildSymmetricFactorsFromExact(u, n, sigma, v, n, m, n, r, out aRowMajor, out bRowMajor);
            }
            else
            {
                double[] wT = new double[checked(m * n)];
                for (int i = 0; i < m; i++)
                {
                    int rOff = i * n;
                    for (int j = 0; j < n; j++)
                        wT[j * m + i] = wHost[rOff + j];
                }
                SvdMath.ExactSvdSquareOrTall(wT, n, m, out double[] v, out double[] sigma, out double[] u);
                BuildSymmetricFactorsFromExact(u, m, sigma, v, m, m, n, r, out aRowMajor, out bRowMajor);
            }
            return;
        }

        if (m >= n)
        {
            float[] omega = new float[checked(n * k)];
            SvdMath.FillStandardNormal(omega, seed);

            float[] q = new float[checked(m * k)];
            SvdMath.ParallelSimdGemmNN(wHost, m, n, omega, k, q);
            SvdMath.OrthonormalizeRowMajorColumnsInPlace(q, m, k);

            if (powerIterations > 0)
            {
                float[] z = new float[checked(n * k)];
                for (int iter = 0; iter < powerIterations; iter++)
                {
                    SvdMath.ParallelSimdGemmTN(wHost, m, n, q, k, z);
                    SvdMath.OrthonormalizeRowMajorColumnsInPlace(z, n, k);
                    SvdMath.ParallelSimdGemmNN(wHost, m, n, z, k, q);
                    SvdMath.OrthonormalizeRowMajorColumnsInPlace(q, m, k);
                }
            }

            float[] bProjT = new float[checked(n * k)];
            SvdMath.ParallelSimdGemmTN(wHost, m, n, q, k, bProjT);
            SvdMath.ThinQrRowMajor(bProjT, n, k, out double[] qb, out double[] rb);
            double[] rbT = TransposeDouble(rb, k, k);
            SvdMath.ExactSvdSquareOrTall(rbT, k, k, out double[] uHat, out double[] sigma, out double[] vHat);

            BuildSymmetricFactorsFromProjected(q, m, k, uHat, k, sigma, qb, n, k, vHat, k, r, out aRowMajor, out bRowMajor);
        }
        else
        {
            float[] omega = new float[checked(m * k)];
            SvdMath.FillStandardNormal(omega, seed);

            float[] q = new float[checked(n * k)];
            SvdMath.ParallelSimdGemmTN(wHost, m, n, omega, k, q);
            SvdMath.OrthonormalizeRowMajorColumnsInPlace(q, n, k);

            if (powerIterations > 0)
            {
                float[] z = new float[checked(m * k)];
                for (int iter = 0; iter < powerIterations; iter++)
                {
                    SvdMath.ParallelSimdGemmNN(wHost, m, n, q, k, z);
                    SvdMath.OrthonormalizeRowMajorColumnsInPlace(z, m, k);
                    SvdMath.ParallelSimdGemmTN(wHost, m, n, z, k, q);
                    SvdMath.OrthonormalizeRowMajorColumnsInPlace(q, n, k);
                }
            }

            float[] bProj = new float[checked(m * k)];
            SvdMath.ParallelSimdGemmNN(wHost, m, n, q, k, bProj);
            SvdMath.ThinQrRowMajor(bProj, m, k, out double[] qb, out double[] rb);
            SvdMath.ExactSvdSquareOrTall(rb, k, k, out double[] uHat, out double[] sigma, out double[] vHat);

            BuildSymmetricFactorsFromProjected(qb, m, k, uHat, k, sigma, q, n, k, vHat, k, r, out aRowMajor, out bRowMajor);
        }
    }

    private static void BuildSymmetricFactorsFromExact(
        double[] u, int uCols,
        double[] sigma,
        double[] v, int vCols,
        int m, int n, int r,
        out float[] aRowMajor,
        out float[] bRowMajor)
    {
        aRowMajor = new float[checked(m * r)];
        bRowMajor = new float[checked(r * n)];
        double[] sqrtS = new double[r];
        for (int c = 0; c < r; c++) sqrtS[c] = Math.Sqrt(Math.Max(0.0, sigma[c]));

        for (int i = 0; i < m; i++)
        {
            int uOff = i * uCols;
            int aOff = i * r;
            for (int c = 0; c < r; c++)
                aRowMajor[aOff + c] = (float)(u[uOff + c] * sqrtS[c]);
        }

        for (int c = 0; c < r; c++)
        {
            double sc = sqrtS[c];
            int bOff = c * n;
            for (int j = 0; j < n; j++)
                bRowMajor[bOff + j] = (float)(sc * v[j * vCols + c]);
        }
    }

    private static void CpuJointItq(
        float[] aFloat,
        float[] bFloat,
        int rows,
        int cols,
        int rank,
        int iterations,
        int seed,
        out float[] aRot,
        out float[] bRot)
    {
        double[] rDbl = SvdMath.CreateRandomOrthogonal(rank, seed);
        float[] rFloat = ToFloatArray(rDbl);

        if (iterations > 0)
        {
            int totalRows = checked(rows + cols);
            float[] zHost = new float[checked(totalRows * rank)];
            aFloat.CopyTo(zHost, 0);
            int bBase = rows * rank;
            Parallel.For(0, cols, j =>
            {
                int dst = bBase + j * rank;
                for (int k = 0; k < rank; k++)
                    zHost[dst + k] = bFloat[k * cols + j];
            });

            float[] zrHost = new float[zHost.Length];
            float[] bSignHost = new float[zHost.Length];
            sbyte[] prevSigns = new sbyte[zHost.Length];
            float[] mFloat = new float[checked(rank * rank)];
            double[] mDouble = new double[checked(rank * rank)];

            for (int iter = 0; iter < iterations; iter++)
            {
                SvdMath.ParallelSimdGemmNN(zHost, totalRows, rank, rFloat, rank, zrHost);

                int totalChanged = 0;
                object lockObj = new();
                if (zrHost.Length >= 32_768)
                {
                    bool checkDiff = iter > 0;
                    Parallel.ForEach(
                        Partitioner.Create(0, zrHost.Length),
                        () => 0,
                        (range, _, localChanged) =>
                        {
                            for (int idx = range.Item1; idx < range.Item2; idx++)
                            {
                                sbyte s = zrHost[idx] >= 0.0f ? (sbyte)1 : (sbyte)-1;
                                if (checkDiff && prevSigns[idx] != s) localChanged++;
                                prevSigns[idx] = s;
                                bSignHost[idx] = s;
                            }
                            return localChanged;
                        },
                        localChanged => { if (localChanged > 0) lock (lockObj) totalChanged += localChanged; });
                }
                else
                {
                    for (int idx = 0; idx < zrHost.Length; idx++)
                    {
                        sbyte s = zrHost[idx] >= 0.0f ? (sbyte)1 : (sbyte)-1;
                        if (iter > 0 && prevSigns[idx] != s) totalChanged++;
                        prevSigns[idx] = s;
                        bSignHost[idx] = s;
                    }
                }

                if (iter > 0 && totalChanged == 0)
                    break;

                SvdMath.ParallelSimdGemmTN(bSignHost, totalRows, rank, zHost, rank, mFloat);
                for (int i = 0; i < mFloat.Length; i++) mDouble[i] = mFloat[i];
                SvdMath.ExactSvdSquareOrTall(mDouble, rank, rank, out double[] phi, out _, out double[] psi);

                Parallel.For(0, rank, p =>
                {
                    int psiRow = p * rank;
                    int rRow = p * rank;
                    for (int q = 0; q < rank; q++)
                    {
                        int phiRow = q * rank;
                        double sum = 0.0;
                        for (int k = 0; k < rank; k++) sum += psi[psiRow + k] * phi[phiRow + k];
                        rFloat[rRow + q] = (float)sum;
                    }
                });
            }
        }

        aRot = new float[aFloat.Length];
        bRot = new float[bFloat.Length];
        SvdMath.ParallelSimdGemmNN(aFloat, rows, rank, rFloat, rank, aRot);
        SvdMath.ParallelSimdGemmTN(rFloat, rank, rank, bFloat, cols, bRot);
    }

    private static double ComputeSumOfSquaresParallel(float[] data, int rows, int cols)
    {
        if (data.Length < 65_536)
        {
            double s = 0.0;
            for (int i = 0; i < data.Length; i++)
            {
                double v = data[i];
                s += v * v;
            }
            return s;
        }

        object lockObj = new();
        double total = 0.0;
        Parallel.For(
            0,
            rows,
            () => 0.0,
            (r, _, localSum) =>
            {
                float sq = TensorPrimitives.SumOfSquares(data.AsSpan(r * cols, cols));
                return localSum + sq;
            },
            localSum => { lock (lockObj) total += localSum; });
        return total;
    }

    private static LittleBit2Tensor EncodeGpuPath(
        ILittleBitBackend backend,
        ReadOnlySpan<float> weights,
        int rows,
        int cols,
        int rank,
        EncoderOptions options,
        float[]? columnScales)
    {
        using var wBuf = backend.UploadFloatBuffer(weights);
        float[] scaledHost;

        if (columnScales != null)
        {
            using var sBuf = backend.UploadFloatBuffer(columnScales);
            backend.BeginCommandList();
            backend.DispatchColScale(wBuf, sBuf, rows, cols);
            backend.EndAndSubmit(wait: true);

            scaledHost = new float[weights.Length];
            backend.DownloadFloats(wBuf, scaledHost);
        }
        else
        {
            scaledHost = weights.ToArray();
        }

        var primary = EncodeSinglePathGpu(backend, wBuf, scaledHost, rows, cols, rank, options.Seed, options);

        LittleBit2Path? residual = null;
        if (options.UseResidualCompensation)
        {
            backend.ComputeLittleBit2ResidualOnGpu(primary, wBuf, rows, cols);
            float[] resHost = new float[weights.Length];
            backend.DownloadFloats(wBuf, resHost);
            residual = EncodeSinglePathGpu(backend, wBuf, resHost, rows, cols, rank, unchecked(options.Seed + 1), options);
        }

        var combined = new LittleBit2Tensor(rows, cols, primary, residual);
        return ApplyInverseColumnScales(combined, columnScales);
    }

    private static (LittleBit2Tensor Tensor, double RelError) EncodeGpuPathD3D12(
        D3D12EncoderBackend enc,
        ReadOnlySpan<float> weights,
        int rows,
        int cols,
        int rank,
        EncoderOptions options,
        float[]? columnScales)
    {
        int totalElems = checked(rows * cols);
        ulong wBytes = (ulong)totalElems * sizeof(float);

        if (rank > 4096 || wBytes >= 64UL * 1024 * 1024)
        {
            var desc = enc.ComputeDevice.RefreshDescriptor();
            if (desc.LiveLocalBudget > 0 && desc.LiveLocalUsage * 10UL > desc.LiveLocalBudget * 5UL)
            {
                enc.ReleaseAllPooledBuffers();
                GC.Collect();
                GC.WaitForPendingFinalizers();
            }
        }

        var dWOrig = enc.UploadFloats(weights);
        D3D12EncoderBackend.EncoderBuffer? dWWork = null;
        D3D12EncoderBackend.EncoderBuffer? dPriUBits = null;
        D3D12EncoderBackend.EncoderBuffer? dPriVtBits = null;
        D3D12EncoderBackend.EncoderBuffer? dResUBits = null;
        D3D12EncoderBackend.EncoderBuffer? dResVtBits = null;
        D3D12EncoderBackend.EncoderBuffer? dTmpA = null;
        D3D12EncoderBackend.EncoderBuffer? dTmpBt = null;

        try
        {
            double origNormSq = enc.SumSquaresF32(dWOrig, totalElems);

            if (columnScales != null)
            {
                dWWork = enc.RentBuffer(wBytes);
                enc.CopyBuffer(dWWork, dWOrig, wBytes);
                var dScales = enc.UploadFloats(columnScales);
                try
                {
                    enc.ColScale(dWWork, dScales, rows, cols);
                }
                finally
                {
                    enc.ReturnBuffer(dScales);
                }
            }
            else
            {
                dWWork = dWOrig;
            }

            var primary = EncodeSinglePathD3D12(enc, dWWork, rows, cols, rank, options.Seed, options, out dPriUBits, out dPriVtBits);

            LittleBit2Path? residual = null;
            if (options.UseResidualCompensation)
            {
                if (dPriUBits != null && dPriVtBits != null)
                {
                    BuildExactPathFactorsOnGpu(enc, dPriUBits, dPriVtBits, primary, out dTmpA, out dTmpBt);
                    enc.BeginBatch();
                    enc.GemmStridedInBatch(dTmpA, dTmpBt, dWWork, rows, cols, rank, transB: true, opMode: 1);
                    enc.EndBatch(wait: true);
                    enc.ReturnBuffer(dTmpA); dTmpA = null;
                    enc.ReturnBuffer(dTmpBt); dTmpBt = null;

                    if (columnScales == null)
                    {
                        enc.ReturnBuffer(dPriUBits); dPriUBits = null;
                        enc.ReturnBuffer(dPriVtBits); dPriVtBits = null;
                    }
                }

                residual = EncodeSinglePathD3D12(enc, dWWork, rows, cols, rank, unchecked(options.Seed + 1), options, out dResUBits, out dResVtBits);
            }

            if (columnScales != null)
            {
                enc.ReturnBuffer(dWWork);
                dWWork = null;
            }

            var combined = ApplyInverseColumnScales(new LittleBit2Tensor(rows, cols, primary, residual), columnScales);

            double diffSq;
            if (columnScales == null)
            {
                if (residual == null)
                {
                    if (dPriUBits == null || dPriVtBits == null)
                    {
                        diffSq = origNormSq;
                    }
                    else
                    {
                        BuildExactPathFactorsOnGpu(enc, dPriUBits, dPriVtBits, combined.Primary, out dTmpA, out dTmpBt);
                        diffSq = enc.FusedFrobeniusErrorSq(dWOrig, dTmpA, dTmpBt, rows, cols, rank);
                    }
                }
                else
                {
                    if (dResUBits == null || dResVtBits == null)
                    {
                        diffSq = enc.SumSquaresF32(dWWork!, totalElems);
                    }
                    else
                    {
                        BuildExactPathFactorsOnGpu(enc, dResUBits, dResVtBits, combined.Residual!, out dTmpA, out dTmpBt);
                        diffSq = enc.FusedFrobeniusErrorSq(dWWork!, dTmpA, dTmpBt, rows, cols, rank);
                    }
                }
            }
            else
            {
                if (dPriUBits != null && dPriVtBits != null)
                {
                    BuildExactPathFactorsOnGpu(enc, dPriUBits, dPriVtBits, combined.Primary, out dTmpA, out dTmpBt);
                    if (combined.Residual == null || dResUBits == null || dResVtBits == null)
                    {
                        diffSq = enc.FusedFrobeniusErrorSq(dWOrig, dTmpA, dTmpBt, rows, cols, rank);
                    }
                    else
                    {
                        enc.BeginBatch();
                        enc.GemmStridedInBatch(dTmpA, dTmpBt, dWOrig, rows, cols, rank, transB: true, opMode: 1);
                        enc.EndBatch(wait: true);
                        enc.ReturnBuffer(dTmpA); dTmpA = null;
                        enc.ReturnBuffer(dTmpBt); dTmpBt = null;

                        BuildExactPathFactorsOnGpu(enc, dResUBits, dResVtBits, combined.Residual, out dTmpA, out dTmpBt);
                        diffSq = enc.FusedFrobeniusErrorSq(dWOrig, dTmpA, dTmpBt, rows, cols, rank);
                    }
                }
                else if (combined.Residual != null && dResUBits != null && dResVtBits != null)
                {
                    BuildExactPathFactorsOnGpu(enc, dResUBits, dResVtBits, combined.Residual, out dTmpA, out dTmpBt);
                    diffSq = enc.FusedFrobeniusErrorSq(dWOrig, dTmpA, dTmpBt, rows, cols, rank);
                }
                else
                {
                    diffSq = origNormSq;
                }
            }

            double relErr = origNormSq > 0.0 ? Math.Sqrt(Math.Max(0.0, diffSq) / origNormSq) : 0.0;
            return (combined, relErr);
        }
        finally
        {
            enc.ReturnBuffer(dTmpA);
            enc.ReturnBuffer(dTmpBt);
            enc.ReturnBuffer(dPriUBits);
            enc.ReturnBuffer(dPriVtBits);
            enc.ReturnBuffer(dResUBits);
            enc.ReturnBuffer(dResVtBits);
            if (!ReferenceEquals(dWWork, dWOrig))
                enc.ReturnBuffer(dWWork);
            enc.ReturnBuffer(dWOrig);
            enc.EndEncodeScope();
        }
    }

    private static LittleBit2Path EncodeSinglePathD3D12(
        D3D12EncoderBackend enc,
        D3D12EncoderBackend.EncoderBuffer dW,
        int rows,
        int cols,
        int rank,
        int seed,
        EncoderOptions options,
        out D3D12EncoderBackend.EncoderBuffer? dUBitsOut,
        out D3D12EncoderBackend.EncoderBuffer? dVtBitsOut)
    {
        double wNormSq = enc.SumSquaresF32(dW, checked(rows * cols));
        if (Math.Sqrt(wNormSq) <= 1e-12)
        {
            int uStride = (rank + 63) >> 6;
            int vStride = (cols + 63) >> 6;
            ulong[] zeroUBits = new ulong[checked(rows * uStride)];
            ulong[] zeroVBits = new ulong[checked(rank * vStride)];
            Array.Fill(zeroUBits, ulong.MaxValue);
            Array.Fill(zeroVBits, ulong.MaxValue);
            dUBitsOut = null;
            dVtBitsOut = null;
            return new LittleBit2Path(rows, cols, rank, zeroUBits, zeroVBits, new Half[rows], new Half[cols], new Half[rank]);
        }

        D3D12EncoderBackend.EncoderBuffer? dA = null;
        D3D12EncoderBackend.EncoderBuffer? dBt = null;
        D3D12EncoderBackend.EncoderBuffer? dARot = null;
        D3D12EncoderBackend.EncoderBuffer? dBtRot = null;
        D3D12EncoderBackend.EncoderBuffer? dUBits = null;
        D3D12EncoderBackend.EncoderBuffer? dVtBits = null;
        D3D12EncoderBackend.EncoderBuffer? dH = null;
        D3D12EncoderBackend.EncoderBuffer? dG = null;
        D3D12EncoderBackend.EncoderBuffer? dEll = null;
        D3D12EncoderBackend.EncoderBuffer? dVBits = null;

        try
        {
            GpuTruncatedSvdD3D12(enc, dW, rows, cols, rank, options.SvdOversampling, options.PowerIterations, seed, options.UseFastGpuPolarSqrtInit, out dA, out dBt);
            if (rank > 2048)
                enc.TrimPoolToMaxBytes(256UL * 1024 * 1024);

            switch (options.RotationMode)
            {
                case LittleBit2RotationMode.None:
                    dARot = dA;
                    dBtRot = dBt;
                    dA = null;
                    dBt = null;
                    break;

                case LittleBit2RotationMode.RandomOrthogonal:
                {
                    D3D12EncoderBackend.EncoderBuffer dR;
                    if (rank > 64)
                    {
                        float[] gFloat = new float[checked(rank * rank)];
                        SvdMath.FillStandardNormal(gFloat, seed);
                        dR = enc.UploadFloats(gFloat);
                        enc.QrOrthonormalize(dR, rank, rank);
                    }
                    else
                    {
                        double[] rDbl = SvdMath.CreateRandomOrthogonal(rank, seed);
                        float[] rFloat = ToFloatArray(rDbl);
                        dR = enc.UploadFloats(rFloat);
                    }
                    try
                    {
                        dARot = enc.RentBuffer((ulong)rows * (ulong)rank * sizeof(float));
                        dBtRot = enc.RentBuffer((ulong)cols * (ulong)rank * sizeof(float));
                        enc.BeginBatch();
                        enc.GemmStridedInBatch(dA, dR, dARot, rows, rank, rank);
                        enc.GemmStridedInBatch(dBt, dR, dBtRot, cols, rank, rank);
                        enc.EndBatch(wait: true);
                    }
                    finally
                    {
                        enc.ReturnBuffer(dR);
                        enc.ReturnBuffer(dA); dA = null;
                        enc.ReturnBuffer(dBt); dBt = null;
                    }
                    break;
                }

                case LittleBit2RotationMode.JointItq:
                    enc.JointItq(dA, dBt, rows, cols, rank, options.JointItqIterations, seed, out dARot, out dBtRot);
                    enc.ReturnBuffer(dA); dA = null;
                    enc.ReturnBuffer(dBt); dBt = null;
                    break;

                default:
                    throw new ArgumentOutOfRangeException(nameof(options.RotationMode), options.RotationMode, "Unsupported rotation mode.");
            }

            enc.DualSvid(dARot, dBtRot, rows, cols, rank, options.Rank1SvdIterations, out dUBits, out dVtBits, out dH, out dG, out dEll);
            enc.ReturnBuffer(dARot); dARot = null;
            enc.ReturnBuffer(dBtRot); dBtRot = null;

            if (options.AdmmIterations > 0)
                enc.RefinePathAdmm(dW, rows, cols, rank, options.AdmmIterations, dUBits, dVtBits, dH, dG, dEll);

            int uStrideWords = (rank + 63) >> 6;
            int uStrideU32 = uStrideWords * 2;
            int vStrideWords = (cols + 63) >> 6;
            int vStrideU32 = vStrideWords * 2;

            dVBits = enc.RentBuffer((ulong)rank * (ulong)vStrideU32 * sizeof(uint));
            enc.TransposePackBits(dVtBits, dVBits, cols, rank, uStrideU32, vStrideU32);

            ulong[] uBits = new ulong[checked(rows * uStrideWords)];
            ulong[] vBits = new ulong[checked(rank * vStrideWords)];
            enc.DownloadUInts(dUBits, MemoryMarshal.Cast<ulong, uint>(uBits.AsSpan()));
            enc.DownloadUInts(dVBits, MemoryMarshal.Cast<ulong, uint>(vBits.AsSpan()));

            float[] hF = new float[rows];
            float[] gF = new float[cols];
            float[] ellF = new float[rank];
            enc.DownloadFloats(dH, hF);
            enc.DownloadFloats(dG, gF);
            enc.DownloadFloats(dEll, ellF);

            var path = PackWithBalancedScales(
                rows,
                cols,
                rank,
                uBits,
                vBits,
                ToDoubleArray(hF),
                ToDoubleArray(gF),
                ToDoubleArray(ellF));

            dUBitsOut = dUBits; dUBits = null;
            dVtBitsOut = dVtBits; dVtBits = null;
            return path;
        }
        finally
        {
            enc.ReturnBuffer(dA);
            enc.ReturnBuffer(dBt);
            enc.ReturnBuffer(dARot);
            enc.ReturnBuffer(dBtRot);
            enc.ReturnBuffer(dUBits);
            enc.ReturnBuffer(dVtBits);
            enc.ReturnBuffer(dH);
            enc.ReturnBuffer(dG);
            enc.ReturnBuffer(dEll);
            enc.ReturnBuffer(dVBits);
        }
    }

    private static void GpuTruncatedSvdD3D12(
        D3D12EncoderBackend enc,
        D3D12EncoderBackend.EncoderBuffer dW,
        int m,
        int n,
        int rank,
        int oversampling,
        int powerIterations,
        int seed,
        bool useFastPolarSqrt,
        out D3D12EncoderBackend.EncoderBuffer dA,
        out D3D12EncoderBackend.EncoderBuffer dBt)
    {
        int dMin = Math.Min(m, n);
        int r = Math.Clamp(rank, 1, dMin);
        int k = Math.Min(dMin, r + oversampling);

        if (m >= n)
        {
            float[] omega = new float[checked(n * k)];
            SvdMath.FillStandardNormal(omega, seed);

            var dOmega = enc.UploadFloats(omega);
            var dQ = enc.RentBuffer((ulong)m * (ulong)k * sizeof(float));
            var dZ = enc.RentBuffer((ulong)n * (ulong)k * sizeof(float));
            var dBProjT = enc.RentBuffer((ulong)n * (ulong)k * sizeof(float));
            var dRb = enc.RentBuffer((ulong)k * (ulong)k * sizeof(float));
            D3D12EncoderBackend.EncoderBuffer? dUHatS = null;
            D3D12EncoderBackend.EncoderBuffer? dVHatS = null;

            try
            {
                enc.BeginBatch();
                enc.GemmStridedInBatch(dW, dOmega, dQ, m, k, n);
                enc.EndBatch(wait: true);
                enc.ReturnBuffer(dOmega); dOmega = null;

                enc.QrOrthonormalize(dQ, m, k);

                for (int iter = 0; iter < powerIterations; iter++)
                {
                    enc.BeginBatch();
                    enc.GemmStridedInBatch(dW, dQ, dZ, n, k, m, transA: true);
                    enc.EndBatch(wait: true);
                    enc.QrOrthonormalize(dZ, n, k);

                    enc.BeginBatch();
                    enc.GemmStridedInBatch(dW, dZ, dQ, m, k, n);
                    enc.EndBatch(wait: true);
                    enc.QrOrthonormalize(dQ, m, k);
                }

                enc.BeginBatch();
                enc.GemmStridedInBatch(dW, dQ, dBProjT, n, k, m, transA: true);
                enc.EndBatch(wait: true);
                enc.ReturnBuffer(dZ); dZ = null;

                enc.QrOrthonormalize(dBProjT, n, k, dRb);

                if (useFastPolarSqrt && k == r && r > 128 &&
                    enc.TryBuildPolarSqrtFactors(dRb, r, transposeRb: true, dQ, m, dBProjT, n, out dA, out dBt))
                {
                    return;
                }

                float[] rbHost = new float[checked(k * k)];
                enc.DownloadFloats(dRb, rbHost);
                double[] rbT = new double[checked(k * k)];
                for (int i = 0; i < k; i++)
                {
                    int rowOff = i * k;
                    for (int j = 0; j < k; j++)
                        rbT[j * k + i] = rbHost[rowOff + j];
                }

                SvdMath.ExactSvdSquareOrTall(rbT, k, k, out double[] uHat, out double[] sigma, out double[] vHat);

                BuildScaledProjectedMatrices(uHat, vHat, sigma, k, r, out float[] uHatS, out float[] vHatS);
                dUHatS = enc.UploadFloats(uHatS);
                dVHatS = enc.UploadFloats(vHatS);

                dA = enc.RentBuffer((ulong)m * (ulong)r * sizeof(float));
                dBt = enc.RentBuffer((ulong)n * (ulong)r * sizeof(float));
                enc.BeginBatch();
                enc.GemmStridedInBatch(dQ, dUHatS, dA, m, r, k);
                enc.GemmStridedInBatch(dBProjT, dVHatS, dBt, n, r, k);
                enc.EndBatch(wait: true);
            }
            finally
            {
                enc.ReturnBuffer(dOmega);
                enc.ReturnBuffer(dQ);
                enc.ReturnBuffer(dZ);
                enc.ReturnBuffer(dBProjT);
                enc.ReturnBuffer(dRb);
                enc.ReturnBuffer(dUHatS);
                enc.ReturnBuffer(dVHatS);
            }
        }
        else
        {
            float[] omega = new float[checked(m * k)];
            SvdMath.FillStandardNormal(omega, seed);

            var dOmega = enc.UploadFloats(omega);
            var dQ = enc.RentBuffer((ulong)n * (ulong)k * sizeof(float));
            var dZ = enc.RentBuffer((ulong)m * (ulong)k * sizeof(float));
            var dBProj = enc.RentBuffer((ulong)m * (ulong)k * sizeof(float));
            var dRb = enc.RentBuffer((ulong)k * (ulong)k * sizeof(float));
            D3D12EncoderBackend.EncoderBuffer? dUHatS = null;
            D3D12EncoderBackend.EncoderBuffer? dVHatS = null;

            try
            {
                enc.BeginBatch();
                enc.GemmStridedInBatch(dW, dOmega, dQ, n, k, m, transA: true);
                enc.EndBatch(wait: true);
                enc.ReturnBuffer(dOmega); dOmega = null;

                enc.QrOrthonormalize(dQ, n, k);

                for (int iter = 0; iter < powerIterations; iter++)
                {
                    enc.BeginBatch();
                    enc.GemmStridedInBatch(dW, dQ, dZ, m, k, n);
                    enc.EndBatch(wait: true);
                    enc.QrOrthonormalize(dZ, m, k);

                    enc.BeginBatch();
                    enc.GemmStridedInBatch(dW, dZ, dQ, n, k, m, transA: true);
                    enc.EndBatch(wait: true);
                    enc.QrOrthonormalize(dQ, n, k);
                }

                enc.BeginBatch();
                enc.GemmStridedInBatch(dW, dQ, dBProj, m, k, n);
                enc.EndBatch(wait: true);
                enc.ReturnBuffer(dZ); dZ = null;

                enc.QrOrthonormalize(dBProj, m, k, dRb);

                if (useFastPolarSqrt && k == r && r > 128 &&
                    enc.TryBuildPolarSqrtFactors(dRb, r, transposeRb: false, dBProj, m, dQ, n, out dA, out dBt))
                {
                    return;
                }

                float[] rbHost = new float[checked(k * k)];
                enc.DownloadFloats(dRb, rbHost);
                double[] rbD = ToDoubleArray(rbHost);

                SvdMath.ExactSvdSquareOrTall(rbD, k, k, out double[] uHat, out double[] sigma, out double[] vHat);

                BuildScaledProjectedMatrices(uHat, vHat, sigma, k, r, out float[] uHatS, out float[] vHatS);
                dUHatS = enc.UploadFloats(uHatS);
                dVHatS = enc.UploadFloats(vHatS);

                dA = enc.RentBuffer((ulong)m * (ulong)r * sizeof(float));
                dBt = enc.RentBuffer((ulong)n * (ulong)r * sizeof(float));
                enc.BeginBatch();
                enc.GemmStridedInBatch(dBProj, dUHatS, dA, m, r, k);
                enc.GemmStridedInBatch(dQ, dVHatS, dBt, n, r, k);
                enc.EndBatch(wait: true);
            }
            finally
            {
                enc.ReturnBuffer(dOmega);
                enc.ReturnBuffer(dQ);
                enc.ReturnBuffer(dZ);
                enc.ReturnBuffer(dBProj);
                enc.ReturnBuffer(dRb);
                enc.ReturnBuffer(dUHatS);
                enc.ReturnBuffer(dVHatS);
            }
        }
    }

    private static void BuildScaledProjectedMatrices(
        double[] uHat,
        double[] vHat,
        double[] sigma,
        int k,
        int r,
        out float[] uHatS,
        out float[] vHatS)
    {
        double[] sqrtS = new double[r];
        for (int c = 0; c < r; c++) sqrtS[c] = Math.Sqrt(Math.Max(0.0, sigma[c]));

        uHatS = new float[checked(k * r)];
        vHatS = new float[checked(k * r)];
        for (int t = 0; t < k; t++)
        {
            int srcOff = t * k;
            int dstOff = t * r;
            for (int c = 0; c < r; c++)
            {
                double s = sqrtS[c];
                uHatS[dstOff + c] = (float)(uHat[srcOff + c] * s);
                vHatS[dstOff + c] = (float)(vHat[srcOff + c] * s);
            }
        }
    }

    private static void BuildExactPathFactorsOnGpu(
        D3D12EncoderBackend enc,
        D3D12EncoderBackend.EncoderBuffer dUBits,
        D3D12EncoderBackend.EncoderBuffer dVtBits,
        LittleBit2Path path,
        out D3D12EncoderBackend.EncoderBuffer dA,
        out D3D12EncoderBackend.EncoderBuffer dBt)
    {
        float[] hF = new float[path.Rows];
        float[] gF = new float[path.Cols];
        float[] ellF = new float[path.Rank];
        for (int i = 0; i < path.Rows; i++) hF[i] = (float)path.RowScales[i];
        for (int j = 0; j < path.Cols; j++) gF[j] = (float)path.ColScales[j];
        for (int k = 0; k < path.Rank; k++) ellF[k] = (float)path.LatentScales[k];

        var dH = enc.UploadFloats(hF);
        var dG = enc.UploadFloats(gF);
        var dEll = enc.UploadFloats(ellF);
        try
        {
            dA = enc.RentBuffer((ulong)path.Rows * (ulong)path.Rank * sizeof(float));
            dBt = enc.RentBuffer((ulong)path.Cols * (ulong)path.Rank * sizeof(float));
            enc.BuildScaledFactorsFromBits(dUBits, dVtBits, dH, dG, dEll, dA, dBt, path.Rows, path.Cols, path.Rank);
        }
        finally
        {
            enc.ReturnBuffer(dH);
            enc.ReturnBuffer(dG);
            enc.ReturnBuffer(dEll);
        }
    }

    private static double[] ToDoubleArray(float[] src)
    {
        double[] dst = new double[src.Length];
        for (int i = 0; i < src.Length; i++) dst[i] = src[i];
        return dst;
    }

    private static LittleBit2Path EncodeSinglePathGpu(
        ILittleBitBackend backend,
        IGpuTensorBuffer wGpu,
        float[] wHost,
        int rows,
        int cols,
        int rank,
        int seed,
        EncoderOptions options)
    {
        // 1. GPU-accelerated Randomized Truncated SVD.
        GpuTruncatedSvd(backend, wGpu, rows, cols, rank, options.SvdOversampling, options.PowerIterations, seed, out float[] aFloat, out float[] bFloat);

        // 2. Latent rotation alignment (GPU Joint-ITQ or random orthogonal or none).
        float[] aRot;
        float[] bRot;
        switch (options.RotationMode)
        {
            case LittleBit2RotationMode.None:
                aRot = aFloat;
                bRot = bFloat;
                break;

            case LittleBit2RotationMode.RandomOrthogonal:
            {
                double[] rDbl = SvdMath.CreateRandomOrthogonal(rank, seed);
                float[] rFloat = ToFloatArray(rDbl);
                using var dA = backend.UploadFloatBuffer(aFloat);
                using var dB = backend.UploadFloatBuffer(bFloat);
                using var dR = backend.UploadFloatBuffer(rFloat);
                using var dARot = backend.CreateBuffer((ulong)rows * (ulong)rank * sizeof(float));
                using var dBRot = backend.CreateBuffer((ulong)rank * (ulong)cols * sizeof(float));
                backend.BeginCommandList();
                backend.DispatchTiledGemm(dA, dR, dARot, rows, rank, rank);
                backend.DispatchTiledGemm(dR, dB, dBRot, rank, cols, rank, transA: true);
                backend.EndAndSubmit(wait: true);
                aRot = new float[aFloat.Length];
                bRot = new float[bFloat.Length];
                backend.DownloadFloats(dARot, aRot);
                backend.DownloadFloats(dBRot, bRot);
                break;
            }

            case LittleBit2RotationMode.JointItq:
                GpuJointItq(backend, aFloat, bFloat, rows, cols, rank, options.JointItqIterations, seed, out aRot, out bRot);
                break;

            default:
                throw new ArgumentOutOfRangeException(nameof(options.RotationMode), options.RotationMode, "Unsupported rotation mode.");
        }

        // 3. Bit-pack signs and extract Dual-SVID tri-scales.
        var initialPath = BuildDualSvidPath(aRot, bRot, rows, cols, rank, options.Rank1SvdIterations);

        // 4. Optional monotonic ADMM refinement on GPU.
        if (options.AdmmIterations > 0)
            return RefinePathAdmm(backend, wHost, wGpu, rows, cols, initialPath, options.AdmmIterations);

        return initialPath;
    }

    private static void GpuTruncatedSvd(
        ILittleBitBackend backend,
        IGpuTensorBuffer wGpu,
        int m,
        int n,
        int rank,
        int oversampling,
        int powerIterations,
        int seed,
        out float[] aRowMajor,
        out float[] bRowMajor)
    {
        int dMin = Math.Min(m, n);
        int r = Math.Clamp(rank, 1, dMin);
        int k = Math.Min(dMin, r + oversampling);

        if (m >= n)
        {
            float[] omega = new float[checked(n * k)];
            SvdMath.FillStandardNormal(omega, seed);

            using var dOmega = backend.UploadFloatBuffer(omega);
            using var dQ = backend.CreateBuffer((ulong)m * (ulong)k * sizeof(float));
            using var dZ = backend.CreateBuffer((ulong)n * (ulong)k * sizeof(float));

            backend.BeginCommandList();
            backend.DispatchTiledGemm(wGpu, dOmega, dQ, m, k, n);
            backend.EndAndSubmit(wait: true);

            float[] qHost = new float[checked(m * k)];
            float[] zHost = new float[checked(n * k)];
            backend.DownloadFloats(dQ, qHost);
            SvdMath.OrthonormalizeRowMajorColumnsInPlace(qHost, m, k);

            for (int iter = 0; iter < powerIterations; iter++)
            {
                using var dQIter = backend.UploadFloatBuffer(qHost);
                backend.BeginCommandList();
                backend.DispatchTiledGemm(wGpu, dQIter, dZ, n, k, m, transA: true);
                backend.EndAndSubmit(wait: true);

                backend.DownloadFloats(dZ, zHost);
                SvdMath.OrthonormalizeRowMajorColumnsInPlace(zHost, n, k);

                using var dZIter = backend.UploadFloatBuffer(zHost);
                backend.BeginCommandList();
                backend.DispatchTiledGemm(wGpu, dZIter, dQ, m, k, n);
                backend.EndAndSubmit(wait: true);

                backend.DownloadFloats(dQ, qHost);
                SvdMath.OrthonormalizeRowMajorColumnsInPlace(qHost, m, k);
            }

            using var dQFinal = backend.UploadFloatBuffer(qHost);
            using var dBProj = backend.CreateBuffer((ulong)k * (ulong)n * sizeof(float));
            backend.BeginCommandList();
            backend.DispatchTiledGemm(dQFinal, wGpu, dBProj, k, n, m, transA: true);
            backend.EndAndSubmit(wait: true);

            float[] bProjHost = new float[checked(k * n)];
            backend.DownloadFloats(dBProj, bProjHost);

            // Transpose Bproj [k x n] -> Bproj^T [n x k], run thin QR: Bproj^T = Qb * Rb => Bproj = Rb^T * Qb^T.
            float[] bProjT = TransposeFloat(bProjHost, k, n);
            SvdMath.ThinQrRowMajor(bProjT, n, k, out double[] qb, out double[] rb);
            double[] rbT = TransposeDouble(rb, k, k);

            SvdMath.ExactSvdSquareOrTall(rbT, k, k, out double[] uHat, out double[] sigma, out double[] vHat);

            // U_r [m x r] = Q [m x k] * uHat[:, 0:r]; V_r [n x r] = Qb [n x k] * vHat[:, 0:r].
            BuildSymmetricFactorsFromProjected(qHost, m, k, uHat, k, sigma, qb, n, k, vHat, k, r, out aRowMajor, out bRowMajor);
        }
        else
        {
            float[] omega = new float[checked(m * k)];
            SvdMath.FillStandardNormal(omega, seed);

            using var dOmega = backend.UploadFloatBuffer(omega);
            using var dQ = backend.CreateBuffer((ulong)n * (ulong)k * sizeof(float));
            using var dZ = backend.CreateBuffer((ulong)m * (ulong)k * sizeof(float));

            backend.BeginCommandList();
            backend.DispatchTiledGemm(wGpu, dOmega, dQ, n, k, m, transA: true);
            backend.EndAndSubmit(wait: true);

            float[] qHost = new float[checked(n * k)];
            float[] zHost = new float[checked(m * k)];
            backend.DownloadFloats(dQ, qHost);
            SvdMath.OrthonormalizeRowMajorColumnsInPlace(qHost, n, k);

            for (int iter = 0; iter < powerIterations; iter++)
            {
                using var dQIter = backend.UploadFloatBuffer(qHost);
                backend.BeginCommandList();
                backend.DispatchTiledGemm(wGpu, dQIter, dZ, m, k, n);
                backend.EndAndSubmit(wait: true);

                backend.DownloadFloats(dZ, zHost);
                SvdMath.OrthonormalizeRowMajorColumnsInPlace(zHost, m, k);

                using var dZIter = backend.UploadFloatBuffer(zHost);
                backend.BeginCommandList();
                backend.DispatchTiledGemm(wGpu, dZIter, dQ, n, k, m, transA: true);
                backend.EndAndSubmit(wait: true);

                backend.DownloadFloats(dQ, qHost);
                SvdMath.OrthonormalizeRowMajorColumnsInPlace(qHost, n, k);
            }

            using var dQFinal = backend.UploadFloatBuffer(qHost);
            using var dBProj = backend.CreateBuffer((ulong)m * (ulong)k * sizeof(float));
            backend.BeginCommandList();
            backend.DispatchTiledGemm(wGpu, dQFinal, dBProj, m, k, n);
            backend.EndAndSubmit(wait: true);

            float[] bProjHost = new float[checked(m * k)];
            backend.DownloadFloats(dBProj, bProjHost);

            // Bproj [m x k] = Qb [m x k] * Rb [k x k].
            SvdMath.ThinQrRowMajor(bProjHost, m, k, out double[] qb, out double[] rb);
            SvdMath.ExactSvdSquareOrTall(rb, k, k, out double[] uHat, out double[] sigma, out double[] vHat);

            BuildSymmetricFactorsFromProjected(qb, m, k, uHat, k, sigma, qHost, n, k, vHat, k, r, out aRowMajor, out bRowMajor);
        }
    }

    private static void GpuJointItq(
        ILittleBitBackend backend,
        float[] aFloat,
        float[] bFloat,
        int rows,
        int cols,
        int rank,
        int iterations,
        int seed,
        out float[] aRot,
        out float[] bRot)
    {
        double[] rDbl = SvdMath.CreateRandomOrthogonal(rank, seed);
        float[] rFloat = ToFloatArray(rDbl);

        if (iterations > 0)
        {
            int totalRows = checked(rows + cols);
            float[] zHost = new float[checked(totalRows * rank)];
            aFloat.CopyTo(zHost, 0);
            int bBase = rows * rank;
            for (int j = 0; j < cols; j++)
            {
                int dst = bBase + j * rank;
                for (int k = 0; k < rank; k++)
                    zHost[dst + k] = bFloat[k * cols + j];
            }

            using var dZ = backend.UploadFloatBuffer(zHost);
            using var dZR = backend.CreateBuffer((ulong)totalRows * (ulong)rank * sizeof(float));
            using var dM = backend.CreateBuffer((ulong)rank * (ulong)rank * sizeof(float));

            float[] zrHost = new float[zHost.Length];
            float[] bSignHost = new float[zHost.Length];
            sbyte[] prevSigns = new sbyte[zHost.Length];
            float[] mFloat = new float[checked(rank * rank)];
            double[] mDouble = new double[checked(rank * rank)];

            for (int iter = 0; iter < iterations; iter++)
            {
                using (var dR = backend.UploadFloatBuffer(rFloat))
                {
                    backend.BeginCommandList();
                    backend.DispatchTiledGemm(dZ, dR, dZR, totalRows, rank, rank);
                    backend.EndAndSubmit(wait: true);
                }

                backend.DownloadFloats(dZR, zrHost);
                int changed = 0;
                for (int idx = 0; idx < zrHost.Length; idx++)
                {
                    sbyte s = zrHost[idx] >= 0.0f ? (sbyte)1 : (sbyte)-1;
                    if (iter > 0 && prevSigns[idx] != s) changed++;
                    prevSigns[idx] = s;
                    bSignHost[idx] = s;
                }
                if (iter > 0 && changed == 0)
                    break;

                using (var dBSign = backend.UploadFloatBuffer(bSignHost))
                {
                    backend.BeginCommandList();
                    backend.DispatchTiledGemm(dBSign, dZ, dM, rank, rank, totalRows, transA: true);
                    backend.EndAndSubmit(wait: true);
                }

                backend.DownloadFloats(dM, mFloat);
                if (!(rank > 128 && backend.TryComputePolarTransposeOnGpu(mFloat, rank, rFloat)))
                {
                    for (int i = 0; i < mFloat.Length; i++) mDouble[i] = mFloat[i];
                    SvdMath.ExactSvdSquareOrTall(mDouble, rank, rank, out double[] phi, out _, out double[] psi);
                    Parallel.For(0, rank, p =>
                    {
                        int psiRow = p * rank;
                        int rRow = p * rank;
                        for (int q = 0; q < rank; q++)
                        {
                            int phiRow = q * rank;
                            double sum = 0.0;
                            for (int k = 0; k < rank; k++) sum += psi[psiRow + k] * phi[phiRow + k];
                            rFloat[rRow + q] = (float)sum;
                        }
                    });
                }
            }
        }

        using var dA = backend.UploadFloatBuffer(aFloat);
        using var dB = backend.UploadFloatBuffer(bFloat);
        using var dRFinal = backend.UploadFloatBuffer(rFloat);
        using var dARot = backend.CreateBuffer((ulong)rows * (ulong)rank * sizeof(float));
        using var dBRot = backend.CreateBuffer((ulong)rank * (ulong)cols * sizeof(float));

        backend.BeginCommandList();
        backend.DispatchTiledGemm(dA, dRFinal, dARot, rows, rank, rank);
        backend.DispatchTiledGemm(dRFinal, dB, dBRot, rank, cols, rank, transA: true);
        backend.EndAndSubmit(wait: true);

        aRot = new float[aFloat.Length];
        bRot = new float[bFloat.Length];
        backend.DownloadFloats(dARot, aRot);
        backend.DownloadFloats(dBRot, bRot);
    }

    private static LittleBit2Path BuildDualSvidPath(
        float[] aRot,
        float[] bRot,
        int rows,
        int cols,
        int rank,
        int rank1Iterations)
    {
        int uStride = (rank + 63) >> 6;
        int vStride = (cols + 63) >> 6;

        ulong[] uBits = new ulong[checked(rows * uStride)];
        ulong[] vBits = new ulong[checked(rank * vStride)];

        for (int i = 0; i < rows; i++)
        {
            int srcRow = i * rank;
            int dstRow = i * uStride;
            for (int k = 0; k < rank; k++)
            {
                if (aRot[srcRow + k] >= 0.0f)
                    uBits[dstRow + (k >> 6)] |= 1UL << (k & 63);
            }
        }

        for (int k = 0; k < rank; k++)
        {
            int srcRow = k * cols;
            int dstRow = k * vStride;
            for (int j = 0; j < cols; j++)
            {
                if (bRot[srcRow + j] >= 0.0f)
                    vBits[dstRow + (j >> 6)] |= 1UL << (j & 63);
            }
        }

        double[] absA = new double[aRot.Length];
        double[] absB = new double[bRot.Length];
        for (int i = 0; i < aRot.Length; i++) absA[i] = Math.Abs((double)aRot[i]);
        for (int i = 0; i < bRot.Length; i++) absB[i] = Math.Abs((double)bRot[i]);

        SvdMath.RankOneNonNegativeSvd(absA, rows, rank, rank1Iterations, out double[] h, out double[] ellU);
        SvdMath.RankOneNonNegativeSvd(absB, rank, cols, rank1Iterations, out double[] ellV, out double[] g);

        double[] ell = new double[rank];
        for (int k = 0; k < rank; k++) ell[k] = ellU[k] * ellV[k];

        return PackWithBalancedScales(rows, cols, rank, uBits, vBits, h, g, ell);
    }

    /// <summary>
    /// Alternating binary + closed-form scale ADMM refinement with strict monotonic error guard.
    /// Runs small-rank matrix products (<c>W*B^T</c>, <c>A^T*W</c>) on GPU when <paramref name="backend"/> is provided.
    /// </summary>
    private static LittleBit2Path RefinePathAdmm(
        ILittleBitBackend? backend,
        float[] wHost,
        IGpuTensorBuffer? wGpu,
        int rows,
        int cols,
        LittleBit2Path initial,
        int iterations)
    {
        if (backend == null)
            return LittleBit2Quantizer.RefinePathAdmm(wHost, rows, cols, initial, iterations, useParallel: true);

        int rank = initial.Rank;
        int uStride = initial.UStrideWords;
        int vStride = initial.VStrideWords;

        ulong[] bestUBits = (ulong[])initial.UBits.Clone();
        ulong[] bestVBits = (ulong[])initial.VBits.Clone();
        double[] h = new double[rows];
        double[] g = new double[cols];
        double[] ell = new double[rank];
        for (int i = 0; i < rows; i++) h[i] = (double)initial.RowScales[i];
        for (int j = 0; j < cols; j++) g[j] = (double)initial.ColScales[j];
        for (int k = 0; k < rank; k++) ell[k] = (double)initial.LatentScales[k];

        double[] bestH = (double[])h.Clone();
        double[] bestG = (double[])g.Clone();
        double[] bestEll = (double[])ell.Clone();

        ulong[] uBits = (ulong[])bestUBits.Clone();
        ulong[] vBits = (ulong[])bestVBits.Clone();

        double wNormSq = 0.0;
        for (int i = 0; i < wHost.Length; i++)
        {
            double v = wHost[i];
            wNormSq += v * v;
        }
        if (wNormSq <= 1e-24)
            return initial;

        double bestErrSq = EvaluatePathErrorSq(wHost, initial, rows, cols);

        float[] bMat = new float[checked(rank * cols)];
        float[] aMat = new float[checked(rows * rank)];
        float[] wBt = new float[checked(rows * rank)];
        float[] gb = new float[checked(rank * rank)];
        float[] atW = new float[checked(rank * cols)];
        float[] ga = new float[checked(rank * rank)];
        sbyte[] uSigns = new sbyte[checked(rows * rank)];
        sbyte[] vSigns = new sbyte[checked(rank * cols)];

        IGpuTensorBuffer? ownedWGpu = null;
        if (backend != null && wGpu == null)
        {
            ownedWGpu = backend.UploadFloatBuffer(wHost);
            wGpu = ownedWGpu;
        }

        using var dB = backend?.CreateBuffer((ulong)rank * (ulong)cols * sizeof(float));
        using var dA = backend?.CreateBuffer((ulong)rows * (ulong)rank * sizeof(float));
        using var dWBt = backend?.CreateBuffer((ulong)rows * (ulong)rank * sizeof(float));
        using var dGB = backend?.CreateBuffer((ulong)rank * (ulong)rank * sizeof(float));
        using var dAtW = backend?.CreateBuffer((ulong)rank * (ulong)cols * sizeof(float));
        using var dGA = backend?.CreateBuffer((ulong)rank * (ulong)rank * sizeof(float));

        try
        {
            UnpackSigns(uBits, rows, rank, uStride, uSigns);
            UnpackSigns(vBits, rank, cols, vStride, vSigns);

            for (int iter = 0; iter < iterations; iter++)
            {
                // 1. Build B[k, j] = ell[k] * g[j] * V_sign[k, j]
                Parallel.For(0, rank, k =>
                {
                    double lk = ell[k];
                    int rowOff = k * cols;
                    for (int j = 0; j < cols; j++)
                        bMat[rowOff + j] = (float)(lk * g[j] * vSigns[rowOff + j]);
                });

                // Compute WBt = W * B^T [rows x rank] and GB = B * B^T [rank x rank]
                ComputeWBtAndGram(backend, wHost, wGpu, bMat, dB, dWBt, dGB, rows, cols, rank, wBt, gb);

                // 2. Parallel incremental binary coordinate descent on U_sign[i, k] + exact closed-form row scales h[i]
                Parallel.For(
                    0,
                    rows,
                    () => (Prod: ArrayPool<float>.Shared.Rent(rank), RowSign: ArrayPool<float>.Shared.Rent(rank)),
                    (i, _, scratch) =>
                    {
                        float[] prod = scratch.Prod;
                        float[] uRowF = scratch.RowSign;
                        int rowOff = i * rank;
                        double hi = h[i];

                        for (int k = 0; k < rank; k++)
                            uRowF[k] = uSigns[rowOff + k];

                        ReadOnlySpan<float> uSpan = uRowF.AsSpan(0, rank);
                        Span<float> prodSpan = prod.AsSpan(0, rank);
                        for (int k = 0; k < rank; k++)
                            prod[k] = TensorPrimitives.Dot(uSpan, gb.AsSpan(k * rank, rank));

                        if (hi > 1e-12)
                        {
                            float hiF = (float)hi;
                            for (int k = 0; k < rank; k++)
                            {
                                float oldSign = uRowF[k];
                                int gbRow = k * rank;
                                float predOther = prod[k] - oldSign * gb[gbRow + k];
                                float score = wBt[rowOff + k] - hiF * predOther;
                                float newSign = score >= 0.0f ? 1.0f : -1.0f;
                                if (newSign != oldSign)
                                {
                                    uRowF[k] = newSign;
                                    uSigns[rowOff + k] = (sbyte)newSign;
                                    float delta = newSign - oldSign;
                                    TensorPrimitives.MultiplyAdd(gb.AsSpan(gbRow, rank), delta, prodSpan, prodSpan);
                                }
                            }
                        }

                        double num = TensorPrimitives.Dot(uSpan, wBt.AsSpan(rowOff, rank));
                        double den = TensorPrimitives.Dot(uSpan, prodSpan);

                        if (den > 1e-18)
                        {
                            double hNew = num / den;
                            if (hNew < 0.0)
                            {
                                hNew = -hNew;
                                for (int k = 0; k < rank; k++)
                                    uSigns[rowOff + k] = (sbyte)(-uSigns[rowOff + k]);
                            }
                            h[i] = hNew;
                        }

                        return scratch;
                    },
                    scratch =>
                    {
                        ArrayPool<float>.Shared.Return(scratch.Prod);
                        ArrayPool<float>.Shared.Return(scratch.RowSign);
                    });

                // 3. Build A[i, k] = h[i] * ell[k] * U_sign[i, k]
                Parallel.For(0, rows, i =>
                {
                    double hi = h[i];
                    int rowOff = i * rank;
                    for (int k = 0; k < rank; k++)
                        aMat[rowOff + k] = (float)(hi * ell[k] * uSigns[rowOff + k]);
                });

                // Compute AtW = A^T * W [rank x cols] and GA = A^T * A [rank x rank]
                ComputeAtWAndGram(backend, wHost, wGpu, aMat, dA, dAtW, dGA, rows, cols, rank, atW, ga);

                // 4. Parallel incremental binary coordinate descent on V_sign[k, j] + exact closed-form col scales g[j]
                float[] vSignT = ArrayPool<float>.Shared.Rent(checked(cols * rank));
                float[] atWT = ArrayPool<float>.Shared.Rent(checked(cols * rank));
                try
                {
                    Parallel.For(0, cols, j =>
                    {
                        int dstOff = j * rank;
                        for (int k = 0; k < rank; k++)
                        {
                            int srcIdx = k * cols + j;
                            vSignT[dstOff + k] = vSigns[srcIdx];
                            atWT[dstOff + k] = atW[srcIdx];
                        }
                    });

                    Parallel.For(
                        0,
                        cols,
                        () => ArrayPool<float>.Shared.Rent(rank),
                        (j, _, prod) =>
                        {
                            double gj = g[j];
                            int rowOff = j * rank;
                            Span<float> vSpan = vSignT.AsSpan(rowOff, rank);
                            ReadOnlySpan<float> atwSpan = atWT.AsSpan(rowOff, rank);
                            Span<float> prodSpan = prod.AsSpan(0, rank);

                            for (int k = 0; k < rank; k++)
                                prod[k] = TensorPrimitives.Dot(vSpan, ga.AsSpan(k * rank, rank));

                            if (gj > 1e-12)
                            {
                                float gjF = (float)gj;
                                for (int k = 0; k < rank; k++)
                                {
                                    float oldSign = vSpan[k];
                                    int gaRow = k * rank;
                                    float predOther = prod[k] - oldSign * ga[gaRow + k];
                                    float score = atwSpan[k] - gjF * predOther;
                                    float newSign = score >= 0.0f ? 1.0f : -1.0f;
                                    if (newSign != oldSign)
                                    {
                                        vSpan[k] = newSign;
                                        vSigns[k * cols + j] = (sbyte)newSign;
                                        float delta = newSign - oldSign;
                                        TensorPrimitives.MultiplyAdd(ga.AsSpan(gaRow, rank), delta, prodSpan, prodSpan);
                                    }
                                }
                            }

                            double num = TensorPrimitives.Dot(vSpan, atwSpan);
                            double den = TensorPrimitives.Dot(vSpan, prodSpan);

                            if (den > 1e-18)
                            {
                                double gNew = num / den;
                                if (gNew < 0.0)
                                {
                                    gNew = -gNew;
                                    for (int k = 0; k < rank; k++)
                                        vSigns[k * cols + j] = (sbyte)(-vSigns[k * cols + j]);
                                }
                                g[j] = gNew;
                            }

                            return prod;
                        },
                        prod => ArrayPool<float>.Shared.Return(prod));
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(vSignT);
                    ArrayPool<float>.Shared.Return(atWT);
                }

                PackSigns(uSigns, rows, rank, uStride, uBits);
                PackSigns(vSigns, rank, cols, vStride, vBits);
                var candidate = PackWithBalancedScales(rows, cols, rank, uBits, vBits, h, g, ell);
                double candErrSq = EvaluatePathErrorSq(wHost, candidate, rows, cols);

                if (candErrSq < bestErrSq)
                {
                    bestErrSq = candErrSq;
                    bestUBits = (ulong[])candidate.UBits.Clone();
                    bestVBits = (ulong[])candidate.VBits.Clone();
                    Array.Copy(h, bestH, rows);
                    Array.Copy(g, bestG, cols);
                    Array.Copy(ell, bestEll, rank);
                }
                else
                {
                    // Strict monotonic guard: stop ADMM if FP16 rounding/quantization plateau is reached.
                    break;
                }
            }
        }
        finally
        {
            ownedWGpu?.Dispose();
        }

        return PackWithBalancedScales(rows, cols, rank, bestUBits, bestVBits, bestH, bestG, bestEll);
    }

    private static void ComputeWBtAndGram(
        ILittleBitBackend? backend,
        float[] wHost,
        IGpuTensorBuffer? wGpu,
        float[] bMat,
        IGpuTensorBuffer? dB,
        IGpuTensorBuffer? dWBt,
        IGpuTensorBuffer? dGB,
        int rows,
        int cols,
        int rank,
        float[] wBtOut,
        float[] gbOut)
    {
        if (backend != null && wGpu != null && dB != null && dWBt != null && dGB != null)
        {
            using var dBUpload = backend.UploadFloatBuffer(bMat);
            backend.BeginCommandList();
            backend.DispatchTiledGemm(wGpu, dBUpload, dWBt, rows, rank, cols, transB: true);
            backend.DispatchTiledGemm(dBUpload, dBUpload, dGB, rank, rank, cols, transB: true);
            backend.EndAndSubmit(wait: true);
            backend.DownloadFloats(dWBt, wBtOut);
            backend.DownloadFloats(dGB, gbOut);
            return;
        }

        SvdMath.ParallelSimdGemmNT(wHost, rows, cols, bMat, rank, wBtOut);

        Parallel.For(0, rank, p =>
        {
            ReadOnlySpan<float> bP = bMat.AsSpan(p * cols, cols);
            for (int q = p; q < rank; q++)
            {
                float dot = TensorPrimitives.Dot(bP, bMat.AsSpan(q * cols, cols));
                gbOut[p * rank + q] = dot;
                gbOut[q * rank + p] = dot;
            }
        });
    }

    private static void ComputeAtWAndGram(
        ILittleBitBackend? backend,
        float[] wHost,
        IGpuTensorBuffer? wGpu,
        float[] aMat,
        IGpuTensorBuffer? dA,
        IGpuTensorBuffer? dAtW,
        IGpuTensorBuffer? dGA,
        int rows,
        int cols,
        int rank,
        float[] atWOut,
        float[] gaOut)
    {
        if (backend != null && wGpu != null && dA != null && dAtW != null && dGA != null)
        {
            using var dAUpload = backend.UploadFloatBuffer(aMat);
            backend.BeginCommandList();
            backend.DispatchTiledGemm(dAUpload, wGpu, dAtW, rank, cols, rows, transA: true);
            backend.DispatchTiledGemm(dAUpload, dAUpload, dGA, rank, rank, rows, transA: true);
            backend.EndAndSubmit(wait: true);
            backend.DownloadFloats(dAtW, atWOut);
            backend.DownloadFloats(dGA, gaOut);
            return;
        }

        SvdMath.ParallelSimdGemmTN(aMat, rows, rank, wHost, cols, atWOut);

        float[] aT = ArrayPool<float>.Shared.Rent(checked(rank * rows));
        try
        {
            Parallel.For(0, rank, k =>
            {
                int dstOff = k * rows;
                for (int i = 0; i < rows; i++)
                    aT[dstOff + i] = aMat[i * rank + k];
            });

            Parallel.For(0, rank, p =>
            {
                ReadOnlySpan<float> aP = aT.AsSpan(p * rows, rows);
                for (int q = p; q < rank; q++)
                {
                    float dot = TensorPrimitives.Dot(aP, aT.AsSpan(q * rows, rows));
                    gaOut[p * rank + q] = dot;
                    gaOut[q * rank + p] = dot;
                }
            });
        }
        finally
        {
            ArrayPool<float>.Shared.Return(aT);
        }
    }

    private static double EvaluatePathErrorSq(float[] wHost, LittleBit2Path path, int rows, int cols)
    {
        float[] wHat = new float[checked(rows * cols)];
        LittleBit2Quantizer.Dequantize(new LittleBit2Tensor(rows, cols, path), wHat);
        object lockObj = new();
        double totalErrSq = 0.0;
        Parallel.For(0, rows,
            () => (Sum: 0.0, Diff: ArrayPool<float>.Shared.Rent(cols)),
            (r, _, state) =>
            {
                int off = r * cols;
                Span<float> diffSpan = state.Diff.AsSpan(0, cols);
                TensorPrimitives.Subtract(wHost.AsSpan(off, cols), wHat.AsSpan(off, cols), diffSpan);
                state.Sum += TensorPrimitives.SumOfSquares(diffSpan);
                return state;
            },
            state =>
            {
                ArrayPool<float>.Shared.Return(state.Diff);
                lock (lockObj) totalErrSq += state.Sum;
            });
        return totalErrSq;
    }

    private static LittleBit2Tensor ApplyInverseColumnScales(LittleBit2Tensor tensor, float[]? columnScales)
    {
        if (columnScales == null)
            return tensor;

        return LittleBit2Quantizer.ApplyInverseColumnScales(tensor, columnScales);
    }

    private static LittleBit2Path PackWithBalancedScales(
        int rows,
        int cols,
        int rank,
        ulong[] uBits,
        ulong[] vBits,
        double[] h,
        double[] g,
        double[] ell)
    {
        Half[] rowScales = new Half[rows];
        Half[] colScales = new Half[cols];
        Half[] latentScales = new Half[rank];

        double maxH = MaxPositive(h);
        double maxL = MaxPositive(ell);
        double maxG = MaxPositive(g);

        if (maxH > 0.0 && maxL > 0.0 && maxG > 0.0 &&
            double.IsFinite(maxH) && double.IsFinite(maxL) && double.IsFinite(maxG))
        {
            double logProd = Math.Log(maxH) + Math.Log(maxL) + Math.Log(maxG);
            if (double.IsFinite(logProd))
            {
                double logC = logProd / 3.0;
                double alpha = Math.Exp(logC - Math.Log(maxH));
                double beta = Math.Exp(logC - Math.Log(maxG));
                double gamma = Math.Exp(logC - Math.Log(maxL));

                if (double.IsFinite(alpha) && double.IsFinite(beta) && double.IsFinite(gamma))
                {
                    ConvertToHalfClamped(h, alpha, rowScales);
                    ConvertToHalfClamped(g, beta, colScales);
                    ConvertToHalfClamped(ell, gamma, latentScales);
                }
            }
        }

        return new LittleBit2Path(rows, cols, rank, uBits, vBits, rowScales, colScales, latentScales);
    }

    private static void BuildSymmetricFactorsFromProjected(
        double[] uLeft, int m, int uLeftCols,
        double[] uHat, int uHatCols,
        double[] sigma,
        double[] vRight, int n, int vRightCols,
        double[] vHat, int vHatCols,
        int r,
        out float[] aRowMajor,
        out float[] bRowMajor)
    {
        double[] sqrtS = new double[r];
        for (int c = 0; c < r; c++) sqrtS[c] = Math.Sqrt(Math.Max(0.0, sigma[c]));

        // U_r = uLeft [m x k] * uHat [k x r]
        double[] aLocal = new double[checked(m * r)];
        float[] aRes = new float[checked(m * r)];
        Parallel.For(0, m, i =>
        {
            int lRow = i * uLeftCols;
            int aRow = i * r;
            for (int t = 0; t < uLeftCols; t++)
            {
                double lit = uLeft[lRow + t];
                if (lit == 0.0) continue;
                int hRow = t * uHatCols;
                for (int c = 0; c < r; c++)
                    aLocal[aRow + c] += lit * uHat[hRow + c] * sqrtS[c];
            }
            for (int c = 0; c < r; c++)
                aRes[aRow + c] = (float)aLocal[aRow + c];
        });
        aRowMajor = aRes;

        // V_r = vRight [n x k] * vHat [k x r]; B_r = diag(sqrtS) * V_r^T [r x n]
        float[] bRes = new float[checked(r * n)];
        Parallel.For(0, n, j =>
        {
            int rRow = j * vRightCols;
            Span<double> tmp = r <= 512 ? stackalloc double[r] : new double[r];
            tmp.Clear();
            for (int t = 0; t < vRightCols; t++)
            {
                double rjt = vRight[rRow + t];
                if (rjt == 0.0) continue;
                int hRow = t * vHatCols;
                for (int c = 0; c < r; c++)
                    tmp[c] += rjt * vHat[hRow + c] * sqrtS[c];
            }
            for (int c = 0; c < r; c++)
                bRes[c * n + j] = (float)tmp[c];
        });
        bRowMajor = bRes;
    }

    private static void BuildSymmetricFactorsFromProjected(
        float[] uLeft, int m, int uLeftCols,
        double[] uHat, int uHatCols,
        double[] sigma,
        double[] vRight, int n, int vRightCols,
        double[] vHat, int vHatCols,
        int r,
        out float[] aRowMajor,
        out float[] bRowMajor)
    {
        double[] uLeftD = new double[uLeft.Length];
        for (int i = 0; i < uLeft.Length; i++) uLeftD[i] = uLeft[i];
        BuildSymmetricFactorsFromProjected(uLeftD, m, uLeftCols, uHat, uHatCols, sigma, vRight, n, vRightCols, vHat, vHatCols, r, out aRowMajor, out bRowMajor);
    }

    private static void BuildSymmetricFactorsFromProjected(
        double[] uLeft, int m, int uLeftCols,
        double[] uHat, int uHatCols,
        double[] sigma,
        float[] vRight, int n, int vRightCols,
        double[] vHat, int vHatCols,
        int r,
        out float[] aRowMajor,
        out float[] bRowMajor)
    {
        double[] vRightD = new double[vRight.Length];
        for (int i = 0; i < vRight.Length; i++) vRightD[i] = vRight[i];
        BuildSymmetricFactorsFromProjected(uLeft, m, uLeftCols, uHat, uHatCols, sigma, vRightD, n, vRightCols, vHat, vHatCols, r, out aRowMajor, out bRowMajor);
    }

    private static double ComputeRelativeFrobeniusError(ReadOnlySpan<float> orig, LittleBit2Tensor encoded, int rows, int cols)
    {
        float[] recon = new float[checked(rows * cols)];
        LittleBit2Quantizer.Dequantize(encoded, recon);
        double diffSq = 0.0;
        double origSq = 0.0;
        float[] diffBuf = ArrayPool<float>.Shared.Rent(cols);
        try
        {
            Span<float> diffSpan = diffBuf.AsSpan(0, cols);
            for (int r = 0; r < rows; r++)
            {
                int off = r * cols;
                ReadOnlySpan<float> origRow = orig.Slice(off, cols);
                TensorPrimitives.Subtract(origRow, recon.AsSpan(off, cols), diffSpan);
                diffSq += TensorPrimitives.SumOfSquares(diffSpan);
                origSq += TensorPrimitives.SumOfSquares(origRow);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(diffBuf);
        }
        return origSq > 0.0 ? Math.Sqrt(diffSq / origSq) : 0.0;
    }

    private static void UnpackSigns(ulong[] bits, int rows, int cols, int stride, sbyte[] dst)
    {
        Parallel.For(0, rows, r =>
        {
            int srcOff = r * stride;
            int dstOff = r * cols;
            for (int c = 0; c < cols; c++)
                dst[dstOff + c] = ((bits[srcOff + (c >> 6)] >> (c & 63)) & 1UL) != 0UL ? (sbyte)1 : (sbyte)-1;
        });
    }

    private static void PackSigns(sbyte[] signs, int rows, int cols, int stride, ulong[] dst)
    {
        Array.Clear(dst);
        Parallel.For(0, rows, r =>
        {
            int srcOff = r * cols;
            int dstOff = r * stride;
            for (int c = 0; c < cols; c++)
            {
                if (signs[srcOff + c] > 0)
                    dst[dstOff + (c >> 6)] |= 1UL << (c & 63);
            }
        });
    }

    private static float[] TransposeFloat(float[] src, int rows, int cols)
    {
        float[] dst = new float[src.Length];
        for (int i = 0; i < rows; i++)
        {
            int rOff = i * cols;
            for (int j = 0; j < cols; j++)
                dst[j * rows + i] = src[rOff + j];
        }
        return dst;
    }

    private static double[] TransposeDouble(double[] src, int rows, int cols)
    {
        double[] dst = new double[src.Length];
        for (int i = 0; i < rows; i++)
        {
            int rOff = i * cols;
            for (int j = 0; j < cols; j++)
                dst[j * rows + i] = src[rOff + j];
        }
        return dst;
    }

    private static float[] ToFloatArray(double[] src)
    {
        float[] dst = new float[src.Length];
        for (int i = 0; i < src.Length; i++) dst[i] = (float)src[i];
        return dst;
    }

    private static double MaxPositive(double[] values)
    {
        double max = 0.0;
        for (int i = 0; i < values.Length; i++)
            if (values[i] > max) max = values[i];
        return max;
    }

    private static void ConvertToHalfClamped(double[] src, double multiplier, Half[] dst)
    {
        const double maxHalf = 65504.0;
        for (int i = 0; i < src.Length; i++)
        {
            double scaled = Math.Clamp(src[i] * multiplier, 0.0, maxHalf);
            dst[i] = (Half)scaled;
        }
    }
}
