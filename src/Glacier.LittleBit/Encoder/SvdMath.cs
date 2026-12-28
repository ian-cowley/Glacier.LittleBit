namespace Glacier.LittleBit.Encoder;

using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading;
using System.Threading.Tasks;
#if GLACIER_QUANT_LOCAL
using Glacier.Quant.Kernels;
#endif

/// <summary>
/// Clean double-precision linear algebra primitives for compact GPU-accelerated SVD,
/// twice-iterated Modified Gram-Schmidt QR, Joint-ITQ Procrustes rotation, and Dual-SVID rank-1 factorization.
/// </summary>
internal static class SvdMath
{
    internal struct SplitMix64
    {
        private ulong _state;
        private bool _hasSpare;
        private double _spare;

        public SplitMix64(int seed)
        {
            _state = unchecked((ulong)seed) + 0x9E3779B97F4A7C15UL;
            _hasSpare = false;
            _spare = 0.0;
        }

        public ulong NextUInt64()
        {
            _state += 0x9E3779B97F4A7C15UL;
            ulong z = _state;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            return z ^ (z >> 31);
        }

        public double NextUniform() => (NextUInt64() >> 11) * (1.0 / 9007199254740992.0);

        public double NextStandardNormal()
        {
            if (_hasSpare)
            {
                _hasSpare = false;
                return _spare;
            }
            double u1 = Math.Max(NextUniform(), 1e-16);
            double u2 = NextUniform();
            double mag = Math.Sqrt(-2.0 * Math.Log(u1));
            double angle = 2.0 * Math.PI * u2;
            _spare = mag * Math.Sin(angle);
            _hasSpare = true;
            return mag * Math.Cos(angle);
        }
    }

    internal static void FillStandardNormal(float[] dst, int seed)
    {
        if (dst.Length < 16_384)
        {
            var rng = new SplitMix64(seed);
            for (int i = 0; i < dst.Length; i++)
                dst[i] = (float)rng.NextStandardNormal();
            return;
        }

        const ulong gamma = 0x9E3779B97F4A7C15UL;
        const double inv2Pow53 = 1.0 / 9007199254740992.0;
        ulong baseState = unchecked((ulong)seed) + gamma;
        int pairCount = (dst.Length + 1) >> 1;

        Parallel.ForEach(System.Collections.Concurrent.Partitioner.Create(0, pairCount), range =>
        {
            ulong s = baseState + (ulong)range.Item1 * 2UL * gamma;
            for (int p = range.Item1; p < range.Item2; p++)
            {
                s += gamma;
                ulong z1 = s;
                z1 = (z1 ^ (z1 >> 30)) * 0xBF58476D1CE4E5B9UL;
                z1 = (z1 ^ (z1 >> 27)) * 0x94D049BB133111EBUL;
                double u1 = Math.Max(((z1 ^ (z1 >> 31)) >> 11) * inv2Pow53, 1e-16);

                s += gamma;
                ulong z2 = s;
                z2 = (z2 ^ (z2 >> 30)) * 0xBF58476D1CE4E5B9UL;
                z2 = (z2 ^ (z2 >> 27)) * 0x94D049BB133111EBUL;
                double u2 = ((z2 ^ (z2 >> 31)) >> 11) * inv2Pow53;

                double mag = Math.Sqrt(-2.0 * Math.Log(u1));
                double angle = 2.0 * Math.PI * u2;
                int idx = p * 2;
                dst[idx] = (float)(mag * Math.Cos(angle));
                if (idx + 1 < dst.Length)
                    dst[idx + 1] = (float)(mag * Math.Sin(angle));
            }
        });
    }

    internal static void OrthonormalizeRowMajorColumnsInPlace(float[] matrixRowMajor, int rows, int cols)
    {
#if GLACIER_QUANT_LOCAL
        int total = checked(rows * cols);
        double[] rowMajorD = ArrayPool<double>.Shared.Rent(total);
        try
        {
            for (int i = 0; i < total; i++)
                rowMajorD[i] = matrixRowMajor[i];

            LittleBit2Svd.OrthonormalizeRowMajorColumns(rowMajorD, rows, cols);

            for (int i = 0; i < total; i++)
                matrixRowMajor[i] = (float)rowMajorD[i];
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rowMajorD);
        }
#else
        double[] colMajor = ArrayPool<double>.Shared.Rent(checked(rows * cols));
        try
        {
            for (int i = 0; i < rows; i++)
            {
                int rowOff = i * cols;
                for (int j = 0; j < cols; j++)
                    colMajor[j * rows + i] = matrixRowMajor[rowOff + j];
            }

            OrthonormalizeColumns(colMajor, rows, cols, rUpperRowMajor: null);

            for (int i = 0; i < rows; i++)
            {
                int rowOff = i * cols;
                for (int j = 0; j < cols; j++)
                    matrixRowMajor[rowOff + j] = (float)colMajor[j * rows + i];
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colMajor);
        }
#endif
    }

    /// <summary>
    /// Computes thin QR factorization <c>A = Q * R</c> of row-major <c>A [rows x cols]</c> (<c>rows >= cols</c>)
    /// via twice-iterated Modified Gram-Schmidt, returning row-major <c>Q [rows x cols]</c> and <c>R [cols x cols]</c>.
    /// </summary>
    internal static void ThinQrRowMajor(float[] matrixRowMajor, int rows, int cols, out double[] qRowMajor, out double[] rRowMajor)
    {
        double[] colMajor = ArrayPool<double>.Shared.Rent(checked(rows * cols));
        rRowMajor = new double[checked(cols * cols)];
        try
        {
            for (int i = 0; i < rows; i++)
            {
                int rowOff = i * cols;
                for (int j = 0; j < cols; j++)
                    colMajor[j * rows + i] = matrixRowMajor[rowOff + j];
            }

            OrthonormalizeColumns(colMajor, rows, cols, rRowMajor);

            qRowMajor = new double[checked(rows * cols)];
            for (int i = 0; i < rows; i++)
            {
                int rowOff = i * cols;
                for (int j = 0; j < cols; j++)
                    qRowMajor[rowOff + j] = colMajor[j * rows + i];
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(colMajor);
        }
    }

    internal static void OrthonormalizeColumns(double[] colMajor, int rows, int cols, double[]? rUpperRowMajor)
    {
#if GLACIER_QUANT_LOCAL
        if (rUpperRowMajor == null)
        {
            LittleBit2Svd.OrthonormalizeColumns(colMajor, rows, cols);
            return;
        }
#endif
        if (rUpperRowMajor != null)
            Array.Clear(rUpperRowMajor, 0, cols * cols);

        for (int j = 0; j < cols; j++)
        {
            int colJ = j * rows;
            for (int pass = 0; pass < 2; pass++)
            {
                for (int i = 0; i < j; i++)
                {
                    int colI = i * rows;
                    double dot = Dot(colMajor, colI, colJ, rows);
                    if (rUpperRowMajor != null)
                        rUpperRowMajor[i * cols + j] += dot;
                    Axpy(-dot, colMajor, colI, colJ, rows);
                }
            }

            double norm = Math.Sqrt(NormSq(colMajor, colJ, rows));
            if (norm <= 1e-14)
            {
                if (rUpperRowMajor != null)
                    rUpperRowMajor[j * cols + j] = 0.0;

                for (int s = 0; s < rows; s++)
                {
                    Array.Clear(colMajor, colJ, rows);
                    colMajor[colJ + s] = 1.0;
                    for (int pass = 0; pass < 2; pass++)
                    {
                        for (int i = 0; i < j; i++)
                        {
                            int colI = i * rows;
                            double dot = Dot(colMajor, colI, colJ, rows);
                            Axpy(-dot, colMajor, colI, colJ, rows);
                        }
                    }
                    double nrm = Math.Sqrt(NormSq(colMajor, colJ, rows));
                    if (nrm > 1e-10)
                    {
                        Scale(colMajor, colJ, rows, 1.0 / nrm);
                        break;
                    }
                }
            }
            else
            {
                if (rUpperRowMajor != null)
                    rUpperRowMajor[j * cols + j] = norm;
                Scale(colMajor, colJ, rows, 1.0 / norm);
            }
        }
    }

    internal static double[] CreateRandomOrthogonal(int size, int seed)
    {
#if GLACIER_QUANT_LOCAL
        return LittleBit2Svd.CreateRandomOrthogonal(size, seed);
#else
        if (size == 1) return [1.0];
        int total = checked(size * size);
        double[] g = new double[total];
        double[] q = new double[total];
        var rng = new SplitMix64(seed);
        for (int i = 0; i < total; i++) g[i] = rng.NextStandardNormal();
        for (int j = 0; j < size; j++) q[j * size + j] = 1.0;

        double[] v = new double[size];
        for (int k = 0; k < size - 1; k++)
        {
            int len = size - k;
            int colK = k * size;
            double normSq = 0.0;
            for (int i = 0; i < len; i++) { double x = g[colK + k + i]; normSq += x * x; }
            double norm = Math.Sqrt(normSq);
            if (norm <= 1e-30) continue;

            double gkk = g[colK + k];
            double alpha = gkk >= 0.0 ? -norm : norm;
            v[0] = gkk - alpha;
            for (int i = 1; i < len; i++) v[i] = g[colK + k + i];
            double vNormSq = normSq - gkk * gkk + v[0] * v[0];
            if (vNormSq <= 1e-30) continue;
            double beta = 2.0 / vNormSq;

            for (int j = k; j < size; j++)
            {
                int colJ = j * size + k;
                double dot = 0.0;
                for (int i = 0; i < len; i++) dot += v[i] * g[colJ + i];
                double sc = beta * dot;
                for (int i = 0; i < len; i++) g[colJ + i] -= sc * v[i];
            }

            for (int row = 0; row < size; row++)
            {
                double dot = 0.0;
                for (int i = 0; i < len; i++) dot += q[(k + i) * size + row] * v[i];
                double sc = beta * dot;
                for (int i = 0; i < len; i++) q[(k + i) * size + row] -= sc * v[i];
            }
        }

        bool needsFallback = false;
        for (int k = 0; k < size; k++)
        {
            double diag = g[k * size + k];
            if (Math.Abs(diag) <= 1e-14) needsFallback = true;
            if (diag < 0.0)
            {
                int colK = k * size;
                for (int r = 0; r < size; r++) q[colK + r] = -q[colK + r];
            }
        }
        if (needsFallback) OrthonormalizeColumns(q, size, size, null);

        double[] rMat = new double[total];
        for (int i = 0; i < size; i++)
            for (int j = 0; j < size; j++)
                rMat[i * size + j] = q[j * size + i];
        return rMat;
#endif
    }

    internal static void ExactSvdSquareOrTall(
        ReadOnlySpan<double> aRowMajor,
        int m,
        int n,
        out double[] uRowMajor,
        out double[] singularValues,
        out double[] vRowMajor)
    {
        // LittleBit2Svd.ExactSvd uses single-threaded 1-sided Hestenes-Jacobi (optimal for n < 256);
        // keep multi-threaded Golub-Kahan bidiagonal QR for large matrices (e.g., JointITQ rank=1134).
        if (m >= n && n >= 256 &&
            TryBidiagonalSvdSquareOrTall(aRowMajor, m, n, out uRowMajor, out singularValues, out vRowMajor))
        {
            return;
        }
#if GLACIER_QUANT_LOCAL
        LittleBit2Svd.ExactSvd(aRowMajor, m, n, out uRowMajor, out singularValues, out vRowMajor);
#else
        if (m >= n && n >= 64 &&
            TryBidiagonalSvdSquareOrTall(aRowMajor, m, n, out uRowMajor, out singularValues, out vRowMajor))
        {
            return;
        }
        int wLen = checked(m * n);
        int vLen = checked(n * n);
        double[] wCol = new double[wLen];
        double[] vCol = new double[vLen];
        double[] colNormSq = new double[n];

        for (int i = 0; i < m; i++)
        {
            int rowOff = i * n;
            for (int j = 0; j < n; j++)
                wCol[j * m + i] = aRowMajor[rowOff + j];
        }

        for (int j = 0; j < n; j++)
        {
            vCol[j * n + j] = 1.0;
            colNormSq[j] = NormSq(wCol, j * m, m);
        }

        const double tol = 1e-11;
        const int maxSweeps = 45;
        int nPad = (n & 1) == 0 ? n : n + 1;
        int[] pairOrder = new int[nPad];
        for (int i = 0; i < nPad; i++) pairOrder[i] = i;

        if (n >= 128)
        {
            int half = nPad >> 1;
            int workers = Math.Clamp(Environment.ProcessorCount, 2, Math.Min(8, half));
            using var barrier = new Barrier(workers);
            int rotatedFlag = 0;
            int globalStop = 0;

            void WorkerLoop(int workerId)
            {
                int startPair = workerId * half / workers;
                int endPair = (workerId + 1) * half / workers;
                for (int sweep = 0; sweep < maxSweeps; sweep++)
                {
                    for (int round = 0; round < nPad - 1; round++)
                    {
                        int localRotated = 0;
                        for (int pairIdx = startPair; pairIdx < endPair; pairIdx++)
                        {
                            int a = pairOrder[pairIdx];
                            int b = pairOrder[nPad - 1 - pairIdx];
                            if (a >= n || b >= n) continue;
                            int p = a < b ? a : b;
                            int q = a < b ? b : a;
                            if (RotateJacobiPair(wCol, vCol, colNormSq, m, n, p, q, tol))
                                localRotated = 1;
                        }

                        if (localRotated != 0)
                            Volatile.Write(ref rotatedFlag, 1);

                        barrier.SignalAndWait();

                        if (workerId == 0)
                        {
                            int last = pairOrder[nPad - 1];
                            for (int k = nPad - 1; k >= 2; k--)
                                pairOrder[k] = pairOrder[k - 1];
                            pairOrder[1] = last;

                            if (round == nPad - 2)
                            {
                                if (Volatile.Read(ref rotatedFlag) == 0)
                                    Volatile.Write(ref globalStop, 1);
                                Volatile.Write(ref rotatedFlag, 0);
                            }
                        }

                        barrier.SignalAndWait();
                    }

                    if (Volatile.Read(ref globalStop) != 0)
                        break;
                }
            }

            var threads = new Thread[workers - 1];
            for (int w = 1; w < workers; w++)
            {
                int wid = w;
                threads[w - 1] = new Thread(() => WorkerLoop(wid)) { IsBackground = true };
                threads[w - 1].Start();
            }
            WorkerLoop(0);
            for (int w = 0; w < threads.Length; w++)
                threads[w].Join();
        }
        else
        {
            for (int sweep = 0; sweep < maxSweeps; sweep++)
            {
                int rotatedFlag = 0;
                for (int round = 0; round < nPad - 1; round++)
                {
                    int half = nPad >> 1;
                    if (n >= 64)
                    {
                        Parallel.For(0, half, pairIdx =>
                        {
                            int a = pairOrder[pairIdx];
                            int b = pairOrder[nPad - 1 - pairIdx];
                            if (a >= n || b >= n) return;
                            int p = a < b ? a : b;
                            int q = a < b ? b : a;
                            if (RotateJacobiPair(wCol, vCol, colNormSq, m, n, p, q, tol))
                                Volatile.Write(ref rotatedFlag, 1);
                        });
                    }
                    else
                    {
                        for (int pairIdx = 0; pairIdx < half; pairIdx++)
                        {
                            int a = pairOrder[pairIdx];
                            int b = pairOrder[nPad - 1 - pairIdx];
                            if (a >= n || b >= n) continue;
                            int p = a < b ? a : b;
                            int q = a < b ? b : a;
                            if (RotateJacobiPair(wCol, vCol, colNormSq, m, n, p, q, tol))
                                rotatedFlag = 1;
                        }
                    }

                    // Circle-method rotation keeping pairOrder[0] fixed.
                    int last = pairOrder[nPad - 1];
                    for (int k = nPad - 1; k >= 2; k--)
                        pairOrder[k] = pairOrder[k - 1];
                    pairOrder[1] = last;
                }
                if (rotatedFlag == 0) break;
            }
        }

        int[] order = new int[n];
        singularValues = new double[n];
        for (int j = 0; j < n; j++)
        {
            order[j] = j;
            singularValues[j] = Math.Sqrt(Math.Max(0.0, colNormSq[j]));
        }
        Array.Sort(singularValues, order, Comparer<double>.Create((a, b) => b.CompareTo(a)));

        vRowMajor = new double[vLen];
        for (int k = 0; k < n; k++)
        {
            int srcCol = order[k] * n;
            for (int i = 0; i < n; i++)
                vRowMajor[i * n + k] = vCol[srcCol + i];
        }

        double[] uCol = new double[wLen];
        double sigmaThresh = singularValues[0] > 0.0 ? 1e-14 * singularValues[0] : 0.0;
        bool hasNull = false;

        for (int k = 0; k < n; k++)
        {
            double sk = singularValues[k];
            if (sk > sigmaThresh && sk > 0.0)
            {
                int srcCol = order[k] * m;
                int dstCol = k * m;
                double invS = 1.0 / sk;
                for (int i = 0; i < m; i++)
                    uCol[dstCol + i] = wCol[srcCol + i] * invS;
            }
            else
            {
                hasNull = true;
            }
        }

        if (hasNull)
        {
            for (int k = 0; k < n; k++)
            {
                double sk = singularValues[k];
                if (sk > sigmaThresh && sk > 0.0) continue;
                int colK = k * m;
                for (int s = 0; s < m; s++)
                {
                    Array.Clear(uCol, colK, m);
                    uCol[colK + s] = 1.0;
                    for (int pass = 0; pass < 2; pass++)
                    {
                        for (int i = 0; i < k; i++)
                        {
                            double d = Dot(uCol, i * m, colK, m);
                            Axpy(-d, uCol, i * m, colK, m);
                        }
                    }
                    double nrm = Math.Sqrt(NormSq(uCol, colK, m));
                    if (nrm > 1e-10)
                    {
                        Scale(uCol, colK, m, 1.0 / nrm);
                        break;
                    }
                }
            }
        }

        uRowMajor = new double[wLen];
        for (int i = 0; i < m; i++)
        {
            int rowOff = i * n;
            for (int k = 0; k < n; k++)
                uRowMajor[rowOff + k] = uCol[k * m + i];
        }
#endif
    }

    internal static void RankOneNonNegativeSvd(
        ReadOnlySpan<double> absMatrixRowMajor,
        int m,
        int n,
        int maxIterations,
        out double[] uVec,
        out double[] vVec)
    {
#if GLACIER_QUANT_LOCAL
        LittleBit2Svd.RankOneNonNegativeSvd(absMatrixRowMajor, m, n, maxIterations, out uVec, out vVec);
#else
        uVec = new double[m];
        vVec = new double[n];

        double frobSq = 0.0;
        for (int i = 0; i < absMatrixRowMajor.Length; i++)
        {
            double val = absMatrixRowMajor[i];
            frobSq += val * val;
        }
        if (Math.Sqrt(frobSq) <= 1e-15) return;

        double[] u = new double[m];
        double[] v = new double[n];
        double[] vNext = new double[n];
        double initV = 1.0 / Math.Sqrt(n);
        for (int j = 0; j < n; j++) v[j] = initV;

        bool useParallel = (long)m * n >= 65_536;
        double[]? absArr = useParallel ? ArrayPool<double>.Shared.Rent(absMatrixRowMajor.Length) : null;
        try
        {
            if (absArr != null)
                absMatrixRowMajor.CopyTo(absArr);

            for (int iter = 0; iter < maxIterations; iter++)
            {
                double uNormSq = 0.0;
                if (absArr != null)
                {
                    Parallel.For(0, m, i =>
                    {
                        u[i] = TensorPrimitives.Dot(absArr.AsSpan(i * n, n), v.AsSpan());
                    });
                    uNormSq = TensorPrimitives.SumOfSquares(u);
                    double uNormPar = Math.Sqrt(uNormSq);
                    if (uNormPar <= 1e-30) return;
                    Scale(u, 0, m, 1.0 / uNormPar);

                    Array.Clear(vNext);
                    Parallel.For(0, n, j =>
                    {
                        double sum = 0.0;
                        for (int i = 0; i < m; i++)
                            sum += absArr[i * n + j] * u[i];
                        vNext[j] = sum;
                    });
                }
                else
                {
                    for (int i = 0; i < m; i++)
                    {
                        double sum = TensorPrimitives.Dot(absMatrixRowMajor.Slice(i * n, n), v.AsSpan());
                        u[i] = sum;
                        uNormSq += sum * sum;
                    }
                    double uNorm = Math.Sqrt(uNormSq);
                    if (uNorm <= 1e-30) return;
                    Scale(u, 0, m, 1.0 / uNorm);

                    Array.Clear(vNext);
                    for (int i = 0; i < m; i++)
                    {
                        double ui = u[i];
                        if (ui == 0.0) continue;
                        int rowOff = i * n;
                        for (int j = 0; j < n; j++)
                            vNext[j] += absMatrixRowMajor[rowOff + j] * ui;
                    }
                }

                double vNormSq = TensorPrimitives.SumOfSquares(vNext);
                double vNorm = Math.Sqrt(vNormSq);
                if (vNorm <= 1e-30) return;

                double invVNorm = 1.0 / vNorm;
                double diffSq = 0.0;
                for (int j = 0; j < n; j++)
                {
                    double vn = vNext[j] * invVNorm;
                    double d = vn - v[j];
                    diffSq += d * d;
                    v[j] = vn;
                }
                if (diffSq < 1e-20) break;
            }
        }
        finally
        {
            if (absArr != null)
                ArrayPool<double>.Shared.Return(absArr);
        }

        double sigma = 0.0;
        for (int i = 0; i < m; i++)
        {
            int rowOff = i * n;
            double mv = 0.0;
            for (int j = 0; j < n; j++)
                mv += absMatrixRowMajor[rowOff + j] * v[j];
            sigma += u[i] * mv;
        }
        double s0 = Math.Sqrt(Math.Max(0.0, sigma));
        for (int i = 0; i < m; i++) uVec[i] = s0 * u[i];
        for (int j = 0; j < n; j++) vVec[j] = s0 * v[j];
#endif
    }

#if !GLACIER_QUANT_LOCAL
    private static bool RotateJacobiPair(
        double[] wCol,
        double[] vCol,
        double[] colNormSq,
        int m,
        int n,
        int p,
        int q,
        double tol)
    {
        double app = colNormSq[p];
        double aqq = colNormSq[q];
        if (app == 0.0 || aqq == 0.0) return false;

        int pOffW = p * m;
        int qOffW = q * m;
        double apq = Dot(wCol, pOffW, qOffW, m);
        if (Math.Abs(apq) <= tol * Math.Sqrt(app * aqq)) return false;

        double tau = (aqq - app) / (2.0 * apq);
        double t = tau == 0.0 ? 1.0 : Math.CopySign(1.0, tau) / (Math.Abs(tau) + Math.Sqrt(1.0 + tau * tau));
        double c = 1.0 / Math.Sqrt(1.0 + t * t);
        double s = t * c;

        ApplyGivensRotation(wCol, pOffW, qOffW, m, c, s);
        ApplyGivensRotation(vCol, p * n, q * n, n, c, s);

        colNormSq[p] = NormSq(wCol, pOffW, m);
        colNormSq[q] = NormSq(wCol, qOffW, m);
        return true;
    }

    private static void ApplyGivensRotation(double[] data, int pOff, int qOff, int len, double c, double s)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated && len >= Vector<double>.Count)
        {
            var vc = new Vector<double>(c);
            var vs = new Vector<double>(s);
            int limit = len - Vector<double>.Count;
            for (; i <= limit; i += Vector<double>.Count)
            {
                var wp = new Vector<double>(data, pOff + i);
                var wq = new Vector<double>(data, qOff + i);
                (vc * wp - vs * wq).CopyTo(data, pOff + i);
                (vs * wp + vc * wq).CopyTo(data, qOff + i);
            }
        }
        for (; i < len; i++)
        {
            double wp = data[pOff + i];
            double wq = data[qOff + i];
            data[pOff + i] = c * wp - s * wq;
            data[qOff + i] = s * wp + c * wq;
        }
    }
#endif

    private static double Dot(double[] data, int offsetA, int offsetB, int length) =>
        TensorPrimitives.Dot(data.AsSpan(offsetA, length), data.AsSpan(offsetB, length));

    private static double NormSq(double[] data, int offset, int length) =>
        TensorPrimitives.SumOfSquares(data.AsSpan(offset, length));

    private static void Axpy(double alpha, double[] data, int srcOffset, int dstOffset, int length)
    {
        if (alpha == 0.0) return;
        int i = 0;
        if (Vector.IsHardwareAccelerated && length >= Vector<double>.Count)
        {
            var va = new Vector<double>(alpha);
            int limit = length - Vector<double>.Count;
            for (; i <= limit; i += Vector<double>.Count)
            {
                var src = new Vector<double>(data, srcOffset + i);
                var dst = new Vector<double>(data, dstOffset + i);
                (dst + va * src).CopyTo(data, dstOffset + i);
            }
        }
        for (; i < length; i++) data[dstOffset + i] += alpha * data[srcOffset + i];
    }

    private static void Scale(double[] data, int offset, int length, double factor)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated && length >= Vector<double>.Count)
        {
            var vf = new Vector<double>(factor);
            int limit = length - Vector<double>.Count;
            for (; i <= limit; i += Vector<double>.Count)
            {
                var v = new Vector<double>(data, offset + i);
                (v * vf).CopyTo(data, offset + i);
            }
        }
        for (; i < length; i++) data[offset + i] *= factor;
    }

    private static bool TryBidiagonalSvdSquareOrTall(
        ReadOnlySpan<double> aRowMajor,
        int m,
        int n,
        out double[] uRowMajor,
        out double[] singularValues,
        out double[] vRowMajor)
    {
        int wLen = checked(m * n);
        int vLen = checked(n * n);
        double[] bCol = new double[wLen];
        for (int i = 0; i < m; i++)
        {
            int rowOff = i * n;
            for (int j = 0; j < n; j++)
                bCol[j * m + i] = aRowMajor[rowOff + j];
        }

        double[] d = new double[n];
        double[] e = new double[Math.Max(0, n - 1)];
        double[] betaLeft = new double[n];
        double[] betaRight = new double[Math.Max(0, n - 2)];
        double[][] rightVecs = new double[Math.Max(0, n - 2)][];
        double[] uCol = new double[wLen];
        double[] vCol = new double[vLen];

        int workers = Math.Clamp(Environment.ProcessorCount, 2, 8);
        using var barrier = new Barrier(workers);

        // Shared Golub-Kahan batched sweep buffers (reduces barrier syncs by ~64x)
        const int SweepBatch = 64;
        int maxBatchRot = checked(SweepBatch * n);
        double[] sweepCR = ArrayPool<double>.Shared.Rent(maxBatchRot);
        double[] sweepSR = ArrayPool<double>.Shared.Rent(maxBatchRot);
        double[] sweepCL = ArrayPool<double>.Shared.Rent(maxBatchRot);
        double[] sweepSL = ArrayPool<double>.Shared.Rent(maxBatchRot);
        int[] batchKind = new int[SweepBatch]; // 1=chaseLeft(uCol), 2=chaseRight(vCol), 3=gkStep(vCol+uCol)
        int[] batchP = new int[SweepBatch];
        int[] batchQ = new int[SweepBatch];
        int[] batchI = new int[SweepBatch];
        int[] batchOff = new int[SweepBatch];
        int batchCount = 0;
        bool gkConverged = false;
        bool gkStopBatch = false;

        try
        {
            void WorkerLoop(int workerId)
            {
                // 1. Householder Bidiagonalization
                double[] yWork = ArrayPool<double>.Shared.Rent(m);
                try
                {
                    for (int k = 0; k < n; k++)
                    {
                        if (workerId == 0)
                        {
                            int lenL = m - k;
                            int colKOff = k * m + k;
                            if (lenL == 1)
                            {
                                d[k] = bCol[colKOff];
                                betaLeft[k] = 0.0;
                            }
                            else
                            {
                                double x0 = bCol[colKOff];
                                double tailNormSq = NormSq(bCol, colKOff + 1, lenL - 1);
                                if (tailNormSq <= 1e-300)
                                {
                                    d[k] = x0;
                                    betaLeft[k] = 0.0;
                                }
                                else
                                {
                                    double norm = Math.Sqrt(x0 * x0 + tailNormSq);
                                    double alpha = x0 >= 0.0 ? -norm : norm;
                                    double v0 = x0 - alpha;
                                    bCol[colKOff] = 1.0;
                                    Scale(bCol, colKOff + 1, lenL - 1, 1.0 / v0);
                                    betaLeft[k] = 2.0 * (v0 * v0) / (v0 * v0 + tailNormSq);
                                    d[k] = alpha;
                                }
                            }
                        }

                        barrier.SignalAndWait();

                        double betaL = betaLeft[k];
                        if (betaL != 0.0)
                        {
                            int lenL = m - k;
                            int colKOff = k * m + k;
                            int remCols = n - (k + 1);
                            if (remCols > 0)
                            {
                                int jStart = k + 1 + workerId * remCols / workers;
                                int jEnd = k + 1 + (workerId + 1) * remCols / workers;
                                for (int j = jStart; j < jEnd; j++)
                                {
                                    int colJOff = j * m + k;
                                    double dot = Dot(bCol, colKOff, colJOff, lenL);
                                    Axpy(-betaL * dot, bCol, colKOff, colJOff, lenL);
                                }
                            }
                        }

                        barrier.SignalAndWait();

                        if (k < n - 2)
                        {
                            if (workerId == 0)
                            {
                                int lenR = n - (k + 1);
                                double[] rVec = new double[lenR];
                                for (int j = 0; j < lenR; j++)
                                    rVec[j] = bCol[(k + 1 + j) * m + k];

                                double rx0 = rVec[0];
                                double rTailSq = NormSq(rVec, 1, lenR - 1);
                                if (rTailSq <= 1e-300)
                                {
                                    e[k] = rx0;
                                    betaRight[k] = 0.0;
                                }
                                else
                                {
                                    double norm = Math.Sqrt(rx0 * rx0 + rTailSq);
                                    double alpha = rx0 >= 0.0 ? -norm : norm;
                                    double v0 = rx0 - alpha;
                                    rVec[0] = 1.0;
                                    Scale(rVec, 1, lenR - 1, 1.0 / v0);
                                    betaRight[k] = 2.0 * (v0 * v0) / (v0 * v0 + rTailSq);
                                    e[k] = alpha;
                                    rightVecs[k] = rVec;
                                }
                            }

                            barrier.SignalAndWait();

                            double betaR = betaRight[k];
                            if (betaR != 0.0)
                            {
                                int numRows = m - (k + 1);
                                if (numRows > 0)
                                {
                                    double[] rVec = rightVecs[k];
                                    int lenR = rVec.Length;
                                    int rStart = k + 1 + workerId * numRows / workers;
                                    int rEnd = k + 1 + (workerId + 1) * numRows / workers;
                                    int chunkLen = rEnd - rStart;
                                    if (chunkLen > 0)
                                    {
                                        Array.Clear(yWork, 0, chunkLen);
                                        for (int j = 0; j < lenR; j++)
                                            AxpyExternal(rVec[j], bCol, (k + 1 + j) * m + rStart, yWork, 0, chunkLen);
                                        for (int j = 0; j < lenR; j++)
                                            AxpyExternal(-betaR * rVec[j], yWork, 0, bCol, (k + 1 + j) * m + rStart, chunkLen);
                                    }
                                }
                            }

                            barrier.SignalAndWait();
                        }
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(yWork);
                }

                if (workerId == 0 && n >= 2)
                    e[n - 2] = bCol[(n - 1) * m + (n - 2)];

                // 2. Accumulate U_B and V_B across disjoint column partitions (zero barriers inside!)
                int myColStart = workerId * n / workers;
                int myColEnd = (workerId + 1) * n / workers;

                for (int j = myColStart; j < myColEnd; j++)
                {
                    uCol[j * m + j] = 1.0;
                    vCol[j * n + j] = 1.0;
                }

                for (int k = n - 1; k >= 0; k--)
                {
                    double beta = betaLeft[k];
                    if (beta == 0.0) continue;
                    int jFrom = Math.Max(k, myColStart);
                    if (jFrom >= myColEnd) continue;
                    int lenL = m - k;
                    int colKOff = k * m + k;
                    for (int j = jFrom; j < myColEnd; j++)
                    {
                        int uOff = j * m + k;
                        double dot = DotExternal(bCol, colKOff, uCol, uOff, lenL);
                        AxpyExternal(-beta * dot, bCol, colKOff, uCol, uOff, lenL);
                    }
                }

                for (int k = n - 3; k >= 0; k--)
                {
                    double betaR = betaRight[k];
                    if (betaR == 0.0) continue;
                    int jFrom = Math.Max(k + 1, myColStart);
                    if (jFrom >= myColEnd) continue;
                    double[] rVec = rightVecs[k];
                    int lenR = rVec.Length;
                    for (int j = jFrom; j < myColEnd; j++)
                    {
                        int vOff = j * n + (k + 1);
                        double dot = DotExternal(rVec, 0, vCol, vOff, lenR);
                        AxpyExternal(-betaR * dot, rVec, 0, vCol, vOff, lenR);
                    }
                }

                barrier.SignalAndWait();

                // 3. Golub-Kahan Implicit QR with 64-sweep batched parallel Givens application
                double maxAbs = 0.0;
                if (workerId == 0)
                {
                    for (int i = 0; i < n; i++)
                        maxAbs = Math.Max(maxAbs, Math.Abs(d[i]));
                    for (int i = 0; i < n - 1; i++)
                        maxAbs = Math.Max(maxAbs, Math.Abs(e[i]));
                }

                int uRowStart = workerId * m / workers;
                int uRowLen = (workerId + 1) * m / workers - uRowStart;
                int vRowStart = workerId * n / workers;
                int vRowLen = (workerId + 1) * n / workers - vRowStart;

                int maxIter = 30 * n;
                int totalIter = 0;

                while (true)
                {
                    if (workerId == 0)
                    {
                        double zeroDiagTol = 1e-14 * maxAbs;
                        int rotPos = 0;
                        int b = 0;
                        gkStopBatch = false;

                        if (maxAbs == 0.0)
                        {
                            gkConverged = true;
                            gkStopBatch = true;
                        }
                        else
                        {
                            while (b < SweepBatch && totalIter < maxIter && rotPos + n <= maxBatchRot)
                            {
                                totalIter++;
                                for (int i = 0; i < n - 1; i++)
                                {
                                    if (e[i] != 0.0 && Math.Abs(e[i]) <= 1e-13 * (Math.Abs(d[i]) + Math.Abs(d[i + 1])))
                                        e[i] = 0.0;
                                }

                                int q = n - 1;
                                while (q > 0 && e[q - 1] == 0.0)
                                    q--;

                                if (q == 0)
                                {
                                    gkConverged = true;
                                    gkStopBatch = true;
                                    break;
                                }

                                int p = q - 1;
                                while (p > 0 && e[p - 1] != 0.0)
                                    p--;

                                batchP[b] = p;
                                batchQ[b] = q;
                                batchOff[b] = rotPos;

                                bool chasedZero = false;
                                for (int i = p; i < q; i++)
                                {
                                    if (Math.Abs(d[i]) <= zeroDiagTol)
                                    {
                                        d[i] = 0.0;
                                        double g = e[i];
                                        e[i] = 0.0;
                                        for (int j = i + 1; j <= q; j++)
                                        {
                                            ComputeGivens(d[j], g, out double c, out double s, out double r);
                                            d[j] = r;
                                            if (j < q)
                                            {
                                                g = -s * e[j];
                                                e[j] *= c;
                                            }
                                            sweepCL[rotPos] = c;
                                            sweepSL[rotPos] = s;
                                            rotPos++;
                                        }
                                        batchI[b] = i;
                                        batchKind[b] = 1;
                                        chasedZero = true;
                                        break;
                                    }
                                }

                                if (!chasedZero && Math.Abs(d[q]) <= zeroDiagTol)
                                {
                                    d[q] = 0.0;
                                    double g = e[q - 1];
                                    e[q - 1] = 0.0;
                                    for (int j = q - 1; j >= p; j--)
                                    {
                                        ComputeGivens(d[j], g, out double c, out double s, out double r);
                                        d[j] = r;
                                        if (j > p)
                                        {
                                            g = -s * e[j - 1];
                                            e[j - 1] *= c;
                                        }
                                        sweepCR[rotPos] = c;
                                        sweepSR[rotPos] = s;
                                        rotPos++;
                                    }
                                    batchKind[b] = 2;
                                }
                                else if (!chasedZero)
                                {
                                    double t11 = d[q - 1] * d[q - 1] + (q - 1 > p ? e[q - 2] * e[q - 2] : 0.0);
                                    double t12 = d[q - 1] * e[q - 1];
                                    double t22 = d[q] * d[q] + e[q - 1] * e[q - 1];
                                    double diff = (t11 - t22) * 0.5;
                                    double hyp = Math.Sqrt(diff * diff + t12 * t12);
                                    double denom = diff + Math.CopySign(hyp, diff);
                                    double shift = denom == 0.0
                                        ? t22 - Math.Abs(t12)
                                        : t22 - (t12 * t12) / denom;

                                    double y = d[p] * d[p] - shift;
                                    double z = d[p] * e[p];

                                    for (int k = p; k < q; k++)
                                    {
                                        ComputeGivens(y, z, out double cR, out double sR, out double rR);
                                        if (k > p)
                                            e[k - 1] = rR;

                                        double dk = d[k];
                                        double ek = e[k];
                                        double dk1 = d[k + 1];

                                        double hatDk = cR * dk + sR * ek;
                                        double hatEk = -sR * dk + cR * ek;
                                        double zBulge = sR * dk1;
                                        double hatDk1 = cR * dk1;

                                        ComputeGivens(hatDk, zBulge, out double cL, out double sL, out double rL);
                                        d[k] = rL;
                                        e[k] = cL * hatEk + sL * hatDk1;
                                        d[k + 1] = -sL * hatEk + cL * hatDk1;

                                        sweepCR[rotPos] = cR;
                                        sweepSR[rotPos] = sR;
                                        sweepCL[rotPos] = cL;
                                        sweepSL[rotPos] = sL;
                                        rotPos++;

                                        if (k < q - 1)
                                        {
                                            double ek1 = e[k + 1];
                                            z = sL * ek1;
                                            e[k + 1] = cL * ek1;
                                            y = e[k];
                                        }
                                    }
                                    batchKind[b] = 3;
                                }

                                b++;
                            }

                            if (!gkStopBatch && totalIter >= maxIter && b == 0)
                                gkStopBatch = true;
                        }

                        batchCount = b;
                    }

                    barrier.SignalAndWait();

                    bool stopAfterBatch = gkStopBatch;
                    int count = batchCount;
                    for (int b = 0; b < count; b++)
                    {
                        int kind = batchKind[b];
                        int pLoc = batchP[b];
                        int qLoc = batchQ[b];
                        int off = batchOff[b];

                        if (kind == 1)
                        {
                            if (uRowLen > 0)
                            {
                                int iLoc = batchI[b];
                                int iOff = iLoc * m + uRowStart;
                                int idx = off;
                                for (int j = iLoc + 1; j <= qLoc; j++, idx++)
                                    ApplyGivensPair(uCol, j * m + uRowStart, iOff, uRowLen, sweepCL[idx], sweepSL[idx]);
                            }
                        }
                        else if (kind == 2)
                        {
                            if (vRowLen > 0)
                            {
                                int qOff = qLoc * n + vRowStart;
                                int idx = off;
                                for (int j = qLoc - 1; j >= pLoc; j--, idx++)
                                    ApplyGivensPair(vCol, j * n + vRowStart, qOff, vRowLen, sweepCR[idx], sweepSR[idx]);
                            }
                        }
                        else
                        {
                            if (vRowLen > 0)
                            {
                                int idx = off;
                                for (int k = pLoc; k < qLoc; k++, idx++)
                                    ApplyGivensPair(vCol, k * n + vRowStart, (k + 1) * n + vRowStart, vRowLen, sweepCR[idx], sweepSR[idx]);
                            }
                            if (uRowLen > 0)
                            {
                                int idx = off;
                                for (int k = pLoc; k < qLoc; k++, idx++)
                                    ApplyGivensPair(uCol, k * m + uRowStart, (k + 1) * m + uRowStart, uRowLen, sweepCL[idx], sweepSL[idx]);
                            }
                        }
                    }

                    barrier.SignalAndWait();

                    if (stopAfterBatch)
                        break;
                }
            }

            var threads = new Thread[workers - 1];
            for (int w = 1; w < workers; w++)
            {
                int wid = w;
                threads[w - 1] = new Thread(() => WorkerLoop(wid)) { IsBackground = true };
                threads[w - 1].Start();
            }
            WorkerLoop(0);
            for (int w = 0; w < threads.Length; w++)
                threads[w].Join();
        }
        finally
        {
            ArrayPool<double>.Shared.Return(sweepCR);
            ArrayPool<double>.Shared.Return(sweepSR);
            ArrayPool<double>.Shared.Return(sweepCL);
            ArrayPool<double>.Shared.Return(sweepSL);
        }

        if (!gkConverged)
        {
            uRowMajor = [];
            singularValues = [];
            vRowMajor = [];
            return false;
        }

        int[] order = new int[n];
        singularValues = new double[n];
        for (int j = 0; j < n; j++)
        {
            order[j] = j;
            if (d[j] < 0.0)
            {
                d[j] = -d[j];
                Scale(uCol, j * m, m, -1.0);
            }
            singularValues[j] = d[j];
        }

        Array.Sort(singularValues, order, Comparer<double>.Create((a, b) => b.CompareTo(a)));

        double[] uOut = new double[wLen];
        double[] vOut = new double[vLen];
        Parallel.For(0, m, i =>
        {
            int rowOff = i * n;
            for (int k = 0; k < n; k++)
                uOut[rowOff + k] = uCol[order[k] * m + i];
        });
        Parallel.For(0, n, i =>
        {
            int rowOff = i * n;
            for (int k = 0; k < n; k++)
                vOut[rowOff + k] = vCol[order[k] * n + i];
        });
        uRowMajor = uOut;
        vRowMajor = vOut;
        return true;
    }

    private static void ComputeGivens(double a, double b, out double c, out double s, out double r)
    {
        if (b == 0.0)
        {
            c = 1.0;
            s = 0.0;
            r = a;
        }
        else if (a == 0.0)
        {
            c = 0.0;
            s = Math.CopySign(1.0, b);
            r = Math.Abs(b);
        }
        else if (Math.Abs(b) > Math.Abs(a))
        {
            double tau = a / b;
            double u = Math.CopySign(Math.Sqrt(1.0 + tau * tau), b);
            s = 1.0 / u;
            c = s * tau;
            r = b * u;
        }
        else
        {
            double tau = b / a;
            double u = Math.CopySign(Math.Sqrt(1.0 + tau * tau), a);
            c = 1.0 / u;
            s = c * tau;
            r = a * u;
        }
    }

    private static void ApplyGivensPair(double[] data, int pOff, int qOff, int len, double c, double s)
    {
        int i = 0;
        if (Vector.IsHardwareAccelerated && len >= Vector<double>.Count)
        {
            var vc = new Vector<double>(c);
            var vs = new Vector<double>(s);
            int limit = len - Vector<double>.Count;
            for (; i <= limit; i += Vector<double>.Count)
            {
                var wp = new Vector<double>(data, pOff + i);
                var wq = new Vector<double>(data, qOff + i);
                (vc * wp + vs * wq).CopyTo(data, pOff + i);
                (vc * wq - vs * wp).CopyTo(data, qOff + i);
            }
        }
        for (; i < len; i++)
        {
            double wp = data[pOff + i];
            double wq = data[qOff + i];
            data[pOff + i] = c * wp + s * wq;
            data[qOff + i] = c * wq - s * wp;
        }
    }

    private static double DotExternal(double[] a, int offsetA, double[] b, int offsetB, int length) =>
        TensorPrimitives.Dot(a.AsSpan(offsetA, length), b.AsSpan(offsetB, length));

    private static void AxpyExternal(double alpha, double[] src, int srcOffset, double[] dst, int dstOffset, int length)
    {
        if (alpha == 0.0) return;
        int i = 0;
        if (Vector.IsHardwareAccelerated && length >= Vector<double>.Count)
        {
            var va = new Vector<double>(alpha);
            int limit = length - Vector<double>.Count;
            for (; i <= limit; i += Vector<double>.Count)
            {
                var s = new Vector<double>(src, srcOffset + i);
                var d = new Vector<double>(dst, dstOffset + i);
                (d + va * s).CopyTo(dst, dstOffset + i);
            }
        }
        for (; i < length; i++) dst[dstOffset + i] += alpha * src[srcOffset + i];
    }

    internal static unsafe void ParallelSimdGemmNN(float[] a, int m, int k, float[] b, int n, float[] c)
    {
        Array.Clear(c, 0, checked(m * n));
        if (m == 0 || n == 0 || k == 0) return;

        const int TileM = 64;
        const int TileN = 64;
        const int TileK = 256;
        int numTilesM = (m + TileM - 1) / TileM;
        int numTilesN = (n + TileN - 1) / TileN;
        int totalTiles = numTilesM * numTilesN;

        void RunTile(int tileIdx)
        {
            int tm = tileIdx / numTilesN;
            int tn = tileIdx % numTilesN;
            int m0 = tm * TileM;
            int m1 = Math.Min(m, m0 + TileM);
            int n0 = tn * TileN;
            int n1 = Math.Min(n, n0 + TileN);

            fixed (float* pA = a)
            fixed (float* pB = b)
            fixed (float* pC = c)
            {
                for (int k0 = 0; k0 < k; k0 += TileK)
                {
                    int k1 = Math.Min(k, k0 + TileK);
                    GemmNNMicroBlock(pA, pB, pC, m0, m1, n0, n1, k0, k1, k, n);
                }
            }
        }

        if ((long)m * n * k >= 65_536L && totalTiles > 1)
            Parallel.For(0, totalTiles, RunTile);
        else
            for (int t = 0; t < totalTiles; t++) RunTile(t);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void GemmNNMicroBlock(
        float* pA, float* pB, float* pC,
        int m0, int m1, int n0, int n1, int k0, int k1,
        int lda, int ldb)
    {
        int ldc = ldb;
        int i = m0;
        if (Avx2.IsSupported)
        {
            bool useFma = Fma.IsSupported;
            for (; i + 4 <= m1; i += 4)
            {
                float* a0Base = pA + (long)(i + 0) * lda;
                float* a1Base = pA + (long)(i + 1) * lda;
                float* a2Base = pA + (long)(i + 2) * lda;
                float* a3Base = pA + (long)(i + 3) * lda;
                float* c0Base = pC + (long)(i + 0) * ldc;
                float* c1Base = pC + (long)(i + 1) * ldc;
                float* c2Base = pC + (long)(i + 2) * ldc;
                float* c3Base = pC + (long)(i + 3) * ldc;

                int j = n0;
                for (; j + 16 <= n1; j += 16)
                {
                    var acc00 = Vector256.Load(c0Base + j);
                    var acc01 = Vector256.Load(c0Base + j + 8);
                    var acc10 = Vector256.Load(c1Base + j);
                    var acc11 = Vector256.Load(c1Base + j + 8);
                    var acc20 = Vector256.Load(c2Base + j);
                    var acc21 = Vector256.Load(c2Base + j + 8);
                    var acc30 = Vector256.Load(c3Base + j);
                    var acc31 = Vector256.Load(c3Base + j + 8);

                    for (int p = k0; p < k1; p++)
                    {
                        float* bp = pB + (long)p * ldb + j;
                        var b0 = Vector256.Load(bp);
                        var b1 = Vector256.Load(bp + 8);

                        var va0 = Vector256.Create(a0Base[p]);
                        var va1 = Vector256.Create(a1Base[p]);
                        var va2 = Vector256.Create(a2Base[p]);
                        var va3 = Vector256.Create(a3Base[p]);

                        if (useFma)
                        {
                            acc00 = Fma.MultiplyAdd(va0, b0, acc00);
                            acc01 = Fma.MultiplyAdd(va0, b1, acc01);
                            acc10 = Fma.MultiplyAdd(va1, b0, acc10);
                            acc11 = Fma.MultiplyAdd(va1, b1, acc11);
                            acc20 = Fma.MultiplyAdd(va2, b0, acc20);
                            acc21 = Fma.MultiplyAdd(va2, b1, acc21);
                            acc30 = Fma.MultiplyAdd(va3, b0, acc30);
                            acc31 = Fma.MultiplyAdd(va3, b1, acc31);
                        }
                        else
                        {
                            acc00 += va0 * b0; acc01 += va0 * b1;
                            acc10 += va1 * b0; acc11 += va1 * b1;
                            acc20 += va2 * b0; acc21 += va2 * b1;
                            acc30 += va3 * b0; acc31 += va3 * b1;
                        }
                    }

                    Vector256.Store(acc00, c0Base + j);
                    Vector256.Store(acc01, c0Base + j + 8);
                    Vector256.Store(acc10, c1Base + j);
                    Vector256.Store(acc11, c1Base + j + 8);
                    Vector256.Store(acc20, c2Base + j);
                    Vector256.Store(acc21, c2Base + j + 8);
                    Vector256.Store(acc30, c3Base + j);
                    Vector256.Store(acc31, c3Base + j + 8);
                }

                for (; j + 8 <= n1; j += 8)
                {
                    var acc0 = Vector256.Load(c0Base + j);
                    var acc1 = Vector256.Load(c1Base + j);
                    var acc2 = Vector256.Load(c2Base + j);
                    var acc3 = Vector256.Load(c3Base + j);
                    for (int p = k0; p < k1; p++)
                    {
                        var b0 = Vector256.Load(pB + (long)p * ldb + j);
                        var va0 = Vector256.Create(a0Base[p]);
                        var va1 = Vector256.Create(a1Base[p]);
                        var va2 = Vector256.Create(a2Base[p]);
                        var va3 = Vector256.Create(a3Base[p]);
                        if (useFma)
                        {
                            acc0 = Fma.MultiplyAdd(va0, b0, acc0);
                            acc1 = Fma.MultiplyAdd(va1, b0, acc1);
                            acc2 = Fma.MultiplyAdd(va2, b0, acc2);
                            acc3 = Fma.MultiplyAdd(va3, b0, acc3);
                        }
                        else
                        {
                            acc0 += va0 * b0; acc1 += va1 * b0; acc2 += va2 * b0; acc3 += va3 * b0;
                        }
                    }
                    Vector256.Store(acc0, c0Base + j);
                    Vector256.Store(acc1, c1Base + j);
                    Vector256.Store(acc2, c2Base + j);
                    Vector256.Store(acc3, c3Base + j);
                }

                for (; j < n1; j++)
                {
                    float s0 = c0Base[j], s1 = c1Base[j], s2 = c2Base[j], s3 = c3Base[j];
                    for (int p = k0; p < k1; p++)
                    {
                        float bp = pB[(long)p * ldb + j];
                        s0 += a0Base[p] * bp;
                        s1 += a1Base[p] * bp;
                        s2 += a2Base[p] * bp;
                        s3 += a3Base[p] * bp;
                    }
                    c0Base[j] = s0; c1Base[j] = s1; c2Base[j] = s2; c3Base[j] = s3;
                }
            }
        }

        for (; i < m1; i++)
        {
            float* aBase = pA + (long)i * lda;
            float* cBase = pC + (long)i * ldc;
            int nLen = n1 - n0;
            for (int p = k0; p < k1; p++)
            {
                float aip = aBase[p];
                if (aip == 0.0f) continue;
                TensorPrimitives.MultiplyAdd(
                    new ReadOnlySpan<float>(pB + (long)p * ldb + n0, nLen),
                    aip,
                    new ReadOnlySpan<float>(cBase + n0, nLen),
                    new Span<float>(cBase + n0, nLen));
            }
        }
    }

    internal static unsafe void ParallelSimdGemmTN(float[] a, int k, int m, float[] b, int n, float[] c)
    {
        Array.Clear(c, 0, checked(m * n));
        if (m == 0 || n == 0 || k == 0) return;

        const int TileM = 64;
        const int TileN = 64;
        const int TileK = 256;
        int numTilesM = (m + TileM - 1) / TileM;
        int numTilesN = (n + TileN - 1) / TileN;
        int totalTiles = numTilesM * numTilesN;

        void RunTile(int tileIdx)
        {
            int tm = tileIdx / numTilesN;
            int tn = tileIdx % numTilesN;
            int m0 = tm * TileM;
            int m1 = Math.Min(m, m0 + TileM);
            int n0 = tn * TileN;
            int n1 = Math.Min(n, n0 + TileN);

            fixed (float* pA = a)
            fixed (float* pB = b)
            fixed (float* pC = c)
            {
                for (int k0 = 0; k0 < k; k0 += TileK)
                {
                    int k1 = Math.Min(k, k0 + TileK);
                    GemmTNMicroBlock(pA, pB, pC, m0, m1, n0, n1, k0, k1, m, n);
                }
            }
        }

        if ((long)m * n * k >= 65_536L && totalTiles > 1)
            Parallel.For(0, totalTiles, RunTile);
        else
            for (int t = 0; t < totalTiles; t++) RunTile(t);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void GemmTNMicroBlock(
        float* pA, float* pB, float* pC,
        int m0, int m1, int n0, int n1, int k0, int k1,
        int lda, int ldb)
    {
        int ldc = ldb;
        int i = m0;
        if (Avx2.IsSupported)
        {
            bool useFma = Fma.IsSupported;
            for (; i + 4 <= m1; i += 4)
            {
                float* c0Base = pC + (long)(i + 0) * ldc;
                float* c1Base = pC + (long)(i + 1) * ldc;
                float* c2Base = pC + (long)(i + 2) * ldc;
                float* c3Base = pC + (long)(i + 3) * ldc;

                int j = n0;
                for (; j + 16 <= n1; j += 16)
                {
                    var acc00 = Vector256.Load(c0Base + j);
                    var acc01 = Vector256.Load(c0Base + j + 8);
                    var acc10 = Vector256.Load(c1Base + j);
                    var acc11 = Vector256.Load(c1Base + j + 8);
                    var acc20 = Vector256.Load(c2Base + j);
                    var acc21 = Vector256.Load(c2Base + j + 8);
                    var acc30 = Vector256.Load(c3Base + j);
                    var acc31 = Vector256.Load(c3Base + j + 8);

                    for (int p = k0; p < k1; p++)
                    {
                        float* ap = pA + (long)p * lda + i;
                        float* bp = pB + (long)p * ldb + j;
                        var b0 = Vector256.Load(bp);
                        var b1 = Vector256.Load(bp + 8);

                        var va0 = Vector256.Create(ap[0]);
                        var va1 = Vector256.Create(ap[1]);
                        var va2 = Vector256.Create(ap[2]);
                        var va3 = Vector256.Create(ap[3]);

                        if (useFma)
                        {
                            acc00 = Fma.MultiplyAdd(va0, b0, acc00);
                            acc01 = Fma.MultiplyAdd(va0, b1, acc01);
                            acc10 = Fma.MultiplyAdd(va1, b0, acc10);
                            acc11 = Fma.MultiplyAdd(va1, b1, acc11);
                            acc20 = Fma.MultiplyAdd(va2, b0, acc20);
                            acc21 = Fma.MultiplyAdd(va2, b1, acc21);
                            acc30 = Fma.MultiplyAdd(va3, b0, acc30);
                            acc31 = Fma.MultiplyAdd(va3, b1, acc31);
                        }
                        else
                        {
                            acc00 += va0 * b0; acc01 += va0 * b1;
                            acc10 += va1 * b0; acc11 += va1 * b1;
                            acc20 += va2 * b0; acc21 += va2 * b1;
                            acc30 += va3 * b0; acc31 += va3 * b1;
                        }
                    }

                    Vector256.Store(acc00, c0Base + j);
                    Vector256.Store(acc01, c0Base + j + 8);
                    Vector256.Store(acc10, c1Base + j);
                    Vector256.Store(acc11, c1Base + j + 8);
                    Vector256.Store(acc20, c2Base + j);
                    Vector256.Store(acc21, c2Base + j + 8);
                    Vector256.Store(acc30, c3Base + j);
                    Vector256.Store(acc31, c3Base + j + 8);
                }

                for (; j + 8 <= n1; j += 8)
                {
                    var acc0 = Vector256.Load(c0Base + j);
                    var acc1 = Vector256.Load(c1Base + j);
                    var acc2 = Vector256.Load(c2Base + j);
                    var acc3 = Vector256.Load(c3Base + j);
                    for (int p = k0; p < k1; p++)
                    {
                        float* ap = pA + (long)p * lda + i;
                        var b0 = Vector256.Load(pB + (long)p * ldb + j);
                        var va0 = Vector256.Create(ap[0]);
                        var va1 = Vector256.Create(ap[1]);
                        var va2 = Vector256.Create(ap[2]);
                        var va3 = Vector256.Create(ap[3]);
                        if (useFma)
                        {
                            acc0 = Fma.MultiplyAdd(va0, b0, acc0);
                            acc1 = Fma.MultiplyAdd(va1, b0, acc1);
                            acc2 = Fma.MultiplyAdd(va2, b0, acc2);
                            acc3 = Fma.MultiplyAdd(va3, b0, acc3);
                        }
                        else
                        {
                            acc0 += va0 * b0; acc1 += va1 * b0; acc2 += va2 * b0; acc3 += va3 * b0;
                        }
                    }
                    Vector256.Store(acc0, c0Base + j);
                    Vector256.Store(acc1, c1Base + j);
                    Vector256.Store(acc2, c2Base + j);
                    Vector256.Store(acc3, c3Base + j);
                }

                for (; j < n1; j++)
                {
                    float s0 = c0Base[j], s1 = c1Base[j], s2 = c2Base[j], s3 = c3Base[j];
                    for (int p = k0; p < k1; p++)
                    {
                        float* ap = pA + (long)p * lda + i;
                        float bp = pB[(long)p * ldb + j];
                        s0 += ap[0] * bp;
                        s1 += ap[1] * bp;
                        s2 += ap[2] * bp;
                        s3 += ap[3] * bp;
                    }
                    c0Base[j] = s0; c1Base[j] = s1; c2Base[j] = s2; c3Base[j] = s3;
                }
            }
        }

        for (; i < m1; i++)
        {
            float* cBase = pC + (long)i * ldc;
            int nLen = n1 - n0;
            for (int p = k0; p < k1; p++)
            {
                float api = pA[(long)p * lda + i];
                if (api == 0.0f) continue;
                TensorPrimitives.MultiplyAdd(
                    new ReadOnlySpan<float>(pB + (long)p * ldb + n0, nLen),
                    api,
                    new ReadOnlySpan<float>(cBase + n0, nLen),
                    new Span<float>(cBase + n0, nLen));
            }
        }
    }

    internal static void ParallelSimdGemmNT(float[] a, int m, int k, float[] b, int n, float[] c)
    {
        float[] bT = ArrayPool<float>.Shared.Rent(checked(k * n));
        try
        {
            if ((long)n * k >= 16_384L)
            {
                Parallel.For(0, n, r =>
                {
                    int srcOff = r * k;
                    for (int j = 0; j < k; j++)
                        bT[j * n + r] = b[srcOff + j];
                });
            }
            else
            {
                for (int r = 0; r < n; r++)
                {
                    int srcOff = r * k;
                    for (int j = 0; j < k; j++)
                        bT[j * n + r] = b[srcOff + j];
                }
            }
            ParallelSimdGemmNN(a, m, k, bT, n, c);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(bT);
        }
    }
}
