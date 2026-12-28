namespace Glacier.LittleBit.Format;

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;
using Glacier.Quant.Kernels;

/// <summary>
/// Packed 2-bit (2.00 bpw) T-MAC LUT weight matrix matching Strix's <c>tmac_vbmi_gemv_2bit</c> layout:
/// 64-row interleaved tiles, 96-column groups (8 quads of 12 weights = 4 triplets packed as 4 x 6-bit indices
/// in 192 bytes per quad), with optional QuaRot/QuIP#-style FWHT pre-rotation.
/// </summary>
public sealed class TMac2BitMatrix
{
    public const int TileRows = 64;
    public const int GroupCols = 96;
    public const int QuadsPerGroup = 8;
    public const int BytesPerQuad = 192;
    public const int BytesPerGroupTile = QuadsPerGroup * BytesPerQuad; // 1536 bytes per 64x96 tile

    public int Rows { get; }
    public int Cols { get; }
    public int TileCount => Rows / TileRows;
    public int GroupCount => Cols / GroupCols;

    /// <summary>Packed 2-bit codes laid out as <c>[TileCount, GroupCount, 8, 192]</c>.</summary>
    public byte[] PackedWeights { get; }

    /// <summary>Per-row-per-group FP32 scales laid out as <c>[TileCount, GroupCount, 64]</c>.</summary>
    public float[] GroupScales { get; }

    /// <summary>Optional FWHT block length (<c>0</c> = no pre-rotation).</summary>
    public int HadamardBlockLen { get; }

    /// <summary>Optional Rademacher sign vector (<c>±1.0f</c>) for FWHT pre-rotation.</summary>
    public float[]? HadamardSigns { get; }

    public double BitsPerWeight =>
        ((double)PackedWeights.Length * 8.0 + (double)GroupScales.Length * 32.0) / ((double)Rows * Cols);

    public TMac2BitMatrix(
        int rows,
        int cols,
        byte[] packedWeights,
        float[] groupScales,
        int hadamardBlockLen = 0,
        float[]? hadamardSigns = null)
    {
        if (rows <= 0 || (rows % TileRows) != 0)
            throw new ArgumentOutOfRangeException(nameof(rows), rows, $"Rows must be a positive multiple of {TileRows}.");
        if (cols <= 0 || (cols % GroupCols) != 0)
            throw new ArgumentOutOfRangeException(nameof(cols), cols, $"Cols must be a positive multiple of {GroupCols}.");
        ArgumentNullException.ThrowIfNull(packedWeights);
        ArgumentNullException.ThrowIfNull(groupScales);

        int expectedBytes = checked((rows / TileRows) * (cols / GroupCols) * BytesPerGroupTile);
        int expectedScales = checked((rows / TileRows) * (cols / GroupCols) * TileRows);
        if (packedWeights.Length != expectedBytes)
            throw new ArgumentException($"PackedWeights length ({packedWeights.Length}) must equal {expectedBytes}.", nameof(packedWeights));
        if (groupScales.Length != expectedScales)
            throw new ArgumentException($"GroupScales length ({groupScales.Length}) must equal {expectedScales}.", nameof(groupScales));

        if (hadamardBlockLen > 0)
        {
            if ((hadamardBlockLen & (hadamardBlockLen - 1)) != 0 || hadamardBlockLen < 2 || (cols % hadamardBlockLen) != 0)
                throw new ArgumentOutOfRangeException(nameof(hadamardBlockLen), hadamardBlockLen, "HadamardBlockLen must be a power of 2 >= 2 dividing cols.");
            if (hadamardSigns == null || (hadamardSigns.Length != cols && hadamardSigns.Length != hadamardBlockLen))
                throw new ArgumentException("HadamardSigns length must equal cols or hadamardBlockLen.", nameof(hadamardSigns));
        }

        Rows = rows;
        Cols = cols;
        PackedWeights = packedWeights;
        GroupScales = groupScales;
        HadamardBlockLen = hadamardBlockLen;
        HadamardSigns = hadamardSigns;
    }
}

/// <summary>
/// High-throughput 2-bit T-MAC LUT encoder, dequantizer, and SIMD GEMV engine
/// implementing Strix's <c>tmac_vbmi_gemv_2bit</c> (<c>Avx512Vbmi.PermuteVar64x8</c>)
/// with optional <see cref="HadamardTransform"/> FWHT incoherence pre-rotation.
/// </summary>
public static unsafe class TMac2BitCodec
{
    private static readonly sbyte[] Levels2Bit = [-3, -1, 1, 3];

    [StructLayout(LayoutKind.Sequential, Size = 32 * 64 + 8 * 4)]
    private struct ActGroup96
    {
        public fixed sbyte Lut[32 * 64];
        public fixed float Scale[8];
    }

    public static bool IsAvx512VbmiSupported =>
        Avx512Vbmi.IsSupported && Avx512BW.IsSupported && Avx512F.IsSupported;

    /// <summary>
    /// Quantizes row-major FP32 weights <c>[rows, cols]</c> into symmetric 4-level 2-bit codes
    /// (<c>{-3, -1, +1, +3}</c>) packed in Strix's 64x96 T-MAC VBMI tile layout, optionally
    /// applying <see cref="HadamardTransform.ApplyRandomizedRotation"/> per row beforehand.
    /// </summary>
    public static TMac2BitMatrix Encode(
        ReadOnlySpan<float> weightsRowMajor,
        int rows,
        int cols,
        int hadamardBlockLen = 0,
        ulong hadamardSeed = 0x544D41435F465748UL)
    {
        if (rows <= 0 || (rows % TMac2BitMatrix.TileRows) != 0)
            throw new ArgumentOutOfRangeException(nameof(rows), rows, $"Rows must be a positive multiple of {TMac2BitMatrix.TileRows}.");
        if (cols <= 0 || (cols % TMac2BitMatrix.GroupCols) != 0)
            throw new ArgumentOutOfRangeException(nameof(cols), cols, $"Cols must be a positive multiple of {TMac2BitMatrix.GroupCols}.");

        long expectedElems = checked((long)rows * cols);
        if (weightsRowMajor.Length < expectedElems)
            throw new ArgumentException($"Weights length ({weightsRowMajor.Length}) is smaller than rows * cols ({expectedElems}).", nameof(weightsRowMajor));

        float[]? signs = null;
        if (hadamardBlockLen > 0)
        {
            if ((hadamardBlockLen & (hadamardBlockLen - 1)) != 0 || hadamardBlockLen < 2 || (cols % hadamardBlockLen) != 0)
                throw new ArgumentOutOfRangeException(nameof(hadamardBlockLen), hadamardBlockLen, "HadamardBlockLen must be a power of 2 >= 2 dividing cols.");
            signs = new float[cols];
            HadamardTransform.GenerateRandomSigns(signs, hadamardSeed);
        }

        int nTiles = rows / TMac2BitMatrix.TileRows;
        int nGroups = cols / TMac2BitMatrix.GroupCols;
        byte[] packed = new byte[checked(nTiles * nGroups * TMac2BitMatrix.BytesPerGroupTile)];
        float[] scales = new float[checked(nTiles * nGroups * TMac2BitMatrix.TileRows)];

        fixed (float* pW = weightsRowMajor)
        fixed (byte* pPacked = packed)
        fixed (float* pScales = scales)
        {
            nint wAddr = (nint)pW;
            nint pkAddr = (nint)pPacked;
            nint scAddr = (nint)pScales;

            Parallel.For(0, nTiles, tile =>
            {
                float* wBase = (float*)wAddr;
                byte* pkBase = (byte*)pkAddr;
                float* scBase = (float*)scAddr;
                float[]? rowScratch = hadamardBlockLen > 0 ? ArrayPool<float>.Shared.Rent(cols) : null;
                byte[] qBuf = ArrayPool<byte>.Shared.Rent(TMac2BitMatrix.GroupCols);

                try
                {
                    for (int rl = 0; rl < TMac2BitMatrix.TileRows; rl++)
                    {
                        int r = tile * TMac2BitMatrix.TileRows + rl;
                        ReadOnlySpan<float> srcRow = new ReadOnlySpan<float>(wBase + (long)r * cols, cols);
                        ReadOnlySpan<float> effRow;
                        if (rowScratch != null)
                        {
                            Span<float> rot = rowScratch.AsSpan(0, cols);
                            srcRow.CopyTo(rot);
                            HadamardTransform.ApplyRandomizedRotation(rot, signs!, hadamardBlockLen);
                            effRow = rot;
                        }
                        else
                        {
                            effRow = srcRow;
                        }

                        for (int g = 0; g < nGroups; g++)
                        {
                            int gCol = g * TMac2BitMatrix.GroupCols;
                            float amax = 0.0f;
                            double sumSq = 0.0;
                            for (int k = 0; k < TMac2BitMatrix.GroupCols; k++)
                            {
                                float v = effRow[gCol + k];
                                float av = MathF.Abs(v);
                                if (av > amax) amax = av;
                                sumSq += (double)v * v;
                            }

                            float scale = FitOptimal2BitScale(effRow.Slice(gCol, TMac2BitMatrix.GroupCols), amax, sumSq);
                            float invScale = scale > 0.0f ? (1.0f / scale) : 0.0f;
                            scBase[(tile * nGroups + g) * TMac2BitMatrix.TileRows + rl] = scale;

                            for (int k = 0; k < TMac2BitMatrix.GroupCols; k++)
                            {
                                float norm = effRow[gCol + k] * invScale; // in [-3, +3]
                                int q = (int)MathF.Round((norm + 3.0f) * 0.5f);
                                qBuf[k] = (byte)Math.Clamp(q, 0, 3);
                            }

                            byte* wg = pkBase + (long)(tile * nGroups + g) * TMac2BitMatrix.BytesPerGroupTile;
                            for (int quad = 0; quad < TMac2BitMatrix.QuadsPerGroup; quad++)
                            {
                                int qOff = quad * 12;
                                int idx0 = qBuf[qOff + 0] | (qBuf[qOff + 1] << 2) | (qBuf[qOff + 2] << 4);
                                int idx1 = qBuf[qOff + 3] | (qBuf[qOff + 4] << 2) | (qBuf[qOff + 5] << 4);
                                int idx2 = qBuf[qOff + 6] | (qBuf[qOff + 7] << 2) | (qBuf[qOff + 8] << 4);
                                int idx3 = qBuf[qOff + 9] | (qBuf[qOff + 10] << 2) | (qBuf[qOff + 11] << 4);

                                byte* qp = wg + quad * TMac2BitMatrix.BytesPerQuad;
                                qp[rl + 0] = (byte)((idx0 & 0x3F) | ((idx3 & 0x03) << 6));
                                qp[rl + 64] = (byte)((idx1 & 0x3F) | (((idx3 >> 2) & 0x03) << 6));
                                qp[rl + 128] = (byte)((idx2 & 0x3F) | (((idx3 >> 4) & 0x03) << 6));
                            }
                        }
                    }
                }
                finally
                {
                    if (rowScratch != null) ArrayPool<float>.Shared.Return(rowScratch);
                    ArrayPool<byte>.Shared.Return(qBuf);
                }
            });
        }

        return new TMac2BitMatrix(rows, cols, packed, scales, hadamardBlockLen, signs);
    }

    /// <summary>
    /// Dequantizes a packed <see cref="TMac2BitMatrix"/> back to row-major FP32 (inverting FWHT rotation if used).
    /// </summary>
    public static void Dequantize(TMac2BitMatrix matrix, Span<float> dstRowMajor)
    {
        ArgumentNullException.ThrowIfNull(matrix);
        long total = checked((long)matrix.Rows * matrix.Cols);
        if (dstRowMajor.Length < total)
            throw new ArgumentException($"Destination length ({dstRowMajor.Length}) is smaller than {total}.", nameof(dstRowMajor));

        int nTiles = matrix.TileCount;
        int nGroups = matrix.GroupCount;
        int cols = matrix.Cols;

        for (int tile = 0; tile < nTiles; tile++)
        {
            for (int rl = 0; rl < TMac2BitMatrix.TileRows; rl++)
            {
                int r = tile * TMac2BitMatrix.TileRows + rl;
                Span<float> dstRow = dstRowMajor.Slice(r * cols, cols);

                for (int g = 0; g < nGroups; g++)
                {
                    float scale = matrix.GroupScales[(tile * nGroups + g) * TMac2BitMatrix.TileRows + rl];
                    int wgOff = (tile * nGroups + g) * TMac2BitMatrix.BytesPerGroupTile;
                    int gCol = g * TMac2BitMatrix.GroupCols;

                    for (int quad = 0; quad < TMac2BitMatrix.QuadsPerGroup; quad++)
                    {
                        int qOff = wgOff + quad * TMac2BitMatrix.BytesPerQuad;
                        byte b0 = matrix.PackedWeights[qOff + rl];
                        byte b1 = matrix.PackedWeights[qOff + 64 + rl];
                        byte b2 = matrix.PackedWeights[qOff + 128 + rl];

                        int idx0 = b0 & 0x3F;
                        int idx1 = b1 & 0x3F;
                        int idx2 = b2 & 0x3F;
                        int idx3 = ((b0 >> 6) & 0x03) | (((b1 >> 6) & 0x03) << 2) | (((b2 >> 6) & 0x03) << 4);

                        int colBase = gCol + quad * 12;
                        DecodeTriplet(idx0, scale, dstRow.Slice(colBase + 0, 3));
                        DecodeTriplet(idx1, scale, dstRow.Slice(colBase + 3, 3));
                        DecodeTriplet(idx2, scale, dstRow.Slice(colBase + 6, 3));
                        DecodeTriplet(idx3, scale, dstRow.Slice(colBase + 9, 3));
                    }
                }

                if (matrix.HadamardBlockLen > 0 && matrix.HadamardSigns != null)
                {
                    HadamardTransform.ApplyRandomizedRotationInverse(dstRow, matrix.HadamardSigns, matrix.HadamardBlockLen);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float FitOptimal2BitScale(ReadOnlySpan<float> group, float amax, double sumSq)
    {
        if (amax <= 0.0f)
            return 0.0f;

        float rms = MathF.Sqrt((float)(sumSq / group.Length));
        float sAmax = amax / 3.0f;
        float sLloyd = 0.498f * rms;

        float bestScale = sAmax;
        double bestErr = double.PositiveInfinity;

        for (int startIdx = 0; startIdx < 2; startIdx++)
        {
            float s = startIdx == 0 ? sAmax : sLloyd;
            if (s <= 0.0f) continue;

            for (int iter = 0; iter < 3; iter++)
            {
                float invS = 1.0f / s;
                double num = 0.0;
                double den = 0.0;
                for (int k = 0; k < group.Length; k++)
                {
                    float w = group[k];
                    int q = Math.Clamp((int)MathF.Round((w * invS + 3.0f) * 0.5f), 0, 3);
                    float lv = (q << 1) - 3;
                    num += (double)lv * w;
                    den += (double)lv * lv;
                }
                if (den > 0.0 && num > 0.0)
                    s = (float)(num / den);
            }

            float invFinal = s > 0.0f ? 1.0f / s : 0.0f;
            double sse = 0.0;
            for (int k = 0; k < group.Length; k++)
            {
                float w = group[k];
                int q = Math.Clamp((int)MathF.Round((w * invFinal + 3.0f) * 0.5f), 0, 3);
                double diff = w - ((q << 1) - 3) * (double)s;
                sse += diff * diff;
            }
            if (sse < bestErr)
            {
                bestErr = sse;
                bestScale = s;
            }
        }

        return bestScale;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void DecodeTriplet(int idx, float scale, Span<float> dst)
    {
        dst[0] = Levels2Bit[idx & 0x03] * scale;
        dst[1] = Levels2Bit[(idx >> 2) & 0x03] * scale;
        dst[2] = Levels2Bit[(idx >> 4) & 0x03] * scale;
    }

    /// <summary>
    /// Computes <c>y = W * x</c> using AVX-512 VBMI (<c>PermuteVar64x8</c>) 2-bit T-MAC LUT GEMV
    /// when available, falling back cleanly on non-VBMI hosts.
    /// </summary>
    public static void Gemv(
        TMac2BitMatrix matrix,
        ReadOnlySpan<float> x,
        Span<float> y,
        bool useParallel = true)
    {
        ArgumentNullException.ThrowIfNull(matrix);
        if (x.Length < matrix.Cols)
            throw new ArgumentException($"Input vector length ({x.Length}) < cols ({matrix.Cols}).", nameof(x));
        if (y.Length < matrix.Rows)
            throw new ArgumentException($"Output vector length ({y.Length}) < rows ({matrix.Rows}).", nameof(y));

        if (IsAvx512VbmiSupported)
        {
            GemvAvx512Vbmi(matrix, x.Slice(0, matrix.Cols), y.Slice(0, matrix.Rows), useParallel);
        }
        else
        {
            GemvLutFallback(matrix, x.Slice(0, matrix.Cols), y.Slice(0, matrix.Rows), useParallel);
        }
    }

    /// <summary>
    /// Scalar decode+FMA reference GEMV for numerical parity testing and R&amp;D baseline comparison.
    /// </summary>
    public static void GemvScalarReference(
        TMac2BitMatrix matrix,
        ReadOnlySpan<float> x,
        Span<float> y)
    {
        ArgumentNullException.ThrowIfNull(matrix);
        if (x.Length < matrix.Cols)
            throw new ArgumentException($"Input vector length ({x.Length}) < cols ({matrix.Cols}).", nameof(x));
        if (y.Length < matrix.Rows)
            throw new ArgumentException($"Output vector length ({y.Length}) < rows ({matrix.Rows}).", nameof(y));

        float[]? rentedX = matrix.HadamardBlockLen > 0 ? ArrayPool<float>.Shared.Rent(matrix.Cols) : null;
        try
        {
            ReadOnlySpan<float> xEff;
            if (rentedX != null)
            {
                Span<float> rot = rentedX.AsSpan(0, matrix.Cols);
                x.Slice(0, matrix.Cols).CopyTo(rot);
                HadamardTransform.ApplyRandomizedRotation(rot, matrix.HadamardSigns!, matrix.HadamardBlockLen);
                xEff = rot;
            }
            else
            {
                xEff = x.Slice(0, matrix.Cols);
            }

            int nTiles = matrix.TileCount;
            int nGroups = matrix.GroupCount;

            for (int tile = 0; tile < nTiles; tile++)
            {
                for (int rl = 0; rl < TMac2BitMatrix.TileRows; rl++)
                {
                    float acc = 0.0f;
                    for (int g = 0; g < nGroups; g++)
                    {
                        float scale = matrix.GroupScales[(tile * nGroups + g) * TMac2BitMatrix.TileRows + rl];
                        int wgOff = (tile * nGroups + g) * TMac2BitMatrix.BytesPerGroupTile;
                        int gCol = g * TMac2BitMatrix.GroupCols;
                        float gSum = 0.0f;

                        for (int quad = 0; quad < TMac2BitMatrix.QuadsPerGroup; quad++)
                        {
                            int qOff = wgOff + quad * TMac2BitMatrix.BytesPerQuad;
                            byte b0 = matrix.PackedWeights[qOff + rl];
                            byte b1 = matrix.PackedWeights[qOff + 64 + rl];
                            byte b2 = matrix.PackedWeights[qOff + 128 + rl];

                            int idx0 = b0 & 0x3F;
                            int idx1 = b1 & 0x3F;
                            int idx2 = b2 & 0x3F;
                            int idx3 = ((b0 >> 6) & 0x03) | (((b1 >> 6) & 0x03) << 2) | (((b2 >> 6) & 0x03) << 4);

                            int colBase = gCol + quad * 12;
                            gSum += Levels2Bit[idx0 & 3] * xEff[colBase + 0]
                                  + Levels2Bit[(idx0 >> 2) & 3] * xEff[colBase + 1]
                                  + Levels2Bit[(idx0 >> 4) & 3] * xEff[colBase + 2];
                            gSum += Levels2Bit[idx1 & 3] * xEff[colBase + 3]
                                  + Levels2Bit[(idx1 >> 2) & 3] * xEff[colBase + 4]
                                  + Levels2Bit[(idx1 >> 4) & 3] * xEff[colBase + 5];
                            gSum += Levels2Bit[idx2 & 3] * xEff[colBase + 6]
                                  + Levels2Bit[(idx2 >> 2) & 3] * xEff[colBase + 7]
                                  + Levels2Bit[(idx2 >> 4) & 3] * xEff[colBase + 8];
                            gSum += Levels2Bit[idx3 & 3] * xEff[colBase + 9]
                                  + Levels2Bit[(idx3 >> 2) & 3] * xEff[colBase + 10]
                                  + Levels2Bit[(idx3 >> 4) & 3] * xEff[colBase + 11];
                        }

                        acc += gSum * scale;
                    }

                    y[tile * TMac2BitMatrix.TileRows + rl] = acc;
                }
            }
        }
        finally
        {
            if (rentedX != null) ArrayPool<float>.Shared.Return(rentedX);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GemvAvx512Vbmi(
        TMac2BitMatrix matrix,
        ReadOnlySpan<float> x,
        Span<float> y,
        bool useParallel = true)
    {
        int nTiles = matrix.TileCount;
        int nGroups = matrix.GroupCount;

        float[]? rentedX = matrix.HadamardBlockLen > 0 ? ArrayPool<float>.Shared.Rent(matrix.Cols) : null;
        ActGroup96[] actGroups = ArrayPool<ActGroup96>.Shared.Rent(nGroups);
        float* p01 = stackalloc float[16];

        try
        {
            ReadOnlySpan<float> xEff;
            if (rentedX != null)
            {
                Span<float> rot = rentedX.AsSpan(0, matrix.Cols);
                x.Slice(0, matrix.Cols).CopyTo(rot);
                HadamardTransform.ApplyRandomizedRotation(rot, matrix.HadamardSigns!, matrix.HadamardBlockLen);
                xEff = rot;
            }
            else
            {
                xEff = x;
            }

            fixed (float* pX = xEff)
            fixed (ActGroup96* pAct = actGroups)
            {
                for (int g = 0; g < nGroups; g++)
                {
                    float* xg = pX + g * TMac2BitMatrix.GroupCols;
                    ActGroup96* ag = pAct + g;
                    for (int q = 0; q < TMac2BitMatrix.QuadsPerGroup; q++)
                    {
                        float* xq = xg + q * 12;
                        float maxTri = 0.0f;
                        for (int t = 0; t < 4; t++)
                        {
                            float s = 3.0f * (MathF.Abs(xq[t * 3 + 0]) + MathF.Abs(xq[t * 3 + 1]) + MathF.Abs(xq[t * 3 + 2]));
                            if (s > maxTri) maxTri = s;
                        }

                        float sc = maxTri / 31.0f;
                        float invSc = sc > 0.0f ? (1.0f / sc) : 0.0f;
                        ag->Scale[q] = sc;

                        for (int t = 0; t < 4; t++)
                        {
                            BuildLut3Int8Avx512(
                                xq[t * 3 + 0],
                                xq[t * 3 + 1],
                                xq[t * 3 + 2],
                                invSc,
                                p01,
                                ag->Lut + (q * 4 + t) * 64);
                        }
                    }
                }

                fixed (byte* pPacked = matrix.PackedWeights)
                fixed (float* pScales = matrix.GroupScales)
                fixed (float* pY = y)
                {
                    nint pkAddr = (nint)pPacked;
                    nint scAddr = (nint)pScales;
                    nint actAddr = (nint)pAct;
                    nint yAddr = (nint)pY;

                    if (useParallel && nTiles >= 16 && (long)matrix.Rows * matrix.Cols >= 12_000_000L)
                    {
                        Parallel.For(0, nTiles, tile =>
                        {
                            RunTileAvx512Vbmi(
                                tile,
                                nGroups,
                                (byte*)pkAddr,
                                (float*)scAddr,
                                (ActGroup96*)actAddr,
                                (float*)yAddr);
                        });
                    }
                    else
                    {
                        for (int tile = 0; tile < nTiles; tile++)
                        {
                            RunTileAvx512Vbmi(tile, nGroups, pPacked, pScales, pAct, pY);
                        }
                    }
                }
            }
        }
        finally
        {
            if (rentedX != null) ArrayPool<float>.Shared.Return(rentedX);
            ArrayPool<ActGroup96>.Shared.Return(actGroups);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void BuildLut3Int8Avx512(
        float a0, float a1, float a2, float invScale, float* p01, sbyte* dstLut64)
    {
        float s0 = a0 * invScale;
        float s1 = a1 * invScale;
        float s2 = a2 * invScale;

        for (int q1 = 0; q1 < 4; q1++)
        {
            float c1 = Levels2Bit[q1] * s1;
            int row = q1 * 4;
            p01[row + 0] = -3.0f * s0 + c1;
            p01[row + 1] = -1.0f * s0 + c1;
            p01[row + 2] =  1.0f * s0 + c1;
            p01[row + 3] =  3.0f * s0 + c1;
        }

        var v01 = Vector512.Load(p01);
        var mn = Vector512.Create(-31);
        var mx = Vector512.Create(31);

        var c0 = Vector512.Clamp(Avx512F.ConvertToVector512Int32(Vector512.Add(v01, Vector512.Create(-3.0f * s2))), mn, mx);
        Avx512F.ConvertToVector128SByte(c0).Store(dstLut64);

        var c1v = Vector512.Clamp(Avx512F.ConvertToVector512Int32(Vector512.Add(v01, Vector512.Create(-1.0f * s2))), mn, mx);
        Avx512F.ConvertToVector128SByte(c1v).Store(dstLut64 + 16);

        var c2v = Vector512.Clamp(Avx512F.ConvertToVector512Int32(Vector512.Add(v01, Vector512.Create(1.0f * s2))), mn, mx);
        Avx512F.ConvertToVector128SByte(c2v).Store(dstLut64 + 32);

        var c3v = Vector512.Clamp(Avx512F.ConvertToVector512Int32(Vector512.Add(v01, Vector512.Create(3.0f * s2))), mn, mx);
        Avx512F.ConvertToVector128SByte(c3v).Store(dstLut64 + 48);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunTileAvx512Vbmi(
        int tile,
        int nGroups,
        byte* packedWeights,
        float* groupScales,
        ActGroup96* actPtr,
        float* yOut)
    {
        var m3f = Vector512.Create((byte)0x3F);
        var m03 = Vector512.Create((ushort)0x0303).AsByte();
        var m0c = Vector512.Create((ushort)0x0C0C).AsByte();
        var m30 = Vector512.Create((ushort)0x3030).AsByte();

        var f0 = Vector512<float>.Zero;
        var f1 = Vector512<float>.Zero;
        var f2 = Vector512<float>.Zero;
        var f3 = Vector512<float>.Zero;

        byte* wTile = packedWeights + (long)tile * nGroups * TMac2BitMatrix.BytesPerGroupTile;
        float* sTile = groupScales + (long)tile * nGroups * TMac2BitMatrix.TileRows;

        for (int g = 0; g < nGroups; g++)
        {
            byte* wg = wTile + (long)g * TMac2BitMatrix.BytesPerGroupTile;
            float* sg = sTile + (long)g * TMac2BitMatrix.TileRows;
            ActGroup96* ag = actPtr + g;

            var ws0 = Vector512.Load(sg + 0);
            var ws1 = Vector512.Load(sg + 16);
            var ws2 = Vector512.Load(sg + 32);
            var ws3 = Vector512.Load(sg + 48);

            for (int q = 0; q < TMac2BitMatrix.QuadsPerGroup; q++)
            {
                byte* p = wg + q * TMac2BitMatrix.BytesPerQuad;
                var b0 = Vector512.Load(p + 0);
                var b1 = Vector512.Load(p + 64);
                var b2 = Vector512.Load(p + 128);

                var idx0 = Vector512.BitwiseAnd(b0, m3f).AsSByte();
                var idx1 = Vector512.BitwiseAnd(b1, m3f).AsSByte();
                var idx2 = Vector512.BitwiseAnd(b2, m3f).AsSByte();

                var sh0 = Vector512.BitwiseAnd(Avx512BW.ShiftRightLogical(b0.AsUInt16(), 6).AsByte(), m03);
                var sh1 = Vector512.BitwiseAnd(Avx512BW.ShiftRightLogical(b1.AsUInt16(), 4).AsByte(), m0c);
                var sh2 = Vector512.BitwiseAnd(Avx512BW.ShiftRightLogical(b2.AsUInt16(), 2).AsByte(), m30);
                var idx3 = Vector512.BitwiseOr(Vector512.BitwiseOr(sh0, sh1), sh2).AsSByte();

                sbyte* lutBase = ag->Lut + q * 4 * 64;
                var lut0 = Vector512.Load(lutBase + 0);
                var lut1 = Vector512.Load(lutBase + 64);
                var lut2 = Vector512.Load(lutBase + 128);
                var lut3 = Vector512.Load(lutBase + 192);

                var p0 = Avx512Vbmi.PermuteVar64x8(lut0, idx0);
                var p1 = Avx512Vbmi.PermuteVar64x8(lut1, idx1);
                var p2 = Avx512Vbmi.PermuteVar64x8(lut2, idx2);
                var p3 = Avx512Vbmi.PermuteVar64x8(lut3, idx3);

                var s8 = Avx512BW.Add(Avx512BW.Add(p0, p1), Avx512BW.Add(p2, p3));

                var vAs = Vector512.Create(ag->Scale[q]);
                var lower = s8.GetLower();
                var upper = s8.GetUpper();
                var c0 = lower.GetLower();
                var c1 = lower.GetUpper();
                var c2 = upper.GetLower();
                var c3 = upper.GetUpper();

                f0 = Avx512F.FusedMultiplyAdd(
                    Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(c0)),
                    Vector512.Multiply(ws0, vAs), f0);
                f1 = Avx512F.FusedMultiplyAdd(
                    Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(c1)),
                    Vector512.Multiply(ws1, vAs), f1);
                f2 = Avx512F.FusedMultiplyAdd(
                    Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(c2)),
                    Vector512.Multiply(ws2, vAs), f2);
                f3 = Avx512F.FusedMultiplyAdd(
                    Avx512F.ConvertToVector512Single(Avx512F.ConvertToVector512Int32(c3)),
                    Vector512.Multiply(ws3, vAs), f3);
            }
        }

        float* yt = yOut + (long)tile * TMac2BitMatrix.TileRows;
        Vector512.Store(f0, yt + 0);
        Vector512.Store(f1, yt + 16);
        Vector512.Store(f2, yt + 32);
        Vector512.Store(f3, yt + 48);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void GemvLutFallback(
        TMac2BitMatrix matrix,
        ReadOnlySpan<float> x,
        Span<float> y,
        bool useParallel)
    {
        int nTiles = matrix.TileCount;
        int nGroups = matrix.GroupCount;

        float[]? rentedX = matrix.HadamardBlockLen > 0 ? ArrayPool<float>.Shared.Rent(matrix.Cols) : null;
        ActGroup96[] actGroups = ArrayPool<ActGroup96>.Shared.Rent(nGroups);

        try
        {
            ReadOnlySpan<float> xEff;
            if (rentedX != null)
            {
                Span<float> rot = rentedX.AsSpan(0, matrix.Cols);
                x.CopyTo(rot);
                HadamardTransform.ApplyRandomizedRotation(rot, matrix.HadamardSigns!, matrix.HadamardBlockLen);
                xEff = rot;
            }
            else
            {
                xEff = x;
            }

            fixed (float* pX = xEff)
            fixed (ActGroup96* pAct = actGroups)
            {
                for (int g = 0; g < nGroups; g++)
                {
                    float* xg = pX + g * TMac2BitMatrix.GroupCols;
                    ActGroup96* ag = pAct + g;
                    for (int q = 0; q < TMac2BitMatrix.QuadsPerGroup; q++)
                    {
                        float* xq = xg + q * 12;
                        float maxTri = 0.0f;
                        for (int t = 0; t < 4; t++)
                        {
                            float s = 3.0f * (MathF.Abs(xq[t * 3 + 0]) + MathF.Abs(xq[t * 3 + 1]) + MathF.Abs(xq[t * 3 + 2]));
                            if (s > maxTri) maxTri = s;
                        }
                        float sc = maxTri / 31.0f;
                        float invSc = sc > 0.0f ? (1.0f / sc) : 0.0f;
                        ag->Scale[q] = sc;

                        for (int t = 0; t < 4; t++)
                        {
                            float s0 = xq[t * 3 + 0] * invSc;
                            float s1 = xq[t * 3 + 1] * invSc;
                            float s2 = xq[t * 3 + 2] * invSc;
                            sbyte* dst = ag->Lut + (q * 4 + t) * 64;
                            for (int q2 = 0; q2 < 4; q2++)
                            {
                                float c2 = Levels2Bit[q2] * s2;
                                for (int q1 = 0; q1 < 4; q1++)
                                {
                                    float c12 = Levels2Bit[q1] * s1 + c2;
                                    for (int q0 = 0; q0 < 4; q0++)
                                    {
                                        int val = (int)MathF.Round(Levels2Bit[q0] * s0 + c12);
                                        dst[q0 | (q1 << 2) | (q2 << 4)] = (sbyte)Math.Clamp(val, -31, 31);
                                    }
                                }
                            }
                        }
                    }
                }

                fixed (byte* pPacked = matrix.PackedWeights)
                fixed (float* pScales = matrix.GroupScales)
                fixed (float* pY = y)
                {
                    nint pkAddr = (nint)pPacked;
                    nint scAddr = (nint)pScales;
                    nint actAddr = (nint)pAct;
                    nint yAddr = (nint)pY;

                    if (useParallel && nTiles >= 16 && (long)matrix.Rows * matrix.Cols >= 12_000_000L)
                    {
                        Parallel.For(0, nTiles, tile =>
                        {
                            RunTileScalarLut(tile, nGroups, (byte*)pkAddr, (float*)scAddr, (ActGroup96*)actAddr, (float*)yAddr);
                        });
                    }
                    else
                    {
                        for (int tile = 0; tile < nTiles; tile++)
                        {
                            RunTileScalarLut(tile, nGroups, pPacked, pScales, pAct, pY);
                        }
                    }
                }
            }
        }
        finally
        {
            if (rentedX != null) ArrayPool<float>.Shared.Return(rentedX);
            ArrayPool<ActGroup96>.Shared.Return(actGroups);
        }
    }

    private static void RunTileScalarLut(
        int tile,
        int nGroups,
        byte* packedWeights,
        float* groupScales,
        ActGroup96* actPtr,
        float* yOut)
    {
        float* yt = yOut + (long)tile * TMac2BitMatrix.TileRows;
        new Span<float>(yt, TMac2BitMatrix.TileRows).Clear();

        for (int g = 0; g < nGroups; g++)
        {
            byte* wg = packedWeights + (long)(tile * nGroups + g) * TMac2BitMatrix.BytesPerGroupTile;
            float* sg = groupScales + (long)(tile * nGroups + g) * TMac2BitMatrix.TileRows;
            ActGroup96* ag = actPtr + g;

            for (int q = 0; q < TMac2BitMatrix.QuadsPerGroup; q++)
            {
                byte* p = wg + q * TMac2BitMatrix.BytesPerQuad;
                sbyte* l0 = ag->Lut + (q * 4 + 0) * 64;
                sbyte* l1 = ag->Lut + (q * 4 + 1) * 64;
                sbyte* l2 = ag->Lut + (q * 4 + 2) * 64;
                sbyte* l3 = ag->Lut + (q * 4 + 3) * 64;
                float aScale = ag->Scale[q];

                for (int rl = 0; rl < TMac2BitMatrix.TileRows; rl++)
                {
                    byte b0 = p[rl + 0];
                    byte b1 = p[rl + 64];
                    byte b2 = p[rl + 128];
                    int idx0 = b0 & 0x3F;
                    int idx1 = b1 & 0x3F;
                    int idx2 = b2 & 0x3F;
                    int idx3 = ((b0 >> 6) & 0x03) | (((b1 >> 6) & 0x03) << 2) | (((b2 >> 6) & 0x03) << 4);

                    int sum = l0[idx0] + l1[idx1] + l2[idx2] + l3[idx3];
                    yt[rl] += sum * (sg[rl] * aScale);
                }
            }
        }
    }
}
