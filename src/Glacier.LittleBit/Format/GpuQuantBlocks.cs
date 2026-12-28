namespace Glacier.LittleBit.Format;

using System;
using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using System.Threading.Tasks;

/// <summary>
/// GPU-friendly 4-byte-aligned quantized block formats for token embeddings and lm_head projections.
/// </summary>
public static unsafe class GpuQuantBlocks
{
    public const int BlockElements = 32;
    public const int Q8AlignedBlockBytes = 36; // 4B float scale + 32B sbyte[32]
    public const int Q4AlignedBlockBytes = 20; // 4B float scale + 16B packed nibbles

    public static int GetBlocksPerRow(int cols)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cols);
        return (cols + BlockElements - 1) / BlockElements;
    }

    public static long GetQ8RowByteCount(int cols) =>
        (long)GetBlocksPerRow(cols) * Q8AlignedBlockBytes;

    public static long GetQ4RowByteCount(int cols) =>
        (long)GetBlocksPerRow(cols) * Q4AlignedBlockBytes;

    public static long GetQ8MatrixByteCount(int rows, int cols)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        return checked((long)rows * GetQ8RowByteCount(cols));
    }

    public static long GetQ4MatrixByteCount(int rows, int cols)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        return checked((long)rows * GetQ4RowByteCount(cols));
    }

    public static byte[] QuantizeQ8_0Aligned(ReadOnlySpan<float> src, int rows, int cols)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cols);
        long expected = (long)rows * cols;
        if (src.Length < expected)
            throw new ArgumentException($"Source length ({src.Length}) is smaller than rows*cols ({expected}).", nameof(src));

        byte[] dst = new byte[checked((int)GetQ8MatrixByteCount(rows, cols))];
        QuantizeQ8_0Aligned(src, rows, cols, dst);
        return dst;
    }

    public static void QuantizeQ8_0Aligned(ReadOnlySpan<float> src, int rows, int cols, Span<byte> dst)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        int blocksPerRow = GetBlocksPerRow(cols);
        long reqElems = checked((long)rows * cols);
        if (src.Length < reqElems)
            throw new ArgumentException($"Source length ({src.Length}) is smaller than rows*cols ({reqElems}).", nameof(src));
        EnsureAllFinite(src.Slice(0, checked((int)reqElems)), nameof(src));

        long rowBytes = (long)blocksPerRow * Q8AlignedBlockBytes;
        long totalBytes = checked((long)rows * rowBytes);
        if (dst.Length < totalBytes)
            throw new ArgumentException($"Destination length ({dst.Length}) is smaller than required ({totalBytes}).", nameof(dst));

        dst.Slice(0, (int)totalBytes).Clear();

        fixed (float* pSrc = src)
        fixed (byte* pDst = dst)
        {
            if (rows >= 16 && (long)rows * cols >= 65_536L)
            {
                nint srcAddr = (nint)pSrc;
                nint dstAddr = (nint)pDst;
                Parallel.ForEach(Partitioner.Create(0, rows), range =>
                {
                    float* srcPtr = (float*)srcAddr;
                    byte* dstPtr = (byte*)dstAddr;
                    for (int r = range.Item1; r < range.Item2; r++)
                        QuantizeQ8Row(srcPtr + (long)r * cols, dstPtr + (long)r * rowBytes, cols, blocksPerRow);
                });
            }
            else
            {
                for (int r = 0; r < rows; r++)
                    QuantizeQ8Row(pSrc + (long)r * cols, pDst + (long)r * rowBytes, cols, blocksPerRow);
            }
        }
    }

    private static void QuantizeQ8Row(float* rowSrc, byte* rowDst, int cols, int blocksPerRow)
    {
        for (int b = 0; b < blocksPerRow; b++)
        {
            int colBase = b * BlockElements;
            int valid = Math.Min(BlockElements, cols - colBase);
            float amax = 0.0f;
            for (int i = 0; i < valid; i++)
            {
                float av = MathF.Abs(rowSrc[colBase + i]);
                if (av > amax) amax = av;
            }

            double d = amax / 127.0;
            double invD = d > 0.0 ? 1.0 / d : 0.0;

            byte* blk = rowDst + (long)b * Q8AlignedBlockBytes;
            *(float*)blk = (float)d;
            sbyte* qs = (sbyte*)(blk + 4);
            for (int i = 0; i < valid; i++)
            {
                int q = (int)Math.Round(rowSrc[colBase + i] * invD);
                qs[i] = (sbyte)Math.Clamp(q, -127, 127);
            }
        }
    }

    public static void DequantizeQ8_0Aligned(ReadOnlySpan<byte> src, int rows, int cols, Span<float> dst)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        int blocksPerRow = GetBlocksPerRow(cols);
        long rowBytes = (long)blocksPerRow * Q8AlignedBlockBytes;
        long reqBytes = checked((long)rows * rowBytes);
        if (src.Length < reqBytes)
            throw new ArgumentException($"Source length ({src.Length}) is smaller than required ({reqBytes}).", nameof(src));
        long reqElems = checked((long)rows * cols);
        if (dst.Length < reqElems)
            throw new ArgumentException($"Destination length ({dst.Length}) is smaller than required ({reqElems}).", nameof(dst));

        fixed (byte* pSrc = src)
        fixed (float* pDst = dst)
        {
            for (int r = 0; r < rows; r++)
            {
                byte* rowSrc = pSrc + (long)r * rowBytes;
                float* rowDst = pDst + (long)r * cols;
                for (int b = 0; b < blocksPerRow; b++)
                {
                    int colBase = b * BlockElements;
                    int valid = Math.Min(BlockElements, cols - colBase);
                    byte* blk = rowSrc + (long)b * Q8AlignedBlockBytes;
                    float d = *(float*)blk;
                    sbyte* qs = (sbyte*)(blk + 4);
                    for (int i = 0; i < valid; i++)
                        rowDst[colBase + i] = d * qs[i];
                }
            }
        }
    }

    public static byte[] QuantizeQ4_0Aligned(ReadOnlySpan<float> src, int rows, int cols)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cols);
        long expected = (long)rows * cols;
        if (src.Length < expected)
            throw new ArgumentException($"Source length ({src.Length}) is smaller than rows*cols ({expected}).", nameof(src));

        byte[] dst = new byte[checked((int)GetQ4MatrixByteCount(rows, cols))];
        QuantizeQ4_0Aligned(src, rows, cols, dst);
        return dst;
    }

    public static void QuantizeQ4_0Aligned(ReadOnlySpan<float> src, int rows, int cols, Span<byte> dst)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        int blocksPerRow = GetBlocksPerRow(cols);
        long reqElems = checked((long)rows * cols);
        if (src.Length < reqElems)
            throw new ArgumentException($"Source length ({src.Length}) is smaller than rows*cols ({reqElems}).", nameof(src));
        EnsureAllFinite(src.Slice(0, checked((int)reqElems)), nameof(src));

        long rowBytes = (long)blocksPerRow * Q4AlignedBlockBytes;
        long totalBytes = checked((long)rows * rowBytes);
        if (dst.Length < totalBytes)
            throw new ArgumentException($"Destination length ({dst.Length}) is smaller than required ({totalBytes}).", nameof(dst));

        dst.Slice(0, (int)totalBytes).Clear();

        fixed (float* pSrc = src)
        fixed (byte* pDst = dst)
        {
            if (rows >= 16 && (long)rows * cols >= 65_536L)
            {
                nint srcAddr = (nint)pSrc;
                nint dstAddr = (nint)pDst;
                Parallel.ForEach(Partitioner.Create(0, rows), range =>
                {
                    float* srcPtr = (float*)srcAddr;
                    byte* dstPtr = (byte*)dstAddr;
                    for (int r = range.Item1; r < range.Item2; r++)
                        QuantizeQ4Row(srcPtr + (long)r * cols, dstPtr + (long)r * rowBytes, cols, blocksPerRow);
                });
            }
            else
            {
                for (int r = 0; r < rows; r++)
                    QuantizeQ4Row(pSrc + (long)r * cols, pDst + (long)r * rowBytes, cols, blocksPerRow);
            }
        }
    }

    private static void QuantizeQ4Row(float* rowSrc, byte* rowDst, int cols, int blocksPerRow)
    {
        for (int b = 0; b < blocksPerRow; b++)
        {
            int colBase = b * BlockElements;
            int valid = Math.Min(BlockElements, cols - colBase);
            float amax = 0.0f;
            for (int i = 0; i < valid; i++)
            {
                float av = MathF.Abs(rowSrc[colBase + i]);
                if (av > amax) amax = av;
            }

            double d = amax / 7.0;
            double invD = d > 0.0 ? 1.0 / d : 0.0;

            byte* blk = rowDst + (long)b * Q4AlignedBlockBytes;
            *(float*)blk = (float)d;
            byte* qs = blk + 4;

            for (int l = 0; l < 16; l++)
            {
                int q0 = (colBase + l < cols)
                    ? Math.Clamp((int)Math.Round(rowSrc[colBase + l] * invD) + 8, 0, 15)
                    : 8;
                int q1 = (colBase + l + 16 < cols)
                    ? Math.Clamp((int)Math.Round(rowSrc[colBase + l + 16] * invD) + 8, 0, 15)
                    : 8;
                qs[l] = (byte)(q0 | (q1 << 4));
            }
        }
    }

    public static void DequantizeQ4_0Aligned(ReadOnlySpan<byte> src, int rows, int cols, Span<float> dst)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        int blocksPerRow = GetBlocksPerRow(cols);
        long rowBytes = (long)blocksPerRow * Q4AlignedBlockBytes;
        long reqBytes = checked((long)rows * rowBytes);
        if (src.Length < reqBytes)
            throw new ArgumentException($"Source length ({src.Length}) is smaller than required ({reqBytes}).", nameof(src));
        long reqElems = checked((long)rows * cols);
        if (dst.Length < reqElems)
            throw new ArgumentException($"Destination length ({dst.Length}) is smaller than required ({reqElems}).", nameof(dst));

        fixed (byte* pSrc = src)
        fixed (float* pDst = dst)
        {
            for (int r = 0; r < rows; r++)
            {
                byte* rowSrc = pSrc + (long)r * rowBytes;
                float* rowDst = pDst + (long)r * cols;
                for (int b = 0; b < blocksPerRow; b++)
                {
                    int colBase = b * BlockElements;
                    byte* blk = rowSrc + (long)b * Q4AlignedBlockBytes;
                    float d = *(float*)blk;
                    byte* qs = blk + 4;
                    for (int l = 0; l < 16; l++)
                    {
                        byte packed = qs[l];
                        if (colBase + l < cols)
                            rowDst[colBase + l] = ((packed & 0x0F) - 8) * d;
                        if (colBase + l + 16 < cols)
                            rowDst[colBase + l + 16] = ((packed >> 4) - 8) * d;
                    }
                }
            }
        }
    }

    public static byte[] ConvertFloatToF16Bytes(ReadOnlySpan<float> src)
    {
        byte[] dst = new byte[checked(src.Length * 2)];
        Span<Half> halves = MemoryMarshal.Cast<byte, Half>(dst.AsSpan());
        for (int i = 0; i < src.Length; i++)
            halves[i] = (Half)src[i];
        return dst;
    }

    public static byte[] ConvertFloatToF32Bytes(ReadOnlySpan<float> src)
    {
        byte[] dst = new byte[checked(src.Length * sizeof(float))];
        MemoryMarshal.AsBytes(src).CopyTo(dst);
        return dst;
    }

    private static void EnsureAllFinite(ReadOnlySpan<float> values, string paramName)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (!float.IsFinite(values[i]))
                throw new ArgumentException($"Input '{paramName}' contains non-finite value at index {i}.", paramName);
        }
    }
}
