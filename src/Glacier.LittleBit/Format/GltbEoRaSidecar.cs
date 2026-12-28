namespace Glacier.LittleBit.Format;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Serialization;
using Glacier.Quant.Calibration;

/// <summary>
/// Per-tensor directory entry in a <c>.gltb.eora</c> sidecar container.
/// </summary>
public sealed record GltbEoRaAdapterEntry
{
    public string Name { get; init; } = string.Empty;
    public int Rows { get; init; }
    public int Cols { get; init; }
    public int Rank { get; init; }
    public long ByteOffset { get; init; }
    public long ByteLength { get; init; }
    public double BaselineOutputMse { get; init; }
    public double CompensatedOutputMse { get; init; }
    public double OutputMseReductionPercent { get; init; }
    public double ExtraBitsPerWeight { get; init; }
}

/// <summary>
/// Model-level calibration metadata stored in a <c>.gltb.eora</c> sidecar container.
/// </summary>
public sealed record GltbEoRaModelMetadata
{
    public string ModelName { get; init; } = string.Empty;
    public int NumLayers { get; init; }
    public int Rank { get; init; }
    public float Damping { get; init; } = 1e-5f;
    public int CalibrationTokenCount { get; init; }
    public double MeanOutputMseReductionPercent { get; init; }
    public double AverageExtraBpw { get; init; }
}

/// <summary>
/// Root JSON header document for <c>.gltb.eora</c> sidecar files.
/// </summary>
public sealed record GltbEoRaHeaderDocument
{
    public GltbEoRaModelMetadata Metadata { get; init; } = new();
    public List<GltbEoRaAdapterEntry> Adapters { get; init; } = [];
}

[JsonSourceGenerationOptions(WriteIndented = false)]
[JsonSerializable(typeof(GltbEoRaHeaderDocument))]
[JsonSerializable(typeof(GltbEoRaModelMetadata))]
[JsonSerializable(typeof(GltbEoRaAdapterEntry))]
internal sealed partial class GltbEoRaJsonContext : JsonSerializerContext
{
}

/// <summary>
/// Single-pass streaming writer for <c>.gltb.eora</c> FP16 low-rank EoRA-Eig sidecar containers.
/// Binary layout: 64-byte aligned header (Magic "EORA", Version 1, jsonOffset, jsonLength),
/// 64-byte aligned per-adapter payloads (<c>FactorB[Rows*Rank]</c> FP16 + <c>FactorA[Rank*Cols]</c> FP16
/// + <c>TopEigenvalues[Rank]</c> FP64), followed by trailing AOT-serialized JSON directory.
/// </summary>
public sealed class GltbEoRaSidecarWriter : IDisposable
{
    public const uint Magic = 0x41524F45u; // "EORA" LE
    public const uint Version = 1u;
    public const int HeaderSize = 32;
    public const int DataAlignment = 64;

    private readonly Stream _stream;
    private readonly bool _leaveOpen;
    private readonly List<GltbEoRaAdapterEntry> _entries = [];
    private readonly HashSet<string> _seenNames = new(StringComparer.Ordinal);
    private bool _finished;
    private bool _disposed;

    public GltbEoRaSidecarWriter(string filePath)
        : this(new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None, 256 * 1024), leaveOpen: false)
    {
    }

    public GltbEoRaSidecarWriter(Stream stream, bool leaveOpen = false)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanWrite || !stream.CanSeek)
            throw new ArgumentException("GltbEoRaSidecarWriter requires a writable and seekable stream.", nameof(stream));

        _stream = stream;
        _leaveOpen = leaveOpen;

        Span<byte> prefix = stackalloc byte[DataAlignment];
        prefix.Clear();
        BinaryPrimitives.WriteUInt32LittleEndian(prefix.Slice(0, 4), Magic);
        BinaryPrimitives.WriteUInt32LittleEndian(prefix.Slice(4, 4), Version);
        BinaryPrimitives.WriteUInt64LittleEndian(prefix.Slice(24, 8), DataAlignment);
        _stream.Seek(0, SeekOrigin.Begin);
        _stream.Write(prefix);
    }

    public void WriteAdapter(string name, EoRaAdapter adapter)
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        ArgumentNullException.ThrowIfNull(adapter);
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_finished)
            throw new InvalidOperationException("GltbEoRaSidecarWriter has already finished writing.");
        if (!_seenNames.Add(name))
            throw new ArgumentException($"Duplicate EoRA adapter name '{name}' in sidecar container.", nameof(name));

        EnsureAllFinite(adapter.FactorB, nameof(adapter.FactorB));
        EnsureAllFinite(adapter.FactorA, nameof(adapter.FactorA));
        for (int i = 0; i < adapter.TopEigenvalues.Length; i++)
        {
            if (!double.IsFinite(adapter.TopEigenvalues[i]))
                throw new ArgumentException($"Non-finite eigenvalue at index {i} for adapter '{name}'.", nameof(adapter));
        }

        long offset = AlignStreamPosition(DataAlignment);
        WriteHalfArray(_stream, adapter.FactorB);
        WriteHalfArray(_stream, adapter.FactorA);
        WriteDoubleArray(_stream, adapter.TopEigenvalues);
        long length = _stream.Position - offset;

        _entries.Add(new GltbEoRaAdapterEntry
        {
            Name = name,
            Rows = adapter.Rows,
            Cols = adapter.Cols,
            Rank = adapter.Rank,
            ByteOffset = offset,
            ByteLength = length,
            BaselineOutputMse = adapter.BaselineOutputMse,
            CompensatedOutputMse = adapter.CompensatedOutputMse,
            OutputMseReductionPercent = adapter.OutputMseReductionPercent,
            ExtraBitsPerWeight = adapter.ExtraBitsPerWeight
        });
    }

    public void Finish(GltbEoRaModelMetadata metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_finished)
            throw new InvalidOperationException("GltbEoRaSidecarWriter has already finished writing.");

        long jsonOffset = AlignStreamPosition(DataAlignment);
        var doc = new GltbEoRaHeaderDocument
        {
            Metadata = metadata,
            Adapters = _entries
        };

        byte[] jsonBytes = JsonSerializer.SerializeToUtf8Bytes(doc, GltbEoRaJsonContext.Default.GltbEoRaHeaderDocument);
        _stream.Write(jsonBytes);

        long endPos = _stream.Position;
        _stream.Seek(8, SeekOrigin.Begin);
        Span<byte> patch = stackalloc byte[16];
        BinaryPrimitives.WriteUInt64LittleEndian(patch.Slice(0, 8), (ulong)jsonOffset);
        BinaryPrimitives.WriteUInt64LittleEndian(patch.Slice(8, 8), (ulong)jsonBytes.Length);
        _stream.Write(patch);
        _stream.Seek(endPos, SeekOrigin.Begin);
        _stream.Flush();
        _finished = true;
    }

    private long AlignStreamPosition(int alignment)
    {
        long pos = _stream.Position;
        long rem = pos & (alignment - 1);
        if (rem != 0)
        {
            int pad = (int)(alignment - rem);
            Span<byte> zeros = stackalloc byte[DataAlignment];
            zeros.Slice(0, pad).Clear();
            _stream.Write(zeros.Slice(0, pad));
            pos += pad;
        }
        return pos;
    }

    private static void WriteHalfArray(Stream stream, Half[] values)
    {
        if (BitConverter.IsLittleEndian)
        {
            stream.Write(MemoryMarshal.AsBytes(values.AsSpan()));
        }
        else
        {
            Span<byte> buf = stackalloc byte[2];
            for (int i = 0; i < values.Length; i++)
            {
                BinaryPrimitives.WriteUInt16LittleEndian(buf, BitConverter.HalfToUInt16Bits(values[i]));
                stream.Write(buf);
            }
        }
    }

    private static void WriteDoubleArray(Stream stream, double[] values)
    {
        if (BitConverter.IsLittleEndian)
        {
            stream.Write(MemoryMarshal.AsBytes(values.AsSpan()));
        }
        else
        {
            Span<byte> buf = stackalloc byte[8];
            for (int i = 0; i < values.Length; i++)
            {
                BinaryPrimitives.WriteDoubleLittleEndian(buf, values[i]);
                stream.Write(buf);
            }
        }
    }

    private static void EnsureAllFinite(ReadOnlySpan<Half> values, string paramName)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (!Half.IsFinite(values[i]))
                throw new ArgumentException($"Non-finite FP16 adapter weight at index {i}.", paramName);
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (!_leaveOpen)
            _stream.Dispose();
    }
}

/// <summary>
/// Streaming O(1)-lookup reader for <c>.gltb.eora</c> sidecar files with strict fail-closed validation.
/// </summary>
public sealed class GltbEoRaSidecarReader : IDisposable
{
    private readonly Stream _stream;
    private readonly bool _leaveOpen;
    private readonly Dictionary<string, GltbEoRaAdapterEntry> _entriesByName = new(StringComparer.Ordinal);
    private bool _disposed;

    public GltbEoRaModelMetadata Metadata { get; }
    public IReadOnlyList<GltbEoRaAdapterEntry> Adapters { get; }

    public GltbEoRaSidecarReader(string filePath)
        : this(new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 256 * 1024), leaveOpen: false)
    {
    }

    public GltbEoRaSidecarReader(Stream stream, bool leaveOpen = false)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead || !stream.CanSeek)
            throw new ArgumentException("GltbEoRaSidecarReader requires a readable and seekable stream.", nameof(stream));

        _stream = stream;
        _leaveOpen = leaveOpen;

        try
        {
            if (_stream.Length < GltbEoRaSidecarWriter.DataAlignment)
                throw new InvalidDataException($"Stream too short ({_stream.Length} bytes) to be a valid .gltb.eora sidecar.");

            _stream.Seek(0, SeekOrigin.Begin);
            Span<byte> header = stackalloc byte[GltbEoRaSidecarWriter.HeaderSize];
            ReadExact(_stream, header);

            uint magic = BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(0, 4));
            if (magic != GltbEoRaSidecarWriter.Magic)
                throw new InvalidDataException($"Invalid .gltb.eora magic: 0x{magic:X8}.");

            uint version = BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(4, 4));
            if (version != GltbEoRaSidecarWriter.Version)
                throw new InvalidDataException($"Unsupported .gltb.eora version: {version}.");

            ulong jsonOffset = BinaryPrimitives.ReadUInt64LittleEndian(header.Slice(8, 8));
            ulong jsonLength = BinaryPrimitives.ReadUInt64LittleEndian(header.Slice(16, 8));
            if (jsonLength == 0 || jsonLength > 128UL * 1024 * 1024)
                throw new InvalidDataException($"Invalid .gltb.eora JSON metadata length: {jsonLength}.");
            if (jsonOffset > (ulong)_stream.Length || jsonLength > (ulong)_stream.Length - jsonOffset)
                throw new InvalidDataException(".gltb.eora JSON metadata bounds exceed stream length.");

            _stream.Seek(checked((long)jsonOffset), SeekOrigin.Begin);
            byte[] jsonBytes = new byte[(int)jsonLength];
            ReadExact(_stream, jsonBytes);

            GltbEoRaHeaderDocument doc = JsonSerializer.Deserialize(jsonBytes, GltbEoRaJsonContext.Default.GltbEoRaHeaderDocument)
                ?? throw new InvalidDataException("Failed to deserialize .gltb.eora header JSON.");

            Metadata = doc.Metadata ?? new GltbEoRaModelMetadata();
            var list = doc.Adapters ?? [];
            Adapters = list;

            foreach (var entry in list)
            {
                if (string.IsNullOrEmpty(entry.Name))
                    throw new InvalidDataException("EoRA adapter entry has an empty name.");
                if (entry.Rows <= 0 || entry.Cols <= 0 || entry.Rank <= 0 || entry.Rank > Math.Min(entry.Rows, entry.Cols))
                    throw new InvalidDataException($"EoRA adapter '{entry.Name}' has invalid shape {entry.Rows}x{entry.Cols} r={entry.Rank}.");

                long expectedLen = checked((long)entry.Rows * entry.Rank * 2L + (long)entry.Rank * entry.Cols * 2L + (long)entry.Rank * sizeof(double));
                if (entry.ByteOffset < 0 || entry.ByteLength != expectedLen ||
                    entry.ByteOffset > _stream.Length || entry.ByteLength > _stream.Length - entry.ByteOffset)
                {
                    throw new InvalidDataException(
                        $"EoRA adapter '{entry.Name}' bounds [{entry.ByteOffset}, +{entry.ByteLength}] invalid (expected length {expectedLen}, file {_stream.Length}).");
                }
                if (!_entriesByName.TryAdd(entry.Name, entry))
                    throw new InvalidDataException($"Duplicate EoRA adapter name '{entry.Name}' in sidecar.");
            }
        }
        catch
        {
            if (!_leaveOpen)
                _stream.Dispose();
            throw;
        }
    }

    public bool HasAdapter(string name) => _entriesByName.ContainsKey(name);

    public bool TryGetEntry(string name, out GltbEoRaAdapterEntry entry) =>
        _entriesByName.TryGetValue(name, out entry!);

    public EoRaAdapter ReadAdapter(string name)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_entriesByName.TryGetValue(name, out var entry))
            throw new KeyNotFoundException($"EoRA adapter '{name}' not found in sidecar.");

        _stream.Seek(entry.ByteOffset, SeekOrigin.Begin);

        Half[] factorB = ReadHalfArray(_stream, checked(entry.Rows * entry.Rank));
        Half[] factorA = ReadHalfArray(_stream, checked(entry.Rank * entry.Cols));
        double[] eigvals = ReadDoubleArray(_stream, entry.Rank);

        for (int i = 0; i < factorB.Length; i++)
        {
            if (!Half.IsFinite(factorB[i]))
                throw new InvalidDataException($"EoRA adapter '{name}' contains non-finite FactorB at index {i}.");
        }
        for (int i = 0; i < factorA.Length; i++)
        {
            if (!Half.IsFinite(factorA[i]))
                throw new InvalidDataException($"EoRA adapter '{name}' contains non-finite FactorA at index {i}.");
        }
        for (int i = 0; i < eigvals.Length; i++)
        {
            if (!double.IsFinite(eigvals[i]))
                throw new InvalidDataException($"EoRA adapter '{name}' contains non-finite eigenvalue at index {i}.");
        }

        return new EoRaAdapter(
            entry.Rows,
            entry.Cols,
            entry.Rank,
            factorB,
            factorA,
            eigvals,
            entry.BaselineOutputMse,
            entry.CompensatedOutputMse);
    }

    public Dictionary<string, EoRaAdapter> ReadAllAdapters()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var map = new Dictionary<string, EoRaAdapter>(Adapters.Count, StringComparer.Ordinal);
        foreach (var entry in Adapters)
            map[entry.Name] = ReadAdapter(entry.Name);
        return map;
    }

    private static Half[] ReadHalfArray(Stream stream, int count)
    {
        Half[] dst = new Half[count];
        if (BitConverter.IsLittleEndian)
        {
            ReadExact(stream, MemoryMarshal.AsBytes(dst.AsSpan()));
        }
        else
        {
            Span<byte> buf = stackalloc byte[2];
            for (int i = 0; i < count; i++)
            {
                ReadExact(stream, buf);
                dst[i] = BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(buf));
            }
        }
        return dst;
    }

    private static double[] ReadDoubleArray(Stream stream, int count)
    {
        double[] dst = new double[count];
        if (BitConverter.IsLittleEndian)
        {
            ReadExact(stream, MemoryMarshal.AsBytes(dst.AsSpan()));
        }
        else
        {
            Span<byte> buf = stackalloc byte[8];
            for (int i = 0; i < count; i++)
            {
                ReadExact(stream, buf);
                dst[i] = BinaryPrimitives.ReadDoubleLittleEndian(buf);
            }
        }
        return dst;
    }

    private static void ReadExact(Stream stream, Span<byte> buffer)
    {
        int read = stream.ReadAtLeast(buffer, buffer.Length, throwOnEndOfStream: false);
        if (read < buffer.Length)
            throw new EndOfStreamException($"Unexpected end of .gltb.eora stream: expected {buffer.Length} bytes, got {read}.");
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (!_leaveOpen)
            _stream.Dispose();
    }
}
