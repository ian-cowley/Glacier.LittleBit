namespace Glacier.LittleBit.Format;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;
using Glacier.Quant.Kernels;

/// <summary>
/// Single-pass streaming writer for the standalone <c>.gltb</c> container format.
/// Tensors are written 64-byte aligned starting at byte 64, and the JSON metadata index
/// is written at the end and patched into the 32-byte prefix header on <see cref="Finish"/>.
/// </summary>
public sealed class GltbWriter : IDisposable
{
    public const uint Magic = 0x42544C47u; // "GLTB" LE
    public const uint Version = 1u;
    public const int HeaderSize = 32;
    public const int DataAlignment = 64;

    private readonly Stream _stream;
    private readonly bool _leaveOpen;
    private readonly List<GltbTensorEntry> _entries = [];
    private readonly HashSet<string> _seenNames = new(StringComparer.Ordinal);
    private bool _finished;
    private bool _disposed;

    public GltbWriter(string filePath)
        : this(new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None, 1024 * 1024), leaveOpen: false)
    {
    }

    public GltbWriter(Stream stream, bool leaveOpen = false)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanWrite || !stream.CanSeek)
            throw new ArgumentException("GltbWriter requires a writable and seekable stream.", nameof(stream));

        _stream = stream;
        _leaveOpen = leaveOpen;

        // Reserve 64-byte aligned header region.
        Span<byte> prefix = stackalloc byte[DataAlignment];
        prefix.Clear();
        BinaryPrimitives.WriteUInt32LittleEndian(prefix.Slice(0, 4), Magic);
        BinaryPrimitives.WriteUInt32LittleEndian(prefix.Slice(4, 4), Version);
        BinaryPrimitives.WriteUInt64LittleEndian(prefix.Slice(24, 8), DataAlignment);
        _stream.Seek(0, SeekOrigin.Begin);
        _stream.Write(prefix);
    }

    public void WriteLittleBit2Tensor(string name, LittleBit2Tensor tensor)
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        ArgumentNullException.ThrowIfNull(tensor);
        EnsureWritable();
        EnsureUniqueName(name);

        long offset = AlignStreamPosition(DataAlignment);
        tensor.WriteTo(_stream);
        long length = _stream.Position - offset;

        _entries.Add(new GltbTensorEntry
        {
            Name = name,
            Kind = GltbTensorKind.LittleBit2,
            Rows = tensor.Rows,
            Cols = tensor.Cols,
            ByteOffset = offset,
            ByteLength = length,
            PrimaryRank = tensor.Primary.Rank,
            ResidualRank = tensor.Residual?.Rank ?? 0
        });
    }

    public void WriteLittleBit2HybridTensor(
        string name,
        LittleBit2Tensor tensor,
        GltbSalientBlock salient)
    {
        ArgumentNullException.ThrowIfNull(salient);
        ArgumentNullException.ThrowIfNull(tensor);
        if (salient.Rows != tensor.Rows)
            throw new ArgumentException($"Salient block rows ({salient.Rows}) must match tensor rows ({tensor.Rows}).", nameof(salient));
        WriteLittleBit2HybridTensor(name, tensor, salient.ColIndices, salient.WeightKind, salient.WeightBytes);
    }

    public void WriteLittleBit2HybridTensor(
        string name,
        LittleBit2Tensor tensor,
        ReadOnlySpan<uint> salientColIndices,
        ReadOnlySpan<Half> salientWeights,
        GltbTensorKind weightKind = GltbTensorKind.F16)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        if (weightKind != GltbTensorKind.F16)
            throw new ArgumentException("Half span overload only supports GltbTensorKind.F16. Use the byte span or GltbSalientBlock overload for Q8_0Aligned.", nameof(weightKind));

        long expectedElems = checked((long)tensor.Rows * salientColIndices.Length);
        if (salientWeights.Length != expectedElems)
            throw new ArgumentException($"Salient weights length ({salientWeights.Length}) does not match ({tensor.Rows}x{salientColIndices.Length}).", nameof(salientWeights));

        if (BitConverter.IsLittleEndian)
        {
            WriteLittleBit2HybridTensor(name, tensor, salientColIndices, weightKind, MemoryMarshal.AsBytes(salientWeights));
        }
        else
        {
            byte[] bytes = new byte[checked(salientWeights.Length * 2)];
            for (int i = 0; i < salientWeights.Length; i++)
                BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(i * 2, 2), BitConverter.HalfToUInt16Bits(salientWeights[i]));
            WriteLittleBit2HybridTensor(name, tensor, salientColIndices, weightKind, bytes);
        }
    }

    public void WriteLittleBit2HybridTensor(
        string name,
        LittleBit2Tensor tensor,
        ReadOnlySpan<uint> salientColIndices,
        GltbTensorKind weightKind,
        ReadOnlySpan<byte> salientWeightBytes)
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        ArgumentNullException.ThrowIfNull(tensor);
        EnsureWritable();
        EnsureUniqueName(name);

        if (salientColIndices.Length == 0 || salientColIndices.Length > tensor.Cols)
            throw new ArgumentOutOfRangeException(nameof(salientColIndices), salientColIndices.Length, $"Salient column count must be in [1, {tensor.Cols}].");

        long prev = -1;
        for (int i = 0; i < salientColIndices.Length; i++)
        {
            uint col = salientColIndices[i];
            if (col >= (uint)tensor.Cols)
                throw new ArgumentOutOfRangeException(nameof(salientColIndices), col, $"Salient column index {col} out of range [0, {tensor.Cols - 1}].");
            if (col <= prev)
                throw new ArgumentException($"Salient column indices must be strictly ascending and unique (index {i}: {col} <= {prev}).", nameof(salientColIndices));
            prev = col;
        }

        if (weightKind != GltbTensorKind.F16 && weightKind != GltbTensorKind.Q8_0Aligned)
            throw new NotSupportedException($"Unsupported salient weight kind {weightKind}. Expected F16 or Q8_0Aligned.");

        long expectedBytes = weightKind == GltbTensorKind.F16
            ? checked((long)tensor.Rows * salientColIndices.Length * 2L)
            : GpuQuantBlocks.GetQ8MatrixByteCount(tensor.Rows, salientColIndices.Length);
        if (salientWeightBytes.Length != expectedBytes)
            throw new ArgumentException($"Salient weight bytes length ({salientWeightBytes.Length}) does not match expected ({expectedBytes}).", nameof(salientWeightBytes));

        long offset = AlignStreamPosition(DataAlignment);
        tensor.WriteTo(_stream);
        AlignStreamPosition(16);

        Span<byte> sltHeader = stackalloc byte[GltbSalientBlock.HeaderByteSize];
        BinaryPrimitives.WriteUInt32LittleEndian(sltHeader.Slice(0, 4), GltbSalientBlock.Magic);
        BinaryPrimitives.WriteUInt32LittleEndian(sltHeader.Slice(4, 4), (uint)salientColIndices.Length);
        BinaryPrimitives.WriteUInt32LittleEndian(sltHeader.Slice(8, 4), (uint)weightKind);
        BinaryPrimitives.WriteUInt32LittleEndian(sltHeader.Slice(12, 4), 0u);
        _stream.Write(sltHeader);

        if (BitConverter.IsLittleEndian)
        {
            _stream.Write(MemoryMarshal.AsBytes(salientColIndices));
        }
        else
        {
            Span<byte> u32Buf = stackalloc byte[4];
            for (int i = 0; i < salientColIndices.Length; i++)
            {
                BinaryPrimitives.WriteUInt32LittleEndian(u32Buf, salientColIndices[i]);
                _stream.Write(u32Buf);
            }
        }
        AlignStreamPosition(16);

        _stream.Write(salientWeightBytes);
        AlignStreamPosition(16);

        long length = _stream.Position - offset;

        _entries.Add(new GltbTensorEntry
        {
            Name = name,
            Kind = GltbTensorKind.LittleBit2Hybrid,
            Rows = tensor.Rows,
            Cols = tensor.Cols,
            ByteOffset = offset,
            ByteLength = length,
            PrimaryRank = tensor.Primary.Rank,
            ResidualRank = tensor.Residual?.Rank ?? 0,
            SalientCount = salientColIndices.Length,
            SalientWeightKind = weightKind
        });
    }

    public void WriteTensor(
        string name,
        GltbTensorKind kind,
        int rows,
        int cols,
        ReadOnlySpan<byte> payload,
        int primaryRank = 0,
        int residualRank = 0)
    {
        ArgumentException.ThrowIfNullOrEmpty(name);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(cols);
        if (kind == GltbTensorKind.LittleBit2 || kind == GltbTensorKind.LittleBit2Hybrid)
            throw new ArgumentException("Use WriteLittleBit2Tensor / WriteLittleBit2HybridTensor for LittleBit2 tensors.", nameof(kind));
        if (!Enum.IsDefined(kind))
            throw new ArgumentException($"Unsupported tensor kind {(int)kind}.", nameof(kind));
        long expectedBytes = kind switch
        {
            GltbTensorKind.F32 => checked((long)rows * cols * sizeof(float)),
            GltbTensorKind.F16 => checked((long)rows * cols * 2L),
            GltbTensorKind.Q8_0Aligned => GpuQuantBlocks.GetQ8MatrixByteCount(rows, cols),
            GltbTensorKind.Q4_0Aligned => GpuQuantBlocks.GetQ4MatrixByteCount(rows, cols),
            _ => throw new ArgumentException($"Unsupported tensor kind {kind}.", nameof(kind))
        };
        if (payload.Length != expectedBytes)
            throw new ArgumentException($"Tensor '{name}' payload length ({payload.Length}) does not match expected ({expectedBytes}) for {kind} {rows}x{cols}.", nameof(payload));
        EnsureWritable();
        EnsureUniqueName(name);

        long offset = AlignStreamPosition(DataAlignment);
        _stream.Write(payload);
        long length = payload.Length;

        _entries.Add(new GltbTensorEntry
        {
            Name = name,
            Kind = kind,
            Rows = rows,
            Cols = cols,
            ByteOffset = offset,
            ByteLength = length,
            PrimaryRank = primaryRank,
            ResidualRank = residualRank
        });
    }

    public void WriteFloatTensor(string name, int rows, int cols, ReadOnlySpan<float> values)
    {
        long expected = (long)rows * cols;
        if (values.Length != expected)
            throw new ArgumentException($"Tensor '{name}' element count ({values.Length}) does not match ({rows}x{cols}).", nameof(values));
        WriteTensor(name, GltbTensorKind.F32, rows, cols, MemoryMarshal.AsBytes(values));
    }

    public void Finish(GltbModelConfig config, GltbTokenizerData tokenizer)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(tokenizer);
        EnsureWritable();

        long jsonOffset = AlignStreamPosition(DataAlignment);
        var doc = new GltbHeaderDocument
        {
            Config = config,
            Tokenizer = tokenizer,
            Tensors = _entries
        };

        byte[] jsonBytes = JsonSerializer.SerializeToUtf8Bytes(doc, GltbJsonContext.Default.GltbHeaderDocument);
        _stream.Write(jsonBytes);

        // Patch 32-byte header with metadata offset & length.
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

    private void EnsureWritable()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_finished)
            throw new InvalidOperationException("GltbWriter has already finished writing.");
    }

    private void EnsureUniqueName(string name)
    {
        if (!_seenNames.Add(name))
            throw new ArgumentException($"Duplicate tensor name '{name}' in .gltb container.", nameof(name));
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
/// Streaming reader for <c>.gltb</c> model containers.
/// Reads metadata once and allows O(1) seeked reads per tensor so large models can stream straight to VRAM.
/// </summary>
public sealed class GltbReader : IDisposable
{
    private readonly Stream _stream;
    private readonly bool _leaveOpen;
    private readonly Dictionary<string, GltbTensorEntry> _entriesByName = new(StringComparer.Ordinal);
    private bool _disposed;

    public GltbModelConfig Config { get; }
    public GltbTokenizerData Tokenizer { get; }
    public IReadOnlyList<GltbTensorEntry> Tensors { get; }
    public long DataStartOffset { get; }

    public GltbReader(string filePath)
        : this(new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 1024 * 1024), leaveOpen: false)
    {
    }

    public GltbReader(Stream stream, bool leaveOpen = false)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead || !stream.CanSeek)
            throw new ArgumentException("GltbReader requires a readable and seekable stream.", nameof(stream));

        _stream = stream;
        _leaveOpen = leaveOpen;

        try
        {
            if (_stream.Length < GltbWriter.DataAlignment)
                throw new InvalidDataException($"Stream too short ({_stream.Length} bytes) to be a valid .gltb file.");

            _stream.Seek(0, SeekOrigin.Begin);
            Span<byte> header = stackalloc byte[GltbWriter.HeaderSize];
            ReadExact(_stream, header);

            uint magic = BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(0, 4));
            if (magic != GltbWriter.Magic)
                throw new InvalidDataException($"Invalid .gltb magic: 0x{magic:X8}.");

            uint version = BinaryPrimitives.ReadUInt32LittleEndian(header.Slice(4, 4));
            if (version != GltbWriter.Version)
                throw new InvalidDataException($"Unsupported .gltb version: {version}.");

            ulong jsonOffset = BinaryPrimitives.ReadUInt64LittleEndian(header.Slice(8, 8));
            ulong jsonLength = BinaryPrimitives.ReadUInt64LittleEndian(header.Slice(16, 8));
            ulong dataStart = BinaryPrimitives.ReadUInt64LittleEndian(header.Slice(24, 8));

            if (jsonLength == 0 || jsonLength > 256UL * 1024 * 1024)
                throw new InvalidDataException($"Invalid .gltb JSON header length: {jsonLength}.");
            if (jsonOffset > (ulong)_stream.Length || jsonLength > (ulong)_stream.Length - jsonOffset)
                throw new InvalidDataException(".gltb JSON metadata bounds exceed stream length.");

            DataStartOffset = checked((long)dataStart);

            _stream.Seek(checked((long)jsonOffset), SeekOrigin.Begin);
            byte[] jsonBytes = new byte[(int)jsonLength];
            ReadExact(_stream, jsonBytes);

            GltbHeaderDocument doc = JsonSerializer.Deserialize(jsonBytes, GltbJsonContext.Default.GltbHeaderDocument)
                ?? throw new InvalidDataException("Failed to deserialize .gltb header JSON.");

            var rawConfig = doc.Config ?? new GltbModelConfig();
            ValidateConfig(rawConfig, jsonBytes);
            Config = rawConfig.NormalizeDefaults();
            Tokenizer = doc.Tokenizer ?? new GltbTokenizerData();
            var tensors = doc.Tensors ?? [];
            Tensors = tensors;

            foreach (var entry in tensors)
            {
                if (string.IsNullOrEmpty(entry.Name))
                    throw new InvalidDataException("Tensor entry in .gltb header has an empty name.");
                if (!Enum.IsDefined(entry.Kind))
                    throw new InvalidDataException($"Tensor '{entry.Name}' has unsupported tensor kind {(int)entry.Kind}.");
                if (entry.SalientWeightKind != 0 && !Enum.IsDefined(entry.SalientWeightKind))
                    throw new InvalidDataException($"Tensor '{entry.Name}' has unsupported salient weight kind {(int)entry.SalientWeightKind}.");
                if (entry.Kind == GltbTensorKind.LittleBit2Hybrid &&
                    entry.SalientWeightKind != 0 &&
                    entry.SalientWeightKind != GltbTensorKind.F16 &&
                    entry.SalientWeightKind != GltbTensorKind.Q8_0Aligned)
                {
                    throw new InvalidDataException($"Tensor '{entry.Name}' has unsupported salient weight kind {entry.SalientWeightKind}.");
                }
                if (entry.Rows <= 0 || entry.Cols <= 0)
                    throw new InvalidDataException($"Tensor '{entry.Name}' has invalid dimensions {entry.Rows}x{entry.Cols}: must be > 0.");

                if (entry.ByteOffset < 0 || entry.ByteLength < 0 ||
                    entry.ByteOffset > _stream.Length ||
                    entry.ByteLength > _stream.Length - entry.ByteOffset)
                {
                    throw new InvalidDataException($"Tensor '{entry.Name}' bounds [{entry.ByteOffset}, +{entry.ByteLength}] exceed file size {_stream.Length}.");
                }
                if (!_entriesByName.TryAdd(entry.Name, entry))
                    throw new InvalidDataException($"Duplicate tensor name '{entry.Name}' in .gltb metadata.");
            }
        }
        catch
        {
            if (!_leaveOpen)
                _stream.Dispose();
            throw;
        }
    }

    private static void ValidateConfig(GltbModelConfig cfg, ReadOnlyMemory<byte> jsonBytes)
    {
        if (!Enum.IsDefined(cfg.Architecture))
            throw new InvalidDataException($"Unsupported .gltb Config.Architecture {(int)cfg.Architecture}.");
        if (!Enum.IsDefined(cfg.RopeLayout))
            throw new InvalidDataException($"Unsupported .gltb Config.RopeLayout {(int)cfg.RopeLayout}.");
        if (cfg.EmbedQuantKind != 0 && !Enum.IsDefined(cfg.EmbedQuantKind))
            throw new InvalidDataException($"Unsupported .gltb Config.EmbedQuantKind {(int)cfg.EmbedQuantKind}.");
        if (cfg.LmHeadQuantKind != 0 && !Enum.IsDefined(cfg.LmHeadQuantKind))
            throw new InvalidDataException($"Unsupported .gltb Config.LmHeadQuantKind {(int)cfg.LmHeadQuantKind}.");
        if (cfg.MaxPositionEmbeddings < 0)
            throw new InvalidDataException($"Invalid .gltb Config.MaxPositionEmbeddings ({cfg.MaxPositionEmbeddings}): must be >= 0.");

        using var rawDoc = JsonDocument.Parse(jsonBytes);
        JsonElement configElem = default;
        bool hasConfigObj = rawDoc.RootElement.ValueKind == JsonValueKind.Object &&
                            rawDoc.RootElement.TryGetProperty("Config", out configElem) &&
                            configElem.ValueKind == JsonValueKind.Object;

        bool HasConfigProp(string name) =>
            hasConfigObj &&
            configElem.TryGetProperty(name, out var prop) &&
            prop.ValueKind != JsonValueKind.Null;

        if (cfg.VocabSize < 0 || (HasConfigProp("VocabSize") && cfg.VocabSize <= 0))
            throw new InvalidDataException($"Invalid .gltb Config.VocabSize ({cfg.VocabSize}): must be > 0.");
        if (cfg.HiddenSize < 0 || (HasConfigProp("HiddenSize") && cfg.HiddenSize <= 0))
            throw new InvalidDataException($"Invalid .gltb Config.HiddenSize ({cfg.HiddenSize}): must be > 0.");
        if (cfg.IntermediateSize < 0 || (HasConfigProp("IntermediateSize") && cfg.IntermediateSize <= 0))
            throw new InvalidDataException($"Invalid .gltb Config.IntermediateSize ({cfg.IntermediateSize}): must be > 0.");
        if (cfg.NumLayers < 0 || (HasConfigProp("NumLayers") && cfg.NumLayers <= 0))
            throw new InvalidDataException($"Invalid .gltb Config.NumLayers ({cfg.NumLayers}): must be > 0.");
        if (cfg.NumAttentionHeads < 0 || (HasConfigProp("NumAttentionHeads") && cfg.NumAttentionHeads <= 0))
            throw new InvalidDataException($"Invalid .gltb Config.NumAttentionHeads ({cfg.NumAttentionHeads}): must be > 0.");
        if (cfg.NumKeyValueHeads < 0 || (HasConfigProp("NumKeyValueHeads") && cfg.NumKeyValueHeads <= 0))
            throw new InvalidDataException($"Invalid .gltb Config.NumKeyValueHeads ({cfg.NumKeyValueHeads}): must be > 0.");
        if (cfg.HeadDim < 0 || (HasConfigProp("HeadDim") && cfg.HeadDim <= 0))
            throw new InvalidDataException($"Invalid .gltb Config.HeadDim ({cfg.HeadDim}): must be > 0.");
        if (cfg.NumAttentionHeads > 0 && cfg.NumKeyValueHeads > 0 &&
            (cfg.NumAttentionHeads < cfg.NumKeyValueHeads || cfg.NumAttentionHeads % cfg.NumKeyValueHeads != 0))
        {
            throw new InvalidDataException(
                $"Invalid .gltb GQA configuration: NumAttentionHeads ({cfg.NumAttentionHeads}) must be a positive multiple of NumKeyValueHeads ({cfg.NumKeyValueHeads}).");
        }

        if (!float.IsFinite(cfg.RmsNormEps) || cfg.RmsNormEps < 0.0f || (HasConfigProp("RmsNormEps") && cfg.RmsNormEps <= 0.0f))
            throw new InvalidDataException($"Invalid .gltb Config.RmsNormEps ({FormatFloat(cfg.RmsNormEps)}): must be finite and > 0.");
        if (!float.IsFinite(cfg.RopeTheta) || cfg.RopeTheta < 0.0f || (HasConfigProp("RopeTheta") && cfg.RopeTheta <= 0.0f))
            throw new InvalidDataException($"Invalid .gltb Config.RopeTheta ({FormatFloat(cfg.RopeTheta)}): must be finite and > 0.");
        if (!float.IsFinite(cfg.RopeFreqScale) || cfg.RopeFreqScale < 0.0f || (HasConfigProp("RopeFreqScale") && cfg.RopeFreqScale <= 0.0f))
            throw new InvalidDataException($"Invalid .gltb Config.RopeFreqScale ({FormatFloat(cfg.RopeFreqScale)}): must be finite and > 0.");
        if (!float.IsFinite(cfg.RopeScalingFactor) || cfg.RopeScalingFactor < 0.0f)
            throw new InvalidDataException($"Invalid .gltb Config.RopeScalingFactor ({FormatFloat(cfg.RopeScalingFactor)}): must be finite and >= 0.");
        if (!float.IsFinite(cfg.RopeYarnBetaFast) || cfg.RopeYarnBetaFast < 0.0f || (HasConfigProp("RopeYarnBetaFast") && cfg.RopeYarnBetaFast <= 0.0f))
            throw new InvalidDataException($"Invalid .gltb Config.RopeYarnBetaFast ({FormatFloat(cfg.RopeYarnBetaFast)}): must be finite and > 0.");
        if (!float.IsFinite(cfg.RopeYarnBetaSlow) || cfg.RopeYarnBetaSlow < 0.0f || (HasConfigProp("RopeYarnBetaSlow") && cfg.RopeYarnBetaSlow <= 0.0f))
            throw new InvalidDataException($"Invalid .gltb Config.RopeYarnBetaSlow ({FormatFloat(cfg.RopeYarnBetaSlow)}): must be finite and > 0.");
        if (!float.IsFinite(cfg.RopeYarnAttnFactor) || cfg.RopeYarnAttnFactor < 0.0f || (HasConfigProp("RopeYarnAttnFactor") && cfg.RopeYarnAttnFactor <= 0.0f))
            throw new InvalidDataException($"Invalid .gltb Config.RopeYarnAttnFactor ({FormatFloat(cfg.RopeYarnAttnFactor)}): must be finite and > 0.");
        if (!double.IsFinite(cfg.TargetBpw) || !double.IsFinite(cfg.ActualBodyBpw) || !double.IsFinite(cfg.SalientFraction))
            throw new InvalidDataException("Invalid .gltb Config metadata: BPW and SalientFraction must be finite.");

        if (!string.IsNullOrWhiteSpace(cfg.RopeScalingType))
        {
            if (HasConfigProp("RopeScalingFactor") && cfg.RopeScalingFactor <= 0.0f)
                throw new InvalidDataException($"Invalid .gltb Config.RopeScalingFactor ({FormatFloat(cfg.RopeScalingFactor)}) for RopeScalingType='{cfg.RopeScalingType}': must be > 0.");

            if (string.Equals(cfg.RopeScalingType, "yarn", StringComparison.OrdinalIgnoreCase))
            {
                if (HasConfigProp("RopeYarnBetaFast") && cfg.RopeYarnBetaFast <= 0.0f)
                    throw new InvalidDataException($"Invalid .gltb Config.RopeYarnBetaFast ({FormatFloat(cfg.RopeYarnBetaFast)}) for YaRN RoPE: must be > 0.");
                if (HasConfigProp("RopeYarnBetaSlow") && cfg.RopeYarnBetaSlow <= 0.0f)
                    throw new InvalidDataException($"Invalid .gltb Config.RopeYarnBetaSlow ({FormatFloat(cfg.RopeYarnBetaSlow)}) for YaRN RoPE: must be > 0.");
                if (HasConfigProp("RopeYarnAttnFactor") && cfg.RopeYarnAttnFactor <= 0.0f)
                    throw new InvalidDataException($"Invalid .gltb Config.RopeYarnAttnFactor ({FormatFloat(cfg.RopeYarnAttnFactor)}) for YaRN RoPE: must be > 0.");
            }
        }
    }

    private static string FormatFloat(float value) =>
        float.IsFinite(value) ? value.ToString(CultureInfo.InvariantCulture) : "non-finite";

    public bool HasTensor(string name) => _entriesByName.ContainsKey(name);

    public bool TryGetEntry(string name, out GltbTensorEntry entry) =>
        _entriesByName.TryGetValue(name, out entry!);

    public GltbTensorEntry GetEntry(string name)
    {
        if (!_entriesByName.TryGetValue(name, out var entry))
            throw new KeyNotFoundException($"Tensor '{name}' not found in .gltb file.");
        return entry;
    }

    public byte[] ReadTensorBytes(string name)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var entry = GetEntry(name);
        if (entry.ByteLength > int.MaxValue)
            throw new InvalidOperationException($"Tensor '{name}' byte length ({entry.ByteLength}) exceeds single array limit.");

        byte[] data = new byte[(int)entry.ByteLength];
        _stream.Seek(entry.ByteOffset, SeekOrigin.Begin);
        ReadExact(_stream, data);
        return data;
    }

    public void ReadTensorInto(string name, Span<byte> destination)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var entry = GetEntry(name);
        if (destination.Length < entry.ByteLength)
            throw new ArgumentException($"Destination buffer ({destination.Length}) smaller than tensor '{name}' ({entry.ByteLength}).", nameof(destination));

        _stream.Seek(entry.ByteOffset, SeekOrigin.Begin);
        ReadExact(_stream, destination.Slice(0, checked((int)entry.ByteLength)));
    }

    public LittleBit2Tensor ReadLittleBit2Tensor(string name)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var entry = GetEntry(name);
        if (entry.Kind != GltbTensorKind.LittleBit2)
            throw new InvalidDataException($"Tensor '{name}' has kind {entry.Kind}, expected LittleBit2.");

        _stream.Seek(entry.ByteOffset, SeekOrigin.Begin);
        var tensor = LittleBit2Tensor.ReadFrom(_stream);
        if (tensor.Rows != entry.Rows || tensor.Cols != entry.Cols)
            throw new InvalidDataException($"Tensor '{name}' LTB2 shape ({tensor.Rows}x{tensor.Cols}) does not match entry ({entry.Rows}x{entry.Cols}).");
        if (_stream.Position - entry.ByteOffset != entry.ByteLength)
            throw new InvalidDataException($"Tensor '{name}' LittleBit2 length mismatch.");
        return tensor;
    }

    public (LittleBit2Tensor Tensor, GltbSalientBlock Salient) ReadLittleBit2HybridTensor(string name)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var entry = GetEntry(name);
        if (entry.Kind != GltbTensorKind.LittleBit2Hybrid)
            throw new InvalidDataException($"Tensor '{name}' has kind {entry.Kind}, expected LittleBit2Hybrid.");

        _stream.Seek(entry.ByteOffset, SeekOrigin.Begin);
        var tensor = LittleBit2Tensor.ReadFrom(_stream);
        if (tensor.Rows != entry.Rows || tensor.Cols != entry.Cols)
            throw new InvalidDataException($"Tensor '{name}' LTB2 shape ({tensor.Rows}x{tensor.Cols}) does not match entry ({entry.Rows}x{entry.Cols}).");

        SkipAlignmentPadding(entry.ByteOffset, 16);

        Span<byte> sltHeader = stackalloc byte[GltbSalientBlock.HeaderByteSize];
        ReadExact(_stream, sltHeader);

        uint magic = BinaryPrimitives.ReadUInt32LittleEndian(sltHeader.Slice(0, 4));
        if (magic != GltbSalientBlock.Magic)
            throw new InvalidDataException($"Tensor '{name}' invalid salient block magic: 0x{magic:X8}.");

        uint salientCountU32 = BinaryPrimitives.ReadUInt32LittleEndian(sltHeader.Slice(4, 4));
        if (salientCountU32 == 0 || salientCountU32 > (uint)entry.Cols)
            throw new InvalidDataException($"Tensor '{name}' invalid salient column count: {salientCountU32} (cols={entry.Cols}).");
        int salientCount = (int)salientCountU32;

        if (entry.SalientCount > 0 && entry.SalientCount != salientCount)
            throw new InvalidDataException($"Tensor '{name}' salient count mismatch: header={salientCount}, metadata={entry.SalientCount}.");

        var weightKind = (GltbTensorKind)BinaryPrimitives.ReadUInt32LittleEndian(sltHeader.Slice(8, 4));
        if (weightKind != GltbTensorKind.F16 && weightKind != GltbTensorKind.Q8_0Aligned)
            throw new InvalidDataException($"Tensor '{name}' unsupported salient weight kind: {weightKind}.");
        if (entry.SalientWeightKind != 0 && entry.SalientWeightKind != weightKind)
            throw new InvalidDataException($"Tensor '{name}' salient weight kind mismatch: header={weightKind}, metadata={entry.SalientWeightKind}.");

        uint[] colIndices = new uint[salientCount];
        if (BitConverter.IsLittleEndian)
        {
            ReadExact(_stream, MemoryMarshal.AsBytes(colIndices.AsSpan()));
        }
        else
        {
            Span<byte> u32Buf = stackalloc byte[4];
            for (int i = 0; i < salientCount; i++)
            {
                ReadExact(_stream, u32Buf);
                colIndices[i] = BinaryPrimitives.ReadUInt32LittleEndian(u32Buf);
            }
        }

        long prev = -1;
        for (int i = 0; i < salientCount; i++)
        {
            uint col = colIndices[i];
            if (col >= (uint)entry.Cols || col <= prev)
                throw new InvalidDataException($"Tensor '{name}' invalid or non-ascending salient column index {col} at slot {i}.");
            prev = col;
        }

        SkipAlignmentPadding(entry.ByteOffset, 16);

        long expectedWeightBytes = weightKind == GltbTensorKind.F16
            ? checked((long)entry.Rows * salientCount * 2L)
            : GpuQuantBlocks.GetQ8MatrixByteCount(entry.Rows, salientCount);
        byte[] weightBytes = new byte[checked((int)expectedWeightBytes)];
        ReadExact(_stream, weightBytes);

        if (!BitConverter.IsLittleEndian && weightKind == GltbTensorKind.F16)
        {
            for (int i = 0; i < weightBytes.Length; i += 2)
            {
                ushort v = BinaryPrimitives.ReadUInt16LittleEndian(weightBytes.AsSpan(i, 2));
                MemoryMarshal.Write(weightBytes.AsSpan(i, 2), in v);
            }
        }

        SkipAlignmentPadding(entry.ByteOffset, 16);

        if (_stream.Position - entry.ByteOffset != entry.ByteLength)
            throw new InvalidDataException($"Tensor '{name}' LittleBit2Hybrid length mismatch (read {_stream.Position - entry.ByteOffset}, expected {entry.ByteLength}).");

        return (tensor, new GltbSalientBlock(entry.Rows, weightKind, colIndices, weightBytes));
    }

    public float[] ReadFloatTensor(string name)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var entry = GetEntry(name);
        int count = checked(entry.Rows * entry.Cols);
        float[] result = new float[count];

        if (entry.Kind == GltbTensorKind.LittleBit2Hybrid)
        {
            var (ltb, salient) = ReadLittleBit2HybridTensor(name);
            LittleBit2Quantizer.Dequantize(ltb, result);
            int k = salient.SalientCount;
            uint[] cols = salient.ColIndices;

            if (salient.WeightKind == GltbTensorKind.F16)
            {
                var halves = salient.WeightsAsHalf();
                for (int r = 0; r < entry.Rows; r++)
                {
                    int dstRowOff = r * entry.Cols;
                    int salRowOff = r * k;
                    for (int s = 0; s < k; s++)
                        result[dstRowOff + (int)cols[s]] += (float)halves[salRowOff + s];
                }
            }
            else
            {
                float[] salF32 = new float[checked(entry.Rows * k)];
                GpuQuantBlocks.DequantizeQ8_0Aligned(salient.WeightBytes, entry.Rows, k, salF32);
                for (int r = 0; r < entry.Rows; r++)
                {
                    int dstRowOff = r * entry.Cols;
                    int salRowOff = r * k;
                    for (int s = 0; s < k; s++)
                        result[dstRowOff + (int)cols[s]] += salF32[salRowOff + s];
                }
            }

            return result;
        }

        byte[] raw = ReadTensorBytes(name);

        switch (entry.Kind)
        {
            case GltbTensorKind.F32:
            {
                long expectedBytes = checked((long)count * sizeof(float));
                if (raw.Length < expectedBytes)
                    throw new InvalidDataException($"Tensor '{name}' F32 payload length ({raw.Length}) is smaller than expected ({expectedBytes}).");
                MemoryMarshal.Cast<byte, float>(raw).Slice(0, count).CopyTo(result);
                break;
            }
            case GltbTensorKind.F16:
            {
                long expectedBytes = checked((long)count * 2L);
                if (raw.Length < expectedBytes)
                    throw new InvalidDataException($"Tensor '{name}' F16 payload length ({raw.Length}) is smaller than expected ({expectedBytes}).");
                var halves = MemoryMarshal.Cast<byte, Half>(raw);
                for (int i = 0; i < count; i++)
                    result[i] = (float)halves[i];
                break;
            }
            case GltbTensorKind.Q8_0Aligned:
            {
                long expectedBytes = GpuQuantBlocks.GetQ8MatrixByteCount(entry.Rows, entry.Cols);
                if (raw.Length < expectedBytes)
                    throw new InvalidDataException($"Tensor '{name}' Q8_0Aligned payload length ({raw.Length}) is smaller than expected ({expectedBytes}).");
                GpuQuantBlocks.DequantizeQ8_0Aligned(raw, entry.Rows, entry.Cols, result);
                break;
            }
            case GltbTensorKind.Q4_0Aligned:
            {
                long expectedBytes = GpuQuantBlocks.GetQ4MatrixByteCount(entry.Rows, entry.Cols);
                if (raw.Length < expectedBytes)
                    throw new InvalidDataException($"Tensor '{name}' Q4_0Aligned payload length ({raw.Length}) is smaller than expected ({expectedBytes}).");
                GpuQuantBlocks.DequantizeQ4_0Aligned(raw, entry.Rows, entry.Cols, result);
                break;
            }
            case GltbTensorKind.LittleBit2:
            {
                var ltb = LittleBit2Tensor.FromBytes(raw);
                if (ltb.Rows != entry.Rows || ltb.Cols != entry.Cols)
                    throw new InvalidDataException($"Tensor '{name}' LTB2 shape ({ltb.Rows}x{ltb.Cols}) does not match entry ({entry.Rows}x{entry.Cols}).");
                LittleBit2Quantizer.Dequantize(ltb, result);
                break;
            }
            default:
                throw new NotSupportedException($"Unsupported tensor kind {entry.Kind}.");
        }

        return result;
    }

    private void SkipAlignmentPadding(long baseOffset, int alignment)
    {
        long rel = _stream.Position - baseOffset;
        long pad = (alignment - (rel & (alignment - 1))) & (alignment - 1);
        if (pad > 0)
            _stream.Seek(pad, SeekOrigin.Current);
    }

    private static void ReadExact(Stream stream, Span<byte> buffer)
    {
        int read = stream.ReadAtLeast(buffer, buffer.Length, throwOnEndOfStream: false);
        if (read < buffer.Length)
            throw new EndOfStreamException($"Unexpected end of .gltb stream: expected {buffer.Length} bytes, got {read}.");
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (!_leaveOpen)
            _stream.Dispose();
    }
}
