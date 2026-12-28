namespace Glacier.LittleBit.Format;

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text.Json.Serialization;

/// <summary>
/// Supported dense transformer architectures in the standalone .gltb runtime.
/// </summary>
public enum GltbArchitecture : byte
{
    Llama = 0,
    Qwen2 = 1,
    Qwen3 = 2
}

/// <summary>
/// Tensor storage encoding inside a .gltb container.
/// </summary>
public enum GltbTensorKind : byte
{
    LittleBit2 = 1,
    Q8_0Aligned = 2,
    Q4_0Aligned = 3,
    F16 = 4,
    F32 = 5,
    LittleBit2Hybrid = 6
}

/// <summary>
/// Rotary position embedding pairing layout.
/// </summary>
public enum GltbRopeLayout : byte
{
    NeoX = 0,
    Interleaved = 1
}

/// <summary>
/// Model hyperparameters and quantization metadata stored in a .gltb container.
/// </summary>
public sealed record GltbModelConfig
{
    public GltbArchitecture Architecture { get; init; }
    public string ModelName { get; init; } = string.Empty;
    public int VocabSize { get; init; }
    public int HiddenSize { get; init; }
    public int IntermediateSize { get; init; }
    public int NumLayers { get; init; }
    public int NumAttentionHeads { get; init; }
    public int NumKeyValueHeads { get; init; }
    public int HeadDim { get; init; }
    public int MaxPositionEmbeddings { get; init; } = 32768;
    public float RmsNormEps { get; init; } = 1e-6f;
    public float RopeTheta { get; init; } = 10000.0f;
    public float RopeFreqScale { get; init; } = 1.0f;
    public GltbRopeLayout RopeLayout { get; init; } = GltbRopeLayout.NeoX;
    public bool HasQkvBias { get; init; }
    public bool HasQkNorm { get; init; }
    public bool TiedEmbeddings { get; init; }
    public int BosTokenId { get; init; } = -1;
    public int[] EosTokenIds { get; init; } = [];
    public double TargetBpw { get; init; }
    public double ActualBodyBpw { get; init; }
    public GltbTensorKind EmbedQuantKind { get; init; } = GltbTensorKind.Q8_0Aligned;
    public GltbTensorKind LmHeadQuantKind { get; init; } = GltbTensorKind.Q8_0Aligned;
    public double SalientFraction { get; init; }
    public string? SalientMethod { get; init; }
    public string? RopeScalingType { get; init; }
    public float RopeScalingFactor { get; init; } = 1.0f;
    public int RopeOriginalContextLength { get; init; }
    public float RopeYarnBetaFast { get; init; } = 32.0f;
    public float RopeYarnBetaSlow { get; init; } = 1.0f;
    public float RopeYarnAttnFactor { get; init; } = 1.0f;

    /// <summary>
    /// Restores non-zero default hyperparameters when omitted or zeroed during JSON deserialization
    /// of legacy <c>.gltb</c> files.
    /// </summary>
    public GltbModelConfig NormalizeDefaults()
    {
        return this with
        {
            ModelName = ModelName ?? string.Empty,
            MaxPositionEmbeddings = MaxPositionEmbeddings > 0 ? MaxPositionEmbeddings : 32768,
            RmsNormEps = RmsNormEps > 0.0f && float.IsFinite(RmsNormEps) ? RmsNormEps : 1e-6f,
            RopeTheta = RopeTheta > 0.0f && float.IsFinite(RopeTheta) ? RopeTheta : 10000.0f,
            RopeFreqScale = RopeFreqScale > 0.0f && float.IsFinite(RopeFreqScale) ? RopeFreqScale : 1.0f,
            EosTokenIds = EosTokenIds ?? [],
            EmbedQuantKind = EmbedQuantKind != 0 ? EmbedQuantKind : GltbTensorKind.Q8_0Aligned,
            LmHeadQuantKind = LmHeadQuantKind != 0 ? LmHeadQuantKind : GltbTensorKind.Q8_0Aligned,
            RopeScalingFactor = RopeScalingFactor > 0.0f && float.IsFinite(RopeScalingFactor) ? RopeScalingFactor : 1.0f,
            RopeYarnBetaFast = RopeYarnBetaFast > 0.0f && float.IsFinite(RopeYarnBetaFast) ? RopeYarnBetaFast : 32.0f,
            RopeYarnBetaSlow = RopeYarnBetaSlow > 0.0f && float.IsFinite(RopeYarnBetaSlow) ? RopeYarnBetaSlow : 1.0f,
            RopeYarnAttnFactor = RopeYarnAttnFactor > 0.0f && float.IsFinite(RopeYarnAttnFactor) ? RopeYarnAttnFactor : 1.0f
        };
    }
}

/// <summary>
/// Embedded tokenizer vocabulary, merges, and special token definitions for standalone .gltb execution.
/// </summary>
public sealed record GltbTokenizerData
{
    public string[] Tokens { get; init; } = [];
    public float[]? Scores { get; init; }
    public string[]? Merges { get; init; }
    public string ModelType { get; init; } = "gpt2";
    public Dictionary<string, int>? AddedTokens { get; init; }
    public string? ChatTemplate { get; init; }
    public bool AddBosToken { get; init; }
    public bool AddEosToken { get; init; }
}

/// <summary>
/// Byte-offset directory entry for a single tensor in a .gltb file.
/// </summary>
public sealed record GltbTensorEntry
{
    public string Name { get; init; } = string.Empty;
    public GltbTensorKind Kind { get; init; }
    public int Rows { get; init; }
    public int Cols { get; init; }
    public long ByteOffset { get; init; }
    public long ByteLength { get; init; }
    public int PrimaryRank { get; init; }
    public int ResidualRank { get; init; }
    public int SalientCount { get; init; }
    public GltbTensorKind SalientWeightKind { get; init; }
}

/// <summary>
/// High-precision salient-column weight payload appended after the <c>LTB2</c> payload
/// for <see cref="GltbTensorKind.LittleBit2Hybrid"/> tensors.
/// </summary>
public sealed class GltbSalientBlock
{
    public const uint Magic = 0x534C5431u; // "SLT1" LE
    public const int HeaderByteSize = 16;

    public int Rows { get; }
    public int SalientCount => ColIndices.Length;
    public GltbTensorKind WeightKind { get; }
    public uint[] ColIndices { get; }
    public byte[] WeightBytes { get; }

    public GltbSalientBlock(int rows, GltbTensorKind weightKind, uint[] colIndices, byte[] weightBytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentNullException.ThrowIfNull(colIndices);
        ArgumentNullException.ThrowIfNull(weightBytes);
        if (colIndices.Length == 0)
            throw new ArgumentException("Salient block must contain at least one column index.", nameof(colIndices));
        if (weightKind != GltbTensorKind.F16 && weightKind != GltbTensorKind.Q8_0Aligned)
            throw new NotSupportedException($"Unsupported salient weight kind: {weightKind}. Expected F16 or Q8_0Aligned.");

        long expectedBytes = weightKind == GltbTensorKind.F16
            ? checked((long)rows * colIndices.Length * 2L)
            : GpuQuantBlocks.GetQ8MatrixByteCount(rows, colIndices.Length);
        if (weightBytes.Length != expectedBytes)
            throw new ArgumentException($"Salient weight bytes length ({weightBytes.Length}) does not match expected ({expectedBytes}).", nameof(weightBytes));

        Rows = rows;
        WeightKind = weightKind;
        ColIndices = colIndices;
        WeightBytes = weightBytes;
    }

    public ReadOnlySpan<Half> WeightsAsHalf()
    {
        if (WeightKind != GltbTensorKind.F16)
            throw new InvalidOperationException($"Salient block weight kind is {WeightKind}, not F16.");
        return MemoryMarshal.Cast<byte, Half>(WeightBytes.AsSpan());
    }
}

/// <summary>
/// Root metadata document serialized inside a .gltb file.
/// </summary>
public sealed record GltbHeaderDocument
{
    public GltbModelConfig Config { get; init; } = new();
    public GltbTokenizerData Tokenizer { get; init; } = new();
    public List<GltbTensorEntry> Tensors { get; init; } = [];
}

[JsonSourceGenerationOptions(WriteIndented = false)]
[JsonSerializable(typeof(GltbHeaderDocument))]
[JsonSerializable(typeof(GltbModelConfig))]
[JsonSerializable(typeof(GltbTokenizerData))]
[JsonSerializable(typeof(GltbTensorEntry))]
internal sealed partial class GltbJsonContext : JsonSerializerContext
{
}
