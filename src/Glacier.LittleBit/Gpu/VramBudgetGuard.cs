namespace Glacier.LittleBit.Gpu;

using System;
using System.Collections.Generic;
using System.IO;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.IO;

/// <summary>
/// KV cache storage precision on GPU.
/// </summary>
public enum KvCacheMode : byte
{
    Fp16 = 0,
    Q4_0 = 1
}

/// <summary>
/// Detailed VRAM memory breakdown for a <c>.gltb</c> model at a target context length.
/// </summary>
public sealed record VramAllocationEstimate
{
    public ulong BodyWeightsBytes { get; init; }
    public ulong EmbedAndHeadBytes { get; init; }
    public ulong NormAndBiasBytes { get; init; }
    public ulong KvCacheBytes { get; init; }
    public ulong ActivationScratchBytes { get; init; }
    public ulong TotalRequiredBytes => BodyWeightsBytes + EmbedAndHeadBytes + NormAndBiasBytes + KvCacheBytes + ActivationScratchBytes;
    public ulong UsableBudgetBytes { get; init; }
    public bool FitsInBudget => TotalRequiredBytes <= UsableBudgetBytes;
    public int RecommendedMaxContext { get; init; }
}

/// <summary>
/// Raised when fitting the model + KV cache into VRAM would exceed the discrete GPU budget and cause PCIe spilling.
/// </summary>
public sealed class VramBudgetExceededException : InvalidOperationException
{
    public VramAllocationEstimate Estimate { get; }

    public VramBudgetExceededException(string message, VramAllocationEstimate estimate)
        : base(message)
    {
        Estimate = estimate;
    }
}

/// <summary>
/// Enforces strict zero-PCIe-spill VRAM accounting prior to uploading a <c>.gltb</c> model to GPU.
/// </summary>
public static class VramBudgetGuard
{
    public const int DefaultPrefillBatchSize = 32;

    public static VramAllocationEstimate EstimateRequirements(
        GltbModelConfig config,
        IReadOnlyList<GltbTensorEntry> tensors,
        GpuDeviceDescriptor device,
        int maxSeqLen,
        KvCacheMode kvMode) =>
        EstimateRequirements(config, tensors, device, maxSeqLen, kvMode, DefaultPrefillBatchSize);

    public static VramAllocationEstimate EstimateRequirements(
        GltbModelConfig config,
        IReadOnlyList<GltbTensorEntry> tensors,
        GpuDeviceDescriptor device,
        int maxSeqLen,
        KvCacheMode kvMode,
        int prefillBatchSize)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(tensors);
        ArgumentNullException.ThrowIfNull(device);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSeqLen);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(prefillBatchSize);

        if (config.NumLayers <= 0 || config.VocabSize <= 0 || config.HiddenSize <= 0 ||
            config.IntermediateSize <= 0 || config.NumAttentionHeads <= 0 ||
            config.NumKeyValueHeads <= 0 || config.HeadDim <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(config),
                $"Model dimensions must be positive: layers={config.NumLayers}, vocab={config.VocabSize}, hidden={config.HiddenSize}, " +
                $"interm={config.IntermediateSize}, heads={config.NumAttentionHeads}/{config.NumKeyValueHeads}, headDim={config.HeadDim}.");
        }
        if (config.NumAttentionHeads < config.NumKeyValueHeads || config.NumAttentionHeads % config.NumKeyValueHeads != 0)
        {
            throw new InvalidDataException(
                $"Invalid GQA configuration: NumAttentionHeads ({config.NumAttentionHeads}) must be a positive multiple of NumKeyValueHeads ({config.NumKeyValueHeads}).");
        }

        ulong bodyBytes = 0;
        ulong embedHeadBytes = 0;
        ulong normBiasBytes = 0;
        int maxRank = 1;
        int maxFusedRank = 4;

        foreach (var entry in tensors)
        {
            if (!Enum.IsDefined(entry.Kind))
                throw new InvalidDataException($"Tensor '{entry.Name}' has unsupported tensor kind {(int)entry.Kind}.");
            if (entry.Rows <= 0 || entry.Cols <= 0)
                throw new InvalidDataException($"Tensor '{entry.Name}' has invalid dimensions {entry.Rows}x{entry.Cols}: must be > 0.");

            if (entry.Kind == GltbTensorKind.LittleBit2 || entry.Kind == GltbTensorKind.LittleBit2Hybrid)
            {
                ulong salientRowPadBytes = (entry.Kind == GltbTensorKind.LittleBit2Hybrid &&
                                            entry.SalientWeightKind == GltbTensorKind.F16 &&
                                            (entry.SalientCount & 7) != 0)
                    ? (ulong)entry.Rows * (ulong)((8 - (entry.SalientCount & 7)) * 2)
                    : 0UL;

                // Account for 16-byte GPU row padding on odd-stride matrices, F16 salient row alignment, and sub-buffer margin.
                bodyBytes += (ulong)entry.ByteLength
                    + OddStridePadBytes(entry.Rows, entry.Cols, entry.PrimaryRank)
                    + OddStridePadBytes(entry.Rows, entry.Cols, entry.ResidualRank)
                    + salientRowPadBytes
                    + 512UL;
                if (entry.PrimaryRank > maxRank) maxRank = entry.PrimaryRank;
                if (entry.ResidualRank > maxRank) maxRank = entry.ResidualRank;
                int fused = AlignUpInt(entry.PrimaryRank, 4) + (entry.ResidualRank > 0 ? AlignUpInt(entry.ResidualRank, 4) : 0);
                if (fused > maxFusedRank) maxFusedRank = fused;
            }
            else if (entry.Name == CanonicalNames.TokenEmbd || entry.Name == CanonicalNames.Output)
            {
                embedHeadBytes += AlignUp((ulong)entry.ByteLength, 256UL);
            }
            else
            {
                normBiasBytes += AlignUp((ulong)entry.ByteLength, 256UL);
            }
        }

        ulong perLayerKvBytes = ComputePerLayerKvBytes(config, maxSeqLen, kvMode);
        ulong totalKvBytes = checked(perLayerKvBytes * (ulong)config.NumLayers);

        // Scratch buffers: batched [B, D] activations (x, xNorm, q, k, v, attnOut, ffnGate, ffnUp),
        // 3 independent latent Z buffers (Q/K/V or Gate/Up), token IDs, logits, and argmax.
        int batch = Math.Max(1, prefillBatchSize);
        int alignedMaxRank = AlignUpInt(maxRank, 4);
        ulong latentPerBufFloats = Math.Max((ulong)maxFusedRank, (ulong)batch * (ulong)alignedMaxRank);
        int qDim = config.NumAttentionHeads * config.HeadDim;
        int kvDim = config.NumKeyValueHeads * config.HeadDim;
        ulong perTokenScratchFloats = (ulong)(
            config.HiddenSize * 2L +
            qDim * 2L +
            kvDim * 2L +
            config.IntermediateSize * 2L);
        ulong scratchFloats = (ulong)batch * perTokenScratchFloats
            + latentPerBufFloats * 3UL
            + (ulong)config.VocabSize
            + (ulong)Math.Max(batch, maxSeqLen)
            + 64UL;
        // Include conservative 64 KiB WDDM committed buffer page reserve for the 3 latent scratch buffers.
        ulong scratchBytes = AlignUp(scratchFloats * sizeof(float), 256UL) + 3UL * 65536UL;

        ulong fixedNonKv = bodyBytes + embedHeadBytes + normBiasBytes + scratchBytes;
        ulong usable = device.UsableBudgetBytes;

        int recCtx = 0;
        if (usable > fixedNonKv && perLayerKvBytes > 0)
        {
            ulong kvBudget = usable - fixedNonKv;
            ulong bytesPerTokenAllLayers = ComputePerTokenAllLayersKvBytes(config, kvMode);
            if (bytesPerTokenAllLayers > 0)
                recCtx = (int)Math.Min((ulong)config.MaxPositionEmbeddings, kvBudget / bytesPerTokenAllLayers);
        }

        return new VramAllocationEstimate
        {
            BodyWeightsBytes = bodyBytes,
            EmbedAndHeadBytes = embedHeadBytes,
            NormAndBiasBytes = normBiasBytes,
            KvCacheBytes = totalKvBytes,
            ActivationScratchBytes = scratchBytes,
            UsableBudgetBytes = usable,
            RecommendedMaxContext = recCtx
        };
    }

    public static VramAllocationEstimate ValidateOrThrow(
        GltbModelConfig config,
        IReadOnlyList<GltbTensorEntry> tensors,
        GpuDeviceDescriptor device,
        int maxSeqLen,
        KvCacheMode kvMode) =>
        ValidateOrThrow(config, tensors, device, maxSeqLen, kvMode, DefaultPrefillBatchSize);

    public static VramAllocationEstimate ValidateOrThrow(
        GltbModelConfig config,
        IReadOnlyList<GltbTensorEntry> tensors,
        GpuDeviceDescriptor device,
        int maxSeqLen,
        KvCacheMode kvMode,
        int prefillBatchSize)
    {
        var est = EstimateRequirements(config, tensors, device, maxSeqLen, kvMode, prefillBatchSize);
        if (!est.FitsInBudget)
        {
            double reqMiB = est.TotalRequiredBytes / (1024.0 * 1024.0);
            double availMiB = est.UsableBudgetBytes / (1024.0 * 1024.0);
            double bodyMiB = est.BodyWeightsBytes / (1024.0 * 1024.0);
            double embMiB = est.EmbedAndHeadBytes / (1024.0 * 1024.0);
            double kvMiB = est.KvCacheBytes / (1024.0 * 1024.0);

            string hint = est.RecommendedMaxContext >= 128
                ? $"Try --ctx {est.RecommendedMaxContext} or switch to --kv q4."
                : "Re-encode with lower --bpw or --embed-q4 / --head-q4, or run on a higher-VRAM GPU (3060 12GB / 890M).";

            throw new VramBudgetExceededException(
                $"Model + KV cache requires {reqMiB:F1} MiB (body={bodyMiB:F1} MiB, embed+head={embMiB:F1} MiB, kv={kvMiB:F1} MiB), " +
                $"exceeding usable budget {availMiB:F1} MiB on '{device.Name}'. Refusing to spill over PCIe. {hint}",
                est);
        }

        return est;
    }

    public static ulong ComputePerLayerKvBytes(GltbModelConfig config, int maxSeqLen, KvCacheMode kvMode)
    {
        ulong bytesPerCache = kvMode switch
        {
            KvCacheMode.Fp16 => checked((ulong)config.NumKeyValueHeads * (ulong)maxSeqLen * (ulong)((config.HeadDim + 1) / 2) * sizeof(uint)),
            KvCacheMode.Q4_0 => checked((ulong)config.NumKeyValueHeads * (ulong)maxSeqLen * (ulong)GetQ4RowUints(config.HeadDim) * sizeof(uint)),
            _ => throw new NotSupportedException($"Unsupported KV cache mode {kvMode}.")
        };
        return checked(bytesPerCache * 2UL); // K + V
    }

    public static int GetQ4RowUints(int headDim)
    {
        int nb = (headDim + 31) >> 5;
        int numPairs = (nb + 1) >> 1;
        return nb * 4 + numPairs;
    }

    private static ulong ComputePerTokenAllLayersKvBytes(GltbModelConfig config, KvCacheMode kvMode)
    {
        ulong perHeadToken = kvMode switch
        {
            KvCacheMode.Fp16 => (ulong)((config.HeadDim + 1) / 2) * sizeof(uint),
            KvCacheMode.Q4_0 => (ulong)GetQ4RowUints(config.HeadDim) * sizeof(uint),
            _ => 0UL
        };
        return perHeadToken * (ulong)config.NumKeyValueHeads * 2UL * (ulong)config.NumLayers;
    }

    private static ulong OddStridePadBytes(int rows, int cols, int rank)
    {
        if (rank <= 0) return 0UL;
        int uWords = (rank + 63) >> 6;
        int vWords = (cols + 63) >> 6;
        ulong pad = 0UL;
        if ((uWords & 1) != 0) pad += (ulong)rows * 8UL;
        if ((vWords & 1) != 0) pad += (ulong)rank * 8UL;
        return pad;
    }

    private static int AlignUpInt(int value, int alignment) =>
        (value + alignment - 1) & ~(alignment - 1);

    private static ulong AlignUp(ulong value, ulong alignment) =>
        (value + alignment - 1UL) & ~(alignment - 1UL);
}
