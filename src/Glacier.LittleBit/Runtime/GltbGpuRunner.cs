namespace Glacier.LittleBit.Runtime;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.IO;
using Glacier.Quant.Calibration;
using Glacier.Quant.Kernels;

/// <summary>
/// Text generation sampling configuration.
/// </summary>
public sealed record GenerationOptions
{
    public int MaxTokens { get; init; } = 128;
    public float Temperature { get; init; } = 0.0f;
    public int TopK { get; init; } = 40;
    public float TopP { get; init; } = 0.95f;
    public float RepetitionPenalty { get; init; } = 1.05f;
    public int Seed { get; init; } = 42;
}

/// <summary>
/// Telemetry produced by <see cref="GltbGpuRunner.Generate"/>.
/// </summary>
public sealed record GenerationStats(
    int PromptTokens,
    int GeneratedTokens,
    double PrefillMs,
    double DecodeMs,
    double PrefillTokensPerSec,
    double DecodeTokensPerSec,
    VramAllocationEstimate VramEstimate);

/// <summary>
/// Standalone zero-PCIe-spill GPU LLM inference runner for <c>.gltb</c> models.
/// Uploads the entire compressed model once into VRAM and executes all transformer math directly in GPU kernels.
/// </summary>
public sealed class GltbGpuRunner : IDisposable
{
    public const int PrefillBatchSize = VramBudgetGuard.DefaultPrefillBatchSize;

    private readonly ILittleBitBackend _backend;
    private readonly bool _ownsBackend;
    private readonly Random _defaultRng = new(42);

    private readonly IGpuTensorBuffer _dTokenEmbd;
    private readonly IGpuTensorBuffer _dOutputNorm;
    private readonly IGpuTensorBuffer _dLmHead;
    private readonly bool _ownsLmHead;
    private readonly GltbTensorKind _lmHeadQuantKind;
    private readonly float _yarnLow;
    private readonly float _yarnHigh;
    private readonly float _yarnInvFactor;
    private readonly float _yarnAttnFactor;
    private readonly IGpuPackedLayer[] _layers;
    private readonly IGpuTensorBuffer[] _kCaches;
    private readonly IGpuTensorBuffer[] _vCaches;

    // Reusable activation scratch buffers in VRAM ([PrefillBatchSize, D])
    private readonly IGpuTensorBuffer _dX;
    private readonly IGpuTensorBuffer _dXNorm;
    private readonly IGpuTensorBuffer _dQ;
    private readonly IGpuTensorBuffer _dK;
    private readonly IGpuTensorBuffer _dV;
    private readonly IGpuTensorBuffer _dAttnOut;
    private readonly IGpuTensorBuffer _dFfnGate;
    private readonly IGpuTensorBuffer _dFfnUp;
    private readonly IGpuTensorBuffer _dLatentZQ;
    private readonly IGpuTensorBuffer _dLatentZK;
    private readonly IGpuTensorBuffer _dLatentZV;
    private readonly IGpuTensorBuffer _dBatchTokenIds;
    private readonly IGpuTensorBuffer _dLogits;
    private readonly IGpuTensorBuffer _dArgmaxToken;
    private readonly GltbEoRaModelAdapters? _eoraAdapters;
    private readonly float[]? _eoraXScratch;
    private readonly float[]? _eoraYScratch;

    private bool _disposed;

    public GltbModelConfig Config { get; }
    public SimpleBpeTokenizer Tokenizer { get; }
    public int MaxSeqLen { get; }
    public int MaxContextLength => MaxSeqLen;
    public KvCacheMode KvMode { get; }
    public VramAllocationEstimate VramEstimate { get; }
    public GpuDeviceDescriptor DeviceDescriptor => _backend.DeviceDescriptor;
    public bool HasEoRaAdapters => _eoraAdapters is not null && _eoraAdapters.TotalAdapters > 0;
    public GltbEoRaModelAdapters? EoRaAdapters => _eoraAdapters;

    private GltbGpuRunner(
        ILittleBitBackend backend,
        bool ownsBackend,
        GltbModelConfig config,
        SimpleBpeTokenizer tokenizer,
        int maxSeqLen,
        KvCacheMode kvMode,
        VramAllocationEstimate vramEstimate,
        IGpuTensorBuffer dTokenEmbd,
        IGpuTensorBuffer dOutputNorm,
        IGpuTensorBuffer dLmHead,
        bool ownsLmHead,
        IGpuPackedLayer[] layers,
        IGpuTensorBuffer[] kCaches,
        IGpuTensorBuffer[] vCaches,
        int maxRank,
        int maxFusedRank,
        GltbEoRaModelAdapters? eoraAdapters)
    {
        _backend = backend;
        _ownsBackend = ownsBackend;
        Config = config;
        Tokenizer = tokenizer;
        MaxSeqLen = maxSeqLen;
        KvMode = kvMode;
        VramEstimate = vramEstimate;
        _dTokenEmbd = dTokenEmbd;
        _dOutputNorm = dOutputNorm;
        _dLmHead = dLmHead;
        _ownsLmHead = ownsLmHead;
        _lmHeadQuantKind = ownsLmHead ? config.LmHeadQuantKind : config.EmbedQuantKind;
        (_yarnLow, _yarnHigh, _yarnInvFactor, _yarnAttnFactor) = ComputeYarnParameters(config);
        _layers = layers;
        _kCaches = kCaches;
        _vCaches = vCaches;
        _eoraAdapters = eoraAdapters;

        int qDim = config.NumAttentionHeads * config.HeadDim;
        int kvDim = config.NumKeyValueHeads * config.HeadDim;
        int alignedMaxRank = (Math.Max(1, maxRank) + 3) & ~3;
        ulong latentFloats = (ulong)Math.Max(Math.Max(4, maxFusedRank), PrefillBatchSize * alignedMaxRank);

        if (eoraAdapters is not null && eoraAdapters.TotalAdapters > 0)
        {
            int maxDim = Math.Max(Math.Max(config.HiddenSize, config.IntermediateSize), Math.Max(qDim, kvDim));
            _eoraXScratch = new float[checked(PrefillBatchSize * maxDim)];
            _eoraYScratch = new float[checked(PrefillBatchSize * maxDim)];
        }

        _dX = backend.CreateBuffer((ulong)PrefillBatchSize * (ulong)config.HiddenSize * sizeof(float));
        _dXNorm = backend.CreateBuffer((ulong)PrefillBatchSize * (ulong)config.HiddenSize * sizeof(float));
        _dQ = backend.CreateBuffer((ulong)PrefillBatchSize * (ulong)qDim * sizeof(float));
        _dK = backend.CreateBuffer((ulong)PrefillBatchSize * (ulong)kvDim * sizeof(float));
        _dV = backend.CreateBuffer((ulong)PrefillBatchSize * (ulong)kvDim * sizeof(float));
        _dAttnOut = backend.CreateBuffer((ulong)PrefillBatchSize * (ulong)qDim * sizeof(float));
        _dFfnGate = backend.CreateBuffer((ulong)PrefillBatchSize * (ulong)config.IntermediateSize * sizeof(float));
        _dFfnUp = backend.CreateBuffer((ulong)PrefillBatchSize * (ulong)config.IntermediateSize * sizeof(float));
        _dLatentZQ = backend.CreateBuffer(latentFloats * sizeof(float));
        _dLatentZK = backend.CreateBuffer(latentFloats * sizeof(float));
        _dLatentZV = backend.CreateBuffer(latentFloats * sizeof(float));
        _dBatchTokenIds = backend.CreateBuffer((ulong)Math.Max(PrefillBatchSize, maxSeqLen) * sizeof(int));
        _dLogits = backend.CreateBuffer((ulong)config.VocabSize * sizeof(float));
        _dArgmaxToken = backend.CreateBuffer(16UL);
    }

    public static GltbGpuRunner Load(
        string gltbPath,
        string? deviceQuery = null,
        int maxSeqLen = 2048,
        KvCacheMode kvMode = KvCacheMode.Fp16,
        string? eoraSidecarPath = null)
    {
        var backend = new D3D12LittleBitBackend(deviceQuery);
        try
        {
            return Load(gltbPath, backend, ownsBackend: true, maxSeqLen, kvMode, eoraSidecarPath);
        }
        catch
        {
            backend.Dispose();
            throw;
        }
    }

    public static GltbGpuRunner Load(
        string gltbPath,
        ILittleBitBackend backend,
        bool ownsBackend = false,
        int maxSeqLen = 2048,
        KvCacheMode kvMode = KvCacheMode.Fp16,
        string? eoraSidecarPath = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(gltbPath);
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxSeqLen);

        using var reader = new GltbReader(gltbPath);
        var cfg = reader.Config;
        if (cfg.NumLayers <= 0 || cfg.HiddenSize <= 0 || cfg.IntermediateSize <= 0 ||
            cfg.VocabSize <= 0 || cfg.NumAttentionHeads <= 0 || cfg.NumKeyValueHeads <= 0 || cfg.HeadDim <= 0)
        {
            throw new InvalidDataException(
                $"Invalid .gltb model dimensions: layers={cfg.NumLayers}, hidden={cfg.HiddenSize}, " +
                $"intermediate={cfg.IntermediateSize}, vocab={cfg.VocabSize}, heads={cfg.NumAttentionHeads}/{cfg.NumKeyValueHeads}, headDim={cfg.HeadDim}.");
        }
        if (cfg.NumAttentionHeads < cfg.NumKeyValueHeads || (cfg.NumAttentionHeads % cfg.NumKeyValueHeads) != 0)
        {
            throw new InvalidDataException(
                $"Invalid .gltb GQA head ratio: NumAttentionHeads ({cfg.NumAttentionHeads}) must be a positive multiple of NumKeyValueHeads ({cfg.NumKeyValueHeads}).");
        }
        if (cfg.HeadDim > 512)
            throw new NotSupportedException($"GPU runner supports HeadDim <= 512, got {cfg.HeadDim}.");
        int boundedSeqLen = Math.Min(maxSeqLen, cfg.MaxPositionEmbeddings > 0 ? cfg.MaxPositionEmbeddings : maxSeqLen);

        var estimate = VramBudgetGuard.ValidateOrThrow(cfg, reader.Tensors, backend.DeviceDescriptor, boundedSeqLen, kvMode);

        var embEntry = reader.GetEntry(CanonicalNames.TokenEmbd);
        bool allowF32Dense = backend is not D3D12LittleBitBackend;
        if (embEntry.Kind != cfg.EmbedQuantKind ||
            (embEntry.Kind != GltbTensorKind.Q8_0Aligned &&
             embEntry.Kind != GltbTensorKind.Q4_0Aligned &&
             !(allowF32Dense && embEntry.Kind == GltbTensorKind.F32)))
        {
            throw new InvalidDataException(
                $"Tensor '{CanonicalNames.TokenEmbd}' has kind {embEntry.Kind}, expected {cfg.EmbedQuantKind}.");
        }

        var outNormEntry = reader.GetEntry(CanonicalNames.OutputNorm);
        if (outNormEntry.Kind != GltbTensorKind.F32)
        {
            throw new InvalidDataException(
                $"Tensor '{CanonicalNames.OutputNorm}' has kind {outNormEntry.Kind}, expected F32.");
        }

        if (!cfg.TiedEmbeddings && reader.HasTensor(CanonicalNames.Output))
        {
            var outEntry = reader.GetEntry(CanonicalNames.Output);
            if (outEntry.Kind != cfg.LmHeadQuantKind ||
                (outEntry.Kind != GltbTensorKind.Q8_0Aligned &&
                 outEntry.Kind != GltbTensorKind.Q4_0Aligned &&
                 !(allowF32Dense && outEntry.Kind == GltbTensorKind.F32)))
            {
                throw new InvalidDataException(
                    $"Tensor '{CanonicalNames.Output}' has kind {outEntry.Kind}, expected {cfg.LmHeadQuantKind}.");
            }
        }

        IGpuTensorBuffer? dEmbd = null;
        IGpuTensorBuffer? dOutNorm = null;
        IGpuTensorBuffer? dLmHead = null;
        bool ownsLmHead = false;
        var layers = new IGpuPackedLayer[cfg.NumLayers];
        var kCaches = new IGpuTensorBuffer[cfg.NumLayers];
        var vCaches = new IGpuTensorBuffer[cfg.NumLayers];

        try
        {
            dEmbd = backend.UploadBuffer(reader.ReadTensorBytes(CanonicalNames.TokenEmbd));
            dOutNorm = backend.UploadBuffer(reader.ReadTensorBytes(CanonicalNames.OutputNorm));

            if (!cfg.TiedEmbeddings && reader.HasTensor(CanonicalNames.Output))
            {
                dLmHead = backend.UploadBuffer(reader.ReadTensorBytes(CanonicalNames.Output));
                ownsLmHead = true;
            }
            else
            {
                dLmHead = dEmbd;
                ownsLmHead = false;
            }

            int maxRank = 1;
            int maxFusedRank = 4;
            ulong singleKvCacheBytes = VramBudgetGuard.ComputePerLayerKvBytes(cfg, boundedSeqLen, kvMode) / 2UL;

            for (int l = 0; l < cfg.NumLayers; l++)
            {
                var (q, qSal) = ReadLayerMatrix(reader, CanonicalNames.LayerAttnQ(l));
                var (k, kSal) = ReadLayerMatrix(reader, CanonicalNames.LayerAttnK(l));
                var (v, vSal) = ReadLayerMatrix(reader, CanonicalNames.LayerAttnV(l));
                var (o, oSal) = ReadLayerMatrix(reader, CanonicalNames.LayerAttnOutput(l));
                var (gate, gateSal) = ReadLayerMatrix(reader, CanonicalNames.LayerFfnGate(l));
                var (up, upSal) = ReadLayerMatrix(reader, CanonicalNames.LayerFfnUp(l));
                var (down, downSal) = ReadLayerMatrix(reader, CanonicalNames.LayerFfnDown(l));

                maxRank = MaxRankOf(maxRank, q, k, v, o, gate, up, down);
                maxFusedRank = MaxFusedRankOf(maxFusedRank, q, k, v, o, gate, up, down);

                float[] attnNorm = reader.ReadFloatTensor(CanonicalNames.LayerAttnNorm(l));
                float[] ffnNorm = reader.ReadFloatTensor(CanonicalNames.LayerFfnNorm(l));
                float[] qBias = reader.HasTensor(CanonicalNames.LayerAttnQBias(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnQBias(l)) : [];
                float[] kBias = reader.HasTensor(CanonicalNames.LayerAttnKBias(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnKBias(l)) : [];
                float[] vBias = reader.HasTensor(CanonicalNames.LayerAttnVBias(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnVBias(l)) : [];
                float[] qNorm = reader.HasTensor(CanonicalNames.LayerAttnQNorm(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnQNorm(l)) : [];
                float[] kNorm = reader.HasTensor(CanonicalNames.LayerAttnKNorm(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnKNorm(l)) : [];

                bool isHybridLayer = qSal != null || kSal != null || vSal != null || oSal != null ||
                                     gateSal != null || upSal != null || downSal != null;

                layers[l] = isHybridLayer
                    ? backend.UploadHybridLayer(
                        q, qSal,
                        k, kSal,
                        v, vSal,
                        o, oSal,
                        gate, gateSal,
                        up, upSal,
                        down, downSal,
                        attnNorm, ffnNorm, qBias, kBias, vBias, qNorm, kNorm)
                    : backend.UploadLayer(q, k, v, o, gate, up, down, attnNorm, ffnNorm, qBias, kBias, vBias, qNorm, kNorm);
                kCaches[l] = backend.CreateBuffer(singleKvCacheBytes);
                vCaches[l] = backend.CreateBuffer(singleKvCacheBytes);
            }

            GltbEoRaModelAdapters? eoraAdapters = !string.IsNullOrWhiteSpace(eoraSidecarPath)
                ? GltbEoRaModelAdapters.Load(eoraSidecarPath, cfg.NumLayers)
                : null;

            var tokenizer = new SimpleBpeTokenizer(reader.Tokenizer, cfg);
            return new GltbGpuRunner(
                backend,
                ownsBackend,
                cfg,
                tokenizer,
                boundedSeqLen,
                kvMode,
                estimate,
                dEmbd,
                dOutNorm,
                dLmHead,
                ownsLmHead,
                layers,
                kCaches,
                vCaches,
                maxRank,
                maxFusedRank,
                eoraAdapters);
        }
        catch
        {
            for (int i = 0; i < cfg.NumLayers; i++)
            {
                layers[i]?.Dispose();
                kCaches[i]?.Dispose();
                vCaches[i]?.Dispose();
            }
            if (ownsLmHead) dLmHead?.Dispose();
            dOutNorm?.Dispose();
            dEmbd?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Executes one full transformer token forward pass completely in GPU VRAM.
    /// When <paramref name="logitsOut"/> is empty and <paramref name="computeLogits"/> is true,
    /// performs GPU ArgMax and copies back only 4 bytes over PCIe.
    /// </summary>
    public int ForwardToken(int tokenId, int pos, Span<float> logitsOut = default, bool computeLogits = true)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if ((uint)tokenId >= (uint)Config.VocabSize)
            throw new ArgumentOutOfRangeException(nameof(tokenId), tokenId, $"Token ID must be in [0, {Config.VocabSize - 1}].");
        if ((uint)pos >= (uint)MaxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(pos), pos, $"Position must be in [0, {MaxSeqLen - 1}].");

        bool readLogits = computeLogits && !logitsOut.IsEmpty;
        if (readLogits && logitsOut.Length < Config.VocabSize)
            throw new ArgumentException($"Logits buffer ({logitsOut.Length}) smaller than VocabSize ({Config.VocabSize}).", nameof(logitsOut));

        float attnScale = 1.0f / MathF.Sqrt(Config.HeadDim);

        _backend.BeginCommandList();

        // 1. Embedding lookup in VRAM
        _backend.DispatchEmbedLookup(Config.EmbedQuantKind, _dTokenEmbd, tokenId, _dX, Config.HiddenSize);
        _backend.Barrier(_dX);

        // 2. Transformer layers (zero host sync / zero PCIe traffic, per-resource barriers & fused residuals)
        Span<Ltb2MatVecDispatch> qkvGroup =
        [
            default,
            default,
            default
        ];
        Span<Ltb2MatVecDispatch> ffnGroup =
        [
            default,
            default
        ];
        Span<IGpuTensorBuffer> qkvBarriers = [_dQ, _dK, _dV, _dLatentZQ, _dLatentZK, _dLatentZV];
        Span<IGpuTensorBuffer> qkBarriers = [_dQ, _dK];
        Span<IGpuTensorBuffer> ffnBarriers = [_dFfnGate, _dFfnUp, _dLatentZQ, _dLatentZK];

        for (int l = 0; l < Config.NumLayers; l++)
        {
            var layer = _layers[l];
            var eoraLayer = _eoraAdapters?.Layers[l];

            _backend.DispatchRmsNorm(_dX, layer.LayerBuffer, layer.AttnNormOffset, _dXNorm, Config.HiddenSize, Config.RmsNormEps);
            _backend.Barrier(_dXNorm);

            qkvGroup[0] = new Ltb2MatVecDispatch(layer.AttnQ, _dXNorm, _dLatentZQ, _dQ, layer, layer.QBiasOffset, layer.HasQBias, AccumulateY: false);
            qkvGroup[1] = new Ltb2MatVecDispatch(layer.AttnK, _dXNorm, _dLatentZK, _dK, layer, layer.KBiasOffset, layer.HasKBias, AccumulateY: false);
            qkvGroup[2] = new Ltb2MatVecDispatch(layer.AttnV, _dXNorm, _dLatentZV, _dV, layer, layer.VBiasOffset, layer.HasVBias, AccumulateY: false);
            _backend.DispatchLtb2MatVecGroup(qkvGroup);
            _backend.Barrier(qkvBarriers);
            ApplyEoRaGroupIfPresent(_dXNorm, batchSize: 1, (_dQ, eoraLayer?.AttnQ), (_dK, eoraLayer?.AttnK), (_dV, eoraLayer?.AttnV));

            _backend.DispatchRmsNormHeadsRoPE(
                _dQ,
                _dK,
                layer.LayerBuffer,
                layer.QNormOffset,
                layer.KNormOffset,
                layer.HasQNorm,
                layer.HasKNorm,
                Config.NumAttentionHeads,
                Config.NumKeyValueHeads,
                Config.HeadDim,
                Config.RmsNormEps,
                pos,
                Config.RopeTheta,
                Config.RopeFreqScale,
                Config.RopeLayout,
                _yarnLow,
                _yarnHigh,
                _yarnInvFactor,
                _yarnAttnFactor);
            _backend.Barrier(qkBarriers);

            _backend.DispatchKvCacheStore(KvMode, _dK, _dV, _kCaches[l], _vCaches[l], Config.NumKeyValueHeads, Config.HeadDim, MaxSeqLen, pos);
            _backend.Barrier([_kCaches[l], _vCaches[l]]);

            _backend.DispatchAttentionGqa(KvMode, _dQ, _kCaches[l], _vCaches[l], _dAttnOut, Config.NumAttentionHeads, Config.NumKeyValueHeads, Config.HeadDim, MaxSeqLen, pos, attnScale);
            _backend.Barrier(_dAttnOut);

            // Accumulate O projection directly into residual stream _dX.
            _backend.DispatchLtb2MatVec(layer.AttnOutput, _dAttnOut, _dLatentZQ, _dX, layer, 0u, hasBias: false, accumulateY: true);
            _backend.Barrier([_dX, _dLatentZQ]);
            ApplyEoRaSingleIfPresent(_dAttnOut, _dX, eoraLayer?.AttnOutput, batchSize: 1);

            // FFN block
            _backend.DispatchRmsNorm(_dX, layer.LayerBuffer, layer.FfnNormOffset, _dXNorm, Config.HiddenSize, Config.RmsNormEps);
            _backend.Barrier(_dXNorm);

            ffnGroup[0] = new Ltb2MatVecDispatch(layer.FfnGate, _dXNorm, _dLatentZQ, _dFfnGate, layer, 0u, HasBias: false, AccumulateY: false);
            ffnGroup[1] = new Ltb2MatVecDispatch(layer.FfnUp, _dXNorm, _dLatentZK, _dFfnUp, layer, 0u, HasBias: false, AccumulateY: false);
            _backend.DispatchLtb2MatVecGroup(ffnGroup);
            _backend.Barrier(ffnBarriers);
            ApplyEoRaGroupIfPresent(_dXNorm, batchSize: 1, (_dFfnGate, eoraLayer?.FfnGate), (_dFfnUp, eoraLayer?.FfnUp));

            _backend.DispatchSwiGLU(_dFfnGate, _dFfnUp, _dFfnGate, Config.IntermediateSize);
            _backend.Barrier(_dFfnGate);

            _backend.DispatchLtb2MatVec(layer.FfnDown, _dFfnGate, _dLatentZQ, _dX, layer, 0u, hasBias: false, accumulateY: true);
            _backend.Barrier([_dX, _dLatentZQ]);
            ApplyEoRaSingleIfPresent(_dFfnGate, _dX, eoraLayer?.FfnDown, batchSize: 1);
        }

        if (computeLogits)
        {
            _backend.DispatchRmsNorm(_dX, _dOutputNorm, 0UL, _dXNorm, Config.HiddenSize, Config.RmsNormEps);
            _backend.Barrier(_dXNorm);
            _backend.DispatchDenseGemv(_lmHeadQuantKind, _dLmHead, _dXNorm, _dLogits, Config.VocabSize, Config.HiddenSize);

            if (!readLogits)
            {
                _backend.Barrier(_dLogits);
                _backend.DispatchArgMax(_dLogits, _dArgmaxToken, Config.VocabSize);
            }
        }

        _backend.EndAndSubmit(wait: true);

        if (!computeLogits)
            return -1;

        if (!readLogits)
        {
            int tok = unchecked((int)_backend.DownloadSingleUInt32(_dArgmaxToken));
            if (tok < 0)
                throw new InvalidOperationException("GPU forward pass produced all-NaN or empty logits; argmax is undefined.");
            return tok;
        }

        _backend.DownloadFloats(_dLogits, logitsOut.Slice(0, Config.VocabSize));
        int hostTok = ArgMaxHost(logitsOut.Slice(0, Config.VocabSize));
        if (hostTok < 0)
            throw new InvalidOperationException("GPU forward pass produced all-NaN or empty logits; argmax is undefined.");
        return hostTok;
    }

    /// <summary>
    /// Executes chunked batched prefill for <paramref name="tokenIds"/> starting at KV position <paramref name="startPos"/>,
    /// updating KV cache positions <c>[startPos .. startPos + tokenIds.Length - 1]</c> and optionally computing logits for the last token.
    /// </summary>
    public void PrefillTokens(
        ReadOnlySpan<int> tokenIds,
        int startPos,
        Span<float> lastLogitsOut,
        bool computeLastLogits)
    {
        if (computeLastLogits && lastLogitsOut.Length < Config.VocabSize)
            throw new ArgumentException($"Logits buffer ({lastLogitsOut.Length}) smaller than VocabSize ({Config.VocabSize}).", nameof(lastLogitsOut));

        PrefillTokensCore(tokenIds, startPos, lastLogitsOut, computeLastLogits);
    }

    private int PrefillTokensCore(
        ReadOnlySpan<int> tokenIds,
        int startPos,
        Span<float> lastLogitsOut,
        bool computeLastLogits)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (tokenIds.IsEmpty)
        {
            if (computeLastLogits)
                throw new ArgumentException("Cannot compute logits for an empty token span.", nameof(tokenIds));
            return -1;
        }

        ArgumentOutOfRangeException.ThrowIfNegative(startPos);
        if ((long)startPos + tokenIds.Length > MaxSeqLen)
            throw new ArgumentOutOfRangeException(nameof(startPos), startPos, $"Prefill range [{startPos}..{startPos + tokenIds.Length - 1}] exceeds MaxSeqLen ({MaxSeqLen}).");

        for (int i = 0; i < tokenIds.Length; i++)
        {
            if ((uint)tokenIds[i] >= (uint)Config.VocabSize)
                throw new ArgumentOutOfRangeException(nameof(tokenIds), tokenIds[i], $"Token ID at index {i} must be in [0, {Config.VocabSize - 1}].");
        }

        bool readLogits = computeLastLogits && !lastLogitsOut.IsEmpty;
        if (readLogits && lastLogitsOut.Length < Config.VocabSize)
            throw new ArgumentException($"Logits buffer ({lastLogitsOut.Length}) smaller than VocabSize ({Config.VocabSize}).", nameof(lastLogitsOut));

        if (tokenIds.Length == 1)
            return ForwardToken(tokenIds[0], startPos, lastLogitsOut, computeLastLogits);

        _backend.UpdateBuffer(_dBatchTokenIds, MemoryMarshal.AsBytes(tokenIds));

        float attnScale = 1.0f / MathF.Sqrt(Config.HeadDim);
        Span<IGpuTensorBuffer> qkvBarriers = [_dQ, _dK, _dV, _dLatentZQ, _dLatentZK, _dLatentZV];
        Span<IGpuTensorBuffer> qkBarriers = [_dQ, _dK];
        Span<IGpuTensorBuffer> ffnBarriers = [_dFfnGate, _dFfnUp, _dLatentZQ, _dLatentZK];

        int lastTokenResult = -1;

        for (int chunkStart = 0; chunkStart < tokenIds.Length; chunkStart += PrefillBatchSize)
        {
            int chunkLen = Math.Min(PrefillBatchSize, tokenIds.Length - chunkStart);
            int chunkPos = startPos + chunkStart;
            bool isLastChunk = chunkStart + chunkLen == tokenIds.Length;
            bool wantLogitsThisChunk = isLastChunk && computeLastLogits;

            if (chunkLen == 1)
            {
                lastTokenResult = ForwardToken(tokenIds[chunkStart], chunkPos, wantLogitsThisChunk ? lastLogitsOut : default, wantLogitsThisChunk);
                continue;
            }

            _backend.BeginCommandList();

            _backend.DispatchEmbedLookupBatch(Config.EmbedQuantKind, _dTokenEmbd, _dBatchTokenIds, _dX, chunkLen, Config.HiddenSize, tokenOffset: chunkStart);
            _backend.Barrier(_dX);

            for (int l = 0; l < Config.NumLayers; l++)
            {
                var layer = _layers[l];
                var eoraLayer = _eoraAdapters?.Layers[l];

                _backend.DispatchRmsNormBatch(_dX, layer.LayerBuffer, layer.AttnNormOffset, _dXNorm, Config.HiddenSize, chunkLen, Config.RmsNormEps);
                _backend.Barrier(_dXNorm);

                _backend.DispatchLtb2MatMulBatch(layer.AttnQ, _dXNorm, _dLatentZQ, _dQ, chunkLen, layer, layer.QBiasOffset, layer.HasQBias, accumulateY: false);
                _backend.DispatchLtb2MatMulBatch(layer.AttnK, _dXNorm, _dLatentZK, _dK, chunkLen, layer, layer.KBiasOffset, layer.HasKBias, accumulateY: false);
                _backend.DispatchLtb2MatMulBatch(layer.AttnV, _dXNorm, _dLatentZV, _dV, chunkLen, layer, layer.VBiasOffset, layer.HasVBias, accumulateY: false);
                _backend.Barrier(qkvBarriers);
                ApplyEoRaGroupIfPresent(_dXNorm, chunkLen, (_dQ, eoraLayer?.AttnQ), (_dK, eoraLayer?.AttnK), (_dV, eoraLayer?.AttnV));

                if (layer.HasQNorm)
                    _backend.DispatchRmsNormHeadsBatch(_dQ, layer.LayerBuffer, layer.QNormOffset, Config.NumAttentionHeads, Config.HeadDim, chunkLen, Config.RmsNormEps);
                if (layer.HasKNorm)
                    _backend.DispatchRmsNormHeadsBatch(_dK, layer.LayerBuffer, layer.KNormOffset, Config.NumKeyValueHeads, Config.HeadDim, chunkLen, Config.RmsNormEps);
                if (layer.HasQNorm || layer.HasKNorm)
                    _backend.Barrier(qkBarriers);

                _backend.DispatchRoPEBatch(_dQ, _dK, Config.NumAttentionHeads, Config.NumKeyValueHeads, Config.HeadDim, chunkPos, chunkLen, Config.RopeTheta, Config.RopeFreqScale, Config.RopeLayout, _yarnLow, _yarnHigh, _yarnInvFactor, _yarnAttnFactor);
                _backend.Barrier(qkBarriers);

                _backend.DispatchKvCacheStoreBatch(KvMode, _dK, _dV, _kCaches[l], _vCaches[l], Config.NumKeyValueHeads, Config.HeadDim, MaxSeqLen, chunkPos, chunkLen);
                _backend.Barrier([_kCaches[l], _vCaches[l]]);

                _backend.DispatchAttentionGqaBatch(KvMode, _dQ, _kCaches[l], _vCaches[l], _dAttnOut, Config.NumAttentionHeads, Config.NumKeyValueHeads, Config.HeadDim, MaxSeqLen, chunkPos, chunkLen, attnScale);
                _backend.Barrier(_dAttnOut);

                _backend.DispatchLtb2MatMulBatch(layer.AttnOutput, _dAttnOut, _dLatentZQ, _dX, chunkLen, layer, 0u, hasBias: false, accumulateY: true);
                _backend.Barrier([_dX, _dLatentZQ]);
                ApplyEoRaSingleIfPresent(_dAttnOut, _dX, eoraLayer?.AttnOutput, chunkLen);

                _backend.DispatchRmsNormBatch(_dX, layer.LayerBuffer, layer.FfnNormOffset, _dXNorm, Config.HiddenSize, chunkLen, Config.RmsNormEps);
                _backend.Barrier(_dXNorm);

                _backend.DispatchLtb2MatMulBatch(layer.FfnGate, _dXNorm, _dLatentZQ, _dFfnGate, chunkLen, layer, 0u, hasBias: false, accumulateY: false);
                _backend.DispatchLtb2MatMulBatch(layer.FfnUp, _dXNorm, _dLatentZK, _dFfnUp, chunkLen, layer, 0u, hasBias: false, accumulateY: false);
                _backend.Barrier(ffnBarriers);
                ApplyEoRaGroupIfPresent(_dXNorm, chunkLen, (_dFfnGate, eoraLayer?.FfnGate), (_dFfnUp, eoraLayer?.FfnUp));

                _backend.DispatchSwiGLUBatch(_dFfnGate, _dFfnUp, _dFfnGate, Config.IntermediateSize, chunkLen);
                _backend.Barrier(_dFfnGate);

                _backend.DispatchLtb2MatMulBatch(layer.FfnDown, _dFfnGate, _dLatentZQ, _dX, chunkLen, layer, 0u, hasBias: false, accumulateY: true);
                _backend.Barrier([_dX, _dLatentZQ]);
                ApplyEoRaSingleIfPresent(_dFfnGate, _dX, eoraLayer?.FfnDown, chunkLen);
            }

            if (wantLogitsThisChunk)
            {
                ulong lastTokOff = (ulong)(chunkLen - 1) * (ulong)Config.HiddenSize * sizeof(float);
                _backend.DispatchRmsNormBatch(_dX, _dOutputNorm, 0UL, _dXNorm, Config.HiddenSize, 1, Config.RmsNormEps, srcByteOffset: lastTokOff, dstByteOffset: 0UL);
                _backend.Barrier(_dXNorm);
                _backend.DispatchDenseGemv(_lmHeadQuantKind, _dLmHead, _dXNorm, _dLogits, Config.VocabSize, Config.HiddenSize);

                if (!readLogits)
                {
                    _backend.Barrier(_dLogits);
                    _backend.DispatchArgMax(_dLogits, _dArgmaxToken, Config.VocabSize);
                }
            }

            _backend.EndAndSubmit(wait: true);

            if (wantLogitsThisChunk)
            {
                if (!readLogits)
                {
                    lastTokenResult = unchecked((int)_backend.DownloadSingleUInt32(_dArgmaxToken));
                }
                else
                {
                    _backend.DownloadFloats(_dLogits, lastLogitsOut.Slice(0, Config.VocabSize));
                    lastTokenResult = ArgMaxHost(lastLogitsOut.Slice(0, Config.VocabSize));
                }

                if (lastTokenResult < 0)
                    throw new InvalidOperationException("GPU prefill pass produced all-NaN or empty logits; argmax is undefined.");
            }
        }

        return lastTokenResult;
    }

    private void ApplyEoRaSingleIfPresent(
        IGpuTensorBuffer xBuf,
        IGpuTensorBuffer yBuf,
        EoRaAdapter? adapter,
        int batchSize)
    {
        if (adapter is null)
            return;

        _backend.EndAndSubmit(wait: true);
        Span<float> xSpan = _eoraXScratch!.AsSpan(0, checked(batchSize * adapter.Cols));
        Span<float> ySpan = _eoraYScratch!.AsSpan(0, checked(batchSize * adapter.Rows));
        _backend.DownloadFloats(xBuf, xSpan);
        _backend.DownloadFloats(yBuf, ySpan);
        GltbEoRaModelAdapters.ApplyBatchResidualAdd(adapter, xSpan, ySpan, batchSize);
        _backend.UpdateBuffer(yBuf, MemoryMarshal.AsBytes(ySpan));
        _backend.BeginCommandList();
    }

    private void ApplyEoRaGroupIfPresent(
        IGpuTensorBuffer sharedXBuf,
        int batchSize,
        params (IGpuTensorBuffer YBuf, EoRaAdapter? Adapter)[] targets)
    {
        EoRaAdapter? first = null;
        for (int i = 0; i < targets.Length; i++)
        {
            if (targets[i].Adapter is not null)
            {
                first = targets[i].Adapter;
                break;
            }
        }
        if (first is null)
            return;

        _backend.EndAndSubmit(wait: true);
        Span<float> xSpan = _eoraXScratch!.AsSpan(0, checked(batchSize * first.Cols));
        _backend.DownloadFloats(sharedXBuf, xSpan);

        for (int i = 0; i < targets.Length; i++)
        {
            var adapter = targets[i].Adapter;
            if (adapter is null)
                continue;
            Span<float> ySpan = _eoraYScratch!.AsSpan(0, checked(batchSize * adapter.Rows));
            _backend.DownloadFloats(targets[i].YBuf, ySpan);
            GltbEoRaModelAdapters.ApplyBatchResidualAdd(adapter, xSpan, ySpan, batchSize);
            _backend.UpdateBuffer(targets[i].YBuf, MemoryMarshal.AsBytes(ySpan));
        }
        _backend.BeginCommandList();
    }

    public (string Text, GenerationStats Stats) Generate(
        string prompt,
        GenerationOptions? options = null,
        Action<string>? onTokenText = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var opts = options ?? new GenerationOptions();
        ArgumentOutOfRangeException.ThrowIfNegative(opts.MaxTokens, nameof(options));

        int[] promptIds = Tokenizer.Encode(prompt);
        if (promptIds.Length == 0)
            promptIds = Config.BosTokenId >= 0 ? [Config.BosTokenId] : [0];

        if (promptIds.Length >= MaxSeqLen)
            throw new ArgumentException($"Prompt token count ({promptIds.Length}) exceeds MaxSeqLen ({MaxSeqLen}).", nameof(prompt));

        int maxGenerable = MaxSeqLen - promptIds.Length;
        int effectiveMaxTokens = Math.Min(opts.MaxTokens, maxGenerable);

        bool greedy = opts.Temperature <= 1e-5f;
        float[]? logits = greedy ? null : new float[Config.VocabSize];
        var rng = new Random(opts.Seed);
        var history = new List<int>(promptIds.Length + effectiveMaxTokens);
        history.AddRange(promptIds);

        var swPrefill = Stopwatch.StartNew();
        int nextToken;
        if (greedy)
        {
            nextToken = PrefillTokensCore(promptIds, startPos: 0, default, computeLastLogits: true);
        }
        else
        {
            PrefillTokensCore(promptIds, startPos: 0, logits!, computeLastLogits: true);
            nextToken = SampleNextToken(
                logits!,
                opts.Temperature,
                opts.TopP,
                opts.TopK,
                opts.RepetitionPenalty,
                CollectionsMarshal.AsSpan(history),
                rng);
        }
        swPrefill.Stop();

        var generated = new List<int>(effectiveMaxTokens);
        var utf8Decoder = Encoding.UTF8.GetDecoder();
        var fullText = new StringBuilder();
        var swDecode = Stopwatch.StartNew();
        int pos = promptIds.Length;

        for (int step = 0; step < effectiveMaxTokens && pos < MaxSeqLen; step++)
        {
            if (Tokenizer.IsStopToken(nextToken))
                break;

            generated.Add(nextToken);
            history.Add(nextToken);
            string piece = Tokenizer.DecodeTokenIncremental(nextToken, utf8Decoder);
            if (piece.Length > 0)
            {
                fullText.Append(piece);
                onTokenText?.Invoke(piece);
            }

            if (step == effectiveMaxTokens - 1 || pos + 1 >= MaxSeqLen)
                break;

            if (greedy)
            {
                nextToken = ForwardToken(nextToken, pos, default, computeLogits: true);
            }
            else
            {
                ForwardToken(nextToken, pos, logits, computeLogits: true);
                nextToken = SampleNextToken(
                    logits!,
                    opts.Temperature,
                    opts.TopP,
                    opts.TopK,
                    opts.RepetitionPenalty,
                    CollectionsMarshal.AsSpan(history),
                    rng);
            }
            pos++;
        }
        swDecode.Stop();

        string flushedTail = SimpleBpeTokenizer.FlushUtf8Decoder(utf8Decoder);
        if (flushedTail.Length > 0)
        {
            fullText.Append(flushedTail);
            onTokenText?.Invoke(flushedTail);
        }

        double prefillMs = swPrefill.Elapsed.TotalMilliseconds;
        double decodeMs = swDecode.Elapsed.TotalMilliseconds;
        double prefillTps = prefillMs > 0.0 ? promptIds.Length * 1000.0 / prefillMs : 0.0;
        double decodeTps = decodeMs > 0.0 ? generated.Count * 1000.0 / decodeMs : 0.0;

        string text = fullText.ToString();
        var stats = new GenerationStats(promptIds.Length, generated.Count, prefillMs, decodeMs, prefillTps, decodeTps, VramEstimate);
        return (text, stats);
    }

    public int SampleNextToken(
        Span<float> logits,
        float temperature,
        float topP,
        int topK,
        float repetitionPenalty,
        ReadOnlySpan<int> history,
        Random? rng = null)
    {
        if (logits.IsEmpty)
            throw new ArgumentException("Logits span cannot be empty.", nameof(logits));

        bool anyNonNaN = false;
        for (int i = 0; i < logits.Length; i++)
        {
            if (!float.IsNaN(logits[i]))
            {
                anyNonNaN = true;
                break;
            }
        }
        if (!anyNonNaN)
            throw new InvalidOperationException("Cannot sample token from all-NaN logits.");

        if (repetitionPenalty > 1.0f && !history.IsEmpty)
        {
            int start = Math.Max(0, history.Length - 128);
            var seen = new HashSet<int>();
            for (int i = start; i < history.Length; i++)
            {
                int id = history[i];
                if ((uint)id < (uint)logits.Length && seen.Add(id))
                    logits[id] = logits[id] > 0.0f ? logits[id] / repetitionPenalty : logits[id] * repetitionPenalty;
            }
        }

        if (temperature <= 1e-5f)
        {
            int greedyTok = ArgMaxHost(logits);
            if (greedyTok < 0)
                throw new InvalidOperationException("Cannot select argmax token from all-NaN logits.");
            return greedyTok;
        }

        int n = logits.Length;
        int k = topK <= 0 ? n : Math.Clamp(topK, 1, n);
        if (k == 1)
        {
            int top1Tok = ArgMaxHost(logits);
            if (top1Tok < 0)
                throw new InvalidOperationException("Cannot select top-1 token from all-NaN logits.");
            return top1Tok;
        }

        var activeRng = rng ?? _defaultRng;
        float[] topVals = System.Buffers.ArrayPool<float>.Shared.Rent(k);
        int[] topIds = System.Buffers.ArrayPool<int>.Shared.Rent(k);
        double[] probs = System.Buffers.ArrayPool<double>.Shared.Rent(k);

        try
        {
            if (k == n)
            {
                int validCount = 0;
                for (int i = 0; i < n; i++)
                {
                    float v = logits[i];
                    if (float.IsNaN(v))
                        continue;
                    topVals[validCount] = v;
                    topIds[validCount] = i;
                    validCount++;
                }
                if (validCount == 0)
                    throw new InvalidOperationException("Cannot sample token from all-NaN logits.");

                Array.Sort(topVals, topIds, 0, validCount);
                return SampleFromSortedDescending(topVals, topIds, probs, validCount, temperature, topP, activeRng);
            }
            else
            {
                // Bounded top-k over non-NaN logits using a min-heap in O(V log k)
                int heapCount = 0;
                for (int i = 0; i < n; i++)
                {
                    float v = logits[i];
                    if (float.IsNaN(v))
                        continue;

                    if (heapCount < k)
                    {
                        topVals[heapCount] = v;
                        topIds[heapCount] = i;
                        heapCount++;
                        if (heapCount == k)
                        {
                            for (int h = (k >> 1) - 1; h >= 0; h--)
                                SiftDownMinHeap(topVals, topIds, k, h);
                        }
                    }
                    else if (v > topVals[0])
                    {
                        topVals[0] = v;
                        topIds[0] = i;
                        SiftDownMinHeap(topVals, topIds, k, 0);
                    }
                }

                if (heapCount == 0)
                    throw new InvalidOperationException("Cannot sample token from all-NaN logits.");

                Array.Sort(topVals, topIds, 0, heapCount);
                return SampleFromSortedDescending(topVals, topIds, probs, heapCount, temperature, topP, activeRng);
            }
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(topVals);
            System.Buffers.ArrayPool<int>.Shared.Return(topIds);
            System.Buffers.ArrayPool<double>.Shared.Return(probs);
        }
    }

    private static int SampleFromSortedDescending(
        float[] topVals,
        int[] topIds,
        double[] probs,
        int count,
        float temperature,
        float topP,
        Random activeRng)
    {
        // topVals[0..count-1] is ascending; iterate from count-1 down to 0.
        float maxLogit = topVals[count - 1];
        if (float.IsNegativeInfinity(maxLogit))
            return topIds[count - 1];

        double sumExp = 0.0;
        if (float.IsPositiveInfinity(maxLogit))
        {
            for (int i = 0; i < count; i++)
            {
                double p = float.IsPositiveInfinity(topVals[count - 1 - i]) ? 1.0 : 0.0;
                probs[i] = p;
                sumExp += p;
            }
        }
        else
        {
            for (int i = 0; i < count; i++)
            {
                float v = topVals[count - 1 - i];
                double p = float.IsNegativeInfinity(v) ? 0.0 : Math.Exp((v - maxLogit) / temperature);
                if (!double.IsFinite(p)) p = 0.0;
                probs[i] = p;
                sumExp += p;
            }
        }

        if (sumExp <= 0.0 || !double.IsFinite(sumExp))
            return topIds[count - 1];

        double cum = 0.0;
        int cutoff = count;
        for (int i = 0; i < count; i++)
        {
            probs[i] /= sumExp;
            cum += probs[i];
            if (cum >= topP)
            {
                cutoff = i + 1;
                break;
            }
        }

        double norm = 0.0;
        for (int i = 0; i < cutoff; i++) norm += probs[i];
        double r = activeRng.NextDouble() * norm;
        double acc = 0.0;
        for (int i = 0; i < cutoff; i++)
        {
            acc += probs[i];
            if (r <= acc)
                return topIds[count - 1 - i];
        }
        return topIds[count - 1];
    }

    private static void SiftDownMinHeap(float[] vals, int[] ids, int count, int idx)
    {
        float v = vals[idx];
        int id = ids[idx];
        int half = count >> 1;
        while (idx < half)
        {
            int child = (idx << 1) + 1;
            int right = child + 1;
            if (right < count && vals[right] < vals[child])
                child = right;
            if (v <= vals[child])
                break;
            vals[idx] = vals[child];
            ids[idx] = ids[child];
            idx = child;
        }
        vals[idx] = v;
        ids[idx] = id;
    }

    internal static int ArgMaxHost(ReadOnlySpan<float> logits)
    {
        int bestIdx = -1;
        float bestVal = 0.0f;
        for (int i = 0; i < logits.Length; i++)
        {
            float v = logits[i];
            if (float.IsNaN(v))
                continue;
            if (bestIdx < 0 || v > bestVal)
            {
                bestVal = v;
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    private static (LittleBit2Tensor Tensor, GltbSalientBlock? Salient) ReadLayerMatrix(GltbReader reader, string name)
    {
        var entry = reader.GetEntry(name);
        if (entry.Kind == GltbTensorKind.LittleBit2Hybrid)
        {
            var (tensor, salient) = reader.ReadLittleBit2HybridTensor(name);
            return (tensor, salient);
        }
        return (reader.ReadLittleBit2Tensor(name), null);
    }

    internal static (float Low, float High, float InvFactor, float AttnFactor) ComputeYarnParameters(GltbModelConfig cfg)
    {
        if (!float.IsFinite(cfg.RopeFreqScale) || cfg.RopeFreqScale <= 0.0f)
        {
            string val = float.IsFinite(cfg.RopeFreqScale) ? cfg.RopeFreqScale.ToString(CultureInfo.InvariantCulture) : "non-finite";
            throw new InvalidDataException($"Invalid .gltb Config.RopeFreqScale ({val}): must be finite and > 0.");
        }
        if (!float.IsFinite(cfg.RopeTheta) || cfg.RopeTheta <= 0.0f)
        {
            string val = float.IsFinite(cfg.RopeTheta) ? cfg.RopeTheta.ToString(CultureInfo.InvariantCulture) : "non-finite";
            throw new InvalidDataException($"Invalid .gltb Config.RopeTheta ({val}): must be finite and > 0.");
        }

        bool isYarn = string.Equals(cfg.RopeScalingType, "yarn", StringComparison.OrdinalIgnoreCase);
        if (!isYarn)
            return (0.0f, 1.0f, 1.0f, 1.0f);

        if (!float.IsFinite(cfg.RopeScalingFactor) || cfg.RopeScalingFactor <= 0.0f)
        {
            string val = float.IsFinite(cfg.RopeScalingFactor) ? cfg.RopeScalingFactor.ToString(CultureInfo.InvariantCulture) : "non-finite";
            throw new InvalidDataException($"Invalid .gltb Config.RopeScalingFactor ({val}) for YaRN RoPE: must be finite and > 0.");
        }
        if (!float.IsFinite(cfg.RopeYarnBetaFast) || cfg.RopeYarnBetaFast <= 0.0f)
        {
            string val = float.IsFinite(cfg.RopeYarnBetaFast) ? cfg.RopeYarnBetaFast.ToString(CultureInfo.InvariantCulture) : "non-finite";
            throw new InvalidDataException($"Invalid .gltb Config.RopeYarnBetaFast ({val}) for YaRN RoPE: must be finite and > 0.");
        }
        if (!float.IsFinite(cfg.RopeYarnBetaSlow) || cfg.RopeYarnBetaSlow <= 0.0f)
        {
            string val = float.IsFinite(cfg.RopeYarnBetaSlow) ? cfg.RopeYarnBetaSlow.ToString(CultureInfo.InvariantCulture) : "non-finite";
            throw new InvalidDataException($"Invalid .gltb Config.RopeYarnBetaSlow ({val}) for YaRN RoPE: must be finite and > 0.");
        }
        if (!float.IsFinite(cfg.RopeYarnAttnFactor) || cfg.RopeYarnAttnFactor <= 0.0f)
        {
            string val = float.IsFinite(cfg.RopeYarnAttnFactor) ? cfg.RopeYarnAttnFactor.ToString(CultureInfo.InvariantCulture) : "non-finite";
            throw new InvalidDataException($"Invalid .gltb Config.RopeYarnAttnFactor ({val}) for YaRN RoPE: must be finite and > 0.");
        }

        float attnFactor = cfg.RopeYarnAttnFactor;
        if (cfg.RopeScalingFactor <= 1.0f)
            return (0.0f, 1.0f, 1.0f, attnFactor);

        int origCtx = cfg.RopeOriginalContextLength > 0 ? cfg.RopeOriginalContextLength : cfg.MaxPositionEmbeddings;
        float twoLnBase = 2.0f * MathF.Log(cfg.RopeTheta);
        if (origCtx <= 0 || twoLnBase <= 0.0f || !float.IsFinite(twoLnBase))
            return (0.0f, 1.0f, 1.0f, attnFactor);

        float dLow = cfg.HeadDim * MathF.Log(origCtx / (cfg.RopeYarnBetaFast * 2.0f * MathF.PI)) / twoLnBase;
        float dHigh = cfg.HeadDim * MathF.Log(origCtx / (cfg.RopeYarnBetaSlow * 2.0f * MathF.PI)) / twoLnBase;
        float yarnLow = MathF.Max(MathF.Floor(dLow), 0.0f);
        float yarnHigh = MathF.Min(MathF.Ceiling(dHigh), cfg.HeadDim - 1);
        if (MathF.Abs(yarnHigh - yarnLow) < 1e-6f)
            yarnHigh = yarnLow + 0.001f;
        float yarnInvFactor = 1.0f / cfg.RopeScalingFactor;
        return (yarnLow, yarnHigh, yarnInvFactor, attnFactor);
    }

    private static int MaxRankOf(int current, params LittleBit2Tensor[] tensors)
    {
        int r = current;
        foreach (var t in tensors)
        {
            if (t.Primary.Rank > r) r = t.Primary.Rank;
            if (t.Residual is { } res && res.Rank > r) r = res.Rank;
        }
        return r;
    }

    private static int MaxFusedRankOf(int current, params LittleBit2Tensor[] tensors)
    {
        int r = current;
        foreach (var t in tensors)
        {
            int fused = ((t.Primary.Rank + 3) & ~3) + (t.Residual is { } res ? ((res.Rank + 3) & ~3) : 0);
            if (fused > r) r = fused;
        }
        return r;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        _dArgmaxToken.Dispose();
        _dLogits.Dispose();
        _dBatchTokenIds.Dispose();
        _dLatentZV.Dispose();
        _dLatentZK.Dispose();
        _dLatentZQ.Dispose();
        _dFfnUp.Dispose();
        _dFfnGate.Dispose();
        _dAttnOut.Dispose();
        _dV.Dispose();
        _dK.Dispose();
        _dQ.Dispose();
        _dXNorm.Dispose();
        _dX.Dispose();

        for (int i = 0; i < _layers.Length; i++)
        {
            _layers[i]?.Dispose();
            _kCaches[i]?.Dispose();
            _vCaches[i]?.Dispose();
        }
        if (_ownsLmHead) _dLmHead.Dispose();
        _dOutputNorm.Dispose();
        _dTokenEmbd.Dispose();

        if (_ownsBackend)
            _backend.Dispose();
    }
}
