namespace Glacier.LittleBit.Training;

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Numerics.Tensors;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.IO;
using Glacier.LittleBit.Runtime;

/// <summary>
/// Memory-bounded streaming/cached FP32 &amp; Q8_0 reference transformer evaluator over <see cref="IModelSource"/>.
/// Powers teacher hidden/logit generation in <see cref="QatDistillationTrainer"/> and source comparison in <see cref="ModelQualityEvaluator"/>.
/// </summary>
public sealed class ReferenceTransformerEvaluator : IDisposable
{
    private readonly IModelSource _source;
    private readonly ILittleBitBackend? _backend;
    private readonly bool _ownsSource;

    private float[]? _embedCache;
    private float[]? _outputNormCache;
    private float[]? _lmHeadCache;
    private int _cachedGpuLayerIdx = -1;
    private readonly Dictionary<string, D3D12EncoderBackend.EncoderBuffer> _cachedGpuLayerWeights = new(StringComparer.Ordinal);
    private D3D12EncoderBackend.EncoderBuffer? _cachedGpuLmHead;

    // Optional Q8_0Aligned in-RAM layer cache for fast autoregressive GenerateGreedy
    private sealed class CachedLayer
    {
        public required float[] AttnNorm;
        public required float[] FfnNorm;
        public float[]? QNorm;
        public float[]? KNorm;
        public float[]? QBias;
        public float[]? KBias;
        public float[]? VBias;
        public required byte[] Q8;
        public required byte[] K8;
        public required byte[] V8;
        public required byte[] O8;
        public required byte[] Gate8;
        public required byte[] Up8;
        public required byte[] Down8;
        public (int Rows, int Cols) QShape;
        public (int Rows, int Cols) KShape;
        public (int Rows, int Cols) VShape;
        public (int Rows, int Cols) OShape;
        public (int Rows, int Cols) GateShape;
        public (int Rows, int Cols) UpShape;
        public (int Rows, int Cols) DownShape;
    }

    private CachedLayer[]? _layerQ8Cache;

    public GltbModelConfig Config => _source.Config;
    public GltbTokenizerData TokenizerData => _source.Tokenizer;

    public ReferenceTransformerEvaluator(IModelSource source, ILittleBitBackend? backend = null, bool ownsSource = false)
    {
        _source = source ?? throw new ArgumentNullException(nameof(source));
        _backend = backend;
        _ownsSource = ownsSource;
    }

    public void ComputeEmbeddings(ReadOnlySpan<int> tokenIds, Span<float> dst)
    {
        int hidden = Config.HiddenSize;
        int seqLen = tokenIds.Length;
        if (dst.Length < checked(seqLen * hidden))
            throw new ArgumentException("Embedding destination buffer too small.", nameof(dst));

        _embedCache ??= _source.ReadTensorF32(CanonicalNames.TokenEmbd);
        for (int t = 0; t < seqLen; t++)
        {
            int tok = Math.Clamp(tokenIds[t], 0, Config.VocabSize - 1);
            _embedCache.AsSpan(tok * hidden, hidden).CopyTo(dst.Slice(t * hidden, hidden));
        }
    }

    public void ForwardSingleLayer(int layerIndex, ReadOnlySpan<float> x, int seqLen, Span<float> yOut)
    {
        int hidden = Config.HiddenSize;
        int qDim = Config.NumAttentionHeads * Config.HeadDim;
        int kvDim = Config.NumKeyValueHeads * Config.HeadDim;
        int inter = Config.IntermediateSize;
        int xLen = checked(seqLen * hidden);

        float[] attnNorm = _source.ReadTensorF32(CanonicalNames.LayerAttnNorm(layerIndex));
        float[] ffnNorm = _source.ReadTensorF32(CanonicalNames.LayerFfnNorm(layerIndex));
        float[]? qNorm = _source.HasTensor(CanonicalNames.LayerAttnQNorm(layerIndex)) ? _source.ReadTensorF32(CanonicalNames.LayerAttnQNorm(layerIndex)) : null;
        float[]? kNorm = _source.HasTensor(CanonicalNames.LayerAttnKNorm(layerIndex)) ? _source.ReadTensorF32(CanonicalNames.LayerAttnKNorm(layerIndex)) : null;
        float[]? qBias = _source.HasTensor(CanonicalNames.LayerAttnQBias(layerIndex)) ? _source.ReadTensorF32(CanonicalNames.LayerAttnQBias(layerIndex)) : null;
        float[]? kBias = _source.HasTensor(CanonicalNames.LayerAttnKBias(layerIndex)) ? _source.ReadTensorF32(CanonicalNames.LayerAttnKBias(layerIndex)) : null;
        float[]? vBias = _source.HasTensor(CanonicalNames.LayerAttnVBias(layerIndex)) ? _source.ReadTensorF32(CanonicalNames.LayerAttnVBias(layerIndex)) : null;

        float[] xNorm = new float[xLen];
        TransformerAutodiffBlock.RmsNormForward(x, attnNorm, xNorm, seqLen, hidden, Config.RmsNormEps);

        float[] q = new float[seqLen * qDim];
        float[] k = new float[seqLen * kvDim];
        float[] v = new float[seqLen * kvDim];

        LinearForward(CanonicalNames.LayerAttnQ(layerIndex), xNorm, seqLen, q, qBias);
        LinearForward(CanonicalNames.LayerAttnK(layerIndex), xNorm, seqLen, k, kBias);
        LinearForward(CanonicalNames.LayerAttnV(layerIndex), xNorm, seqLen, v, vBias);

        if (qNorm != null)
            TransformerAutodiffBlock.RmsNormHeadsForward(q, qNorm, q, seqLen, Config.NumAttentionHeads, Config.HeadDim, Config.RmsNormEps);
        if (kNorm != null)
            TransformerAutodiffBlock.RmsNormHeadsForward(k, kNorm, k, seqLen, Config.NumKeyValueHeads, Config.HeadDim, Config.RmsNormEps);

        var (yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor) = GltbGpuRunner.ComputeYarnParameters(Config);
        TransformerAutodiffBlock.ApplyRopeForward(q, k, seqLen, Config.NumAttentionHeads, Config.NumKeyValueHeads, Config.HeadDim, Config.RopeTheta, Config.RopeFreqScale, Config.RopeLayout, startPos: 0, yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor);

        float[] probs = new float[Config.NumAttentionHeads * seqLen * seqLen];
        float[] attnOut = new float[seqLen * qDim];
        TransformerAutodiffBlock.CausalGqaAttentionForward(q, k, v, probs, attnOut, seqLen, Config.NumAttentionHeads, Config.NumKeyValueHeads, Config.HeadDim);

        float[] oOut = new float[xLen];
        LinearForward(CanonicalNames.LayerAttnOutput(layerIndex), attnOut, seqLen, oOut, null);

        float[] xMid = new float[xLen];
        for (int i = 0; i < xLen; i++)
            xMid[i] = x[i] + oOut[i];

        TransformerAutodiffBlock.RmsNormForward(xMid, ffnNorm, xNorm, seqLen, hidden, Config.RmsNormEps);

        float[] gate = new float[seqLen * inter];
        float[] up = new float[seqLen * inter];
        LinearForward(CanonicalNames.LayerFfnGate(layerIndex), xNorm, seqLen, gate, null);
        LinearForward(CanonicalNames.LayerFfnUp(layerIndex), xNorm, seqLen, up, null);

        float[] swiglu = new float[seqLen * inter];
        TransformerAutodiffBlock.SwiGluForward(gate, up, swiglu, seqLen * inter);

        LinearForward(CanonicalNames.LayerFfnDown(layerIndex), swiglu, seqLen, yOut, null);
        for (int i = 0; i < xLen; i++)
            yOut[i] += xMid[i];
    }

    public void ApplyOutputHead(ReadOnlySpan<float> hiddenStates, int seqLen, Span<float> logitsOut)
    {
        int hidden = Config.HiddenSize;
        int vocab = Config.VocabSize;
        int xLen = checked(seqLen * hidden);
        if (hiddenStates.Length < xLen || logitsOut.Length < checked(seqLen * vocab))
            throw new ArgumentException("Buffer length mismatch in ApplyOutputHead.");

        _outputNormCache ??= _source.ReadTensorF32(CanonicalNames.OutputNorm);
        EnsureLmHeadLoaded();

        float[] normOut = new float[xLen];
        TransformerAutodiffBlock.RmsNormForward(hiddenStates, _outputNormCache, normOut, seqLen, hidden, Config.RmsNormEps);
        if (_backend is D3D12LittleBitBackend d3d &&
            (long)seqLen * vocab * hidden >= 131_072L &&
            seqLen <= 65535 * 16 &&
            vocab <= 65535 * 16 &&
            GetOrUploadLmHeadGpu(d3d) is { } dLmHead)
        {
            GemmCompute.GemmWithCachedGpuB(d3d.GetOrCreateQatEncoderBackend(), normOut, dLmHead, logitsOut, seqLen, vocab, hidden, transA: false, transB: true, accumulate: false);
            return;
        }

        GemmCompute.Gemm(_backend, normOut, _lmHeadCache!, logitsOut, seqLen, vocab, hidden, transA: false, transB: true, accumulate: false);
    }

    internal float[]? OutputNorm => _outputNormCache;
    internal float[]? LmHead => _lmHeadCache;

    internal void EnsureLmHeadLoaded()
    {
        _outputNormCache ??= _source.ReadTensorF32(CanonicalNames.OutputNorm);
        if (_lmHeadCache != null) return;
        if (!Config.TiedEmbeddings && _source.HasTensor(CanonicalNames.Output))
        {
            _lmHeadCache = _source.ReadTensorF32(CanonicalNames.Output);
        }
        else
        {
            _embedCache ??= _source.ReadTensorF32(CanonicalNames.TokenEmbd);
            _lmHeadCache = _embedCache;
        }
    }

    internal D3D12EncoderBackend.EncoderBuffer? GetOrUploadLmHeadGpu(D3D12LittleBitBackend d3d)
    {
        EnsureLmHeadLoaded();
        if (_cachedGpuLmHead != null)
            return _cachedGpuLmHead;

        var qatEnc = d3d.GetOrCreateQatEncoderBackend();
        _cachedGpuLmHead = qatEnc.UploadFloats(_lmHeadCache!);
        return _cachedGpuLmHead;
    }

    internal void ReleaseGpuCaches()
    {
        if (_backend is not D3D12LittleBitBackend d3d)
            return;
        var qatEnc = d3d.GetOrCreateQatEncoderBackend();
        foreach (var buf in _cachedGpuLayerWeights.Values)
            qatEnc.ReturnBuffer(buf);
        _cachedGpuLayerWeights.Clear();
        _cachedGpuLayerIdx = -1;

        if (_cachedGpuLmHead != null)
        {
            qatEnc.ReturnBuffer(_cachedGpuLmHead);
            _cachedGpuLmHead = null;
        }
    }

    internal void ReleaseGpuLayerCache()
    {
        if (_backend is not D3D12LittleBitBackend d3d)
            return;
        var qatEnc = d3d.GetOrCreateQatEncoderBackend();
        foreach (var buf in _cachedGpuLayerWeights.Values)
            qatEnc.ReturnBuffer(buf);
        _cachedGpuLayerWeights.Clear();
        _cachedGpuLayerIdx = -1;
    }

    public float[] ComputeSequenceLogits(ReadOnlySpan<int> tokenIds)
    {
        int seqLen = tokenIds.Length;
        if (seqLen <= 0)
            throw new ArgumentOutOfRangeException(nameof(tokenIds));

        int hidden = Config.HiddenSize;
        float[] cur = new float[seqLen * hidden];
        float[] next = new float[seqLen * hidden];
        ComputeEmbeddings(tokenIds, cur);

        for (int l = 0; l < Config.NumLayers; l++)
        {
            ForwardSingleLayer(l, cur, seqLen, next);
            (cur, next) = (next, cur);
        }

        float[] logits = new float[checked(seqLen * Config.VocabSize)];
        ApplyOutputHead(cur, seqLen, logits);
        return logits;
    }

    public string GenerateGreedy(
        string formattedPrompt,
        SimpleBpeTokenizer tokenizer,
        int maxTokens = 128,
        long maxCacheBytes = 4_000_000_000L)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentOutOfRangeException.ThrowIfNegative(maxTokens);
        int[] promptIds = tokenizer.Encode(formattedPrompt);
        if (promptIds.Length == 0)
            promptIds = Config.BosTokenId >= 0 ? [Config.BosTokenId] : [0];

        int maxContext = Config.MaxPositionEmbeddings > 0 ? Config.MaxPositionEmbeddings : 4096;
        if (promptIds.Length > maxContext || (promptIds.Length == maxContext && maxTokens > 0))
        {
            throw new ArgumentOutOfRangeException(
                nameof(formattedPrompt),
                promptIds.Length,
                $"Prompt token count ({promptIds.Length}) exceeds MaxPositionEmbeddings ({maxContext}).");
        }

        EnsureLayerQ8Cache(maxCacheBytes);

        int nLayers = Config.NumLayers;
        int kvDim = Config.NumKeyValueHeads * Config.HeadDim;
        int effectiveMaxTokens = Math.Min(maxTokens, maxContext - promptIds.Length);
        int maxTotalSeq = checked(promptIds.Length + effectiveMaxTokens);

        float[][] kCaches = new float[nLayers][];
        float[][] vCaches = new float[nLayers][];
        for (int l = 0; l < nLayers; l++)
        {
            kCaches[l] = new float[maxTotalSeq * kvDim];
            vCaches[l] = new float[maxTotalSeq * kvDim];
        }

        float[] logits = new float[Config.VocabSize];
        int nextTok = 0;
        for (int i = 0; i < promptIds.Length; i++)
        {
            bool computeLogits = i == promptIds.Length - 1;
            nextTok = ForwardTokenWithCache(promptIds[i], i, kCaches, vCaches, maxTotalSeq, logits, computeLogits);
        }

        var generated = new List<int>(effectiveMaxTokens);
        int pos = promptIds.Length;
        for (int step = 0; step < effectiveMaxTokens && pos < maxTotalSeq; step++)
        {
            if (tokenizer.IsStopToken(nextTok))
                break;

            generated.Add(nextTok);
            if (step == effectiveMaxTokens - 1 || pos + 1 >= maxTotalSeq)
                break;

            nextTok = ForwardTokenWithCache(nextTok, pos, kCaches, vCaches, maxTotalSeq, logits, computeLogits: true);
            pos++;
        }

        return tokenizer.Decode(generated.ToArray());
    }

    private void LinearForward(string canonicalName, ReadOnlySpan<float> x, int seqLen, Span<float> y, float[]? bias)
    {
        var (rows, cols) = _source.GetShape(canonicalName);
        if (_backend is D3D12LittleBitBackend d3d &&
            (long)seqLen * rows * cols >= 131_072L &&
            seqLen <= 65535 * 16 &&
            rows <= 65535 * 16)
        {
            int layerIdx = TryParseLayerIndex(canonicalName);
            if (layerIdx >= 0)
            {
                if (_cachedGpuLayerIdx != layerIdx)
                {
                    ReleaseGpuLayerCache();
                    _cachedGpuLayerIdx = layerIdx;
                }

                var qatEnc = d3d.GetOrCreateQatEncoderBackend();
                if (!_cachedGpuLayerWeights.TryGetValue(canonicalName, out var dW))
                {
                    float[] w = _source.ReadTensorF32(canonicalName);
                    dW = qatEnc.UploadFloats(w);
                    _cachedGpuLayerWeights[canonicalName] = dW;
                }

                GemmCompute.GemmWithCachedGpuB(qatEnc, x, dW, y, seqLen, rows, cols, transA: false, transB: true, accumulate: false);
            }
            else
            {
                float[] w = _source.ReadTensorF32(canonicalName);
                GemmCompute.Gemm(_backend, x, w, y, seqLen, rows, cols, transA: false, transB: true, accumulate: false);
            }
        }
        else
        {
            float[] w = _source.ReadTensorF32(canonicalName);
            GemmCompute.Gemm(_backend, x, w, y, seqLen, rows, cols, transA: false, transB: true, accumulate: false);
        }

        if (bias != null)
        {
            for (int t = 0; t < seqLen; t++)
            {
                int off = t * rows;
                for (int i = 0; i < rows; i++)
                    y[off + i] += bias[i];
            }
        }
    }

    private static int TryParseLayerIndex(string canonicalName)
    {
        if (!canonicalName.StartsWith("blk.", StringComparison.Ordinal))
            return -1;
        int dot = canonicalName.IndexOf('.', 4);
        if (dot <= 4)
            return -1;
        return int.TryParse(canonicalName.AsSpan(4, dot - 4), out int idx) ? idx : -1;
    }

    private void EnsureLayerQ8Cache(long maxCacheBytes)
    {
        if (_layerQ8Cache != null) return;

        long estBytes = 0;
        for (int l = 0; l < Config.NumLayers; l++)
        {
            estBytes += EstimateQ8Bytes(CanonicalNames.LayerAttnQ(l));
            estBytes += EstimateQ8Bytes(CanonicalNames.LayerAttnK(l));
            estBytes += EstimateQ8Bytes(CanonicalNames.LayerAttnV(l));
            estBytes += EstimateQ8Bytes(CanonicalNames.LayerAttnOutput(l));
            estBytes += EstimateQ8Bytes(CanonicalNames.LayerFfnGate(l));
            estBytes += EstimateQ8Bytes(CanonicalNames.LayerFfnUp(l));
            estBytes += EstimateQ8Bytes(CanonicalNames.LayerFfnDown(l));
        }

        if (estBytes > maxCacheBytes)
            return; // Stream directly from source when cache budget would be exceeded.

        var cache = new CachedLayer[Config.NumLayers];
        for (int l = 0; l < Config.NumLayers; l++)
        {
            var qShape = _source.GetShape(CanonicalNames.LayerAttnQ(l));
            var kShape = _source.GetShape(CanonicalNames.LayerAttnK(l));
            var vShape = _source.GetShape(CanonicalNames.LayerAttnV(l));
            var oShape = _source.GetShape(CanonicalNames.LayerAttnOutput(l));
            var gShape = _source.GetShape(CanonicalNames.LayerFfnGate(l));
            var uShape = _source.GetShape(CanonicalNames.LayerFfnUp(l));
            var dShape = _source.GetShape(CanonicalNames.LayerFfnDown(l));

            cache[l] = new CachedLayer
            {
                AttnNorm = _source.ReadTensorF32(CanonicalNames.LayerAttnNorm(l)),
                FfnNorm = _source.ReadTensorF32(CanonicalNames.LayerFfnNorm(l)),
                QNorm = _source.HasTensor(CanonicalNames.LayerAttnQNorm(l)) ? _source.ReadTensorF32(CanonicalNames.LayerAttnQNorm(l)) : null,
                KNorm = _source.HasTensor(CanonicalNames.LayerAttnKNorm(l)) ? _source.ReadTensorF32(CanonicalNames.LayerAttnKNorm(l)) : null,
                QBias = _source.HasTensor(CanonicalNames.LayerAttnQBias(l)) ? _source.ReadTensorF32(CanonicalNames.LayerAttnQBias(l)) : null,
                KBias = _source.HasTensor(CanonicalNames.LayerAttnKBias(l)) ? _source.ReadTensorF32(CanonicalNames.LayerAttnKBias(l)) : null,
                VBias = _source.HasTensor(CanonicalNames.LayerAttnVBias(l)) ? _source.ReadTensorF32(CanonicalNames.LayerAttnVBias(l)) : null,
                Q8 = GpuQuantBlocks.QuantizeQ8_0Aligned(_source.ReadTensorF32(CanonicalNames.LayerAttnQ(l)), qShape.Rows, qShape.Cols),
                K8 = GpuQuantBlocks.QuantizeQ8_0Aligned(_source.ReadTensorF32(CanonicalNames.LayerAttnK(l)), kShape.Rows, kShape.Cols),
                V8 = GpuQuantBlocks.QuantizeQ8_0Aligned(_source.ReadTensorF32(CanonicalNames.LayerAttnV(l)), vShape.Rows, vShape.Cols),
                O8 = GpuQuantBlocks.QuantizeQ8_0Aligned(_source.ReadTensorF32(CanonicalNames.LayerAttnOutput(l)), oShape.Rows, oShape.Cols),
                Gate8 = GpuQuantBlocks.QuantizeQ8_0Aligned(_source.ReadTensorF32(CanonicalNames.LayerFfnGate(l)), gShape.Rows, gShape.Cols),
                Up8 = GpuQuantBlocks.QuantizeQ8_0Aligned(_source.ReadTensorF32(CanonicalNames.LayerFfnUp(l)), uShape.Rows, uShape.Cols),
                Down8 = GpuQuantBlocks.QuantizeQ8_0Aligned(_source.ReadTensorF32(CanonicalNames.LayerFfnDown(l)), dShape.Rows, dShape.Cols),
                QShape = qShape,
                KShape = kShape,
                VShape = vShape,
                OShape = oShape,
                GateShape = gShape,
                UpShape = uShape,
                DownShape = dShape
            };
        }

        _layerQ8Cache = cache;
    }

    private long EstimateQ8Bytes(string name)
    {
        var (r, c) = _source.GetShape(name);
        return GpuQuantBlocks.GetQ8MatrixByteCount(r, c);
    }

    private int ForwardTokenWithCache(
        int tokenId,
        int pos,
        float[][] kCaches,
        float[][] vCaches,
        int maxTotalSeq,
        float[] logitsOut,
        bool computeLogits)
    {
        int hidden = Config.HiddenSize;
        int qDim = Config.NumAttentionHeads * Config.HeadDim;
        int kvDim = Config.NumKeyValueHeads * Config.HeadDim;
        int inter = Config.IntermediateSize;
        int kvGroup = Math.Max(1, Config.NumAttentionHeads / Config.NumKeyValueHeads);
        float attnScale = 1.0f / MathF.Sqrt(Config.HeadDim);

        float[] x = new float[hidden];
        ComputeEmbeddings([tokenId], x);

        float[] xNorm = new float[hidden];
        float[] q = new float[qDim];
        float[] k = new float[kvDim];
        float[] v = new float[kvDim];
        float[] attnOut = new float[qDim];
        float[] oOut = new float[hidden];
        float[] gate = new float[inter];
        float[] up = new float[inter];
        float[] swiglu = new float[inter];
        float[] scores = new float[pos + 1];
        var (yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor) = GltbGpuRunner.ComputeYarnParameters(Config);

        for (int l = 0; l < Config.NumLayers; l++)
        {
            if (_layerQ8Cache != null)
            {
                var cl = _layerQ8Cache[l];
                TransformerAutodiffBlock.RmsNormForward(x, cl.AttnNorm, xNorm, 1, hidden, Config.RmsNormEps);
                Q8Gemv(cl.Q8, cl.QShape.Rows, cl.QShape.Cols, xNorm, q, cl.QBias);
                Q8Gemv(cl.K8, cl.KShape.Rows, cl.KShape.Cols, xNorm, k, cl.KBias);
                Q8Gemv(cl.V8, cl.VShape.Rows, cl.VShape.Cols, xNorm, v, cl.VBias);
                if (cl.QNorm != null) TransformerAutodiffBlock.RmsNormHeadsForward(q, cl.QNorm, q, 1, Config.NumAttentionHeads, Config.HeadDim, Config.RmsNormEps);
                if (cl.KNorm != null) TransformerAutodiffBlock.RmsNormHeadsForward(k, cl.KNorm, k, 1, Config.NumKeyValueHeads, Config.HeadDim, Config.RmsNormEps);
            }
            else
            {
                float[] attnNorm = _source.ReadTensorF32(CanonicalNames.LayerAttnNorm(l));
                TransformerAutodiffBlock.RmsNormForward(x, attnNorm, xNorm, 1, hidden, Config.RmsNormEps);
                LinearForward(CanonicalNames.LayerAttnQ(l), xNorm, 1, q, _source.HasTensor(CanonicalNames.LayerAttnQBias(l)) ? _source.ReadTensorF32(CanonicalNames.LayerAttnQBias(l)) : null);
                LinearForward(CanonicalNames.LayerAttnK(l), xNorm, 1, k, _source.HasTensor(CanonicalNames.LayerAttnKBias(l)) ? _source.ReadTensorF32(CanonicalNames.LayerAttnKBias(l)) : null);
                LinearForward(CanonicalNames.LayerAttnV(l), xNorm, 1, v, _source.HasTensor(CanonicalNames.LayerAttnVBias(l)) ? _source.ReadTensorF32(CanonicalNames.LayerAttnVBias(l)) : null);
                if (_source.HasTensor(CanonicalNames.LayerAttnQNorm(l)))
                    TransformerAutodiffBlock.RmsNormHeadsForward(q, _source.ReadTensorF32(CanonicalNames.LayerAttnQNorm(l)), q, 1, Config.NumAttentionHeads, Config.HeadDim, Config.RmsNormEps);
                if (_source.HasTensor(CanonicalNames.LayerAttnKNorm(l)))
                    TransformerAutodiffBlock.RmsNormHeadsForward(k, _source.ReadTensorF32(CanonicalNames.LayerAttnKNorm(l)), k, 1, Config.NumKeyValueHeads, Config.HeadDim, Config.RmsNormEps);
            }

            TransformerAutodiffBlock.ApplyRopeForward(q, k, 1, Config.NumAttentionHeads, Config.NumKeyValueHeads, Config.HeadDim, Config.RopeTheta, Config.RopeFreqScale, Config.RopeLayout, startPos: pos, yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor);

            k.AsSpan().CopyTo(kCaches[l].AsSpan(pos * kvDim, kvDim));
            v.AsSpan().CopyTo(vCaches[l].AsSpan(pos * kvDim, kvDim));

            Array.Clear(attnOut);
            for (int h = 0; h < Config.NumAttentionHeads; h++)
            {
                int hKv = h / kvGroup;
                ReadOnlySpan<float> qHead = q.AsSpan(h * Config.HeadDim, Config.HeadDim);

                float maxScore = float.NegativeInfinity;
                for (int t = 0; t <= pos; t++)
                {
                    ReadOnlySpan<float> kHead = kCaches[l].AsSpan(t * kvDim + hKv * Config.HeadDim, Config.HeadDim);
                    float sc = TensorPrimitives.Dot(qHead, kHead) * attnScale;
                    scores[t] = sc;
                    if (sc > maxScore) maxScore = sc;
                }

                double sumExp = 0.0;
                for (int t = 0; t <= pos; t++)
                {
                    float e = MathF.Exp(scores[t] - maxScore);
                    scores[t] = e;
                    sumExp += e;
                }

                float invSum = (float)(1.0 / sumExp);
                Span<float> oHead = attnOut.AsSpan(h * Config.HeadDim, Config.HeadDim);
                for (int t = 0; t <= pos; t++)
                {
                    float p = scores[t] * invSum;
                    ReadOnlySpan<float> vHead = vCaches[l].AsSpan(t * kvDim + hKv * Config.HeadDim, Config.HeadDim);
                    TensorPrimitives.MultiplyAdd(vHead, p, oHead, oHead);
                }
            }

            if (_layerQ8Cache != null)
            {
                var cl = _layerQ8Cache[l];
                Q8Gemv(cl.O8, cl.OShape.Rows, cl.OShape.Cols, attnOut, oOut, null);
                for (int i = 0; i < hidden; i++) x[i] += oOut[i];

                TransformerAutodiffBlock.RmsNormForward(x, cl.FfnNorm, xNorm, 1, hidden, Config.RmsNormEps);
                Q8Gemv(cl.Gate8, cl.GateShape.Rows, cl.GateShape.Cols, xNorm, gate, null);
                Q8Gemv(cl.Up8, cl.UpShape.Rows, cl.UpShape.Cols, xNorm, up, null);
                TransformerAutodiffBlock.SwiGluForward(gate, up, swiglu, inter);
                Q8Gemv(cl.Down8, cl.DownShape.Rows, cl.DownShape.Cols, swiglu, oOut, null);
                for (int i = 0; i < hidden; i++) x[i] += oOut[i];
            }
            else
            {
                LinearForward(CanonicalNames.LayerAttnOutput(l), attnOut, 1, oOut, null);
                for (int i = 0; i < hidden; i++) x[i] += oOut[i];

                float[] ffnNorm = _source.ReadTensorF32(CanonicalNames.LayerFfnNorm(l));
                TransformerAutodiffBlock.RmsNormForward(x, ffnNorm, xNorm, 1, hidden, Config.RmsNormEps);
                LinearForward(CanonicalNames.LayerFfnGate(l), xNorm, 1, gate, null);
                LinearForward(CanonicalNames.LayerFfnUp(l), xNorm, 1, up, null);
                TransformerAutodiffBlock.SwiGluForward(gate, up, swiglu, inter);
                LinearForward(CanonicalNames.LayerFfnDown(l), swiglu, 1, oOut, null);
                for (int i = 0; i < hidden; i++) x[i] += oOut[i];
            }
        }

        if (!computeLogits)
            return -1;

        ApplyOutputHead(x, 1, logitsOut);
        int bestIdx = 0;
        float bestVal = float.NegativeInfinity;
        for (int i = 0; i < Config.VocabSize; i++)
        {
            if (logitsOut[i] > bestVal)
            {
                bestVal = logitsOut[i];
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    private static unsafe void Q8Gemv(byte[] q8Data, int rows, int cols, ReadOnlySpan<float> x, Span<float> y, float[]? bias)
    {
        int blocksPerRow = GpuQuantBlocks.GetBlocksPerRow(cols);
        long rowBytes = (long)blocksPerRow * GpuQuantBlocks.Q8AlignedBlockBytes;

        fixed (byte* pData = q8Data)
        fixed (float* pX = x)
        fixed (float* pY = y)
        {
            if (rows >= 64 && (long)rows * cols >= 65_536L)
            {
                nint dataAddr = (nint)pData;
                nint xAddr = (nint)pX;
                nint yAddr = (nint)pY;

                Parallel.ForEach(Partitioner.Create(0, rows), range =>
                {
                    byte* dp = (byte*)dataAddr;
                    float* xp = (float*)xAddr;
                    float* yp = (float*)yAddr;
                    for (int r = range.Item1; r < range.Item2; r++)
                    {
                        yp[r] = Q8GemvRow(dp + (long)r * rowBytes, xp, cols, blocksPerRow, bias != null ? bias[r] : 0.0);
                    }
                });
            }
            else
            {
                for (int r = 0; r < rows; r++)
                {
                    pY[r] = Q8GemvRow(pData + (long)r * rowBytes, pX, cols, blocksPerRow, bias != null ? bias[r] : 0.0);
                }
            }
        }
    }

    private static unsafe float Q8GemvRow(byte* rowPtr, float* pX, int cols, int blocksPerRow, double initSum)
    {
        double sum = initSum;
        if (Avx2.IsSupported)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int colBase = b * GpuQuantBlocks.BlockElements;
                int valid = Math.Min(GpuQuantBlocks.BlockElements, cols - colBase);
                byte* blk = rowPtr + (long)b * GpuQuantBlocks.Q8AlignedBlockBytes;
                float d = *(float*)blk;
                sbyte* qs = (sbyte*)(blk + 4);

                double blockDot;
                if (valid == GpuQuantBlocks.BlockElements)
                {
                    float* px = pX + colBase;
                    Vector256<float> q0 = Vector256.ConvertToSingle(Avx2.ConvertToVector256Int32(qs));
                    Vector256<float> q1 = Vector256.ConvertToSingle(Avx2.ConvertToVector256Int32(qs + 8));
                    Vector256<float> q2 = Vector256.ConvertToSingle(Avx2.ConvertToVector256Int32(qs + 16));
                    Vector256<float> q3 = Vector256.ConvertToSingle(Avx2.ConvertToVector256Int32(qs + 24));

                    Vector256<float> x0 = Vector256.Load(px);
                    Vector256<float> x1 = Vector256.Load(px + 8);
                    Vector256<float> x2 = Vector256.Load(px + 16);
                    Vector256<float> x3 = Vector256.Load(px + 24);

                    Vector256<float> acc0 = Vector256.Multiply(q0, x0);
                    Vector256<float> acc1 = Vector256.Multiply(q1, x1);
                    if (Fma.IsSupported)
                    {
                        acc0 = Fma.MultiplyAdd(q2, x2, acc0);
                        acc1 = Fma.MultiplyAdd(q3, x3, acc1);
                    }
                    else
                    {
                        acc0 = Vector256.Add(acc0, Vector256.Multiply(q2, x2));
                        acc1 = Vector256.Add(acc1, Vector256.Multiply(q3, x3));
                    }

                    blockDot = Vector256.Sum(Vector256.Add(acc0, acc1));
                }
                else
                {
                    blockDot = 0.0;
                    for (int i = 0; i < valid; i++)
                        blockDot += qs[i] * pX[colBase + i];
                }
                sum += d * blockDot;
            }
        }
        else
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int colBase = b * GpuQuantBlocks.BlockElements;
                int valid = Math.Min(GpuQuantBlocks.BlockElements, cols - colBase);
                byte* blk = rowPtr + (long)b * GpuQuantBlocks.Q8AlignedBlockBytes;
                float d = *(float*)blk;
                sbyte* qs = (sbyte*)(blk + 4);
                double blockDot = 0.0;
                for (int i = 0; i < valid; i++)
                    blockDot += qs[i] * pX[colBase + i];
                sum += d * blockDot;
            }
        }
        return (float)sum;
    }

    public void Dispose()
    {
        ReleaseGpuCaches();
        if (_ownsSource)
            _source.Dispose();
    }
}
