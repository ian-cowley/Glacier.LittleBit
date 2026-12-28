namespace Glacier.LittleBit.Runtime;

using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics.Tensors;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.IO;
using Glacier.LittleBit.Training;
using Glacier.Quant.Calibration;
using Glacier.Quant.Kernels;

/// <summary>
/// Per-layer FP16 EoRA-Eig low-rank residual adapters loaded from a <c>.gltb.eora</c> sidecar.
/// </summary>
public sealed class GltbEoRaLayerAdapters
{
    public EoRaAdapter? AttnQ { get; init; }
    public EoRaAdapter? AttnK { get; init; }
    public EoRaAdapter? AttnV { get; init; }
    public EoRaAdapter? AttnOutput { get; init; }
    public EoRaAdapter? FfnGate { get; init; }
    public EoRaAdapter? FfnUp { get; init; }
    public EoRaAdapter? FfnDown { get; init; }
}

/// <summary>
/// Runtime container of per-layer <see cref="EoRaAdapter"/> compensation branches loaded from a
/// <c>.gltb.eora</c> sidecar, providing zero-materialization <c>O(r * (M + K))</c> fused residual-add.
/// </summary>
public sealed class GltbEoRaModelAdapters
{
    public GltbEoRaModelMetadata Metadata { get; }
    public IReadOnlyList<GltbEoRaLayerAdapters> Layers { get; }
    public int TotalAdapters { get; }

    private GltbEoRaModelAdapters(
        GltbEoRaModelMetadata metadata,
        GltbEoRaLayerAdapters[] layers,
        int totalAdapters)
    {
        Metadata = metadata;
        Layers = layers;
        TotalAdapters = totalAdapters;
    }

    public static GltbEoRaModelAdapters Load(string sidecarPath, int numLayers)
    {
        ArgumentException.ThrowIfNullOrEmpty(sidecarPath);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numLayers);

        using var reader = new GltbEoRaSidecarReader(sidecarPath);
        var all = reader.ReadAllAdapters();
        var layers = new GltbEoRaLayerAdapters[numLayers];
        int count = 0;

        for (int l = 0; l < numLayers; l++)
        {
            EoRaAdapter? Get(string name)
            {
                if (all.TryGetValue(name, out var a))
                {
                    count++;
                    return a;
                }
                return null;
            }

            layers[l] = new GltbEoRaLayerAdapters
            {
                AttnQ = Get(CanonicalNames.LayerAttnQ(l)),
                AttnK = Get(CanonicalNames.LayerAttnK(l)),
                AttnV = Get(CanonicalNames.LayerAttnV(l)),
                AttnOutput = Get(CanonicalNames.LayerAttnOutput(l)),
                FfnGate = Get(CanonicalNames.LayerFfnGate(l)),
                FfnUp = Get(CanonicalNames.LayerFfnUp(l)),
                FfnDown = Get(CanonicalNames.LayerFfnDown(l)),
            };
        }

        return new GltbEoRaModelAdapters(reader.Metadata, layers, count);
    }

    public static void ApplyBatchResidualAdd(
        EoRaAdapter adapter,
        ReadOnlySpan<float> xBatch,
        Span<float> yBatch,
        int batchSize)
    {
        ArgumentNullException.ThrowIfNull(adapter);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(batchSize);
        if (xBatch.Length < checked(batchSize * adapter.Cols))
            throw new ArgumentException("Batched input span too small for EoRA adapter.", nameof(xBatch));
        if (yBatch.Length < checked(batchSize * adapter.Rows))
            throw new ArgumentException("Batched output span too small for EoRA adapter.", nameof(yBatch));

        for (int b = 0; b < batchSize; b++)
        {
            adapter.ApplyResidualAdd(
                xBatch.Slice(b * adapter.Cols, adapter.Cols),
                yBatch.Slice(b * adapter.Rows, adapter.Rows));
        }
    }
}

/// <summary>
/// Standalone CPU fused linear evaluator executing <c>y = W_ltb2 * x [+ W_salient * x] + B * (A * x)</c>
/// without materializing the dense residual matrix.
/// </summary>
public sealed class LittleBit2EoRaLinear
{
    private readonly LittleBit2Tensor _quantized;
    private readonly GltbSalientBlock? _salient;
    private readonly EoRaAdapter? _adapter;

    public int Rows => _quantized.Rows;
    public int Cols => _quantized.Cols;
    public EoRaAdapter? Adapter => _adapter;

    public LittleBit2EoRaLinear(
        LittleBit2Tensor quantized,
        EoRaAdapter? adapter = null,
        GltbSalientBlock? salient = null)
    {
        _quantized = quantized ?? throw new ArgumentNullException(nameof(quantized));
        _adapter = adapter;
        _salient = salient;
        if (adapter is not null && (adapter.Rows != quantized.Rows || adapter.Cols != quantized.Cols))
            throw new ArgumentException($"EoRA adapter shape ({adapter.Rows}x{adapter.Cols}) does not match LittleBit2 tensor ({quantized.Rows}x{quantized.Cols}).");
    }

    public void Forward(ReadOnlySpan<float> x, Span<float> yOut)
    {
        if (x.Length < Cols)
            throw new ArgumentException($"Input vector length ({x.Length}) smaller than Cols ({Cols}).", nameof(x));
        if (yOut.Length < Rows)
            throw new ArgumentException($"Output vector length ({yOut.Length}) smaller than Rows ({Rows}).", nameof(yOut));

        Span<float> y = yOut.Slice(0, Rows);
        LittleBit2Quantizer.MatVecMul(_quantized, x.Slice(0, Cols), y);

        if (_salient is not null)
        {
            int k = _salient.SalientCount;
            uint[] cols = _salient.ColIndices;
            if (_salient.WeightKind == GltbTensorKind.F16)
            {
                var halves = _salient.WeightsAsHalf();
                for (int r = 0; r < Rows; r++)
                {
                    int salOff = r * k;
                    float acc = 0.0f;
                    for (int s = 0; s < k; s++)
                        acc += (float)halves[salOff + s] * x[(int)cols[s]];
                    y[r] += acc;
                }
            }
            else
            {
                float[] salF32 = new float[checked(Rows * k)];
                GpuQuantBlocks.DequantizeQ8_0Aligned(_salient.WeightBytes, Rows, k, salF32);
                for (int r = 0; r < Rows; r++)
                {
                    int salOff = r * k;
                    float acc = 0.0f;
                    for (int s = 0; s < k; s++)
                        acc += salF32[salOff + s] * x[(int)cols[s]];
                    y[r] += acc;
                }
            }
        }

        _adapter?.ApplyResidualAdd(x.Slice(0, Cols), y);
    }
}

/// <summary>
/// Full-model CPU evaluator over a <c>.gltb</c> container with optional <c>.gltb.eora</c> sidecar
/// fused residual-add inference, enabling deterministic CPU parity &amp; logit-KL verification without GPU.
/// </summary>
public static class GltbEoRaCpuEvaluator
{
    public static float[] ComputeSequenceLogits(
        string gltbPath,
        ReadOnlySpan<int> tokenIds,
        string? eoraSidecarPath = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(gltbPath);
        if (tokenIds.IsEmpty)
            throw new ArgumentOutOfRangeException(nameof(tokenIds), "Token sequence cannot be empty.");

        using var reader = new GltbReader(gltbPath);
        var cfg = reader.Config;
        GltbEoRaModelAdapters? eora = !string.IsNullOrEmpty(eoraSidecarPath)
            ? GltbEoRaModelAdapters.Load(eoraSidecarPath, cfg.NumLayers)
            : null;

        int seqLen = tokenIds.Length;
        int hidden = cfg.HiddenSize;
        int qDim = cfg.NumAttentionHeads * cfg.HeadDim;
        int kvDim = cfg.NumKeyValueHeads * cfg.HeadDim;
        int inter = cfg.IntermediateSize;
        var (yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor) = GltbGpuRunner.ComputeYarnParameters(cfg);

        float[] emb = reader.ReadFloatTensor(CanonicalNames.TokenEmbd);
        float[] cur = new float[checked(seqLen * hidden)];
        for (int t = 0; t < seqLen; t++)
        {
            int tid = Math.Clamp(tokenIds[t], 0, cfg.VocabSize - 1);
            emb.AsSpan(tid * hidden, hidden).CopyTo(cur.AsSpan(t * hidden, hidden));
        }

        float[] xNorm = new float[checked(seqLen * hidden)];
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            var la = eora?.Layers[l];
            float[] attnNorm = reader.ReadFloatTensor(CanonicalNames.LayerAttnNorm(l));
            float[] ffnNorm = reader.ReadFloatTensor(CanonicalNames.LayerFfnNorm(l));
            float[]? qNorm = reader.HasTensor(CanonicalNames.LayerAttnQNorm(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnQNorm(l)) : null;
            float[]? kNorm = reader.HasTensor(CanonicalNames.LayerAttnKNorm(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnKNorm(l)) : null;
            float[]? qBias = reader.HasTensor(CanonicalNames.LayerAttnQBias(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnQBias(l)) : null;
            float[]? kBias = reader.HasTensor(CanonicalNames.LayerAttnKBias(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnKBias(l)) : null;
            float[]? vBias = reader.HasTensor(CanonicalNames.LayerAttnVBias(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnVBias(l)) : null;

            TransformerAutodiffBlock.RmsNormForward(cur, attnNorm, xNorm, seqLen, hidden, cfg.RmsNormEps);

            float[] q = EvalLinear(reader, CanonicalNames.LayerAttnQ(l), xNorm, seqLen, qDim, hidden, qBias, la?.AttnQ);
            float[] k = EvalLinear(reader, CanonicalNames.LayerAttnK(l), xNorm, seqLen, kvDim, hidden, kBias, la?.AttnK);
            float[] v = EvalLinear(reader, CanonicalNames.LayerAttnV(l), xNorm, seqLen, kvDim, hidden, vBias, la?.AttnV);

            if (qNorm is not null)
                TransformerAutodiffBlock.RmsNormHeadsForward(q, qNorm, q, seqLen, cfg.NumAttentionHeads, cfg.HeadDim, cfg.RmsNormEps);
            if (kNorm is not null)
                TransformerAutodiffBlock.RmsNormHeadsForward(k, kNorm, k, seqLen, cfg.NumKeyValueHeads, cfg.HeadDim, cfg.RmsNormEps);

            TransformerAutodiffBlock.ApplyRopeForward(
                q, k, seqLen, cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.HeadDim,
                cfg.RopeTheta, cfg.RopeFreqScale, cfg.RopeLayout, startPos: 0,
                yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor);

            float[] probs = new float[checked(cfg.NumAttentionHeads * seqLen * seqLen)];
            float[] attnOut = new float[checked(seqLen * qDim)];
            TransformerAutodiffBlock.CausalGqaAttentionForward(q, k, v, probs, attnOut, seqLen, cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.HeadDim);

            float[] oOut = EvalLinear(reader, CanonicalNames.LayerAttnOutput(l), attnOut, seqLen, hidden, qDim, null, la?.AttnOutput);
            float[] hMid = new float[cur.Length];
            for (int i = 0; i < cur.Length; i++)
                hMid[i] = cur[i] + oOut[i];

            TransformerAutodiffBlock.RmsNormForward(hMid, ffnNorm, xNorm, seqLen, hidden, cfg.RmsNormEps);
            float[] gate = EvalLinear(reader, CanonicalNames.LayerFfnGate(l), xNorm, seqLen, inter, hidden, null, la?.FfnGate);
            float[] up = EvalLinear(reader, CanonicalNames.LayerFfnUp(l), xNorm, seqLen, inter, hidden, null, la?.FfnUp);

            float[] swiglu = new float[checked(seqLen * inter)];
            TransformerAutodiffBlock.SwiGluForward(gate, up, swiglu, swiglu.Length);

            float[] down = EvalLinear(reader, CanonicalNames.LayerFfnDown(l), swiglu, seqLen, hidden, inter, null, la?.FfnDown);
            for (int i = 0; i < cur.Length; i++)
                cur[i] = hMid[i] + down[i];
        }

        float[] outNorm = reader.ReadFloatTensor(CanonicalNames.OutputNorm);
        TransformerAutodiffBlock.RmsNormForward(cur, outNorm, xNorm, seqLen, hidden, cfg.RmsNormEps);

        float[] lmHead = (!cfg.TiedEmbeddings && reader.HasTensor(CanonicalNames.Output))
            ? reader.ReadFloatTensor(CanonicalNames.Output)
            : emb;
        float[] logits = new float[checked(seqLen * cfg.VocabSize)];
        GemmCompute.Gemm(null, xNorm, lmHead, logits, seqLen, cfg.VocabSize, hidden, transA: false, transB: true, accumulate: false);
        return logits;
    }

    private static float[] EvalLinear(
        GltbReader reader,
        string name,
        float[] x,
        int seqLen,
        int rows,
        int cols,
        float[]? bias,
        EoRaAdapter? adapter)
    {
        float[] w = reader.ReadFloatTensor(name);
        float[] y = new float[checked(seqLen * rows)];
        GemmCompute.Gemm(null, x, w, y, seqLen, rows, cols, transA: false, transB: true, accumulate: false);
        if (bias is not null)
        {
            for (int t = 0; t < seqLen; t++)
            {
                int off = t * rows;
                for (int r = 0; r < rows; r++)
                    y[off + r] += bias[r];
            }
        }
        if (adapter is not null)
            GltbEoRaModelAdapters.ApplyBatchResidualAdd(adapter, x, y, seqLen);
        return y;
    }
}
