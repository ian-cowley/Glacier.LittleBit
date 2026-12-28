namespace Glacier.LittleBit.Training;

using System;
using System.Buffers;
using System.Collections.Generic;
using System.Numerics.Tensors;
using System.Threading.Tasks;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.Runtime;

/// <summary>
/// Full FP32-activation / LittleBit2-latent-weight transformer block supporting exact forward &amp; backward
/// across Llama, Qwen2 (QKV biases), and Qwen3 (QK-Norm), NeoX and Interleaved RoPE, Causal GQA, and SwiGLU.
/// </summary>
public sealed class TransformerAutodiffBlock
{
    public int LayerIndex { get; }
    public GltbModelConfig Config { get; }
    public float[] AttnNorm { get; }
    public float[] FfnNorm { get; }
    public float[]? QNorm { get; }
    public float[]? KNorm { get; }

    public LittleBit2LatentLinear ProjQ { get; }
    public LittleBit2LatentLinear ProjK { get; }
    public LittleBit2LatentLinear ProjV { get; }
    public LittleBit2LatentLinear ProjO { get; }
    public LittleBit2LatentLinear ProjGate { get; }
    public LittleBit2LatentLinear ProjUp { get; }
    public LittleBit2LatentLinear ProjDown { get; }

    // Saved activations for backward
    private int _savedSeqLen;
    private float[]? _savedX;
    private float[]? _savedXNorm1;
    private float[]? _savedQPreNorm;
    private float[]? _savedKPreNorm;
    private float[]? _savedQPostNorm;
    private float[]? _savedKPostNorm;
    private float[]? _savedQRope;
    private float[]? _savedKRope;
    private float[]? _savedV;
    private float[]? _savedAttnProbs;
    private float[]? _savedAttnOut;
    private float[]? _savedXMid;
    private float[]? _savedXNorm2;
    private float[]? _savedGate;
    private float[]? _savedUp;
    private float[]? _savedSwiglu;

    // Reusable scratch buffers to avoid per-step allocations
    private float[]? _scratchOOut;
    private float[]? _scratchDXMid;
    private float[]? _scratchDSwiglu;
    private float[]? _scratchDGate;
    private float[]? _scratchDUp;
    private float[]? _scratchDXNorm2;
    private float[]? _scratchDAttnOut;
    private float[]? _scratchDQRope;
    private float[]? _scratchDKRope;
    private float[]? _scratchDV;
    private float[]? _scratchDQ;
    private float[]? _scratchDK;
    private float[]? _scratchDXNorm1;

    public TransformerAutodiffBlock(
        int layerIndex,
        GltbModelConfig config,
        float[] attnNorm,
        float[] ffnNorm,
        float[]? qNorm,
        float[]? kNorm,
        LittleBit2LatentLinear projQ,
        LittleBit2LatentLinear projK,
        LittleBit2LatentLinear projV,
        LittleBit2LatentLinear projO,
        LittleBit2LatentLinear projGate,
        LittleBit2LatentLinear projUp,
        LittleBit2LatentLinear projDown)
    {
        LayerIndex = layerIndex;
        Config = config;
        AttnNorm = attnNorm;
        FfnNorm = ffnNorm;
        QNorm = qNorm;
        KNorm = kNorm;
        ProjQ = projQ;
        ProjK = projK;
        ProjV = projV;
        ProjO = projO;
        ProjGate = projGate;
        ProjUp = projUp;
        ProjDown = projDown;
    }

    public IEnumerable<LittleBit2LatentLinear> AllProjections
    {
        get
        {
            yield return ProjQ;
            yield return ProjK;
            yield return ProjV;
            yield return ProjO;
            yield return ProjGate;
            yield return ProjUp;
            yield return ProjDown;
        }
    }

    public void RegisterParameters(AdamWOptimizer optimizer, float latentWeightDecay)
    {
        foreach (var proj in AllProjections)
            proj.RegisterParameters(optimizer, latentWeightDecay);
    }

    public void ZeroGrad()
    {
        foreach (var proj in AllProjections)
            proj.ZeroGrad();
    }

    internal void BeginGpuStep(D3D12EncoderBackend qatEnc, bool allocateGradBuffers = true)
    {
        foreach (var proj in AllProjections)
            proj.BeginGpuStep(qatEnc, allocateGradBuffers);
    }

    internal void EndGpuStepAndAccumulateGrads(D3D12EncoderBackend qatEnc)
    {
        foreach (var proj in AllProjections)
            proj.EndGpuStepAndAccumulateGrads(qatEnc);
    }

    internal void EndGpuSession(D3D12EncoderBackend qatEnc)
    {
        foreach (var proj in AllProjections)
            proj.EndGpuSession(qatEnc);
    }

    public void Forward(
        ReadOnlySpan<float> x,
        int seqLen,
        Span<float> yOut,
        bool saveForBackward = true,
        ILittleBitBackend? backend = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(seqLen);
        int hidden = Config.HiddenSize;
        int qDim = Config.NumAttentionHeads * Config.HeadDim;
        int kvDim = Config.NumKeyValueHeads * Config.HeadDim;
        int inter = Config.IntermediateSize;

        int xLen = checked(seqLen * hidden);
        if (x.Length < xLen || yOut.Length < xLen)
            throw new ArgumentException("Input/output span smaller than seqLen * HiddenSize.");

        float[] xBuf = Ensure(ref _savedX, xLen);
        x.Slice(0, xLen).CopyTo(xBuf);
        _savedSeqLen = seqLen;

        float[] xNorm1 = Ensure(ref _savedXNorm1, xLen);
        RmsNormForward(xBuf, AttnNorm, xNorm1, seqLen, hidden, Config.RmsNormEps);

        float[] q = Ensure(ref _savedQPreNorm, seqLen * qDim);
        float[] k = Ensure(ref _savedKPreNorm, seqLen * kvDim);
        float[] v = Ensure(ref _savedV, seqLen * kvDim);

        ProjQ.Forward(xNorm1, seqLen, q, saveForBackward, backend);
        ProjK.Forward(xNorm1, seqLen, k, saveForBackward, backend);
        ProjV.Forward(xNorm1, seqLen, v, saveForBackward, backend);

        float[] qForRope = q;
        float[] kForRope = k;
        if (QNorm != null)
        {
            float[] qPost = Ensure(ref _savedQPostNorm, seqLen * qDim);
            RmsNormHeadsForward(q, QNorm, qPost, seqLen, Config.NumAttentionHeads, Config.HeadDim, Config.RmsNormEps);
            qForRope = qPost;
        }
        if (KNorm != null)
        {
            float[] kPost = Ensure(ref _savedKPostNorm, seqLen * kvDim);
            RmsNormHeadsForward(k, KNorm, kPost, seqLen, Config.NumKeyValueHeads, Config.HeadDim, Config.RmsNormEps);
            kForRope = kPost;
        }

        float[] qRope = Ensure(ref _savedQRope, seqLen * qDim);
        float[] kRope = Ensure(ref _savedKRope, seqLen * kvDim);
        qForRope.AsSpan().CopyTo(qRope);
        kForRope.AsSpan().CopyTo(kRope);

        var (yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor) = GltbGpuRunner.ComputeYarnParameters(Config);
        ApplyRopeForward(qRope, kRope, seqLen, Config.NumAttentionHeads, Config.NumKeyValueHeads, Config.HeadDim, Config.RopeTheta, Config.RopeFreqScale, Config.RopeLayout, startPos: 0, yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor);

        float[] attnProbs = Ensure(ref _savedAttnProbs, Config.NumAttentionHeads * seqLen * seqLen);
        float[] attnOut = Ensure(ref _savedAttnOut, seqLen * qDim);
        CausalGqaAttentionForward(qRope, kRope, v, attnProbs, attnOut, seqLen, Config.NumAttentionHeads, Config.NumKeyValueHeads, Config.HeadDim);

        float[] oOut = Ensure(ref _scratchOOut, xLen);
        ProjO.Forward(attnOut, seqLen, oOut, saveForBackward, backend);

        float[] xMid = Ensure(ref _savedXMid, xLen);
        TensorPrimitives.Add(xBuf.AsSpan(0, xLen), oOut.AsSpan(0, xLen), xMid.AsSpan(0, xLen));

        float[] xNorm2 = Ensure(ref _savedXNorm2, xLen);
        RmsNormForward(xMid, FfnNorm, xNorm2, seqLen, hidden, Config.RmsNormEps);

        float[] gate = Ensure(ref _savedGate, seqLen * inter);
        float[] up = Ensure(ref _savedUp, seqLen * inter);
        ProjGate.Forward(xNorm2, seqLen, gate, saveForBackward, backend);
        ProjUp.Forward(xNorm2, seqLen, up, saveForBackward, backend);

        float[] swiglu = Ensure(ref _savedSwiglu, seqLen * inter);
        SwiGluForward(gate, up, swiglu, seqLen * inter);

        ProjDown.Forward(swiglu, seqLen, yOut, saveForBackward, backend);
        TensorPrimitives.Add(yOut.Slice(0, xLen), xMid.AsSpan(0, xLen), yOut.Slice(0, xLen));
    }

    public void Backward(
        ReadOnlySpan<float> dY,
        Span<float> dXOut,
        ILittleBitBackend? backend = null)
    {
        int seqLen = _savedSeqLen;
        if (seqLen <= 0 || _savedX == null)
            throw new InvalidOperationException("Backward called before Forward(..., saveForBackward: true).");

        int hidden = Config.HiddenSize;
        int qDim = Config.NumAttentionHeads * Config.HeadDim;
        int kvDim = Config.NumKeyValueHeads * Config.HeadDim;
        int inter = Config.IntermediateSize;
        int xLen = checked(seqLen * hidden);

        // Residual around FFN: y = xMid + down(swiglu)
        float[] dXMid = Ensure(ref _scratchDXMid, xLen);
        dY.Slice(0, xLen).CopyTo(dXMid);

        float[] dSwiglu = Ensure(ref _scratchDSwiglu, seqLen * inter);
        ProjDown.Backward(dY, dSwiglu, accumulateDx: false, backend);

        float[] dGate = Ensure(ref _scratchDGate, seqLen * inter);
        float[] dUp = Ensure(ref _scratchDUp, seqLen * inter);
        SwiGluBackward(_savedGate!, _savedUp!, dSwiglu, dGate, dUp, seqLen * inter);

        float[] dXNorm2 = Ensure(ref _scratchDXNorm2, xLen);
        ProjGate.Backward(dGate, dXNorm2, accumulateDx: false, backend);
        ProjUp.Backward(dUp, dXNorm2, accumulateDx: true, backend);

        RmsNormBackward(_savedXMid!, FfnNorm, dXNorm2, dXMid, seqLen, hidden, Config.RmsNormEps, accumulateDx: true);

        // Residual around Attention: xMid = x + o(attnOut)
        dXMid.AsSpan().CopyTo(dXOut.Slice(0, xLen));

        float[] dAttnOut = Ensure(ref _scratchDAttnOut, seqLen * qDim);
        ProjO.Backward(dXMid, dAttnOut, accumulateDx: false, backend);

        float[] dQRope = Ensure(ref _scratchDQRope, seqLen * qDim);
        float[] dKRope = Ensure(ref _scratchDKRope, seqLen * kvDim);
        float[] dV = Ensure(ref _scratchDV, seqLen * kvDim);
        CausalGqaAttentionBackward(_savedQRope!, _savedKRope!, _savedV!, _savedAttnProbs!, dAttnOut, dQRope, dKRope, dV, seqLen, Config.NumAttentionHeads, Config.NumKeyValueHeads, Config.HeadDim);

        var (yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor) = GltbGpuRunner.ComputeYarnParameters(Config);
        ApplyRopeBackward(dQRope, dKRope, seqLen, Config.NumAttentionHeads, Config.NumKeyValueHeads, Config.HeadDim, Config.RopeTheta, Config.RopeFreqScale, Config.RopeLayout, startPos: 0, yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor);

        float[] dQ = dQRope;
        float[] dK = dKRope;
        if (QNorm != null)
        {
            dQ = Ensure(ref _scratchDQ, seqLen * qDim);
            RmsNormHeadsBackward(_savedQPreNorm!, QNorm, dQRope, dQ, seqLen, Config.NumAttentionHeads, Config.HeadDim, Config.RmsNormEps);
        }
        if (KNorm != null)
        {
            dK = Ensure(ref _scratchDK, seqLen * kvDim);
            RmsNormHeadsBackward(_savedKPreNorm!, KNorm, dKRope, dK, seqLen, Config.NumKeyValueHeads, Config.HeadDim, Config.RmsNormEps);
        }

        float[] dXNorm1 = Ensure(ref _scratchDXNorm1, xLen);
        ProjQ.Backward(dQ, dXNorm1, accumulateDx: false, backend);
        ProjK.Backward(dK, dXNorm1, accumulateDx: true, backend);
        ProjV.Backward(dV, dXNorm1, accumulateDx: true, backend);

        RmsNormBackward(_savedX, AttnNorm, dXNorm1, dXOut, seqLen, hidden, Config.RmsNormEps, accumulateDx: true);
    }

    public static void RmsNormForward(ReadOnlySpan<float> x, ReadOnlySpan<float> weight, Span<float> dst, int rows, int dim, float eps)
    {
        for (int t = 0; t < rows; t++)
        {
            int off = t * dim;
            double sumSq = 0.0;
            for (int j = 0; j < dim; j++)
            {
                double v = x[off + j];
                sumSq += v * v;
            }
            float invRms = (float)(1.0 / Math.Sqrt(sumSq / dim + eps));
            for (int j = 0; j < dim; j++)
                dst[off + j] = x[off + j] * invRms * weight[j];
        }
    }

    public static void RmsNormBackward(ReadOnlySpan<float> x, ReadOnlySpan<float> weight, ReadOnlySpan<float> dY, Span<float> dX, int rows, int dim, float eps, bool accumulateDx = false)
    {
        if (!accumulateDx) dX.Slice(0, rows * dim).Clear();

        for (int t = 0; t < rows; t++)
        {
            int off = t * dim;
            double sumSq = 0.0;
            double sumUX = 0.0;
            for (int j = 0; j < dim; j++)
            {
                double xv = x[off + j];
                sumSq += xv * xv;
                sumUX += (double)dY[off + j] * weight[j] * xv;
            }

            double invVar = 1.0 / (sumSq / dim + eps);
            double r = Math.Sqrt(invVar);
            double c = (invVar / dim) * sumUX;

            for (int j = 0; j < dim; j++)
            {
                double u = (double)dY[off + j] * weight[j];
                dX[off + j] += (float)(r * (u - c * x[off + j]));
            }
        }
    }

    public static void RmsNormHeadsForward(ReadOnlySpan<float> x, ReadOnlySpan<float> weight, Span<float> dst, int seqLen, int nHeads, int headDim, float eps)
    {
        int totalHeads = seqLen * nHeads;
        for (int h = 0; h < totalHeads; h++)
        {
            int off = h * headDim;
            double sumSq = 0.0;
            for (int d = 0; d < headDim; d++)
            {
                double v = x[off + d];
                sumSq += v * v;
            }
            float invRms = (float)(1.0 / Math.Sqrt(sumSq / headDim + eps));
            for (int d = 0; d < headDim; d++)
                dst[off + d] = x[off + d] * invRms * weight[d];
        }
    }

    public static void RmsNormHeadsBackward(ReadOnlySpan<float> x, ReadOnlySpan<float> weight, ReadOnlySpan<float> dY, Span<float> dX, int seqLen, int nHeads, int headDim, float eps)
    {
        int totalHeads = seqLen * nHeads;
        for (int h = 0; h < totalHeads; h++)
        {
            int off = h * headDim;
            double sumSq = 0.0;
            double sumUX = 0.0;
            for (int d = 0; d < headDim; d++)
            {
                double xv = x[off + d];
                sumSq += xv * xv;
                sumUX += (double)dY[off + d] * weight[d] * xv;
            }

            double invVar = 1.0 / (sumSq / headDim + eps);
            double r = Math.Sqrt(invVar);
            double c = (invVar / headDim) * sumUX;
            for (int d = 0; d < headDim; d++)
            {
                double u = (double)dY[off + d] * weight[d];
                dX[off + d] = (float)(r * (u - c * x[off + d]));
            }
        }
    }

    public static void ApplyRopeForward(
        Span<float> q,
        Span<float> k,
        int seqLen,
        int nHeadsQ,
        int nHeadsKv,
        int headDim,
        float ropeTheta,
        float freqScale,
        GltbRopeLayout layout,
        int startPos = 0) =>
        ApplyRopeForward(q, k, seqLen, nHeadsQ, nHeadsKv, headDim, ropeTheta, freqScale, layout, startPos, 0.0f, 1.0f, 1.0f, 1.0f);

    public static void ApplyRopeForward(
        Span<float> q,
        Span<float> k,
        int seqLen,
        int nHeadsQ,
        int nHeadsKv,
        int headDim,
        float ropeTheta,
        float freqScale,
        GltbRopeLayout layout,
        int startPos,
        float yarnLow,
        float yarnHigh,
        float yarnInvFactor,
        float yarnAttnFactor)
    {
        int half = headDim / 2;
        int qDim = nHeadsQ * headDim;
        int kvDim = nHeadsKv * headDim;

        for (int t = 0; t < seqLen; t++)
        {
            int pos = startPos + t;
            for (int i = 0; i < half; i++)
            {
                float freq = (1.0f / MathF.Pow(ropeTheta, (2.0f * i) / headDim)) * freqScale;
                if (yarnInvFactor < 0.999999f)
                {
                    float denom = MathF.Max(yarnHigh - yarnLow, 1e-4f);
                    float ramp = Math.Clamp((i - yarnLow) / denom, 0.0f, 1.0f);
                    freq *= (1.0f - ramp) + ramp * yarnInvFactor;
                }
                float theta = pos * freq;
                float cos = MathF.Cos(theta) * yarnAttnFactor;
                float sin = MathF.Sin(theta) * yarnAttnFactor;

                int i0 = layout == GltbRopeLayout.NeoX ? i : (2 * i);
                int i1 = layout == GltbRopeLayout.NeoX ? (i + half) : (2 * i + 1);

                for (int h = 0; h < nHeadsQ; h++)
                {
                    int off = t * qDim + h * headDim;
                    float x0 = q[off + i0];
                    float x1 = q[off + i1];
                    q[off + i0] = x0 * cos - x1 * sin;
                    q[off + i1] = x0 * sin + x1 * cos;
                }

                for (int h = 0; h < nHeadsKv; h++)
                {
                    int off = t * kvDim + h * headDim;
                    float x0 = k[off + i0];
                    float x1 = k[off + i1];
                    k[off + i0] = x0 * cos - x1 * sin;
                    k[off + i1] = x0 * sin + x1 * cos;
                }
            }
        }
    }

    public static void ApplyRopeBackward(
        Span<float> dQ,
        Span<float> dK,
        int seqLen,
        int nHeadsQ,
        int nHeadsKv,
        int headDim,
        float ropeTheta,
        float freqScale,
        GltbRopeLayout layout,
        int startPos = 0) =>
        ApplyRopeBackward(dQ, dK, seqLen, nHeadsQ, nHeadsKv, headDim, ropeTheta, freqScale, layout, startPos, 0.0f, 1.0f, 1.0f, 1.0f);

    public static void ApplyRopeBackward(
        Span<float> dQ,
        Span<float> dK,
        int seqLen,
        int nHeadsQ,
        int nHeadsKv,
        int headDim,
        float ropeTheta,
        float freqScale,
        GltbRopeLayout layout,
        int startPos,
        float yarnLow,
        float yarnHigh,
        float yarnInvFactor,
        float yarnAttnFactor)
    {
        int half = headDim / 2;
        int qDim = nHeadsQ * headDim;
        int kvDim = nHeadsKv * headDim;

        for (int t = 0; t < seqLen; t++)
        {
            int pos = startPos + t;
            for (int i = 0; i < half; i++)
            {
                float freq = (1.0f / MathF.Pow(ropeTheta, (2.0f * i) / headDim)) * freqScale;
                if (yarnInvFactor < 0.999999f)
                {
                    float denom = MathF.Max(yarnHigh - yarnLow, 1e-4f);
                    float ramp = Math.Clamp((i - yarnLow) / denom, 0.0f, 1.0f);
                    freq *= (1.0f - ramp) + ramp * yarnInvFactor;
                }
                float theta = pos * freq;
                float cos = MathF.Cos(theta) * yarnAttnFactor;
                float sin = MathF.Sin(theta) * yarnAttnFactor;

                int i0 = layout == GltbRopeLayout.NeoX ? i : (2 * i);
                int i1 = layout == GltbRopeLayout.NeoX ? (i + half) : (2 * i + 1);

                for (int h = 0; h < nHeadsQ; h++)
                {
                    int off = t * qDim + h * headDim;
                    float g0 = dQ[off + i0];
                    float g1 = dQ[off + i1];
                    dQ[off + i0] = g0 * cos + g1 * sin;
                    dQ[off + i1] = -g0 * sin + g1 * cos;
                }

                for (int h = 0; h < nHeadsKv; h++)
                {
                    int off = t * kvDim + h * headDim;
                    float g0 = dK[off + i0];
                    float g1 = dK[off + i1];
                    dK[off + i0] = g0 * cos + g1 * sin;
                    dK[off + i1] = -g0 * sin + g1 * cos;
                }
            }
        }
    }

    public static unsafe void CausalGqaAttentionForward(
        ReadOnlySpan<float> q,
        ReadOnlySpan<float> k,
        ReadOnlySpan<float> v,
        Span<float> probsOut,
        Span<float> attnOut,
        int seqLen,
        int nHeadsQ,
        int nHeadsKv,
        int headDim)
    {
        int qDim = nHeadsQ * headDim;
        int kvDim = nHeadsKv * headDim;
        int kvGroup = Math.Max(1, nHeadsQ / nHeadsKv);
        float scale = 1.0f / MathF.Sqrt(headDim);

        attnOut.Slice(0, seqLen * qDim).Clear();
        probsOut.Slice(0, nHeadsQ * seqLen * seqLen).Clear();

        if (nHeadsQ > 1 && seqLen >= 4)
        {
            fixed (float* pQ = q, pK = k, pV = v, pProbs = probsOut, pOut = attnOut)
            {
                nint qAddr = (nint)pQ, kAddr = (nint)pK, vAddr = (nint)pV;
                nint probsAddr = (nint)pProbs, outAddr = (nint)pOut;

                Parallel.For(
                    0,
                    nHeadsQ,
                    () => ArrayPool<double>.Shared.Rent(seqLen),
                    (h, _, scores) =>
                    {
                        float* qp = (float*)qAddr, kp = (float*)kAddr, vp = (float*)vAddr;
                        float* pp = (float*)probsAddr, op = (float*)outAddr;
                        int hKv = h / kvGroup;
                        int probHeadOff = h * seqLen * seqLen;

                        for (int t = 0; t < seqLen; t++)
                        {
                            ReadOnlySpan<float> qHead = new(qp + t * qDim + h * headDim, headDim);
                            int probRowOff = probHeadOff + t * seqLen;

                            double maxScore = double.NegativeInfinity;
                            for (int ks = 0; ks <= t; ks++)
                            {
                                ReadOnlySpan<float> kHead = new(kp + ks * kvDim + hKv * headDim, headDim);
                                double sc = (double)TensorPrimitives.Dot(qHead, kHead) * scale;
                                scores[ks] = sc;
                                if (sc > maxScore) maxScore = sc;
                            }

                            double sumExp = 0.0;
                            for (int ks = 0; ks <= t; ks++)
                            {
                                double e = Math.Exp(scores[ks] - maxScore);
                                scores[ks] = e;
                                sumExp += e;
                            }

                            double invSum = 1.0 / sumExp;
                            Span<float> oHead = new(op + t * qDim + h * headDim, headDim);
                            for (int ks = 0; ks <= t; ks++)
                            {
                                float p = (float)(scores[ks] * invSum);
                                pp[probRowOff + ks] = p;
                                ReadOnlySpan<float> vHead = new(vp + ks * kvDim + hKv * headDim, headDim);
                                TensorPrimitives.MultiplyAdd(vHead, p, oHead, oHead);
                            }
                        }
                        return scores;
                    },
                    scores => ArrayPool<double>.Shared.Return(scores));
            }
            return;
        }

        double[] scoresSeq = ArrayPool<double>.Shared.Rent(seqLen);
        try
        {
            for (int h = 0; h < nHeadsQ; h++)
            {
                int hKv = h / kvGroup;
                int probHeadOff = h * seqLen * seqLen;

                for (int t = 0; t < seqLen; t++)
                {
                    ReadOnlySpan<float> qHead = q.Slice(t * qDim + h * headDim, headDim);
                    int probRowOff = probHeadOff + t * seqLen;

                    double maxScore = double.NegativeInfinity;
                    for (int ks = 0; ks <= t; ks++)
                    {
                        ReadOnlySpan<float> kHead = k.Slice(ks * kvDim + hKv * headDim, headDim);
                        double sc = (double)TensorPrimitives.Dot(qHead, kHead) * scale;
                        scoresSeq[ks] = sc;
                        if (sc > maxScore) maxScore = sc;
                    }

                    double sumExp = 0.0;
                    for (int ks = 0; ks <= t; ks++)
                    {
                        double e = Math.Exp(scoresSeq[ks] - maxScore);
                        scoresSeq[ks] = e;
                        sumExp += e;
                    }

                    double invSum = 1.0 / sumExp;
                    Span<float> oHead = attnOut.Slice(t * qDim + h * headDim, headDim);
                    for (int ks = 0; ks <= t; ks++)
                    {
                        float p = (float)(scoresSeq[ks] * invSum);
                        probsOut[probRowOff + ks] = p;
                        TensorPrimitives.MultiplyAdd(v.Slice(ks * kvDim + hKv * headDim, headDim), p, oHead, oHead);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(scoresSeq);
        }
    }

    public static unsafe void CausalGqaAttentionBackward(
        ReadOnlySpan<float> q,
        ReadOnlySpan<float> k,
        ReadOnlySpan<float> v,
        ReadOnlySpan<float> probs,
        ReadOnlySpan<float> dAttnOut,
        Span<float> dQ,
        Span<float> dK,
        Span<float> dV,
        int seqLen,
        int nHeadsQ,
        int nHeadsKv,
        int headDim)
    {
        int qDim = nHeadsQ * headDim;
        int kvDim = nHeadsKv * headDim;
        int kvGroup = Math.Max(1, nHeadsQ / nHeadsKv);
        float scale = 1.0f / MathF.Sqrt(headDim);

        dQ.Slice(0, seqLen * qDim).Clear();
        dK.Slice(0, seqLen * kvDim).Clear();
        dV.Slice(0, seqLen * kvDim).Clear();

        if (nHeadsKv > 1 && seqLen >= 4)
        {
            fixed (float* pQ = q, pK = k, pV = v, pProbs = probs, pDOut = dAttnOut, pDQ = dQ, pDK = dK, pDV = dV)
            {
                nint qAddr = (nint)pQ, kAddr = (nint)pK, vAddr = (nint)pV, probsAddr = (nint)pProbs;
                nint dOutAddr = (nint)pDOut, dqAddr = (nint)pDQ, dkAddr = (nint)pDK, dvAddr = (nint)pDV;

                Parallel.For(
                    0,
                    nHeadsKv,
                    () => ArrayPool<double>.Shared.Rent(seqLen),
                    (hKv, _, dP) =>
                    {
                        float* qp = (float*)qAddr, kp = (float*)kAddr, vp = (float*)vAddr, pp = (float*)probsAddr;
                        float* dop = (float*)dOutAddr, dqp = (float*)dqAddr, dkp = (float*)dkAddr, dvp = (float*)dvAddr;

                        int hStart = hKv * kvGroup;
                        int hEnd = Math.Min(nHeadsQ, hStart + kvGroup);

                        for (int h = hStart; h < hEnd; h++)
                        {
                            int probHeadOff = h * seqLen * seqLen;
                            for (int t = 0; t < seqLen; t++)
                            {
                                ReadOnlySpan<float> qHead = new(qp + t * qDim + h * headDim, headDim);
                                ReadOnlySpan<float> doHead = new(dop + t * qDim + h * headDim, headDim);
                                Span<float> dqHead = new(dqp + t * qDim + h * headDim, headDim);
                                int probRowOff = probHeadOff + t * seqLen;

                                double sumPDp = 0.0;
                                for (int ks = 0; ks <= t; ks++)
                                {
                                    float p = pp[probRowOff + ks];
                                    int kvOff = ks * kvDim + hKv * headDim;
                                    ReadOnlySpan<float> vHead = new(vp + kvOff, headDim);
                                    Span<float> dvHead = new(dvp + kvOff, headDim);
                                    TensorPrimitives.MultiplyAdd(doHead, p, dvHead, dvHead);
                                    double dp = TensorPrimitives.Dot(doHead, vHead);
                                    dP[ks] = dp;
                                    sumPDp += p * dp;
                                }

                                for (int ks = 0; ks <= t; ks++)
                                {
                                    float p = pp[probRowOff + ks];
                                    float dS = (float)(p * (dP[ks] - sumPDp) * scale);
                                    int kvOff = ks * kvDim + hKv * headDim;
                                    ReadOnlySpan<float> kHead = new(kp + kvOff, headDim);
                                    Span<float> dkHead = new(dkp + kvOff, headDim);
                                    TensorPrimitives.MultiplyAdd(kHead, dS, dqHead, dqHead);
                                    TensorPrimitives.MultiplyAdd(qHead, dS, dkHead, dkHead);
                                }
                            }
                        }
                        return dP;
                    },
                    dP => ArrayPool<double>.Shared.Return(dP));
            }
            return;
        }

        double[] dPSeq = ArrayPool<double>.Shared.Rent(seqLen);
        try
        {
            for (int h = 0; h < nHeadsQ; h++)
            {
                int hKv = h / kvGroup;
                int probHeadOff = h * seqLen * seqLen;

                for (int t = 0; t < seqLen; t++)
                {
                    ReadOnlySpan<float> qHead = q.Slice(t * qDim + h * headDim, headDim);
                    ReadOnlySpan<float> doHead = dAttnOut.Slice(t * qDim + h * headDim, headDim);
                    Span<float> dqHead = dQ.Slice(t * qDim + h * headDim, headDim);
                    int probRowOff = probHeadOff + t * seqLen;

                    double sumPDp = 0.0;
                    for (int ks = 0; ks <= t; ks++)
                    {
                        float p = probs[probRowOff + ks];
                        int kvOff = ks * kvDim + hKv * headDim;
                        ReadOnlySpan<float> vHead = v.Slice(kvOff, headDim);
                        Span<float> dvHead = dV.Slice(kvOff, headDim);
                        TensorPrimitives.MultiplyAdd(doHead, p, dvHead, dvHead);
                        double dp = TensorPrimitives.Dot(doHead, vHead);
                        dPSeq[ks] = dp;
                        sumPDp += p * dp;
                    }

                    for (int ks = 0; ks <= t; ks++)
                    {
                        float p = probs[probRowOff + ks];
                        float dS = (float)(p * (dPSeq[ks] - sumPDp) * scale);
                        int kvOff = ks * kvDim + hKv * headDim;
                        ReadOnlySpan<float> kHead = k.Slice(kvOff, headDim);
                        Span<float> dkHead = dK.Slice(kvOff, headDim);
                        TensorPrimitives.MultiplyAdd(kHead, dS, dqHead, dqHead);
                        TensorPrimitives.MultiplyAdd(qHead, dS, dkHead, dkHead);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(dPSeq);
        }
    }

    public static void SwiGluForward(ReadOnlySpan<float> gate, ReadOnlySpan<float> up, Span<float> dst, int count)
    {
        for (int i = 0; i < count; i++)
        {
            float g = gate[i];
            float sig = 1.0f / (1.0f + MathF.Exp(-g));
            dst[i] = (g * sig) * up[i];
        }
    }

    public static void SwiGluBackward(
        ReadOnlySpan<float> gate,
        ReadOnlySpan<float> up,
        ReadOnlySpan<float> dOut,
        Span<float> dGate,
        Span<float> dUp,
        int count)
    {
        for (int i = 0; i < count; i++)
        {
            float g = gate[i];
            float u = up[i];
            float dy = dOut[i];
            float sig = 1.0f / (1.0f + MathF.Exp(-g));
            float silu = g * sig;
            dUp[i] = dy * silu;
            dGate[i] = dy * u * sig * (1.0f + g * (1.0f - sig));
        }
    }

    private static float[] Ensure(ref float[]? buf, int len)
    {
        if (buf == null || buf.Length != len)
            buf = new float[len];
        return buf;
    }
}
