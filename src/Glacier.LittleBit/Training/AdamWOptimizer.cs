namespace Glacier.LittleBit.Training;

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Numerics;
using System.Numerics.Tensors;
using System.Threading.Tasks;

/// <summary>
/// Decoupled AdamW optimizer with linear warmup, cosine LR decay, and global gradient-norm clipping.
/// </summary>
public sealed class AdamWOptimizer
{
    private sealed class ParamState
    {
        public required float[] Params { get; init; }
        public required float[] Grads { get; init; }
        public required float[] M { get; init; }
        public required float[] V { get; init; }
        public required float WeightDecay { get; init; }
        public required bool IsScale { get; init; }
    }

    private readonly List<ParamState> _states = [];
    public int StepCount { get; private set; }

    public void Register(float[] parameters, float[] gradients, float weightDecay, bool isScale)
    {
        ArgumentNullException.ThrowIfNull(parameters);
        ArgumentNullException.ThrowIfNull(gradients);
        if (parameters.Length != gradients.Length)
            throw new ArgumentException($"Parameters length ({parameters.Length}) != gradients length ({gradients.Length}).");

        _states.Add(new ParamState
        {
            Params = parameters,
            Grads = gradients,
            M = new float[parameters.Length],
            V = new float[parameters.Length],
            WeightDecay = weightDecay,
            IsScale = isScale
        });
    }

    public void ZeroGrad()
    {
        for (int s = 0; s < _states.Count; s++)
            Array.Clear(_states[s].Grads);
    }

    public float ComputeGlobalGradNorm()
    {
        int count = _states.Count;
        if (count == 0) return 0.0f;
        if (count == 1)
            return (float)Math.Sqrt(SumSquaresState(_states[0].Grads));

        double[] partials = new double[count];
        Parallel.For(0, count, s =>
        {
            partials[s] = SumSquaresState(_states[s].Grads);
        });

        double sumSq = 0.0;
        for (int s = 0; s < count; s++)
            sumSq += partials[s];
        return (float)Math.Sqrt(sumSq);
    }

    private static double SumSquaresState(float[] g)
    {
        float part = TensorPrimitives.SumOfSquares(g);
        if (float.IsFinite(part) && part < 1e30f)
            return part;

        double sumSq = 0.0;
        for (int i = 0; i < g.Length; i++)
            sumSq += (double)g[i] * g[i];
        return sumSq;
    }

    public float ClipGradNorm(float maxGradNorm)
    {
        float norm = ComputeGlobalGradNorm();
        if (maxGradNorm > 0.0f && norm > maxGradNorm && float.IsFinite(norm))
        {
            float scale = maxGradNorm / (norm + 1e-6f);
            if (_states.Count > 1)
            {
                Parallel.For(0, _states.Count, s =>
                {
                    float[] g = _states[s].Grads;
                    TensorPrimitives.Multiply(g, scale, g);
                });
            }
            else if (_states.Count == 1)
            {
                float[] g = _states[0].Grads;
                TensorPrimitives.Multiply(g, scale, g);
            }
        }
        return norm;
    }

    public static float ComputeLrMultiplier(int stepIndex, int totalSteps, int warmupSteps, float minLrRatio)
    {
        int clampedTotal = Math.Max(1, totalSteps);
        int clampedWarmup = Math.Clamp(warmupSteps, 0, clampedTotal);

        if (clampedWarmup > 0 && stepIndex < clampedWarmup)
            return (stepIndex + 1.0f) / clampedWarmup;

        int decaySteps = Math.Max(1, clampedTotal - clampedWarmup);
        float progress = Math.Clamp((float)(stepIndex - clampedWarmup) / decaySteps, 0.0f, 1.0f);
        float cosine = 0.5f * (1.0f + MathF.Cos(MathF.PI * progress));
        return minLrRatio + (1.0f - minLrRatio) * cosine;
    }

    public void Step(int stepIndex, int totalSteps, QatDistillationOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);

        if (options.MaxGradNorm > 0.0f)
            ClipGradNorm(options.MaxGradNorm);

        StepCount++;
        float lrMult = ComputeLrMultiplier(stepIndex, totalSteps, options.WarmupSteps, options.MinLrRatio);

        float beta1 = options.AdamBeta1;
        float beta2 = options.AdamBeta2;
        float eps = options.AdamEps;
        float oneMinusB1 = 1.0f - beta1;
        float oneMinusB2 = 1.0f - beta2;
        float invBc1 = 1.0f / (1.0f - MathF.Pow(beta1, StepCount));
        float invBc2 = 1.0f / (1.0f - MathF.Pow(beta2, StepCount));

        for (int s = 0; s < _states.Count; s++)
        {
            var st = _states[s];
            float baseLr = st.IsScale ? options.ScaleLearningRate : options.LatentLearningRate;
            float lr = baseLr * lrMult;
            float wd = st.WeightDecay;

            float[] p = st.Params;
            float[] g = st.Grads;
            float[] m = st.M;
            float[] v = st.V;

            if (p.Length >= 32_768)
            {
                UpdateRangeParallel(p, g, m, v, beta1, oneMinusB1, beta2, oneMinusB2, invBc1, invBc2, eps, lr, wd);
            }
            else
            {
                UpdateRange(p, g, m, v, 0, p.Length, beta1, oneMinusB1, beta2, oneMinusB2, invBc1, invBc2, eps, lr, wd);
            }
        }
    }

    private static unsafe void UpdateRangeParallel(
        float[] p, float[] g, float[] m, float[] v,
        float beta1, float oneMinusB1, float beta2, float oneMinusB2,
        float invBc1, float invBc2, float eps, float lr, float wd)
    {
        Parallel.ForEach(Partitioner.Create(0, p.Length), range =>
        {
            UpdateRange(p, g, m, v, range.Item1, range.Item2, beta1, oneMinusB1, beta2, oneMinusB2, invBc1, invBc2, eps, lr, wd);
        });
    }

    private static unsafe void UpdateRange(
        float[] p, float[] g, float[] m, float[] v,
        int start, int end,
        float beta1, float oneMinusB1, float beta2, float oneMinusB2,
        float invBc1, float invBc2, float eps, float lr, float wd)
    {
        int i = start;
        if (Vector.IsHardwareAccelerated && (end - start) >= Vector<float>.Count)
        {
            var vB1 = new Vector<float>(beta1);
            var v1mB1 = new Vector<float>(oneMinusB1);
            var vB2 = new Vector<float>(beta2);
            var v1mB2 = new Vector<float>(oneMinusB2);
            var vInvBc1 = new Vector<float>(invBc1);
            var vInvBc2 = new Vector<float>(invBc2);
            var vEps = new Vector<float>(eps);
            var vLr = new Vector<float>(lr);
            var vLrWd = new Vector<float>(lr * wd);
            var vInf = new Vector<float>(float.PositiveInfinity);
            bool hasWd = wd > 0.0f;

            fixed (float* pp = p, pg = g, pm = m, pv = v)
            {
                int vecSize = Vector<float>.Count;
                int limit = end - vecSize;
                for (; i <= limit; i += vecSize)
                {
                    var grad = Vector.Load(pg + i);
                    var finiteMask = Vector.LessThan(Vector.Abs(grad), vInf);

                    var mOld = Vector.Load(pm + i);
                    var vOld = Vector.Load(pv + i);
                    var pOld = Vector.Load(pp + i);

                    var mi = vB1 * mOld + v1mB1 * grad;
                    var vi = vB2 * vOld + v1mB2 * grad * grad;
                    var mHat = mi * vInvBc1;
                    var vHat = vi * vInvBc2;
                    var upd = mHat / (Vector.SquareRoot(vHat) + vEps);

                    var pNew = hasWd ? pOld - vLrWd * pOld : pOld;
                    pNew -= vLr * upd;

                    Vector.Store(Vector.ConditionalSelect(finiteMask, mi, mOld), pm + i);
                    Vector.Store(Vector.ConditionalSelect(finiteMask, vi, vOld), pv + i);
                    Vector.Store(Vector.ConditionalSelect(finiteMask, pNew, pOld), pp + i);
                }
            }
        }

        for (; i < end; i++)
        {
            float grad = g[i];
            if (!float.IsFinite(grad)) continue;

            float mi = beta1 * m[i] + oneMinusB1 * grad;
            float vi = beta2 * v[i] + oneMinusB2 * grad * grad;
            m[i] = mi;
            v[i] = vi;

            float mHat = mi * invBc1;
            float vHat = vi * invBc2;
            float upd = mHat / (MathF.Sqrt(vHat) + eps);

            float pv = p[i];
            if (wd > 0.0f)
                pv -= lr * wd * pv;
            pv -= lr * upd;
            p[i] = pv;
        }
    }
}
