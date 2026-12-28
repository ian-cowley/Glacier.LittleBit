namespace Glacier.LittleBit.Encoder;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.IO;
using Glacier.LittleBit.Runtime;
using Glacier.LittleBit.Training;
using Glacier.Quant.Calibration;
using Glacier.Quant.Kernels;

/// <summary>
/// Per-tensor summary of zero-backprop EoRA-Eig calibration over a <c>&lt;1 bpw</c> LittleBit-2 weight matrix.
/// </summary>
public sealed record EoRaTensorSummary(
    string TensorName,
    int Rows,
    int Cols,
    int Rank,
    double BaselineOutputMse,
    double CompensatedOutputMse,
    double OutputMseReductionPercent,
    double ExtraBitsPerWeight,
    long StorageBytes);

/// <summary>
/// Full-model EoRA-Eig calibration summary written alongside a <c>.gltb.eora</c> sidecar.
/// </summary>
public sealed record EoRaModelCalibrationSummary(
    string SidecarPath,
    int TotalAdapters,
    int CalibrationTokenCount,
    double MeanOutputMseReductionPercent,
    double MinOutputMseReductionPercent,
    double MaxOutputMseReductionPercent,
    long TotalExtraBytes,
    double AverageExtraBpw,
    double ElapsedMs,
    IReadOnlyList<EoRaTensorSummary> Tensors);

/// <summary>
/// Zero-backprop EoRA-Eig (arXiv:2410.21271) quality recovery calibrator for <c>&lt;1 bpw</c> LittleBit-2 models.
/// Wraps <see cref="EoRaCalibrator"/> from <c>Glacier.Quant</c> to project quantization residual
/// <c>W - W_hat</c> onto the top-<c>r</c> eigenvectors of real teacher input-activation covariance
/// <c>C = (1 / T) X^T X + lambda * I</c>, producing compact FP16 <c>.gltb.eora</c> sidecars without QAT.
/// </summary>
public static class EoRaModelCalibrator
{
    /// <summary>
    /// Calibrates a single FP16 EoRA-Eig adapter compensating <c>originalWeights - dequant(quantized [+ salient])</c>.
    /// </summary>
    public static EoRaAdapter CalibrateMatrix(
        ReadOnlySpan<float> originalWeights,
        LittleBit2Tensor quantized,
        GltbSalientBlock? salient,
        CalibrationDataset dataset,
        int rank,
        float damping = 1e-5f,
        bool useParallel = true,
        int seed = 42)
    {
        ArgumentNullException.ThrowIfNull(quantized);
        ArgumentNullException.ThrowIfNull(dataset);

        int rows = quantized.Rows;
        int cols = quantized.Cols;
        int effectiveRank = Math.Min(rank, Math.Min(rows, cols));
        float[] wHat = new float[checked(rows * cols)];
        LittleBit2Quantizer.Dequantize(quantized, wHat);

        if (salient is not null)
            AddSalientInto(wHat, rows, cols, salient);

        return EoRaCalibrator.Calibrate(
            originalWeights,
            wHat,
            rows,
            cols,
            dataset,
            effectiveRank,
            damping,
            useParallel,
            seed);
    }

    /// <summary>
    /// Streams teacher activations layer-by-layer from <paramref name="source"/> over
    /// <paramref name="calibrationSequences"/>, calibrates closed-form FP16 EoRA-Eig adapters against the
    /// <c>&lt;1 bpw</c> quantized matrices inside <paramref name="gltbPath"/>, and writes
    /// <paramref name="outputSidecarPath"/> (<c>.gltb.eora</c>) with zero backpropagation.
    /// </summary>
    public static EoRaModelCalibrationSummary CalibrateFromSourceAndGltb(
        IModelSource source,
        string gltbPath,
        string outputSidecarPath,
        IReadOnlyList<int[]> calibrationSequences,
        int rank,
        float damping = 1e-5f,
        bool useParallel = true,
        int seed = 42,
        Action<EoRaTensorSummary>? onAdapterCalibrated = null)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentException.ThrowIfNullOrEmpty(gltbPath);
        ArgumentException.ThrowIfNullOrEmpty(outputSidecarPath);
        ArgumentNullException.ThrowIfNull(calibrationSequences);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rank);
        if (!float.IsFinite(damping) || damping < 0.0f)
            throw new ArgumentOutOfRangeException(nameof(damping), damping, "Damping must be finite and >= 0.");
        if (calibrationSequences.Count == 0)
            throw new ArgumentException("At least one non-empty calibration token sequence is required.", nameof(calibrationSequences));

        int totalTokens = 0;
        for (int s = 0; s < calibrationSequences.Count; s++)
        {
            if (calibrationSequences[s] is null || calibrationSequences[s].Length == 0)
                throw new ArgumentException($"Calibration sequence at index {s} cannot be null or empty.", nameof(calibrationSequences));
            totalTokens = checked(totalTokens + calibrationSequences[s].Length);
        }

        var sw = Stopwatch.StartNew();
        var cfg = source.Config;
        int hidden = cfg.HiddenSize;
        int qDim = cfg.NumAttentionHeads * cfg.HeadDim;
        int kvDim = cfg.NumKeyValueHeads * cfg.HeadDim;
        int inter = cfg.IntermediateSize;
        var (yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor) = GltbGpuRunner.ComputeYarnParameters(cfg);

        string? outDir = Path.GetDirectoryName(Path.GetFullPath(outputSidecarPath));
        if (!string.IsNullOrEmpty(outDir))
            Directory.CreateDirectory(outDir);

        using var reader = new GltbReader(gltbPath);
        using var writer = new GltbEoRaSidecarWriter(outputSidecarPath);

        // Compute initial token embeddings for all calibration sequences on CPU.
        float[] embed = source.ReadTensorF32(CanonicalNames.TokenEmbd);
        float[][] seqHidden = new float[calibrationSequences.Count][];
        for (int s = 0; s < calibrationSequences.Count; s++)
        {
            int[] toks = calibrationSequences[s];
            float[] h = new float[checked(toks.Length * hidden)];
            for (int t = 0; t < toks.Length; t++)
            {
                int tid = Math.Clamp(toks[t], 0, cfg.VocabSize - 1);
                embed.AsSpan(tid * hidden, hidden).CopyTo(h.AsSpan(t * hidden, hidden));
            }
            seqHidden[s] = h;
        }

        var summaries = new List<EoRaTensorSummary>(cfg.NumLayers * 7);
        long totalExtraBytes = 0;
        long totalModelWeights = 0;

        float[] allXAttn = new float[checked(totalTokens * hidden)];
        float[] allXO = new float[checked(totalTokens * qDim)];
        float[] allXFfn = new float[checked(totalTokens * hidden)];
        float[] allXDown = new float[checked(totalTokens * inter)];

        for (int l = 0; l < cfg.NumLayers; l++)
        {
            string nQ = CanonicalNames.LayerAttnQ(l);
            string nK = CanonicalNames.LayerAttnK(l);
            string nV = CanonicalNames.LayerAttnV(l);
            string nO = CanonicalNames.LayerAttnOutput(l);
            string nG = CanonicalNames.LayerFfnGate(l);
            string nU = CanonicalNames.LayerFfnUp(l);
            string nD = CanonicalNames.LayerFfnDown(l);

            float[] attnNorm = source.ReadTensorF32(CanonicalNames.LayerAttnNorm(l));
            float[] ffnNorm = source.ReadTensorF32(CanonicalNames.LayerFfnNorm(l));
            float[]? qNorm = source.HasTensor(CanonicalNames.LayerAttnQNorm(l)) ? source.ReadTensorF32(CanonicalNames.LayerAttnQNorm(l)) : null;
            float[]? kNorm = source.HasTensor(CanonicalNames.LayerAttnKNorm(l)) ? source.ReadTensorF32(CanonicalNames.LayerAttnKNorm(l)) : null;
            float[]? qBias = source.HasTensor(CanonicalNames.LayerAttnQBias(l)) ? source.ReadTensorF32(CanonicalNames.LayerAttnQBias(l)) : null;
            float[]? kBias = source.HasTensor(CanonicalNames.LayerAttnKBias(l)) ? source.ReadTensorF32(CanonicalNames.LayerAttnKBias(l)) : null;
            float[]? vBias = source.HasTensor(CanonicalNames.LayerAttnVBias(l)) ? source.ReadTensorF32(CanonicalNames.LayerAttnVBias(l)) : null;

            float[] wQ = source.ReadTensorF32(nQ);
            float[] wK = source.ReadTensorF32(nK);
            float[] wV = source.ReadTensorF32(nV);
            float[] wO = source.ReadTensorF32(nO);
            float[] wG = source.ReadTensorF32(nG);
            float[] wU = source.ReadTensorF32(nU);
            float[] wD = source.ReadTensorF32(nD);

            // Stream teacher activations through layer l and record exact input activations for all 7 projections.
            int tokOffset = 0;
            for (int s = 0; s < calibrationSequences.Count; s++)
            {
                int seqLen = calibrationSequences[s].Length;
                float[] h = seqHidden[s];
                float[] xNorm = new float[checked(seqLen * hidden)];
                TransformerAutodiffBlock.RmsNormForward(h, attnNorm, xNorm, seqLen, hidden, cfg.RmsNormEps);
                xNorm.CopyTo(allXAttn.AsSpan(tokOffset * hidden, seqLen * hidden));

                float[] q = new float[checked(seqLen * qDim)];
                float[] k = new float[checked(seqLen * kvDim)];
                float[] v = new float[checked(seqLen * kvDim)];
                GemmCompute.Gemm(null, xNorm, wQ, q, seqLen, qDim, hidden, transA: false, transB: true, accumulate: false);
                GemmCompute.Gemm(null, xNorm, wK, k, seqLen, kvDim, hidden, transA: false, transB: true, accumulate: false);
                GemmCompute.Gemm(null, xNorm, wV, v, seqLen, kvDim, hidden, transA: false, transB: true, accumulate: false);
                AddBias(q, qBias, seqLen, qDim);
                AddBias(k, kBias, seqLen, kvDim);
                AddBias(v, vBias, seqLen, kvDim);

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
                attnOut.CopyTo(allXO.AsSpan(tokOffset * qDim, seqLen * qDim));

                float[] oOut = new float[checked(seqLen * hidden)];
                GemmCompute.Gemm(null, attnOut, wO, oOut, seqLen, hidden, qDim, transA: false, transB: true, accumulate: false);

                float[] hMid = new float[checked(seqLen * hidden)];
                for (int i = 0; i < hMid.Length; i++)
                    hMid[i] = h[i] + oOut[i];

                TransformerAutodiffBlock.RmsNormForward(hMid, ffnNorm, xNorm, seqLen, hidden, cfg.RmsNormEps);
                xNorm.CopyTo(allXFfn.AsSpan(tokOffset * hidden, seqLen * hidden));

                float[] gate = new float[checked(seqLen * inter)];
                float[] up = new float[checked(seqLen * inter)];
                GemmCompute.Gemm(null, xNorm, wG, gate, seqLen, inter, hidden, transA: false, transB: true, accumulate: false);
                GemmCompute.Gemm(null, xNorm, wU, up, seqLen, inter, hidden, transA: false, transB: true, accumulate: false);

                float[] swiglu = new float[checked(seqLen * inter)];
                TransformerAutodiffBlock.SwiGluForward(gate, up, swiglu, swiglu.Length);
                swiglu.CopyTo(allXDown.AsSpan(tokOffset * inter, seqLen * inter));

                float[] down = new float[checked(seqLen * hidden)];
                GemmCompute.Gemm(null, swiglu, wD, down, seqLen, hidden, inter, transA: false, transB: true, accumulate: false);
                for (int i = 0; i < h.Length; i++)
                    h[i] = hMid[i] + down[i];

                tokOffset += seqLen;
            }

            var dsAttn = new CalibrationDataset(totalTokens, hidden, allXAttn);
            var dsO = new CalibrationDataset(totalTokens, qDim, allXO);
            var dsFfn = new CalibrationDataset(totalTokens, hidden, allXFfn);
            var dsDown = new CalibrationDataset(totalTokens, inter, allXDown);

            (string Name, float[] Orig, int Rows, int Cols, CalibrationDataset Ds)[] specs =
            [
                (nQ, wQ, qDim, hidden, dsAttn),
                (nK, wK, kvDim, hidden, dsAttn),
                (nV, wV, kvDim, hidden, dsAttn),
                (nO, wO, hidden, qDim, dsO),
                (nG, wG, inter, hidden, dsFfn),
                (nU, wU, inter, hidden, dsFfn),
                (nD, wD, hidden, inter, dsDown),
            ];

            foreach (var sp in specs)
            {
                if (!reader.TryGetEntry(sp.Name, out var entry))
                    continue;
                if (entry.Kind != GltbTensorKind.LittleBit2 && entry.Kind != GltbTensorKind.LittleBit2Hybrid)
                    continue;

                float[] wHat = reader.ReadFloatTensor(sp.Name);
                int effRank = Math.Min(rank, Math.Min(sp.Rows, sp.Cols));
                var adapter = EoRaCalibrator.Calibrate(
                    sp.Orig, wHat, sp.Rows, sp.Cols, sp.Ds, effRank, damping, useParallel, seed + l * 17);

                writer.WriteAdapter(sp.Name, adapter);

                var summary = new EoRaTensorSummary(
                    sp.Name,
                    adapter.Rows,
                    adapter.Cols,
                    adapter.Rank,
                    adapter.BaselineOutputMse,
                    adapter.CompensatedOutputMse,
                    adapter.OutputMseReductionPercent,
                    adapter.ExtraBitsPerWeight,
                    adapter.StorageBytes);

                summaries.Add(summary);
                totalExtraBytes += adapter.StorageBytes;
                totalModelWeights += (long)adapter.Rows * adapter.Cols;
                onAdapterCalibrated?.Invoke(summary);
            }
        }

        double meanRed = summaries.Count > 0 ? summaries.Average(t => t.OutputMseReductionPercent) : 0.0;
        double minRed = summaries.Count > 0 ? summaries.Min(t => t.OutputMseReductionPercent) : 0.0;
        double maxRed = summaries.Count > 0 ? summaries.Max(t => t.OutputMseReductionPercent) : 0.0;
        double avgExtraBpw = totalModelWeights > 0 ? (totalExtraBytes * 8.0) / totalModelWeights : 0.0;

        writer.Finish(new GltbEoRaModelMetadata
        {
            ModelName = cfg.ModelName,
            NumLayers = cfg.NumLayers,
            Rank = rank,
            Damping = damping,
            CalibrationTokenCount = totalTokens,
            MeanOutputMseReductionPercent = meanRed,
            AverageExtraBpw = avgExtraBpw
        });

        sw.Stop();
        return new EoRaModelCalibrationSummary(
            outputSidecarPath,
            summaries.Count,
            totalTokens,
            meanRed,
            minRed,
            maxRed,
            totalExtraBytes,
            avgExtraBpw,
            sw.Elapsed.TotalMilliseconds,
            summaries);
    }

    private static void AddSalientInto(float[] wHat, int rows, int cols, GltbSalientBlock salient)
    {
        int k = salient.SalientCount;
        uint[] salCols = salient.ColIndices;
        if (salient.WeightKind == GltbTensorKind.F16)
        {
            var halves = salient.WeightsAsHalf();
            for (int r = 0; r < rows; r++)
            {
                int dstOff = r * cols;
                int salOff = r * k;
                for (int s = 0; s < k; s++)
                    wHat[dstOff + (int)salCols[s]] += (float)halves[salOff + s];
            }
        }
        else
        {
            float[] salF32 = new float[checked(rows * k)];
            GpuQuantBlocks.DequantizeQ8_0Aligned(salient.WeightBytes, rows, k, salF32);
            for (int r = 0; r < rows; r++)
            {
                int dstOff = r * cols;
                int salOff = r * k;
                for (int s = 0; s < k; s++)
                    wHat[dstOff + (int)salCols[s]] += salF32[salOff + s];
            }
        }
    }

    private static void AddBias(float[] data, float[]? bias, int seqLen, int dim)
    {
        if (bias is null) return;
        for (int t = 0; t < seqLen; t++)
        {
            int off = t * dim;
            for (int d = 0; d < dim; d++)
                data[off + d] += bias[d];
        }
    }
}
