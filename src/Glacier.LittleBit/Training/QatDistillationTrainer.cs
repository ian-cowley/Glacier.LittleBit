namespace Glacier.LittleBit.Training;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Numerics.Tensors;
using Glacier.LittleBit.Encoder;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.IO;
using Glacier.LittleBit.Runtime;
using Glacier.Quant.Kernels;

/// <summary>
/// Pure C# / .NET 10 QAT + Knowledge-Distillation trainer supporting both
/// <see cref="QatTrainingMode.EndToEnd"/> and memory-bounded <see cref="QatTrainingMode.StreamedBlockWise"/> training,
/// exporting directly to SamsungLabs LittleBit-2 Safetensors checkpoints convertible via <see cref="LittleBitCheckpointConverter"/>.
/// </summary>
public static class QatDistillationTrainer
{
    private static readonly string[] DefaultCalibrationTexts =
    [
        "public static int BinarySearch(int[] arr, int target) { int lo = 0, hi = arr.Length - 1; while (lo <= hi) { int mid = lo + ((hi - lo) >> 1); if (arr[mid] == target) return mid; if (arr[mid] < target) lo = mid + 1; else hi = mid - 1; } return -1; }",
        "def quicksort(xs):\n    if len(xs) <= 1:\n        return xs\n    pivot = xs[len(xs) // 2]\n    return quicksort([x for x in xs if x < pivot]) + [x for x in xs if x == pivot] + quicksort([x for x in xs if x > pivot])",
        "Explain how rotary position embeddings preserve relative token offsets in transformer self-attention: multiplying query and key pairs by rotation matrices R(m) and R(n) yields inner products depending only on (m - n).",
        "{\"task\":\"summarize\",\"status\":\"ok\",\"metrics\":{\"latency_ms\":12.4,\"tokens\":256,\"valid\":true}}"
    ];

    public static QatTrainingReport TrainAndExport(
        string sourceModelPath,
        string outputCheckpointDir,
        QatDistillationOptions? options = null,
        ILittleBitBackend? backend = null,
        Action<string>? onLog = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(sourceModelPath);
        using var source = ModelSourceFactory.Open(sourceModelPath);
        return TrainAndExport(source, outputCheckpointDir, options, backend, onLog);
    }

    public static QatTrainingReport TrainAndExport(
        IModelSource source,
        string outputCheckpointDir,
        QatDistillationOptions? options = null,
        ILittleBitBackend? backend = null,
        Action<string>? onLog = null)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentException.ThrowIfNullOrEmpty(outputCheckpointDir);
        var opts = options ?? new QatDistillationOptions();
        if (opts.Steps <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "Steps must be > 0.");

        var swTotal = Stopwatch.StartNew();
        var cfg = source.Config;
        ILittleBitBackend? gemmBackend = opts.UseGpuGemm ? backend : null;

        EncoderOptions initEncOpts = opts.InitEncoderOptions ?? new EncoderOptions
        {
            TargetBpw = opts.TargetBpw,
            UseResidualCompensation = opts.UseResidualCompensation,
            JointItqIterations = 4,
            AdmmIterations = 1,
            PowerIterations = 1,
            SvdOversampling = 0,
            Rank1SvdIterations = 16,
            UseFastGpuPolarSqrtInit = backend != null,
            UseGpu = backend != null,
            Seed = opts.Seed
        };

        var calibrator = ActivationCalibrator.Load(initEncOpts.ImatrixPath);
        using var encoder = new LittleBit2GpuEncoder(backend);
        List<int[]> sequences = BuildCalibrationSequences(source, opts);

        try
        {
            if (opts.Mode == QatTrainingMode.EndToEnd)
            {
                return RunEndToEnd(source, cfg, outputCheckpointDir, opts, initEncOpts, calibrator, encoder, gemmBackend, sequences, swTotal, onLog);
            }

            return RunStreamedBlockWise(source, cfg, outputCheckpointDir, opts, initEncOpts, calibrator, encoder, gemmBackend, sequences, swTotal, onLog);
        }
        finally
        {
            if (gemmBackend is D3D12LittleBitBackend d3d)
                d3d.GetOrCreateQatEncoderBackend().ReleaseAllPooledBuffers();
        }
    }

    private static QatTrainingReport RunEndToEnd(
        IModelSource source,
        GltbModelConfig cfg,
        string outputCheckpointDir,
        QatDistillationOptions opts,
        EncoderOptions initEncOpts,
        ActivationCalibrator calibrator,
        LittleBit2GpuEncoder encoder,
        ILittleBitBackend? gemmBackend,
        List<int[]> sequences,
        Stopwatch swTotal,
        Action<string>? onLog)
    {
        int nLayers = cfg.NumLayers;
        int hidden = cfg.HiddenSize;
        int vocab = cfg.VocabSize;

        var blocks = new TransformerAutodiffBlock[nLayers];
        for (int l = 0; l < nLayers; l++)
            blocks[l] = InitializeBlock(source, cfg, l, initEncOpts, opts, calibrator, encoder);

        using var refEval = new ReferenceTransformerEvaluator(source, gemmBackend, ownsSource: false);
        refEval.EnsureLmHeadLoaded();
        float[] outputNorm = refEval.OutputNorm!;
        float[] lmHead = refEval.LmHead!;

        var teacherLogits = new List<float[]>(sequences.Count);
        var seqInputs = new List<float[]>(sequences.Count);
        var nextTargets = new List<int[]>(sequences.Count);

        for (int s = 0; s < sequences.Count; s++)
        {
            int[] seq = sequences[s];
            int len = seq.Length - 1;
            int[] inToks = seq.AsSpan(0, len).ToArray();
            int[] tgtToks = seq.AsSpan(1, len).ToArray();
            nextTargets.Add(tgtToks);

            float[] emb = new float[len * hidden];
            refEval.ComputeEmbeddings(inToks, emb);
            seqInputs.Add(emb);
            teacherLogits.Add(refEval.ComputeSequenceLogits(inToks));
        }

        refEval.ReleaseGpuLayerCache();
        D3D12EncoderBackend? qatEnc = gemmBackend is D3D12LittleBitBackend d3d ? d3d.GetOrCreateQatEncoderBackend() : null;
        D3D12EncoderBackend.EncoderBuffer? dLmHead = gemmBackend is D3D12LittleBitBackend d3dLm ? refEval.GetOrUploadLmHeadGpu(d3dLm) : null;

        var optimizer = new AdamWOptimizer();
        for (int l = 0; l < nLayers; l++)
            blocks[l].RegisterParameters(optimizer, opts.WeightDecay);

        double initialLoss = 0.0;
        double finalLoss = 0.0;

        for (int step = 0; step < opts.Steps; step++)
        {
            optimizer.ZeroGrad();
            double stepLoss = 0.0;

            for (int s = 0; s < sequences.Count; s++)
            {
                int seqLen = nextTargets[s].Length;
                int xLen = seqLen * hidden;

                float[] cur = new float[xLen];
                seqInputs[s].CopyTo(cur, 0);
                float[] next = new float[xLen];

                for (int l = 0; l < nLayers; l++)
                {
                    blocks[l].Forward(cur, seqLen, next, saveForBackward: true, gemmBackend);
                    (cur, next) = (next, cur);
                }

                float[] lastHidden = cur;
                float[] normOut = new float[xLen];
                TransformerAutodiffBlock.RmsNormForward(lastHidden, outputNorm, normOut, seqLen, hidden, cfg.RmsNormEps);

                float[] studentLogits = new float[checked(seqLen * vocab)];
                if (qatEnc != null && dLmHead != null && (long)seqLen * vocab * hidden >= 131_072L && seqLen <= 65535 * 16 && vocab <= 65535 * 16)
                    GemmCompute.GemmWithCachedGpuB(qatEnc, normOut, dLmHead, studentLogits, seqLen, vocab, hidden, transA: false, transB: true, accumulate: false);
                else
                    GemmCompute.Gemm(gemmBackend, normOut, lmHead, studentLogits, seqLen, vocab, hidden, transA: false, transB: true, accumulate: false);

                float[] dLogits = new float[studentLogits.Length];
                double loss = DistillationLoss.ComputeLogitKlAndCe(
                    studentLogits,
                    teacherLogits[s],
                    nextTargets[s],
                    seqLen,
                    vocab,
                    opts.DistillTemperature,
                    opts.KdAlpha,
                    dLogits);

                stepLoss += loss / sequences.Count;
                if (sequences.Count > 1)
                {
                    float invS = 1.0f / sequences.Count;
                    TensorPrimitives.Multiply(dLogits, invS, dLogits);
                }

                float[] dNormOut = new float[xLen];
                if (qatEnc != null && dLmHead != null && (long)seqLen * hidden * vocab >= 131_072L && seqLen <= 65535 * 16 && hidden <= 65535 * 16)
                    GemmCompute.GemmWithCachedGpuB(qatEnc, dLogits, dLmHead, dNormOut, seqLen, hidden, vocab, transA: false, transB: false, accumulate: false);
                else
                    GemmCompute.Gemm(gemmBackend, dLogits, lmHead, dNormOut, seqLen, hidden, vocab, transA: false, transB: false, accumulate: false);

                float[] dHidden = new float[xLen];
                TransformerAutodiffBlock.RmsNormBackward(lastHidden, outputNorm, dNormOut, dHidden, seqLen, hidden, cfg.RmsNormEps, accumulateDx: false);

                float[] dPrev = new float[xLen];
                for (int l = nLayers - 1; l >= 0; l--)
                {
                    blocks[l].Backward(dHidden, dPrev, gemmBackend);
                    (dHidden, dPrev) = (dPrev, dHidden);
                }
            }

            if (step == 0) initialLoss = stepLoss;
            finalLoss = stepLoss;

            optimizer.Step(step, opts.Steps, opts);
            onLog?.Invoke($"[EndToEnd] step {step + 1}/{opts.Steps} | loss={stepLoss:F6}");
        }

        using (var exporter = new SafetensorsCheckpointExporter(outputCheckpointDir, cfg, source.Tokenizer, opts))
        {
            exporter.WriteDenseFromSource(source);
            for (int l = 0; l < nLayers; l++)
                exporter.WriteTransformerBlock(blocks[l], source);
            exporter.Finish();
        }

        swTotal.Stop();
        var reports = new List<QatLayerReport>(nLayers);
        for (int l = 0; l < nLayers; l++)
            reports.Add(new QatLayerReport(l, $"blk.{l}", initialLoss, finalLoss, opts.Steps, swTotal.Elapsed.TotalMilliseconds / Math.Max(1, nLayers)));

        return new QatTrainingReport(QatTrainingMode.EndToEnd, outputCheckpointDir, initialLoss, finalLoss, opts.Steps, swTotal.Elapsed.TotalSeconds, reports);
    }

    private static QatTrainingReport RunStreamedBlockWise(
        IModelSource source,
        GltbModelConfig cfg,
        string outputCheckpointDir,
        QatDistillationOptions opts,
        EncoderOptions initEncOpts,
        ActivationCalibrator calibrator,
        LittleBit2GpuEncoder encoder,
        ILittleBitBackend? gemmBackend,
        List<int[]> sequences,
        Stopwatch swTotal,
        Action<string>? onLog)
    {
        int nLayers = cfg.NumLayers;
        int hidden = cfg.HiddenSize;
        int vocab = cfg.VocabSize;

        using var cachedSource = new LayerTensorCacheSource(source);
        using var refEval = new ReferenceTransformerEvaluator(cachedSource, gemmBackend, ownsSource: false);
        using var exporter = new SafetensorsCheckpointExporter(outputCheckpointDir, cfg, source.Tokenizer, opts);
        exporter.WriteDenseFromSource(source);

        var xTeacher = new float[sequences.Count][];
        var xStudent = new float[sequences.Count][];
        var nextTargets = new int[sequences.Count][];

        int maxSeqLen = 0;
        for (int s = 0; s < sequences.Count; s++)
        {
            int[] seq = sequences[s];
            int len = seq.Length - 1;
            if (len > maxSeqLen) maxSeqLen = len;
            int[] inToks = seq.AsSpan(0, len).ToArray();
            nextTargets[s] = seq.AsSpan(1, len).ToArray();

            float[] emb = new float[len * hidden];
            refEval.ComputeEmbeddings(inToks, emb);
            xTeacher[s] = emb;
            xStudent[s] = (float[])emb.Clone();
        }

        int maxXLen = checked(maxSeqLen * hidden);
        float[] yStudentBuf = new float[maxXLen];
        float[] dYBuf = new float[maxXLen];
        float[] normOutBuf = new float[maxXLen];
        float[] dNormOutBuf = new float[maxXLen];
        float[] dYKlBuf = new float[maxXLen];
        float[] dXBuf = new float[maxXLen];
        float[]? studentLogitsBuf = null;
        float[]? dLogitsBuf = null;

        D3D12EncoderBackend? qatEnc = gemmBackend is D3D12LittleBitBackend d3d ? d3d.GetOrCreateQatEncoderBackend() : null;

        var layerReports = new List<QatLayerReport>(nLayers);
        double firstLayerInitLoss = 0.0;
        double lastLayerFinalLoss = 0.0;

        for (int l = 0; l < nLayers; l++)
        {
            var swLayer = Stopwatch.StartNew();

            var yTeacher = new float[sequences.Count][];
            float[][]? teacherLogits = null;
            bool useLogitKl = opts.TopBlocksLogitKl > 0 && l >= nLayers - opts.TopBlocksLogitKl;
            if (useLogitKl)
            {
                teacherLogits = new float[sequences.Count][];
                refEval.EnsureLmHeadLoaded();
                studentLogitsBuf ??= new float[checked(maxSeqLen * vocab)];
                dLogitsBuf ??= new float[checked(maxSeqLen * vocab)];
            }

            for (int s = 0; s < sequences.Count; s++)
            {
                int seqLen = nextTargets[s].Length;
                yTeacher[s] = new float[seqLen * hidden];
                refEval.ForwardSingleLayer(l, xTeacher[s], seqLen, yTeacher[s]);
            }

            if (useLogitKl)
            {
                refEval.ReleaseGpuLayerCache();
                for (int s = 0; s < sequences.Count; s++)
                {
                    int seqLen = nextTargets[s].Length;
                    teacherLogits![s] = new float[checked(seqLen * vocab)];
                    refEval.ApplyOutputHead(yTeacher[s], seqLen, teacherLogits[s]);
                }
            }

            float[]? outputNorm = useLogitKl ? refEval.OutputNorm : null;
            float[]? lmHead = useLogitKl ? refEval.LmHead : null;
            D3D12EncoderBackend.EncoderBuffer? dLmHead = (useLogitKl && gemmBackend is D3D12LittleBitBackend d3dLm)
                ? refEval.GetOrUploadLmHeadGpu(d3dLm)
                : null;

            var block = InitializeBlock(cachedSource, cfg, l, initEncOpts, opts, calibrator, encoder);
            var optimizer = new AdamWOptimizer();
            block.RegisterParameters(optimizer, opts.WeightDecay);

            double initLoss = 0.0;
            double finalLoss = 0.0;

            try
            {
                for (int step = 0; step < opts.Steps; step++)
                {
                    optimizer.ZeroGrad();
                    if (qatEnc != null)
                        block.BeginGpuStep(qatEnc, allocateGradBuffers: true);

                    double stepLoss = 0.0;

                    for (int s = 0; s < sequences.Count; s++)
                    {
                        int seqLen = nextTargets[s].Length;
                        int xLen = seqLen * hidden;

                        Span<float> yStudent = yStudentBuf.AsSpan(0, xLen);
                        block.Forward(xStudent[s], seqLen, yStudent, saveForBackward: true, gemmBackend);

                        Span<float> dY = dYBuf.AsSpan(0, xLen);
                        double hLoss = DistillationLoss.ComputeHiddenMseAndCosine(
                            yStudent,
                            yTeacher[s],
                            seqLen,
                            hidden,
                            opts.HiddenMseWeight,
                            opts.HiddenCosineWeight,
                            dY);

                        double totalSeqLoss = hLoss;
                        if (useLogitKl)
                        {
                            Span<float> normOut = normOutBuf.AsSpan(0, xLen);
                            TransformerAutodiffBlock.RmsNormForward(yStudent, outputNorm!, normOut, seqLen, hidden, cfg.RmsNormEps);
                            int logitLen = checked(seqLen * vocab);
                            Span<float> studentLogits = studentLogitsBuf.AsSpan(0, logitLen);
                            if (qatEnc != null && dLmHead != null && (long)seqLen * vocab * hidden >= 131_072L && seqLen <= 65535 * 16 && vocab <= 65535 * 16)
                                GemmCompute.GemmWithCachedGpuB(qatEnc, normOut, dLmHead, studentLogits, seqLen, vocab, hidden, transA: false, transB: true, accumulate: false);
                            else
                                GemmCompute.Gemm(gemmBackend, normOut, lmHead!, studentLogits, seqLen, vocab, hidden, transA: false, transB: true, accumulate: false);

                            Span<float> dLogits = dLogitsBuf.AsSpan(0, logitLen);
                            double klLoss = DistillationLoss.ComputeLogitKlAndCe(
                                studentLogits,
                                teacherLogits![s],
                                nextTargets[s],
                                seqLen,
                                vocab,
                                opts.DistillTemperature,
                                opts.KdAlpha,
                                dLogits);

                            totalSeqLoss += 0.5 * klLoss;

                            Span<float> dNormOut = dNormOutBuf.AsSpan(0, xLen);
                            if (qatEnc != null && dLmHead != null && (long)seqLen * hidden * vocab >= 131_072L && seqLen <= 65535 * 16 && hidden <= 65535 * 16)
                                GemmCompute.GemmWithCachedGpuB(qatEnc, dLogits, dLmHead, dNormOut, seqLen, hidden, vocab, transA: false, transB: false, accumulate: false);
                            else
                                GemmCompute.Gemm(gemmBackend, dLogits, lmHead!, dNormOut, seqLen, hidden, vocab, transA: false, transB: false, accumulate: false);

                            Span<float> dYKl = dYKlBuf.AsSpan(0, xLen);
                            TransformerAutodiffBlock.RmsNormBackward(yStudent, outputNorm!, dNormOut, dYKl, seqLen, hidden, cfg.RmsNormEps, accumulateDx: false);

                            TensorPrimitives.MultiplyAdd(dYKl, 0.5f, dY, dY);
                        }

                        stepLoss += totalSeqLoss / sequences.Count;
                        if (sequences.Count > 1)
                        {
                            float invS = 1.0f / sequences.Count;
                            TensorPrimitives.Multiply(dY, invS, dY);
                        }

                        Span<float> dX = dXBuf.AsSpan(0, xLen);
                        block.Backward(dY, dX, gemmBackend);
                    }

                    if (qatEnc != null)
                        block.EndGpuStepAndAccumulateGrads(qatEnc);

                    if (step == 0) initLoss = stepLoss;
                    finalLoss = stepLoss;

                    optimizer.Step(step, opts.Steps, opts);
                    if (step == 0 || step == opts.Steps - 1 || opts.Steps <= 10 || ((step + 1) % 5 == 0))
                        onLog?.Invoke($"[StreamedBlockWise] layer {l + 1}/{nLayers} step {step + 1}/{opts.Steps} | loss={stepLoss:F6}");
                }

                if (l == 0) firstLayerInitLoss = initLoss;
                lastLayerFinalLoss = finalLoss;

                // Advance causal student hidden states & teacher hidden states
                if (qatEnc != null)
                    block.BeginGpuStep(qatEnc, allocateGradBuffers: false);

                for (int s = 0; s < sequences.Count; s++)
                {
                    int seqLen = nextTargets[s].Length;
                    float[] nextStudent = new float[seqLen * hidden];
                    block.Forward(xStudent[s], seqLen, nextStudent, saveForBackward: false, gemmBackend);
                    xStudent[s] = nextStudent;
                    xTeacher[s] = yTeacher[s];
                }
            }
            finally
            {
                if (qatEnc != null)
                    block.EndGpuSession(qatEnc);
            }

            exporter.WriteTransformerBlock(block, cachedSource);
            cachedSource.ClearLayerCache();
            swLayer.Stop();

            layerReports.Add(new QatLayerReport(l, $"blk.{l}", initLoss, finalLoss, opts.Steps, swLayer.Elapsed.TotalMilliseconds));
            onLog?.Invoke($"[StreamedBlockWise] layer {l + 1}/{nLayers} | loss={initLoss:F5} -> {finalLoss:F5} ({swLayer.Elapsed.TotalMilliseconds:F0} ms)");
        }

        exporter.Finish();
        swTotal.Stop();

        return new QatTrainingReport(
            QatTrainingMode.StreamedBlockWise,
            outputCheckpointDir,
            firstLayerInitLoss,
            lastLayerFinalLoss,
            nLayers * opts.Steps,
            swTotal.Elapsed.TotalSeconds,
            layerReports);
    }

    private static TransformerAutodiffBlock InitializeBlock(
        IModelSource source,
        GltbModelConfig cfg,
        int layerIndex,
        EncoderOptions initEncOpts,
        QatDistillationOptions opts,
        ActivationCalibrator calibrator,
        LittleBit2GpuEncoder encoder)
    {
        float[] attnNorm = source.ReadTensorF32(CanonicalNames.LayerAttnNorm(layerIndex));
        float[] ffnNorm = source.ReadTensorF32(CanonicalNames.LayerFfnNorm(layerIndex));
        float[]? qNorm = source.HasTensor(CanonicalNames.LayerAttnQNorm(layerIndex)) ? source.ReadTensorF32(CanonicalNames.LayerAttnQNorm(layerIndex)) : null;
        float[]? kNorm = source.HasTensor(CanonicalNames.LayerAttnKNorm(layerIndex)) ? source.ReadTensorF32(CanonicalNames.LayerAttnKNorm(layerIndex)) : null;

        float[]? qBias = source.HasTensor(CanonicalNames.LayerAttnQBias(layerIndex)) ? source.ReadTensorF32(CanonicalNames.LayerAttnQBias(layerIndex)) : null;
        float[]? kBias = source.HasTensor(CanonicalNames.LayerAttnKBias(layerIndex)) ? source.ReadTensorF32(CanonicalNames.LayerAttnKBias(layerIndex)) : null;
        float[]? vBias = source.HasTensor(CanonicalNames.LayerAttnVBias(layerIndex)) ? source.ReadTensorF32(CanonicalNames.LayerAttnVBias(layerIndex)) : null;

        var projQ = EncodeToLatent(source, CanonicalNames.LayerAttnQ(layerIndex), qBias, initEncOpts, opts, calibrator, encoder);
        var projK = EncodeToLatent(source, CanonicalNames.LayerAttnK(layerIndex), kBias, initEncOpts, opts, calibrator, encoder);
        var projV = EncodeToLatent(source, CanonicalNames.LayerAttnV(layerIndex), vBias, initEncOpts, opts, calibrator, encoder);
        var projO = EncodeToLatent(source, CanonicalNames.LayerAttnOutput(layerIndex), null, initEncOpts, opts, calibrator, encoder);
        var projGate = EncodeToLatent(source, CanonicalNames.LayerFfnGate(layerIndex), null, initEncOpts, opts, calibrator, encoder);
        var projUp = EncodeToLatent(source, CanonicalNames.LayerFfnUp(layerIndex), null, initEncOpts, opts, calibrator, encoder);
        var projDown = EncodeToLatent(source, CanonicalNames.LayerFfnDown(layerIndex), null, initEncOpts, opts, calibrator, encoder);

        return new TransformerAutodiffBlock(layerIndex, cfg, attnNorm, ffnNorm, qNorm, kNorm, projQ, projK, projV, projO, projGate, projUp, projDown);
    }

    private static LittleBit2LatentLinear EncodeToLatent(
        IModelSource source,
        string canonicalName,
        float[]? bias,
        EncoderOptions encOpts,
        QatDistillationOptions qatOpts,
        ActivationCalibrator calibrator,
        LittleBit2GpuEncoder encoder)
    {
        var (rows, cols) = source.GetShape(canonicalName);
        float[] w = source.ReadTensorF32(canonicalName);
        float[]? colScales = calibrator.GetColumnScalingFactors(canonicalName, w, rows, cols, encOpts.CalibrationAlpha);
        var (tensor, _) = encoder.EncodeMatrix(canonicalName, w, rows, cols, encOpts, colScales);

        return LittleBit2LatentLinear.FromLittleBit2Tensor(
            tensor,
            bias,
            qatOpts.LatentInitScale,
            qatOpts.SteMode,
            qatOpts.SteClipThreshold,
            qatOpts.SoftSignTemp);
    }

    private static List<int[]> BuildCalibrationSequences(IModelSource source, QatDistillationOptions opts)
    {
        var result = new List<int[]>();
        int budget = Math.Max(4, opts.BatchTokensLimit);
        int maxSeq = Math.Max(3, opts.MaxSeqLen);

        if (opts.CalibrationTokenSequences != null && opts.CalibrationTokenSequences.Count > 0)
        {
            int used = 0;
            foreach (var raw in opts.CalibrationTokenSequences)
            {
                if (raw.Length < 2) continue;
                int take = Math.Min(raw.Length, Math.Min(maxSeq, budget - used));
                if (take < 2) break;
                result.Add(raw.AsSpan(0, take).ToArray());
                used += take;
                if (used >= budget) break;
            }
            if (result.Count > 0) return result;
        }

        if (source.Tokenizer.Tokens.Length > 0)
        {
            var tok = new SimpleBpeTokenizer(source.Tokenizer, source.Config);
            var texts = opts.CalibrationTexts is { Count: > 0 } ? opts.CalibrationTexts : DefaultCalibrationTexts;
            int used = 0;
            foreach (string text in texts)
            {
                int[] ids = tok.Encode(text);
                if (ids.Length < 2) continue;
                int take = Math.Min(ids.Length, Math.Min(maxSeq, budget - used));
                if (take < 2) break;
                result.Add(ids.AsSpan(0, take).ToArray());
                used += take;
                if (used >= budget) break;
            }
            if (result.Count > 0) return result;
        }

        // Deterministic fallback for synthetic models without tokenizer vocabulary
        int seqLen = Math.Clamp(Math.Min(maxSeq, budget), 4, 32);
        int vocab = Math.Max(2, source.Config.VocabSize);
        var rng = new Random(opts.Seed);
        int[] fallback = new int[seqLen];
        for (int i = 0; i < seqLen; i++)
            fallback[i] = rng.Next(vocab);
        result.Add(fallback);
        return result;
    }

    private sealed class LayerTensorCacheSource : IModelSource
    {
        private readonly IModelSource _inner;
        private readonly Dictionary<string, float[]> _layerCache = new(StringComparer.Ordinal);

        public LayerTensorCacheSource(IModelSource inner) => _inner = inner;

        public GltbModelConfig Config => _inner.Config;
        public GltbTokenizerData Tokenizer => _inner.Tokenizer;

        public bool HasTensor(string canonicalName) => _inner.HasTensor(canonicalName);
        public (int Rows, int Cols) GetShape(string canonicalName) => _inner.GetShape(canonicalName);

        public float[] ReadTensorF32(string canonicalName)
        {
            if (_layerCache.TryGetValue(canonicalName, out float[]? cached))
                return cached;

            float[] data = _inner.ReadTensorF32(canonicalName);
            if (canonicalName.StartsWith("blk.", StringComparison.Ordinal))
                _layerCache[canonicalName] = data;
            return data;
        }

        public void ClearLayerCache() => _layerCache.Clear();
        public void Dispose() { }
    }
}
