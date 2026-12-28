namespace Glacier.LittleBit.Encoder;

using System;
using System.Collections.Generic;
using System.Numerics.Tensors;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.IO;
using Glacier.Quant.Kernels;

/// <summary>
/// Streaming full-model encoder converting HuggingFace Safetensors or GGUF models into standalone <c>.gltb</c> files.
/// </summary>
public static class ModelEncoder
{
    public static GltbModelConfig EncodeModel(
        string inputPath,
        string outputGltbPath,
        EncoderOptions options,
        ILittleBitBackend? backend = null,
        Action<LayerEncodeReport>? onTensorEncoded = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(inputPath);
        ArgumentException.ThrowIfNullOrEmpty(outputGltbPath);
        ArgumentNullException.ThrowIfNull(options);

        using var source = ModelSourceFactory.Open(inputPath);
        return EncodeModel(source, outputGltbPath, options, backend, onTensorEncoded);
    }

    public static GltbModelConfig EncodeModel(
        IModelSource source,
        string outputGltbPath,
        EncoderOptions options,
        ILittleBitBackend? backend = null,
        Action<LayerEncodeReport>? onTensorEncoded = null)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentException.ThrowIfNullOrEmpty(outputGltbPath);
        ArgumentNullException.ThrowIfNull(options);
        if (!double.IsFinite(options.TargetBpw) || options.TargetBpw <= 0.0 || options.TargetBpw > 8.0)
            throw new ArgumentOutOfRangeException(nameof(options), "TargetBpw must be a finite value in (0, 8.0].");
        if (options.ExplicitRank is int explicitRank && explicitRank < 1)
            throw new ArgumentOutOfRangeException(nameof(options), explicitRank, "ExplicitRank must be >= 1.");
        if (options.AdmmIterations < 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.AdmmIterations, "AdmmIterations must be >= 0.");
        if (options.JointItqIterations < 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.JointItqIterations, "JointItqIterations must be >= 0.");
        if (!float.IsFinite(options.CalibrationAlpha) || options.CalibrationAlpha < 0.0f)
            throw new ArgumentOutOfRangeException(nameof(options), "CalibrationAlpha must be a finite value >= 0.");
        if (!double.IsFinite(options.SalientFraction) || options.SalientFraction < 0.0 || options.SalientFraction >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(options), "SalientFraction must be a finite value in [0, 1).");
        if (options.SalientWeightKind != GltbTensorKind.F16 && options.SalientWeightKind != GltbTensorKind.Q8_0Aligned)
            throw new NotSupportedException($"Unsupported SalientWeightKind {options.SalientWeightKind}. Expected F16 or Q8_0Aligned.");
        if (options.EoRaRank < 0)
            throw new ArgumentOutOfRangeException(nameof(options), options.EoRaRank, "EoRaRank must be >= 0.");
        if (!float.IsFinite(options.EoRaDamping) || options.EoRaDamping < 0.0f)
            throw new ArgumentOutOfRangeException(nameof(options), options.EoRaDamping, "EoRaDamping must be finite and >= 0.");
        if (options.EoRaRank > 0 && (options.EoRaCalibrationTokenSequences is null || options.EoRaCalibrationTokenSequences.Count == 0))
            throw new ArgumentException("EoRaCalibrationTokenSequences must be provided when EoRaRank > 0.", nameof(options));

        var cfg = source.Config;
        var calibrator = ActivationCalibrator.Load(options.ImatrixPath);
        using var encoder = new LittleBit2GpuEncoder(backend);

        long totalBodyModelBits = 0;
        long totalBodyElements = 0;

        string? outDir = Path.GetDirectoryName(Path.GetFullPath(outputGltbPath));
        if (!string.IsNullOrEmpty(outDir))
            Directory.CreateDirectory(outDir);

        using var writer = new GltbWriter(outputGltbPath);

        // 1. Token Embeddings
        {
            var (embRows, embCols) = source.GetShape(CanonicalNames.TokenEmbd);
            float[] embF32 = source.ReadTensorF32(CanonicalNames.TokenEmbd);
            WriteDenseQuantized(writer, CanonicalNames.TokenEmbd, options.EmbeddingQuantKind, embF32, embRows, embCols);
        }

        // 2. Output Norm
        {
            var (rows, cols) = source.GetShape(CanonicalNames.OutputNorm);
            float[] norm = source.ReadTensorF32(CanonicalNames.OutputNorm);
            writer.WriteFloatTensor(CanonicalNames.OutputNorm, rows, cols, norm);
        }

        // 3. Output / lm_head (unless tied)
        if (!cfg.TiedEmbeddings && source.HasTensor(CanonicalNames.Output))
        {
            var (outRows, outCols) = source.GetShape(CanonicalNames.Output);
            float[] outF32 = source.ReadTensorF32(CanonicalNames.Output);
            WriteDenseQuantized(writer, CanonicalNames.Output, options.LmHeadQuantKind, outF32, outRows, outCols);
        }

        // 4. Transformer layers (streamed one tensor at a time to bound host RAM)
        for (int l = 0; l < cfg.NumLayers; l++)
        {
            CopyOptionalFloatTensor(source, writer, CanonicalNames.LayerAttnNorm(l), required: true);
            CopyOptionalFloatTensor(source, writer, CanonicalNames.LayerFfnNorm(l), required: true);
            CopyOptionalFloatTensor(source, writer, CanonicalNames.LayerAttnQBias(l), required: false);
            CopyOptionalFloatTensor(source, writer, CanonicalNames.LayerAttnKBias(l), required: false);
            CopyOptionalFloatTensor(source, writer, CanonicalNames.LayerAttnVBias(l), required: false);
            CopyOptionalFloatTensor(source, writer, CanonicalNames.LayerAttnQNorm(l), required: false);
            CopyOptionalFloatTensor(source, writer, CanonicalNames.LayerAttnKNorm(l), required: false);

            string[] linearNames =
            [
                CanonicalNames.LayerAttnQ(l),
                CanonicalNames.LayerAttnK(l),
                CanonicalNames.LayerAttnV(l),
                CanonicalNames.LayerAttnOutput(l),
                CanonicalNames.LayerFfnGate(l),
                CanonicalNames.LayerFfnUp(l),
                CanonicalNames.LayerFfnDown(l)
            ];

            foreach (string name in linearNames)
            {
                var (rows, cols) = source.GetShape(name);
                float[] wF32 = source.ReadTensorF32(name);

                uint[] salientCols = options.SalientFraction > 0.0
                    ? calibrator.SelectSalientColumns(name, wF32, rows, cols, options.SalientFraction, options.SalientMethod)
                    : [];

                if (salientCols.Length == 0)
                {
                    float[]? colScales = calibrator.GetColumnScalingFactors(name, wF32, rows, cols, options.CalibrationAlpha);
                    var (encoded, report) = encoder.EncodeMatrix(name, wF32, rows, cols, options, colScales);
                    writer.WriteLittleBit2Tensor(name, encoded);

                    totalBodyModelBits += encoded.Primary.TotalModelBits + (encoded.Residual?.TotalModelBits ?? 0L);
                    totalBodyElements += (long)rows * cols;

                    onTensorEncoded?.Invoke(report);
                }
                else
                {
                    int k = salientCols.Length;
                    double origNormSq = SumOfSquaresDouble(wF32);
                    double salientQuantErrSq = 0.0;

                    Half[]? salientHalves = null;
                    byte[]? salientQ8Bytes = null;

                    if (options.SalientWeightKind == GltbTensorKind.F16)
                    {
                        salientHalves = new Half[checked(rows * k)];
                        for (int r = 0; r < rows; r++)
                        {
                            int rowOff = r * cols;
                            int salOff = r * k;
                            for (int s = 0; s < k; s++)
                            {
                                int col = (int)salientCols[s];
                                float w = wF32[rowOff + col];
                                wF32[rowOff + col] = 0.0f;
                                Half hw = (Half)Math.Clamp(w, -65504.0f, 65504.0f);
                                salientHalves[salOff + s] = hw;
                                double diff = (double)w - (double)hw;
                                salientQuantErrSq += diff * diff;
                            }
                        }
                    }
                    else
                    {
                        float[] salientF32 = new float[checked(rows * k)];
                        for (int r = 0; r < rows; r++)
                        {
                            int rowOff = r * cols;
                            int salOff = r * k;
                            for (int s = 0; s < k; s++)
                            {
                                int col = (int)salientCols[s];
                                salientF32[salOff + s] = wF32[rowOff + col];
                                wF32[rowOff + col] = 0.0f;
                            }
                        }

                        salientQ8Bytes = GpuQuantBlocks.QuantizeQ8_0Aligned(salientF32, rows, k);
                        float[] salientDequant = new float[salientF32.Length];
                        GpuQuantBlocks.DequantizeQ8_0Aligned(salientQ8Bytes, rows, k, salientDequant);
                        for (int i = 0; i < salientF32.Length; i++)
                        {
                            double diff = (double)salientF32[i] - salientDequant[i];
                            salientQuantErrSq += diff * diff;
                        }
                    }

                    double workingNormSq = SumOfSquaresDouble(wF32);
                    float[]? colScales = calibrator.GetColumnScalingFactors(name, wF32, rows, cols, options.CalibrationAlpha, salientCols);

                    var (encoded, baseReport) = encoder.EncodeMatrix(name, wF32, rows, cols, options, colScales);

                    // Guarantee zero contribution from LittleBit-2 paths on extracted salient columns.
                    for (int s = 0; s < k; s++)
                    {
                        int col = (int)salientCols[s];
                        encoded.Primary.ColScales[col] = (Half)0.0f;
                        if (encoded.Residual is { } res)
                            res.ColScales[col] = (Half)0.0f;
                    }

                    if (options.SalientWeightKind == GltbTensorKind.F16)
                        writer.WriteLittleBit2HybridTensor(name, encoded, salientCols, salientHalves!);
                    else
                        writer.WriteLittleBit2HybridTensor(name, encoded, salientCols, GltbTensorKind.Q8_0Aligned, salientQ8Bytes!);

                    long baseBits = encoded.Primary.TotalModelBits + (encoded.Residual?.TotalModelBits ?? 0L);
                    long salientBits = options.SalientWeightKind == GltbTensorKind.F16
                        ? checked(16L * rows * k + 32L * k)
                        : checked(8L * GpuQuantBlocks.GetQ8MatrixByteCount(rows, k) + 32L * k);
                    long tensorBits = baseBits + salientBits;

                    totalBodyModelBits += tensorBits;
                    totalBodyElements += (long)rows * cols;

                    double hybridBpw = (double)tensorBits / ((long)rows * cols);
                    double baseErrSq = baseReport.RelativeFrobeniusError * baseReport.RelativeFrobeniusError * workingNormSq;
                    double fullRelErr = origNormSq > 0.0 ? Math.Sqrt((baseErrSq + salientQuantErrSq) / origNormSq) : 0.0;

                    onTensorEncoded?.Invoke(baseReport with
                    {
                        EffectiveBpw = hybridBpw,
                        RelativeFrobeniusError = fullRelErr,
                        SalientCount = k
                    });
                }
            }
        }

        double actualBodyBpw = totalBodyElements > 0 ? (double)totalBodyModelBits / totalBodyElements : 0.0;
        var finalConfig = cfg with
        {
            TargetBpw = options.TargetBpw,
            ActualBodyBpw = actualBodyBpw,
            EmbedQuantKind = options.EmbeddingQuantKind,
            LmHeadQuantKind = cfg.TiedEmbeddings ? options.EmbeddingQuantKind : options.LmHeadQuantKind,
            SalientFraction = options.SalientFraction,
            SalientMethod = options.SalientFraction > 0.0 ? options.SalientMethod.ToString() : null
        };

        writer.Finish(finalConfig, source.Tokenizer);
        writer.Dispose();

        if (options.EoRaRank > 0)
        {
            string sidecarPath = string.IsNullOrWhiteSpace(options.EoRaSidecarPath)
                ? outputGltbPath + ".eora"
                : options.EoRaSidecarPath;
            EoRaModelCalibrator.CalibrateFromSourceAndGltb(
                source,
                outputGltbPath,
                sidecarPath,
                options.EoRaCalibrationTokenSequences!,
                options.EoRaRank,
                options.EoRaDamping,
                useParallel: true,
                seed: options.Seed);
        }

        return finalConfig;
    }

    private static void WriteDenseQuantized(
        GltbWriter writer,
        string name,
        GltbTensorKind kind,
        ReadOnlySpan<float> values,
        int rows,
        int cols)
    {
        switch (kind)
        {
            case GltbTensorKind.Q8_0Aligned:
                writer.WriteTensor(name, kind, rows, cols, GpuQuantBlocks.QuantizeQ8_0Aligned(values, rows, cols));
                break;
            case GltbTensorKind.Q4_0Aligned:
                writer.WriteTensor(name, kind, rows, cols, GpuQuantBlocks.QuantizeQ4_0Aligned(values, rows, cols));
                break;
            case GltbTensorKind.F32:
                writer.WriteFloatTensor(name, rows, cols, values);
                break;
            default:
                throw new NotSupportedException($"Unsupported dense tensor quant kind {kind} for '{name}'.");
        }
    }

    private static void CopyOptionalFloatTensor(IModelSource source, GltbWriter writer, string name, bool required)
    {
        if (!source.HasTensor(name))
        {
            if (required)
                throw new KeyNotFoundException($"Required tensor '{name}' missing from model source.");
            return;
        }
        var (rows, cols) = source.GetShape(name);
        float[] vals = source.ReadTensorF32(name);
        writer.WriteFloatTensor(name, rows, cols, vals);
    }

    private static double SumOfSquaresDouble(ReadOnlySpan<float> values)
    {
        float fSum = TensorPrimitives.SumOfSquares(values);
        if (float.IsFinite(fSum) && fSum < 1e30f)
            return fSum;

        double acc = 0.0;
        for (int i = 0; i < values.Length; i++)
        {
            double v = values[i];
            acc += v * v;
        }
        return acc;
    }
}
