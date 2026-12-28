namespace Glacier.LittleBit.Cli;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.Json;
using Glacier.LittleBit.Encoder;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.IO;
using Glacier.LittleBit.Training;

internal static class R2Commands
{
    private static readonly HashSet<string> EncodeValuelessFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--embed-q4",
        "--head-q4",
        "-h",
        "--help"
    };
    internal static readonly HashSet<string> EncodeValueFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--input", "-i",
        "--output", "-o",
        "--embed-quant", "--head-quant",
        "--bpw", "--residual", "--admm", "--itq", "--alpha",
        "--imatrix", "--seed", "--device", "-d", "--max-layers",
        "--salient-ratio", "--salient-fraction", "--salient-method", "--salient-kind"
    };

    private static readonly HashSet<string> QatValuelessFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--embed-q4",
        "--head-q4",
        "--gpu-gemm",
        "--cpu-gemm",
        "-h",
        "--help"
    };
    internal static readonly HashSet<string> QatValueFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--input", "-i", "--source",
        "--output", "-o", "--ckpt-dir",
        "--bpw", "--residual", "--steps", "--warmup", "--mode", "--ste",
        "--lr", "--scale-lr", "--temp", "--kd-alpha", "--top-logit-kl",
        "--max-seq-len", "--batch-tokens", "--itq", "--admm", "--alpha",
        "--imatrix", "--calib-file", "--device", "-d", "--seed",
        "--output-gltb", "--gltb", "--json", "--max-layers",
        "--embed-quant", "--head-quant"
    };

    private static readonly HashSet<string> EvalValuelessFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "-h",
        "--help"
    };
    internal static readonly HashSet<string> EvalValueFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--gltb", "--input", "-i", "--source", "--suite",
        "--device", "-d", "--ctx", "--kv",
        "--max-tokens", "--max-eval-tokens", "--ref-cache-mb",
        "--seed", "--json"
    };

    public static int RunEncode(string[] args)
    {
        if (!ValidateCommandArgs("encode", args, EncodeValuelessFlags, EncodeValueFlags, maxPositionals: 2))
            return 1;

        var positional = GetPositionalArgs(args, EncodeValuelessFlags);
        string? input = GetArg(args, "--input", "-i") ?? (positional.Count > 0 ? positional[0] : null);
        string? output = GetArg(args, "--output", "-o") ?? (positional.Count > 1 ? positional[1] : null);
        if (string.IsNullOrEmpty(input) || string.IsNullOrEmpty(output))
        {
            Console.Error.WriteLine("encode requires <input> and <output.gltb> (or --input and --output).");
            return 1;
        }

        GltbTensorKind embedKind = ParseDenseQuantKind(GetArg(args, "--embed-quant"), HasFlag(args, "--embed-q4"));
        GltbTensorKind headKind = ParseDenseQuantKind(GetArg(args, "--head-quant"), HasFlag(args, "--head-q4"));

        if (LittleBitCheckpointConverter.IsLittleBitCheckpoint(input))
        {
            Console.WriteLine($"Detected pre-quantized SamsungLabs LittleBit-2 checkpoint at '{input}'; routing directly to converter.");
            return ConvertCheckpoint(input, output, embedKind, headKind);
        }

        double bpw = GetDouble(args, "--bpw", 0.75);
        if (!double.IsFinite(bpw) || bpw <= 0.0 || bpw > 8.0)
        {
            Console.Error.WriteLine($"Invalid --bpw value: {FormatNumber(bpw)}. Must be finite and in (0, 8.0].");
            return 1;
        }

        bool residual = GetBool(args, "--residual", true);
        int admm = GetInt(args, "--admm", 12);
        if (admm < 0)
        {
            Console.Error.WriteLine($"Invalid --admm value: {admm}. Must be >= 0.");
            return 1;
        }

        int itq = GetInt(args, "--itq", 50);
        if (itq < 0)
        {
            Console.Error.WriteLine($"Invalid --itq value: {itq}. Must be >= 0.");
            return 1;
        }

        float alpha = (float)GetDouble(args, "--alpha", 0.5);
        if (!float.IsFinite(alpha) || alpha < 0.0f)
        {
            Console.Error.WriteLine($"Invalid --alpha value: {FormatNumber(alpha)}. Must be finite and >= 0.");
            return 1;
        }

        string? imatrix = GetArg(args, "--imatrix");
        int seed = GetInt(args, "--seed", 42);
        string? deviceQuery = GetArg(args, "--device", "-d");

        int? maxLayers = null;
        if (GetArg(args, "--max-layers") is string maxLayersRaw)
        {
            if (!int.TryParse(maxLayersRaw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsedMaxLayers) || parsedMaxLayers < 1)
            {
                Console.Error.WriteLine($"Invalid --max-layers value: '{maxLayersRaw}'. Must be an integer >= 1.");
                return 1;
            }
            maxLayers = parsedMaxLayers;
        }

        string? salientFlag = GetArg(args, "--salient-ratio") != null
            ? "--salient-ratio"
            : (GetArg(args, "--salient-fraction") != null ? "--salient-fraction" : null);
        double salientRatio = salientFlag != null ? GetDouble(args, salientFlag, 0.0) : 0.0;
        if (!double.IsFinite(salientRatio) || salientRatio < 0.0 || salientRatio >= 1.0)
        {
            Console.Error.WriteLine($"Invalid --salient-ratio value: {FormatNumber(salientRatio)}. Must be finite and in [0.0, 1.0).");
            return 1;
        }

        if (!TryParseSalientMethod(GetArg(args, "--salient-method"), out var salientMethod))
        {
            Console.Error.WriteLine("Invalid --salient-method. Expected: auto | act | rms | maxabs.");
            return 1;
        }

        if (!TryParseSalientKind(GetArg(args, "--salient-kind"), out var salientKind))
        {
            Console.Error.WriteLine("Invalid --salient-kind. Expected: f16 | q8.");
            return 1;
        }

        bool useCpuOnly = string.Equals(deviceQuery, "cpu", StringComparison.OrdinalIgnoreCase);
        using D3D12LittleBitBackend? backend = useCpuOnly ? null : new D3D12LittleBitBackend(deviceQuery);

        Console.WriteLine(backend != null
            ? $"Encoding on GPU [{backend.DeviceDescriptor.AdapterIndex}] {backend.DeviceDescriptor.Name} | targetBpw={bpw:F3} | residual={residual} | admm={admm} | itq={itq}" +
              (maxLayers.HasValue ? $" | maxLayers={maxLayers.Value}" : "") +
              (salientRatio > 0.0 ? $" | salient={salientRatio:P1} ({salientMethod}, {salientKind})" : "")
            : $"Encoding on CPU | targetBpw={bpw:F3} | residual={residual} | admm={admm} | itq={itq}" +
              (maxLayers.HasValue ? $" | maxLayers={maxLayers.Value}" : "") +
              (salientRatio > 0.0 ? $" | salient={salientRatio:P1} ({salientMethod}, {salientKind})" : ""));

        var opts = new EncoderOptions
        {
            TargetBpw = bpw,
            UseResidualCompensation = residual,
            AdmmIterations = admm,
            JointItqIterations = itq,
            CalibrationAlpha = alpha,
            ImatrixPath = imatrix,
            EmbeddingQuantKind = embedKind,
            LmHeadQuantKind = headKind,
            UseGpu = !useCpuOnly,
            Seed = seed,
            SalientFraction = salientRatio,
            SalientMethod = salientMethod,
            SalientWeightKind = salientKind
        };

        var sw = Stopwatch.StartNew();
        using var rawSource = ModelSourceFactory.Open(input);
        IModelSource effectiveSource = (maxLayers.HasValue && maxLayers.Value < rawSource.Config.NumLayers)
            ? new LayerCappedModelSource(rawSource, maxLayers.Value)
            : rawSource;
        var cfg = ModelEncoder.EncodeModel(effectiveSource, output, opts, backend, report =>
        {
            string salText = report.SalientCount > 0 ? $" sal={report.SalientCount,-4}" : "";
            Console.WriteLine(
                $"  {report.TensorName,-24} {report.Rows,5}x{report.Cols,-5} rank={report.PrimaryRank}/{report.ResidualRank,-4}{salText} " +
                $"bpw={report.EffectiveBpw:F4} relErr={report.RelativeFrobeniusError:F4} ({report.ElapsedMs:F0} ms)");
        });
        sw.Stop();

        long fileBytes = new FileInfo(output).Length;
        Console.WriteLine($"Finished in {sw.Elapsed.TotalSeconds:F2}s -> {output} ({FormatMiB((ulong)fileBytes)}, bodyBPW={cfg.ActualBodyBpw:F4})");
        return 0;
    }

    public static int RunQatTrain(string[] args)
    {
        if (!ValidateCommandArgs("qat-train", args, QatValuelessFlags, QatValueFlags, maxPositionals: 2))
            return 1;

        var positional = GetPositionalArgs(args, QatValuelessFlags);
        string? source = GetArg(args, "--input", "-i") ?? GetArg(args, "--source") ?? (positional.Count > 0 ? positional[0] : null);
        string? outputCkptDir = GetArg(args, "--output", "-o") ?? GetArg(args, "--ckpt-dir") ?? (positional.Count > 1 ? positional[1] : null);
        if (string.IsNullOrEmpty(source) || string.IsNullOrEmpty(outputCkptDir))
        {
            Console.Error.WriteLine("qat-train requires <source> and <output-ckpt-dir> (or --input and --output).");
            return 1;
        }

        double bpw = GetDouble(args, "--bpw", 1.0);
        if (!double.IsFinite(bpw) || bpw <= 0.0 || bpw > 8.0)
        {
            Console.Error.WriteLine($"Invalid --bpw value: {FormatNumber(bpw)}. Must be finite and in (0, 8.0].");
            return 1;
        }

        bool residual = GetBool(args, "--residual", true);
        int steps = GetInt(args, "--steps", 24);
        if (steps <= 0)
        {
            Console.Error.WriteLine("qat-train --steps must be > 0.");
            return 1;
        }

        int warmup = GetInt(args, "--warmup", 4);
        if (warmup < 0)
        {
            Console.Error.WriteLine($"Invalid --warmup value: {warmup}. Must be >= 0.");
            return 1;
        }

        if (!TryParseQatMode(GetArg(args, "--mode"), out var mode))
        {
            Console.Error.WriteLine("Invalid --mode. Expected: streamed | end-to-end.");
            return 1;
        }

        if (!TryParseSteMode(GetArg(args, "--ste"), out var steMode))
        {
            Console.Error.WriteLine("Invalid --ste. Expected: hardtanh | unbounded | tanh.");
            return 1;
        }

        float lr = (float)GetDouble(args, "--lr", 2e-3);
        if (!float.IsFinite(lr) || lr <= 0.0f)
        {
            Console.Error.WriteLine($"Invalid --lr value: {FormatNumber(lr)}. Must be finite and > 0.");
            return 1;
        }

        float scaleLr = (float)GetDouble(args, "--scale-lr", 1e-3);
        if (!float.IsFinite(scaleLr) || scaleLr <= 0.0f)
        {
            Console.Error.WriteLine($"Invalid --scale-lr value: {FormatNumber(scaleLr)}. Must be finite and > 0.");
            return 1;
        }

        float temp = (float)GetDouble(args, "--temp", 2.0);
        if (!float.IsFinite(temp) || temp <= 0.0f)
        {
            Console.Error.WriteLine($"Invalid --temp value: {FormatNumber(temp)}. Must be finite and > 0.");
            return 1;
        }

        float kdAlpha = (float)GetDouble(args, "--kd-alpha", 0.8);
        if (!float.IsFinite(kdAlpha) || kdAlpha < 0.0f || kdAlpha > 1.0f)
        {
            Console.Error.WriteLine($"Invalid --kd-alpha value: {FormatNumber(kdAlpha)}. Must be finite and in [0.0, 1.0].");
            return 1;
        }

        int topLogitKl = GetInt(args, "--top-logit-kl", 1);
        if (topLogitKl < 0)
        {
            Console.Error.WriteLine($"Invalid --top-logit-kl value: {topLogitKl}. Must be >= 0.");
            return 1;
        }

        int maxSeqLen = GetInt(args, "--max-seq-len", 128);
        if (maxSeqLen < 2)
        {
            Console.Error.WriteLine($"Invalid --max-seq-len value: {maxSeqLen}. Must be >= 2.");
            return 1;
        }

        int batchTokens = GetInt(args, "--batch-tokens", 256);
        if (batchTokens <= 0)
        {
            Console.Error.WriteLine($"Invalid --batch-tokens value: {batchTokens}. Must be > 0.");
            return 1;
        }

        int itq = GetInt(args, "--itq", 4);
        if (itq < 0)
        {
            Console.Error.WriteLine($"Invalid --itq value: {itq}. Must be >= 0.");
            return 1;
        }

        int admm = GetInt(args, "--admm", 1);
        if (admm < 0)
        {
            Console.Error.WriteLine($"Invalid --admm value: {admm}. Must be >= 0.");
            return 1;
        }

        float alpha = (float)GetDouble(args, "--alpha", 0.5);
        if (!float.IsFinite(alpha) || alpha < 0.0f)
        {
            Console.Error.WriteLine($"Invalid --alpha value: {FormatNumber(alpha)}. Must be finite and >= 0.");
            return 1;
        }
        string? imatrix = GetArg(args, "--imatrix");
        string? calibFile = GetArg(args, "--calib-file");
        string? deviceQuery = GetArg(args, "--device", "-d");
        bool useCpuOnly = string.Equals(deviceQuery, "cpu", StringComparison.OrdinalIgnoreCase);
        bool gpuGemm = !useCpuOnly && !HasFlag(args, "--cpu-gemm");
        int seed = GetInt(args, "--seed", 42);
        string? outputGltb = GetArg(args, "--output-gltb") ?? GetArg(args, "--gltb");
        string? jsonPath = GetArg(args, "--json");

        int? maxLayers = null;
        if (GetArg(args, "--max-layers") is string maxLayersRaw)
        {
            if (!int.TryParse(maxLayersRaw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsedMaxLayers) || parsedMaxLayers < 1)
            {
                Console.Error.WriteLine($"Invalid --max-layers value: '{maxLayersRaw}'. Must be an integer >= 1.");
                return 1;
            }
            maxLayers = parsedMaxLayers;
        }

        GltbTensorKind embedKind = ParseDenseQuantKind(GetArg(args, "--embed-quant"), HasFlag(args, "--embed-q4"));
        GltbTensorKind headKind = ParseDenseQuantKind(GetArg(args, "--head-quant"), HasFlag(args, "--head-q4"));

        IReadOnlyList<string>? calibTexts = null;
        if (!string.IsNullOrEmpty(calibFile))
        {
            if (!File.Exists(calibFile))
            {
                Console.Error.WriteLine($"Calibration file not found: '{calibFile}'.");
                return 1;
            }
            calibTexts = LoadCalibrationTexts(calibFile);
            if (calibTexts.Count == 0)
            {
                Console.Error.WriteLine($"Calibration file '{calibFile}' contains no non-empty passages.");
                return 1;
            }
        }

        using D3D12LittleBitBackend? backend = useCpuOnly ? null : new D3D12LittleBitBackend(deviceQuery);

        var initEncOpts = new EncoderOptions
        {
            TargetBpw = bpw,
            UseResidualCompensation = residual,
            JointItqIterations = itq,
            AdmmIterations = admm,
            PowerIterations = 1,
            SvdOversampling = 0,
            Rank1SvdIterations = 16,
            UseFastGpuPolarSqrtInit = backend != null,
            CalibrationAlpha = alpha,
            ImatrixPath = imatrix,
            UseGpu = backend != null,
            Seed = seed
        };

        var qatOpts = new QatDistillationOptions
        {
            TargetBpw = bpw,
            UseResidualCompensation = residual,
            Mode = mode,
            SteMode = steMode,
            Steps = steps,
            WarmupSteps = warmup,
            LatentLearningRate = lr,
            ScaleLearningRate = scaleLr,
            DistillTemperature = temp,
            KdAlpha = kdAlpha,
            TopBlocksLogitKl = topLogitKl,
            MaxSeqLen = maxSeqLen,
            BatchTokensLimit = batchTokens,
            UseGpuGemm = gpuGemm,
            Seed = seed,
            InitEncoderOptions = initEncOpts,
            CalibrationTexts = calibTexts
        };

        Console.WriteLine(
            $"QAT+KD Training '{source}' -> '{outputCkptDir}' | mode={mode} | steps={steps} | bpw={bpw:F3} | " +
            $"initGpu={(backend != null)} | gpuGemm={gpuGemm} | maxSeq={maxSeqLen} | batchTokens={batchTokens}" +
            (maxLayers.HasValue ? $" | maxLayers={maxLayers.Value}" : ""));

        using var rawSource = ModelSourceFactory.Open(source);
        IModelSource effectiveSource = (maxLayers.HasValue && maxLayers.Value < rawSource.Config.NumLayers)
            ? new LayerCappedModelSource(rawSource, maxLayers.Value)
            : rawSource;

        var report = QatDistillationTrainer.TrainAndExport(
            effectiveSource,
            outputCkptDir,
            qatOpts,
            backend,
            msg => Console.WriteLine(msg));

        Console.WriteLine(
            $"QAT completed in {report.ElapsedSeconds:F2}s | totalSteps={report.TotalSteps} | " +
            $"loss {report.InitialLoss:F6} -> {report.FinalLoss:F6} | ckpt={report.OutputCheckpointDir}");

        if (!string.IsNullOrEmpty(outputGltb))
        {
            int convRc = ConvertCheckpoint(outputCkptDir, outputGltb, embedKind, headKind);
            if (convRc != 0)
                return convRc;
        }

        if (!string.IsNullOrEmpty(jsonPath))
            WriteQatReportJson(jsonPath, report, outputGltb);

        return 0;
    }

    public static int RunEval(string[] args)
    {
        if (!ValidateCommandArgs("eval", args, EvalValuelessFlags, EvalValueFlags, maxPositionals: 1))
            return 1;

        var positional = GetPositionalArgs(args, EvalValuelessFlags);
        string? gltbPath = GetArg(args, "--gltb") ?? GetArg(args, "--input", "-i") ?? (positional.Count > 0 ? positional[0] : null);
        if (string.IsNullOrEmpty(gltbPath))
        {
            Console.Error.WriteLine("eval requires <model.gltb> (or --gltb).");
            return 1;
        }

        string? sourcePath = GetArg(args, "--source");
        if (!string.IsNullOrEmpty(sourcePath) && sourcePath.EndsWith(".gltb", StringComparison.OrdinalIgnoreCase))
        {
            Console.Error.WriteLine("eval --source expects a reference GGUF or HuggingFace Safetensors directory, not a .gltb file.");
            return 1;
        }

        if (!TryParseEvalSuite(GetArg(args, "--suite"), out var suite))
        {
            Console.Error.WriteLine("Invalid --suite. Expected: all | ppl | coding | instruct.");
            return 1;
        }

        string? deviceQuery = GetArg(args, "--device", "-d");
        int ctx = GetInt(args, "--ctx", 2048);
        if (ctx <= 0)
        {
            Console.Error.WriteLine($"Invalid --ctx value: {ctx}. Must be > 0.");
            return 1;
        }

        KvCacheMode kv = ParseKvMode(GetArg(args, "--kv"));
        int maxTokens = GetInt(args, "--max-tokens", 128);
        if (maxTokens <= 0)
        {
            Console.Error.WriteLine($"Invalid --max-tokens value: {maxTokens}. Must be > 0.");
            return 1;
        }

        int maxEvalTokens = GetInt(args, "--max-eval-tokens", 512);
        if (maxEvalTokens <= 0)
        {
            Console.Error.WriteLine($"Invalid --max-eval-tokens value: {maxEvalTokens}. Must be > 0.");
            return 1;
        }

        long refCacheMb = GetLong(args, "--ref-cache-mb", 4000L);
        if (refCacheMb < 0)
        {
            Console.Error.WriteLine($"Invalid --ref-cache-mb value: {refCacheMb}. Must be >= 0.");
            return 1;
        }
        int seed = GetInt(args, "--seed", 42);
        string? jsonPath = GetArg(args, "--json");

        var evalOpts = new ModelEvalOptions
        {
            Suite = suite,
            DeviceQuery = string.Equals(deviceQuery, "cpu", StringComparison.OrdinalIgnoreCase) ? null : deviceQuery,
            MaxSeqLen = ctx,
            KvMode = kv,
            MaxGenerateTokens = maxTokens,
            MaxEvalTokens = maxEvalTokens,
            Seed = seed,
            MaxReferenceCacheBytes = checked(refCacheMb * 1024L * 1024L),
            ComputeSourceComparison = !string.IsNullOrEmpty(sourcePath)
        };

        Console.WriteLine($"Evaluating '{gltbPath}' | suite={suite} | ctx={ctx} | kv={kv}" +
            (!string.IsNullOrEmpty(sourcePath) ? $" | source='{sourcePath}'" : ""));

        var report = ModelQualityEvaluator.Evaluate(gltbPath, sourcePath, evalOpts, msg => Console.WriteLine(msg));

        Console.WriteLine($"--- Eval Summary ({report.ElapsedSeconds:F2}s) ---");
        if (report.Perplexity is { } ppl)
        {
            Console.WriteLine(
                $"  Perplexity: GLTB={FormatMetric(ppl.GltbPerplexity, "F3")} (meanNLL={FormatMetric(ppl.GltbMeanNll, "F4")}, tokens={ppl.EvaluatedTokens})" +
                (ppl.SourcePerplexity.HasValue ? $" | Source={FormatMetric(ppl.SourcePerplexity.Value, "F3")} (meanNLL={FormatMetric(ppl.SourceMeanNll!.Value, "F4")})" : "") +
                (ppl.MeanLogitKl.HasValue ? $" | MeanKL={FormatMetric(ppl.MeanLogitKl.Value, "F4")}" : "") +
                (ppl.Top1Agreement.HasValue ? $" | Top1Agree={ppl.Top1Agreement.Value:P1}" : ""));
        }

        if (report.PromptResults.Count > 0)
        {
            Console.WriteLine(
                $"  Prompts: GLTB PassRate={report.GltbPassRate:P1}" +
                (report.SourcePassRate.HasValue ? $" | Source PassRate={report.SourcePassRate.Value:P1}" : ""));
            foreach (var item in report.PromptResults)
            {
                string srcCol = item.SourcePassed.HasValue
                    ? $" | src={(item.SourcePassed.Value ? "PASS" : "FAIL")} ({item.SourceScore:F2})"
                    : "";
                Console.WriteLine(
                    $"    [{item.Category,-8}] {item.Id,-26} gltb={(item.GltbPassed ? "PASS" : "FAIL")} " +
                    $"(score={item.GltbScore:F2}, rep={item.GltbRepetitionRate:F2}){srcCol}");
            }
        }

        if (!string.IsNullOrEmpty(jsonPath))
            WriteEvalReportJson(jsonPath, report);

        return 0;
    }

    private static int ConvertCheckpoint(string input, string output, GltbTensorKind embedKind, GltbTensorKind headKind)
    {
        Console.WriteLine($"Converting SamsungLabs LittleBit-2 checkpoint '{input}' -> '{output}' (Embed={embedKind}, Head={headKind})");
        var sw = Stopwatch.StartNew();
        var cfg = LittleBitCheckpointConverter.ConvertToGltb(
            input,
            output,
            embedKind,
            headKind,
            (name, rows, cols, pRank, rRank, effBpw) =>
            {
                Console.WriteLine($"  {name,-24} {rows,5}x{cols,-5} rank={pRank}/{rRank,-4} bpw={effBpw:F4}");
            });
        sw.Stop();

        long fileBytes = new FileInfo(output).Length;
        Console.WriteLine($"Converted in {sw.Elapsed.TotalSeconds:F2}s -> {output} ({FormatMiB((ulong)fileBytes)}, targetBPW={cfg.TargetBpw:F4}, bodyBPW={cfg.ActualBodyBpw:F4})");
        return 0;
    }

    private static IReadOnlyList<string> LoadCalibrationTexts(string path)
    {
        string content = File.ReadAllText(path, Encoding.UTF8);
        if (content.Contains("\r\n\r\n", StringComparison.Ordinal) || content.Contains("\n\n", StringComparison.Ordinal))
        {
            string[] blocks = content.Split(["\r\n\r\n", "\n\n"], StringSplitOptions.RemoveEmptyEntries);
            var list = new List<string>(blocks.Length);
            foreach (string b in blocks)
            {
                string trimmed = b.Trim();
                if (!string.IsNullOrEmpty(trimmed))
                    list.Add(trimmed);
            }
            if (list.Count > 0) return list;
        }

        string[] lines = File.ReadAllLines(path, Encoding.UTF8);
        var result = new List<string>(lines.Length);
        foreach (string line in lines)
        {
            string trimmed = line.Trim();
            if (!string.IsNullOrEmpty(trimmed))
                result.Add(trimmed);
        }
        return result;
    }

    private static void WriteQatReportJson(string path, QatTrainingReport report, string? outputGltb)
    {
        EnsureParentDirectory(path);
        using var fs = File.Create(path);
        using var writer = new Utf8JsonWriter(fs, new JsonWriterOptions { Indented = true });

        writer.WriteStartObject();
        writer.WriteString("mode", report.Mode.ToString());
        writer.WriteString("outputCheckpointDir", report.OutputCheckpointDir);
        if (!string.IsNullOrEmpty(outputGltb))
            writer.WriteString("outputGltb", outputGltb);
        else
            writer.WriteNull("outputGltb");
        WriteFiniteNumber(writer, "initialLoss", report.InitialLoss);
        WriteFiniteNumber(writer, "finalLoss", report.FinalLoss);
        writer.WriteNumber("totalSteps", report.TotalSteps);
        WriteFiniteNumber(writer, "elapsedSeconds", report.ElapsedSeconds);

        writer.WriteStartArray("layerReports");
        foreach (var lr in report.LayerReports)
        {
            writer.WriteStartObject();
            writer.WriteNumber("layerIndex", lr.LayerIndex);
            writer.WriteString("name", lr.Name);
            WriteFiniteNumber(writer, "initialLoss", lr.InitialLoss);
            WriteFiniteNumber(writer, "finalLoss", lr.FinalLoss);
            writer.WriteNumber("stepsExecuted", lr.StepsExecuted);
            WriteFiniteNumber(writer, "elapsedMs", lr.ElapsedMs);
            writer.WriteEndObject();
        }
        writer.WriteEndArray();
        writer.WriteEndObject();
        writer.Flush();
    }

    private static void WriteEvalReportJson(string path, ModelEvalReport report)
    {
        EnsureParentDirectory(path);
        using var fs = File.Create(path);
        using var writer = new Utf8JsonWriter(fs, new JsonWriterOptions { Indented = true });

        writer.WriteStartObject();
        writer.WriteString("gltbPath", report.GltbPath);
        if (!string.IsNullOrEmpty(report.SourcePath))
            writer.WriteString("sourcePath", report.SourcePath);
        else
            writer.WriteNull("sourcePath");

        if (report.Perplexity is { } ppl)
        {
            writer.WriteStartObject("perplexity");
            WriteFiniteNumber(writer, "gltbPerplexity", ppl.GltbPerplexity);
            WriteFiniteNumber(writer, "gltbMeanNll", ppl.GltbMeanNll);
            writer.WriteNumber("evaluatedTokens", ppl.EvaluatedTokens);
            WriteNullableFiniteNumber(writer, "sourcePerplexity", ppl.SourcePerplexity);
            WriteNullableFiniteNumber(writer, "sourceMeanNll", ppl.SourceMeanNll);
            WriteNullableFiniteNumber(writer, "meanLogitKl", ppl.MeanLogitKl);
            WriteNullableFiniteNumber(writer, "top1Agreement", ppl.Top1Agreement);
            writer.WriteEndObject();
        }
        else
        {
            writer.WriteNull("perplexity");
        }

        WriteFiniteNumber(writer, "gltbPassRate", report.GltbPassRate);
        WriteNullableFiniteNumber(writer, "sourcePassRate", report.SourcePassRate);
        WriteFiniteNumber(writer, "elapsedSeconds", report.ElapsedSeconds);

        writer.WriteStartArray("promptResults");
        foreach (var item in report.PromptResults)
        {
            writer.WriteStartObject();
            writer.WriteString("id", item.Id);
            writer.WriteString("category", item.Category.ToString());
            writer.WriteBoolean("gltbPassed", item.GltbPassed);
            WriteFiniteNumber(writer, "gltbScore", item.GltbScore);
            WriteFiniteNumber(writer, "gltbRepetitionRate", item.GltbRepetitionRate);
            writer.WriteString("gltbOutput", item.GltbOutput);
            if (item.SourcePassed.HasValue)
                writer.WriteBoolean("sourcePassed", item.SourcePassed.Value);
            else
                writer.WriteNull("sourcePassed");
            WriteNullableFiniteNumber(writer, "sourceScore", item.SourceScore);
            if (item.SourceOutput != null)
                writer.WriteString("sourceOutput", item.SourceOutput);
            else
                writer.WriteNull("sourceOutput");
            writer.WriteEndObject();
        }
        writer.WriteEndArray();
        writer.WriteEndObject();
        writer.Flush();
    }

    private static void WriteFiniteNumber(Utf8JsonWriter writer, string propertyName, double value)
    {
        if (double.IsFinite(value))
            writer.WriteNumber(propertyName, value);
        else
            writer.WriteNull(propertyName);
    }

    private static void WriteNullableFiniteNumber(Utf8JsonWriter writer, string propertyName, double? value)
    {
        if (value.HasValue && double.IsFinite(value.Value))
            writer.WriteNumber(propertyName, value.Value);
        else
            writer.WriteNull(propertyName);
    }

    private static void EnsureParentDirectory(string path)
    {
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);
    }

    private static string FormatMetric(double value, string format) =>
        double.IsFinite(value) ? value.ToString(format, CultureInfo.InvariantCulture) : "NaN";

    private static GltbTensorKind ParseDenseQuantKind(string? value, bool q4Flag)
    {
        if (q4Flag) return GltbTensorKind.Q4_0Aligned;
        if (value == null) return GltbTensorKind.Q8_0Aligned;
        return value.Trim().ToLowerInvariant() switch
        {
            "q8" or "q8_0" or "q8_0aligned" => GltbTensorKind.Q8_0Aligned,
            "q4" or "q4_0" or "q4_0aligned" => GltbTensorKind.Q4_0Aligned,
            "f32" or "fp32" => GltbTensorKind.F32,
            _ => throw new ArgumentException($"Invalid dense quantization kind '{value}'. Expected: q8 | q4 | f32.")
        };
    }

    private static bool TryParseSalientMethod(string? value, out SalientSelectionMethod method)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            method = SalientSelectionMethod.Auto;
            return true;
        }
        switch (value.Trim().ToLowerInvariant())
        {
            case "auto":
                method = SalientSelectionMethod.Auto;
                return true;
            case "act" or "activation" or "activationweightedl2":
                method = SalientSelectionMethod.ActivationWeightedL2;
                return true;
            case "rms" or "weightrms":
                method = SalientSelectionMethod.WeightRms;
                return true;
            case "maxabs" or "weightmaxabs":
                method = SalientSelectionMethod.WeightMaxAbs;
                return true;
            default:
                method = SalientSelectionMethod.Auto;
                return false;
        }
    }

    private static bool TryParseSalientKind(string? value, out GltbTensorKind kind)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            kind = GltbTensorKind.F16;
            return true;
        }
        switch (value.Trim().ToLowerInvariant())
        {
            case "f16" or "fp16":
                kind = GltbTensorKind.F16;
                return true;
            case "q8" or "q8_0" or "q8_0aligned":
                kind = GltbTensorKind.Q8_0Aligned;
                return true;
            default:
                kind = GltbTensorKind.F16;
                return false;
        }
    }

    private static bool TryParseQatMode(string? value, out QatTrainingMode mode)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            mode = QatTrainingMode.StreamedBlockWise;
            return true;
        }
        switch (value.Trim().ToLowerInvariant())
        {
            case "streamed" or "streamedblockwise" or "blockwise":
                mode = QatTrainingMode.StreamedBlockWise;
                return true;
            case "end-to-end" or "endtoend" or "e2e":
                mode = QatTrainingMode.EndToEnd;
                return true;
            default:
                mode = QatTrainingMode.StreamedBlockWise;
                return false;
        }
    }

    private static bool TryParseSteMode(string? value, out SteMode mode)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            mode = SteMode.HardTanh;
            return true;
        }
        switch (value.Trim().ToLowerInvariant())
        {
            case "hardtanh":
                mode = SteMode.HardTanh;
                return true;
            case "unbounded":
                mode = SteMode.Unbounded;
                return true;
            case "tanh" or "tanhapprox":
                mode = SteMode.TanhApprox;
                return true;
            default:
                mode = SteMode.HardTanh;
                return false;
        }
    }

    private static bool TryParseEvalSuite(string? value, out EvalSuiteKind suite)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            suite = EvalSuiteKind.All;
            return true;
        }
        switch (value.Trim().ToLowerInvariant())
        {
            case "all":
                suite = EvalSuiteKind.All;
                return true;
            case "ppl" or "perplexity":
                suite = EvalSuiteKind.Perplexity;
                return true;
            case "coding" or "code":
                suite = EvalSuiteKind.Coding;
                return true;
            case "instruct" or "chat":
                suite = EvalSuiteKind.Instruct;
                return true;
            default:
                suite = EvalSuiteKind.All;
                return false;
        }
    }

    private static KvCacheMode ParseKvMode(string? s)
    {
        if (s == null)
            return KvCacheMode.Fp16;
        if (string.Equals(s, "fp16", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(s, "f16", StringComparison.OrdinalIgnoreCase))
            return KvCacheMode.Fp16;
        if (string.Equals(s, "q4", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(s, "q4_0", StringComparison.OrdinalIgnoreCase))
            return KvCacheMode.Q4_0;
        throw new ArgumentException($"Invalid --kv value '{s}'. Expected 'fp16' or 'q4'.");
    }

    private static string FormatNumber(double value) =>
        double.IsFinite(value) ? value.ToString(CultureInfo.InvariantCulture) : "non-finite";

    private static string FormatMiB(ulong bytes) => $"{bytes / (1024.0 * 1024.0):F1} MiB";

    private static bool ValidateCommandArgs(
        string command,
        string[] args,
        IReadOnlySet<string> valuelessFlags,
        IReadOnlySet<string> valueFlags,
        int maxPositionals)
    {
        int positionalCount = 0;
        for (int i = 0; i < args.Length; i++)
        {
            string a = args[i];
            if (a.StartsWith('-'))
            {
                int eqIdx = a.IndexOf('=', StringComparison.Ordinal);
                if (eqIdx >= 0)
                {
                    string flagName = a[..eqIdx];
                    if (valuelessFlags.Contains(flagName))
                    {
                        Console.Error.WriteLine($"Flag '{flagName}' for command '{command}' does not accept a value.");
                        return false;
                    }
                    if (!valueFlags.Contains(flagName))
                    {
                        Console.Error.WriteLine($"Unknown flag '{flagName}' for command '{command}'.");
                        return false;
                    }
                    continue;
                }

                if (valuelessFlags.Contains(a))
                    continue;

                if (valueFlags.Contains(a))
                {
                    if (i + 1 >= args.Length)
                    {
                        Console.Error.WriteLine($"Flag '{a}' for command '{command}' requires a value.");
                        return false;
                    }
                    i++;
                    continue;
                }

                Console.Error.WriteLine($"Unknown flag '{a}' for command '{command}'.");
                return false;
            }

            positionalCount++;
            if (positionalCount > maxPositionals)
            {
                Console.Error.WriteLine($"Unexpected positional argument '{a}' for command '{command}'.");
                return false;
            }
        }
        return true;
    }

    private static List<string> GetPositionalArgs(string[] args, IReadOnlySet<string> valuelessFlags)
    {
        var result = new List<string>();
        for (int i = 0; i < args.Length; i++)
        {
            string a = args[i];
            if (a.StartsWith('-'))
            {
                if (!a.Contains('=', StringComparison.Ordinal) && !valuelessFlags.Contains(a) && i + 1 < args.Length)
                    i++;
                continue;
            }
            result.Add(a);
        }
        return result;
    }

    private static readonly HashSet<string> AllR2ValueFlags = BuildAllR2ValueFlags();

    private static HashSet<string> BuildAllR2ValueFlags()
    {
        var all = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        all.UnionWith(EncodeValueFlags);
        all.UnionWith(QatValueFlags);
        all.UnionWith(EvalValueFlags);
        return all;
    }

    private static string? GetArg(string[] args, string flag, string? shortFlag = null, IReadOnlySet<string>? valueFlags = null)
    {
        valueFlags ??= AllR2ValueFlags;
        for (int i = 0; i < args.Length; i++)
        {
            string a = args[i];
            if (a.StartsWith(flag + "=", StringComparison.OrdinalIgnoreCase))
                return a.Substring(flag.Length + 1);
            if (shortFlag != null && a.StartsWith(shortFlag + "=", StringComparison.OrdinalIgnoreCase))
                return a.Substring(shortFlag.Length + 1);

            if (i + 1 < args.Length &&
                (a.Equals(flag, StringComparison.OrdinalIgnoreCase) ||
                 (shortFlag != null && a.Equals(shortFlag, StringComparison.OrdinalIgnoreCase))))
            {
                return args[i + 1];
            }

            if (a.StartsWith('-') && !a.Contains('=', StringComparison.Ordinal) && valueFlags.Contains(a) && i + 1 < args.Length)
                i++;
        }
        return null;
    }

    private static bool HasFlag(string[] args, string flag, IReadOnlySet<string>? valueFlags = null)
    {
        valueFlags ??= AllR2ValueFlags;
        for (int i = 0; i < args.Length; i++)
        {
            string a = args[i];
            if (a.Equals(flag, StringComparison.OrdinalIgnoreCase)) return true;
            if (a.StartsWith('-') && !a.Contains('=', StringComparison.Ordinal) && valueFlags.Contains(a) && i + 1 < args.Length)
                i++;
        }
        return false;
    }

    private static int GetInt(string[] args, string flag, int fallback)
    {
        string? s = GetArg(args, flag);
        if (s == null) return fallback;
        if (int.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v)) return v;
        throw new ArgumentException($"Invalid integer value '{s}' for {flag}.");
    }

    private static long GetLong(string[] args, string flag, long fallback)
    {
        string? s = GetArg(args, flag);
        if (s == null) return fallback;
        if (long.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out long v)) return v;
        throw new ArgumentException($"Invalid integer value '{s}' for {flag}.");
    }

    private static double GetDouble(string[] args, string flag, double fallback)
    {
        string? s = GetArg(args, flag);
        if (s == null) return fallback;
        if (double.TryParse(s, NumberStyles.Float, CultureInfo.InvariantCulture, out double v)) return v;
        throw new ArgumentException($"Invalid numeric value '{s}' for {flag}.");
    }

    private static bool GetBool(string[] args, string flag, bool fallback)
    {
        string? s = GetArg(args, flag);
        if (s == null) return fallback;
        if (bool.TryParse(s, out bool v)) return v;
        throw new ArgumentException($"Invalid boolean value '{s}' for {flag}.");
    }

    private sealed class LayerCappedModelSource : IModelSource
    {
        private readonly IModelSource _inner;

        public GltbModelConfig Config { get; }
        public GltbTokenizerData Tokenizer => _inner.Tokenizer;

        public LayerCappedModelSource(IModelSource inner, int maxLayers)
        {
            _inner = inner;
            Config = inner.Config with { NumLayers = maxLayers };
        }

        public bool HasTensor(string canonicalName) => _inner.HasTensor(canonicalName);
        public (int Rows, int Cols) GetShape(string canonicalName) => _inner.GetShape(canonicalName);
        public float[] ReadTensorF32(string canonicalName) => _inner.ReadTensorF32(canonicalName);
        public void Dispose() { }
    }
}
