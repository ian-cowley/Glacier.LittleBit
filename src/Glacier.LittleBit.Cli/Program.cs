namespace Glacier.LittleBit.Cli;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Threading;
using Glacier.LittleBit.Encoder;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.IO;
using Glacier.LittleBit.Runtime;
using Glacier.Quant.Kernels;

internal static class Program
{
    private static readonly HashSet<string> DevicesValuelessFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "-h", "--help"
    };
    private static readonly HashSet<string> DevicesValueFlags = new(StringComparer.OrdinalIgnoreCase);

    private static readonly HashSet<string> ConvertValuelessFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--embed-q4", "--head-q4", "-h", "--help"
    };
    private static readonly HashSet<string> ConvertValueFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--input", "-i", "--output", "-o"
    };

    private static readonly HashSet<string> InspectValuelessFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "-h", "--help"
    };
    private static readonly HashSet<string> InspectValueFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--ctx", "--kv"
    };

    private static readonly HashSet<string> BenchValuelessFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--encode", "-h", "--help"
    };
    private static readonly HashSet<string> BenchValueFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--device", "-d", "--rows", "--cols", "--bpw", "--iters", "--residual", "--admm", "--itq"
    };

    private static readonly HashSet<string> RunValuelessFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--raw", "--stats", "-h", "--help"
    };
    private static readonly HashSet<string> RunValueFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--prompt", "-p", "--system", "--device", "-d", "--ctx", "--kv", "--max-tokens", "--temp"
    };

    private static readonly HashSet<string> ChatValuelessFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--stats", "-h", "--help"
    };
    private static readonly HashSet<string> ChatValueFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--device", "-d", "--ctx", "--kv", "--system", "--temp", "--top-p", "--top-k", "--rep-penalty", "--max-tokens", "--seed"
    };

    private static readonly HashSet<string> ServeValuelessFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "-h", "--help"
    };
    private static readonly HashSet<string> ServeValueFlags = new(StringComparer.OrdinalIgnoreCase)
    {
        "--host", "--port", "--device", "-d", "--ctx", "--kv", "--max-tokens", "--system", "--api-key", "--cors-origin"
    };

    public static int Main(string[] args)
    {
        if (args.Length == 0 || args[0] is "-h" or "--help" or "help")
        {
            PrintUsage();
            return 0;
        }

        try
        {
            string cmd = args[0].ToLowerInvariant();
            string[] rest = args.Length > 1 ? args[1..] : [];
            IReadOnlySet<string>? cmdValueFlags = GetCommandValueFlags(cmd);
            if (HasFlag(rest, "-h", cmdValueFlags) || HasFlag(rest, "--help", cmdValueFlags))
            {
                PrintUsage();
                return 0;
            }

            return cmd switch
            {
                "devices" => RunDevices(rest),
                "convert" => RunConvert(rest),
                "encode" => R2Commands.RunEncode(rest),
                "qat-train" => R2Commands.RunQatTrain(rest),
                "eval" => R2Commands.RunEval(rest),
                "inspect" => RunInspect(rest),
                "bench" => RunBench(rest),
                "run" => RunGenerate(rest),
                "chat" => RunChat(rest),
                "serve" => RunServe(rest),
                _ => UnknownCommand(cmd)
            };
        }
        catch (VramBudgetExceededException ex)
        {
            Console.Error.WriteLine($"[VRAM BUDGET BLOCKED] {ex.Message}");
            return 2;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[ERROR] {ex.Message}");
            return 1;
        }
    }

    private static int UnknownCommand(string cmd)
    {
        Console.Error.WriteLine($"Unknown command '{cmd}'.");
        PrintUsage();
        return 1;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("""
glacier-lbit - Standalone LittleBit-2 Sub-1-Bit Model Encoder & Zero-PCIe D3D12 GPU Engine

Commands:
  devices
      List available hardware D3D12 compute adapters and usable VRAM/UMA budgets.

  convert --input <littlebit_hf_dir> --output <model.gltb> [--embed-q4] [--head-q4]
      Convert a pre-trained SamsungLabs LittleBit-2 Safetensors checkpoint losslessly to .gltb.

  encode <input> <output.gltb> [options]
      Encode a GGUF or HF Safetensors model into .gltb (supports --bpw, --residual, --admm, --itq,
      --alpha, --imatrix, --salient-ratio, --salient-method <auto|act|rms|maxabs>, --salient-kind <f16|q8>,
      --embed-q4, --head-q4, --device <query|cpu>).

  qat-train <source> <output-ckpt-dir> [--steps <n>] [--bpw <f>] [--output-gltb <out.gltb>] [options]
      Run pure C# QAT + Knowledge Distillation and export a LittleBit-2 checkpoint (and optional .gltb).

  eval <model.gltb> [--source <gguf_or_hf_dir>] [--suite <all|ppl|coding|instruct>] [--device <query>]
      Evaluate perplexity, KL divergence, and coding/instruct prompt quality against a reference model.

  inspect <model.gltb> [--ctx <int>] [--kv fp16|q4]
      Inspect .gltb metadata, actual BPW, and fit across detected GPUs.

  bench [--device <query>] [--rows 4096] [--cols 14336] [--bpw 0.65] [--iters 200] [--residual true|false] [--encode] [--admm <int>] [--itq <int>]
      Benchmark GPU LTB2 2-stage GEMV throughput & verify numerical parity against CPU (or GPU encode with --encode).

  run <model.gltb> --prompt "<text>" [--system "<text>"] [--device <query>] [--ctx 2048] [--kv fp16|q4] [--max-tokens 128] [--temp 0.0] [--raw] [--stats]
      Run standalone zero-PCIe GPU inference directly from VRAM.

  chat <model.gltb> [--device <query>] [--ctx 4096] [--kv fp16|q4] [--system "<text>"] [--temp 0.0] [--top-p 0.95] [--top-k 40] [--max-tokens 512] [--stats]
      Interactive multi-turn REPL reusing the in-VRAM KV cache across turns (/reset, /clear, /exit, /quit).

  serve <model.gltb> [--host 127.0.0.1] [--port 8080] [--device <query>] [--ctx 4096] [--kv fp16|q4] [--max-tokens 512] [--api-key <token>] [--cors-origin <origins|*>]
      Start an OpenAI-compatible HTTP server (/health, /v1/models, /v1/chat/completions) with KV prefix reuse.
      Env fallbacks: GLACIER_API_KEY, GLACIER_CORS_ORIGIN.
""");
    }

    private static int RunDevices(string[] args)
    {
        if (!ValidateCommandArgs("devices", args, DevicesValuelessFlags, DevicesValueFlags, maxPositionals: 0))
            return 1;

        var devices = D3D12ComputeDevice.EnumerateDevices();
        if (devices.Count == 0)
        {
            Console.WriteLine("No hardware Direct3D 12 compute adapters found.");
            return 0;
        }

        foreach (var d in devices)
        {
            string kind = d.IsUnifiedMemoryApu ? "Unified Memory APU" : "Discrete GPU";
            Console.WriteLine(
                $"[{d.AdapterIndex}] {d.Name} ({kind}) | Dedicated={FormatMiB(d.DedicatedVideoMemory)} | " +
                $"Shared={FormatMiB(d.SharedSystemMemory)} | LiveBudget={FormatMiB(d.LiveLocalBudget)} | " +
                $"Usable={FormatMiB(d.UsableBudgetBytes)}");
        }
        return 0;
    }

    private static int RunConvert(string[] args)
    {
        if (!ValidateCommandArgs("convert", args, ConvertValuelessFlags, ConvertValueFlags, maxPositionals: 0))
            return 1;

        string? input = GetArg(args, "--input", "-i");
        string? output = GetArg(args, "--output", "-o");
        if (string.IsNullOrEmpty(input) || string.IsNullOrEmpty(output))
        {
            Console.Error.WriteLine("convert requires --input and --output.");
            return 1;
        }

        bool embedQ4 = HasFlag(args, "--embed-q4");
        bool headQ4 = HasFlag(args, "--head-q4");
        var embedKind = embedQ4 ? GltbTensorKind.Q4_0Aligned : GltbTensorKind.Q8_0Aligned;
        var headKind = headQ4 ? GltbTensorKind.Q4_0Aligned : GltbTensorKind.Q8_0Aligned;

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

    private static int RunInspect(string[] args)
    {
        if (!ValidateCommandArgs("inspect", args, InspectValuelessFlags, InspectValueFlags, maxPositionals: 1))
            return 1;

        string? path = GetPositionalArg(args, InspectValuelessFlags);
        if (string.IsNullOrEmpty(path))
        {
            Console.Error.WriteLine("inspect requires <model.gltb>.");
            return 1;
        }

        int ctx = GetInt(args, "--ctx", 4096);
        if (ctx <= 0)
        {
            Console.Error.WriteLine($"Invalid --ctx value: {ctx}. Must be > 0.");
            return 1;
        }
        KvCacheMode kv = ParseKvMode(GetArg(args, "--kv"));

        using var reader = new GltbReader(path);
        var c = reader.Config;
        Console.WriteLine($"Model: {c.ModelName} | Arch={c.Architecture} | Layers={c.NumLayers} | Hidden={c.HiddenSize} | Interm={c.IntermediateSize}");
        Console.WriteLine($"Heads={c.NumAttentionHeads}/{c.NumKeyValueHeads} (headDim={c.HeadDim}) | Vocab={c.VocabSize} | RoPE={c.RopeLayout} theta={c.RopeTheta}");
        Console.WriteLine($"Quant: targetBPW={c.TargetBpw:F4} actualBodyBPW={c.ActualBodyBpw:F4} | Embed={c.EmbedQuantKind} | Head={c.LmHeadQuantKind} | Tied={c.TiedEmbeddings}");
        Console.WriteLine($"Tensors: {reader.Tensors.Count} | FileSize={FormatMiB((ulong)new FileInfo(path).Length)}");

        var devices = D3D12ComputeDevice.EnumerateDevices();
        foreach (var d in devices)
        {
            var est = VramBudgetGuard.EstimateRequirements(c, reader.Tensors, d, ctx, kv);
            Console.WriteLine(
                $"  -> [{d.AdapterIndex}] {d.Name}: req={FormatMiB(est.TotalRequiredBytes)} " +
                $"(body={FormatMiB(est.BodyWeightsBytes)}, emb+head={FormatMiB(est.EmbedAndHeadBytes)}, kv={FormatMiB(est.KvCacheBytes)}) " +
                $"/ usable={FormatMiB(est.UsableBudgetBytes)} => {(est.FitsInBudget ? "FITS" : "OVER")} (maxCtx~{est.RecommendedMaxContext})");
        }
        return 0;
    }

    private static int RunBench(string[] args)
    {
        if (!ValidateCommandArgs("bench", args, BenchValuelessFlags, BenchValueFlags, maxPositionals: 0))
            return 1;

        string? deviceQuery = GetArg(args, "--device", "-d");
        int rows = GetInt(args, "--rows", 4096);
        int cols = GetInt(args, "--cols", 14336);
        double bpw = GetDouble(args, "--bpw", 0.65);
        int iters = GetInt(args, "--iters", 200);
        bool residual = GetBool(args, "--residual", true);
        int admmIters = GetInt(args, "--admm", 0);
        int itqIters = GetInt(args, "--itq", 10);
        bool runEncode = HasFlag(args, "--encode");

        if (admmIters < 0)
        {
            Console.Error.WriteLine($"Invalid --admm value: {admmIters}. Must be >= 0.");
            return 1;
        }
        if (itqIters < 0)
        {
            Console.Error.WriteLine($"Invalid --itq value: {itqIters}. Must be >= 0.");
            return 1;
        }

        if (rows <= 0)
        {
            Console.Error.WriteLine($"Invalid --rows value: {rows}. Must be > 0.");
            return 1;
        }
        if (cols <= 0)
        {
            Console.Error.WriteLine($"Invalid --cols value: {cols}. Must be > 0.");
            return 1;
        }
        if (!double.IsFinite(bpw) || bpw <= 0.0 || bpw > 8.0)
        {
            Console.Error.WriteLine($"Invalid --bpw value: {FormatNumber(bpw)}. Must be finite and in (0, 8.0].");
            return 1;
        }
        if (iters < 0)
        {
            Console.Error.WriteLine($"Invalid --iters value: {iters}. Must be >= 0.");
            return 1;
        }

        using var backend = new D3D12LittleBitBackend(deviceQuery);
        Console.WriteLine($"Benchmarking on [{backend.DeviceDescriptor.AdapterIndex}] {backend.DeviceDescriptor.Name}");
        Console.WriteLine($"Shape={rows}x{cols}, targetBPW={bpw:F3}, residual={residual}, iters={iters}");

        var rng = new Random(123);
        float[] x = new float[cols];
        for (int j = 0; j < cols; j++)
            x[j] = (float)(rng.NextDouble() * 2.0 - 1.0);

        int rank = LittleBit2Quantizer.ComputeRankForBpw(rows, cols, bpw, residual);
        LittleBit2Tensor tensor;
        double encodeMs = 0.0;

        if (runEncode)
        {
            float[] w = new float[checked(rows * cols)];
            for (int i = 0; i < w.Length; i++)
                w[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.02f;

            var swEnc = Stopwatch.StartNew();
            using (var encoder = new LittleBit2GpuEncoder(backend))
            {
                var (encoded, _) = encoder.EncodeMatrix("bench.weight", w, rows, cols, new EncoderOptions
                {
                    TargetBpw = bpw,
                    ExplicitRank = rank,
                    UseResidualCompensation = residual,
                    JointItqIterations = itqIters,
                    AdmmIterations = admmIters,
                    SvdOversampling = rank > 6144 ? 0 : 8,
                    UseFastGpuPolarSqrtInit = rank > 6144,
                    CalibrationAlpha = 0.0f,
                    UseGpu = true
                });
                tensor = encoded;
            }
            swEnc.Stop();
            encodeMs = swEnc.Elapsed.TotalMilliseconds;
        }
        else
        {
            tensor = CreateSyntheticBenchTensor(rows, cols, rank, residual, rng);
        }

        float[] cpuY = new float[rows];
        LittleBit2Quantizer.MatVecMul(tensor, x, cpuY);

        var (dMatBuf, dMat) = backend.UploadStandaloneMatrix(tensor);
        using (dMatBuf)
        using (var dX = backend.UploadFloatBuffer(x))
        using (var dZ = backend.CreateBuffer((ulong)rank * sizeof(float)))
        using (var dY = backend.CreateBuffer((ulong)rows * sizeof(float)))
        {
            backend.BeginCommandList();
            backend.DispatchLtb2MatVec(dMat, dX, dZ, dY);
            backend.EndAndSubmit(wait: true);

            float[] gpuY = new float[rows];
            backend.DownloadFloats(dY, gpuY);
            float maxDiff = 0.0f;
            for (int i = 0; i < rows; i++)
                maxDiff = Math.Max(maxDiff, Math.Abs(cpuY[i] - gpuY[i]));

            for (int wIt = 0; wIt < 10; wIt++)
            {
                backend.BeginCommandList();
                backend.DispatchLtb2MatVec(dMat, dX, dZ, dY);
                backend.EndAndSubmit(wait: true);
            }

            var swBatched = Stopwatch.StartNew();
            backend.BeginCommandList();
            for (int it = 0; it < iters; it++)
            {
                backend.DispatchLtb2MatVec(dMat, dX, dZ, dY);
                backend.Barrier();
            }
            backend.EndAndSubmit(wait: true);
            swBatched.Stop();

            double usPerMatVec = swBatched.Elapsed.TotalMicroseconds / iters;
            double fp16Bytes = (double)rows * cols * 2.0;
            double packedBytes = tensor.CompressedByteSize;
            double effectiveBwGBs = (fp16Bytes / (usPerMatVec * 1e-6)) / 1e9;
            double actualBwGBs = (packedBytes / (usPerMatVec * 1e-6)) / 1e9;

            Console.WriteLine(
                $"Result: rank={tensor.Primary.Rank}/{(tensor.Residual?.Rank ?? 0)}, actualBPW={tensor.EffectiveBitsPerWeight:F4}, " +
                $"packed={packedBytes / (1024.0 * 1024.0):F2} MiB (vs FP16 {fp16Bytes / (1024.0 * 1024.0):F2} MiB, {fp16Bytes / packedBytes:F1}x smaller)" +
                (runEncode ? $", encode={encodeMs:F0} ms" : ""));
            Console.WriteLine(
                $"KernelLatency={usPerMatVec:F1} us/op | Parity maxDiff={maxDiff:E2} | " +
                $"PhysicalBW={actualBwGBs:F1} GB/s | FP16-EquivBW={effectiveBwGBs:F1} GB/s");
        }
        return 0;
    }

    private static LittleBit2Tensor CreateSyntheticBenchTensor(int rows, int cols, int rank, bool residual, Random rng)
    {
        LittleBit2Path MakePath()
        {
            int uStride = (rank + 63) >> 6;
            int vStride = (cols + 63) >> 6;
            ulong[] uBits = new ulong[checked(rows * uStride)];
            ulong[] vBits = new ulong[checked(rank * vStride)];
            for (int i = 0; i < uBits.Length; i++) uBits[i] = ((ulong)(uint)rng.Next() << 32) | (uint)rng.Next();
            for (int i = 0; i < vBits.Length; i++) vBits[i] = ((ulong)(uint)rng.Next() << 32) | (uint)rng.Next();
            Half[] h = new Half[rows];
            Half[] g = new Half[cols];
            Half[] ell = new Half[rank];
            for (int i = 0; i < rows; i++) h[i] = (Half)(0.01f + (float)rng.NextDouble() * 0.02f);
            for (int j = 0; j < cols; j++) g[j] = (Half)(0.01f + (float)rng.NextDouble() * 0.02f);
            for (int k = 0; k < rank; k++) ell[k] = (Half)(0.01f + (float)rng.NextDouble() * 0.02f);
            return new LittleBit2Path(rows, cols, rank, uBits, vBits, h, g, ell);
        }

        return new LittleBit2Tensor(rows, cols, MakePath(), residual ? MakePath() : null);
    }

    private static int RunGenerate(string[] args)
    {
        if (!ValidateCommandArgs("run", args, RunValuelessFlags, RunValueFlags, maxPositionals: 1))
            return 1;

        string? modelPath = GetPositionalArg(args, RunValuelessFlags);
        if (string.IsNullOrEmpty(modelPath))
        {
            Console.Error.WriteLine("run requires <model.gltb>.");
            return 1;
        }

        string? prompt = GetArg(args, "--prompt", "-p");
        if (string.IsNullOrEmpty(prompt))
        {
            Console.Error.WriteLine("run requires --prompt.");
            return 1;
        }

        string? systemPrompt = GetArg(args, "--system");
        string? deviceQuery = GetArg(args, "--device", "-d");
        int ctx = GetInt(args, "--ctx", 2048);
        KvCacheMode kv = ParseKvMode(GetArg(args, "--kv"));
        int maxTokens = GetInt(args, "--max-tokens", 128);
        float temp = (float)GetDouble(args, "--temp", 0.0);
        bool raw = HasFlag(args, "--raw");

        if (ctx <= 0)
        {
            Console.Error.WriteLine($"Invalid --ctx value: {ctx}. Must be > 0.");
            return 1;
        }
        if (maxTokens < 0)
        {
            Console.Error.WriteLine($"Invalid --max-tokens value: {maxTokens}. Must be >= 0.");
            return 1;
        }
        if (!float.IsFinite(temp) || temp < 0.0f)
        {
            Console.Error.WriteLine($"Invalid --temp value: {FormatNumber(temp)}. Must be finite and >= 0.");
            return 1;
        }

        using var runner = GltbGpuRunner.Load(modelPath, deviceQuery, ctx, kv);
        Console.WriteLine(
            $"Loaded {runner.Config.ModelName} on [{runner.DeviceDescriptor.AdapterIndex}] {runner.DeviceDescriptor.Name} | " +
            $"VRAM={FormatMiB(runner.VramEstimate.TotalRequiredBytes)} / {FormatMiB(runner.VramEstimate.UsableBudgetBytes)} | KV={kv}");

        string finalPrompt = raw ? prompt : runner.Tokenizer.FormatChatPrompt(prompt, systemPrompt);
        var (_, stats) = runner.Generate(
            finalPrompt,
            new GenerationOptions { MaxTokens = maxTokens, Temperature = temp },
            tok => Console.Write(tok));

        Console.WriteLine();
        Console.WriteLine(
            $"[Stats] prompt={stats.PromptTokens} toks ({stats.PrefillTokensPerSec:F1} tok/s), " +
            $"decode={stats.GeneratedTokens} toks ({stats.DecodeTokensPerSec:F1} tok/s)");
        return 0;
    }

    private static int RunChat(string[] args)
    {
        if (!ValidateCommandArgs("chat", args, ChatValuelessFlags, ChatValueFlags, maxPositionals: 1))
            return 1;

        string? modelPath = GetPositionalArg(args, ChatValuelessFlags);
        if (string.IsNullOrEmpty(modelPath))
        {
            Console.Error.WriteLine("chat requires <model.gltb>.");
            return 1;
        }
        if (!File.Exists(modelPath))
        {
            Console.Error.WriteLine($"Model file not found: '{modelPath}'.");
            return 1;
        }

        string? deviceQuery = GetArg(args, "--device", "-d");
        int ctx = GetInt(args, "--ctx", 4096);
        if (ctx <= 0)
        {
            Console.Error.WriteLine($"Invalid --ctx value: {ctx}. Must be > 0.");
            return 1;
        }
        KvCacheMode kv = ParseKvMode(GetArg(args, "--kv"));
        string? systemPrompt = GetArg(args, "--system");
        float temp = (float)GetDouble(args, "--temp", 0.0);
        float topP = (float)GetDouble(args, "--top-p", 0.95);
        int topK = GetInt(args, "--top-k", 40);
        float repPenalty = (float)GetDouble(args, "--rep-penalty", 1.05);
        int maxTokens = GetInt(args, "--max-tokens", 512);
        int seed = GetInt(args, "--seed", 42);
        bool showStats = HasFlag(args, "--stats");

        if (maxTokens <= 0)
        {
            Console.Error.WriteLine($"Invalid --max-tokens value: {maxTokens}. Must be > 0.");
            return 1;
        }
        if (!float.IsFinite(temp) || temp < 0.0f)
        {
            Console.Error.WriteLine($"Invalid --temp value: {FormatNumber(temp)}. Must be finite and >= 0.");
            return 1;
        }
        if (!float.IsFinite(topP) || topP <= 0.0f || topP > 1.0f)
        {
            Console.Error.WriteLine($"Invalid --top-p value: {FormatNumber(topP)}. Must be finite and in (0, 1].");
            return 1;
        }
        if (topK < 0)
        {
            Console.Error.WriteLine($"Invalid --top-k value: {topK}. Must be >= 0.");
            return 1;
        }
        if (!float.IsFinite(repPenalty) || repPenalty <= 0.0f)
        {
            Console.Error.WriteLine($"Invalid --rep-penalty value: {FormatNumber(repPenalty)}. Must be finite and > 0.");
            return 1;
        }

        try
        {
            Console.OutputEncoding = Encoding.UTF8;
        }
        catch (Exception ex) when (ex is IOException or System.Security.SecurityException)
        {
            // Headless or redirected stdout handles may reject OutputEncoding changes.
            Debug.WriteLine($"Console.OutputEncoding skipped: {ex.Message}");
        }

        using var runner = GltbGpuRunner.Load(modelPath, deviceQuery, ctx, kv);
        var session = new GltbChatSession(runner, systemPrompt);
        var genOpts = new ChatGenerationOptions
        {
            MaxTokens = maxTokens,
            Temperature = temp,
            TopP = topP,
            TopK = topK,
            RepetitionPenalty = repPenalty,
            Seed = seed
        };

        Console.Error.WriteLine(
            $"Loaded {runner.Config.ModelName} on [{runner.DeviceDescriptor.AdapterIndex}] {runner.DeviceDescriptor.Name} | " +
            $"VRAM={FormatMiB(runner.VramEstimate.TotalRequiredBytes)} / {FormatMiB(runner.VramEstimate.UsableBudgetBytes)} | " +
            $"KV={kv} | Ctx={runner.MaxContextLength} | Template={runner.Tokenizer.TemplateKind}");
        Console.Error.WriteLine("Interactive chat ready. Commands: /reset, /clear, /exit, /quit");

        int turn = 0;
        while (true)
        {
            if (!Console.IsInputRedirected)
            {
                Console.Error.Write("> ");
                Console.Error.Flush();
            }

            string? line = Console.In.ReadLine();
            if (line == null)
                return 0;

            string trimmed = line.Trim();
            if (trimmed.Length == 0)
                continue;

            if (trimmed.Equals("/exit", StringComparison.OrdinalIgnoreCase) ||
                trimmed.Equals("/quit", StringComparison.OrdinalIgnoreCase))
            {
                return 0;
            }

            if (trimmed.Equals("/reset", StringComparison.OrdinalIgnoreCase) ||
                trimmed.Equals("/clear", StringComparison.OrdinalIgnoreCase))
            {
                session.Reset();
                Console.Error.WriteLine("[KV cache reset]");
                continue;
            }

            try
            {
                turn++;
                ChatTurnResult res = session.SendUserMessage(line, genOpts, tok =>
                {
                    Console.Out.Write(tok);
                    Console.Out.Flush();
                });
                Console.Out.WriteLine();
                Console.Out.Flush();

                ChatTurnStats s = res.Stats;
                string extra = showStats
                    ? $" prefill_tok_s={s.PrefillTokensPerSec:F1} total_prompt={s.TotalPromptTokens} finish={s.FinishReason}"
                    : "";
                Console.Error.WriteLine(
                    $"[Turn {turn}] kv_pos={s.CurrentKvPos} prompt_tokens={s.PromptTokensEvaluated} " +
                    $"cached_tokens={s.ReusedKvTokens} prefill_ms={s.PrefillMs:F1} decode_tokens={s.GeneratedTokens} " +
                    $"decode_tok_s={s.DecodeTokensPerSec:F1}{extra}");
            }
            catch (InvalidOperationException ex)
            {
                Console.Error.WriteLine($"[Context limit] {ex.Message}");
            }
        }
    }

    private static int RunServe(string[] args)
    {
        if (!ValidateCommandArgs("serve", args, ServeValuelessFlags, ServeValueFlags, maxPositionals: 1))
            return 1;

        string? modelPath = GetPositionalArg(args, ServeValuelessFlags);
        if (string.IsNullOrEmpty(modelPath))
        {
            Console.Error.WriteLine("serve requires <model.gltb>.");
            return 1;
        }
        if (!File.Exists(modelPath))
        {
            Console.Error.WriteLine($"Model file not found: '{modelPath}'.");
            return 1;
        }

        string host = GetArg(args, "--host") ?? "127.0.0.1";
        int port = GetInt(args, "--port", 8080);
        if (port < 0 || port > 65535)
        {
            Console.Error.WriteLine($"Invalid --port value: {port}. Must be in [0, 65535].");
            return 1;
        }

        string? deviceQuery = GetArg(args, "--device", "-d");
        int ctx = GetInt(args, "--ctx", 4096);
        if (ctx <= 0)
        {
            Console.Error.WriteLine($"Invalid --ctx value: {ctx}. Must be > 0.");
            return 1;
        }
        KvCacheMode kv = ParseKvMode(GetArg(args, "--kv"));
        int maxTokens = GetInt(args, "--max-tokens", 512);
        string? systemPrompt = GetArg(args, "--system");
        string? apiKey = GetArg(args, "--api-key") ?? Environment.GetEnvironmentVariable("GLACIER_API_KEY");
        string? corsOrigin = GetArg(args, "--cors-origin") ?? Environment.GetEnvironmentVariable("GLACIER_CORS_ORIGIN");

        if (maxTokens <= 0)
        {
            Console.Error.WriteLine($"Invalid --max-tokens value: {maxTokens}. Must be > 0.");
            return 1;
        }

        using var runner = GltbGpuRunner.Load(modelPath, deviceQuery, ctx, kv);
        var session = new GltbChatSession(runner, systemPrompt);
        string modelId = string.IsNullOrWhiteSpace(runner.Config.ModelName)
            ? Path.GetFileNameWithoutExtension(modelPath)
            : runner.Config.ModelName;

        Console.Error.WriteLine(
            $"Loaded {modelId} on [{runner.DeviceDescriptor.AdapterIndex}] {runner.DeviceDescriptor.Name} | " +
            $"VRAM={FormatMiB(runner.VramEstimate.TotalRequiredBytes)} / {FormatMiB(runner.VramEstimate.UsableBudgetBytes)} | " +
            $"KV={kv} | Ctx={runner.MaxContextLength}");

        using var server = new OpenAiServer(session, modelId, host, port, maxTokens, apiKey, corsOrigin);
        using var cts = new CancellationTokenSource();
        ConsoleCancelEventHandler handler = (_, e) =>
        {
            e.Cancel = true;
            cts.Cancel();
        };
        Console.CancelKeyPress += handler;
        try
        {
            server.RunAsync(cts.Token).GetAwaiter().GetResult();
        }
        finally
        {
            Console.CancelKeyPress -= handler;
        }
        return 0;
    }

    private static KvCacheMode ParseKvMode(string? s)
    {
        if (string.IsNullOrWhiteSpace(s))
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

    private static string? GetPositionalArg(string[] args, IReadOnlySet<string> valuelessFlags)
    {
        for (int i = 0; i < args.Length; i++)
        {
            string a = args[i];
            if (a.StartsWith('-'))
            {
                if (!a.Contains('=', StringComparison.Ordinal) && !valuelessFlags.Contains(a) && i + 1 < args.Length)
                    i++;
                continue;
            }
            return a;
        }
        return null;
    }

    private static readonly HashSet<string> AllProgramValueFlags = BuildAllProgramValueFlags();

    private static HashSet<string> BuildAllProgramValueFlags()
    {
        var all = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        all.UnionWith(DevicesValueFlags);
        all.UnionWith(ConvertValueFlags);
        all.UnionWith(InspectValueFlags);
        all.UnionWith(BenchValueFlags);
        all.UnionWith(RunValueFlags);
        all.UnionWith(ChatValueFlags);
        all.UnionWith(ServeValueFlags);
        all.UnionWith(R2Commands.EncodeValueFlags);
        all.UnionWith(R2Commands.QatValueFlags);
        all.UnionWith(R2Commands.EvalValueFlags);
        return all;
    }

    private static IReadOnlySet<string>? GetCommandValueFlags(string cmd) => cmd switch
    {
        "devices" => DevicesValueFlags,
        "convert" => ConvertValueFlags,
        "encode" => R2Commands.EncodeValueFlags,
        "qat-train" => R2Commands.QatValueFlags,
        "eval" => R2Commands.EvalValueFlags,
        "inspect" => InspectValueFlags,
        "bench" => BenchValueFlags,
        "run" => RunValueFlags,
        "chat" => ChatValueFlags,
        "serve" => ServeValueFlags,
        _ => null
    };

    private static string? GetArg(string[] args, string flag, string? shortFlag = null, IReadOnlySet<string>? valueFlags = null)
    {
        valueFlags ??= AllProgramValueFlags;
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
        valueFlags ??= AllProgramValueFlags;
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
}
