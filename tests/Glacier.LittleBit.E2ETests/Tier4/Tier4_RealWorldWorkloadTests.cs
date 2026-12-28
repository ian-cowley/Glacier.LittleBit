using System.Globalization;
using System.Net;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Glacier.LittleBit.E2ETests.Harness;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.LittleBit.E2ETests.Tier4;

[Collection(GpuAndBuildSerialCollection.Name)]
public sealed partial class Tier4_RealWorldWorkloadTests
{
    private readonly ITestOutputHelper _output;

    public Tier4_RealWorldWorkloadTests(ITestOutputHelper output) => _output = output;
    private static void AssertNoCrashOrCorruption(ProcessResult res)
    {
        Assert.False(res.TimedOut, $"Workload timed out:\n{res.CombinedOutput}");
        Assert.DoesNotContain("DXGI_ERROR", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("Unhandled exception", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("NaN", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("Infinity", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
    }

    private static double ExtractPerplexity(string output)
    {
        Match m = PerplexityRegex().Match(output);
        Assert.True(m.Success, $"Expected perplexity value in eval output:\n{output}");
        return double.Parse(m.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture);
    }

    private static double? TryParseReconstructionError(string output)
    {
        Match m = ReconErrorRegex().Match(output);
        if (m.Success && double.TryParse(m.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out double val))
        {
            return val;
        }
        return null;
    }

    [GeneratedRegex(@"(?:ppl|perplexity)\s*[:=]\s*(?:GLTB\s*=\s*)?([0-9]+(?:\.[0-9]+)?)", RegexOptions.IgnoreCase)]
    private static partial Regex PerplexityRegex();

    [GeneratedRegex(@"(?:relErr|reconErr|mse|frobenius)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)", RegexOptions.IgnoreCase)]
    private static partial Regex ReconErrorRegex();

    [Fact]
    [Trait("Category", "Tier4")]
    [Trait("Feature", "F1")]
    [Trait("Feature", "F2")]
    [Trait("Feature", "F3")]
    [Trait("Feature", "F10")]
    [Trait("Feature", "F11")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T4_01_InteractiveMultiTurnCodingAndRefactoringSession_Chat()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Coherent_4B_Gltb, "Coherent 4B Instruct .gltb");
        const string stdin =
            "Write a minimal C# class named GlacierLruCache<TKey, TValue> with Get and Put.\n" +
            "Add a TryRemove(TKey key) method to GlacierLruCache.\n" +
            "Write one short xUnit Fact test for GlacierLruCache.TryRemove.\n" +
            "/reset\n" +
            "Explain the TCP 3-way handshake in two sentences.\n" +
            "/exit\n";

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["chat", model, "--device", E2EConfig.Rtx4060Query, "--ctx", "4096", "--kv", "q4", "--system", "You are an expert C# developer.", "--max-tokens", "96", "--temp", "0.0", "--stats"],
            stdinText: stdin,
            timeout: TimeSpan.FromMinutes(4));

        Assert.Equal(0, res.ExitCode);
        AssertNoCrashOrCorruption(res);

        Assert.Contains("GlacierLruCache", res.StdOut, StringComparison.Ordinal);
        Assert.Contains("TryRemove", res.StdOut, StringComparison.Ordinal);
        Assert.DoesNotContain("kv_pos=", res.StdOut, StringComparison.OrdinalIgnoreCase);

        IReadOnlyList<ChatTurnStats> turns = ProcessRunner.ParseChatTurns(res.StdErr);
        Assert.True(turns.Count >= 4, $"Expected >= 4 turn diagnostics on stderr:\n{res.StdErr}");
        Assert.True(turns[1].KvPos > turns[0].KvPos && turns[2].KvPos > turns[1].KvPos);
        Assert.True(turns[3].KvPos < turns[2].KvPos, "Expected kv_pos reset after /reset.");

        await ProcessRunner.AssertInspectRtx4060FitsAsync(model, ctx: 4096, kvMode: "q4");

        CliTelemetrySnapshot telemetry = ProcessRunner.ParseTelemetry(res.CombinedOutput);
        if (telemetry.VramUsedMiB.HasValue)
        {
            Assert.True(
                telemetry.VramUsedMiB.Value is > 0 and <= E2EConfig.Rtx4060UsableVramMiB,
                $"Chat runtime VRAM {telemetry.VramUsedMiB.Value:F1} MiB exceeded {E2EConfig.Rtx4060UsableVramMiB:F1} MiB.");
        }
    }

    [Fact]
    [Trait("Category", "Tier4")]
    [Trait("Feature", "F1")]
    [Trait("Feature", "F2")]
    [Trait("Feature", "F3")]
    [Trait("Feature", "F10")]
    [Trait("Feature", "F11")]
    [Trait("Feature", "F12")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T4_02_OpenAiHttpClientMultiTurnReasoningService_Serve()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Coherent_4B_Gltb, "Coherent 4B Instruct .gltb");
        using var tmp = new TempDirectoryScope("glacier_t4_02_");
        string pubDir = tmp.FilePath("aot");

        ProcessResult pub = await ProcessRunner.RunProcessAsync(
            "dotnet",
            ["publish", E2EConfig.LittleBitCliProjectPath, "-c", "Release", "-r", "win-x64", "-p:PublishAot=true", "--disable-build-servers", "-o", pubDir],
            timeout: TimeSpan.FromMinutes(10),
            useBuildLock: true);
        Assert.Equal(0, pub.ExitCode);

        string aotExe = Path.Combine(pubDir, "glacier-lbit.exe");
        await ProcessRunner.AssertInspectRtx4060FitsAsync(model, ctx: 2048, kvMode: "q4", executableOverride: aotExe);

        await using OpenAiHttpClient client = await OpenAiHttpClient.StartServerAsync(
            model,
            ["--device", E2EConfig.Rtx4060Query, "--ctx", "2048", "--kv", "q4"],
            executableOverride: aotExe);

        (HttpStatusCode hStatus, JsonObject? hBody, _) = await client.GetJsonAsync("/health");
        Assert.Equal(HttpStatusCode.OK, hStatus);
        Assert.Equal("ok", hBody?["status"]?.GetValue<string>());

        (HttpStatusCode mStatus, JsonObject? mBody, _) = await client.GetJsonAsync("/v1/models");
        Assert.Equal(HttpStatusCode.OK, mStatus);
        Assert.Equal("list", mBody?["object"]?.GetValue<string>());

        var history = new List<object>
        {
            new { role = "user", content = "Our team name is FALCON-88. Please repeat it back to confirm." }
        };

        string[] followUps =
        [
            "Remember the budget cap is 6804 MiB. Acknowledge.",
            "What is our team name?",
            "What is the budget cap in MiB?"
        ];

        (HttpStatusCode s0, JsonObject? b0, _) = await client.PostChatCompletionsAsync(new
        {
            model = "coherent-4b",
            messages = history,
            max_tokens = 24,
            temperature = 0.0
        });
        Assert.Equal(HttpStatusCode.OK, s0);
        string a0 = b0!["choices"]![0]!["message"]!["content"]!.GetValue<string>();
        Assert.DoesNotContain("I'm sorry", a0, StringComparison.OrdinalIgnoreCase);
        history.Add(new { role = "assistant", content = a0 });

        string lastReply = a0;
        foreach (string q in followUps)
        {
            history.Add(new { role = "user", content = q });
            (HttpStatusCode st, JsonObject? body, _) = await client.PostChatCompletionsAsync(new
            {
                model = "coherent-4b",
                messages = history,
                max_tokens = 24,
                temperature = 0.0
            });
            Assert.Equal(HttpStatusCode.OK, st);
            lastReply = body!["choices"]![0]!["message"]!["content"]!.GetValue<string>();
            Assert.DoesNotContain("I'm sorry", lastReply, StringComparison.OrdinalIgnoreCase);
            history.Add(new { role = "assistant", content = lastReply });
        }

        Assert.Contains("6804", lastReply, StringComparison.OrdinalIgnoreCase);

        // Branched prefix conversation
        (HttpStatusCode sBranch, JsonObject? bBranch, _) = await client.PostChatCompletionsAsync(new
        {
            model = "coherent-4b",
            messages = new object[]
            {
                new { role = "user", content = "Our team name is FALCON-88. Please repeat it back to confirm." },
                new { role = "assistant", content = a0 },
                new { role = "user", content = "Repeat our team name only." }
            },
            max_tokens = 16,
            temperature = 0.0
        });
        Assert.Equal(HttpStatusCode.OK, sBranch);
        string branchReply = bBranch!["choices"]![0]!["message"]!["content"]!.GetValue<string>();
        Assert.Contains("FALCON-88", branchReply, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("I'm sorry", branchReply, StringComparison.OrdinalIgnoreCase);

        // Invalid JSON resilience check
        (HttpStatusCode badStatus, _) = await client.PostRawJsonAsync("/v1/chat/completions", "{bad_json");
        Assert.Equal(HttpStatusCode.BadRequest, badStatus);

        (HttpStatusCode postBadHealth, _, _) = await client.GetJsonAsync("/health");
        Assert.Equal(HttpStatusCode.OK, postBadHealth);

        CliTelemetrySnapshot serverTelemetry = ProcessRunner.ParseTelemetry(client.ServerStdErr + "\n" + client.ServerStdOut);
        if (serverTelemetry.VramUsedMiB.HasValue)
        {
            Assert.True(
                serverTelemetry.VramUsedMiB.Value is > 0 and <= E2EConfig.Rtx4060UsableVramMiB,
                $"Serve runtime VRAM {serverTelemetry.VramUsedMiB.Value:F1} MiB exceeded {E2EConfig.Rtx4060UsableVramMiB:F1} MiB.");
        }
    }

    [Fact]
    [Trait("Category", "Tier4")]
    [Trait("Feature", "F7")]
    [Trait("Feature", "F9")]
    [Trait("Feature", "F11")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T4_03_EndToEndPathAInstructCoderPipeline()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t4_03_");
        string ckpt = tmp.FilePath("pathA_ckpt");
        string gltb = tmp.FilePath("pathA_4b.gltb");

        ProcessResult train = await ProcessRunner.RunCliAsync(
            ["qat-train", src, ckpt, "--steps", "10", "--bpw", "1.0"],
            timeout: TimeSpan.FromMinutes(10));
        Assert.Equal(0, train.ExitCode);
        AssertNoCrashOrCorruption(train);

        ProcessResult conv = await ProcessRunner.RunCliAsync(
            ["convert", "--input", ckpt, "--output", gltb],
            timeout: TimeSpan.FromMinutes(5));
        Assert.Equal(0, conv.ExitCode);

        ProcessResult inspect = await ProcessRunner.RunCliAsync(["inspect", gltb, "--ctx", "2048", "--kv", "q4"]);
        Assert.Equal(0, inspect.ExitCode);
        Assert.Contains("FITS", inspect.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("OOM", inspect.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("exceed", inspect.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        InspectGpuFit fit = ProcessRunner.ParseInspectRtx4060Vram(inspect.CombinedOutput);
        Assert.True(
            fit.Fits && fit.RequiredMiB is > 0 and <= E2EConfig.Rtx4060UsableVramMiB,
            $"RTX 4060 inspect VRAM fit failed: req={fit.RequiredMiB:F1} MiB, usable={fit.UsableMiB:F1} MiB, fits={fit.Fits}");

        ProcessResult evalCoding = await ProcessRunner.RunCliAsync(
            ["eval", gltb, "--source", src, "--suite", "coding", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(10));
        ProcessResult evalInstruct = await ProcessRunner.RunCliAsync(
            ["eval", gltb, "--source", src, "--suite", "instruct", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(10));
        Assert.Equal(0, evalCoding.ExitCode);
        Assert.Equal(0, evalInstruct.ExitCode);
        double codingMetric = ProcessRunner.ExtractEvalMetric(evalCoding.CombinedOutput, "coding");
        double instructMetric = ProcessRunner.ExtractEvalMetric(evalInstruct.CombinedOutput, "instruct");
        Assert.True(double.IsFinite(codingMetric));
        Assert.True(double.IsFinite(instructMetric));
        _output.WriteLine($"T4_03 Path A: qat_elapsed={train.Elapsed.TotalSeconds:F2}s, reqMiB={fit.RequiredMiB:F1}, coding={codingMetric:F4}, instruct={instructMetric:F4}");

        ProcessResult chat = await ProcessRunner.RunCliAsync(
            ["chat", gltb, "--device", E2EConfig.Rtx4060Query, "--ctx", "2048", "--kv", "q4", "--max-tokens", "24", "--temp", "0.0", "--stats"],
            stdinText: "Write a C# one-liner to sum an int array.\n/exit\n",
            timeout: TimeSpan.FromMinutes(2));
        Assert.Equal(0, chat.ExitCode);
        AssertNoCrashOrCorruption(chat);

        CliTelemetrySnapshot telemetry = ProcessRunner.ParseTelemetry(chat.CombinedOutput);
        if (telemetry.VramUsedMiB.HasValue)
        {
            Assert.True(
                telemetry.VramUsedMiB.Value is > 0 and <= E2EConfig.Rtx4060UsableVramMiB,
                $"Chat runtime VRAM {telemetry.VramUsedMiB.Value:F1} MiB exceeded {E2EConfig.Rtx4060UsableVramMiB:F1} MiB.");
        }
    }

    [Fact]
    [Trait("Category", "Tier4")]
    [Trait("Feature", "F5")]
    [Trait("Feature", "F6")]
    [Trait("Feature", "F8")]
    [Trait("Feature", "F9")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T4_04_EndToEndPathBZeroShotHybridPipeline()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t4_04_");
        string baseGltb = tmp.FilePath("pathB_sal0.gltb");
        string hybGltb = tmp.FilePath("pathB_hyb.gltb");

        ProcessResult enc0 = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", baseGltb, "--bpw", "0.10", "--salient-ratio", "0.0", "--itq", "2", "--admm", "1", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(15));
        ProcessResult enc2 = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", hybGltb, "--bpw", "0.10", "--salient-ratio", "0.99", "--salient-kind", "q8", "--salient-method", "rms", "--itq", "2", "--admm", "1", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(15));
        Assert.Equal(0, enc0.ExitCode);
        Assert.Equal(0, enc2.ExitCode);

        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(hybGltb);
        Assert.Equal(1u, parsed.Header.Version);
        Assert.Contains(parsed.Tensors, t => t.Kind == GltbBinaryInspector.KindLittleBit2Hybrid && t.SalientBlock is not null);

        ProcessResult eval0 = await ProcessRunner.RunCliAsync(["eval", baseGltb, "--source", src, "--suite", "ppl", "--ctx", "2048", "--kv", "q4", "--device", E2EConfig.Rtx4060Query], timeout: TimeSpan.FromMinutes(10));
        ProcessResult eval2 = await ProcessRunner.RunCliAsync(["eval", hybGltb, "--source", src, "--suite", "ppl", "--ctx", "2048", "--kv", "q4", "--device", E2EConfig.Rtx4060Query], timeout: TimeSpan.FromMinutes(10));
        Assert.Equal(0, eval0.ExitCode);
        Assert.Equal(0, eval2.ExitCode);
        double ppl0 = ExtractPerplexity(eval0.CombinedOutput);
        double ppl2 = ExtractPerplexity(eval2.CombinedOutput);
        Assert.True(ppl2 < ppl0);

        ProcessResult evalCode = await ProcessRunner.RunCliAsync(["eval", hybGltb, "--source", src, "--suite", "coding", "--ctx", "2048", "--kv", "q4", "--device", E2EConfig.Rtx4060Query], timeout: TimeSpan.FromMinutes(10));
        Assert.Equal(0, evalCode.ExitCode);
        double pathBCodingMetric = ProcessRunner.ExtractEvalMetric(evalCode.CombinedOutput, "coding");
        Assert.True(double.IsFinite(pathBCodingMetric));

        await ProcessRunner.AssertInspectRtx4060FitsAsync(hybGltb, ctx: 2048, kvMode: "q4");

        ProcessResult run = await ProcessRunner.RunCliAsync(
            ["run", hybGltb, "--device", E2EConfig.Rtx4060Query, "--ctx", "2048", "--kv", "q4", "--prompt", "Implement binary search in C#:", "--temp", "0.0", "--max-tokens", "48", "--stats", "--raw"]);
        Assert.Equal(0, run.ExitCode);
        AssertNoCrashOrCorruption(run);
        double? runVram = ProcessRunner.ParseTelemetry(run.CombinedOutput).VramUsedMiB;
        Assert.True(runVram is > 0 and <= E2EConfig.Rtx4060UsableVramMiB);
        _output.WriteLine($"T4_04 Path B: enc0={enc0.Elapsed.TotalSeconds:F2}s, enc2={enc2.Elapsed.TotalSeconds:F2}s, ppl0={ppl0:F3}, ppl2={ppl2:F3}, coding={pathBCodingMetric:F4}, vramMiB={runVram:F1}");
    }

    [Fact]
    [Trait("Category", "Tier4")]
    [Trait("Feature", "F5")]
    [Trait("Feature", "F6")]
    [Trait("Feature", "F13")]
    [Trait("Phase", "M4")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T4_05_R4GpuEncoderPerformanceAndReconstructionGate()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t4_05_");
        string gpuGltb = tmp.FilePath("r4_gpu_2l.gltb");
        string cpuGltb = tmp.FilePath("r4_cpu_1l.gltb");

        const int gpuLayers = 2;
        ProcessResult gpuRes = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", gpuGltb, "--bpw", "0.25", "--itq", "2", "--admm", "1", "--device", E2EConfig.Rtx4060Query, "--max-layers", gpuLayers.ToString()],
            timeout: TimeSpan.FromMinutes(6));
        ProcessResult cpuRes = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", cpuGltb, "--bpw", "0.25", "--itq", "2", "--admm", "1", "--device", "cpu", "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(20));

        Assert.Equal(0, gpuRes.ExitCode);
        Assert.Equal(0, cpuRes.ExitCode);
        AssertNoCrashOrCorruption(gpuRes);

        double gpuSecPerLayer = gpuRes.Elapsed.TotalSeconds / gpuLayers;
        double cpuSecPerLayer = cpuRes.Elapsed.TotalSeconds;
        _output.WriteLine($"T4_05 R4: gpu_2l={gpuRes.Elapsed.TotalSeconds:F2}s ({gpuSecPerLayer:F2}s/layer), cpu_1l={cpuSecPerLayer:F2}s ({cpuSecPerLayer:F2}s/layer), speedup={cpuSecPerLayer / gpuSecPerLayer:F2}x");
        Assert.True(
            gpuSecPerLayer < 100.0 && gpuSecPerLayer < E2EConfig.R4BaselineSecondsPerLayer && gpuSecPerLayer < cpuSecPerLayer,
            $"Expected GPU encoder ({gpuSecPerLayer:F2}s/layer) << CPU ({cpuSecPerLayer:F2}s/layer) and baseline ({E2EConfig.R4BaselineSecondsPerLayer}s/layer).");

        GltbInspectionResult gpuParsed = GltbBinaryInspector.Inspect(gpuGltb, validateFloatFiniteness: true);
        GltbInspectionResult cpuParsed = GltbBinaryInspector.Inspect(cpuGltb, validateFloatFiniteness: true);
        Assert.NotEmpty(gpuParsed.Tensors);
        Assert.NotEmpty(cpuParsed.Tensors);
        Assert.True(
            gpuParsed.Tensors.Count > cpuParsed.Tensors.Count,
            $"Expected 2-layer GPU .gltb ({gpuParsed.Tensors.Count} tensors) > 1-layer CPU .gltb ({cpuParsed.Tensors.Count} tensors).");

        var gpuByName = gpuParsed.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        foreach (GltbTensorInfo cpuTensor in cpuParsed.Tensors)
        {
            Assert.True(gpuByName.TryGetValue(cpuTensor.Name, out GltbTensorInfo? gpuTensor),
                $"GPU .gltb missing tensor '{cpuTensor.Name}' present in CPU .gltb.");
            Assert.Equal(cpuTensor.Kind, gpuTensor!.Kind);
            Assert.Equal(cpuTensor.Rows, gpuTensor.Rows);
            Assert.Equal(cpuTensor.Cols, gpuTensor.Cols);
            Assert.Equal(cpuTensor.PrimaryRank, gpuTensor.PrimaryRank);
            Assert.Equal(cpuTensor.ResidualRank, gpuTensor.ResidualRank);
        }

        double? gpuErr = TryParseReconstructionError(gpuRes.CombinedOutput);
        double? cpuErr = TryParseReconstructionError(cpuRes.CombinedOutput);
        if (gpuErr.HasValue && cpuErr.HasValue)
        {
            Assert.True(double.IsFinite(gpuErr.Value) && gpuErr.Value >= 0.0, $"Invalid GPU reconstruction error: {gpuErr.Value}");
            Assert.True(double.IsFinite(cpuErr.Value) && cpuErr.Value >= 0.0, $"Invalid CPU reconstruction error: {cpuErr.Value}");
            if (cpuErr.Value > 0.0)
            {
                double relDelta = Math.Abs(gpuErr.Value - cpuErr.Value) / cpuErr.Value;
                Assert.True(relDelta <= 0.02, $"GPU vs CPU reconstruction error relative delta {relDelta:P2} > 2%.");
            }
            else
            {
                Assert.True(gpuErr.Value <= 1e-6, $"Expected GPU reconstruction error <= 1e-6 when CPU error is 0, got {gpuErr.Value}.");
            }
        }
        else
        {
            string gpu1lGltb = tmp.FilePath("r4_gpu_1l.gltb");
            ProcessResult gpu1lRes = await ProcessRunner.RunCliAsync(
                ["encode", "--input", src, "--output", gpu1lGltb, "--bpw", "0.25", "--itq", "2", "--admm", "1", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
                timeout: TimeSpan.FromMinutes(5));
            Assert.Equal(0, gpu1lRes.ExitCode);

            ProcessResult evalGpu = await ProcessRunner.RunCliAsync(
                ["eval", gpu1lGltb, "--suite", "ppl", "--device", E2EConfig.Rtx4060Query],
                timeout: TimeSpan.FromMinutes(5));
            ProcessResult evalCpu = await ProcessRunner.RunCliAsync(
                ["eval", cpuGltb, "--suite", "ppl", "--device", E2EConfig.Rtx4060Query],
                timeout: TimeSpan.FromMinutes(5));

            Assert.Equal(0, evalGpu.ExitCode);
            Assert.Equal(0, evalCpu.ExitCode);

            double gpuPpl = ExtractPerplexity(evalGpu.CombinedOutput);
            double cpuPpl = ExtractPerplexity(evalCpu.CombinedOutput);
            Assert.True(double.IsFinite(gpuPpl) && gpuPpl > 0.0, $"Non-finite GPU PPL: {gpuPpl}");
            Assert.True(double.IsFinite(cpuPpl) && cpuPpl > 0.0, $"Non-finite CPU PPL: {cpuPpl}");

            double relDelta = Math.Abs(gpuPpl - cpuPpl) / cpuPpl;
            _output.WriteLine($"T4_05 PPL parity: gpuPpl={gpuPpl:F4}, cpuPpl={cpuPpl:F4}, relDelta={relDelta:P3}");
            Assert.True(relDelta <= 0.02, $"GPU vs CPU PPL relative delta {relDelta:P2} > 2% (gpu={gpuPpl:F4}, cpu={cpuPpl:F4}).");
        }
    }

    [Fact]
    [Trait("Category", "Tier4")]
    [Trait("Feature", "F1")]
    [Trait("Feature", "F2")]
    [Trait("Feature", "F3")]
    [Trait("Feature", "F4")]
    [Trait("Feature", "F12")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "RemoteLan")]
    public async Task T4_06_MultiMachineProductionNativeAotBenchmarkSuite()
    {
        string sshWinHost = E2EConfig.RequireSshTarget(E2EConfig.SshWindowsRtx3060Host, "GLACIER_SSH_WIN_HOST", "Windows RTX 3060");
        string sshLinuxHost = E2EConfig.RequireSshTarget(E2EConfig.SshLinux890mHost, "GLACIER_SSH_LINUX_HOST", "Linux AMD 890M");
        string m8b = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Gltb, "Qwen3-8B .gltb");
        string m8bq4 = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Q4eh_Gltb, "Qwen3-8B-q4eh .gltb");
        using var tmp = new TempDirectoryScope("glacier_t4_06_");
        string pubDir = tmp.FilePath("aot");

        ProcessResult pub = await ProcessRunner.RunProcessAsync(
            "dotnet",
            ["publish", E2EConfig.LittleBitCliProjectPath, "-c", "Release", "-r", "win-x64", "-p:PublishAot=true", "--disable-build-servers", "-o", pubDir],
            timeout: TimeSpan.FromMinutes(10),
            useBuildLock: true);
        Assert.Equal(0, pub.ExitCode);

        string aotExe = Path.Combine(pubDir, "glacier-lbit.exe");
        string prompt = E2EConfig.BuildDeterministicPrompt(128, "Continue:");

        foreach (string model in new[] { m8b, m8bq4 })
        {
            ProcessResult r4060 = await ProcessRunner.RunCliAsync(
                ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", prompt, "--temp", "0.0", "--max-tokens", "32", "--stats", "--raw"],
                executableOverride: aotExe);
            ProcessResult r890 = await ProcessRunner.RunCliAsync(
                ["run", model, "--device", E2EConfig.Amd890mQuery, "--prompt", prompt, "--temp", "0.0", "--max-tokens", "32", "--stats", "--raw"],
                executableOverride: aotExe);

            Assert.Equal(0, r4060.ExitCode);
            Assert.Equal(0, r890.ExitCode);
            Assert.True(ProcessRunner.ParseTelemetry(r4060.CombinedOutput).DecodeTokPerSec is > 0);
            Assert.True(ProcessRunner.ParseTelemetry(r890.CombinedOutput).DecodeTokPerSec is > 0);
        }

        ProcessResult mkdirRes = await GpuAndSshProbe.RunSshAsync(
            sshWinHost,
            "cmd /c if not exist C:\\GlacierE2E mkdir C:\\GlacierE2E");
        Assert.Equal(0, mkdirRes.ExitCode);

        ProcessResult scpRes = await GpuAndSshProbe.CopyFileToRemoteAsync(
            aotExe,
            sshWinHost,
            "C:/GlacierE2E/glacier-lbit.exe");
        Assert.Equal(0, scpRes.ExitCode);

        ProcessResult remote3060 = await GpuAndSshProbe.RunSshAsync(
            sshWinHost,
            "C:\\GlacierE2E\\glacier-lbit.exe bench --device 3060 --rows 4096 --cols 14336 --iters 20");
        Assert.Equal(0, remote3060.ExitCode);
        Assert.Contains("3060", remote3060.CombinedOutput, StringComparison.OrdinalIgnoreCase);

        ProcessResult remoteLinux = await GpuAndSshProbe.RunSshAsync(
            sshLinuxHost,
            "uname -s && dotnet --version && ls -d /dev/dri/renderD*");
        Assert.Equal(0, remoteLinux.ExitCode);
    }

    [Fact]
    [Trait("Category", "Tier4")]
    [Trait("Feature", "F1")]
    [Trait("Feature", "F2")]
    [Trait("Feature", "F3")]
    [Trait("Feature", "F4")]
    [Trait("Feature", "F13")]
    [Trait("Phase", "M5")]
    [Trait("Hardware", "LocalDualGpu")]
    public async Task T4_07_FullReleaseReadinessAndIntegrityGate()
    {
        // 1. Glacier.Inference & Glacier.Quant completely unmodified
        foreach (string subRepo in new[] { "Glacier.Inference", "Glacier.Quant" })
        {
            string fullPath = Path.Combine(E2EConfig.RepoRoot, subRepo);
            bool hasOwnGit = Directory.Exists(Path.Combine(fullPath, ".git")) || File.Exists(Path.Combine(fullPath, ".git"));
            ProcessResult gitRes = hasOwnGit
                ? await ProcessRunner.RunProcessAsync("git", ["-C", fullPath, "status", "--porcelain"])
                : await ProcessRunner.RunProcessAsync("git", ["status", "--porcelain", "--", subRepo]);
            Assert.Equal(0, gitRes.ExitCode);
            Assert.True(string.IsNullOrWhiteSpace(gitRes.StdOut), $"{subRepo} must be unmodified:\n{gitRes.StdOut}");
        }

        // 2. Release solution zero-warning / zero-error build
        using var artifactsTmp = new TempDirectoryScope("glacier_t4_07_build_");
        ProcessResult build = await ProcessRunner.RunProcessAsync(
            "dotnet",
            ["build", "-c", "Release", E2EConfig.LittleBitSolutionPath, "--no-incremental", "--disable-build-servers", "--artifacts-path", artifactsTmp.Path],
            timeout: TimeSpan.FromMinutes(5),
            useBuildLock: true);
        Assert.Equal(0, build.ExitCode);
        Assert.DoesNotContain(": warning ", build.CombinedOutput, StringComparison.OrdinalIgnoreCase);

        // 3. Existing unit tests pass
        string unitTestsDir = Path.Combine(E2EConfig.LittleBitRoot, "tests", "Glacier.LittleBit.Tests");
        ProcessResult unitTests = await ProcessRunner.RunProcessAsync(
            "dotnet",
            ["test", unitTestsDir, "-c", "Release", "--no-build", "--disable-build-servers", "--", "xUnit.ParallelizeTestCollections=false"],
            timeout: TimeSpan.FromMinutes(10),
            useBuildLock: true);
        Assert.Equal(0, unitTests.ExitCode);

        // 4. glacier security-check clean
        ProcessResult secCli = await ProcessRunner.RunGlacierCliAsync(["security-check", E2EConfig.LittleBitRoot]);
        Assert.True(secCli.ExitCode == 0, $"glacier security-check failed (exit {secCli.ExitCode}):\n{secCli.CombinedOutput}");

        // 5. Strict cs_5_0 shader audit
        string[] forbiddenSm6 = ["WaveActiveSum", "WaveGetLaneIndex", "WavePrefixSum", "uint64_t", "cs_6_0", "cs_6_1", "cs_6_2", "cs_6_5", "cs_6_6"];
        foreach (string file in Directory.EnumerateFiles(E2EConfig.LittleBitSrcRoot, "*.*", SearchOption.AllDirectories)
            .Where(p => (p.EndsWith(".cs", StringComparison.OrdinalIgnoreCase) || p.EndsWith(".hlsl", StringComparison.OrdinalIgnoreCase)) &&
                        !p.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase) &&
                        !p.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase)))
        {
            string text = await File.ReadAllTextAsync(file);
            foreach (string token in forbiddenSm6)
            {
                Assert.False(Regex.IsMatch(text, $@"\b{Regex.Escape(token)}\b", RegexOptions.CultureInvariant),
                    $"Forbidden SM 6.0 token '{token}' in {file}.");
            }
        }

        // 6. Dual-GPU R1 parity & speedup check
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Q4eh_Gltb, "Qwen3-8B-q4eh .gltb");
        string prompt = E2EConfig.BuildDeterministicPrompt(256, "Continue:");
        ProcessResult r4060 = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", prompt, "--temp", "0.0", "--max-tokens", "32", "--stats", "--raw"]);
        ProcessResult r890 = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Amd890mQuery, "--prompt", prompt, "--temp", "0.0", "--max-tokens", "32", "--stats", "--raw"]);

        Assert.Equal(0, r4060.ExitCode);
        Assert.Equal(0, r890.ExitCode);
        Assert.Equal(ProcessRunner.StripStatsFooter(r4060.StdOut), ProcessRunner.StripStatsFooter(r890.StdOut));

        CliTelemetrySnapshot s4060 = ProcessRunner.ParseTelemetry(r4060.CombinedOutput);
        CliTelemetrySnapshot s890 = ProcessRunner.ParseTelemetry(r890.CombinedOutput);
        Assert.True(s4060.PrefillTokPerSec > 75.0, $"Expected RTX 4060 batched prefill > 75 tok/s, got {s4060.PrefillTokPerSec}");
        Assert.True(s890.PrefillTokPerSec > 35.0 && s890.DecodeTokPerSec > 24.5,
            $"Expected AMD 890M prefill > 35 and decode > 24.5 tok/s, got prefill={s890.PrefillTokPerSec}, decode={s890.DecodeTokPerSec}");

        string shortPrompt = E2EConfig.BuildDeterministicPrompt(12, "Continue:");
        ProcessResult r4060Short = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", shortPrompt, "--temp", "0.0", "--max-tokens", "64", "--stats", "--raw"]);
        ProcessResult r890Short = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Amd890mQuery, "--prompt", shortPrompt, "--temp", "0.0", "--max-tokens", "64", "--stats", "--raw"]);

        Assert.Equal(0, r4060Short.ExitCode);
        Assert.Equal(0, r890Short.ExitCode);
        Assert.Equal(ProcessRunner.StripStatsFooter(r4060Short.StdOut), ProcessRunner.StripStatsFooter(r890Short.StdOut));

        CliTelemetrySnapshot s4060Short = ProcessRunner.ParseTelemetry(r4060Short.CombinedOutput);
        CliTelemetrySnapshot s890Short = ProcessRunner.ParseTelemetry(r890Short.CombinedOutput);
        _output.WriteLine($"T4_07 R1: 4060(prefill={s4060.PrefillTokPerSec:F2}, short_decode={s4060Short.DecodeTokPerSec:F2}), 890m(prefill={s890.PrefillTokPerSec:F2}, decode={s890.DecodeTokPerSec:F2}, short_decode={s890Short.DecodeTokPerSec:F2})");
        Assert.True(s4060Short.DecodeTokPerSec > 46.0, $"Expected RTX 4060 short-prompt decode > 46.0 tok/s, got {s4060Short.DecodeTokPerSec}");
        Assert.True(s890Short.DecodeTokPerSec > 26.0, $"Expected AMD 890M short-prompt decode > 26.0 tok/s, got {s890Short.DecodeTokPerSec}");
    }
}
