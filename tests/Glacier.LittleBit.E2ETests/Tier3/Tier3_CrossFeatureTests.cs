using System.Globalization;
using System.Net;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Glacier.LittleBit.E2ETests.Harness;
using Xunit;

namespace Glacier.LittleBit.E2ETests.Tier3;

[Collection(GpuAndBuildSerialCollection.Name)]
public sealed partial class Tier3_CrossFeatureTests : IClassFixture<Tier3_CrossFeatureTests.CoherentHybridGrandmaster4BFixture>
{
    private readonly CoherentHybridGrandmaster4BFixture _hybridFixture;

    public Tier3_CrossFeatureTests(CoherentHybridGrandmaster4BFixture hybridFixture) => _hybridFixture = hybridFixture;

    public sealed class CoherentHybridGrandmaster4BFixture : IDisposable
    {
        private readonly SemaphoreSlim _gate = new(1, 1);
        private TempDirectoryScope? _tmp;
        private string? _gltbPath;

        public async Task<string> GetOrEncodeModelAsync()
        {
            if (_gltbPath != null && File.Exists(_gltbPath))
                return _gltbPath;

            await _gate.WaitAsync();
            try
            {
                if (_gltbPath != null && File.Exists(_gltbPath))
                    return _gltbPath;

                string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
                _tmp ??= new TempDirectoryScope("glacier_t3_hyb_shared_");
                string outGltb = _tmp.FilePath("hyb_coherent_shared.gltb");

                ProcessResult enc = await ProcessRunner.RunCliAsync(
                    ["encode", "--input", src, "--output", outGltb, "--bpw", "0.10", "--salient-ratio", "0.99", "--salient-kind", "q8", "--salient-method", "rms", "--itq", "2", "--admm", "1", "--device", E2EConfig.Rtx4060Query],
                    timeout: TimeSpan.FromMinutes(15));
                Assert.Equal(0, enc.ExitCode);
                _gltbPath = outGltb;
                return outGltb;
            }
            finally
            {
                _gate.Release();
            }
        }

        public void Dispose()
        {
            _tmp?.Dispose();
            _gate.Dispose();
        }
    }
    private static void AssertNoNumericalCorruption(string output)
    {
        Assert.DoesNotContain("NaN", output, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("Infinity", output, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("DXGI_ERROR", output, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("[ERROR]", output, StringComparison.OrdinalIgnoreCase);
    }

    private static double ExtractPerplexity(string output)
    {
        Match m = PerplexityRegex().Match(output);
        Assert.True(m.Success, $"Expected perplexity value in eval output:\n{output}");
        return double.Parse(m.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture);
    }

    [GeneratedRegex(@"(?:ppl|perplexity)\s*[:=]\s*(?:GLTB\s*=\s*)?([0-9]+(?:\.[0-9]+)?)", RegexOptions.IgnoreCase)]
    private static partial Regex PerplexityRegex();

    [Fact]
    [Trait("Category", "Tier3")]
    [Trait("Feature", "F1")]
    [Trait("Feature", "F2")]
    [Trait("Feature", "F3")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T3_01_BarrierFusionLoad4GemvAndBatchedPrefill()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Q4eh_Gltb, "Qwen3-8B-q4eh .gltb");
        string prompt = E2EConfig.BuildDeterministicPrompt(256, "Summarize:");
        string[] args = ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", prompt, "--temp", "0.0", "--max-tokens", "64", "--stats", "--raw"];

        ProcessResult run1 = await ProcessRunner.RunCliAsync(args, timeout: TimeSpan.FromMinutes(2));
        ProcessResult run2 = await ProcessRunner.RunCliAsync(args, timeout: TimeSpan.FromMinutes(2));

        Assert.Equal(0, run1.ExitCode);
        Assert.Equal(0, run2.ExitCode);
        Assert.False(run1.TimedOut);
        AssertNoNumericalCorruption(run1.CombinedOutput);
        Assert.Equal(ProcessRunner.StripStatsFooter(run1.StdOut), ProcessRunner.StripStatsFooter(run2.StdOut));

        CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(run1.CombinedOutput);
        Assert.True(stats.VramUsedMiB is > 0 and <= E2EConfig.Rtx4060UsableVramMiB);
        Assert.True(stats.PrefillTokPerSec > 75.0, $"Expected R1 batched prefill > 75 tok/s, got {stats.PrefillTokPerSec}.");

        string shortPrompt = E2EConfig.BuildDeterministicPrompt(12, "Summarize:");
        ProcessResult shortRun = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", shortPrompt, "--temp", "0.0", "--max-tokens", "64", "--stats", "--raw"],
            timeout: TimeSpan.FromMinutes(2));
        Assert.Equal(0, shortRun.ExitCode);
        Assert.False(shortRun.TimedOut);
        AssertNoNumericalCorruption(shortRun.CombinedOutput);

        CliTelemetrySnapshot shortStats = ProcessRunner.ParseTelemetry(shortRun.CombinedOutput);
        Assert.True(shortStats.VramUsedMiB is > 0 and <= E2EConfig.Rtx4060UsableVramMiB);
        Assert.True(shortStats.DecodeTokPerSec > 46.0, $"Expected R1 short-prompt optimized decode > 46.0 tok/s, got {shortStats.DecodeTokPerSec}.");
    }

    [Fact]
    [Trait("Category", "Tier3")]
    [Trait("Feature", "F1")]
    [Trait("Feature", "F2")]
    [Trait("Feature", "F4")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDualGpu")]
    public async Task T3_02_R1DualGpuParityAcrossOptimizedKernels()
    {
        string[] models =
        [
            E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Gltb, "Qwen3-8B .gltb"),
            E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Q4eh_Gltb, "Qwen3-8B-q4eh .gltb")
        ];

        const string prompt = "The fundamental theorem of calculus states";
        foreach (string model in models)
        {
            ProcessResult r4060 = await ProcessRunner.RunCliAsync(
                ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", prompt, "--temp", "0.0", "--max-tokens", "32", "--stats", "--raw"]);
            ProcessResult r890 = await ProcessRunner.RunCliAsync(
                ["run", model, "--device", E2EConfig.Amd890mQuery, "--prompt", prompt, "--temp", "0.0", "--max-tokens", "32", "--stats", "--raw"]);

            Assert.Equal(0, r4060.ExitCode);
            Assert.Equal(0, r890.ExitCode);
            AssertNoNumericalCorruption(r4060.CombinedOutput);
            AssertNoNumericalCorruption(r890.CombinedOutput);
            Assert.Equal(ProcessRunner.StripStatsFooter(r4060.StdOut), ProcessRunner.StripStatsFooter(r890.StdOut));
        }
    }

    [Fact]
    [Trait("Category", "Tier3")]
    [Trait("Feature", "F3")]
    [Trait("Feature", "F10")]
    [Trait("Feature", "F11")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T3_03_ChatKvReuseBatchedPrefillAndVramGuard()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Coherent_4B_Gltb, "Coherent 4B Instruct .gltb");
        string coherentContext = string.Concat(Enumerable.Repeat(
            "In modern GPU compute pipelines, matrix multiplication kernels use shared memory tiling and coalesced global loads to saturate memory bandwidth while keeping register pressure bounded across streaming multiprocessors. ",
            8));
        string turn1 = $"{coherentContext}Session reference label is ZETA-99. Acknowledge.";
        string stdin = $"{turn1}\nWhat is the session reference label?\nConfirm OK.\n/exit\n";

        ProcessResult res = await ProcessRunner.RunCliAsync(
            [
                "chat", model,
                "--device", E2EConfig.Rtx4060Query,
                "--ctx", "2048",
                "--kv", "q4",
                "--system", "You are a helpful assistant. Always remember and repeat exact session reference labels provided by the user.",
                "--max-tokens", "32",
                "--temp", "0.0",
                "--stats"
            ],
            stdinText: stdin,
            timeout: TimeSpan.FromMinutes(3));

        Assert.Equal(0, res.ExitCode);
        AssertNoNumericalCorruption(res.CombinedOutput);
        Assert.Contains("ZETA-99", res.StdOut, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("I'm sorry", res.StdOut, StringComparison.OrdinalIgnoreCase);

        IReadOnlyList<ChatTurnStats> turns = ProcessRunner.ParseChatTurns(res.StdErr);
        Assert.True(turns.Count >= 3, $"Expected >= 3 turn diagnostics:\n{res.StdErr}");
        Assert.True(turns[1].KvPos > turns[0].KvPos && turns[2].KvPos > turns[1].KvPos);
        Assert.True(turns[1].PromptTokens < turns[1].KvPos);

        await ProcessRunner.AssertInspectRtx4060FitsAsync(model, ctx: 2048, kvMode: "q4");

        CliTelemetrySnapshot telemetry = ProcessRunner.ParseTelemetry(res.CombinedOutput);
        if (telemetry.VramUsedMiB.HasValue)
        {
            Assert.True(
                telemetry.VramUsedMiB.Value is > 0 and <= E2EConfig.Rtx4060UsableVramMiB,
                $"Chat runtime VRAM {telemetry.VramUsedMiB.Value:F1} MiB exceeded {E2EConfig.Rtx4060UsableVramMiB:F1} MiB.");
        }
    }

    [Fact]
    [Trait("Category", "Tier3")]
    [Trait("Feature", "F7")]
    [Trait("Feature", "F9")]
    [Trait("Feature", "F11")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T3_04_PathAQatTrainConvertEvalAndServe()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t3_04_");
        string ckpt = tmp.FilePath("qat_ckpt");
        string outGltb = tmp.FilePath("qat_4b.gltb");

        ProcessResult train = await ProcessRunner.RunCliAsync(
            ["qat-train", src, ckpt, "--steps", "5", "--bpw", "1.0"],
            timeout: TimeSpan.FromMinutes(10));
        Assert.Equal(0, train.ExitCode);

        ProcessResult convert = await ProcessRunner.RunCliAsync(
            ["convert", "--input", ckpt, "--output", outGltb],
            timeout: TimeSpan.FromMinutes(5));
        Assert.Equal(0, convert.ExitCode);

        ProcessResult eval = await ProcessRunner.RunCliAsync(
            ["eval", outGltb, "--suite", "ppl", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(5));
        Assert.Equal(0, eval.ExitCode);
        Assert.True(double.IsFinite(ExtractPerplexity(eval.CombinedOutput)));

        await using OpenAiHttpClient client = await OpenAiHttpClient.StartServerAsync(
            outGltb,
            ["--device", E2EConfig.Rtx4060Query, "--ctx", "1024", "--kv", "q4"]);

        (HttpStatusCode status, JsonObject? body, _) = await client.PostChatCompletionsAsync(new
        {
            model = "qat-4b",
            messages = new[] { new { role = "user", content = "Say OK" } },
            // 1.0-bpw 5-step QAT checkpoint emits ~33 leading whitespace tokens before non-whitespace output on ChatML "Say OK".
            max_tokens = 96,
            temperature = 0.0
        });

        Assert.Equal(HttpStatusCode.OK, status);
        Assert.False(string.IsNullOrWhiteSpace(body?["choices"]?[0]?["message"]?["content"]?.GetValue<string>()));
    }

    [Fact]
    [Trait("Category", "Tier3")]
    [Trait("Feature", "F4")]
    [Trait("Feature", "F8")]
    [Trait("Feature", "F9")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDualGpu")]
    public async Task T3_05_PathBHybridEncodeEvalAndDualGpuRun()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t3_05_");
        string baseGltb = tmp.FilePath("base.gltb");

        ProcessResult enc0 = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", baseGltb, "--bpw", "0.10", "--salient-ratio", "0.0", "--itq", "2", "--admm", "1", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(15));
        Assert.Equal(0, enc0.ExitCode);
        string hybGltb = await _hybridFixture.GetOrEncodeModelAsync();

        ProcessResult eval0 = await ProcessRunner.RunCliAsync(["eval", baseGltb, "--suite", "ppl", "--ctx", "2048", "--kv", "q4", "--device", E2EConfig.Rtx4060Query], timeout: TimeSpan.FromMinutes(5));
        ProcessResult eval2 = await ProcessRunner.RunCliAsync(["eval", hybGltb, "--suite", "ppl", "--ctx", "2048", "--kv", "q4", "--device", E2EConfig.Rtx4060Query], timeout: TimeSpan.FromMinutes(5));
        Assert.Equal(0, eval0.ExitCode);
        Assert.Equal(0, eval2.ExitCode);
        Assert.True(ExtractPerplexity(eval2.CombinedOutput) < ExtractPerplexity(eval0.CombinedOutput));

        ProcessResult run4060 = await ProcessRunner.RunCliAsync(
            ["run", hybGltb, "--device", E2EConfig.Rtx4060Query, "--ctx", "1024", "--kv", "q4", "--prompt", "Hello", "--temp", "0.0", "--max-tokens", "16", "--stats", "--raw"]);
        ProcessResult run890 = await ProcessRunner.RunCliAsync(
            ["run", hybGltb, "--device", E2EConfig.Amd890mQuery, "--ctx", "1024", "--kv", "q4", "--prompt", "Hello", "--temp", "0.0", "--max-tokens", "16", "--stats", "--raw"]);

        Assert.Equal(0, run4060.ExitCode);
        Assert.Equal(0, run890.ExitCode);
        Assert.True(ProcessRunner.ParseTelemetry(run4060.CombinedOutput).VramUsedMiB is <= E2EConfig.Rtx4060UsableVramMiB);
    }

    [Fact]
    [Trait("Category", "Tier3")]
    [Trait("Feature", "F4")]
    [Trait("Feature", "F5")]
    [Trait("Feature", "F6")]
    [Trait("Feature", "F8")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T3_06_GpuQrAndItqAdmmIntoHybridGltb()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t3_06_");
        string outGltb = tmp.FilePath("t3_06.gltb");

        const int layers = 2;
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", outGltb, "--bpw", "0.75", "--salient-ratio", "0.02", "--device", E2EConfig.Rtx4060Query, "--max-layers", layers.ToString()],
            timeout: TimeSpan.FromMinutes(6));

        Assert.Equal(0, res.ExitCode);
        double secPerLayer = res.Elapsed.TotalSeconds / layers;
        Assert.True(secPerLayer < E2EConfig.R4BaselineSecondsPerLayer && secPerLayer < 100.0,
            $"Expected GPU hybrid encode << {E2EConfig.R4BaselineSecondsPerLayer}s/layer, got {secPerLayer:F2}s/layer.");

        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(outGltb);
        Assert.Contains(parsed.Tensors, t => t.Kind == GltbBinaryInspector.KindLittleBit2Hybrid && t.SalientBlock is not null);
    }

    [Fact]
    [Trait("Category", "Tier3")]
    [Trait("Feature", "F4")]
    [Trait("Feature", "F12")]
    [Trait("Feature", "F13")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "RemoteLan")]
    public async Task T3_07_NativeAotDualGpuAndRemoteWinWithSecurityAudit()
    {
        string sshHost = E2EConfig.RequireSshTarget(E2EConfig.SshWindowsRtx3060Host, "GLACIER_SSH_WIN_HOST", "Windows RTX 3060");
        using var tmp = new TempDirectoryScope("glacier_t3_07_");
        string pubDir = tmp.FilePath("aot");

        ProcessResult pub = await ProcessRunner.RunProcessAsync(
            "dotnet",
            ["publish", E2EConfig.LittleBitCliProjectPath, "-c", "Release", "-r", "win-x64", "-p:PublishAot=true", "--disable-build-servers", "-o", pubDir],
            timeout: TimeSpan.FromMinutes(10),
            useBuildLock: true);
        Assert.Equal(0, pub.ExitCode);

        string aotExe = Path.Combine(pubDir, "glacier-lbit.exe");
        ProcessResult b4060 = await ProcessRunner.RunCliAsync(["bench", "--device", E2EConfig.Rtx4060Query, "--rows", "1024", "--cols", "1024", "--iters", "10"], executableOverride: aotExe);
        ProcessResult b890 = await ProcessRunner.RunCliAsync(["bench", "--device", E2EConfig.Amd890mQuery, "--rows", "1024", "--cols", "1024", "--iters", "10"], executableOverride: aotExe);
        Assert.Equal(0, b4060.ExitCode);
        Assert.Equal(0, b890.ExitCode);

        ProcessResult mkdirRes = await GpuAndSshProbe.RunSshAsync(
            sshHost,
            "cmd /c if not exist C:\\GlacierE2E mkdir C:\\GlacierE2E");
        Assert.Equal(0, mkdirRes.ExitCode);

        ProcessResult scp = await GpuAndSshProbe.CopyFileToRemoteAsync(aotExe, sshHost, "C:/GlacierE2E/glacier-lbit.exe");
        Assert.Equal(0, scp.ExitCode);
        ProcessResult b3060 = await GpuAndSshProbe.RunSshAsync(
            sshHost,
            "C:\\GlacierE2E\\glacier-lbit.exe bench --device 3060 --rows 1024 --cols 1024 --iters 10");
        Assert.Equal(0, b3060.ExitCode);

        ProcessResult sec = await ProcessRunner.RunGlacierCliAsync(["security-check", E2EConfig.LittleBitRoot]);
        Assert.True(sec.ExitCode == 0, $"glacier security-check failed (exit {sec.ExitCode}):\n{sec.CombinedOutput}");
    }

    [Fact]
    [Trait("Category", "Tier3")]
    [Trait("Feature", "F3")]
    [Trait("Feature", "F8")]
    [Trait("Feature", "F9")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T3_08_BatchedPrefillHybridSalientDispatchAndVramFit()
    {
        string hybGltb = await _hybridFixture.GetOrEncodeModelAsync();

        string prompt = E2EConfig.BuildDeterministicPrompt(512, "Output:");
        ProcessResult run = await ProcessRunner.RunCliAsync(
            ["run", hybGltb, "--device", E2EConfig.Rtx4060Query, "--ctx", "2048", "--kv", "q4", "--prompt", prompt, "--temp", "0.0", "--max-tokens", "16", "--stats", "--raw"]);

        Assert.Equal(0, run.ExitCode);
        AssertNoNumericalCorruption(run.CombinedOutput);
        Assert.DoesNotContain("PCIe spill", run.CombinedOutput, StringComparison.OrdinalIgnoreCase);

        CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(run.CombinedOutput);
        Assert.True(stats.VramUsedMiB is > 0 and <= E2EConfig.Rtx4060UsableVramMiB);
        Assert.True(stats.PrefillTokPerSec > stats.DecodeTokPerSec);
    }

    [Fact]
    [Trait("Category", "Tier3")]
    [Trait("Feature", "F4")]
    [Trait("Feature", "F5")]
    [Trait("Feature", "F6")]
    [Trait("Phase", "M4")]
    [Trait("Hardware", "LocalDualGpu")]
    public async Task T3_09_DualGpuEncoderExecution_Rtx4060VsAmd890m()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t3_09_");
        string gltb4060 = tmp.FilePath("enc_4060.gltb");
        string gltb890 = tmp.FilePath("enc_890m.gltb");

        ProcessResult r4060 = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", gltb4060, "--bpw", "1.0", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(5));
        ProcessResult r890 = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", gltb890, "--bpw", "1.0", "--device", E2EConfig.Amd890mQuery, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(6));

        Assert.Equal(0, r4060.ExitCode);
        Assert.Equal(0, r890.ExitCode);
        Assert.True(r4060.Elapsed.TotalSeconds < E2EConfig.R4BaselineSecondsPerLayer);
        Assert.True(r890.Elapsed.TotalSeconds < E2EConfig.R4BaselineSecondsPerLayer);

        GltbInspectionResult p4060 = GltbBinaryInspector.Inspect(gltb4060);
        GltbInspectionResult p890 = GltbBinaryInspector.Inspect(gltb890);
        Assert.Equal(p4060.Tensors.Count, p890.Tensors.Count);
    }

    [Fact]
    [Trait("Category", "Tier3")]
    [Trait("Feature", "F7")]
    [Trait("Feature", "F10")]
    [Trait("Feature", "F11")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T3_10_ConvertedCheckpointToChatMultiTurnKvReuse()
    {
        string ckpt = E2EConfig.RequireDirectory(E2EConfig.Qwen3_8B_CheckpointDir, "Qwen3-8B LittleBit checkpoint");
        using var tmp = new TempDirectoryScope("glacier_t3_10_");
        string outGltb = tmp.FilePath("conv_8b.gltb");

        ProcessResult conv = await ProcessRunner.RunCliAsync(
            ["convert", "--input", ckpt, "--output", outGltb, "--head-q4", "--embed-q4"],
            timeout: TimeSpan.FromMinutes(5));
        Assert.Equal(0, conv.ExitCode);

        const string convStdin =
            "Hello there.\n" +
            "Count one to three.\n" +
            "/reset\n" +
            "Say ready.\n" +
            "/exit\n";

        ProcessResult convChat = await ProcessRunner.RunCliAsync(
            ["chat", outGltb, "--device", E2EConfig.Rtx4060Query, "--ctx", "1024", "--kv", "q4", "--max-tokens", "24", "--temp", "0.0", "--stats"],
            stdinText: convStdin,
            timeout: TimeSpan.FromMinutes(2));

        Assert.Equal(0, convChat.ExitCode);
        AssertNoNumericalCorruption(convChat.CombinedOutput);
        Assert.DoesNotContain("<|im_start|>", convChat.StdOut, StringComparison.Ordinal);
        Assert.DoesNotContain("<|im_end|>", convChat.StdOut, StringComparison.Ordinal);
        Assert.False(string.IsNullOrWhiteSpace(convChat.StdOut));

        IReadOnlyList<ChatTurnStats> convTurns = ProcessRunner.ParseChatTurns(convChat.StdErr);
        Assert.True(convTurns.Count >= 3, $"Expected >= 3 turn diagnostics on stderr after /reset:\n{convChat.StdErr}");
        Assert.True(
            convTurns[0].KvPos.HasValue && convTurns[1].KvPos.HasValue && convTurns[2].KvPos.HasValue,
            $"Expected kv_pos on all 3 turns:\n{convChat.StdErr}");
        Assert.True(convTurns[1].KvPos > convTurns[0].KvPos, $"Expected Turn 2 kv_pos ({convTurns[1].KvPos}) > Turn 1 ({convTurns[0].KvPos}).");
        Assert.True(convTurns[2].KvPos < convTurns[1].KvPos, $"Expected Turn 3 kv_pos ({convTurns[2].KvPos}) < Turn 2 ({convTurns[1].KvPos}) after /reset.");

        string coherent = E2EConfig.RequireFile(E2EConfig.Coherent_4B_Gltb, "Coherent 4B Instruct .gltb");
        const string recallStdin =
            "Session reference label is OMEGA-12. Acknowledge.\n" +
            "What is the session reference label?\n" +
            "/reset\n" +
            "What is the session reference label?\n" +
            "/exit\n";

        ProcessResult chat = await ProcessRunner.RunCliAsync(
            [
                "chat", coherent,
                "--device", E2EConfig.Rtx4060Query,
                "--ctx", "2048",
                "--kv", "q4",
                "--system", "You are a helpful assistant. Always remember and repeat exact session reference labels provided by the user.",
                "--max-tokens", "32",
                "--temp", "0.0",
                "--stats"
            ],
            stdinText: recallStdin,
            timeout: TimeSpan.FromMinutes(2));

        Assert.Equal(0, chat.ExitCode);
        AssertNoNumericalCorruption(chat.CombinedOutput);
        Assert.Contains("OMEGA-12", chat.StdOut, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("I'm sorry", chat.StdOut, StringComparison.OrdinalIgnoreCase);

        IReadOnlyList<ChatTurnStats> turns = ProcessRunner.ParseChatTurns(chat.StdErr);
        Assert.True(turns.Count >= 3, $"Expected >= 3 turn diagnostics on stderr after /reset:\n{chat.StdErr}");
        Assert.True(
            turns[0].KvPos.HasValue && turns[1].KvPos.HasValue && turns[2].KvPos.HasValue,
            $"Expected kv_pos on all 3 turns:\n{chat.StdErr}");
        Assert.True(turns[1].KvPos > turns[0].KvPos, $"Expected Turn 2 kv_pos ({turns[1].KvPos}) > Turn 1 ({turns[0].KvPos}).");
        Assert.True(turns[2].KvPos < turns[1].KvPos, $"Expected Turn 3 kv_pos ({turns[2].KvPos}) < Turn 2 ({turns[1].KvPos}) after /reset.");
    }

    [Fact]
    [Trait("Category", "Tier3")]
    [Trait("Feature", "F8")]
    [Trait("Feature", "F10")]
    [Trait("Feature", "F11")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T3_11_PathBHybridGltbOpenAiServeMultiTurn()
    {
        string hybGltb = await _hybridFixture.GetOrEncodeModelAsync();

        await using OpenAiHttpClient client = await OpenAiHttpClient.StartServerAsync(
            hybGltb,
            [
                "--device", E2EConfig.Rtx4060Query,
                "--ctx", "2048",
                "--kv", "q4"
            ]);

        (HttpStatusCode s1, JsonObject? b1, _) = await client.PostChatCompletionsAsync(new
        {
            model = "hyb-4b",
            messages = new[] { new { role = "user", content = "Our team name is DELTA-42. Please repeat it back to confirm." } },
            max_tokens = 32,
            temperature = 0.0
        });
        Assert.Equal(HttpStatusCode.OK, s1);
        string reply1 = b1!["choices"]![0]!["message"]!["content"]!.GetValue<string>();

        (HttpStatusCode s2, JsonObject? b2, _) = await client.PostChatCompletionsAsync(new
        {
            model = "hyb-4b",
            messages = new[]
            {
                new { role = "user", content = "Our team name is DELTA-42. Please repeat it back to confirm." },
                new { role = "assistant", content = reply1 },
                new { role = "user", content = "What is our team name?" }
            },
            max_tokens = 32,
            temperature = 0.0
        });
        Assert.Equal(HttpStatusCode.OK, s2);
        string reply2 = b2!["choices"]![0]!["message"]!["content"]!.GetValue<string>();
        Assert.Contains("DELTA-42", reply2, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("I'm sorry", reply2, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    [Trait("Category", "Tier3")]
    [Trait("Feature", "F2")]
    [Trait("Feature", "F8")]
    [Trait("Feature", "F9")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T3_12_Load4GemvHybridSalientAndYarnRopeModel()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Qwen25_7B_Instruct_1M_Gguf, "Qwen2.5-7B-Instruct-1M GGUF");
        using var tmp = new TempDirectoryScope("glacier_t3_12_");
        string yarnHyb = tmp.FilePath("yarn_hyb.gltb");

        ProcessResult enc = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", yarnHyb, "--bpw", "0.55", "--salient-ratio", "0.02", "--embed-q4", "--head-q4", "--itq", "4", "--admm", "1", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(20));
        Assert.Equal(0, enc.ExitCode);

        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(yarnHyb);
        Assert.Contains(parsed.Tensors, t => t.Kind == GltbBinaryInspector.KindLittleBit2Hybrid);
        Assert.Contains(parsed.Tensors, t => t.Kind == GltbBinaryInspector.KindQ4_0Aligned);

        ProcessResult eval = await ProcessRunner.RunCliAsync(
            ["eval", yarnHyb, "--suite", "ppl", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(10));
        Assert.Equal(0, eval.ExitCode);
        Assert.True(double.IsFinite(ExtractPerplexity(eval.CombinedOutput)));
    }

    [Fact]
    [Trait("Category", "Tier3")]
    [Trait("Feature", "F1")]
    [Trait("Feature", "F3")]
    [Trait("Feature", "F13")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T3_13_Cs50EnforcementAcrossOptimizedR1Kernels()
    {
        string[] forbidden = ["WaveActiveSum", "WaveGetLaneIndex", "WavePrefixSum", "uint64_t", "cs_6_0", "cs_6_1", "cs_6_2", "cs_6_5", "cs_6_6"];
        foreach (string file in Directory.EnumerateFiles(E2EConfig.LittleBitSrcRoot, "*.*", SearchOption.AllDirectories)
            .Where(p => (p.EndsWith(".cs", StringComparison.OrdinalIgnoreCase) || p.EndsWith(".hlsl", StringComparison.OrdinalIgnoreCase)) &&
                        !p.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase) &&
                        !p.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase)))
        {
            string text = await File.ReadAllTextAsync(file);
            foreach (string token in forbidden)
            {
                Assert.False(Regex.IsMatch(text, $@"\b{Regex.Escape(token)}\b", RegexOptions.CultureInvariant),
                    $"Forbidden SM 6.0 token '{token}' found in {file}.");
            }
        }

        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        string prompt = E2EConfig.BuildDeterministicPrompt(256, "Summary:");
        ProcessResult run = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", prompt, "--temp", "0.0", "--max-tokens", "16", "--stats", "--raw"]);

        Assert.Equal(0, run.ExitCode);
        AssertNoNumericalCorruption(run.CombinedOutput);
        Assert.True(ProcessRunner.ParseTelemetry(run.CombinedOutput).PrefillTokPerSec is > 0);
    }

    [Fact]
    [Trait("Category", "Tier3")]
    [Trait("Feature", "F6")]
    [Trait("Feature", "F7")]
    [Trait("Feature", "F9")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T3_14_PathAQatTrainFastConvertAndInstructEval()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t3_14_");
        string ckpt = tmp.FilePath("qat_ckpt");
        string outGltb = tmp.FilePath("qat_4b.gltb");

        ProcessResult train = await ProcessRunner.RunCliAsync(
            ["qat-train", src, ckpt, "--steps", "10", "--bpw", "1.0"],
            timeout: TimeSpan.FromMinutes(10));
        Assert.Equal(0, train.ExitCode);

        ProcessResult conv = await ProcessRunner.RunCliAsync(
            ["convert", "--input", ckpt, "--output", outGltb],
            timeout: TimeSpan.FromMinutes(5));
        Assert.Equal(0, conv.ExitCode);

        ProcessResult eval = await ProcessRunner.RunCliAsync(
            ["eval", outGltb, "--source", src, "--suite", "instruct", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(10));
        Assert.Equal(0, eval.ExitCode);
        Assert.Contains("instruct", eval.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        double metric = ProcessRunner.ExtractEvalMetric(eval.CombinedOutput, "instruct");
        Assert.True(double.IsFinite(metric) && metric >= 0.0);
    }

    [Fact]
    [Trait("Category", "Tier3")]
    [Trait("Feature", "F9")]
    [Trait("Feature", "F10")]
    [Trait("Feature", "F11")]
    [Trait("Feature", "F12")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T3_15_StandaloneAotServeUnder6804MiBVramLimit()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Coherent_4B_Gltb, "Coherent 4B Instruct .gltb");
        using var tmp = new TempDirectoryScope("glacier_t3_15_");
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
            [
                "--device", E2EConfig.Rtx4060Query,
                "--ctx", "2048",
                "--kv", "q4",
                "--system", "You are a helpful assistant. Always remember and repeat exact session reference labels provided by the user."
            ],
            executableOverride: aotExe);

        (HttpStatusCode s1, JsonObject? b1, _) = await client.PostChatCompletionsAsync(new
        {
            model = "coherent-4b",
            messages = new[] { new { role = "user", content = "Session reference label is SIGMA-33. Acknowledge." } },
            max_tokens = 24,
            temperature = 0.0
        });
        Assert.Equal(HttpStatusCode.OK, s1);
        string r1 = b1!["choices"]![0]!["message"]!["content"]!.GetValue<string>();

        (HttpStatusCode s2, JsonObject? b2, _) = await client.PostChatCompletionsAsync(new
        {
            model = "coherent-4b",
            messages = new[]
            {
                new { role = "user", content = "Session reference label is SIGMA-33. Acknowledge." },
                new { role = "assistant", content = r1 },
                new { role = "user", content = "What is the session reference label?" }
            },
            max_tokens = 32,
            temperature = 0.0
        });
        Assert.Equal(HttpStatusCode.OK, s2);
        string r2 = b2!["choices"]![0]!["message"]!["content"]!.GetValue<string>();
        Assert.Contains("SIGMA-33", r2, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("I'm sorry", r2, StringComparison.OrdinalIgnoreCase);

        CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(client.ServerStdErr + "\n" + client.ServerStdOut);
        if (stats.VramUsedMiB.HasValue)
        {
            Assert.True(
                stats.VramUsedMiB.Value is > 0 and <= E2EConfig.Rtx4060UsableVramMiB,
                $"Serve runtime VRAM {stats.VramUsedMiB.Value:F1} MiB exceeded {E2EConfig.Rtx4060UsableVramMiB:F1} MiB.");
        }
    }
}
