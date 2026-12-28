using System.Net;
using System.Text.Json.Nodes;
using Glacier.LittleBit.E2ETests.Harness;
using Xunit;

namespace Glacier.LittleBit.E2ETests.Tier1;

[Collection(GpuAndBuildSerialCollection.Name)]
public sealed class Tier1_R3CliDeployTests
{
    // ==================== F10: Tokenizer Fixes & KV-Reuse Session ====================

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F10")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F10_01_MultiTurnKvPositionMonotonicAdvance()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        const string stdin = "Turn 1 hello\nTurn 2 world\nTurn 3 summary\n/exit\n";

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["chat", model, "--device", E2EConfig.Rtx4060Query, "--ctx", "1024", "--max-tokens", "12", "--temp", "0.0", "--stats"],
            stdinText: stdin,
            timeout: TimeSpan.FromMinutes(2));

        Assert.Equal(0, res.ExitCode);
        IReadOnlyList<ChatTurnStats> turns = ProcessRunner.ParseChatTurns(res.StdErr);
        Assert.True(turns.Count >= 3, $"Expected >= 3 turn diagnostic lines on stderr, got:\n{res.StdErr}");

        Assert.True(turns[0].KvPos.HasValue && turns[1].KvPos.HasValue && turns[2].KvPos.HasValue);
        Assert.True(turns[1].KvPos > turns[0].KvPos, "Turn 2 kv_pos must advance monotonically over Turn 1.");
        Assert.True(turns[2].KvPos > turns[1].KvPos, "Turn 3 kv_pos must advance monotonically over Turn 2.");

        Assert.True(turns[1].PromptTokens.HasValue && turns[1].KvPos.HasValue,
            $"Expected prompt_tokens and kv_pos on Turn 2 stderr diagnostics:\n{res.StdErr}");
        Assert.True(
            turns[1].PromptTokens < turns[1].KvPos,
            $"Expected Turn 2 delta prompt_tokens ({turns[1].PromptTokens}) < cumulative kv_pos ({turns[1].KvPos}).");
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F10")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F10_02_CrossTurnMemoryRecallWithoutRePrompting()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Coherent_4B_Gltb, "Coherent 4B Instruct .gltb");
        const string stdin =
            "Our team name is GLACIER-4060. Please repeat it back to confirm.\n" +
            "What is our team name?\n" +
            "/exit\n";

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["chat", model, "--device", E2EConfig.Rtx4060Query, "--ctx", "2048", "--kv", "q4", "--max-tokens", "32", "--temp", "0.0"],
            stdinText: stdin,
            timeout: TimeSpan.FromMinutes(2));

        Assert.Equal(0, res.ExitCode);
        Assert.Contains("GLACIER-4060", res.StdOut, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("I'm sorry", res.StdOut, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F10")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F10_03_Turn2PrefillSpeedupViaKvReuse()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        string longTurn1 = E2EConfig.BuildDeterministicPrompt(256, "Acknowledge briefly.");
        string stdin = $"{longTurn1}\nSay OK.\n/exit\n";

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["chat", model, "--device", E2EConfig.Rtx4060Query, "--ctx", "1024", "--max-tokens", "8", "--temp", "0.0", "--stats"],
            stdinText: stdin,
            timeout: TimeSpan.FromMinutes(2));

        Assert.Equal(0, res.ExitCode);
        IReadOnlyList<ChatTurnStats> turns = ProcessRunner.ParseChatTurns(res.StdErr);
        Assert.True(turns.Count >= 2, $"Expected >= 2 turn stats in stderr:\n{res.StdErr}");
        Assert.True(turns[0].PrefillMs is > 0 && turns[1].PrefillMs is > 0);
        Assert.True(
            turns[1].PrefillMs < turns[0].PrefillMs,
            $"Expected Turn 2 delta prefill ({turns[1].PrefillMs} ms) faster than Turn 1 cold prefill ({turns[0].PrefillMs} ms).");
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F10")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F10_04_ChatTemplateCleanRendering_NoLeakedControlTags()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["chat", model, "--device", E2EConfig.Rtx4060Query, "--system", "You are terse.", "--temp", "0.0", "--max-tokens", "16"],
            stdinText: "Say OK\n/exit\n");

        Assert.Equal(0, res.ExitCode);
        Assert.False(string.IsNullOrWhiteSpace(res.StdOut));
        Assert.DoesNotContain("<|im_start|>", res.StdOut, StringComparison.Ordinal);
        Assert.DoesNotContain("<|im_end|>", res.StdOut, StringComparison.Ordinal);
        Assert.DoesNotContain("<|endoftext|>", res.StdOut, StringComparison.Ordinal);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F10")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F10_05_DeepSeekR1ChatTemplateCompatibility()
    {
        // Convert/encode a minimal DeepSeek-R1-Distill-Qwen model layer or run against DeepSeek-R1 GGUF-derived .gltb.
        string src = E2EConfig.RequireFile(E2EConfig.DeepSeekR1_8B_Gguf, "DeepSeek-R1-0528-Qwen3-8B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f10_05_");
        string dsGltb = tmp.FilePath("ds_r1_8b.gltb");

        ProcessResult enc = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", dsGltb, "--bpw", "0.55", "--device", E2EConfig.Rtx4060Query, "--max-layers", "2"],
            timeout: TimeSpan.FromMinutes(10));
        Assert.Equal(0, enc.ExitCode);

        ProcessResult chat = await ProcessRunner.RunCliAsync(
            ["chat", dsGltb, "--device", E2EConfig.Rtx4060Query, "--temp", "0.0", "--max-tokens", "12"],
            stdinText: "Hello\nHow are you?\n/exit\n",
            timeout: TimeSpan.FromMinutes(2));

        Assert.Equal(0, chat.ExitCode);
        Assert.DoesNotContain("<|im_start|>", chat.StdOut, StringComparison.Ordinal);
    }

    // ==================== F11: Daily-Use CLI chat & serve ====================

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F11")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F11_01_ChatStdinStdoutCleanlinessAndSystemFlag()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["chat", model, "--device", E2EConfig.Rtx4060Query, "--system", "Reply with one word only.", "--temp", "0.0", "--max-tokens", "16", "--stats"],
            stdinText: "Say Pong\n/exit\n");

        Assert.Equal(0, res.ExitCode);
        Assert.False(string.IsNullOrWhiteSpace(res.StdOut));
        Assert.DoesNotContain("kv_pos=", res.StdOut, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("kv_pos", res.StdErr, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F11")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F11_02_ChatSamplingFlagsAccepted()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["chat", model, "--device", E2EConfig.Rtx4060Query, "--ctx", "1024", "--kv", "q4", "--temp", "0.2", "--top-p", "0.9", "--top-k", "40", "--max-tokens", "24"],
            stdinText: "Hi\n/exit\n");

        Assert.Equal(0, res.ExitCode);
        Assert.False(string.IsNullOrWhiteSpace(res.StdOut));
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F11")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F11_03_ServeHealthAndOpenAiModelsEndpoints()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        await using OpenAiHttpClient client = await OpenAiHttpClient.StartServerAsync(
            model,
            ["--device", E2EConfig.Rtx4060Query, "--ctx", "1024", "--kv", "q4"]);

        (HttpStatusCode hStatus, JsonObject? hBody, string hRaw) = await client.GetJsonAsync("/health");
        Assert.Equal(HttpStatusCode.OK, hStatus);
        Assert.NotNull(hBody);
        Assert.Equal("ok", hBody!["status"]?.GetValue<string>());
        Assert.False(string.IsNullOrWhiteSpace(hBody["model"]?.GetValue<string>()), $"Missing model in /health: {hRaw}");

        (HttpStatusCode mStatus, JsonObject? mBody, string mRaw) = await client.GetJsonAsync("/v1/models");
        Assert.Equal(HttpStatusCode.OK, mStatus);
        Assert.NotNull(mBody);
        Assert.Equal("list", mBody!["object"]?.GetValue<string>());
        JsonArray? data = mBody["data"]?.AsArray();
        Assert.True(data is { Count: > 0 }, $"Expected non-empty data array in /v1/models: {mRaw}");
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F11")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F11_04_ServePostChatCompletionsSchemaCompliance()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        await using OpenAiHttpClient client = await OpenAiHttpClient.StartServerAsync(
            model,
            ["--device", E2EConfig.Rtx4060Query, "--ctx", "1024", "--kv", "q4"]);

        var payload = new
        {
            model = "qwen3-4b",
            messages = new[] { new { role = "user", content = "Reply OK" } },
            max_tokens = 16,
            temperature = 0.0
        };

        (HttpStatusCode status, JsonObject? body, string raw) = await client.PostChatCompletionsAsync(payload);
        Assert.Equal(HttpStatusCode.OK, status);
        Assert.NotNull(body);
        Assert.False(string.IsNullOrWhiteSpace(body!["id"]?.GetValue<string>()), $"Missing id: {raw}");
        Assert.Equal("chat.completion", body["object"]?.GetValue<string>());

        JsonObject? choice0 = body["choices"]?.AsArray().FirstOrDefault()?.AsObject();
        Assert.NotNull(choice0);
        Assert.Equal("assistant", choice0!["message"]?["role"]?.GetValue<string>());
        Assert.False(string.IsNullOrWhiteSpace(choice0["message"]?["content"]?.GetValue<string>()));

        JsonObject? usage = body["usage"]?.AsObject();
        Assert.NotNull(usage);
        int promptTokens = usage!["prompt_tokens"]!.GetValue<int>();
        int completionTokens = usage["completion_tokens"]!.GetValue<int>();
        int totalTokens = usage["total_tokens"]!.GetValue<int>();
        Assert.True(promptTokens > 0);
        Assert.True(completionTokens > 0);
        Assert.Equal(promptTokens + completionTokens, totalTokens);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F11")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F11_05_ServeMultiTurnPrefixKvReuse()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Coherent_4B_Gltb, "Coherent 4B Instruct .gltb");
        await using OpenAiHttpClient client = await OpenAiHttpClient.StartServerAsync(
            model,
            ["--device", E2EConfig.Rtx4060Query, "--ctx", "2048", "--kv", "q4"]);

        var turn1 = new
        {
            model = "qwen3-4b",
            messages = new[] { new { role = "user", content = "Session reference label is NORDIC-77. Acknowledge." } },
            max_tokens = 16,
            temperature = 0.0
        };
        (HttpStatusCode s1, JsonObject? b1, _) = await client.PostChatCompletionsAsync(turn1);
        Assert.Equal(HttpStatusCode.OK, s1);
        string assistant1 = b1!["choices"]![0]!["message"]!["content"]!.GetValue<string>();

        var turn2 = new
        {
            model = "qwen3-4b",
            messages = new[]
            {
                new { role = "user", content = "Session reference label is NORDIC-77. Acknowledge." },
                new { role = "assistant", content = assistant1 },
                new { role = "user", content = "What is the session reference label?" }
            },
            max_tokens = 24,
            temperature = 0.0
        };
        (HttpStatusCode s2, JsonObject? b2, string raw2) = await client.PostChatCompletionsAsync(turn2);
        Assert.Equal(HttpStatusCode.OK, s2);
        string assistant2 = b2!["choices"]![0]!["message"]!["content"]!.GetValue<string>();
        Assert.Contains("NORDIC-77", assistant2, StringComparison.OrdinalIgnoreCase);
        Assert.True(b2["usage"]!["prompt_tokens"]!.GetValue<int>() > 0, $"Invalid usage in {raw2}");
    }

    // ==================== F12: Native AOT & Multi-Machine Deploy ====================

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F12")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F12_01_CleanNativeAotSingleBinaryPublish_WinX64()
    {
        using var tmp = new TempDirectoryScope("glacier_aot_pub_");
        string outDir = tmp.FilePath("aot_out");

        ProcessResult res = await ProcessRunner.RunProcessAsync(
            "dotnet",
            ["publish", E2EConfig.LittleBitCliProjectPath, "-c", "Release", "-r", "win-x64", "-p:PublishAot=true", "--disable-build-servers", "-o", outDir],
            timeout: TimeSpan.FromMinutes(10),
            useBuildLock: true);

        Assert.Equal(0, res.ExitCode);
        Assert.DoesNotContain("warning IL", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain(": warning ", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.True(File.Exists(Path.Combine(outDir, "glacier-lbit.exe")), "Native AOT glacier-lbit.exe not produced.");
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F12")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F12_02_StandaloneAotBinaryIsolationRun_Rtx4060()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        using var tmp = new TempDirectoryScope("glacier_aot_iso_");
        string pubDir = tmp.FilePath("pub");
        string isolatedDir = tmp.FilePath("isolated");
        Directory.CreateDirectory(isolatedDir);

        ProcessResult pub = await ProcessRunner.RunProcessAsync(
            "dotnet",
            ["publish", E2EConfig.LittleBitCliProjectPath, "-c", "Release", "-r", "win-x64", "-p:PublishAot=true", "--disable-build-servers", "-o", pubDir],
            timeout: TimeSpan.FromMinutes(10),
            useBuildLock: true);
        Assert.Equal(0, pub.ExitCode);

        string isolatedExe = Path.Combine(isolatedDir, "glacier-lbit.exe");
        File.Copy(Path.Combine(pubDir, "glacier-lbit.exe"), isolatedExe, overwrite: true);

        var env = new Dictionary<string, string?> { ["DOTNET_ROOT"] = null };
        ProcessResult help = await ProcessRunner.RunCliAsync(["--help"], envOverrides: env, executableOverride: isolatedExe, workingDirectory: isolatedDir);
        ProcessResult run = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "Hello", "--temp", "0.0", "--max-tokens", "8", "--raw"],
            envOverrides: env,
            executableOverride: isolatedExe,
            workingDirectory: isolatedDir);

        Assert.Equal(0, help.ExitCode);
        Assert.Equal(0, run.ExitCode);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F12")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDualGpu")]
    public async Task T1_F12_03_StandaloneAotBinaryOnLocalAmd890m()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        using var tmp = new TempDirectoryScope("glacier_aot_890m_");
        string pubDir = tmp.FilePath("pub");

        ProcessResult pub = await ProcessRunner.RunProcessAsync(
            "dotnet",
            ["publish", E2EConfig.LittleBitCliProjectPath, "-c", "Release", "-r", "win-x64", "-p:PublishAot=true", "--disable-build-servers", "-o", pubDir],
            timeout: TimeSpan.FromMinutes(10),
            useBuildLock: true);
        Assert.Equal(0, pub.ExitCode);

        string aotExe = Path.Combine(pubDir, "glacier-lbit.exe");
        ProcessResult run = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Amd890mQuery, "--prompt", "Hello", "--temp", "0.0", "--max-tokens", "12", "--raw"],
            executableOverride: aotExe);

        Assert.Equal(0, run.ExitCode);
        Assert.Contains("890M", run.CombinedOutput, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F12")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "RemoteLan")]
    public async Task T1_F12_04_SshDeployAndBenchmarkOnWindowsRtx3060()
    {
        string sshHost = E2EConfig.RequireSshTarget(E2EConfig.SshWindowsRtx3060Host, "GLACIER_SSH_WIN_HOST", "Windows RTX 3060");
        using var tmp = new TempDirectoryScope("glacier_ssh_win_");
        string pubDir = tmp.FilePath("pub");

        ProcessResult pub = await ProcessRunner.RunProcessAsync(
            "dotnet",
            ["publish", E2EConfig.LittleBitCliProjectPath, "-c", "Release", "-r", "win-x64", "-p:PublishAot=true", "--disable-build-servers", "-o", pubDir],
            timeout: TimeSpan.FromMinutes(10),
            useBuildLock: true);
        Assert.Equal(0, pub.ExitCode);

        ProcessResult ping = await GpuAndSshProbe.RunSshAsync(sshHost, "echo ok");
        Assert.Equal(0, ping.ExitCode);

        ProcessResult mkdirRes = await GpuAndSshProbe.RunSshAsync(
            sshHost,
            "cmd /c if not exist C:\\GlacierE2E mkdir C:\\GlacierE2E");
        Assert.Equal(0, mkdirRes.ExitCode);

        ProcessResult scpRes = await GpuAndSshProbe.CopyFileToRemoteAsync(
            Path.Combine(pubDir, "glacier-lbit.exe"),
            sshHost,
            "C:/GlacierE2E/glacier-lbit.exe");
        Assert.Equal(0, scpRes.ExitCode);

        ProcessResult devRes = await GpuAndSshProbe.RunSshAsync(
            sshHost,
            "C:\\GlacierE2E\\glacier-lbit.exe devices && C:\\GlacierE2E\\glacier-lbit.exe bench --device 3060 --rows 4096 --cols 14336 --iters 20");
        Assert.Equal(0, devRes.ExitCode);
        Assert.Contains("3060", devRes.CombinedOutput, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F12")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "RemoteLan")]
    public async Task T1_F12_05_SshVerificationOnLinuxAmd890m()
    {
        string sshHost = E2EConfig.RequireSshTarget(E2EConfig.SshLinux890mHost, "GLACIER_SSH_LINUX_HOST", "Linux AMD 890M");
        ProcessResult probe = await GpuAndSshProbe.RunSshAsync(
            sshHost,
            "echo ok && uname -s && dotnet --version && ls -d /dev/dri/renderD*");

        Assert.Equal(0, probe.ExitCode);
        Assert.Contains("Linux", probe.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("renderD", probe.CombinedOutput, StringComparison.OrdinalIgnoreCase);
    }
}
