using Glacier.LittleBit.E2ETests.Harness;
using Xunit;

namespace Glacier.LittleBit.E2ETests.Tier1;

[Collection(GpuAndBuildSerialCollection.Name)]
public sealed class Tier1_R1KernelTests
{
    private static void AssertNoNumericalCorruption(string text)
    {
        Assert.DoesNotContain("NaN", text, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("Infinity", text, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("DXGI_ERROR", text, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("[ERROR]", text, StringComparison.OrdinalIgnoreCase);
    }

    // ==================== F1: Barrier Elimination & Residual Fusion ====================

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F1")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F01_01_DeterministicGreedyDecode_4B()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        string[] args = ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "2 + 2 =", "--temp", "0.0", "--max-tokens", "16", "--raw"];

        ProcessResult run1 = await ProcessRunner.RunCliAsync(args);
        ProcessResult run2 = await ProcessRunner.RunCliAsync(args);

        Assert.Equal(0, run1.ExitCode);
        Assert.Equal(0, run2.ExitCode);

        string out1 = ProcessRunner.StripStatsFooter(run1.StdOut);
        string out2 = ProcessRunner.StripStatsFooter(run2.StdOut);

        Assert.False(string.IsNullOrWhiteSpace(out1), "Greedy decode output should not be empty.");
        Assert.Equal(out1, out2);
        AssertNoNumericalCorruption(run1.CombinedOutput);
        AssertNoNumericalCorruption(run2.CombinedOutput);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F1")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F01_02_DeepResidualStackStability_8B()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Gltb, "Qwen3-8B .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "Explain binary search concisely.", "--temp", "0.0", "--max-tokens", "64", "--raw"]);

        Assert.Equal(0, res.ExitCode);
        string generated = ProcessRunner.StripStatsFooter(res.StdOut);
        Assert.False(string.IsNullOrWhiteSpace(generated));
        AssertNoNumericalCorruption(res.CombinedOutput);

        CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(res.CombinedOutput);
        Assert.True(stats.DecodeTokens is > 0, $"Expected decode token count > 0 in output:\n{res.CombinedOutput}");
        Assert.True(stats.DecodeTokPerSec is > 0, $"Expected decode tok/s > 0 in output:\n{res.CombinedOutput}");
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F1")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F01_03_LongSingleSequenceDecodeCoherence_4B()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "Write a step-by-step guide to sorting:", "--temp", "0.0", "--max-tokens", "256", "--ctx", "1024", "--raw"],
            timeout: TimeSpan.FromMinutes(2));

        Assert.Equal(0, res.ExitCode);
        Assert.False(res.TimedOut);
        AssertNoNumericalCorruption(res.CombinedOutput);

        CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(res.CombinedOutput);
        Assert.True(stats.DecodeTokens is >= 16, $"Expected sustained decode steps >= 16, got {stats.DecodeTokens}.\n{res.CombinedOutput}");
        Assert.True(stats.DecodeTokPerSec is > 0);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F1")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F01_04_Q4EmbeddingAndHeadResidualParity()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Q4eh_Gltb, "Qwen3-8B-q4eh .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "int main() {", "--temp", "0.0", "--max-tokens", "32", "--raw"]);

        Assert.Equal(0, res.ExitCode);
        AssertNoNumericalCorruption(res.CombinedOutput);
        Assert.False(string.IsNullOrWhiteSpace(ProcessRunner.StripStatsFooter(res.StdOut)));

        CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(res.CombinedOutput);
        Assert.True(stats.DecodeTokPerSec is > 0 && double.IsFinite(stats.DecodeTokPerSec.Value));
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F1")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F01_05_RepeatedColdStartDeterminism_8B()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Gltb, "Qwen3-8B .gltb");
        string[] args = ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "2 + 2 =", "--temp", "0.0", "--max-tokens", "24", "--raw"];

        var outputs = new List<string>(3);
        for (int i = 0; i < 3; i++)
        {
            ProcessResult res = await ProcessRunner.RunCliAsync(args);
            Assert.Equal(0, res.ExitCode);
            AssertNoNumericalCorruption(res.CombinedOutput);
            outputs.Add(ProcessRunner.StripStatsFooter(res.StdOut));
        }

        Assert.False(string.IsNullOrWhiteSpace(outputs[0]));
        Assert.Equal(outputs[0], outputs[1]);
        Assert.Equal(outputs[0], outputs[2]);
    }

    // ==================== F2: Coalesced 128-bit Load4 GEMV ====================

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F2")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F02_01_LargeLmHead_151936x4096_NoTdrExecution()
    {
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["bench", "--device", E2EConfig.Rtx4060Query, "--rows", "151936", "--cols", "4096", "--iters", "30"],
            timeout: TimeSpan.FromSeconds(45));

        Assert.Equal(0, res.ExitCode);
        Assert.False(res.TimedOut, "Large 151936x4096 lm_head GEMV benchmark timed out (possible GPU TDR hang).");
        AssertNoNumericalCorruption(res.CombinedOutput);

        CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(res.CombinedOutput);
        Assert.True(stats.BenchUsPerOp is > 0, $"Expected bench us/op telemetry:\n{res.CombinedOutput}");
        Assert.True(stats.BenchMaxDiff is < 1e-4, $"Expected GEMV numerical parity maxDiff < 1e-4, got {stats.BenchMaxDiff}:\n{res.CombinedOutput}");
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F2")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F02_02_Q4AlignedGemv_Q4eh_Load4Execution()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Q4eh_Gltb, "Qwen3-8B-q4eh .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "The capital of France is", "--temp", "0.0", "--max-tokens", "12", "--raw"]);

        Assert.Equal(0, res.ExitCode);
        AssertNoNumericalCorruption(res.CombinedOutput);

        string text = ProcessRunner.StripStatsFooter(res.StdOut);
        Assert.Contains("Paris", text, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F2")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F02_03_Ltb2StageGemv_4B_Dim2560()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "def fib(n):", "--temp", "0.0", "--max-tokens", "32", "--raw"]);

        Assert.Equal(0, res.ExitCode);
        AssertNoNumericalCorruption(res.CombinedOutput);

        string generated = ProcessRunner.StripStatsFooter(res.StdOut);
        Assert.False(string.IsNullOrWhiteSpace(generated));
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F2")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F02_04_OnDiskGltbV1BackwardCompatibility()
    {
        string[] models =
        [
            E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb"),
            E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Gltb, "Qwen3-8B .gltb"),
            E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Q4eh_Gltb, "Qwen3-8B-q4eh .gltb")
        ];

        foreach (string modelPath in models)
        {
            GltbInspectionResult parsed = GltbBinaryInspector.Inspect(modelPath, validateFloatFiniteness: false);
            Assert.Equal(1u, parsed.Header.Version);
            Assert.Equal(64ul, parsed.Header.TensorDataOffset);
            Assert.All(parsed.Tensors, t => Assert.Equal(0ul, t.ByteOffset % 64ul));

            ProcessResult inspectRes = await ProcessRunner.RunCliAsync(["inspect", modelPath]);
            Assert.Equal(0, inspectRes.ExitCode);
            Assert.Contains("FITS", inspectRes.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        }
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F2")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDualGpu")]
    public async Task T1_F02_05_Amd890m_Load4GemvAndRunParity()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Q4eh_Gltb, "Qwen3-8B-q4eh .gltb");

        ProcessResult bench890 = await ProcessRunner.RunCliAsync(
            ["bench", "--device", E2EConfig.Amd890mQuery, "--rows", "4096", "--cols", "14336", "--iters", "30"]);
        Assert.Equal(0, bench890.ExitCode);
        AssertNoNumericalCorruption(bench890.CombinedOutput);

        ProcessResult run4060 = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "The capital of France is", "--temp", "0.0", "--max-tokens", "12", "--raw"]);
        ProcessResult run890 = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Amd890mQuery, "--prompt", "The capital of France is", "--temp", "0.0", "--max-tokens", "12", "--raw"]);

        Assert.Equal(0, run4060.ExitCode);
        Assert.Equal(0, run890.ExitCode);
        Assert.Contains("AMD", run890.CombinedOutput, StringComparison.OrdinalIgnoreCase);

        string out4060 = ProcessRunner.StripStatsFooter(run4060.StdOut);
        string out890 = ProcessRunner.StripStatsFooter(run890.StdOut);
        Assert.Equal(out4060, out890);
    }

    // ==================== F3: Batched Prefill GEMM & VRAM Guard ====================

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F3")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F03_01_MultiTokenPrefillCausalParity_64Tokens()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        string prompt = E2EConfig.BuildDeterministicPrompt(64, "Summary:");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", prompt, "--temp", "0.0", "--max-tokens", "16", "--stats", "--raw"]);

        Assert.Equal(0, res.ExitCode);
        AssertNoNumericalCorruption(res.CombinedOutput);

        CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(res.CombinedOutput);
        Assert.True(stats.PromptTokens is >= 50, $"Expected ~64 prompt tokens, got {stats.PromptTokens}.\n{res.CombinedOutput}");
        Assert.True(stats.PrefillTokPerSec is > 0 && stats.DecodeTokPerSec is > 0, $"Missing prefill/decode tok/s:\n{res.CombinedOutput}");
        Assert.True(
            stats.PrefillTokPerSec > stats.DecodeTokPerSec,
            $"Expected batched prefill ({stats.PrefillTokPerSec:F1} tok/s) > decode ({stats.DecodeTokPerSec:F1} tok/s).");
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F3")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F03_02_ChunkedLongPromptPrefill_512Tokens()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Q4eh_Gltb, "Qwen3-8B-q4eh .gltb");
        string prompt = E2EConfig.BuildDeterministicPrompt(512, "Q:");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", prompt, "--ctx", "1024", "--temp", "0.0", "--max-tokens", "16", "--stats", "--raw"]);

        Assert.Equal(0, res.ExitCode);
        AssertNoNumericalCorruption(res.CombinedOutput);

        CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(res.CombinedOutput);
        Assert.True(stats.PromptTokens is >= 450, $"Expected >= 450 prompt tokens, got {stats.PromptTokens}.");
        Assert.True(stats.PrefillTokPerSec is > 0 && stats.DecodeTokPerSec is > 0);
        Assert.True(
            stats.PrefillTokPerSec >= stats.DecodeTokPerSec * 2.0,
            $"Expected batched prefill >= 2x decode on 512+ tokens: prefill={stats.PrefillTokPerSec:F1}, decode={stats.DecodeTokPerSec:F1}.");
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F3")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F03_03_VramBudgetGuardRtx4060CeilingCompliance()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Q4eh_Gltb, "Qwen3-8B-q4eh .gltb");
        string prompt = E2EConfig.BuildDeterministicPrompt(256, "Answer:");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--ctx", "2048", "--kv", "q4", "--prompt", prompt, "--temp", "0.0", "--max-tokens", "16", "--stats", "--raw"]);

        Assert.Equal(0, res.ExitCode);
        AssertNoNumericalCorruption(res.CombinedOutput);
        Assert.DoesNotContain("PCIe spill", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);

        CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(res.CombinedOutput);
        Assert.True(stats.VramUsedMiB is > 0, $"Missing VRAM telemetry:\n{res.CombinedOutput}");
        Assert.True(
            stats.VramUsedMiB <= E2EConfig.Rtx4060UsableVramMiB,
            $"VRAM used ({stats.VramUsedMiB:F1} MiB) exceeded RTX 4060 usable ceiling ({E2EConfig.Rtx4060UsableVramMiB:F1} MiB).");
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F3")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F03_04_Fp16VsQ4KvCachePrefillExecution()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        string prompt = E2EConfig.BuildDeterministicPrompt(64, "Next:");

        ProcessResult fp16 = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--ctx", "2048", "--kv", "fp16", "--prompt", prompt, "--temp", "0.0", "--max-tokens", "16", "--stats", "--raw"]);
        ProcessResult q4 = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--ctx", "2048", "--kv", "q4", "--prompt", prompt, "--temp", "0.0", "--max-tokens", "16", "--stats", "--raw"]);

        Assert.Equal(0, fp16.ExitCode);
        Assert.Equal(0, q4.ExitCode);

        CliTelemetrySnapshot fp16Stats = ProcessRunner.ParseTelemetry(fp16.CombinedOutput);
        CliTelemetrySnapshot q4Stats = ProcessRunner.ParseTelemetry(q4.CombinedOutput);

        Assert.True(fp16Stats.VramUsedMiB is > 0 && q4Stats.VramUsedMiB is > 0);
        Assert.True(
            q4Stats.VramUsedMiB < fp16Stats.VramUsedMiB,
            $"Expected --kv q4 VRAM ({q4Stats.VramUsedMiB:F1} MiB) < --kv fp16 VRAM ({fp16Stats.VramUsedMiB:F1} MiB).");
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F3")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F03_05_SingleTokenPromptPrefillEdgeEquivalence()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "Hello", "--temp", "0.0", "--max-tokens", "8", "--stats", "--raw"]);

        Assert.Equal(0, res.ExitCode);
        AssertNoNumericalCorruption(res.CombinedOutput);

        CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(res.CombinedOutput);
        Assert.True(stats.PromptTokens is >= 1 and <= 4, $"Expected single/tiny prompt token count, got {stats.PromptTokens}.");
        Assert.True(stats.DecodeTokens is > 0);
    }

    // ==================== F4: R1 Parity & Dual-GPU Benchmarks ====================

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F4")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F04_01_Rtx4060Benchmark_Qwen3_8B()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Gltb, "Qwen3-8B .gltb");
        string prompt = E2EConfig.BuildDeterministicPrompt(128, "Output:");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", prompt, "--temp", "0.0", "--max-tokens", "64", "--stats", "--raw"]);

        Assert.Equal(0, res.ExitCode);
        Assert.Contains("4060", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);

        CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(res.CombinedOutput);
        Assert.True(stats.PrefillTokPerSec is > 0);
        Assert.True(stats.DecodeTokPerSec is > 0);
        Assert.True(stats.VramUsedMiB is > 0 and <= E2EConfig.Rtx4060UsableVramMiB);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F4")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F04_02_Rtx4060Benchmark_Qwen3_8B_Q4eh()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Q4eh_Gltb, "Qwen3-8B-q4eh .gltb");
        string prompt = E2EConfig.BuildDeterministicPrompt(128, "Output:");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", prompt, "--temp", "0.0", "--max-tokens", "64", "--stats", "--raw"]);

        Assert.Equal(0, res.ExitCode);
        Assert.False(res.TimedOut);
        AssertNoNumericalCorruption(res.CombinedOutput);

        CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(res.CombinedOutput);
        Assert.True(stats.PrefillTokPerSec is > 0);
        Assert.True(stats.DecodeTokPerSec is > 0);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F4")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDualGpu")]
    public async Task T1_F04_03_Amd890mBenchmark_Both8BModels()
    {
        string[] models =
        [
            E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Gltb, "Qwen3-8B .gltb"),
            E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Q4eh_Gltb, "Qwen3-8B-q4eh .gltb")
        ];
        string prompt = E2EConfig.BuildDeterministicPrompt(128, "Output:");

        foreach (string model in models)
        {
            ProcessResult res = await ProcessRunner.RunCliAsync(
                ["run", model, "--device", E2EConfig.Amd890mQuery, "--prompt", prompt, "--temp", "0.0", "--max-tokens", "32", "--stats", "--raw"]);

            Assert.Equal(0, res.ExitCode);
            Assert.Contains("890M", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);

            CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(res.CombinedOutput);
            Assert.True(stats.PrefillTokPerSec is > 0);
            Assert.True(stats.DecodeTokPerSec is > 0);
        }
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F4")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDualGpu")]
    public async Task T1_F04_04_CrossGpuGreedyTokenParity_4060Vs890m()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        const string prompt = "List 3 prime numbers:";

        ProcessResult r4060 = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", prompt, "--temp", "0.0", "--max-tokens", "24", "--raw"]);
        ProcessResult r890 = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Amd890mQuery, "--prompt", prompt, "--temp", "0.0", "--max-tokens", "24", "--raw"]);

        Assert.Equal(0, r4060.ExitCode);
        Assert.Equal(0, r890.ExitCode);

        string out4060 = ProcessRunner.StripStatsFooter(r4060.StdOut);
        string out890 = ProcessRunner.StripStatsFooter(r890.StdOut);
        Assert.False(string.IsNullOrWhiteSpace(out4060));
        Assert.Equal(out4060, out890);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F4")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDualGpu")]
    public async Task T1_F04_05_OptimizedVsBaselineSpeedupGate()
    {
        // Recorded pre-R1 baseline on qwen3-8b-0.55bpw-q4eh.gltb:
        // RTX 4060: prefill 46.3 tok/s @ 201 toks, decode 43.1 tok/s @ 23 toks (47.4 @ 5 toks).
        // AMD 890M: prefill 25.2 tok/s @ 201 toks, decode 21.7 tok/s @ 23 toks (23.4 @ 5 toks).
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Q4eh_Gltb, "Qwen3-8B-q4eh .gltb");
        string longPrompt = E2EConfig.BuildDeterministicPrompt(256, "Continue:");
        string shortPrompt = E2EConfig.BuildDeterministicPrompt(12, "Continue:");

        ProcessResult r4060Long = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", longPrompt, "--temp", "0.0", "--max-tokens", "64", "--stats", "--raw"]);
        ProcessResult r890Long = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Amd890mQuery, "--prompt", longPrompt, "--temp", "0.0", "--max-tokens", "64", "--stats", "--raw"]);
        ProcessResult r4060Short = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", shortPrompt, "--temp", "0.0", "--max-tokens", "64", "--stats", "--raw"]);
        ProcessResult r890Short = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Amd890mQuery, "--prompt", shortPrompt, "--temp", "0.0", "--max-tokens", "64", "--stats", "--raw"]);

        Assert.Equal(0, r4060Long.ExitCode);
        Assert.Equal(0, r890Long.ExitCode);
        Assert.Equal(0, r4060Short.ExitCode);
        Assert.Equal(0, r890Short.ExitCode);

        CliTelemetrySnapshot s4060Long = ProcessRunner.ParseTelemetry(r4060Long.CombinedOutput);
        CliTelemetrySnapshot s890Long = ProcessRunner.ParseTelemetry(r890Long.CombinedOutput);
        CliTelemetrySnapshot s4060Short = ProcessRunner.ParseTelemetry(r4060Short.CombinedOutput);
        CliTelemetrySnapshot s890Short = ProcessRunner.ParseTelemetry(r890Short.CombinedOutput);

        Assert.True(s4060Long.PrefillTokPerSec > 75.0, $"Expected RTX 4060 batched prefill > 75 tok/s, got {s4060Long.PrefillTokPerSec}");
        Assert.True(s890Long.PrefillTokPerSec > 35.0, $"Expected AMD 890M batched prefill > 35 tok/s, got {s890Long.PrefillTokPerSec}");
        Assert.True(s890Long.DecodeTokPerSec > 24.5, $"Expected AMD 890M 258-tok decode > 24.5 tok/s, got {s890Long.DecodeTokPerSec}");
        Assert.True(s4060Short.DecodeTokPerSec > 46.0, $"Expected RTX 4060 short-prompt optimized decode > 46.0 tok/s, got {s4060Short.DecodeTokPerSec}");
        Assert.True(s890Short.DecodeTokPerSec > 26.0, $"Expected AMD 890M short-prompt optimized decode > 26.0 tok/s, got {s890Short.DecodeTokPerSec}");
    }
}
