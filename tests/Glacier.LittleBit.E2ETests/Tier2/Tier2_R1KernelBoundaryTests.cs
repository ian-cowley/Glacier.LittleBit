using Glacier.LittleBit.E2ETests.Harness;
using Xunit;

namespace Glacier.LittleBit.E2ETests.Tier2;

[Collection(GpuAndBuildSerialCollection.Name)]
public sealed class Tier2_R1KernelBoundaryTests
{
    private static void AssertNoCrashOrGpuFault(ProcessResult res)
    {
        Assert.False(res.TimedOut, $"Process timed out (possible GPU hang/deadlock):\n{res.CombinedOutput}");
        Assert.DoesNotContain("DXGI_ERROR", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("Unhandled exception", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("0xC0000005", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("DivideByZero", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
    }

    private static void AssertNoNumericalCorruption(string output)
    {
        Assert.DoesNotContain("NaN", output, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("Infinity", output, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("DXGI_ERROR", output, StringComparison.OrdinalIgnoreCase);
    }

    // ==================== F1: Barrier Elimination & Residual Fusion Boundaries ====================

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F1")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F01_01_MaxTokensZeroBoundary()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "Hello", "--max-tokens", "0", "--temp", "0.0", "--raw"],
            timeout: TimeSpan.FromMinutes(1));

        AssertNoCrashOrGpuFault(res);
        AssertNoNumericalCorruption(res.CombinedOutput);
        if (res.ExitCode == 0)
        {
            Assert.True(string.IsNullOrEmpty(ProcessRunner.StripStatsFooter(res.StdOut)),
                $"Expected zero generated tokens for --max-tokens 0, got:\n{res.StdOut}");
        }
        else
        {
            Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
        }
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F1")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F01_02_MaxTokensNegativeInvalidCount()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "Hello", "--max-tokens", "-1", "--raw"],
            timeout: TimeSpan.FromMinutes(1));

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F1")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F01_03_ResidualAccumulationAtHighTemperature()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "Test", "--temp", "2.0", "--max-tokens", "64", "--raw"]);

        Assert.Equal(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        AssertNoNumericalCorruption(res.CombinedOutput);
        Assert.False(string.IsNullOrWhiteSpace(ProcessRunner.StripStatsFooter(res.StdOut)));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F1")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F01_04_ContextBoundaryHit_PosAtCtxMinusOne()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        string prompt = E2EConfig.BuildDeterministicPrompt(10, "Continue:");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", prompt, "--ctx", "32", "--max-tokens", "30", "--temp", "0.0", "--raw"],
            timeout: TimeSpan.FromMinutes(1));

        AssertNoCrashOrGpuFault(res);
        AssertNoNumericalCorruption(res.CombinedOutput);
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
        if (res.ExitCode == 0)
        {
            Assert.False(string.IsNullOrWhiteSpace(res.StdOut));
        }
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F1")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F01_05_ConsecutiveBackToBackRunResourceCleanup()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        string[] args = ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "Count: 1, 2,", "--temp", "0.0", "--max-tokens", "12", "--raw"];

        string? firstOut = null;
        for (int i = 0; i < 5; i++)
        {
            ProcessResult res = await ProcessRunner.RunCliAsync(args);
            Assert.Equal(0, res.ExitCode);
            AssertNoCrashOrGpuFault(res);
            AssertNoNumericalCorruption(res.CombinedOutput);

            string output = ProcessRunner.StripStatsFooter(res.StdOut);
            Assert.False(string.IsNullOrWhiteSpace(output));
            firstOut ??= output;
            Assert.Equal(firstOut, output);
        }
    }

    // ==================== F2: Coalesced 128-bit Load4 GEMV Boundaries ====================

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F2")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F02_01_OddNon16ByteAlignedMatrixDimensions()
    {
        ProcessResult bench = await ProcessRunner.RunCliAsync(
            ["bench", "--device", E2EConfig.Rtx4060Query, "--rows", "129", "--cols", "131", "--iters", "5"],
            timeout: TimeSpan.FromSeconds(45));

        AssertNoCrashOrGpuFault(bench);
        if (bench.ExitCode == 0)
        {
            AssertNoNumericalCorruption(bench.CombinedOutput);
            CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(bench.CombinedOutput);
            Assert.True(
                stats.BenchMaxDiff is <= 1e-3,
                $"Expected non-null BenchMaxDiff <= 1e-3 on odd dims, got {stats.BenchMaxDiff}:\n{bench.CombinedOutput}");
        }
        else
        {
            Assert.False(string.IsNullOrWhiteSpace(bench.CombinedOutput));
        }

        using var tmp = new TempDirectoryScope("glacier_t2_f02_01_");
        string oddGltb = tmp.FilePath("odd_dims.gltb");
        GltbBinaryInspector.CreateMinimalSyntheticGltb(oddGltb, rows: 129, cols: 131);
        ProcessResult inspect = await ProcessRunner.RunCliAsync(["inspect", oddGltb]);
        AssertNoCrashOrGpuFault(inspect);
        Assert.False(string.IsNullOrWhiteSpace(inspect.CombinedOutput));
        if (inspect.ExitCode == 0)
        {
            Assert.False(string.IsNullOrWhiteSpace(inspect.StdOut));
        }
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F2")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F02_02_CorruptLtb2TensorMagicOrTruncatedPayload()
    {
        string source = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(source, validateFloatFiniteness: false);
        GltbTensorInfo targetTensor = parsed.Tensors.First(t => t.Kind == GltbBinaryInspector.KindLittleBit2);

        using var tmp = new TempDirectoryScope("glacier_t2_f02_02_");
        string corruptMagicPath = tmp.FilePath("corrupt_ltb2.gltb");
        File.Copy(source, corruptMagicPath, overwrite: true);
        using (var fs = new FileStream(corruptMagicPath, FileMode.Open, FileAccess.Write, FileShare.None))
        {
            fs.Position = checked((long)targetTensor.ByteOffset);
            fs.Write("BAD!"u8);
        }

        ProcessResult corruptRes = await ProcessRunner.RunCliAsync(
            ["run", corruptMagicPath, "--device", E2EConfig.Rtx4060Query, "--prompt", "Hi", "--max-tokens", "4"]);
        Assert.NotEqual(0, corruptRes.ExitCode);
        AssertNoCrashOrGpuFault(corruptRes);
        Assert.False(string.IsNullOrWhiteSpace(corruptRes.CombinedOutput));

        string truncatedPath = tmp.FilePath("truncated.gltb");
        byte[] prefix = new byte[256];
        using (var srcFs = new FileStream(source, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            srcFs.ReadExactly(prefix);
        }
        await File.WriteAllBytesAsync(truncatedPath, prefix);

        ProcessResult truncRes = await ProcessRunner.RunCliAsync(
            ["run", truncatedPath, "--device", E2EConfig.Rtx4060Query, "--prompt", "Hi", "--max-tokens", "4"]);
        Assert.NotEqual(0, truncRes.ExitCode);
        AssertNoCrashOrGpuFault(truncRes);
        Assert.False(string.IsNullOrWhiteSpace(truncRes.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F2")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F02_03_MinimalTinyVocabDimensions_16x64()
    {
        ProcessResult bench = await ProcessRunner.RunCliAsync(
            ["bench", "--device", E2EConfig.Rtx4060Query, "--rows", "16", "--cols", "64", "--iters", "5"],
            timeout: TimeSpan.FromSeconds(45));

        Assert.Equal(0, bench.ExitCode);
        AssertNoCrashOrGpuFault(bench);
        AssertNoNumericalCorruption(bench.CombinedOutput);
        CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(bench.CombinedOutput);
        Assert.True(
            stats.BenchMaxDiff is <= 1e-4,
            $"Expected non-null BenchMaxDiff <= 1e-4 on 16x64, got {stats.BenchMaxDiff}:\n{bench.CombinedOutput}");

        using var tmp = new TempDirectoryScope("glacier_t2_f02_03_");
        string tinyGltb = tmp.FilePath("tiny_16x64.gltb");
        GltbBinaryInspector.CreateMinimalSyntheticGltb(tinyGltb, rows: 16, cols: 64);
        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(tinyGltb, validateFloatFiniteness: false);
        Assert.Single(parsed.Tensors);
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F2")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F02_04_LargeRowCount151936Stress_Q4eh()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Q4eh_Gltb, "Qwen3-8B-q4eh .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "Write a concise summary of compute shaders:", "--temp", "0.0", "--max-tokens", "128", "--raw"],
            timeout: TimeSpan.FromMinutes(2));

        Assert.Equal(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        AssertNoNumericalCorruption(res.CombinedOutput);

        CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(res.CombinedOutput);
        Assert.True(stats.DecodeTokens is >= 32, $"Expected sustained large-vocab decode >= 32 tokens, got {stats.DecodeTokens}.");
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F2")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F02_05_UnsupportedGltbTensorKindId99()
    {
        string source = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        using var tmp = new TempDirectoryScope("glacier_t2_f02_05_");
        string patched = tmp.FilePath("bad_kind99.gltb");

        GltbBinaryInspector.CloneAndPatchGltbMetadata(source, patched, root =>
        {
            root["Tensors"]!.AsArray()[0]!["Kind"] = 99;
        });

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", patched, "--device", E2EConfig.Rtx4060Query, "--prompt", "Hi", "--max-tokens", "4"]);

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
    }

    // ==================== F3: Batched Prefill GEMM & VRAM Guard Boundaries ====================

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F3")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F03_01_EmptyPromptBoundary()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "", "--temp", "0.0", "--max-tokens", "8", "--raw"],
            timeout: TimeSpan.FromMinutes(1));

        AssertNoCrashOrGpuFault(res);
        AssertNoNumericalCorruption(res.CombinedOutput);
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
        if (res.ExitCode == 0)
        {
            Assert.False(string.IsNullOrWhiteSpace(res.StdOut));
        }
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F3")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F03_02_HugePromptExceedingCtx()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        await ProcessRunner.AssertInspectRtx4060FitsAsync(model, ctx: 512, kvMode: "fp16");

        string hugePrompt = E2EConfig.BuildDeterministicPrompt(2500, "End:");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", hugePrompt, "--ctx", "512", "--max-tokens", "8", "--stats", "--raw"],
            timeout: TimeSpan.FromMinutes(2));

        AssertNoCrashOrGpuFault(res);
        AssertNoNumericalCorruption(res.CombinedOutput);
        if (res.ExitCode == 0)
        {
            CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(res.CombinedOutput);
            Assert.True(
                stats.VramUsedMiB is > 0 and <= E2EConfig.Rtx4060UsableVramMiB,
                $"Expected finite runtime VRAM in (0, {E2EConfig.Rtx4060UsableVramMiB:F1}] MiB, got {stats.VramUsedMiB?.ToString("F1") ?? "<null>"} MiB.\n{res.CombinedOutput}");
        }
        else
        {
            Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
        }
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F3")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F03_03_VramBudgetExceedanceRejection()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Gltb, "Qwen3-8B .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--ctx", "131072", "--kv", "fp16", "--prompt", "Hi", "--max-tokens", "4"],
            timeout: TimeSpan.FromMinutes(1));

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.True(
            res.CombinedOutput.Contains("VRAM", StringComparison.OrdinalIgnoreCase) ||
            res.CombinedOutput.Contains("budget", StringComparison.OrdinalIgnoreCase) ||
            res.CombinedOutput.Contains("MiB", StringComparison.OrdinalIgnoreCase) ||
            res.CombinedOutput.Contains("exceed", StringComparison.OrdinalIgnoreCase),
            $"Expected clear VRAM budget exceedance diagnostic, got:\n{res.CombinedOutput}");
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F3")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F03_04_NonPowerOfTwoChunkBoundaryPromptLengths()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        int[] lengths = [31, 32, 33, 65, 129];

        foreach (int len in lengths)
        {
            string prompt = E2EConfig.BuildDeterministicPrompt(len, "Next:");
            ProcessResult res = await ProcessRunner.RunCliAsync(
                ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", prompt, "--ctx", "1024", "--temp", "0.0", "--max-tokens", "8", "--stats", "--raw"]);

            Assert.Equal(0, res.ExitCode);
            AssertNoCrashOrGpuFault(res);
            AssertNoNumericalCorruption(res.CombinedOutput);
            Assert.False(string.IsNullOrWhiteSpace(ProcessRunner.StripStatsFooter(res.StdOut)));

            CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(res.CombinedOutput);
            Assert.True(stats.PromptTokens is > 0, $"Missing prompt tokens for length {len}.");
        }
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F3")]
    [Trait("Phase", "M1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F03_05_InvalidCtxValues()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        foreach (string badCtx in new[] { "0", "-128", "abc" })
        {
            ProcessResult res = await ProcessRunner.RunCliAsync(
                ["run", model, "--device", E2EConfig.Rtx4060Query, "--ctx", badCtx, "--prompt", "Hi", "--max-tokens", "4"]);

            Assert.NotEqual(0, res.ExitCode);
            AssertNoCrashOrGpuFault(res);
            Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
        }
    }

    // ==================== F4: R1 Parity & Dual-GPU Benchmark Boundaries ====================

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F4")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F04_01_NonExistentDeviceSelector()
    {
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["bench", "--device", "nonexistent_gpu_99", "--rows", "256", "--cols", "256", "--iters", "5"]);

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F4")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F04_02_MissingGltbFilePath()
    {
        string missingPath = Path.Combine(E2EConfig.LittleBitModelsDir, "does_not_exist_e2e_999.gltb");

        ProcessResult inspectRes = await ProcessRunner.RunCliAsync(["inspect", missingPath]);
        ProcessResult runRes = await ProcessRunner.RunCliAsync(
            ["run", missingPath, "--device", E2EConfig.Rtx4060Query, "--prompt", "Hi", "--max-tokens", "4"]);

        Assert.NotEqual(0, inspectRes.ExitCode);
        Assert.NotEqual(0, runRes.ExitCode);
        AssertNoCrashOrGpuFault(inspectRes);
        AssertNoCrashOrGpuFault(runRes);
        Assert.False(string.IsNullOrWhiteSpace(inspectRes.CombinedOutput));
        Assert.False(string.IsNullOrWhiteSpace(runRes.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F4")]
    [Trait("Phase", "M3")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F04_03_UnknownCliFlagOnBenchAndRun()
    {
        ProcessResult benchRes = await ProcessRunner.RunCliAsync(
            ["bench", "--device", E2EConfig.Rtx4060Query, "--bogus-flag-xyz"]);

        Assert.NotEqual(0, benchRes.ExitCode);
        AssertNoCrashOrGpuFault(benchRes);
        Assert.False(string.IsNullOrWhiteSpace(benchRes.CombinedOutput));

        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        ProcessResult runRes = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "Hi", "--bogus-flag-xyz"]);

        Assert.NotEqual(0, runRes.ExitCode);
        AssertNoCrashOrGpuFault(runRes);
        Assert.False(string.IsNullOrWhiteSpace(runRes.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F4")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F04_04_ZeroByteAndCorruptNonGltbFile()
    {
        using var tmp = new TempDirectoryScope("glacier_t2_f04_04_");
        string emptyPath = tmp.FilePath("empty.gltb");
        string badPath = tmp.FilePath("bad.gltb");
        await File.WriteAllBytesAsync(emptyPath, []);
        await File.WriteAllTextAsync(badPath, "NOT A VALID GLTB FILE");

        foreach (string path in new[] { emptyPath, badPath })
        {
            ProcessResult inspectRes = await ProcessRunner.RunCliAsync(["inspect", path]);
            ProcessResult runRes = await ProcessRunner.RunCliAsync(
                ["run", path, "--device", E2EConfig.Rtx4060Query, "--prompt", "Hi", "--max-tokens", "4"]);

            Assert.NotEqual(0, inspectRes.ExitCode);
            Assert.NotEqual(0, runRes.ExitCode);
            AssertNoCrashOrGpuFault(inspectRes);
            AssertNoCrashOrGpuFault(runRes);
            Assert.False(string.IsNullOrWhiteSpace(inspectRes.CombinedOutput));
            Assert.False(string.IsNullOrWhiteSpace(runRes.CombinedOutput));
        }
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F4")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F04_05_BenchZeroItersBoundary()
    {
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["bench", "--device", E2EConfig.Rtx4060Query, "--rows", "256", "--cols", "256", "--iters", "0"]);

        AssertNoCrashOrGpuFault(res);
        AssertNoNumericalCorruption(res.CombinedOutput);
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
        if (res.ExitCode == 0)
        {
            CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(res.CombinedOutput);
            Assert.True(
                (stats.BenchUsPerOp.HasValue && double.IsFinite(stats.BenchUsPerOp.Value)) ||
                (stats.BenchMaxDiff.HasValue && double.IsFinite(stats.BenchMaxDiff.Value)),
                $"Expected valid finite bench telemetry when bench --iters 0 exits 0, got:\n{res.CombinedOutput}");
        }
    }
}
