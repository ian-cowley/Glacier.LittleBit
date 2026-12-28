using Glacier.LittleBit.E2ETests.Harness;
using Xunit;

namespace Glacier.LittleBit.E2ETests.Tier2;

[Collection(GpuAndBuildSerialCollection.Name)]
public sealed class Tier2_R4EncoderBoundaryTests
{
    private static void AssertNoCrashOrGpuFault(ProcessResult res)
    {
        Assert.False(res.TimedOut, $"Encoder process timed out:\n{res.CombinedOutput}");
        Assert.DoesNotContain("DXGI_ERROR", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("Unhandled exception", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("0xC0000005", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
    }

    // ==================== F5: GPU cs_5_0 QR Orthonormalization Boundaries ====================

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F5")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F05_01_MissingSourceModelForEncode()
    {
        using var tmp = new TempDirectoryScope("glacier_t2_f05_01_");
        string outGltb = tmp.FilePath("out.gltb");
        string missingSrc = Path.Combine(E2EConfig.ModelsRoot, "missing_model_xyz_999.gguf");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["encode", "--input", missingSrc, "--output", outGltb, "--device", E2EConfig.Rtx4060Query]);

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.False(File.Exists(outGltb), "Corrupt/empty output .gltb must not be left behind on missing source.");
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F5")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F05_02_CorruptTruncatedGgufMagicHeader()
    {
        using var tmp = new TempDirectoryScope("glacier_t2_f05_02_");
        string corruptGguf = tmp.FilePath("corrupt.gguf");
        string outGltb = tmp.FilePath("out.gltb");
        GltbBinaryInspector.CreateCorruptGguf(corruptGguf, "NOT_GGUF_MAGIC_BYTES");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["encode", "--input", corruptGguf, "--output", outGltb, "--device", E2EConfig.Rtx4060Query]);

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.False(File.Exists(outGltb));
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F5")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F05_03_InvalidDeviceOnEncode()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t2_f05_03_");
        string outGltb = tmp.FilePath("out.gltb");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", outGltb, "--device", "invalid_dev_999"]);

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F5")]
    [Trait("Phase", "M4")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F05_04_ZeroAlphaAndRankEdgeCalibrationStability()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t2_f05_04_");
        string outGltb = tmp.FilePath("alpha0.gltb");

        // --alpha 0 disables channel importance weighting, exercising uniform/rank-edge GPU QR stability.
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", outGltb, "--bpw", "1.0", "--alpha", "0", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(5));

        Assert.Equal(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.DoesNotContain("NaN", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("Infinity", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);

        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(outGltb, validateFloatFiniteness: true);
        Assert.NotEmpty(parsed.Tensors);
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F5")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F05_05_UnwritableOutputDirectoryFailsFast()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        const string badOut = @"Z:\nonexistent_glacier_drive_z99\dir\out.gltb";

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", badOut, "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromSeconds(45));

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.True(res.Elapsed < TimeSpan.FromSeconds(30), $"Expected fail-fast on unwritable path, took {res.Elapsed.TotalSeconds:F1}s.");
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
    }

    // ==================== F6: GPU Joint-ITQ & ADMM Inner Loops Boundaries ====================

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F6")]
    [Trait("Phase", "M4")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F06_01_OutOfRangeBpwValidation()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t2_f06_01_");

        foreach (string badBpw in new[] { "0.0", "-1.0", "16.0" })
        {
            string outGltb = tmp.FilePath($"bad_{badBpw}.gltb");
            ProcessResult res = await ProcessRunner.RunCliAsync(
                ["encode", "--input", srcGguf, "--output", outGltb, "--bpw", badBpw, "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
                timeout: TimeSpan.FromSeconds(20));

            Assert.NotEqual(0, res.ExitCode);
            AssertNoCrashOrGpuFault(res);
            Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
        }
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F6")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F06_02_ExistingDirectoryPassedAsOutputFile()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t2_f06_02_");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", tmp.Path, "--bpw", "1.0", "--device", E2EConfig.Rtx4060Query]);

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F6")]
    [Trait("Phase", "M4")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F06_03_InvalidNegativeIterationsAndMaxLayers()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t2_f06_03_");

        string[][] invalidCases =
        [
            ["encode", "--input", srcGguf, "--output", tmp.FilePath("o1.gltb"), "--max-layers", "-1", "--device", E2EConfig.Rtx4060Query],
            ["encode", "--input", srcGguf, "--output", tmp.FilePath("o2.gltb"), "--admm", "-1", "--device", E2EConfig.Rtx4060Query],
            ["encode", "--input", srcGguf, "--output", tmp.FilePath("o3.gltb"), "--itq", "-1", "--device", E2EConfig.Rtx4060Query]
        ];

        foreach (string[] args in invalidCases)
        {
            ProcessResult res = await ProcessRunner.RunCliAsync(args, timeout: TimeSpan.FromSeconds(20));
            Assert.NotEqual(0, res.ExitCode);
            AssertNoCrashOrGpuFault(res);
            Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
        }
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F6")]
    [Trait("Phase", "M4")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F06_04_MemoryPressureGuardDuring14BGpuEncode()
    {
        string src14B = E2EConfig.RequireFile(E2EConfig.ArchitectCoder14BGguf, "Glacier-Architect-Coder 14B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t2_f06_04_");
        string outGltb = tmp.FilePath("enc14b_l1.gltb");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src14B, "--output", outGltb, "--bpw", "0.55", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(6));

        AssertNoCrashOrGpuFault(res);
        if (res.ExitCode == 0)
        {
            GltbInspectionResult parsed = GltbBinaryInspector.Inspect(outGltb, validateFloatFiniteness: true);
            Assert.NotEmpty(parsed.Tensors);
        }
        else
        {
            Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
        }
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F6")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F06_05_MissingRequiredEncodeArguments()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");

        ProcessResult noArgs = await ProcessRunner.RunCliAsync(["encode"]);
        ProcessResult missingOut = await ProcessRunner.RunCliAsync(["encode", "--input", srcGguf]);

        Assert.NotEqual(0, noArgs.ExitCode);
        Assert.NotEqual(0, missingOut.ExitCode);
        AssertNoCrashOrGpuFault(noArgs);
        AssertNoCrashOrGpuFault(missingOut);
        Assert.False(string.IsNullOrWhiteSpace(noArgs.CombinedOutput));
        Assert.False(string.IsNullOrWhiteSpace(missingOut.CombinedOutput));
    }
}
