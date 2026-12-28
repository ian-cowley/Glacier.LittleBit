using System.Buffers.Binary;
using Glacier.LittleBit.E2ETests.Harness;
using Xunit;

namespace Glacier.LittleBit.E2ETests.Tier2;

[Collection(GpuAndBuildSerialCollection.Name)]
public sealed class Tier2_R2ModelsBoundaryTests
{
    private static void AssertNoCrashOrGpuFault(ProcessResult res)
    {
        Assert.False(res.TimedOut, $"Process timed out:\n{res.CombinedOutput}");
        Assert.DoesNotContain("DXGI_ERROR", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("Unhandled exception", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("0xC0000005", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
    }

    // ==================== F7: Path A — C# QAT + Knowledge Distillation Boundaries ====================

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F7")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F07_01_QatTrainZeroOrNegativeSteps()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t2_f07_01_");

        foreach (string badSteps in new[] { "0", "-5" })
        {
            string ckpt = tmp.FilePath($"ckpt_{badSteps}");
            ProcessResult res = await ProcessRunner.RunCliAsync(
                ["qat-train", src, ckpt, "--steps", badSteps, "--bpw", "1.0"]);

            Assert.NotEqual(0, res.ExitCode);
            AssertNoCrashOrGpuFault(res);
            Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
        }
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F7")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F07_02_QatTrainMissingSourcePath()
    {
        using var tmp = new TempDirectoryScope("glacier_t2_f07_02_");
        string ckpt = tmp.FilePath("ckpt");
        string missingSrc = Path.Combine(E2EConfig.ModelsRoot, "missing_qat_src_999.gguf");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["qat-train", missingSrc, ckpt, "--steps", "5", "--bpw", "1.0"]);

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F7")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F07_03_ConvertMissingLittleBitConfigJson()
    {
        string srcCkpt = E2EConfig.RequireDirectory(E2EConfig.Qwen3_8B_CheckpointDir, "Qwen3-8B LittleBit checkpoint");
        using var tmp = new TempDirectoryScope("glacier_t2_f07_03_");
        string badCkpt = tmp.FilePath("bad_ckpt");
        Directory.CreateDirectory(badCkpt);

        foreach (string fileName in new[] { "config.json", "tokenizer.json", "tokenizer_config.json" })
        {
            string srcFile = Path.Combine(srcCkpt, fileName);
            if (File.Exists(srcFile))
            {
                File.Copy(srcFile, Path.Combine(badCkpt, fileName));
            }
        }

        string outGltb = tmp.FilePath("out.gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["convert", "--input", badCkpt, "--output", outGltb]);

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.False(File.Exists(outGltb));
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F7")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F07_04_ConvertCorruptConfigJsonSyntax()
    {
        using var tmp = new TempDirectoryScope("glacier_t2_f07_04_");
        string badCkpt = tmp.FilePath("bad_json_ckpt");
        Directory.CreateDirectory(badCkpt);

        await File.WriteAllTextAsync(Path.Combine(badCkpt, "config.json"), "{broken json");
        await File.WriteAllTextAsync(Path.Combine(badCkpt, "littlebit_config.json"), "{\"bpw\": 0.55}");

        string outGltb = tmp.FilePath("out.gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["convert", "--input", badCkpt, "--output", outGltb]);

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.False(File.Exists(outGltb));
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F7")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F07_05_QatTrainInvalidBpw()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t2_f07_05_");

        foreach (string badBpw in new[] { "-0.5", "bad_bpw" })
        {
            string ckpt = tmp.FilePath($"ckpt_{badBpw}");
            ProcessResult res = await ProcessRunner.RunCliAsync(
                ["qat-train", src, ckpt, "--steps", "2", "--bpw", badBpw]);

            Assert.NotEqual(0, res.ExitCode);
            AssertNoCrashOrGpuFault(res);
            Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
        }
    }

    // ==================== F8: Path B — Hybrid/Salient .gltb Compression Boundaries ====================

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F8")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F08_01_SalientRatioZeroNonHybridFallback()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t2_f08_01_");
        string outGltb = tmp.FilePath("sal0.gltb");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", outGltb, "--bpw", "0.75", "--salient-ratio", "0.0", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(6));

        Assert.Equal(0, res.ExitCode);
        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(outGltb);
        Assert.DoesNotContain(parsed.Tensors, t => t.Kind == GltbBinaryInspector.KindLittleBit2Hybrid);
        Assert.All(parsed.Tensors, t =>
        {
            Assert.Equal(0, t.SalientCount);
            Assert.Null(t.SalientBlock);
        });
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F8")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F08_02_OutOfRangeSalientRatioValidation()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t2_f08_02_");

        foreach (string badRatio in new[] { "-0.1", "1.01", "1.5", "abc" })
        {
            string outGltb = tmp.FilePath($"sal_{badRatio}.gltb");
            ProcessResult res = await ProcessRunner.RunCliAsync(
                ["encode", "--input", src, "--output", outGltb, "--bpw", "0.75", "--salient-ratio", badRatio, "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
                timeout: TimeSpan.FromSeconds(20));

            Assert.NotEqual(0, res.ExitCode);
            AssertNoCrashOrGpuFault(res);
            Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
        }
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F8")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F08_03_CorruptSlt1MagicInHybridGltb()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t2_f08_03_");
        string validHybrid = tmp.FilePath("valid_hybrid.gltb");

        ProcessResult enc = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", validHybrid, "--bpw", "0.75", "--salient-ratio", "0.02", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(6));
        Assert.Equal(0, enc.ExitCode);

        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(validHybrid);
        GltbTensorInfo hybridTensor = parsed.Tensors.First(t => t.Kind == GltbBinaryInspector.KindLittleBit2Hybrid && t.SalientBlock is not null);

        string corruptMagic = tmp.FilePath("corrupt_slt1_magic.gltb");
        File.Copy(validHybrid, corruptMagic, overwrite: true);
        using (var fs = new FileStream(corruptMagic, FileMode.Open, FileAccess.Write, FileShare.None))
        {
            fs.Position = hybridTensor.SalientBlock!.BlockFileOffset;
            Span<byte> bad = stackalloc byte[4];
            BinaryPrimitives.WriteUInt32LittleEndian(bad, 0xDEADBEEFu);
            fs.Write(bad);
        }

        ProcessResult runRes = await ProcessRunner.RunCliAsync(
            ["run", corruptMagic, "--device", E2EConfig.Rtx4060Query, "--prompt", "Hi", "--max-tokens", "4"]);
        Assert.NotEqual(0, runRes.ExitCode);
        AssertNoCrashOrGpuFault(runRes);
        Assert.False(string.IsNullOrWhiteSpace(runRes.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F8")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F08_04_OutOfBoundsSalientColumnIndex()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t2_f08_04_");
        string validHybrid = tmp.FilePath("valid_hybrid.gltb");

        ProcessResult enc = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", validHybrid, "--bpw", "0.75", "--salient-ratio", "0.02", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(6));
        Assert.Equal(0, enc.ExitCode);

        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(validHybrid);
        GltbTensorInfo hybridTensor = parsed.Tensors.First(t => t.Kind == GltbBinaryInspector.KindLittleBit2Hybrid && t.SalientBlock is not null);

        string oobPath = tmp.FilePath("oob_col_idx.gltb");
        File.Copy(validHybrid, oobPath, overwrite: true);
        using (var fs = new FileStream(oobPath, FileMode.Open, FileAccess.Write, FileShare.None))
        {
            // SalientBlock layout: [0..16) header, [16..16+4*k) uint[] ColumnIndices
            fs.Position = hybridTensor.SalientBlock!.BlockFileOffset + 16L;
            Span<byte> oobIdx = stackalloc byte[4];
            BinaryPrimitives.WriteUInt32LittleEndian(oobIdx, checked((uint)(hybridTensor.Cols + 10)));
            fs.Write(oobIdx);
        }

        ProcessResult runRes = await ProcessRunner.RunCliAsync(
            ["run", oobPath, "--device", E2EConfig.Rtx4060Query, "--prompt", "Hi", "--max-tokens", "4"]);
        Assert.NotEqual(0, runRes.ExitCode);
        AssertNoCrashOrGpuFault(runRes);
        Assert.False(string.IsNullOrWhiteSpace(runRes.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F8")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F08_05_UnalignedOrTruncatedSalientBlockTail()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t2_f08_05_");
        string validHybrid = tmp.FilePath("valid_hybrid.gltb");

        ProcessResult enc = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", validHybrid, "--bpw", "0.75", "--salient-ratio", "0.02", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(6));
        Assert.Equal(0, enc.ExitCode);

        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(validHybrid);
        GltbTensorInfo hybridTensor = parsed.Tensors.First(t => t.Kind == GltbBinaryInspector.KindLittleBit2Hybrid && t.SalientBlock is not null);

        string truncatedSpanPath = tmp.FilePath("truncated_salient_span.gltb");
        GltbBinaryInspector.CloneAndPatchGltbMetadata(validHybrid, truncatedSpanPath, root =>
        {
            var obj = root["Tensors"]!.AsArray()
                .First(n => n!["Name"]!.GetValue<string>() == hybridTensor.Name)!
                .AsObject();
            obj["ByteLength"] = hybridTensor.ByteLength - 32ul;
        });

        ProcessResult runRes = await ProcessRunner.RunCliAsync(
            ["run", truncatedSpanPath, "--device", E2EConfig.Rtx4060Query, "--prompt", "Hi", "--max-tokens", "4"]);
        Assert.NotEqual(0, runRes.ExitCode);
        AssertNoCrashOrGpuFault(runRes);
        Assert.False(string.IsNullOrWhiteSpace(runRes.CombinedOutput));
    }

    // ==================== F9: Instruct/Coder VRAM Fit & Quality Eval Boundaries ====================

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F9")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F09_01_EvalUnknownSuiteName()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["eval", model, "--suite", "invalid_suite_xyz", "--device", E2EConfig.Rtx4060Query]);

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F9")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F09_02_EvalMissingSourceGgufPath()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        string missingGguf = Path.Combine(E2EConfig.ModelsRoot, "nope_missing_999.gguf");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["eval", model, "--source", missingGguf, "--suite", "ppl", "--device", E2EConfig.Rtx4060Query]);

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F9")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F09_03_OversizedVramAllocationExceedsRtx4060()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Gltb, "Qwen3-8B .gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--ctx", "65536", "--kv", "fp16", "--prompt", "Hi", "--max-tokens", "4"]);

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.True(
            res.CombinedOutput.Contains("VRAM", StringComparison.OrdinalIgnoreCase) ||
            res.CombinedOutput.Contains("budget", StringComparison.OrdinalIgnoreCase) ||
            res.CombinedOutput.Contains("MiB", StringComparison.OrdinalIgnoreCase),
            $"Expected VRAM budget guard message, got:\n{res.CombinedOutput}");
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F9")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F09_04_InvalidYarnRopeFactorZeroOrNegative()
    {
        string source = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");
        using var tmp = new TempDirectoryScope("glacier_t2_f09_04_");
        string badYarnPath = tmp.FilePath("bad_yarn_rope.gltb");

        GltbBinaryInspector.CloneAndPatchGltbMetadata(source, badYarnPath, root =>
        {
            var cfg = root["Config"]!.AsObject();
            cfg["RopeFreqScale"] = 0.0;
            cfg["RopeScalingType"] = "yarn";
            cfg["RopeScalingFactor"] = -1.0;
        });

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", badYarnPath, "--device", E2EConfig.Rtx4060Query, "--prompt", "Hi", "--max-tokens", "4"]);

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.DoesNotContain("NaN", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F9")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F09_05_EvalMissingGltbPath()
    {
        string missingGltb = Path.Combine(E2EConfig.LittleBitModelsDir, "missing_eval_999.gltb");
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["eval", missingGltb, "--suite", "coding", "--device", E2EConfig.Rtx4060Query]);

        Assert.NotEqual(0, res.ExitCode);
        AssertNoCrashOrGpuFault(res);
        Assert.False(string.IsNullOrWhiteSpace(res.CombinedOutput));
    }
}
