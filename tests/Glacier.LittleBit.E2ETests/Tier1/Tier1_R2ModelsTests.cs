using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Glacier.LittleBit.E2ETests.Harness;
using Xunit;

namespace Glacier.LittleBit.E2ETests.Tier1;

[Collection(GpuAndBuildSerialCollection.Name)]
public sealed partial class Tier1_R2ModelsTests : IClassFixture<Tier1_R2ModelsTests.HybridGrandmaster4BFixture>
{
    private readonly HybridGrandmaster4BFixture _fixture;

    public Tier1_R2ModelsTests(HybridGrandmaster4BFixture fixture) => _fixture = fixture;

    public sealed class HybridGrandmaster4BFixture : IDisposable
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
                _tmp ??= new TempDirectoryScope("glacier_f9_shared_");
                string outGltb = _tmp.FilePath("hybrid_4b_shared.gltb");

                ProcessResult enc = await ProcessRunner.RunCliAsync(
                    ["encode", "--input", src, "--output", outGltb, "--bpw", "0.75", "--salient-ratio", "0.02", "--itq", "8", "--admm", "2", "--device", E2EConfig.Rtx4060Query],
                    timeout: TimeSpan.FromMinutes(25));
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
    // ==================== F7: Path A — C# QAT + Knowledge Distillation ====================

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F7")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F07_01_PureCSharpQatTrainSmokeRun()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f7_01_");
        string ckptDir = tmp.FilePath("qat_ckpt");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["qat-train", src, ckptDir, "--steps", "10", "--bpw", "1.0", "--max-layers", "2", "--itq", "8", "--admm", "2", "--max-seq-len", "64", "--batch-tokens", "128"],
            timeout: TimeSpan.FromMinutes(10));

        Assert.Equal(0, res.ExitCode);
        Assert.True(File.Exists(Path.Combine(ckptDir, "config.json")), "Missing config.json from qat-train output.");
        Assert.True(File.Exists(Path.Combine(ckptDir, "littlebit_config.json")), "Missing littlebit_config.json from qat-train output.");
        Assert.True(
            File.Exists(Path.Combine(ckptDir, "model.safetensors")) ||
            Directory.GetFiles(ckptDir, "*.safetensors").Length > 0,
            "Missing safetensors weights from qat-train output.");
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F7")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F07_02_DistillationLossTelemetryProgression()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f7_02_");
        string ckptDir = tmp.FilePath("qat_ckpt2");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["qat-train", src, ckptDir, "--steps", "25", "--bpw", "1.0", "--max-layers", "2", "--itq", "8", "--admm", "2", "--max-seq-len", "64", "--batch-tokens", "128"],
            timeout: TimeSpan.FromMinutes(10));

        Assert.Equal(0, res.ExitCode);
        Assert.DoesNotContain("NaN", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("Infinity", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);

        MatchCollection matches = LossValueRegex().Matches(res.CombinedOutput);
        Assert.True(matches.Count >= 2, $"Expected step-by-step finite loss logs (>=2), got:\n{res.CombinedOutput}");

        foreach (Match m in matches)
        {
            double val = double.Parse(m.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture);
            Assert.True(double.IsFinite(val) && val >= 0.0, $"Invalid loss value {val}.");
        }
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F7")]
    [Trait("Phase", "M2A")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F07_03_ConvertExistingCheckpointToGltb()
    {
        string ckptDir = E2EConfig.RequireDirectory(E2EConfig.Qwen3_8B_CheckpointDir, "Qwen3-8B LittleBit checkpoint");
        using var tmp = new TempDirectoryScope("glacier_f7_03_");
        string outGltb = tmp.FilePath("converted_8b.gltb");

        ProcessResult convertRes = await ProcessRunner.RunCliAsync(
            ["convert", "--input", ckptDir, "--output", outGltb],
            timeout: TimeSpan.FromMinutes(5));

        Assert.Equal(0, convertRes.ExitCode);
        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(outGltb, validateFloatFiniteness: false);
        Assert.Equal(1u, parsed.Header.Version);

        ProcessResult inspectRes = await ProcessRunner.RunCliAsync(["inspect", outGltb]);
        Assert.Equal(0, inspectRes.ExitCode);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F7")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F07_04_EndToEndQatTrainConvertAndRun()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f7_04_");
        string ckptDir = tmp.FilePath("qat_ckpt");
        string outGltb = tmp.FilePath("qat_4b.gltb");

        ProcessResult trainRes = await ProcessRunner.RunCliAsync(
            ["qat-train", src, ckptDir, "--steps", "10", "--bpw", "1.0", "--max-layers", "2", "--itq", "8", "--admm", "2", "--max-seq-len", "64", "--batch-tokens", "128"],
            timeout: TimeSpan.FromMinutes(10));
        Assert.Equal(0, trainRes.ExitCode);

        ProcessResult convRes = await ProcessRunner.RunCliAsync(
            ["convert", "--input", ckptDir, "--output", outGltb],
            timeout: TimeSpan.FromMinutes(5));
        Assert.Equal(0, convRes.ExitCode);

        ProcessResult runRes = await ProcessRunner.RunCliAsync(
            ["run", outGltb, "--device", E2EConfig.Rtx4060Query, "--prompt", "Hello", "--temp", "0.0", "--max-tokens", "16", "--raw"]);
        Assert.Equal(0, runRes.ExitCode);
        Assert.False(string.IsNullOrWhiteSpace(ProcessRunner.StripStatsFooter(runRes.StdOut)));
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F7")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F07_05_TokenizerAndConfigPreservedAcrossConvert()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f7_05_");
        string ckptDir = tmp.FilePath("qat_ckpt");
        string outGltb = tmp.FilePath("qat_4b.gltb");

        ProcessResult trainRes = await ProcessRunner.RunCliAsync(
            ["qat-train", src, ckptDir, "--steps", "5", "--bpw", "1.0", "--max-layers", "2", "--itq", "8", "--admm", "2", "--max-seq-len", "64", "--batch-tokens", "128"],
            timeout: TimeSpan.FromMinutes(10));
        Assert.Equal(0, trainRes.ExitCode);

        ProcessResult convRes = await ProcessRunner.RunCliAsync(
            ["convert", "--input", ckptDir, "--output", outGltb],
            timeout: TimeSpan.FromMinutes(5));
        Assert.Equal(0, convRes.ExitCode);

        JsonObject ckptCfg = JsonNode.Parse(await File.ReadAllTextAsync(Path.Combine(ckptDir, "config.json")))!.AsObject();
        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(outGltb, validateFloatFiniteness: false);

        int expectedHidden = ckptCfg["hidden_size"]!.GetValue<int>();
        int expectedLayers = ckptCfg["num_hidden_layers"]!.GetValue<int>();
        int expectedVocab = ckptCfg["vocab_size"]!.GetValue<int>();

        Assert.Equal(expectedHidden, parsed.Config["HiddenSize"]!.GetValue<int>());
        Assert.Equal(expectedLayers, parsed.Config["NumLayers"]!.GetValue<int>());
        Assert.Equal(expectedVocab, parsed.Config["VocabSize"]!.GetValue<int>());
        Assert.True(parsed.Tokenizer["Tokens"]!.AsArray().Count >= expectedVocab - 64);
    }

    // ==================== F8: Path B — Hybrid/Salient .gltb Compression ====================

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F8")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F08_01_ZeroShotEncodeSalientRatioFromGguf()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f8_01_");
        string outGltb = tmp.FilePath("hybrid_4b.gltb");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", outGltb, "--bpw", "0.75", "--salient-ratio", "0.02", "--device", E2EConfig.Rtx4060Query, "--max-layers", "2"],
            timeout: TimeSpan.FromMinutes(6));

        Assert.Equal(0, res.ExitCode);
        Assert.True(File.Exists(outGltb));
        Assert.True(new FileInfo(outGltb).Length > 1024);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F8")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F08_02_BinarySlt1HeaderAnd16ByteAlignmentSpecCheck()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f8_02_");
        string outGltb = tmp.FilePath("hybrid_spec.gltb");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", outGltb, "--bpw", "0.75", "--salient-ratio", "0.02", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(6));
        Assert.Equal(0, res.ExitCode);

        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(outGltb);
        Assert.Equal(1u, parsed.Header.Version);

        double salientFrac = parsed.Config["SalientFraction"]?.GetValue<double>() ?? 0.0;
        Assert.True(salientFrac > 0.0, "Expected Config.SalientFraction > 0 in hybrid .gltb.");

        List<GltbTensorInfo> hybrids = parsed.Tensors.Where(t => t.Kind == GltbBinaryInspector.KindLittleBit2Hybrid).ToList();
        Assert.NotEmpty(hybrids);

        foreach (GltbTensorInfo t in hybrids)
        {
            Assert.NotNull(t.SalientBlock);
            Assert.Equal(GltbBinaryInspector.Slt1Magic, t.SalientBlock!.Magic);
            Assert.Equal(0u, t.SalientBlock.Reserved);
            Assert.True(t.SalientBlock.WeightKind is (uint)GltbBinaryInspector.KindF16 or (uint)GltbBinaryInspector.KindQ8_0Aligned);
            Assert.True(t.SalientBlock.SalientCount > 0);
            Assert.Equal(0L, t.SalientBlock.BlockFileOffset % 16L);
            Assert.All(t.SalientBlock.ColumnIndices, idx => Assert.True(idx < (uint)t.Cols));
        }
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F8")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F08_03_HybridGltbRuntimeExecution()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f8_03_");
        string outGltb = tmp.FilePath("hybrid_run.gltb");

        ProcessResult encRes = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", outGltb, "--bpw", "0.75", "--salient-ratio", "0.02", "--device", E2EConfig.Rtx4060Query, "--max-layers", "2"],
            timeout: TimeSpan.FromMinutes(6));
        Assert.Equal(0, encRes.ExitCode);

        ProcessResult runRes = await ProcessRunner.RunCliAsync(
            ["run", outGltb, "--device", E2EConfig.Rtx4060Query, "--prompt", "Write a C# function to reverse a string:", "--temp", "0.0", "--max-tokens", "48", "--raw"]);

        Assert.Equal(0, runRes.ExitCode);
        Assert.False(string.IsNullOrWhiteSpace(ProcessRunner.StripStatsFooter(runRes.StdOut)));
        Assert.DoesNotContain("NaN", runRes.CombinedOutput, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F8")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F08_04_SalientRatioQualityUpliftVsZero()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f8_04_");
        string baseGltb = tmp.FilePath("sal0.gltb");
        string hybridGltb = tmp.FilePath("sal02.gltb");

        ProcessResult enc0 = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", baseGltb, "--bpw", "0.10", "--salient-ratio", "0.0", "--itq", "2", "--admm", "1", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(15));
        ProcessResult enc2 = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", hybridGltb, "--bpw", "0.10", "--salient-ratio", "0.99", "--salient-kind", "q8", "--itq", "2", "--admm", "1", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(15));

        Assert.Equal(0, enc0.ExitCode);
        Assert.Equal(0, enc2.ExitCode);

        ProcessResult eval0 = await ProcessRunner.RunCliAsync(
            ["eval", baseGltb, "--suite", "ppl", "--device", E2EConfig.Rtx4060Query, "--ctx", "2048", "--kv", "q4"],
            timeout: TimeSpan.FromMinutes(5));
        ProcessResult eval2 = await ProcessRunner.RunCliAsync(
            ["eval", hybridGltb, "--suite", "ppl", "--device", E2EConfig.Rtx4060Query, "--ctx", "2048", "--kv", "q4"],
            timeout: TimeSpan.FromMinutes(5));

        Assert.Equal(0, eval0.ExitCode);
        Assert.Equal(0, eval2.ExitCode);

        double ppl0 = ExtractPerplexity(eval0.CombinedOutput);
        double ppl2 = ExtractPerplexity(eval2.CombinedOutput);
        Assert.True(ppl2 < ppl0, $"Expected hybrid salient PPL ({ppl2:F3}) < 0% salient PPL ({ppl0:F3}).");
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F8")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F08_05_LegacyNonHybridGltbV1Unbroken()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_8B_Gltb, "Qwen3-8B .gltb");
        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(model, validateFloatFiniteness: false);
        Assert.DoesNotContain(parsed.Tensors, t => t.Kind == GltbBinaryInspector.KindLittleBit2Hybrid);

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "Test", "--temp", "0.0", "--max-tokens", "8", "--raw"]);

        Assert.Equal(0, res.ExitCode);
        Assert.False(string.IsNullOrWhiteSpace(ProcessRunner.StripStatsFooter(res.StdOut)));
    }

    // ==================== F9: Instruct/Coder VRAM Fit & Quality Eval ====================

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F9")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F09_01_InstructCoderVramFitUnder6804MiB()
    {
        string outGltb = await _fixture.GetOrEncodeModelAsync();

        ProcessResult run = await ProcessRunner.RunCliAsync(
            ["run", outGltb, "--device", E2EConfig.Rtx4060Query, "--ctx", "2048", "--kv", "q4", "--prompt", "Hello", "--temp", "0.0", "--max-tokens", "16", "--stats", "--raw"]);

        Assert.Equal(0, run.ExitCode);
        Assert.DoesNotContain("PCIe spill", run.CombinedOutput, StringComparison.OrdinalIgnoreCase);

        CliTelemetrySnapshot stats = ProcessRunner.ParseTelemetry(run.CombinedOutput);
        Assert.True(stats.VramUsedMiB is > 0 and <= E2EConfig.Rtx4060UsableVramMiB,
            $"Instruct/Coder model VRAM {stats.VramUsedMiB} MiB exceeded {E2EConfig.Rtx4060UsableVramMiB} MiB.");
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F9")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F09_02_EvalSuitePplComparisonVsSourceGguf()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        string outGltb = await _fixture.GetOrEncodeModelAsync();

        ProcessResult eval = await ProcessRunner.RunCliAsync(
            ["eval", outGltb, "--source", src, "--suite", "ppl", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(10));

        Assert.Equal(0, eval.ExitCode);
        double ppl = ExtractPerplexity(eval.CombinedOutput);
        Assert.True(double.IsFinite(ppl) && ppl > 1.0);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F9")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F09_03_EvalSuiteInstructComparison()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        string outGltb = await _fixture.GetOrEncodeModelAsync();

        ProcessResult eval = await ProcessRunner.RunCliAsync(
            ["eval", outGltb, "--source", src, "--suite", "instruct", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(10));

        Assert.Equal(0, eval.ExitCode);
        Assert.Contains("instruct", eval.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        double metric = ProcessRunner.ExtractEvalMetric(eval.CombinedOutput, "instruct");
        Assert.True(double.IsFinite(metric) && metric >= 0.0);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F9")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F09_04_EvalSuiteCodingComparison()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        string outGltb = await _fixture.GetOrEncodeModelAsync();

        ProcessResult eval = await ProcessRunner.RunCliAsync(
            ["eval", outGltb, "--source", src, "--suite", "coding", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(10));

        Assert.Equal(0, eval.ExitCode);
        Assert.Contains("coding", eval.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        double metric = ProcessRunner.ExtractEvalMetric(eval.CombinedOutput, "coding");
        Assert.True(double.IsFinite(metric) && metric >= 0.0);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F9")]
    [Trait("Phase", "M2B")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F09_05_YarnRopeMetadataHandling()
    {
        // Qwen2.5-7B-Instruct-1M uses YaRN RoPE scaling metadata.
        string src = E2EConfig.RequireFile(E2EConfig.Qwen25_7B_Instruct_1M_Gguf, "Qwen2.5-7B-Instruct-1M GGUF");
        using var tmp = new TempDirectoryScope("glacier_f9_05_");
        string outGltb = tmp.FilePath("yarn_test.gltb");

        ProcessResult enc = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", outGltb, "--bpw", "0.55", "--salient-ratio", "0.02", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(8));

        Assert.Equal(0, enc.ExitCode);
        Assert.DoesNotContain("unsupported", enc.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(outGltb);
        Assert.NotEmpty(parsed.Tensors);
    }

    private static double ExtractPerplexity(string output)
    {
        Match m = PerplexityRegex().Match(output);
        Assert.True(m.Success, $"Expected perplexity value in eval output:\n{output}");
        return double.Parse(m.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture);
    }

    [GeneratedRegex(@"(?:loss|kl|mse)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)", RegexOptions.IgnoreCase)]
    private static partial Regex LossValueRegex();

    [GeneratedRegex(@"(?:ppl|perplexity)\s*[:=]\s*(?:GLTB\s*=\s*)?([0-9]+(?:\.[0-9]+)?)", RegexOptions.IgnoreCase)]
    private static partial Regex PerplexityRegex();
}
