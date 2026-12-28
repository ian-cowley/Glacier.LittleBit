using System.Text.RegularExpressions;
using Glacier.LittleBit.E2ETests.Harness;
using Xunit;

namespace Glacier.LittleBit.E2ETests.Tier1;

[Collection(GpuAndBuildSerialCollection.Name)]
public sealed partial class Tier1_R4EncoderTests
{
    // ==================== F5: GPU cs_5_0 QR Orthonormalization ====================

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F5")]
    [Trait("Phase", "M4")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F05_01_GpuQrEncodeExecution_Grandmaster4B()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f5_01_");
        string outGltb = tmp.FilePath("f5_4b.gltb");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", outGltb, "--bpw", "1.0", "--device", E2EConfig.Rtx4060Query, "--max-layers", "2"],
            timeout: TimeSpan.FromMinutes(5));

        Assert.Equal(0, res.ExitCode);
        Assert.True(File.Exists(outGltb));
        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(outGltb);
        Assert.NotEmpty(parsed.Tensors);

        ProcessResult inspect = await ProcessRunner.RunCliAsync(["inspect", outGltb]);
        Assert.Equal(0, inspect.ExitCode);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F5")]
    [Trait("Phase", "M4")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F05_02_GpuVsCpuQrReconstructionParity()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f5_02_");
        string gpuGltb = tmp.FilePath("f5_gpu.gltb");
        string cpuGltb = tmp.FilePath("f5_cpu.gltb");

        ProcessResult gpuRes = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", gpuGltb, "--bpw", "0.25", "--itq", "2", "--admm", "1", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(5));
        ProcessResult cpuRes = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", cpuGltb, "--bpw", "0.25", "--itq", "2", "--admm", "1", "--device", "cpu", "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(12));

        Assert.Equal(0, gpuRes.ExitCode);
        Assert.Equal(0, cpuRes.ExitCode);

        GltbInspectionResult gpuParsed = GltbBinaryInspector.Inspect(gpuGltb);
        GltbInspectionResult cpuParsed = GltbBinaryInspector.Inspect(cpuGltb);
        Assert.Equal(cpuParsed.Tensors.Count, gpuParsed.Tensors.Count);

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
            ProcessResult evalGpu = await ProcessRunner.RunCliAsync(
                ["eval", gpuGltb, "--suite", "ppl", "--device", E2EConfig.Rtx4060Query],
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
            Assert.True(relDelta <= 0.02, $"GPU vs CPU PPL relative delta {relDelta:P2} > 2% (gpu={gpuPpl:F4}, cpu={cpuPpl:F4}).");
        }
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F5")]
    [Trait("Phase", "M4")]
    [Trait("Hardware", "LocalDualGpu")]
    public async Task T1_F05_03_Amd890mGpuQrCompatibility_Cs50()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f5_03_");
        string outGltb = tmp.FilePath("f5_890m.gltb");

        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", outGltb, "--bpw", "1.0", "--device", E2EConfig.Amd890mQuery, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(5));

        Assert.Equal(0, res.ExitCode);
        Assert.Contains("890M", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(outGltb);
        Assert.NotEmpty(parsed.Tensors);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F5")]
    [Trait("Phase", "M4")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F05_04_NonSquareRectangularMatrixQrShapes()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f5_04_");
        string outGltb = tmp.FilePath("f5_rect.gltb");

        // Layer 0 includes square attn_q/attn_output and rectangular attn_k/v + ffn_gate/up/down shapes.
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", outGltb, "--bpw", "1.0", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(5));

        Assert.Equal(0, res.ExitCode);
        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(outGltb);
        bool hasRectangular = parsed.Tensors.Any(t => t.Kind == GltbBinaryInspector.KindLittleBit2 && t.Rows != t.Cols);
        Assert.True(hasRectangular, "Expected rectangular MLP/GQA projections in encoded layer.");
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F5")]
    [Trait("Phase", "M4")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F05_05_GpuQrWallClockSpeedupOverCpu()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f5_05_");

        ProcessResult gpuRes = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", tmp.FilePath("gpu.gltb"), "--bpw", "0.25", "--itq", "2", "--admm", "1", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(5));
        ProcessResult cpuRes = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", tmp.FilePath("cpu.gltb"), "--bpw", "0.25", "--itq", "2", "--admm", "1", "--device", "cpu", "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(12));

        Assert.Equal(0, gpuRes.ExitCode);
        Assert.Equal(0, cpuRes.ExitCode);
        Assert.True(
            gpuRes.Elapsed < cpuRes.Elapsed,
            $"Expected GPU encode ({gpuRes.Elapsed.TotalSeconds:F2}s) faster than CPU encode ({cpuRes.Elapsed.TotalSeconds:F2}s).");
    }

    // ==================== F6: GPU Joint-ITQ & ADMM Inner Loops ====================

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F6")]
    [Trait("Phase", "M4")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F06_01_FullLayerGpuJointItqAndAdmmEncodeSpeed()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f6_01_");
        string outGltb = tmp.FilePath("f6_4b.gltb");

        const int layers = 2;
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", outGltb, "--bpw", "1.0", "--device", E2EConfig.Rtx4060Query, "--max-layers", layers.ToString()],
            timeout: TimeSpan.FromMinutes(6));

        Assert.Equal(0, res.ExitCode);
        double secPerLayer = res.Elapsed.TotalSeconds / layers;
        Assert.True(
            secPerLayer < 100.0 && secPerLayer < E2EConfig.R4BaselineSecondsPerLayer,
            $"Expected per-layer encode speed << {E2EConfig.R4BaselineSecondsPerLayer}s/layer (<100s), observed {secPerLayer:F2}s/layer.");
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F6")]
    [Trait("Phase", "M4")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F06_02_EncodedGltbBinaryStructureAndFiniteScales()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f6_02_");
        string outGltb = tmp.FilePath("f6_struct.gltb");

        ProcessResult encRes = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", outGltb, "--bpw", "1.0", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(5));

        Assert.Equal(0, encRes.ExitCode);

        GltbInspectionResult parsed = GltbBinaryInspector.Inspect(outGltb, validateFloatFiniteness: true);
        Assert.Equal(1u, parsed.Header.Version);
        Assert.Contains(parsed.Tensors, t => t.Kind == GltbBinaryInspector.KindLittleBit2 && t.Ltb2Header is not null);

        ProcessResult inspectRes = await ProcessRunner.RunCliAsync(["inspect", outGltb]);
        Assert.Equal(0, inspectRes.ExitCode);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F6")]
    [Trait("Phase", "M4")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F06_03_GpuEncodedModelRunnableInferenceCheck()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f6_03_");
        string outGltb = tmp.FilePath("f6_runnable.gltb");

        ProcessResult encRes = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", outGltb, "--bpw", "1.0", "--device", E2EConfig.Rtx4060Query, "--max-layers", "2"],
            timeout: TimeSpan.FromMinutes(6));
        Assert.Equal(0, encRes.ExitCode);

        ProcessResult runRes = await ProcessRunner.RunCliAsync(
            ["run", outGltb, "--device", E2EConfig.Rtx4060Query, "--prompt", "Write Hello World in C#:", "--temp", "0.0", "--max-tokens", "24", "--raw"]);

        Assert.Equal(0, runRes.ExitCode);
        Assert.False(string.IsNullOrWhiteSpace(ProcessRunner.StripStatsFooter(runRes.StdOut)));
        Assert.DoesNotContain("NaN", runRes.CombinedOutput, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F6")]
    [Trait("Phase", "M4")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F06_04_GpuJointItqAdmmDeterministicReproducibility()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f6_04_");
        string runA = tmp.FilePath("runA.gltb");
        string runB = tmp.FilePath("runB.gltb");

        ProcessResult resA = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", runA, "--bpw", "1.0", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(5));
        ProcessResult resB = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", runB, "--bpw", "1.0", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(5));

        Assert.Equal(0, resA.ExitCode);
        Assert.Equal(0, resB.ExitCode);

        GltbInspectionResult pA = GltbBinaryInspector.Inspect(runA);
        GltbInspectionResult pB = GltbBinaryInspector.Inspect(runB);
        Assert.Equal(pA.Tensors.Count, pB.Tensors.Count);
        for (int i = 0; i < pA.Tensors.Count; i++)
        {
            Assert.Equal(pA.Tensors[i].Name, pB.Tensors[i].Name);
            Assert.Equal(pA.Tensors[i].PrimaryRank, pB.Tensors[i].PrimaryRank);
            Assert.Equal(pA.Tensors[i].ResidualRank, pB.Tensors[i].ResidualRank);
        }
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F6")]
    [Trait("Phase", "M4")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F06_05_MultiBitrateSupport_055Vs10Bpw()
    {
        string srcGguf = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_f6_05_");
        string gltb055 = tmp.FilePath("b055.gltb");
        string gltb10 = tmp.FilePath("b10.gltb");

        ProcessResult r055 = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", gltb055, "--bpw", "0.55", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(5));
        ProcessResult r10 = await ProcessRunner.RunCliAsync(
            ["encode", "--input", srcGguf, "--output", gltb10, "--bpw", "1.0", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(5));

        Assert.Equal(0, r055.ExitCode);
        Assert.Equal(0, r10.ExitCode);

        long size055 = new FileInfo(gltb055).Length;
        long size10 = new FileInfo(gltb10).Length;
        Assert.True(size055 < size10, $"Expected 0.55 bpw ({size055} B) < 1.0 bpw ({size10} B).");
    }

    private static double? TryParseReconstructionError(string output)
    {
        Match m = ReconErrorRegex().Match(output);
        if (m.Success && double.TryParse(m.Groups[1].Value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double val))
        {
            return val;
        }
        return null;
    }

    private static double ExtractPerplexity(string output)
    {
        Match m = PerplexityRegex().Match(output);
        Assert.True(m.Success, $"Expected perplexity value in eval output:\n{output}");
        return double.Parse(m.Groups[1].Value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture);
    }

    [GeneratedRegex(@"(?:relErr|reconErr|mse|frobenius)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)", RegexOptions.IgnoreCase)]
    private static partial Regex ReconErrorRegex();

    [GeneratedRegex(@"(?:ppl|perplexity)\s*[:=]\s*(?:GLTB\s*=\s*)?([0-9]+(?:\.[0-9]+)?)", RegexOptions.IgnoreCase)]
    private static partial Regex PerplexityRegex();
}
