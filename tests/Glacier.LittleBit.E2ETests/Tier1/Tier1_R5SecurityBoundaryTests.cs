using System.Text.RegularExpressions;
using Glacier.LittleBit.E2ETests.Harness;
using Xunit;

namespace Glacier.LittleBit.E2ETests.Tier1;

[Collection(GpuAndBuildSerialCollection.Name)]
public sealed partial class Tier1_R5SecurityBoundaryTests
{
    private static readonly string[] ForbiddenSm6Tokens =
    [
        "WaveActiveSum",
        "WaveGetLaneIndex",
        "WavePrefixSum",
        "uint64_t",
        "cs_6_0",
        "cs_6_1",
        "cs_6_2",
        "cs_6_5",
        "cs_6_6"
    ];

    // ==================== F13: Security, Boundaries & E2E Hardening ====================

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F13")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F13_01_GlacierInferenceAndQuantUnmodifiedGate()
    {
        foreach (string subRepo in new[] { "Glacier.Inference", "Glacier.Quant" })
        {
            string fullPath = Path.Combine(E2EConfig.RepoRoot, subRepo);
            Assert.True(Directory.Exists(fullPath), $"Expected directory '{fullPath}' to exist.");

            bool hasOwnGit = Directory.Exists(Path.Combine(fullPath, ".git")) || File.Exists(Path.Combine(fullPath, ".git"));
            ProcessResult res = hasOwnGit
                ? await ProcessRunner.RunProcessAsync(
                    "git",
                    ["-C", fullPath, "status", "--porcelain"],
                    workingDirectory: E2EConfig.RepoRoot)
                : await ProcessRunner.RunProcessAsync(
                    "git",
                    ["status", "--porcelain", "--", subRepo],
                    workingDirectory: E2EConfig.RepoRoot);

            Assert.True(res.ExitCode == 0, $"git status failed (exit {res.ExitCode}):\n{res.CombinedOutput}");
            Assert.True(
                string.IsNullOrWhiteSpace(res.StdOut),
                $"{subRepo} must remain completely unmodified, found:\n{res.StdOut}");
        }
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F13")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F13_02_ReleaseSolutionZeroWarningZeroErrorBuild()
    {
        using var artifactsTmp = new TempDirectoryScope("glacier_slnx_build_");
        ProcessResult res = await ProcessRunner.RunProcessAsync(
            "dotnet",
            ["build", "-c", "Release", E2EConfig.LittleBitSolutionPath, "--no-incremental", "--disable-build-servers", "--artifacts-path", artifactsTmp.Path],
            timeout: TimeSpan.FromMinutes(5),
            useBuildLock: true);

        Assert.True(res.ExitCode == 0, $"dotnet build failed (exit {res.ExitCode}):\n{res.CombinedOutput}");
        Assert.DoesNotContain(": warning ", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain(": error ", res.CombinedOutput, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F13")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F13_03_MandatorySecurityCheckClean()
    {
        ProcessResult cliRes = await ProcessRunner.RunGlacierCliAsync(
            ["security-check", E2EConfig.LittleBitRoot],
            timeout: TimeSpan.FromMinutes(2));

        Assert.True(cliRes.ExitCode == 0, $"glacier security-check failed (exit {cliRes.ExitCode}):\n{cliRes.CombinedOutput}");
        Assert.Contains("PASSED", cliRes.CombinedOutput, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F13")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDualGpu")]
    public async Task T1_F13_04_StrictHlslCs50ShaderProfileVerification()
    {
        IEnumerable<string> shaderSources = Directory.EnumerateFiles(
            E2EConfig.LittleBitSrcRoot,
            "*.*",
            SearchOption.AllDirectories)
            .Where(p =>
                (p.EndsWith(".cs", StringComparison.OrdinalIgnoreCase) || p.EndsWith(".hlsl", StringComparison.OrdinalIgnoreCase)) &&
                !p.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase) &&
                !p.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase));

        var violations = new List<string>();
        foreach (string file in shaderSources)
        {
            string text = await File.ReadAllTextAsync(file);
            foreach (string token in ForbiddenSm6Tokens)
            {
                if (Regex.IsMatch(text, $@"\b{Regex.Escape(token)}\b", RegexOptions.CultureInvariant))
                {
                    violations.Add($"{Path.GetRelativePath(E2EConfig.LittleBitRoot, file)} contains '{token}'");
                }
            }
        }

        Assert.Empty(violations);

        ProcessResult b4060 = await ProcessRunner.RunCliAsync(
            ["bench", "--device", E2EConfig.Rtx4060Query, "--rows", "256", "--cols", "256", "--iters", "5"]);
        ProcessResult b890 = await ProcessRunner.RunCliAsync(
            ["bench", "--device", E2EConfig.Amd890mQuery, "--rows", "256", "--cols", "256", "--iters", "5"]);

        Assert.Equal(0, b4060.ExitCode);
        Assert.Equal(0, b890.ExitCode);
    }

    [Fact]
    [Trait("Category", "Tier1")]
    [Trait("Feature", "F13")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T1_F13_05_PureDotNetSelfContainmentWithoutPythonOnPath()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Qwen3_4B_Gltb, "Qwen3-4B .gltb");

        string system32 = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Windows), "System32");
        string dotnetDir = Path.GetDirectoryName(typeof(object).Assembly.Location) ?? string.Empty;
        string dotnetRoot = Environment.GetEnvironmentVariable("DOTNET_ROOT") ?? @"C:\Program Files\dotnet";
        string strippedPath = $"{system32};{dotnetRoot};{dotnetDir}";

        var env = new Dictionary<string, string?> { ["PATH"] = strippedPath };

        ProcessResult inspect = await ProcessRunner.RunCliAsync(["inspect", model], envOverrides: env);
        ProcessResult run = await ProcessRunner.RunCliAsync(
            ["run", model, "--device", E2EConfig.Rtx4060Query, "--prompt", "Hello", "--temp", "0.0", "--max-tokens", "8", "--raw"],
            envOverrides: env);

        Assert.Equal(0, inspect.ExitCode);
        Assert.Equal(0, run.ExitCode);
    }
}
