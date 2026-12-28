using System.Text.RegularExpressions;
using Glacier.LittleBit.E2ETests.Harness;
using Xunit;

namespace Glacier.LittleBit.E2ETests.Tier2;

[Collection(GpuAndBuildSerialCollection.Name)]
public sealed partial class Tier2_R5SecurityBoundaryTests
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

    // ==================== F13: Security, Boundaries & E2E Hardening Boundaries ====================

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F13")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F13_01_Cs50ForbiddenSm6TokenScanner()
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
        bool foundCs50 = false;

        foreach (string file in shaderSources)
        {
            string text = await File.ReadAllTextAsync(file);
            if (text.Contains("cs_5_0", StringComparison.Ordinal))
            {
                foundCs50 = true;
            }

            foreach (string token in ForbiddenSm6Tokens)
            {
                if (Regex.IsMatch(text, $@"\b{Regex.Escape(token)}\b", RegexOptions.CultureInvariant))
                {
                    violations.Add($"{Path.GetRelativePath(E2EConfig.LittleBitRoot, file)} contains '{token}'");
                }
            }

            if (Regex.IsMatch(text, @"\bcs_6_[0-9]+\b", RegexOptions.CultureInvariant))
            {
                violations.Add($"{Path.GetRelativePath(E2EConfig.LittleBitRoot, file)} contains 'cs_6_*' profile");
            }
        }

        Assert.True(foundCs50, "Expected cs_5_0 shader compilation profile in Glacier.LittleBit/src.");
        Assert.Empty(violations);
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F13")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F13_02_SecurityCheckDetectsSyntheticSecretCanary()
    {
        // TempDirectoryScope uses Path.GetTempPath() + "glacier_sec_canary_<guid>" (never "tmp" or "."-prefixed, which security scanners prune).
        using var googleCanaryDir = new TempDirectoryScope("glacier_sec_canary_google_");
        string syntheticGoogleKey = string.Concat("AIzaSy", "CanaryTest0123456789abcdefghijklm"); // 39 chars: AIza + 35
        await File.WriteAllTextAsync(googleCanaryDir.FilePath("canary_google_appsettings.json"), $"{{\"ApiKey\":\"{syntheticGoogleKey}\"}}");

        using var skCanaryDir = new TempDirectoryScope("glacier_sec_canary_sk_");
        string syntheticSkKey = string.Concat("sk-", "canarytest0123456789abcdefghijklmnopqrstuvwxyz");
        await File.WriteAllTextAsync(skCanaryDir.FilePath("canary_sk_appsettings.json"), $"{{\"Token\":\"{syntheticSkKey}\"}}");

        foreach ((string dir, string expectedType) in new[]
        {
            (googleCanaryDir.Path, "Google AI"),
            (skCanaryDir.Path, "OpenAI API Key")
        })
        {
            ProcessResult cliRes = await ProcessRunner.RunGlacierCliAsync(
                ["security-check", dir],
                timeout: TimeSpan.FromMinutes(1));
            Assert.NotEqual(0, cliRes.ExitCode);
            Assert.Contains(expectedType, cliRes.CombinedOutput, StringComparison.OrdinalIgnoreCase);
        }
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F13")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public void T2_F13_03_ForbiddenCredentialFileExclusionAudit()
    {
        string[] forbiddenFileNames =
        [
            ".vault_pass",
            "run_oracle.sh",
            "run_equity.sh",
            "run_glacier.sh",
            "appsettings.json"
        ];

        string[] forbiddenExtensions =
        [
            ".vault",
            ".pem",
            ".p12",
            ".pfx"
        ];

        IEnumerable<string> allFiles = Directory.EnumerateFiles(E2EConfig.LittleBitRoot, "*", SearchOption.AllDirectories)
            .Where(p =>
                !p.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase) &&
                !p.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase));

        var violations = new List<string>();
        foreach (string file in allFiles)
        {
            string name = Path.GetFileName(file);
            if (forbiddenFileNames.Contains(name, StringComparer.OrdinalIgnoreCase) ||
                name.Equals(".env", StringComparison.OrdinalIgnoreCase) ||
                name.StartsWith(".env.", StringComparison.OrdinalIgnoreCase) ||
                forbiddenExtensions.Contains(Path.GetExtension(name), StringComparer.OrdinalIgnoreCase))
            {
                violations.Add(Path.GetRelativePath(E2EConfig.LittleBitRoot, file));
            }
        }

        Assert.Empty(violations);
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F13")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F13_04_GitStatusBoundaryViolationGuardCheck()
    {
        // 1. Verify active protected repos remain clean.
        foreach (string subRepo in new[] { "Glacier.Inference", "Glacier.Quant" })
        {
            string fullPath = Path.Combine(E2EConfig.RepoRoot, subRepo);
            Assert.True(Directory.Exists(fullPath), $"Expected protected directory '{fullPath}' to exist.");

            bool hasOwnGit = Directory.Exists(Path.Combine(fullPath, ".git")) || File.Exists(Path.Combine(fullPath, ".git"));
            ProcessResult res = hasOwnGit
                ? await ProcessRunner.RunProcessAsync("git", ["-C", fullPath, "status", "--porcelain"])
                : await ProcessRunner.RunProcessAsync("git", ["status", "--porcelain", "--", subRepo]);

            Assert.Equal(0, res.ExitCode);
            Assert.True(string.IsNullOrWhiteSpace(res.StdOut), $"{subRepo} is dirty:\n{res.StdOut}");
        }

        // 2. Verify git status --porcelain guard actively detects an untracked violation in a temp git repo.
        using var tmpRepo = new TempDirectoryScope("glacier_git_guard_");
        ProcessResult init = await ProcessRunner.RunProcessAsync("git", ["-C", tmpRepo.Path, "init"]);
        Assert.Equal(0, init.ExitCode);

        await File.WriteAllTextAsync(tmpRepo.FilePath("untracked_canary.txt"), "boundary test");
        ProcessResult status = await ProcessRunner.RunProcessAsync("git", ["-C", tmpRepo.Path, "status", "--porcelain"]);
        Assert.Equal(0, status.ExitCode);
        Assert.Contains("untracked_canary.txt", status.StdOut, StringComparison.Ordinal);
    }

    [Fact]
    [Trait("Category", "Tier2")]
    [Trait("Feature", "F13")]
    [Trait("Phase", "Baseline")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T2_F13_05_ForbiddenExternalToolingPatternScan()
    {
        IEnumerable<string> csFiles = Directory.EnumerateFiles(
            E2EConfig.LittleBitSrcRoot,
            "*.cs",
            SearchOption.AllDirectories)
            .Where(p =>
                !p.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase) &&
                !p.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase));

        var violations = new List<string>();
        foreach (string file in csFiles)
        {
            string text = await File.ReadAllTextAsync(file);
            if (ForbiddenProcessInvokeRegex().IsMatch(text))
            {
                violations.Add(Path.GetRelativePath(E2EConfig.LittleBitRoot, file));
            }
        }

        Assert.Empty(violations);
    }

    [GeneratedRegex(@"(?:ProcessStartInfo|Process\.Start)[^\r\n;]{0,160}\b(?:python3?|pytest|pip|conda|llama-cli|llama-server)\b", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex ForbiddenProcessInvokeRegex();
}
