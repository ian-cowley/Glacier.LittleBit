using System.Globalization;

namespace Glacier.LittleBit.E2ETests.Harness;

public static class E2EConfig
{
    public const double Rtx4060UsableVramMiB = 6804.0;
    public const double R4BaselineSecondsPerLayer = 388.0;

    public const string Rtx4060Query = "4060";
    public const string Amd890mQuery = "890m";
    public const string Rtx3060Query = "3060";

    public static string? SshWindowsRtx3060Host =>
        EnvOrNull("GLACIER_SSH_WIN_HOST") ?? EnvOrNull("GLACIER_SSH_WIN_RTX3060_HOST");

    public static string? SshLinux890mHost =>
        EnvOrNull("GLACIER_SSH_LINUX_HOST") ?? EnvOrNull("GLACIER_SSH_LINUX_890M_HOST");

    private static IReadOnlyList<string> GetForbiddenHosts()
    {
        string? raw = Environment.GetEnvironmentVariable("GLACIER_SSH_FORBIDDEN_HOSTS");
        if (string.IsNullOrWhiteSpace(raw))
        {
            return Array.Empty<string>();
        }

        return raw
            .Split([',', ';'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToArray();
    }

    private static IReadOnlyList<string> GetAuthorizedSshHosts()
    {
        var allowed = new List<string>();
        void AddTarget(string? target)
        {
            if (string.IsNullOrWhiteSpace(target))
            {
                return;
            }

            string trimmed = target.Trim();
            allowed.Add(trimmed);
            int at = trimmed.IndexOf('@');
            if (at >= 0 && at + 1 < trimmed.Length)
            {
                allowed.Add(trimmed[(at + 1)..]);
            }
        }

        AddTarget(SshWindowsRtx3060Host);
        AddTarget(SshLinux890mHost);

        string? extraAllowed = Environment.GetEnvironmentVariable("GLACIER_SSH_ALLOWED_HOSTS");
        if (!string.IsNullOrWhiteSpace(extraAllowed))
        {
            foreach (string entry in extraAllowed.Split([',', ';'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                AddTarget(entry);
            }
        }

        return allowed.Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
    }

    public static string RepoRoot { get; } = ResolveRepoRoot();

    public static string LittleBitRoot => Path.Combine(RepoRoot, "Glacier.LittleBit");
    public static string LittleBitSolutionPath => Path.Combine(LittleBitRoot, "Glacier.LittleBit.slnx");
    public static string LittleBitSrcRoot => Path.Combine(LittleBitRoot, "src");
    public static string LittleBitCliProjectPath => Path.Combine(LittleBitSrcRoot, "Glacier.LittleBit.Cli", "Glacier.LittleBit.Cli.csproj");

    public static string WorkspaceBuildLockPath
    {
        get
        {
            string? envOverride = Environment.GetEnvironmentVariable("GLACIER_BUILD_LOCK_PATH");
            if (!string.IsNullOrWhiteSpace(envOverride))
            {
                return envOverride;
            }

            return Path.Combine(Path.GetTempPath(), "glacier_littlebit_workspace_build.lock");
        }
    }

    public static string ModelsRoot => ResolveModelsRoot();

    public static string LittleBitModelsDir => Path.Combine(ModelsRoot, "littlebit");

    public static string LmStudioModelsDir => ResolveLmStudioModelsDir();

    public static string HfHubDir => ResolveHfHubDir();

    public static string Qwen3_4B_Gltb =>
        EnvOrDefault("GLACIER_TEST_GLTB_4B", Path.Combine(LittleBitModelsDir, "qwen3-4b-1.0bpw.gltb"));

    public static string Coherent_4B_Gltb =>
        EnvOrDefault("GLACIER_TEST_COHERENT_4B_GLTB", Path.Combine(LittleBitModelsDir, "glacier-grandmaster-4b-hybrid-coherent.gltb"));

    public static string Qwen3_8B_Gltb =>
        EnvOrDefault("GLACIER_TEST_GLTB_8B", Path.Combine(LittleBitModelsDir, "qwen3-8b-0.55bpw.gltb"));

    public static string Qwen3_8B_Q4eh_Gltb =>
        EnvOrDefault("GLACIER_TEST_GLTB_8B_Q4EH", Path.Combine(LittleBitModelsDir, "qwen3-8b-0.55bpw-q4eh.gltb"));

    public static string Qwen3_8B_CheckpointDir =>
        EnvOrDefault("GLACIER_TEST_CKPT_8B", Path.Combine(ModelsRoot, "littlebit-qwen3-8b-0.55bpw"));

    public static string Grandmaster4BGguf =>
        EnvOrDefault("GLACIER_TEST_GGUF_4B", Path.Combine(ModelsRoot, "Glacier-Grandmaster-4B-Q4_K_M.gguf"));

    public static string Grandmaster7BGguf =>
        EnvOrDefault("GLACIER_TEST_GGUF_7B", Path.Combine(ModelsRoot, "Glacier-Grandmaster-7B-Q4_K_M.gguf"));

    public static string ArchitectCoder14BGguf =>
        EnvOrDefault("GLACIER_TEST_GGUF_CODER_14B", Path.Combine(ModelsRoot, "Glacier-Architect-Coder-14B-Q4_K_M.gguf"));

    public static string DeepSeekR1Distill14BGguf =>
        EnvOrDefault("GLACIER_TEST_GGUF_DEEPSEEK_14B", Path.Combine(ModelsRoot, "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf"));

    public static string Qwen25_7B_Instruct_1M_Gguf =>
        EnvOrDefault(
            "GLACIER_TEST_QWEN25_7B_1M_GGUF",
            Path.Combine(LmStudioModelsDir, "lmstudio-community", "Qwen2.5-7B-Instruct-1M-GGUF", "Qwen2.5-7B-Instruct-1M-Q4_K_M.gguf"));

    public static string Qwen3_4B_Instruct_Gguf =>
        EnvOrDefault(
            "GLACIER_TEST_QWEN3_4B_INSTRUCT_GGUF",
            Path.Combine(LmStudioModelsDir, "lmstudio-community", "Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"));

    public static string DeepSeekR1_8B_Gguf =>
        EnvOrDefault(
            "GLACIER_TEST_DEEPSEEK_R1_8B_GGUF",
            Path.Combine(LmStudioModelsDir, "lmstudio-community", "DeepSeek-R1-0528-Qwen3-8B-GGUF", "DeepSeek-R1-0528-Qwen3-8B-Q4_K_M.gguf"));

    public static string SmolLm2_135M_Dir =>
        EnvOrDefault(
            "GLACIER_TEST_SMOLLM2_135M_DIR",
            ResolveHfSnapshotDir("models--HuggingFaceTB--SmolLM2-135M-Instruct", "12fd25f77366fa6b3b4b768ec3050bf629380bac"));

    public static (string Executable, IReadOnlyList<string> PrefixArgs) ResolveGlacierCli()
    {
        string? overrideExe = Environment.GetEnvironmentVariable("GLACIER_CLI_EXE");
        if (!string.IsNullOrWhiteSpace(overrideExe))
        {
            if (!File.Exists(overrideExe))
            {
                throw new FileNotFoundException($"GLACIER_CLI_EXE points to missing binary: '{overrideExe}'.", overrideExe);
            }
            return (Path.GetFullPath(overrideExe), Array.Empty<string>());
        }

        string cliProjectDir = Path.Combine(RepoRoot, "Glacier.Cli", "src", "Glacier.Cli");
        string[] builtCandidates =
        [
            Path.Combine(cliProjectDir, "bin", "Release", "net10.0", "glacier.exe"),
            Path.Combine(cliProjectDir, "bin", "Release", "net10.0", "win-x64", "publish", "glacier.exe"),
            Path.Combine(cliProjectDir, "bin", "Release", "net10.0", "publish", "glacier.exe"),
            Path.Combine(cliProjectDir, "bin", "Debug", "net10.0", "glacier.exe"),
            Path.Combine(cliProjectDir, "bin", "Release", "net10.0", "glacier"),
            Path.Combine(cliProjectDir, "bin", "Debug", "net10.0", "glacier")
        ];

        foreach (string candidate in builtCandidates)
        {
            if (File.Exists(candidate))
            {
                return (candidate, Array.Empty<string>());
            }
        }

        string cliCsproj = Path.Combine(cliProjectDir, "Glacier.Cli.csproj");
        string[] builtDllCandidates =
        [
            Path.Combine(cliProjectDir, "bin", "Release", "net10.0", "Glacier.Cli.dll"),
            Path.Combine(cliProjectDir, "bin", "Release", "net10.0", "glacier.dll"),
            Path.Combine(cliProjectDir, "bin", "Debug", "net10.0", "Glacier.Cli.dll"),
            Path.Combine(cliProjectDir, "bin", "Debug", "net10.0", "glacier.dll")
        ];

        if (File.Exists(cliCsproj) && builtDllCandidates.Any(File.Exists))
        {
            return ("dotnet", ["run", "--project", cliCsproj, "--no-build", "--"]);
        }

        string? pathEnv = Environment.GetEnvironmentVariable("PATH");
        if (!string.IsNullOrWhiteSpace(pathEnv))
        {
            string inferenceCliDir = Path.GetFullPath(Path.Combine(RepoRoot, "Glacier.Inference", "src", "Glacier.Inference.Cli"));
            foreach (string dir in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
            {
                try
                {
                    string fullDir = Path.GetFullPath(dir);
                    if (fullDir.StartsWith(inferenceCliDir, StringComparison.OrdinalIgnoreCase))
                    {
                        continue;
                    }

                    foreach (string exeName in new[] { "glacier.exe", "glacier" })
                    {
                        string pathCandidate = Path.Combine(fullDir, exeName);
                        if (File.Exists(pathCandidate))
                        {
                            return (pathCandidate, Array.Empty<string>());
                        }
                    }
                }
                catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException or System.Security.SecurityException)
                {
                    // Ignore malformed PATH entries.
                    System.Diagnostics.Debug.WriteLine($"Malformed PATH entry '{dir}' ignored: {ex.Message}");
                }
            }
        }

        return ("glacier", Array.Empty<string>());
    }

    public static string ResolveCliExecutable()
    {
        string? overrideExe = Environment.GetEnvironmentVariable("GLACIER_LBIT_EXE");
        if (!string.IsNullOrWhiteSpace(overrideExe))
        {
            if (!File.Exists(overrideExe))
            {
                throw new FileNotFoundException($"GLACIER_LBIT_EXE points to missing binary: '{overrideExe}'.", overrideExe);
            }
            return Path.GetFullPath(overrideExe);
        }

        string releaseExe = Path.Combine(LittleBitSrcRoot, "Glacier.LittleBit.Cli", "bin", "Release", "net10.0", "glacier-lbit.exe");
        if (File.Exists(releaseExe))
        {
            return releaseExe;
        }

        string aotExe = Path.Combine(LittleBitSrcRoot, "Glacier.LittleBit.Cli", "bin", "Release", "net10.0", "win-x64", "publish", "glacier-lbit.exe");
        if (File.Exists(aotExe))
        {
            return aotExe;
        }

        string debugExe = Path.Combine(LittleBitSrcRoot, "Glacier.LittleBit.Cli", "bin", "Debug", "net10.0", "glacier-lbit.exe");
        if (File.Exists(debugExe))
        {
            return debugExe;
        }

        throw new FileNotFoundException(
            $"Could not locate glacier-lbit.exe. Checked GLACIER_LBIT_EXE, '{releaseExe}', '{aotExe}', and '{debugExe}'.");
    }

    public static string RequireFile(string path, string description)
    {
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"Required {description} not found at '{path}'.", path);
        }
        return path;
    }

    public static string RequireDirectory(string path, string description)
    {
        if (!Directory.Exists(path))
        {
            throw new DirectoryNotFoundException($"Required {description} directory not found at '{path}'.");
        }
        return path;
    }

    public static string RequireSshTarget(string? target, string envVarName, string description)
    {
        if (string.IsNullOrWhiteSpace(target))
        {
            throw new InvalidOperationException(
                $"Remote LAN SSH target for {description} is not configured. Set environment variable '{envVarName}' (e.g. 'user@host') to execute RemoteLan tests.");
        }

        string trimmed = target.Trim();
        AssertAuthorizedSshTarget(trimmed);
        return trimmed;
    }

    public static void AssertAuthorizedSshTarget(string? target)
    {
        if (string.IsNullOrWhiteSpace(target))
        {
            throw new InvalidOperationException(
                "SSH target cannot be null or empty. Set GLACIER_SSH_WIN_HOST / GLACIER_SSH_LINUX_HOST.");
        }

        foreach (string forbidden in GetForbiddenHosts())
        {
            if (target.Contains(forbidden, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException($"SECURITY VIOLATION: Forbidden remote host '{forbidden}' referenced in '{target}'.");
            }
        }

        IReadOnlyList<string> authorizedHosts = GetAuthorizedSshHosts();
        bool authorized = authorizedHosts.Any(h => string.Equals(h, target, StringComparison.OrdinalIgnoreCase));
        if (!authorized)
        {
            throw new InvalidOperationException(
                $"Unauthorized SSH target '{target}'. Configure GLACIER_SSH_WIN_HOST, GLACIER_SSH_LINUX_HOST, or GLACIER_SSH_ALLOWED_HOSTS. Current allowed: {(authorizedHosts.Count == 0 ? "<none>" : string.Join(", ", authorizedHosts))}.");
        }
    }

    public static string BuildDeterministicPrompt(int approximateTokens, string? suffix = null)
    {
        string[] words =
        [
            "compute", "vector", "matrix", "cache", "tensor", "kernel", "memory", "thread",
            "stream", "buffer", "scalar", "shader", "device", "budget", "signal", "token"
        ];
        var parts = new List<string>(approximateTokens + 4);
        for (int i = 0; i < approximateTokens; i++)
        {
            parts.Add(words[i % words.Length]);
        }

        if (!string.IsNullOrWhiteSpace(suffix))
        {
            parts.Add(suffix);
        }

        return string.Join(' ', parts);
    }

    public static string FormatFloat(double value) => value.ToString("0.####", CultureInfo.InvariantCulture);

    private static string? EnvOrNull(string envName)
    {
        string? val = Environment.GetEnvironmentVariable(envName);
        return string.IsNullOrWhiteSpace(val) ? null : val.Trim();
    }

    private static string EnvOrDefault(string envName, string fallback)
    {
        string? val = Environment.GetEnvironmentVariable(envName);
        return string.IsNullOrWhiteSpace(val) ? fallback : val;
    }

    private static string ResolveModelsRoot()
    {
        if (EnvOrNull("GLACIER_MODELS_DIR") is { } envDir)
        {
            return envDir;
        }

        string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string[] candidates =
        [
            Path.Combine(RepoRoot, "models"),
            Path.Combine(LittleBitRoot, "models"),
            Path.Combine(userProfile, "GlacierModels"),
            Path.Combine(userProfile, ".glacier", "models")
        ];

        foreach (string candidate in candidates)
        {
            if (Directory.Exists(candidate))
            {
                return candidate;
            }
        }

        return candidates[0];
    }

    private static string ResolveLmStudioModelsDir()
    {
        if (EnvOrNull("GLACIER_LMSTUDIO_MODELS_DIR") is { } envDir)
        {
            return envDir;
        }

        string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string[] candidates =
        [
            Path.Combine(userProfile, ".lmstudio", "models"),
            Path.Combine(localAppData, "LM-Studio", "models"),
            Path.Combine(ModelsRoot, "lmstudio")
        ];

        foreach (string candidate in candidates)
        {
            if (Directory.Exists(candidate))
            {
                return candidate;
            }
        }

        return candidates[0];
    }

    private static string ResolveHfHubDir()
    {
        if (EnvOrNull("GLACIER_HF_HUB_DIR") is { } envDir)
        {
            return envDir;
        }

        if (EnvOrNull("HF_HUB_CACHE") is { } hubCache)
        {
            return hubCache;
        }

        if (EnvOrNull("HF_HOME") is { } hfHome)
        {
            return Path.Combine(hfHome, "hub");
        }

        string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        return Path.Combine(userProfile, ".cache", "huggingface", "hub");
    }

    private static string ResolveHfSnapshotDir(string repoFolderName, string defaultRevision)
    {
        string snapshotsRoot = Path.Combine(HfHubDir, repoFolderName, "snapshots");
        string preferred = Path.Combine(snapshotsRoot, defaultRevision);
        if (Directory.Exists(preferred))
        {
            return preferred;
        }

        if (Directory.Exists(snapshotsRoot))
        {
            string? firstSnapshot = Directory.EnumerateDirectories(snapshotsRoot).FirstOrDefault();
            if (!string.IsNullOrEmpty(firstSnapshot))
            {
                return firstSnapshot;
            }
        }

        return preferred;
    }

    private static string ResolveRepoRoot()
    {
        string[] candidates =
        [
            Directory.GetCurrentDirectory(),
            AppContext.BaseDirectory
        ];

        foreach (string start in candidates)
        {
            var dir = new DirectoryInfo(start);
            while (dir is not null)
            {
                string slnx = Path.Combine(dir.FullName, "Glacier.LittleBit", "Glacier.LittleBit.slnx");
                if (File.Exists(slnx))
                {
                    return dir.FullName;
                }
                dir = dir.Parent;
            }
        }

        throw new DirectoryNotFoundException("Could not locate repository root containing Glacier.LittleBit/Glacier.LittleBit.slnx.");
    }
}
