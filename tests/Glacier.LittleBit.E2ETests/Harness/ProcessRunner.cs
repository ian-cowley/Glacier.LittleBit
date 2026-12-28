using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;

namespace Glacier.LittleBit.E2ETests.Harness;

public sealed record ProcessResult(
    int ExitCode,
    string StdOut,
    string StdErr,
    TimeSpan Elapsed,
    bool TimedOut)
{
    public string CombinedOutput => string.IsNullOrEmpty(StdErr)
        ? StdOut
        : string.IsNullOrEmpty(StdOut) ? StdErr : $"{StdOut}\n{StdErr}";
}

public sealed record CliTelemetrySnapshot(
    double? VramUsedMiB,
    double? VramBudgetMiB,
    string? KvMode,
    int? PromptTokens,
    double? PrefillTokPerSec,
    int? DecodeTokens,
    double? DecodeTokPerSec,
    double? BenchUsPerOp,
    double? BenchMaxDiff);

public sealed record ChatTurnStats(
    int? KvPos,
    int? PromptTokens,
    double? PrefillMs,
    double? DecodeTokPerSec);

public sealed record InspectGpuFit(
    double RequiredMiB,
    double UsableMiB,
    bool Fits);

public sealed class TempDirectoryScope : IDisposable
{
    public string Path { get; }

    public TempDirectoryScope(string prefix = "glacier_e2e_")
    {
        if (string.IsNullOrWhiteSpace(prefix) || prefix.StartsWith('.'))
        {
            throw new ArgumentException("Prefix must be non-empty and must not start with '.'", nameof(prefix));
        }

        string dirName = $"{prefix}{Guid.NewGuid():N}";
        Path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), dirName);
        Directory.CreateDirectory(Path);
    }

    public string FilePath(string relativeName) => System.IO.Path.Combine(Path, relativeName);

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(Path))
            {
                Directory.Delete(Path, recursive: true);
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Best-effort cleanup of temp directory.
            System.Diagnostics.Debug.WriteLine($"Temp directory cleanup ignored: {ex.Message}");
        }
    }
}

public sealed class BuildLockHandle : IDisposable
{
    private readonly SemaphoreSlim _inProcessLock;
    private readonly FileStream? _fileLock;
    private int _disposed;

    internal BuildLockHandle(SemaphoreSlim inProcessLock, FileStream? fileLock)
    {
        _inProcessLock = inProcessLock;
        _fileLock = fileLock;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        _fileLock?.Dispose();
        _inProcessLock.Release();
    }
}

public static partial class ProcessRunner
{
    private static readonly SemaphoreSlim InProcessBuildLock = new(1, 1);

    public static async Task<BuildLockHandle> AcquireBuildLockAsync(TimeSpan? waitTimeout = null, CancellationToken cancellationToken = default)
    {
        TimeSpan limit = waitTimeout ?? TimeSpan.FromMinutes(10);
        var sw = Stopwatch.StartNew();

        await InProcessBuildLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            bool lockAlreadyHeldByCaller = string.Equals(
                Environment.GetEnvironmentVariable("GLACIER_BUILD_LOCK_HELD"),
                "1",
                StringComparison.Ordinal);

            if (lockAlreadyHeldByCaller)
            {
                return new BuildLockHandle(InProcessBuildLock, null);
            }

            string lockPath = E2EConfig.WorkspaceBuildLockPath;
            string? lockDir = Path.GetDirectoryName(lockPath);
            if (!string.IsNullOrEmpty(lockDir))
            {
                Directory.CreateDirectory(lockDir);
            }

            while (true)
            {
                try
                {
                    var fs = new FileStream(lockPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
                    return new BuildLockHandle(InProcessBuildLock, fs);
                }
                catch (IOException) when (sw.Elapsed < limit)
                {
                    await Task.Delay(200, cancellationToken).ConfigureAwait(false);
                }
            }
        }
        catch
        {
            InProcessBuildLock.Release();
            throw;
        }
    }

    public static Task<ProcessResult> RunCliAsync(
        IEnumerable<string> args,
        TimeSpan? timeout = null,
        string? stdinText = null,
        IReadOnlyDictionary<string, string?>? envOverrides = null,
        bool useBuildLock = true,
        string? executableOverride = null,
        string? workingDirectory = null,
        CancellationToken cancellationToken = default)
    {
        string exe = executableOverride ?? E2EConfig.ResolveCliExecutable();
        return RunProcessAsync(
            exe,
            args,
            timeout ?? TimeSpan.FromMinutes(3),
            stdinText,
            envOverrides,
            useBuildLock,
            workingDirectory ?? E2EConfig.RepoRoot,
            cancellationToken);
    }

    public static Task<ProcessResult> RunGlacierCliAsync(
        IEnumerable<string> args,
        TimeSpan? timeout = null,
        string? stdinText = null,
        IReadOnlyDictionary<string, string?>? envOverrides = null,
        bool useBuildLock = false,
        string? workingDirectory = null,
        CancellationToken cancellationToken = default)
    {
        (string executable, IReadOnlyList<string> prefixArgs) = E2EConfig.ResolveGlacierCli();
        string[] fullArgs = [.. prefixArgs, .. args];
        return RunProcessAsync(
            executable,
            fullArgs,
            timeout ?? TimeSpan.FromMinutes(2),
            stdinText,
            envOverrides,
            useBuildLock,
            workingDirectory ?? E2EConfig.RepoRoot,
            cancellationToken);
    }

    public static async Task<ProcessResult> RunProcessAsync(
        string fileName,
        IEnumerable<string> args,
        TimeSpan? timeout = null,
        string? stdinText = null,
        IReadOnlyDictionary<string, string?>? envOverrides = null,
        bool useBuildLock = false,
        string? workingDirectory = null,
        CancellationToken cancellationToken = default)
    {
        BuildLockHandle? lockHandle = useBuildLock
            ? await AcquireBuildLockAsync(cancellationToken: cancellationToken).ConfigureAwait(false)
            : null;

        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = fileName,
                WorkingDirectory = workingDirectory ?? E2EConfig.RepoRoot,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                RedirectStandardInput = stdinText is not null,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8,
                CreateNoWindow = true
            };

            foreach (string arg in args)
            {
                psi.ArgumentList.Add(arg);
            }

            if (envOverrides is not null)
            {
                foreach ((string key, string? value) in envOverrides)
                {
                    if (value is null)
                    {
                        psi.Environment.Remove(key);
                    }
                    else
                    {
                        psi.Environment[key] = value;
                    }
                }
            }

            using var process = new Process { StartInfo = psi };
            var sw = Stopwatch.StartNew();

            if (!process.Start())
            {
                throw new InvalidOperationException($"Failed to start process '{fileName}'.");
            }

            Task<string> stdOutTask = process.StandardOutput.ReadToEndAsync(CancellationToken.None);
            Task<string> stdErrTask = process.StandardError.ReadToEndAsync(CancellationToken.None);

            if (stdinText is not null)
            {
                await process.StandardInput.WriteAsync(stdinText).ConfigureAwait(false);
                await process.StandardInput.FlushAsync().ConfigureAwait(false);
                process.StandardInput.Close();
            }

            TimeSpan effectiveTimeout = timeout ?? TimeSpan.FromMinutes(3);
            using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            timeoutCts.CancelAfter(effectiveTimeout);

            bool timedOut = false;
            try
            {
                await process.WaitForExitAsync(timeoutCts.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
            {
                timedOut = true;
                try
                {
                    process.Kill(entireProcessTree: true);
                }
                catch (Exception ex) when (ex is InvalidOperationException or System.ComponentModel.Win32Exception or NotSupportedException)
                {
                    // Process may have exited concurrently.
                    System.Diagnostics.Debug.WriteLine($"Process.Kill ignored: {ex.Message}");
                }
            }

            // Wait briefly for stdout/stderr drainage in case a grandchild process (e.g. build server) inherited pipe handles.
            Task allStreams = Task.WhenAll(stdOutTask, stdErrTask);
            await Task.WhenAny(allStreams, Task.Delay(TimeSpan.FromSeconds(5), CancellationToken.None)).ConfigureAwait(false);
            string stdOut = stdOutTask.IsCompletedSuccessfully ? await stdOutTask.ConfigureAwait(false) : string.Empty;
            string stdErr = stdErrTask.IsCompletedSuccessfully ? await stdErrTask.ConfigureAwait(false) : string.Empty;
            sw.Stop();

            int exitCode = timedOut ? -1 : process.ExitCode;
            return new ProcessResult(exitCode, stdOut, stdErr, sw.Elapsed, timedOut);
        }
        finally
        {
            lockHandle?.Dispose();
        }
    }

    public static CliTelemetrySnapshot ParseTelemetry(string output)
    {
        double? vramUsed = null;
        double? vramBudget = null;
        string? kvMode = null;

        Match vramMatch = VramRegex().Match(output);
        if (vramMatch.Success)
        {
            vramUsed = ParseDouble(vramMatch.Groups[1].Value);
            vramBudget = ParseDouble(vramMatch.Groups[2].Value);
            kvMode = vramMatch.Groups[3].Value;
        }

        int? promptTokens = null;
        double? prefillTokS = null;
        int? decodeTokens = null;
        double? decodeTokS = null;

        Match statsMatch = RunStatsRegex().Match(output);
        if (statsMatch.Success)
        {
            promptTokens = int.Parse(statsMatch.Groups[1].Value, CultureInfo.InvariantCulture);
            prefillTokS = ParseDouble(statsMatch.Groups[2].Value);
            decodeTokens = int.Parse(statsMatch.Groups[3].Value, CultureInfo.InvariantCulture);
            decodeTokS = ParseDouble(statsMatch.Groups[4].Value);
        }
        else
        {
            Match prefillKeyMatch = PrefillTokSRegex().Match(output);
            if (prefillKeyMatch.Success)
            {
                prefillTokS = ParseDouble(prefillKeyMatch.Groups[1].Value);
            }

            Match decodeKeyMatch = DecodeTokSRegex().Match(output);
            if (decodeKeyMatch.Success)
            {
                decodeTokS = ParseDouble(decodeKeyMatch.Groups[1].Value);
            }

            Match promptKeyMatch = PromptTokensRegex().Match(output);
            if (promptKeyMatch.Success)
            {
                promptTokens = int.Parse(promptKeyMatch.Groups[1].Value, CultureInfo.InvariantCulture);
            }
        }

        double? benchUsPerOp = null;
        double? benchMaxDiff = null;

        Match usMatch = BenchUsPerOpRegex().Match(output);
        if (usMatch.Success)
        {
            benchUsPerOp = ParseDouble(usMatch.Groups[1].Value);
        }

        Match diffMatch = BenchMaxDiffRegex().Match(output);
        if (diffMatch.Success)
        {
            benchMaxDiff = ParseDouble(diffMatch.Groups[1].Value);
        }

        return new CliTelemetrySnapshot(
            vramUsed,
            vramBudget,
            kvMode,
            promptTokens,
            prefillTokS,
            decodeTokens,
            decodeTokS,
            benchUsPerOp,
            benchMaxDiff);
    }

    public static IReadOnlyList<ChatTurnStats> ParseChatTurns(string diagnosticsOutput)
    {
        var turns = new List<ChatTurnStats>();
        foreach (string line in diagnosticsOutput.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries))
        {
            if (!line.Contains("kv_pos", StringComparison.OrdinalIgnoreCase) &&
                !line.Contains("prompt_tokens", StringComparison.OrdinalIgnoreCase) &&
                !line.Contains("prefill_ms", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            int? kvPos = TryMatchInt(KvPosRegex(), line);
            int? promptToks = TryMatchInt(PromptTokensRegex(), line);
            double? prefillMs = TryMatchDouble(PrefillMsRegex(), line);
            double? decodeTokS = TryMatchDouble(DecodeTokSRegex(), line);

            if (kvPos.HasValue || promptToks.HasValue || prefillMs.HasValue || decodeTokS.HasValue)
            {
                turns.Add(new ChatTurnStats(kvPos, promptToks, prefillMs, decodeTokS));
            }
        }
        return turns;
    }

    public static string StripStatsFooter(string stdout)
    {
        var lines = stdout.Split(['\r', '\n'], StringSplitOptions.None)
            .Where(l =>
                !l.StartsWith("Loaded ", StringComparison.Ordinal) &&
                !l.StartsWith("[Stats]", StringComparison.Ordinal))
            .ToArray();
        return string.Join('\n', lines).Trim();
    }

    public static InspectGpuFit ParseInspectRtx4060Vram(string inspectOutput)
    {
        Match m = InspectRtx4060Regex().Match(inspectOutput);
        if (!m.Success)
        {
            throw new Xunit.Sdk.XunitException($"Expected RTX 4060 VRAM fit line in inspect output, got:\n{inspectOutput}");
        }

        double reqMiB = ParseDouble(m.Groups[1].Value);
        double usableMiB = ParseDouble(m.Groups[2].Value);
        string status = m.Groups[3].Value.Trim();
        bool fits = status.StartsWith("FITS", StringComparison.OrdinalIgnoreCase);

        return new InspectGpuFit(reqMiB, usableMiB, fits);
    }

    public static async Task AssertInspectRtx4060FitsAsync(
        string modelPath,
        int ctx,
        string kvMode,
        string? executableOverride = null)
    {
        ProcessResult inspect = await RunCliAsync(
            ["inspect", modelPath, "--ctx", ctx.ToString(CultureInfo.InvariantCulture), "--kv", kvMode],
            executableOverride: executableOverride).ConfigureAwait(false);

        if (inspect.ExitCode != 0)
        {
            throw new Xunit.Sdk.XunitException(
                $"glacier-lbit inspect failed (exit {inspect.ExitCode}) for '{modelPath}':\n{inspect.CombinedOutput}");
        }

        if (inspect.CombinedOutput.Contains("OOM", StringComparison.OrdinalIgnoreCase) ||
            inspect.CombinedOutput.Contains("exceed", StringComparison.OrdinalIgnoreCase))
        {
            throw new Xunit.Sdk.XunitException(
                $"Unexpected OOM/exceeded message in inspect output:\n{inspect.CombinedOutput}");
        }

        InspectGpuFit fit = ParseInspectRtx4060Vram(inspect.CombinedOutput);
        if (!fit.Fits || !(fit.RequiredMiB > 0.0 && fit.RequiredMiB <= E2EConfig.Rtx4060UsableVramMiB))
        {
            throw new Xunit.Sdk.XunitException(
                $"RTX 4060 VRAM fit check failed: req={fit.RequiredMiB:F1} MiB, usable={fit.UsableMiB:F1} MiB, fits={fit.Fits} (limit {E2EConfig.Rtx4060UsableVramMiB:F1} MiB).\n{inspect.CombinedOutput}");
        }
    }

    public static double ExtractEvalMetric(string evalOutput, string suiteName)
    {
        if (string.IsNullOrWhiteSpace(evalOutput))
        {
            throw new Xunit.Sdk.XunitException($"Eval suite '{suiteName}' produced empty output.");
        }

        if (evalOutput.Contains("NaN", StringComparison.OrdinalIgnoreCase) ||
            evalOutput.Contains("Infinity", StringComparison.OrdinalIgnoreCase))
        {
            throw new Xunit.Sdk.XunitException($"Eval suite '{suiteName}' produced non-finite output:\n{evalOutput}");
        }

        string[] lines = evalOutput.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries);

        foreach (string line in lines)
        {
            Match keyed = EvalKeyedMetricRegex().Match(line);
            if (keyed.Success)
            {
                double val = ParseDouble(keyed.Groups[1].Value);
                if (double.IsFinite(val) && val >= 0.0)
                {
                    return val;
                }
            }
        }

        foreach (string line in lines)
        {
            Match pct = EvalPercentMetricRegex().Match(line);
            if (pct.Success)
            {
                string groupVal = pct.Groups[1].Success ? pct.Groups[1].Value : pct.Groups[2].Value;
                double val = ParseDouble(groupVal);
                if (double.IsFinite(val) && val >= 0.0)
                {
                    return val;
                }
            }
        }

        foreach (string line in lines)
        {
            Match ratio = EvalRatioMetricRegex().Match(line);
            if (ratio.Success)
            {
                string numStr = ratio.Groups[1].Success ? ratio.Groups[1].Value : ratio.Groups[3].Value;
                string denStr = ratio.Groups[2].Success ? ratio.Groups[2].Value : ratio.Groups[4].Value;
                double num = ParseDouble(numStr);
                double den = ParseDouble(denStr);
                if (double.IsFinite(num) && double.IsFinite(den) && den > 0.0 && num >= 0.0)
                {
                    return num / den;
                }
            }
        }

        throw new Xunit.Sdk.XunitException(
            $"Expected finite numeric score/metric in eval --suite {suiteName} output, got:\n{evalOutput}");
    }

    private static double ParseDouble(string s) =>
        double.Parse(s, NumberStyles.Float, CultureInfo.InvariantCulture);

    private static int? TryMatchInt(Regex regex, string input)
    {
        Match m = regex.Match(input);
        return m.Success ? int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture) : null;
    }

    private static double? TryMatchDouble(Regex regex, string input)
    {
        Match m = regex.Match(input);
        return m.Success ? ParseDouble(m.Groups[1].Value) : null;
    }

    [GeneratedRegex(@"VRAM\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB\s*/\s*([0-9]+(?:\.[0-9]+)?)\s*MiB\s*\|\s*KV\s*=\s*(\w+)", RegexOptions.IgnoreCase)]
    private static partial Regex VramRegex();

    [GeneratedRegex(@"\[Stats\]\s*prompt\s*=\s*(\d+)\s*toks\s*\(([0-9]+(?:\.[0-9]+)?)\s*tok/s\),\s*decode\s*=\s*(\d+)\s*toks\s*\(([0-9]+(?:\.[0-9]+)?)\s*tok/s\)", RegexOptions.IgnoreCase)]
    private static partial Regex RunStatsRegex();

    [GeneratedRegex(@"prefill_tok_s\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", RegexOptions.IgnoreCase)]
    private static partial Regex PrefillTokSRegex();

    [GeneratedRegex(@"decode_tok_s\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", RegexOptions.IgnoreCase)]
    private static partial Regex DecodeTokSRegex();

    [GeneratedRegex(@"prompt_tokens\s*[:=]\s*(\d+)", RegexOptions.IgnoreCase)]
    private static partial Regex PromptTokensRegex();

    [GeneratedRegex(@"kv_pos\s*[:=]\s*(\d+)", RegexOptions.IgnoreCase)]
    private static partial Regex KvPosRegex();

    [GeneratedRegex(@"prefill_ms\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", RegexOptions.IgnoreCase)]
    private static partial Regex PrefillMsRegex();

    [GeneratedRegex(@"([0-9]+(?:\.[0-9]+)?)\s*us/op", RegexOptions.IgnoreCase)]
    private static partial Regex BenchUsPerOpRegex();

    [GeneratedRegex(@"maxDiff\s*=\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)", RegexOptions.IgnoreCase)]
    private static partial Regex BenchMaxDiffRegex();

    [GeneratedRegex(@"RTX\s*4060[^\r\n]*?req\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB[^\r\n]*?/\s*usable\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB\s*=>\s*([^\r\n(]+)", RegexOptions.IgnoreCase)]
    private static partial Regex InspectRtx4060Regex();

    [GeneratedRegex(@"\b(?:score|pass(?:_?rate)?|accuracy|acc|passed|ppl|perplexity|exact_?match)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)(?!\s*/\s*\d)", RegexOptions.IgnoreCase)]
    private static partial Regex EvalKeyedMetricRegex();

    [GeneratedRegex(@"\b(?:eval|score|pass(?:_?\s*rate)?|accuracy|acc|passed|exact_?\s*match|correct|result|win_?\s*rate|success_?\s*rate)\s*(?:[:=]|\bis\b)\s*(?:\d+\s*/\s*\d+\s*[\(\[,;\s]+)?([0-9]+(?:\.[0-9]+)?)\s*%|\b([0-9]+(?:\.[0-9]+)?)\s*%\s*(?:passed|accuracy|acc|score|pass_?\s*rate|exact_?\s*match|correct)\b", RegexOptions.IgnoreCase)]
    private static partial Regex EvalPercentMetricRegex();

    [GeneratedRegex(@"\b(?:eval|score|pass(?:_?\s*rate)?|accuracy|acc|passed|exact_?\s*match|correct|result|win_?\s*rate|success_?\s*rate)\s*(?:[:=]|\bis\b)\s*(?:[0-9]+(?:\.[0-9]+)?\s*%\s*[\(\[,;\s]+)?(\d+)\s*/\s*(\d+)\b(?!\s*/\s*\d)|\b(\d+)\s*/\s*(\d+)\b(?!\s*/\s*\d)\s*(?:passed|correct|accuracy|score|pass_?\s*rate|exact_?\s*match)\b", RegexOptions.IgnoreCase)]
    private static partial Regex EvalRatioMetricRegex();
}
