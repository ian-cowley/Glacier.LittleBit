using System.Globalization;
using System.Text.RegularExpressions;

namespace Glacier.LittleBit.E2ETests.Harness;

public sealed record DetectedGpuAdapter(
    int Index,
    string Name,
    string Kind,
    double DedicatedMiB,
    double SharedMiB,
    double LiveBudgetMiB,
    double UsableMiB);

public static partial class GpuAndSshProbe
{
    public static async Task<IReadOnlyList<DetectedGpuAdapter>> ProbeLocalDevicesAsync(
        string? executableOverride = null,
        CancellationToken cancellationToken = default)
    {
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["devices"],
            timeout: TimeSpan.FromSeconds(30),
            useBuildLock: true,
            executableOverride: executableOverride,
            cancellationToken: cancellationToken).ConfigureAwait(false);

        if (res.ExitCode != 0)
        {
            throw new InvalidOperationException($"glacier-lbit devices failed (exit {res.ExitCode}): {res.CombinedOutput}");
        }

        var adapters = new List<DetectedGpuAdapter>();
        foreach (string line in res.CombinedOutput.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries))
        {
            Match m = DeviceLineRegex().Match(line);
            if (!m.Success)
            {
                continue;
            }

            adapters.Add(new DetectedGpuAdapter(
                int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture),
                m.Groups[2].Value.Trim(),
                m.Groups[3].Value.Trim(),
                double.Parse(m.Groups[4].Value, CultureInfo.InvariantCulture),
                double.Parse(m.Groups[5].Value, CultureInfo.InvariantCulture),
                double.Parse(m.Groups[6].Value, CultureInfo.InvariantCulture),
                double.Parse(m.Groups[7].Value, CultureInfo.InvariantCulture)));
        }

        return adapters;
    }

    public static async Task<ProcessResult> QueryNvidiaSmiAsync(CancellationToken cancellationToken = default)
    {
        return await ProcessRunner.RunProcessAsync(
            "nvidia-smi",
            ["--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"],
            timeout: TimeSpan.FromSeconds(15),
            cancellationToken: cancellationToken).ConfigureAwait(false);
    }

    public static Task<ProcessResult> RunSshAsync(
        string userAtHost,
        string remoteCommand,
        TimeSpan? timeout = null,
        int connectTimeoutSeconds = 3,
        CancellationToken cancellationToken = default)
    {
        E2EConfig.AssertAuthorizedSshTarget(userAtHost);

        return ProcessRunner.RunProcessAsync(
            "ssh",
            [
                "-o", $"ConnectTimeout={connectTimeoutSeconds}",
                "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=accept-new",
                userAtHost,
                remoteCommand
            ],
            timeout: timeout ?? TimeSpan.FromSeconds(60),
            cancellationToken: cancellationToken);
    }

    public static Task<ProcessResult> CopyFileToRemoteAsync(
        string localPath,
        string userAtHost,
        string remotePath,
        TimeSpan? timeout = null,
        CancellationToken cancellationToken = default)
    {
        E2EConfig.AssertAuthorizedSshTarget(userAtHost);

        return ProcessRunner.RunProcessAsync(
            "scp",
            [
                "-o", "ConnectTimeout=3",
                "-o", "BatchMode=yes",
                "-o", "StrictHostKeyChecking=accept-new",
                localPath,
                $"{userAtHost}:{remotePath}"
            ],
            timeout: timeout ?? TimeSpan.FromMinutes(2),
            cancellationToken: cancellationToken);
    }

    [GeneratedRegex(@"\[(\d+)\]\s+(.+?)\s+\(([^)]+)\)\s+\|\s+Dedicated=([0-9.]+)\s*MiB\s+\|\s+Shared=([0-9.]+)\s*MiB\s+\|\s+LiveBudget=([0-9.]+)\s*MiB\s+\|\s+Usable=([0-9.]+)\s*MiB")]
    private static partial Regex DeviceLineRegex();
}
