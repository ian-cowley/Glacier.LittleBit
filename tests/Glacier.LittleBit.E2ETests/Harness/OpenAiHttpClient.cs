using System.Diagnostics;
using System.Net;
using System.Net.Http.Json;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Glacier.LittleBit.E2ETests.Harness;

public sealed class OpenAiHttpClient : IAsyncDisposable
{
    private readonly Process _serverProcess;
    private readonly BuildLockHandle? _lockHandle;
    private readonly HttpClient _http;
    private readonly StringBuilder _stdOut = new();
    private readonly StringBuilder _stdErr = new();

    public int Port { get; }
    public Uri BaseUri { get; }
    public string ServerStdOut => _stdOut.ToString();
    public string ServerStdErr => _stdErr.ToString();

    private OpenAiHttpClient(Process serverProcess, BuildLockHandle? lockHandle, int port)
    {
        _serverProcess = serverProcess;
        _lockHandle = lockHandle;
        Port = port;
        BaseUri = new Uri($"http://127.0.0.1:{port}");
        _http = new HttpClient
        {
            BaseAddress = BaseUri,
            Timeout = TimeSpan.FromMinutes(2)
        };
    }

    public static int AllocateFreePort()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;
        listener.Stop();
        return port;
    }

    public static async Task<OpenAiHttpClient> StartServerAsync(
        string modelPath,
        IEnumerable<string>? extraArgs = null,
        string? executableOverride = null,
        TimeSpan? startupTimeout = null,
        CancellationToken cancellationToken = default)
    {
        string exe = executableOverride ?? E2EConfig.ResolveCliExecutable();
        int port = AllocateFreePort();

        var psi = new ProcessStartInfo
        {
            FileName = exe,
            WorkingDirectory = E2EConfig.RepoRoot,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
            CreateNoWindow = true
        };

        psi.ArgumentList.Add("serve");
        psi.ArgumentList.Add(modelPath);
        psi.ArgumentList.Add("--host");
        psi.ArgumentList.Add("127.0.0.1");
        psi.ArgumentList.Add("--port");
        psi.ArgumentList.Add(port.ToString());

        if (extraArgs is not null)
        {
            foreach (string arg in extraArgs)
            {
                psi.ArgumentList.Add(arg);
            }
        }

        BuildLockHandle lockHandle = await ProcessRunner.AcquireBuildLockAsync(cancellationToken: cancellationToken).ConfigureAwait(false);
        var process = new Process { StartInfo = psi };
        try
        {
            if (!process.Start())
            {
                throw new InvalidOperationException($"Failed to start '{exe} serve'.");
            }
        }
        catch
        {
            lockHandle.Dispose();
            process.Dispose();
            throw;
        }

        var client = new OpenAiHttpClient(process, lockHandle, port);
        process.OutputDataReceived += (_, e) =>
        {
            if (e.Data is not null)
            {
                lock (client._stdOut) { client._stdOut.AppendLine(e.Data); }
            }
        };
        process.ErrorDataReceived += (_, e) =>
        {
            if (e.Data is not null)
            {
                lock (client._stdErr) { client._stdErr.AppendLine(e.Data); }
            }
        };
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();

        try
        {
            await client.WaitForHealthAsync(startupTimeout ?? TimeSpan.FromSeconds(60), cancellationToken).ConfigureAwait(false);
            return client;
        }
        catch
        {
            await client.DisposeAsync().ConfigureAwait(false);
            throw;
        }
    }

    private async Task WaitForHealthAsync(TimeSpan timeout, CancellationToken cancellationToken)
    {
        var sw = Stopwatch.StartNew();
        while (sw.Elapsed < timeout)
        {
            if (_serverProcess.HasExited)
            {
                throw new InvalidOperationException(
                    $"glacier-lbit serve exited prematurely with code {_serverProcess.ExitCode}.\nStdOut: {ServerStdOut}\nStdErr: {ServerStdErr}");
            }

            try
            {
                using HttpResponseMessage resp = await _http.GetAsync("/health", cancellationToken).ConfigureAwait(false);
                if (resp.StatusCode == HttpStatusCode.OK)
                {
                    return;
                }
            }
            catch (HttpRequestException)
            {
                // Still starting up.
            }

            await Task.Delay(250, cancellationToken).ConfigureAwait(false);
        }

        throw new TimeoutException(
            $"Timed out waiting for glacier-lbit serve /health on {BaseUri}.\nStdOut: {ServerStdOut}\nStdErr: {ServerStdErr}");
    }

    public async Task<(HttpStatusCode StatusCode, JsonObject? Body, string RawBody)> GetJsonAsync(string path, CancellationToken cancellationToken = default)
    {
        using HttpResponseMessage resp = await _http.GetAsync(path, cancellationToken).ConfigureAwait(false);
        string raw = await resp.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        JsonObject? body = TryParseObject(raw);
        return (resp.StatusCode, body, raw);
    }

    public async Task<(HttpStatusCode StatusCode, JsonObject? Body, string RawBody)> PostChatCompletionsAsync(
        object requestPayload,
        CancellationToken cancellationToken = default)
    {
        using HttpResponseMessage resp = await _http.PostAsJsonAsync("/v1/chat/completions", requestPayload, cancellationToken).ConfigureAwait(false);
        string raw = await resp.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        JsonObject? body = TryParseObject(raw);
        return (resp.StatusCode, body, raw);
    }

    public async Task<(HttpStatusCode StatusCode, string RawBody)> PostRawJsonAsync(
        string path,
        string rawJson,
        CancellationToken cancellationToken = default)
    {
        using var content = new StringContent(rawJson, Encoding.UTF8, "application/json");
        using HttpResponseMessage resp = await _http.PostAsync(path, content, cancellationToken).ConfigureAwait(false);
        string raw = await resp.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);
        return (resp.StatusCode, raw);
    }

    public Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken = default)
        => _http.SendAsync(request, cancellationToken);

    private static JsonObject? TryParseObject(string raw)
    {
        if (string.IsNullOrWhiteSpace(raw))
        {
            return null;
        }
        try
        {
            return JsonNode.Parse(raw)?.AsObject();
        }
        catch (JsonException)
        {
            return null;
        }
    }

    public async ValueTask DisposeAsync()
    {
        _http.Dispose();
        try
        {
            if (!_serverProcess.HasExited)
            {
                _serverProcess.Kill(entireProcessTree: true);
                using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));
                await _serverProcess.WaitForExitAsync(cts.Token).ConfigureAwait(false);
            }
        }
        catch (Exception ex) when (ex is InvalidOperationException or System.ComponentModel.Win32Exception or NotSupportedException or OperationCanceledException)
        {
            // Ignore shutdown races.
            System.Diagnostics.Debug.WriteLine($"OpenAiHttpClient server teardown ignored: {ex.Message}");
        }
        finally
        {
            _serverProcess.Dispose();
            _lockHandle?.Dispose();
        }
    }
}
