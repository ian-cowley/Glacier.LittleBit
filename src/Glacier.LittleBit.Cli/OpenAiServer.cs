namespace Glacier.LittleBit.Cli;

using System;
using System.Buffers;
using System.Buffers.Text;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization.Metadata;
using System.Threading;
using System.Threading.Tasks;
using Glacier.LittleBit.Runtime;

internal sealed class OpenAiServer : IDisposable
{
    private const int MaxHeaderBytes = 64 * 1024;
    private const int MaxHeaderCount = 128;
    private const int MaxTrailerLines = 128;
    private const int MaxBodyBytes = 16 * 1024 * 1024;
    private const int MaxLineBytes = 8192;
    private const int DefaultMaxConcurrentConnections = 64;
    private const int DefaultMaxQueuedInferenceWaiters = 16;

    private static readonly TimeSpan DefaultIdleReadTimeout = TimeSpan.FromSeconds(30);
    private static readonly TimeSpan DefaultHeaderReadTimeout = TimeSpan.FromSeconds(15);
    private static readonly TimeSpan DefaultInferenceQueueTimeout = TimeSpan.FromSeconds(120);
    private static readonly TimeSpan ShutdownDrainTimeout = TimeSpan.FromSeconds(15);

    private static readonly byte[] SseDoneBytes = "data: [DONE]\n\n"u8.ToArray();
    private static readonly byte[] SsePrefixBytes = "data: "u8.ToArray();
    private static readonly byte[] SseSuffixBytes = "\n\n"u8.ToArray();
    private static readonly byte[] ChunkEndBytes = "0\r\n\r\n"u8.ToArray();
    private static readonly byte[] CrlfBytes = "\r\n"u8.ToArray();
    private static readonly byte[] Continue100Bytes = "HTTP/1.1 100 Continue\r\n\r\n"u8.ToArray();

    private readonly GltbChatSession _session;
    private readonly string _modelId;
    private readonly string _deviceName;
    private readonly string _host;
    private readonly int _requestedPort;
    private readonly int _defaultMaxTokens;
    private readonly long _createdUnix;
    private readonly byte[]? _apiKeySha256;
    private readonly bool _corsAllowAny;
    private readonly HashSet<string>? _allowedCorsOrigins;
    private readonly IPAddress _bindIp;
    private readonly TcpListener _listener;
    private readonly SemaphoreSlim _inferenceLock = new(1, 1);
    private readonly ConcurrentDictionary<Task, byte> _activeClients = new();
    private readonly object _lifecycleLock = new();

    private int _activeConnectionCount;
    private int _queuedInferenceWaiters;
    private int _lastKvPos;
    private volatile bool _started;
    private int _disposed;
    private int _inferenceLockRefCount = 1; // 1 owned by Dispose(); RunAsync & HandleClientSafeAsync acquire refs.

    internal TimeSpan HeaderReadTimeout { get; set; } = DefaultHeaderReadTimeout;
    internal TimeSpan IdleReadTimeout { get; set; } = DefaultIdleReadTimeout;
    internal TimeSpan InferenceQueueWaitTimeout { get; set; } = DefaultInferenceQueueTimeout;
    internal int MaxConcurrentConnectionsLimit { get; set; } = DefaultMaxConcurrentConnections;
    internal int MaxQueuedInferenceWaitersLimit { get; set; } = DefaultMaxQueuedInferenceWaiters;
    internal int QueuedInferenceWaitersCount => Volatile.Read(ref _queuedInferenceWaiters);

    public int BoundPort { get; private set; }
    public string DisplayHost { get; }

    public OpenAiServer(
        GltbChatSession session,
        string modelId,
        string host = "127.0.0.1",
        int port = 8080,
        int defaultMaxTokens = 512)
        : this(session, modelId, host, port, defaultMaxTokens, apiKey: null, allowedCorsOrigins: null)
    {
    }

    public OpenAiServer(
        GltbChatSession session,
        string modelId,
        string host,
        int port,
        int defaultMaxTokens,
        string? apiKey,
        string? allowedCorsOrigins)
    {
        ArgumentNullException.ThrowIfNull(session);
        _session = session;
        _modelId = string.IsNullOrWhiteSpace(modelId) ? session.Runner.Config.ModelName : modelId;
        _deviceName = session.Runner.DeviceDescriptor.Name;
        _host = string.IsNullOrWhiteSpace(host) ? "127.0.0.1" : host.Trim();
        _requestedPort = port;
        _defaultMaxTokens = defaultMaxTokens > 0 ? defaultMaxTokens : 512;
        _createdUnix = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        _lastKvPos = session.CurrentKvPos;

        _apiKeySha256 = string.IsNullOrEmpty(apiKey)
            ? null
            : SHA256.HashData(Encoding.UTF8.GetBytes(apiKey));

        (_corsAllowAny, _allowedCorsOrigins) = ParseCorsOrigins(allowedCorsOrigins);

        _bindIp = ResolveBindAddress(_host);
        DisplayHost = _bindIp.Equals(IPAddress.Any) ? "0.0.0.0" : _bindIp.ToString();
        _listener = new TcpListener(_bindIp, _requestedPort);
    }

    public void Start()
    {
        lock (_lifecycleLock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_started) return;

            if (!IPAddress.IsLoopback(_bindIp) && _apiKeySha256 == null)
            {
                Console.Error.WriteLine($"[serve] WARNING: Binding non-loopback host '{DisplayHost}' without --api-key / GLACIER_API_KEY.");
            }

            _listener.Start();
            BoundPort = ((IPEndPoint)_listener.LocalEndpoint).Port;
            _started = true;
        }
    }

    public async Task RunAsync(CancellationToken ct)
    {
        if (!TryAcquireInferenceLockRef())
        {
            Start();
            return;
        }

        try
        {
            Start();

            Console.Out.WriteLine($"Listening on http://{DisplayHost}:{BoundPort} (model={_modelId}, device={_deviceName})");
            Console.Out.Flush();

            using var reg = ct.Register(() =>
            {
                lock (_lifecycleLock)
                {
                    _started = false;
                    try
                    {
                        _listener.Stop();
                    }
                    catch (Exception ex) when (ex is ObjectDisposedException or SocketException)
                    {
                        // Listener may already be stopped during concurrent shutdown.
                        Debug.WriteLine($"Listener stop on cancellation ignored: {ex.Message}");
                    }
                }
            });

            while (!ct.IsCancellationRequested && Volatile.Read(ref _disposed) == 0)
            {
                TcpClient client;
                try
                {
                    client = await _listener.AcceptTcpClientAsync(ct).ConfigureAwait(false);
                }
                catch (OperationCanceledException)
                {
                    break;
                }
                catch (ObjectDisposedException)
                {
                    break;
                }
                catch (SocketException) when (ct.IsCancellationRequested || Volatile.Read(ref _disposed) != 0 || !_started)
                {
                    break;
                }
                catch (InvalidOperationException) when (ct.IsCancellationRequested || Volatile.Read(ref _disposed) != 0 || !_started)
                {
                    break;
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine($"[serve] Accept error: {ex.Message}");
                    continue;
                }

                if (Volatile.Read(ref _disposed) != 0 || ct.IsCancellationRequested)
                {
                    client.Dispose();
                    break;
                }

                if (Interlocked.Increment(ref _activeConnectionCount) > MaxConcurrentConnectionsLimit)
                {
                    Interlocked.Decrement(ref _activeConnectionCount);
                    Task rejectTask = RejectSaturatedClientAsync(client, ct);
                    TrackClientTask(rejectTask);
                    continue;
                }

                if (!TryAcquireInferenceLockRef())
                {
                    Interlocked.Decrement(ref _activeConnectionCount);
                    client.Dispose();
                    break;
                }

                var clientTask = HandleClientSafeAsync(client, ct);
                TrackClientTask(clientTask);
            }
        }
        finally
        {
            if (!_activeClients.IsEmpty)
            {
                Task[] pending = [.. _activeClients.Keys];
                if (pending.Length > 0)
                {
                    try
                    {
                        await Task.WhenAll(pending).WaitAsync(ShutdownDrainTimeout, CancellationToken.None).ConfigureAwait(false);
                    }
                    catch (TimeoutException)
                    {
                        Console.Error.WriteLine($"[serve] Shutdown drain timed out after {ShutdownDrainTimeout.TotalSeconds:F0}s with {pending.Length} active client task(s).");
                    }
                }
            }

            ReleaseInferenceLockRef();
        }
    }

    private void TrackClientTask(Task clientTask)
    {
        _activeClients.TryAdd(clientTask, 0);
        _ = clientTask.ContinueWith(
            static (t, state) => ((ConcurrentDictionary<Task, byte>)state!).TryRemove(t, out _),
            _activeClients,
            CancellationToken.None,
            TaskContinuationOptions.ExecuteSynchronously,
            TaskScheduler.Default);
    }

    private async Task RejectSaturatedClientAsync(TcpClient client, CancellationToken ct)
    {
        using (client)
        {
            try
            {
                client.NoDelay = true;
                using NetworkStream stream = client.GetStream();
                var respState = new ResponseState();
                await SendErrorAsync(
                    stream,
                    req: null,
                    503,
                    "Service Unavailable",
                    "Too many concurrent connections. Retry later.",
                    "server_error",
                    "server_busy",
                    keepAlive: false,
                    respState,
                    ct).ConfigureAwait(false);
                await GracefullyCloseAfterEarlyResponseAsync(client, stream, ct).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is IOException or SocketException or ObjectDisposedException or OperationCanceledException)
            {
                Debug.WriteLine($"RejectSaturatedClientAsync ignored: {ex.Message}");
            }
        }
    }

    private static async Task GracefullyCloseAfterEarlyResponseAsync(TcpClient client, NetworkStream stream, CancellationToken ct)
    {
        try
        {
            client.Client.Shutdown(SocketShutdown.Send);
        }
        catch (Exception ex) when (ex is SocketException or ObjectDisposedException)
        {
            return;
        }

        // Briefly drain unread client request bytes / wait for peer FIN so Winsock does not emit TCP RST
        // (10054 / HttpRequestException) while the client is still sending headers or reading our response.
        byte[] drainBuf = ArrayPool<byte>.Shared.Rent(16 * 1024);
        try
        {
            using var drainCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            drainCts.CancelAfter(250);
            int totalDrained = 0;
            const int maxDrainBytes = MaxBodyBytes;
            while (totalDrained < maxDrainBytes)
            {
                int read = await stream.ReadAsync(drainBuf.AsMemory(), drainCts.Token).ConfigureAwait(false);
                if (read == 0)
                    break;
                totalDrained += read;
            }
        }
        catch (Exception ex) when (ex is OperationCanceledException or IOException or SocketException or ObjectDisposedException)
        {
            Debug.WriteLine($"GracefullyCloseAfterEarlyResponseAsync drain ended: {ex.Message}");
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(drainBuf);
        }
    }

    private async Task HandleClientSafeAsync(TcpClient client, CancellationToken ct)
    {
        try
        {
            using (client)
            {
                try
                {
                    client.NoDelay = true;
                    using NetworkStream stream = client.GetStream();
                    using var reader = new BufferedHttpReader(stream, HeaderReadTimeout, IdleReadTimeout);

                    while (!ct.IsCancellationRequested && Volatile.Read(ref _disposed) == 0)
                    {
                        var respState = new ResponseState();
                        HttpRequest? req;
                        try
                        {
                            req = await ReadHttpRequestAsync(reader, stream, ct).ConfigureAwait(false);
                        }
                        catch (HttpRequestParseException ex)
                        {
                            Console.Error.WriteLine($"[serve] Malformed HTTP request ({ex.StatusCode}): {ex.Message}");
                            try
                            {
                                await SendErrorAsync(stream, req: null, ex.StatusCode, ex.ReasonPhrase, ex.Message, "invalid_request_error", ex.Code, keepAlive: false, respState, ct).ConfigureAwait(false);
                                await GracefullyCloseAfterEarlyResponseAsync(client, stream, ct).ConfigureAwait(false);
                            }
                            catch (Exception sendEx) when (sendEx is IOException or ObjectDisposedException or OperationCanceledException)
                            {
                                Debug.WriteLine($"SendErrorAsync(HttpRequestParseException) ignored: {sendEx.Message}");
                            }
                            break;
                        }
                        catch (FormatException ex)
                        {
                            Console.Error.WriteLine($"[serve] Malformed HTTP request: {ex.Message}");
                            try
                            {
                                await SendErrorAsync(stream, req: null, 400, "Bad Request", ex.Message, "invalid_request_error", "invalid_request_framing", keepAlive: false, respState, ct).ConfigureAwait(false);
                                await GracefullyCloseAfterEarlyResponseAsync(client, stream, ct).ConfigureAwait(false);
                            }
                            catch (Exception sendEx) when (sendEx is IOException or ObjectDisposedException or OperationCanceledException)
                            {
                                Debug.WriteLine($"SendErrorAsync(FormatException) ignored: {sendEx.Message}");
                            }
                            break;
                        }

                        if (req == null)
                            break;

                        bool keepAlive = ShouldKeepAlive(req);
                        bool closeAfter = !keepAlive;

                        try
                        {
                            bool handledKeepAlive = await DispatchRequestAsync(req, stream, keepAlive, respState, ct).ConfigureAwait(false);
                            if (!handledKeepAlive)
                                closeAfter = true;
                        }
                        catch (OperationCanceledException) when (ct.IsCancellationRequested)
                        {
                            break;
                        }
                        catch (IOException)
                        {
                            break;
                        }
                        catch (Exception ex)
                        {
                            Console.Error.WriteLine($"[serve] Unhandled error for {req.Method} {req.Path}: {ex.Message}");
                            if (!respState.HeadersSent)
                            {
                                try
                                {
                                    await SendErrorAsync(stream, req, 500, "Internal Server Error", ex.Message, "server_error", null, keepAlive: false, respState, ct).ConfigureAwait(false);
                                }
                                catch (Exception sendEx) when (sendEx is IOException or ObjectDisposedException or OperationCanceledException)
                                {
                                    Debug.WriteLine($"SendErrorAsync(500) ignored: {sendEx.Message}");
                                }
                            }
                            closeAfter = true;
                        }

                        if (closeAfter)
                            break;
                    }
                }
                catch (OperationCanceledException)
                {
                    // Connection cancelled during shutdown.
                }
                catch (IOException)
                {
                    // Client disconnected cleanly or reset socket.
                }
                catch (FormatException ex)
                {
                    Console.Error.WriteLine($"[serve] Malformed HTTP request: {ex.Message}");
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine($"[serve] Client connection error: {ex.Message}");
                }
            }
        }
        finally
        {
            Interlocked.Decrement(ref _activeConnectionCount);
            ReleaseInferenceLockRef();
        }
    }

    private async Task<bool> DispatchRequestAsync(
        HttpRequest req,
        NetworkStream stream,
        bool keepAlive,
        ResponseState respState,
        CancellationToken ct)
    {
        if (req.Method.Equals("OPTIONS", StringComparison.OrdinalIgnoreCase))
        {
            await SendEmptyAsync(stream, req, 204, "No Content", keepAlive, respState, ct).ConfigureAwait(false);
            return keepAlive;
        }

        if (req.Path.Equals("/health", StringComparison.Ordinal))
        {
            if (!req.Method.Equals("GET", StringComparison.OrdinalIgnoreCase))
            {
                await SendErrorAsync(stream, req, 405, "Method Not Allowed", "GET required for /health.", "invalid_request_error", "method_not_allowed", keepAlive, respState, ct).ConfigureAwait(false);
                return keepAlive;
            }

            var payload = new HealthResponse
            {
                Status = "ok",
                Model = _modelId,
                Device = _deviceName,
                KvPos = Volatile.Read(ref _lastKvPos),
                MaxCtx = _session.MaxContextLength
            };
            await SendJsonAsync(stream, req, 200, "OK", payload, OpenAiJsonContext.Default.HealthResponse, keepAlive, extraHeaders: null, respState, ct).ConfigureAwait(false);
            return keepAlive;
        }

        if (_apiKeySha256 != null && !IsAuthorized(req))
        {
            await SendErrorAsync(stream, req, 401, "Unauthorized", "Invalid or missing API key.", "authentication_error", "invalid_api_key", keepAlive: false, respState, ct).ConfigureAwait(false);
            return false;
        }

        if (req.Path.Equals("/v1/models", StringComparison.Ordinal))
        {
            if (!req.Method.Equals("GET", StringComparison.OrdinalIgnoreCase))
            {
                await SendErrorAsync(stream, req, 405, "Method Not Allowed", "GET required for /v1/models.", "invalid_request_error", "method_not_allowed", keepAlive, respState, ct).ConfigureAwait(false);
                return keepAlive;
            }

            var payload = new ModelListResponse
            {
                Object = "list",
                Data =
                [
                    new ModelInfo
                    {
                        Id = _modelId,
                        Object = "model",
                        Created = _createdUnix,
                        OwnedBy = "glacier"
                    }
                ]
            };
            await SendJsonAsync(stream, req, 200, "OK", payload, OpenAiJsonContext.Default.ModelListResponse, keepAlive, extraHeaders: null, respState, ct).ConfigureAwait(false);
            return keepAlive;
        }

        if (req.Path.Equals("/v1/chat/completions", StringComparison.Ordinal))
        {
            if (!req.Method.Equals("POST", StringComparison.OrdinalIgnoreCase))
            {
                await SendErrorAsync(stream, req, 405, "Method Not Allowed", "POST required for /v1/chat/completions.", "invalid_request_error", "method_not_allowed", keepAlive, respState, ct).ConfigureAwait(false);
                return keepAlive;
            }

            return await HandleChatCompletionsAsync(req, stream, keepAlive, respState, ct).ConfigureAwait(false);
        }

        await SendErrorAsync(stream, req, 404, "Not Found", $"Unknown endpoint '{req.Path}'.", "invalid_request_error", "not_found", keepAlive, respState, ct).ConfigureAwait(false);
        return keepAlive;
    }

    private bool IsAuthorized(HttpRequest req)
    {
        if (_apiKeySha256 == null)
            return true;

        string? token = null;
        if (req.Headers.TryGetValue("Authorization", out string? authHeader) &&
            authHeader.StartsWith("Bearer ", StringComparison.OrdinalIgnoreCase))
        {
            token = authHeader.AsSpan(7).Trim().ToString();
        }
        else if (req.Headers.TryGetValue("X-API-Key", out string? apiKeyHeader))
        {
            token = apiKeyHeader.Trim();
        }

        if (string.IsNullOrEmpty(token))
            return false;

        int maxBytes = Encoding.UTF8.GetMaxByteCount(token.Length);
        byte[]? rented = maxBytes <= 512 ? null : ArrayPool<byte>.Shared.Rent(maxBytes);
        try
        {
            Span<byte> utf8 = rented != null ? rented.AsSpan(0, maxBytes) : stackalloc byte[512];
            int len = Encoding.UTF8.GetBytes(token, utf8);
            Span<byte> candidateHash = stackalloc byte[SHA256.HashSizeInBytes];
            SHA256.HashData(utf8.Slice(0, len), candidateHash);
            return CryptographicOperations.FixedTimeEquals(_apiKeySha256, candidateHash);
        }
        finally
        {
            if (rented != null)
                ArrayPool<byte>.Shared.Return(rented);
        }
    }

    private async Task<bool> HandleChatCompletionsAsync(
        HttpRequest req,
        NetworkStream stream,
        bool keepAlive,
        ResponseState respState,
        CancellationToken ct)
    {
        ChatCompletionRequest? dto;
        try
        {
            dto = JsonSerializer.Deserialize(req.Body, OpenAiJsonContext.Default.ChatCompletionRequest);
        }
        catch (JsonException ex)
        {
            await SendErrorAsync(stream, req, 400, "Bad Request", $"Invalid JSON payload: {ex.Message}", "invalid_request_error", "invalid_json", keepAlive, respState, ct).ConfigureAwait(false);
            return keepAlive;
        }

        if (dto == null || dto.Messages == null || dto.Messages.Count == 0)
        {
            await SendErrorAsync(stream, req, 400, "Bad Request", "Field 'messages' must be a non-empty array.", "invalid_request_error", "invalid_messages", keepAlive, respState, ct).ConfigureAwait(false);
            return keepAlive;
        }

        if (dto.MaxTokens.HasValue && dto.MaxTokens.Value <= 0)
        {
            await SendErrorAsync(stream, req, 400, "Bad Request", "Field 'max_tokens' must be > 0.", "invalid_request_error", "invalid_parameter", keepAlive, respState, ct).ConfigureAwait(false);
            return keepAlive;
        }

        if (dto.Temperature.HasValue && (!float.IsFinite(dto.Temperature.Value) || dto.Temperature.Value < 0.0f))
        {
            await SendErrorAsync(stream, req, 400, "Bad Request", "Field 'temperature' must be finite and >= 0.", "invalid_request_error", "invalid_parameter", keepAlive, respState, ct).ConfigureAwait(false);
            return keepAlive;
        }

        if (dto.TopP.HasValue && (!float.IsFinite(dto.TopP.Value) || dto.TopP.Value <= 0.0f || dto.TopP.Value > 1.0f))
        {
            await SendErrorAsync(stream, req, 400, "Bad Request", "Field 'top_p' must be in (0, 1].", "invalid_request_error", "invalid_parameter", keepAlive, respState, ct).ConfigureAwait(false);
            return keepAlive;
        }

        if (dto.TopK.HasValue && dto.TopK.Value < 0)
        {
            await SendErrorAsync(stream, req, 400, "Bad Request", "Field 'top_k' must be >= 0.", "invalid_request_error", "invalid_parameter", keepAlive, respState, ct).ConfigureAwait(false);
            return keepAlive;
        }

        if (dto.RepetitionPenalty.HasValue && (!float.IsFinite(dto.RepetitionPenalty.Value) || dto.RepetitionPenalty.Value <= 0.0f))
        {
            await SendErrorAsync(stream, req, 400, "Bad Request", "Field 'repetition_penalty' must be > 0.", "invalid_request_error", "invalid_parameter", keepAlive, respState, ct).ConfigureAwait(false);
            return keepAlive;
        }

        if (!TryParseStopStrings(dto.Stop, out List<string>? stopStrings, out string? stopError))
        {
            await SendErrorAsync(stream, req, 400, "Bad Request", stopError!, "invalid_request_error", "invalid_parameter", keepAlive, respState, ct).ConfigureAwait(false);
            return keepAlive;
        }

        var messages = new List<ChatMessage>(dto.Messages.Count);
        for (int i = 0; i < dto.Messages.Count; i++)
        {
            ChatMessageDto m = dto.Messages[i];
            if (m == null || string.IsNullOrWhiteSpace(m.Role))
            {
                await SendErrorAsync(stream, req, 400, "Bad Request", $"Message at index {i} is missing 'role'.", "invalid_request_error", "invalid_messages", keepAlive, respState, ct).ConfigureAwait(false);
                return keepAlive;
            }
            if (m.Content == null)
            {
                await SendErrorAsync(stream, req, 400, "Bad Request", $"Message at index {i} is missing required field 'content'.", "invalid_request_error", "invalid_messages", keepAlive, respState, ct).ConfigureAwait(false);
                return keepAlive;
            }
            messages.Add(new ChatMessage(m.Role.Trim(), m.Content));
        }

        var genOpts = new ChatGenerationOptions
        {
            MaxTokens = dto.MaxTokens ?? _defaultMaxTokens,
            Temperature = dto.Temperature ?? 0.0f,
            TopP = dto.TopP ?? 0.95f,
            TopK = dto.TopK ?? 40,
            RepetitionPenalty = dto.RepetitionPenalty ?? 1.05f,
            Seed = dto.Seed ?? 42,
            StopStrings = stopStrings
        };

        string completionId = $"chatcmpl-{Guid.NewGuid():N}"[..32];
        long created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        string responseModel = string.IsNullOrWhiteSpace(dto.Model) ? _modelId : dto.Model!;
        bool streaming = dto.Stream == true;

        bool acquired = false;
        int queued = Interlocked.Increment(ref _queuedInferenceWaiters);
        try
        {
            if (queued > MaxQueuedInferenceWaitersLimit)
            {
                await SendErrorAsync(stream, req, 503, "Service Unavailable", "Server inference queue is full. Retry later.", "server_error", "server_busy", keepAlive: false, respState, ct).ConfigureAwait(false);
                return false;
            }

            acquired = await _inferenceLock.WaitAsync(InferenceQueueWaitTimeout, ct).ConfigureAwait(false);
        }
        finally
        {
            Interlocked.Decrement(ref _queuedInferenceWaiters);
        }

        if (!acquired)
        {
            await SendErrorAsync(stream, req, 503, "Service Unavailable", "Timed out waiting for inference slot. Retry later.", "server_error", "server_busy", keepAlive: false, respState, ct).ConfigureAwait(false);
            return false;
        }

        try
        {
            ct.ThrowIfCancellationRequested();

            // Bound any already-started in-flight turn by ShutdownDrainTimeout if shutdown begins mid-generation.
            using var drainCts = new CancellationTokenSource();
            using var shutdownReg = ct.Register(static state =>
            {
                try { ((CancellationTokenSource)state!).CancelAfter(ShutdownDrainTimeout); }
                catch (ObjectDisposedException) { }
            }, drainCts);
            CancellationToken drainCt = drainCts.Token;

            if (!streaming)
            {
                ChatTurnResult result;
                try
                {
                    result = await Task.Run(() => _session.CompleteMessages(messages, genOpts), ct).ConfigureAwait(false);
                }
                catch (InvalidOperationException ex)
                {
                    await SendErrorAsync(stream, req, 400, "Bad Request", ex.Message, "invalid_request_error", "context_length_exceeded", keepAlive, respState, drainCt).ConfigureAwait(false);
                    return keepAlive;
                }

                Volatile.Write(ref _lastKvPos, result.Stats.CurrentKvPos);
                LogTurnTelemetry("json", result.Stats);

                var resp = new ChatCompletionResponse
                {
                    Id = completionId,
                    Object = "chat.completion",
                    Created = created,
                    Model = responseModel,
                    Choices =
                    [
                        new ChatChoiceDto
                        {
                            Index = 0,
                            Message = new ChatMessageDto { Role = "assistant", Content = result.Text },
                            FinishReason = result.Stats.FinishReason
                        }
                    ],
                    Usage = BuildUsageDto(result.Stats)
                };

                string[] extraHeaders =
                [
                    $"X-Glacier-Cached-Tokens: {result.Stats.ReusedKvTokens}",
                    $"X-Glacier-New-Prompt-Tokens: {result.Stats.PromptTokensEvaluated}",
                    $"X-Glacier-Kv-Pos: {result.Stats.CurrentKvPos}",
                    $"X-Glacier-Prefill-Ms: {result.Stats.PrefillMs.ToString("F2", CultureInfo.InvariantCulture)}",
                    $"X-Glacier-Decode-Tps: {result.Stats.DecodeTokensPerSec.ToString("F2", CultureInfo.InvariantCulture)}"
                ];

                bool respondKeepAlive = keepAlive && !ct.IsCancellationRequested && Volatile.Read(ref _disposed) == 0;
                await SendJsonAsync(stream, req, 200, "OK", resp, OpenAiJsonContext.Default.ChatCompletionResponse, respondKeepAlive, extraHeaders, respState, drainCt).ConfigureAwait(false);
                return respondKeepAlive;
            }
            else
            {
                bool includeUsage = dto.StreamOptions?.IncludeUsage == true;
                bool streamOk = true;
                var sseScratch = new ArrayBufferWriter<byte>(512);

                ChatTurnResult result;
                try
                {
                    result = await Task.Run(() => _session.CompleteMessages(
                        messages,
                        genOpts,
                        onTokenText: tok =>
                        {
                            if (!streamOk || string.IsNullOrEmpty(tok))
                                return;

                            var tokChunk = new ChatCompletionChunk
                            {
                                Id = completionId,
                                Object = "chat.completion.chunk",
                                Created = created,
                                Model = responseModel,
                                Choices =
                                [
                                    new ChatChunkChoiceDto
                                    {
                                        Index = 0,
                                        Delta = new ChatDeltaDto { Content = tok },
                                        FinishReason = null
                                    }
                                ]
                            };
                            try
                            {
                                WriteSseEventChunkSync(stream, tokChunk, sseScratch);
                            }
                            catch (IOException)
                            {
                                streamOk = false;
                            }
                        },
                        onPrefillSucceeded: () =>
                        {
                            try
                            {
                                WriteSseHeadersSync(stream, req, keepAlive, respState);

                                var roleChunk = new ChatCompletionChunk
                                {
                                    Id = completionId,
                                    Object = "chat.completion.chunk",
                                    Created = created,
                                    Model = responseModel,
                                    Choices =
                                    [
                                        new ChatChunkChoiceDto
                                        {
                                            Index = 0,
                                            Delta = new ChatDeltaDto { Role = "assistant", Content = string.Empty },
                                            FinishReason = null
                                        }
                                    ]
                                };
                                WriteSseEventChunkSync(stream, roleChunk, sseScratch);
                            }
                            catch (IOException)
                            {
                                streamOk = false;
                            }
                        },
                        shouldContinue: () => streamOk && !ct.IsCancellationRequested), ct).ConfigureAwait(false);
                }
                catch (InvalidOperationException ex) when (!respState.HeadersSent)
                {
                    await SendErrorAsync(stream, req, 400, "Bad Request", ex.Message, "invalid_request_error", "context_length_exceeded", keepAlive, respState, drainCt).ConfigureAwait(false);
                    return keepAlive;
                }

                Volatile.Write(ref _lastKvPos, result.Stats.CurrentKvPos);
                LogTurnTelemetry("sse", result.Stats);

                if (streamOk)
                {
                    var endChunk = new ChatCompletionChunk
                    {
                        Id = completionId,
                        Object = "chat.completion.chunk",
                        Created = created,
                        Model = responseModel,
                        Choices =
                        [
                            new ChatChunkChoiceDto
                            {
                                Index = 0,
                                Delta = new ChatDeltaDto(),
                                FinishReason = result.Stats.FinishReason
                            }
                        ],
                        Usage = includeUsage ? BuildUsageDto(result.Stats) : null
                    };

                    await WriteSseEventChunkAsync(stream, endChunk, sseScratch, drainCt).ConfigureAwait(false);
                    await WriteChunkedFrameAsync(stream, SseDoneBytes, sseScratch, drainCt).ConfigureAwait(false);
                    await stream.WriteAsync(ChunkEndBytes, drainCt).ConfigureAwait(false);
                    await stream.FlushAsync(drainCt).ConfigureAwait(false);
                }

                return streamOk && keepAlive && !ct.IsCancellationRequested && Volatile.Read(ref _disposed) == 0;
            }
        }
        finally
        {
            _inferenceLock.Release();
        }
    }

    private static ChatUsageDto BuildUsageDto(ChatTurnStats stats) => new()
    {
        PromptTokens = stats.TotalPromptTokens,
        CompletionTokens = stats.GeneratedTokens,
        TotalTokens = stats.TotalPromptTokens + stats.GeneratedTokens,
        PromptTokensDetails = new PromptTokensDetailsDto
        {
            CachedTokens = stats.ReusedKvTokens
        }
    };

    private static void LogTurnTelemetry(string mode, ChatTurnStats s)
    {
        Console.Error.WriteLine(
            $"[serve] POST /v1/chat/completions ({mode}) | kv_pos={s.CurrentKvPos} | prompt={s.TotalPromptTokens} " +
            $"(cached={s.ReusedKvTokens}, eval={s.PromptTokensEvaluated}) | prefill={s.PrefillMs:F1}ms | " +
            $"gen={s.GeneratedTokens} ({s.DecodeTokensPerSec:F1} tok/s) | finish={s.FinishReason}");
    }

    private static bool TryParseStopStrings(JsonElement? stopElem, out List<string>? stops, out string? error)
    {
        stops = null;
        error = null;
        if (!stopElem.HasValue || stopElem.Value.ValueKind is JsonValueKind.Null or JsonValueKind.Undefined)
            return true;

        JsonElement elem = stopElem.Value;
        if (elem.ValueKind == JsonValueKind.String)
        {
            string? s = elem.GetString();
            if (!string.IsNullOrEmpty(s))
                stops = [s];
            return true;
        }

        if (elem.ValueKind == JsonValueKind.Array)
        {
            var list = new List<string>();
            foreach (JsonElement item in elem.EnumerateArray())
            {
                if (item.ValueKind != JsonValueKind.String)
                {
                    error = "Field 'stop' array entries must be strings.";
                    return false;
                }
                string? s = item.GetString();
                if (!string.IsNullOrEmpty(s))
                    list.Add(s);
            }
            if (list.Count > 0)
                stops = list;
            return true;
        }

        error = "Field 'stop' must be a string or array of strings.";
        return false;
    }

    private static (bool AllowAny, HashSet<string>? Origins) ParseCorsOrigins(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw))
            return (false, null);

        string trimmed = raw.Trim();
        if (trimmed == "*")
            return (true, null);

        var set = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string part in trimmed.Split([',', ';'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (part == "*")
                return (true, null);
            set.Add(part);
        }
        return set.Count > 0 ? (false, set) : (false, null);
    }

    private void AppendCorsHeaders(StringBuilder sb, HttpRequest? req)
    {
        if (_corsAllowAny)
        {
            sb.Append("Access-Control-Allow-Origin: *\r\n");
            sb.Append("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n");
            sb.Append("Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key\r\n");
            return;
        }

        if (_allowedCorsOrigins != null)
        {
            sb.Append("Vary: Origin\r\n");
            if (req != null &&
                req.Headers.TryGetValue("Origin", out string? origin) &&
                _allowedCorsOrigins.Contains(origin))
            {
                sb.Append("Access-Control-Allow-Origin: ").Append(origin).Append("\r\n");
                sb.Append("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n");
                sb.Append("Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key\r\n");
            }
        }
    }

    private void WriteSseHeadersSync(NetworkStream stream, HttpRequest req, bool keepAlive, ResponseState respState)
    {
        var sb = new StringBuilder(256);
        sb.Append("HTTP/1.1 200 OK\r\n");
        sb.Append("Content-Type: text/event-stream; charset=utf-8\r\n");
        sb.Append("Cache-Control: no-cache\r\n");
        sb.Append("Transfer-Encoding: chunked\r\n");
        sb.Append("Connection: ").Append(keepAlive ? "keep-alive" : "close").Append("\r\n");
        AppendCorsHeaders(sb, req);
        sb.Append("\r\n");

        byte[] bytes = Encoding.ASCII.GetBytes(sb.ToString());
        respState.HeadersSent = true;
        stream.Write(bytes);
        stream.Flush();
    }

    private static async Task WriteSseEventChunkAsync(
        NetworkStream stream,
        ChatCompletionChunk chunk,
        ArrayBufferWriter<byte> scratch,
        CancellationToken ct)
    {
        ReadOnlyMemory<byte> frame = BuildSseFrame(chunk, scratch);
        await WriteChunkedFrameAsync(stream, frame, scratch, ct).ConfigureAwait(false);
        await stream.FlushAsync(ct).ConfigureAwait(false);
    }

    private static void WriteSseEventChunkSync(NetworkStream stream, ChatCompletionChunk chunk, ArrayBufferWriter<byte> scratch)
    {
        ReadOnlySpan<byte> frame = BuildSseFrame(chunk, scratch).Span;
        Span<byte> prefix = stackalloc byte[32];
        if (!Utf8Formatter.TryFormat(frame.Length, prefix, out int hexLen, new StandardFormat('x')))
            throw new InvalidOperationException("Failed to format chunk length.");
        prefix[hexLen++] = (byte)'\r';
        prefix[hexLen++] = (byte)'\n';

        stream.Write(prefix.Slice(0, hexLen));
        stream.Write(frame);
        stream.Write(CrlfBytes);
        stream.Flush();
    }

    private static ReadOnlyMemory<byte> BuildSseFrame(ChatCompletionChunk chunk, ArrayBufferWriter<byte> scratch)
    {
        scratch.Clear();
        scratch.Write(SsePrefixBytes);
        using (var writer = new Utf8JsonWriter(scratch))
        {
            JsonSerializer.Serialize(writer, chunk, OpenAiJsonContext.Default.ChatCompletionChunk);
        }
        scratch.Write(SseSuffixBytes);
        return scratch.WrittenMemory;
    }

    private static async Task WriteChunkedFrameAsync(
        NetworkStream stream,
        ReadOnlyMemory<byte> payload,
        ArrayBufferWriter<byte> scratch,
        CancellationToken ct)
    {
        byte[] prefixBuf = ArrayPool<byte>.Shared.Rent(32);
        try
        {
            if (!Utf8Formatter.TryFormat(payload.Length, prefixBuf, out int hexLen, new StandardFormat('x')))
                throw new InvalidOperationException("Failed to format chunk length.");
            prefixBuf[hexLen++] = (byte)'\r';
            prefixBuf[hexLen++] = (byte)'\n';

            _ = scratch;
            await stream.WriteAsync(prefixBuf.AsMemory(0, hexLen), ct).ConfigureAwait(false);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(prefixBuf);
        }

        await stream.WriteAsync(payload, ct).ConfigureAwait(false);
        await stream.WriteAsync(CrlfBytes, ct).ConfigureAwait(false);
    }

    private async Task SendJsonAsync<T>(
        NetworkStream stream,
        HttpRequest? req,
        int statusCode,
        string reasonPhrase,
        T payload,
        JsonTypeInfo<T> typeInfo,
        bool keepAlive,
        string[]? extraHeaders,
        ResponseState respState,
        CancellationToken ct)
    {
        var bodyWriter = new ArrayBufferWriter<byte>(512);
        using (var jsonWriter = new Utf8JsonWriter(bodyWriter))
        {
            JsonSerializer.Serialize(jsonWriter, payload, typeInfo);
        }
        ReadOnlyMemory<byte> body = bodyWriter.WrittenMemory;

        var sb = new StringBuilder(256);
        sb.Append("HTTP/1.1 ").Append(statusCode).Append(' ').Append(reasonPhrase).Append("\r\n");
        sb.Append("Content-Type: application/json; charset=utf-8\r\n");
        sb.Append("Content-Length: ").Append(body.Length).Append("\r\n");
        sb.Append("Connection: ").Append(keepAlive ? "keep-alive" : "close").Append("\r\n");
        AppendCorsHeaders(sb, req);
        if (extraHeaders != null)
        {
            for (int i = 0; i < extraHeaders.Length; i++)
                sb.Append(extraHeaders[i]).Append("\r\n");
        }
        sb.Append("\r\n");

        byte[] headerBytes = Encoding.ASCII.GetBytes(sb.ToString());
        respState.HeadersSent = true;
        await stream.WriteAsync(headerBytes, ct).ConfigureAwait(false);
        await stream.WriteAsync(body, ct).ConfigureAwait(false);
        await stream.FlushAsync(ct).ConfigureAwait(false);
    }

    private async Task SendEmptyAsync(
        NetworkStream stream,
        HttpRequest? req,
        int statusCode,
        string reasonPhrase,
        bool keepAlive,
        ResponseState respState,
        CancellationToken ct)
    {
        var sb = new StringBuilder(256);
        sb.Append("HTTP/1.1 ").Append(statusCode).Append(' ').Append(reasonPhrase).Append("\r\n");
        sb.Append("Content-Length: 0\r\n");
        sb.Append("Connection: ").Append(keepAlive ? "keep-alive" : "close").Append("\r\n");
        AppendCorsHeaders(sb, req);
        sb.Append("\r\n");

        respState.HeadersSent = true;
        await stream.WriteAsync(Encoding.ASCII.GetBytes(sb.ToString()), ct).ConfigureAwait(false);
        await stream.FlushAsync(ct).ConfigureAwait(false);
    }

    private Task SendErrorAsync(
        NetworkStream stream,
        HttpRequest? req,
        int statusCode,
        string reasonPhrase,
        string message,
        string type,
        string? code,
        bool keepAlive,
        ResponseState respState,
        CancellationToken ct)
    {
        var err = new OpenAiErrorResponse
        {
            Error = new OpenAiErrorBody
            {
                Message = message,
                Type = type,
                Code = code
            }
        };
        return SendJsonAsync(stream, req, statusCode, reasonPhrase, err, OpenAiJsonContext.Default.OpenAiErrorResponse, keepAlive, extraHeaders: null, respState, ct);
    }

    private static bool ShouldKeepAlive(HttpRequest req)
    {
        if (req.Headers.TryGetValue("Connection", out string? conn))
        {
            if (conn.Contains("close", StringComparison.OrdinalIgnoreCase))
                return false;
            if (conn.Contains("keep-alive", StringComparison.OrdinalIgnoreCase))
                return true;
        }
        return !req.HttpVersion.Equals("HTTP/1.0", StringComparison.OrdinalIgnoreCase);
    }

    private static async Task<HttpRequest?> ReadHttpRequestAsync(
        BufferedHttpReader reader,
        NetworkStream stream,
        CancellationToken ct)
    {
        ReadOnlyMemory<byte>? headerBlockOpt = await reader.ReadHeadersAsync(MaxHeaderBytes, ct).ConfigureAwait(false);
        if (!headerBlockOpt.HasValue)
            return null;

        ReadOnlySpan<byte> headerSpan = headerBlockOpt.Value.Span;
        int firstCrLf = headerSpan.IndexOf("\r\n"u8);
        ReadOnlySpan<byte> reqLineSpan = firstCrLf >= 0 ? headerSpan.Slice(0, firstCrLf) : headerSpan;
        if (reqLineSpan.IsEmpty)
            throw new HttpRequestParseException(400, "Bad Request", "Empty HTTP request line.", "invalid_request_framing");

        string reqLine = Encoding.ASCII.GetString(reqLineSpan);
        string[] reqParts = reqLine.Split(' ', StringSplitOptions.None);
        if (reqParts.Length != 3 ||
            !IsValidHttpToken(reqParts[0]) ||
            string.IsNullOrEmpty(reqParts[1]) ||
            !IsValidRequestTarget(reqParts[1]) ||
            (reqParts[2] != "HTTP/1.1" && reqParts[2] != "HTTP/1.0"))
        {
            throw new HttpRequestParseException(400, "Bad Request", $"Malformed HTTP request line: '{reqLine}'", "invalid_request_framing");
        }

        string method = reqParts[0];
        string rawTarget = reqParts[1];
        string version = reqParts[2];

        int qIdx = rawTarget.IndexOf('?');
        string path = qIdx >= 0 ? rawTarget[..qIdx] : rawTarget;

        var headers = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        if (firstCrLf >= 0)
        {
            ReadOnlySpan<byte> rest = headerSpan.Slice(firstCrLf + 2);
            int headerCount = 0;
            while (!rest.IsEmpty)
            {
                int lineEnd = rest.IndexOf("\r\n"u8);
                ReadOnlySpan<byte> lineSpan = lineEnd >= 0 ? rest.Slice(0, lineEnd) : rest;
                rest = lineEnd >= 0 ? rest.Slice(lineEnd + 2) : ReadOnlySpan<byte>.Empty;

                if (lineSpan.IsEmpty)
                    continue;

                if (++headerCount > MaxHeaderCount)
                    throw new HttpRequestParseException(431, "Request Header Fields Too Large", $"HTTP header count exceeds {MaxHeaderCount}.", "request_header_fields_too_large");

                int colon = lineSpan.IndexOf((byte)':');
                if (colon <= 0)
                    throw new HttpRequestParseException(400, "Bad Request", "Malformed HTTP header line.", "invalid_request_framing");

                ReadOnlySpan<byte> nameSpan = lineSpan.Slice(0, colon);
                if (!IsValidHttpToken(nameSpan))
                    throw new HttpRequestParseException(400, "Bad Request", "Invalid HTTP header name.", "invalid_request_framing");

                string name = Encoding.ASCII.GetString(nameSpan);
                string val = Encoding.ASCII.GetString(lineSpan.Slice(colon + 1)).Trim();
                if (name.Equals("Content-Length", StringComparison.OrdinalIgnoreCase) && headers.ContainsKey(name))
                    throw new HttpRequestParseException(400, "Bad Request", "Duplicate Content-Length header is not allowed.", "invalid_request_framing");

                if (headers.TryGetValue(name, out string? existing))
                    headers[name] = $"{existing}, {val}";
                else
                    headers[name] = val;
            }
        }

        bool hasTe = headers.TryGetValue("Transfer-Encoding", out string? te);
        bool hasCl = headers.TryGetValue("Content-Length", out string? clStr);
        if (hasTe && hasCl)
            throw new HttpRequestParseException(400, "Bad Request", "Conflicting Transfer-Encoding and Content-Length headers are not allowed.", "invalid_request_framing");

        bool isChunked = false;
        if (hasTe)
        {
            if (!string.Equals(te!.Trim(), "chunked", StringComparison.OrdinalIgnoreCase))
                throw new HttpRequestParseException(501, "Not Implemented", $"Unsupported Transfer-Encoding '{te}'.", "unsupported_transfer_encoding");
            isChunked = true;
        }

        long contentLen = 0;
        if (!isChunked && hasCl)
        {
            string clTrimmed = clStr!.Trim();
            if (!IsAsciiDigitsOnly(clTrimmed) ||
                !long.TryParse(clTrimmed, NumberStyles.None, CultureInfo.InvariantCulture, out contentLen) ||
                contentLen < 0)
            {
                throw new HttpRequestParseException(400, "Bad Request", $"Invalid Content-Length '{clStr}'.", "invalid_request_framing");
            }
            if (contentLen > MaxBodyBytes)
                throw new HttpRequestParseException(413, "Payload Too Large", $"Request Content-Length ({contentLen}) exceeds limit ({MaxBodyBytes}).", "payload_too_large");
        }

        if (headers.TryGetValue("Expect", out string? expect) &&
            expect.Contains("100-continue", StringComparison.OrdinalIgnoreCase))
        {
            await stream.WriteAsync(Continue100Bytes, ct).ConfigureAwait(false);
            await stream.FlushAsync(ct).ConfigureAwait(false);
        }

        byte[] body = [];
        if (isChunked)
        {
            body = await reader.ReadChunkedBodyAsync(MaxBodyBytes, ct).ConfigureAwait(false);
        }
        else if (contentLen > 0)
        {
            body = await reader.ReadExactBytesAsync((int)contentLen, ct).ConfigureAwait(false);
        }

        return new HttpRequest(method, path, version, headers, body);
    }

    private static bool IsValidHttpToken(ReadOnlySpan<char> s)
    {
        if (s.IsEmpty) return false;
        for (int i = 0; i < s.Length; i++)
        {
            char c = s[i];
            if (c <= 0x20 || c >= 0x7F || !IsTokenChar((byte)c))
                return false;
        }
        return true;
    }

    private static bool IsValidHttpToken(ReadOnlySpan<byte> s)
    {
        if (s.IsEmpty) return false;
        for (int i = 0; i < s.Length; i++)
        {
            if (!IsTokenChar(s[i]))
                return false;
        }
        return true;
    }

    private static bool IsTokenChar(byte b)
    {
        if ((b >= '0' && b <= '9') || (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z'))
            return true;
        return b is (byte)'!' or (byte)'#' or (byte)'$' or (byte)'%' or (byte)'&' or (byte)'\'' or
            (byte)'*' or (byte)'+' or (byte)'-' or (byte)'.' or (byte)'^' or (byte)'_' or
            (byte)'`' or (byte)'|' or (byte)'~';
    }

    private static bool IsValidRequestTarget(ReadOnlySpan<char> s)
    {
        for (int i = 0; i < s.Length; i++)
        {
            char c = s[i];
            if (c <= 0x20 || c >= 0x7F)
                return false;
        }
        return true;
    }

    private static IPAddress ResolveBindAddress(string host)
    {
        if (host is "0.0.0.0" or "*" or "+")
            return IPAddress.Any;
        if (host == "::")
            return IPAddress.IPv6Any;
        if (host.Equals("localhost", StringComparison.OrdinalIgnoreCase))
            return IPAddress.Loopback;
        if (IPAddress.TryParse(host, out IPAddress? parsed))
            return parsed;

        IPAddress[] addrs = Dns.GetHostAddresses(host);
        foreach (IPAddress a in addrs)
        {
            if (a.AddressFamily == AddressFamily.InterNetwork)
                return a;
        }
        if (addrs.Length > 0)
            return addrs[0];

        throw new ArgumentException($"Unable to resolve bind address '{host}'.", nameof(host));
    }

    private bool TryAcquireInferenceLockRef()
    {
        while (true)
        {
            int current = Volatile.Read(ref _inferenceLockRefCount);
            if (current == 0)
                return false;
            if (Interlocked.CompareExchange(ref _inferenceLockRefCount, current + 1, current) == current)
                return true;
        }
    }

    private void ReleaseInferenceLockRef()
    {
        if (Interlocked.Decrement(ref _inferenceLockRefCount) == 0)
            _inferenceLock.Dispose();
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        lock (_lifecycleLock)
        {
            _started = false;
            try
            {
                _listener.Stop();
            }
            catch (Exception ex) when (ex is ObjectDisposedException or SocketException)
            {
                Debug.WriteLine($"OpenAiServer.Dispose listener stop ignored: {ex.Message}");
            }
        }
        ReleaseInferenceLockRef();
    }

    private sealed class ResponseState
    {
        public bool HeadersSent;
    }

    private sealed class HttpRequestParseException(int statusCode, string reasonPhrase, string message, string code)
        : Exception(message)
    {
        public int StatusCode { get; } = statusCode;
        public string ReasonPhrase { get; } = reasonPhrase;
        public string Code { get; } = code;
    }

    private sealed record HttpRequest(
        string Method,
        string Path,
        string HttpVersion,
        Dictionary<string, string> Headers,
        byte[] Body);

    private static bool IsAsciiDigitsOnly(string s)
    {
        if (string.IsNullOrEmpty(s)) return false;
        for (int i = 0; i < s.Length; i++)
        {
            char c = s[i];
            if (c < '0' || c > '9') return false;
        }
        return true;
    }

    private sealed class BufferedHttpReader : IDisposable
    {
        private readonly NetworkStream _stream;
        private readonly TimeSpan _headerReadTimeout;
        private readonly TimeSpan _idleReadTimeout;
        private readonly byte[] _buf = ArrayPool<byte>.Shared.Rent(16 * 1024);
        private readonly ArrayBufferWriter<byte> _scratch = new(4096);
        private int _offset;
        private int _count;
        private bool _disposed;

        public BufferedHttpReader(NetworkStream stream, TimeSpan headerReadTimeout, TimeSpan idleReadTimeout)
        {
            _stream = stream;
            _headerReadTimeout = headerReadTimeout;
            _idleReadTimeout = idleReadTimeout;
        }

        private async Task<int> ReadIntoBufferAsync(CancellationToken deadlineToken)
        {
            _offset = 0;
            try
            {
                _count = await _stream.ReadAsync(_buf, deadlineToken).ConfigureAwait(false);
                return _count;
            }
            catch (OperationCanceledException) when (deadlineToken.IsCancellationRequested)
            {
                throw;
            }
        }

        public async Task<ReadOnlyMemory<byte>?> ReadHeadersAsync(int maxHeaderBytes, CancellationToken ct)
        {
            _scratch.Clear();

            using var totalCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            totalCts.CancelAfter(_headerReadTimeout);

            while (true)
            {
                if (_offset < _count)
                {
                    ReadOnlySpan<byte> avail = _buf.AsSpan(_offset, _count - _offset);
                    if (_scratch.WrittenCount == 0)
                    {
                        int directIdx = avail.IndexOf("\r\n\r\n"u8);
                        if (directIdx >= 0)
                        {
                            int totalLen = directIdx + 4;
                            if (totalLen > maxHeaderBytes)
                                throw new HttpRequestParseException(431, "Request Header Fields Too Large", $"HTTP headers exceed {maxHeaderBytes} bytes.", "request_header_fields_too_large");

                            _scratch.Write(avail.Slice(0, directIdx));
                            _offset += totalLen;
                            return _scratch.WrittenMemory;
                        }
                    }

                    int prevLen = _scratch.WrittenCount;
                    if (prevLen + avail.Length > maxHeaderBytes)
                    {
                        // Check whether terminator falls within maxHeaderBytes before rejecting.
                        int maxTake = maxHeaderBytes - prevLen;
                        if (maxTake > 0)
                            _scratch.Write(avail.Slice(0, maxTake));

                        int searchFrom = Math.Max(0, prevLen - 3);
                        int partialIdx = _scratch.WrittenSpan.Slice(searchFrom).IndexOf("\r\n\r\n"u8);
                        if (partialIdx >= 0)
                        {
                            int endOffset = searchFrom + partialIdx + 4;
                            int consumedFromAvail = endOffset - prevLen;
                            _offset += consumedFromAvail;
                            return _scratch.WrittenMemory.Slice(0, searchFrom + partialIdx);
                        }

                        throw new HttpRequestParseException(431, "Request Header Fields Too Large", $"HTTP headers exceed {maxHeaderBytes} bytes.", "request_header_fields_too_large");
                    }

                    _scratch.Write(avail);
                    _offset = _count;

                    int scanStart = Math.Max(0, prevLen - 3);
                    int idx = _scratch.WrittenSpan.Slice(scanStart).IndexOf("\r\n\r\n"u8);
                    if (idx >= 0)
                    {
                        int endOfHeaders = scanStart + idx + 4;
                        int leftover = _scratch.WrittenCount - endOfHeaders;
                        _offset = _count - leftover;
                        return _scratch.WrittenMemory.Slice(0, scanStart + idx);
                    }
                }

                int read;
                try
                {
                    read = await ReadIntoBufferAsync(totalCts.Token).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (!ct.IsCancellationRequested && totalCts.IsCancellationRequested)
                {
                    if (_scratch.WrittenCount == 0)
                        return null;
                    throw new HttpRequestParseException(408, "Request Timeout", "Client timed out while sending HTTP headers.", "request_timeout");
                }

                if (read == 0)
                {
                    if (_scratch.WrittenCount == 0)
                        return null;
                    throw new FormatException("Unexpected EOF while reading HTTP headers.");
                }
            }
        }

        private async Task<int> ReadWithIdleTimeoutAsync(CancellationToken ct)
        {
            using var readCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
            readCts.CancelAfter(_idleReadTimeout);
            try
            {
                return await ReadIntoBufferAsync(readCts.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (!ct.IsCancellationRequested && readCts.IsCancellationRequested)
            {
                throw new HttpRequestParseException(408, "Request Timeout", "Client timed out while sending HTTP request body.", "request_timeout");
            }
        }

        public async Task<byte[]> ReadExactBytesAsync(int length, CancellationToken ct)
        {
            byte[] dst = new byte[length];
            await ReadExactIntoBufferAsync(dst.AsMemory(), ct).ConfigureAwait(false);
            return dst;
        }

        private async Task ReadExactIntoBufferAsync(Memory<byte> dst, CancellationToken ct)
        {
            int filled = 0;
            while (filled < dst.Length)
            {
                if (_offset < _count)
                {
                    int take = Math.Min(dst.Length - filled, _count - _offset);
                    _buf.AsSpan(_offset, take).CopyTo(dst.Span.Slice(filled, take));
                    _offset += take;
                    filled += take;
                    continue;
                }

                int read = await ReadWithIdleTimeoutAsync(ct).ConfigureAwait(false);
                if (read == 0)
                    throw new FormatException($"Unexpected EOF after {filled}/{dst.Length} body bytes.");
            }
        }

        public async Task<byte[]> ReadChunkedBodyAsync(int maxBodyBytes, CancellationToken ct)
        {
            var bodyWriter = new ArrayBufferWriter<byte>(1024);
            while (true)
            {
                string sizeLine = await ReadLineAsciiAsync(ct).ConfigureAwait(false);
                int semi = sizeLine.IndexOf(';');
                if (semi >= 0)
                    sizeLine = sizeLine[..semi];

                if (!int.TryParse(sizeLine.Trim(), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out int chunkSize) || chunkSize < 0)
                    throw new FormatException($"Invalid chunk size '{sizeLine}'.");

                if (chunkSize == 0)
                {
                    int trailers = 0;
                    while (true)
                    {
                        string trailer = await ReadLineAsciiAsync(ct).ConfigureAwait(false);
                        if (trailer.Length == 0)
                            break;
                        if (++trailers > MaxTrailerLines)
                            throw new FormatException($"HTTP chunk trailers exceed {MaxTrailerLines} lines.");
                    }
                    return bodyWriter.WrittenSpan.ToArray();
                }

                if ((long)bodyWriter.WrittenCount + chunkSize > maxBodyBytes)
                    throw new HttpRequestParseException(413, "Payload Too Large", $"Chunked body exceeds {maxBodyBytes} bytes.", "payload_too_large");

                Memory<byte> dest = bodyWriter.GetMemory(chunkSize).Slice(0, chunkSize);
                await ReadExactIntoBufferAsync(dest, ct).ConfigureAwait(false);
                bodyWriter.Advance(chunkSize);

                string crlf = await ReadLineAsciiAsync(ct).ConfigureAwait(false);
                if (crlf.Length != 0)
                    throw new FormatException("Missing CRLF after HTTP chunk.");
            }
        }

        private async Task<string> ReadLineAsciiAsync(CancellationToken ct)
        {
            _scratch.Clear();
            while (true)
            {
                if (_offset < _count)
                {
                    ReadOnlySpan<byte> avail = _buf.AsSpan(_offset, _count - _offset);
                    int nlIdx = avail.IndexOf((byte)'\n');
                    if (nlIdx >= 0)
                    {
                        if (_scratch.WrittenCount + nlIdx > MaxLineBytes)
                            throw new FormatException($"HTTP chunk line exceeds {MaxLineBytes} bytes.");

                        _scratch.Write(avail.Slice(0, nlIdx));
                        _offset += nlIdx + 1;

                        ReadOnlySpan<byte> lineSpan = _scratch.WrittenSpan;
                        if (!lineSpan.IsEmpty && lineSpan[^1] == (byte)'\r')
                            lineSpan = lineSpan.Slice(0, lineSpan.Length - 1);
                        return Encoding.ASCII.GetString(lineSpan);
                    }

                    if (_scratch.WrittenCount + avail.Length > MaxLineBytes)
                        throw new FormatException($"HTTP chunk line exceeds {MaxLineBytes} bytes.");

                    _scratch.Write(avail);
                    _offset = _count;
                    continue;
                }

                int read = await ReadWithIdleTimeoutAsync(ct).ConfigureAwait(false);
                if (read == 0)
                    throw new FormatException("Unexpected EOF while reading HTTP line.");
            }
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            ArrayPool<byte>.Shared.Return(_buf);
        }
    }
}
