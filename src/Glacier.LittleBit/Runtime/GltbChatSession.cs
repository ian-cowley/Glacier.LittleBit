namespace Glacier.LittleBit.Runtime;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

/// <summary>
/// Sampling and stopping configuration for <see cref="GltbChatSession"/> turns.
/// </summary>
public sealed record ChatGenerationOptions
{
    public int MaxTokens { get; init; } = 512;
    public float Temperature { get; init; } = 0.0f;
    public int TopK { get; init; } = 40;
    public float TopP { get; init; } = 0.95f;
    public float RepetitionPenalty { get; init; } = 1.05f;
    public int Seed { get; init; } = 42;
    public IReadOnlyList<string>? StopStrings { get; init; }
}

/// <summary>
/// Per-turn telemetry including KV-cache prefix reuse counts.
/// </summary>
public sealed record ChatTurnStats(
    int PromptTokensEvaluated,
    int ReusedKvTokens,
    int TotalPromptTokens,
    int GeneratedTokens,
    int CurrentKvPos,
    double PrefillMs,
    double DecodeMs,
    double PrefillTokensPerSec,
    double DecodeTokensPerSec,
    string FinishReason);

/// <summary>
/// Assistant response text paired with <see cref="ChatTurnStats"/>.
/// </summary>
public sealed record ChatTurnResult(string Text, ChatTurnStats Stats);

/// <summary>
/// Stateful multi-turn chat session wrapping <see cref="GltbGpuRunner"/> with hybrid turn-prefix
/// and token-LCP in-VRAM KV cache reuse.
/// </summary>
public sealed class GltbChatSession
{
    private readonly GltbGpuRunner _runner;
    private readonly float[] _logits;
    private readonly List<int> _kvTokenIds = [];
    private readonly List<ChatMessage> _cachedMessages = [];
    private readonly List<int> _messageEndKvPositions = [];
    private readonly List<ChatMessage> _replMessages = [];

    private int? _pendingTokenId;
    private bool _lastTurnStopTruncated;
    private string? _systemPrompt;

    public GltbChatSession(GltbGpuRunner runner, string? systemPrompt = null)
    {
        ArgumentNullException.ThrowIfNull(runner);
        _runner = runner;
        _logits = new float[runner.Config.VocabSize];
        _systemPrompt = string.IsNullOrWhiteSpace(systemPrompt) ? null : systemPrompt;
    }

    public GltbGpuRunner Runner => _runner;
    public int CurrentKvPos => _kvTokenIds.Count;
    public int MaxContextLength => _runner.MaxContextLength;
    public ReadOnlySpan<int> CachedTokenIds => CollectionsMarshal.AsSpan(_kvTokenIds);
    public IReadOnlyList<ChatMessage> ReplMessages => _replMessages;

    /// <summary>
    /// Clears the conversation and KV state while preserving the configured system prompt.
    /// </summary>
    public void Reset() => Reset(_systemPrompt);

    /// <summary>
    /// Clears the conversation and KV state and updates the active system prompt.
    /// </summary>
    public void Reset(string? systemPrompt)
    {
        _kvTokenIds.Clear();
        _cachedMessages.Clear();
        _messageEndKvPositions.Clear();
        _replMessages.Clear();
        _pendingTokenId = null;
        _lastTurnStopTruncated = false;
        _systemPrompt = string.IsNullOrWhiteSpace(systemPrompt) ? null : systemPrompt;
    }

    /// <summary>
    /// Appends a user message to the interactive REPL history, generates the assistant response,
    /// and updates the in-VRAM KV cache for subsequent turns.
    /// </summary>
    public ChatTurnResult SendUserMessage(
        string userText,
        ChatGenerationOptions? options = null,
        Action<string>? onTokenText = null)
    {
        ArgumentNullException.ThrowIfNull(userText);

        int prevReplCount = _replMessages.Count;
        if (_replMessages.Count == 0 && !string.IsNullOrWhiteSpace(_systemPrompt))
            _replMessages.Add(new ChatMessage("system", _systemPrompt));

        _replMessages.Add(new ChatMessage("user", userText));
        try
        {
            ChatTurnResult result = CompleteMessages(_replMessages, options, onTokenText);
            _replMessages.Add(new ChatMessage("assistant", result.Text));
            return result;
        }
        catch
        {
            if (_replMessages.Count > prevReplCount)
                _replMessages.RemoveRange(prevReplCount, _replMessages.Count - prevReplCount);
            throw;
        }
    }

    /// <summary>
    /// Completes an OpenAI-style message array while reusing as much of the in-VRAM KV cache as possible.
    /// </summary>
    public ChatTurnResult CompleteMessages(
        IReadOnlyList<ChatMessage> messages,
        ChatGenerationOptions? options = null,
        Action<string>? onTokenText = null,
        Action? onPrefillSucceeded = null,
        Func<bool>? shouldContinue = null)
    {
        ArgumentNullException.ThrowIfNull(messages);
        if (messages.Count == 0)
            throw new ArgumentException("Messages list cannot be empty.", nameof(messages));

        if (!string.IsNullOrWhiteSpace(_systemPrompt))
        {
            bool hasSystem = false;
            for (int i = 0; i < messages.Count; i++)
            {
                if (string.Equals(messages[i].Role?.Trim(), "system", StringComparison.OrdinalIgnoreCase))
                {
                    hasSystem = true;
                    break;
                }
            }
            if (!hasSystem)
            {
                var withSystem = new List<ChatMessage>(messages.Count + 1)
                {
                    new ChatMessage("system", _systemPrompt)
                };
                for (int i = 0; i < messages.Count; i++)
                    withSystem.Add(messages[i]);
                messages = withSystem;
            }
        }

        ChatGenerationOptions opts = options ?? new ChatGenerationOptions();
        if (opts.MaxTokens <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "MaxTokens must be > 0.");

        List<string>? stopStrings = NormalizeStopStrings(opts.StopStrings, out int maxStopLen);

        // Compute Case A (message-level prefix continuation/rewind) or Case B (full format + token LCP)
        // before mutating KV tracking state so context-overflow errors leave the session intact.
        bool useCaseA = false;
        bool prependedPending = false;
        int matchedPrefixCount = 0;
        int startPos = 0;
        int reusedKvTokens = 0;
        int[] deltaTokens;

        int maxCachedCheck = _lastTurnStopTruncated
            ? Math.Max(0, _cachedMessages.Count - 1)
            : _cachedMessages.Count;
        int limit = Math.Min(maxCachedCheck, messages.Count);
        while (matchedPrefixCount < limit && MessagesEqual(_cachedMessages[matchedPrefixCount], messages[matchedPrefixCount]))
            matchedPrefixCount++;

        bool hasTrailingSystem = false;
        if (_runner.Tokenizer.TemplateKind is ChatTemplateKind.DeepSeekR1 or ChatTemplateKind.Plain)
        {
            for (int i = matchedPrefixCount; i < messages.Count; i++)
            {
                if (string.Equals(messages[i].Role?.Trim(), "system", StringComparison.OrdinalIgnoreCase))
                {
                    hasTrailingSystem = true;
                    break;
                }
            }
        }

        bool isPlainSingleTurnPrefix = false;
        if (!hasTrailingSystem &&
            _runner.Tokenizer.TemplateKind == ChatTemplateKind.Plain &&
            matchedPrefixCount > 0)
        {
            int nonSystemInPrefix = 0;
            for (int i = 0; i < matchedPrefixCount; i++)
            {
                if (!string.Equals(_cachedMessages[i].Role?.Trim(), "system", StringComparison.OrdinalIgnoreCase))
                    nonSystemInPrefix++;
            }
            isPlainSingleTurnPrefix = nonSystemInPrefix <= 2;
        }

        if (matchedPrefixCount > 0 &&
            matchedPrefixCount < messages.Count &&
            !hasTrailingSystem &&
            !isPlainSingleTurnPrefix &&
            string.Equals(_cachedMessages[matchedPrefixCount - 1].Role?.Trim(), "assistant", StringComparison.OrdinalIgnoreCase) &&
            matchedPrefixCount - 1 < _messageEndKvPositions.Count &&
            _messageEndKvPositions[matchedPrefixCount - 1] > 0 &&
            _messageEndKvPositions[matchedPrefixCount - 1] <= _kvTokenIds.Count)
        {
            int targetPos = _messageEndKvPositions[matchedPrefixCount - 1];
            bool exactTip = matchedPrefixCount == _cachedMessages.Count && targetPos == _kvTokenIds.Count;

            var tailMessages = new List<ChatMessage>(messages.Count - matchedPrefixCount);
            for (int i = matchedPrefixCount; i < messages.Count; i++)
                tailMessages.Add(messages[i]);

            string deltaText = _runner.Tokenizer.FormatChatTurnDelta(
                tailMessages,
                closePreviousAssistantTurn: true,
                addGenerationPrompt: true);
            int[] encodedDelta = _runner.Tokenizer.Encode(deltaText, prependBos: false);

            var deltaList = new List<int>((exactTip && _pendingTokenId.HasValue ? 1 : 0) + encodedDelta.Length);
            if (exactTip && _pendingTokenId is int pending)
            {
                deltaList.Add(pending);
                prependedPending = true;
            }
            deltaList.AddRange(encodedDelta);

            if (deltaList.Count > 0)
            {
                useCaseA = true;
                startPos = targetPos;
                reusedKvTokens = targetPos;
                deltaTokens = deltaList.ToArray();
            }
            else
            {
                deltaTokens = [];
            }
        }
        else
        {
            deltaTokens = [];
        }

        if (!useCaseA)
        {
            string fullPrompt = _runner.Tokenizer.FormatChatMessages(messages, addGenerationPrompt: true);
            int[] newTokens = _runner.Tokenizer.Encode(fullPrompt);
            if (newTokens.Length == 0)
                newTokens = _runner.Config.BosTokenId >= 0 ? [_runner.Config.BosTokenId] : [0];

            int lcp = 0;
            while (lcp < _kvTokenIds.Count && lcp < newTokens.Length && _kvTokenIds[lcp] == newTokens[lcp])
                lcp++;
            lcp = Math.Min(lcp, newTokens.Length - 1);

            startPos = lcp;
            reusedKvTokens = lcp;
            deltaTokens = newTokens[lcp..];
        }

        int totalPromptTokens = startPos + deltaTokens.Length;
        if (totalPromptTokens >= _runner.MaxContextLength)
        {
            throw new InvalidOperationException(
                $"Prompt length ({totalPromptTokens}) reaches or exceeds MaxContextLength ({_runner.MaxContextLength}). " +
                "Reset session (/reset) or increase --ctx.");
        }

        // Apply rewind to _kvTokenIds / message tracking now that capacity is validated.
        if (startPos < _kvTokenIds.Count)
            _kvTokenIds.RemoveRange(startPos, _kvTokenIds.Count - startPos);
        _pendingTokenId = null;

        if (useCaseA)
        {
            if (matchedPrefixCount < _cachedMessages.Count)
                _cachedMessages.RemoveRange(matchedPrefixCount, _cachedMessages.Count - matchedPrefixCount);
            if (matchedPrefixCount < _messageEndKvPositions.Count)
                _messageEndKvPositions.RemoveRange(matchedPrefixCount, _messageEndKvPositions.Count - matchedPrefixCount);
        }
        else
        {
            _cachedMessages.Clear();
            _messageEndKvPositions.Clear();
        }

        var rng = new Random(opts.Seed);
        var swPrefill = Stopwatch.StartNew();
        _runner.PrefillTokens(deltaTokens, startPos, _logits, computeLastLogits: true);
        swPrefill.Stop();

        _kvTokenIds.AddRange(deltaTokens);
        if (prependedPending)
            _messageEndKvPositions[matchedPrefixCount - 1] = startPos + 1;

        onPrefillSucceeded?.Invoke();

        int nextToken = _runner.SampleNextToken(
            _logits,
            opts.Temperature,
            opts.TopP,
            opts.TopK,
            opts.RepetitionPenalty,
            CollectionsMarshal.AsSpan(_kvTokenIds),
            rng);

        int effectiveMaxTokens = Math.Min(opts.MaxTokens, _runner.MaxContextLength - _kvTokenIds.Count);
        bool fastGreedy = opts.Temperature <= 1e-5f && opts.RepetitionPenalty <= 1.0f;

        Decoder utf8Decoder = Encoding.UTF8.GetDecoder();
        var fullText = new StringBuilder();
        int emittedLen = 0;
        int generatedCount = 0;
        bool hitStop = false;
        bool hitStopString = false;
        bool abortedByCaller = false;

        var swDecode = Stopwatch.StartNew();
        for (int step = 0; step < effectiveMaxTokens && _kvTokenIds.Count < _runner.MaxContextLength; step++)
        {
            if (shouldContinue != null && !shouldContinue())
            {
                abortedByCaller = true;
                break;
            }

            if (_runner.Tokenizer.IsStopToken(nextToken))
            {
                hitStop = true;
                break;
            }

            string piece = _runner.Tokenizer.DecodeTokenIncremental(nextToken, utf8Decoder);
            int prevLen = fullText.Length;
            fullText.Append(piece);

            if (stopStrings != null && TryFindEarliestStop(fullText, prevLen, stopStrings, maxStopLen, out int matchIdx))
            {
                if (matchIdx > emittedLen)
                {
                    onTokenText?.Invoke(fullText.ToString(emittedLen, matchIdx - emittedLen));
                    emittedLen = matchIdx;
                }
                fullText.Length = matchIdx;
                hitStop = true;
                hitStopString = true;
                generatedCount++;
                break;
            }

            generatedCount++;

            int holdback = maxStopLen > 1 ? maxStopLen - 1 : 0;
            int safeEnd = Math.Max(emittedLen, fullText.Length - holdback);
            if (safeEnd > emittedLen)
            {
                onTokenText?.Invoke(fullText.ToString(emittedLen, safeEnd - emittedLen));
                emittedLen = safeEnd;
            }

            if (step == effectiveMaxTokens - 1 || _kvTokenIds.Count + 1 >= _runner.MaxContextLength)
            {
                _pendingTokenId = nextToken;
                break;
            }

            if (shouldContinue != null && !shouldContinue())
            {
                _pendingTokenId = nextToken;
                abortedByCaller = true;
                break;
            }

            int pos = _kvTokenIds.Count;
            if (fastGreedy)
            {
                int argmax = _runner.ForwardToken(nextToken, pos, default, computeLogits: true);
                _kvTokenIds.Add(nextToken);
                nextToken = argmax;
            }
            else
            {
                _runner.ForwardToken(nextToken, pos, _logits, computeLogits: true);
                _kvTokenIds.Add(nextToken);
                nextToken = _runner.SampleNextToken(
                    _logits,
                    opts.Temperature,
                    opts.TopP,
                    opts.TopK,
                    opts.RepetitionPenalty,
                    CollectionsMarshal.AsSpan(_kvTokenIds),
                    rng);
            }
        }
        swDecode.Stop();

        if (!hitStopString)
        {
            string flushedTail = SimpleBpeTokenizer.FlushUtf8Decoder(utf8Decoder);
            if (!string.IsNullOrEmpty(flushedTail))
            {
                int prevLen = fullText.Length;
                fullText.Append(flushedTail);
                if (stopStrings != null && TryFindEarliestStop(fullText, prevLen, stopStrings, maxStopLen, out int matchIdx))
                {
                    if (!abortedByCaller && matchIdx > emittedLen)
                    {
                        onTokenText?.Invoke(fullText.ToString(emittedLen, matchIdx - emittedLen));
                        emittedLen = matchIdx;
                    }
                    fullText.Length = matchIdx;
                    hitStop = true;
                    hitStopString = true;
                }
            }

            if (!hitStopString && !abortedByCaller && emittedLen < fullText.Length)
                onTokenText?.Invoke(fullText.ToString(emittedLen, fullText.Length - emittedLen));
        }

        string resultText = fullText.ToString();
        _lastTurnStopTruncated = hitStopString;

        if (!(abortedByCaller && generatedCount == 0))
        {
            int startCommitIdx = useCaseA ? matchedPrefixCount : 0;
            for (int i = startCommitIdx; i < messages.Count; i++)
            {
                _cachedMessages.Add(new ChatMessage(messages[i].Role ?? "user", messages[i].Content ?? string.Empty));
                _messageEndKvPositions.Add(i == messages.Count - 1 ? totalPromptTokens : -1);
            }
            _cachedMessages.Add(new ChatMessage("assistant", resultText));
            _messageEndKvPositions.Add(_kvTokenIds.Count);
        }

        double prefillMs = swPrefill.Elapsed.TotalMilliseconds;
        double decodeMs = swDecode.Elapsed.TotalMilliseconds;
        double prefillTps = prefillMs > 0.0 ? deltaTokens.Length * 1000.0 / prefillMs : 0.0;
        double decodeTps = decodeMs > 0.0 ? generatedCount * 1000.0 / decodeMs : 0.0;

        var stats = new ChatTurnStats(
            PromptTokensEvaluated: deltaTokens.Length,
            ReusedKvTokens: reusedKvTokens,
            TotalPromptTokens: totalPromptTokens,
            GeneratedTokens: generatedCount,
            CurrentKvPos: _kvTokenIds.Count,
            PrefillMs: prefillMs,
            DecodeMs: decodeMs,
            PrefillTokensPerSec: prefillTps,
            DecodeTokensPerSec: decodeTps,
            FinishReason: hitStop ? "stop" : "length");

        return new ChatTurnResult(resultText, stats);
    }

    private static bool MessagesEqual(ChatMessage a, ChatMessage b) =>
        string.Equals((a.Role ?? "user").Trim(), (b.Role ?? "user").Trim(), StringComparison.OrdinalIgnoreCase) &&
        string.Equals(a.Content ?? string.Empty, b.Content ?? string.Empty, StringComparison.Ordinal);

    private static List<string>? NormalizeStopStrings(IReadOnlyList<string>? stops, out int maxLen)
    {
        maxLen = 0;
        if (stops == null || stops.Count == 0)
            return null;

        List<string>? list = null;
        for (int i = 0; i < stops.Count; i++)
        {
            string s = stops[i];
            if (string.IsNullOrEmpty(s)) continue;
            list ??= new List<string>(stops.Count);
            list.Add(s);
            if (s.Length > maxLen) maxLen = s.Length;
        }
        return list;
    }

    private static bool TryFindEarliestStop(
        StringBuilder sb,
        int prevLen,
        List<string> stops,
        int maxStopLen,
        out int earliestIdx)
    {
        earliestIdx = int.MaxValue;
        int searchStart = Math.Max(0, prevLen - maxStopLen + 1);
        string window = sb.ToString(searchStart, sb.Length - searchStart);

        for (int i = 0; i < stops.Count; i++)
        {
            int rel = window.IndexOf(stops[i], StringComparison.Ordinal);
            if (rel >= 0)
            {
                int absIdx = searchStart + rel;
                if (absIdx < earliestIdx)
                    earliestIdx = absIdx;
            }
        }

        return earliestIdx != int.MaxValue;
    }
}
