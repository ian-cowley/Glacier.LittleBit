namespace Glacier.LittleBit.Runtime;

using System;
using System.Collections.Generic;
using System.Text;
using System.Text.RegularExpressions;
using Glacier.LittleBit.Format;

/// <summary>
/// Chat message role and content pair for multi-turn formatting.
/// </summary>
public readonly record struct ChatMessage(string Role, string Content);

/// <summary>
/// Detected prompt template family for a loaded tokenizer.
/// </summary>
public enum ChatTemplateKind
{
    Plain = 0,
    ChatML = 1,
    Llama3 = 2,
    DeepSeekR1 = 3
}

/// <summary>
/// Standalone AOT-compatible BPE / SentencePiece tokenizer built from <see cref="GltbTokenizerData"/>.
/// </summary>
public sealed partial class SimpleBpeTokenizer
{
    private const string DeepSeekBos = "<｜begin▁of▁sentence｜>";
    private const string DeepSeekEos = "<｜end▁of▁sentence｜>";
    private const string DeepSeekUser = "<｜User｜>";
    private const string DeepSeekAssistant = "<｜Assistant｜>";
    private const string DeepSeekEot = "<|EOT|>";
    private const string DeepSeekPad = "<｜▁pad▁｜>";
    private const string ThinkOpen = "<think>";
    private const string ThinkClose = "</think>";

    private readonly string[] _tokens;
    private readonly Dictionary<string, int> _tokenToId;
    private readonly Dictionary<string, int> _bpeRanks;
    private readonly Dictionary<string, int> _specialTokens;
    private readonly List<string> _orderedSpecials;
    private readonly HashSet<int> _stopTokens = [];
    private readonly float[]? _scores;
    private readonly bool _isByteLevelBpe;

    private static readonly char[] ByteToChar = new char[256];
    private static readonly Dictionary<char, byte> CharToByte = new(256);

    [GeneratedRegex(@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")]
    private static partial Regex Gpt2SplitRegex();

    static SimpleBpeTokenizer()
    {
        var bs = new List<int>();
        for (int i = '!'; i <= '~'; i++) bs.Add(i);
        for (int i = '¡'; i <= '¬'; i++) bs.Add(i);
        for (int i = '®'; i <= 'ÿ'; i++) bs.Add(i);

        var cs = new List<int>(bs);
        int n = 0;
        for (int b = 0; b < 256; b++)
        {
            if (!bs.Contains(b))
            {
                bs.Add(b);
                cs.Add(256 + n);
                n++;
            }
        }

        for (int i = 0; i < 256; i++)
        {
            byte b = (byte)bs[i];
            char c = (char)cs[i];
            ByteToChar[b] = c;
            CharToByte[c] = b;
        }
    }

    public int VocabSize => _tokens.Length;
    public int BosTokenId { get; }
    public int[] EosTokenIds { get; }
    public bool AddBosToken { get; }
    public ChatTemplateKind TemplateKind { get; }

    public SimpleBpeTokenizer(GltbTokenizerData data, GltbModelConfig config)
    {
        ArgumentNullException.ThrowIfNull(data);
        ArgumentNullException.ThrowIfNull(config);

        _tokens = data.Tokens ?? [];
        _scores = data.Scores;
        BosTokenId = config.BosTokenId;
        EosTokenIds = config.EosTokenIds ?? [];
        AddBosToken = data.AddBosToken;

        _tokenToId = new Dictionary<string, int>(_tokens.Length, StringComparer.Ordinal);
        for (int i = 0; i < _tokens.Length; i++)
        {
            if (!string.IsNullOrEmpty(_tokens[i]))
                _tokenToId.TryAdd(_tokens[i], i);
        }

        _bpeRanks = new Dictionary<string, int>(data.Merges?.Length ?? 0, StringComparer.Ordinal);
        if (data.Merges != null)
        {
            for (int i = 0; i < data.Merges.Length; i++)
                _bpeRanks.TryAdd(data.Merges[i], i);
        }

        _specialTokens = new Dictionary<string, int>(StringComparer.Ordinal);
        if (data.AddedTokens != null)
        {
            foreach (var (tok, id) in data.AddedTokens)
                _specialTokens[tok] = id;
        }

        RegisterBuiltInSpecial("<|im_start|>");
        RegisterBuiltInSpecial("<|im_end|>");
        RegisterBuiltInSpecial("<|endoftext|>");
        RegisterBuiltInSpecial("<|begin_of_text|>");
        RegisterBuiltInSpecial("<|end_of_text|>");
        RegisterBuiltInSpecial("<|start_header_id|>");
        RegisterBuiltInSpecial("<|end_header_id|>");
        RegisterBuiltInSpecial("<|eot_id|>");
        RegisterBuiltInSpecial("<s>");
        RegisterBuiltInSpecial("</s>");
        RegisterBuiltInSpecial(DeepSeekUser);
        RegisterBuiltInSpecial(DeepSeekAssistant);
        RegisterBuiltInSpecial(DeepSeekBos);
        RegisterBuiltInSpecial(DeepSeekEos);
        RegisterBuiltInSpecial(DeepSeekEot);
        RegisterBuiltInSpecial(DeepSeekPad);
        RegisterBuiltInSpecial(ThinkOpen);
        RegisterBuiltInSpecial(ThinkClose);

        foreach (int eos in EosTokenIds)
        {
            if (eos >= 0) _stopTokens.Add(eos);
        }
        RegisterStop("<|im_end|>");
        RegisterStop("<|endoftext|>");
        RegisterStop("<|end_of_text|>");
        RegisterStop("<|eot_id|>");
        RegisterStop("</s>");
        RegisterStop(DeepSeekEos);

        _orderedSpecials = new List<string>(_specialTokens.Keys);
        _orderedSpecials.Sort((a, b) => b.Length.CompareTo(a.Length));

        _isByteLevelBpe = !string.Equals(data.ModelType, "llama", StringComparison.OrdinalIgnoreCase) || _bpeRanks.Count > 0;
        TemplateKind = DetectTemplateKind(data.ChatTemplate);
    }

    public bool IsStopToken(int tokenId) => _stopTokens.Contains(tokenId);

    public string FormatChatPrompt(string userPrompt, string? systemPrompt = null)
    {
        if (TemplateKind == ChatTemplateKind.DeepSeekR1)
        {
            var sb = new StringBuilder();
            if (_specialTokens.ContainsKey(DeepSeekBos))
                sb.Append(DeepSeekBos);
            if (!string.IsNullOrWhiteSpace(systemPrompt))
                sb.Append(systemPrompt);
            sb.Append(DeepSeekUser).Append(userPrompt).Append(DeepSeekAssistant);
            return sb.ToString();
        }

        if (TemplateKind == ChatTemplateKind.ChatML)
        {
            var sb = new StringBuilder();
            if (!string.IsNullOrWhiteSpace(systemPrompt))
                sb.Append("<|im_start|>system\n").Append(systemPrompt).Append("<|im_end|>\n");
            sb.Append("<|im_start|>user\n").Append(userPrompt).Append("<|im_end|>\n<|im_start|>assistant\n");
            return sb.ToString();
        }

        if (TemplateKind == ChatTemplateKind.Llama3)
        {
            var sb = new StringBuilder();
            sb.Append("<|begin_of_text|>");
            if (!string.IsNullOrWhiteSpace(systemPrompt))
                sb.Append("<|start_header_id|>system<|end_header_id|>\n\n").Append(systemPrompt).Append("<|eot_id|>");
            sb.Append("<|start_header_id|>user<|end_header_id|>\n\n").Append(userPrompt).Append("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
            return sb.ToString();
        }

        if (!string.IsNullOrWhiteSpace(systemPrompt))
            return $"{systemPrompt}\n\n{userPrompt}";
        return userPrompt;
    }

    public string FormatChatMessages(IReadOnlyList<ChatMessage> messages, bool addGenerationPrompt = true)
    {
        ArgumentNullException.ThrowIfNull(messages);

        var sb = new StringBuilder();
        switch (TemplateKind)
        {
            case ChatTemplateKind.DeepSeekR1:
            {
                if (_specialTokens.ContainsKey(DeepSeekBos))
                    sb.Append(DeepSeekBos);

                bool firstSystem = true;
                for (int i = 0; i < messages.Count; i++)
                {
                    if (NormalizeRole(messages[i].Role) == "system" && !string.IsNullOrWhiteSpace(messages[i].Content))
                    {
                        if (!firstSystem) sb.Append("\n\n");
                        sb.Append(messages[i].Content);
                        firstSystem = false;
                    }
                }

                for (int i = 0; i < messages.Count; i++)
                {
                    string role = NormalizeRole(messages[i].Role);
                    if (role == "system") continue;
                    AppendDeepSeekTurn(sb, role, messages[i].Content);
                }

                if (addGenerationPrompt)
                    sb.Append(DeepSeekAssistant);
                return sb.ToString();
            }

            case ChatTemplateKind.ChatML:
            {
                for (int i = 0; i < messages.Count; i++)
                {
                    string role = NormalizeRole(messages[i].Role);
                    if (role == "system" && string.IsNullOrWhiteSpace(messages[i].Content))
                        continue;
                    AppendChatMlTurn(sb, role, messages[i].Content);
                }

                if (addGenerationPrompt)
                    sb.Append("<|im_start|>assistant\n");
                return sb.ToString();
            }

            case ChatTemplateKind.Llama3:
            {
                sb.Append("<|begin_of_text|>");
                for (int i = 0; i < messages.Count; i++)
                {
                    string role = NormalizeRole(messages[i].Role);
                    if (role == "system" && string.IsNullOrWhiteSpace(messages[i].Content))
                        continue;
                    AppendLlama3Turn(sb, role, messages[i].Content);
                }

                if (addGenerationPrompt)
                    sb.Append("<|start_header_id|>assistant<|end_header_id|>\n\n");
                return sb.ToString();
            }

            default:
            {
                if (addGenerationPrompt && messages.Count == 1 && NormalizeRole(messages[0].Role) == "user")
                    return messages[0].Content ?? string.Empty;

                if (addGenerationPrompt &&
                    messages.Count == 2 &&
                    NormalizeRole(messages[0].Role) == "system" &&
                    NormalizeRole(messages[1].Role) == "user")
                {
                    string sys = messages[0].Content ?? string.Empty;
                    string usr = messages[1].Content ?? string.Empty;
                    return !string.IsNullOrWhiteSpace(sys) ? $"{sys}\n\n{usr}" : usr;
                }

                bool hasSystem = false;
                for (int i = 0; i < messages.Count; i++)
                {
                    if (NormalizeRole(messages[i].Role) == "system" && !string.IsNullOrWhiteSpace(messages[i].Content))
                    {
                        if (hasSystem) sb.Append("\n\n");
                        sb.Append(messages[i].Content);
                        hasSystem = true;
                    }
                }
                if (hasSystem) sb.Append("\n\n");

                for (int i = 0; i < messages.Count; i++)
                {
                    string role = NormalizeRole(messages[i].Role);
                    if (role == "system") continue;
                    AppendPlainTurn(sb, role, messages[i].Content);
                }

                if (addGenerationPrompt)
                    sb.Append("Assistant: ");
                return sb.ToString();
            }
        }
    }

    public string FormatChatTurnDelta(
        IReadOnlyList<ChatMessage> newMessages,
        bool closePreviousAssistantTurn = true,
        bool addGenerationPrompt = true)
    {
        ArgumentNullException.ThrowIfNull(newMessages);

        var sb = new StringBuilder();
        if (closePreviousAssistantTurn)
        {
            switch (TemplateKind)
            {
                case ChatTemplateKind.DeepSeekR1:
                    sb.Append(DeepSeekEos);
                    break;
                case ChatTemplateKind.ChatML:
                    sb.Append("<|im_end|>\n");
                    break;
                case ChatTemplateKind.Llama3:
                    sb.Append("<|eot_id|>");
                    break;
                default:
                    sb.Append("\n\n");
                    break;
            }
        }

        for (int i = 0; i < newMessages.Count; i++)
        {
            string role = NormalizeRole(newMessages[i].Role);
            string content = newMessages[i].Content ?? string.Empty;
            switch (TemplateKind)
            {
                case ChatTemplateKind.DeepSeekR1:
                    if (role == "system")
                        sb.Append(content);
                    else
                        AppendDeepSeekTurn(sb, role, content);
                    break;
                case ChatTemplateKind.ChatML:
                    if (!(role == "system" && string.IsNullOrWhiteSpace(content)))
                        AppendChatMlTurn(sb, role, content);
                    break;
                case ChatTemplateKind.Llama3:
                    if (!(role == "system" && string.IsNullOrWhiteSpace(content)))
                        AppendLlama3Turn(sb, role, content);
                    break;
                default:
                    if (role == "system")
                    {
                        if (!string.IsNullOrWhiteSpace(content))
                            sb.Append(content).Append("\n\n");
                    }
                    else
                    {
                        AppendPlainTurn(sb, role, content);
                    }
                    break;
            }
        }

        if (addGenerationPrompt)
        {
            switch (TemplateKind)
            {
                case ChatTemplateKind.DeepSeekR1:
                    sb.Append(DeepSeekAssistant);
                    break;
                case ChatTemplateKind.ChatML:
                    sb.Append("<|im_start|>assistant\n");
                    break;
                case ChatTemplateKind.Llama3:
                    sb.Append("<|start_header_id|>assistant<|end_header_id|>\n\n");
                    break;
                default:
                    sb.Append("Assistant: ");
                    break;
            }
        }

        return sb.ToString();
    }

    public int[] Encode(string text, bool? prependBos = null)
    {
        if (string.IsNullOrEmpty(text))
            return [];

        var ids = new List<int>();
        bool addBos = prependBos ?? AddBosToken;
        if (addBos && BosTokenId >= 0)
            ids.Add(BosTokenId);

        int idx = 0;
        while (idx < text.Length)
        {
            string? matchedSpecial = null;
            int matchedId = -1;
            for (int s = 0; s < _orderedSpecials.Count; s++)
            {
                string sp = _orderedSpecials[s];
                if (idx + sp.Length <= text.Length &&
                    string.CompareOrdinal(text, idx, sp, 0, sp.Length) == 0)
                {
                    matchedSpecial = sp;
                    matchedId = _specialTokens[sp];
                    break;
                }
            }

            if (matchedSpecial != null)
            {
                if (ids.Count == 0 || ids[ids.Count - 1] != matchedId || matchedId != BosTokenId)
                    ids.Add(matchedId);
                idx += matchedSpecial.Length;
                continue;
            }

            int nextSpecial = text.Length;
            for (int s = 0; s < _orderedSpecials.Count; s++)
            {
                int found = text.IndexOf(_orderedSpecials[s], idx, StringComparison.Ordinal);
                if (found >= 0 && found < nextSpecial)
                    nextSpecial = found;
            }

            string chunk = text.Substring(idx, nextSpecial - idx);
            EncodeTextChunk(chunk, ids);
            idx = nextSpecial;
        }

        return ids.ToArray();
    }

    public string DecodeToken(int tokenId)
    {
        if ((uint)tokenId >= (uint)_tokens.Length)
            return string.Empty;

        string raw = _tokens[tokenId];
        if (string.IsNullOrEmpty(raw))
            return string.Empty;

        if (raw.StartsWith("<0x", StringComparison.Ordinal) && raw.EndsWith(">", StringComparison.Ordinal) && raw.Length == 6)
        {
            if (byte.TryParse(raw.AsSpan(3, 2), System.Globalization.NumberStyles.HexNumber, null, out byte hexByte))
                return Encoding.UTF8.GetString(new[] { hexByte });
        }

        if (_isByteLevelBpe)
        {
            Span<byte> bytes = raw.Length <= 256 ? stackalloc byte[raw.Length] : new byte[raw.Length];
            int count = 0;
            bool allByteChars = true;
            for (int i = 0; i < raw.Length; i++)
            {
                if (CharToByte.TryGetValue(raw[i], out byte b))
                {
                    bytes[count++] = b;
                }
                else
                {
                    allByteChars = false;
                    break;
                }
            }
            if (allByteChars)
                return Encoding.UTF8.GetString(bytes.Slice(0, count));
        }

        return raw.Replace('▁', ' ');
    }

    /// <summary>
    /// Incrementally decodes a single generated token using a caller-owned UTF-8 <see cref="Decoder"/>,
    /// avoiding split-character replacement glyphs across token boundaries while preserving <c>&lt;think&gt;</c>/<c>&lt;/think&gt;</c>.
    /// </summary>
    public string DecodeTokenIncremental(int tokenId, Decoder utf8Decoder, bool includeSpecialTokens = false)
    {
        ArgumentNullException.ThrowIfNull(utf8Decoder);
        if ((uint)tokenId >= (uint)_tokens.Length)
            return string.Empty;

        string raw = _tokens[tokenId];
        if (string.IsNullOrEmpty(raw))
            return string.Empty;

        bool isThinkTag = raw is ThinkOpen or ThinkClose;
        bool isStopOrSpecial = _stopTokens.Contains(tokenId) || _specialTokens.ContainsKey(raw);
        if (isStopOrSpecial)
        {
            string flushed = FlushUtf8Decoder(utf8Decoder);
            if (isThinkTag || includeSpecialTokens)
                return string.IsNullOrEmpty(flushed) ? raw : flushed + raw;
            return flushed;
        }

        if (raw.StartsWith("<0x", StringComparison.Ordinal) && raw.EndsWith(">", StringComparison.Ordinal) && raw.Length == 6)
        {
            if (byte.TryParse(raw.AsSpan(3, 2), System.Globalization.NumberStyles.HexNumber, null, out byte hexByte))
                return DecodeBytesIncremental([hexByte], utf8Decoder);
        }

        if (_isByteLevelBpe)
        {
            Span<byte> bytes = raw.Length <= 256 ? stackalloc byte[raw.Length] : new byte[raw.Length];
            int count = 0;
            bool allByteChars = true;
            for (int i = 0; i < raw.Length; i++)
            {
                if (CharToByte.TryGetValue(raw[i], out byte b))
                {
                    bytes[count++] = b;
                }
                else
                {
                    allByteChars = false;
                    break;
                }
            }
            if (allByteChars)
                return DecodeBytesIncremental(bytes.Slice(0, count), utf8Decoder);
        }

        string prefix = FlushUtf8Decoder(utf8Decoder);
        string text = raw.Replace('▁', ' ');
        return string.IsNullOrEmpty(prefix) ? text : prefix + text;
    }

    public static string FlushUtf8Decoder(Decoder utf8Decoder)
    {
        ArgumentNullException.ThrowIfNull(utf8Decoder);
        int charCount = utf8Decoder.GetCharCount(ReadOnlySpan<byte>.Empty, flush: true);
        if (charCount <= 0)
            return string.Empty;

        Span<char> chars = charCount <= 256 ? stackalloc char[charCount] : new char[charCount];
        int written = utf8Decoder.GetChars(ReadOnlySpan<byte>.Empty, chars, flush: true);
        return new string(chars.Slice(0, written));
    }

    private static string DecodeBytesIncremental(ReadOnlySpan<byte> bytes, Decoder utf8Decoder)
    {
        int maxChars = utf8Decoder.GetCharCount(bytes, flush: false);
        if (maxChars <= 0)
        {
            // Still feed bytes into the decoder so incomplete UTF-8 sequences accumulate.
            utf8Decoder.GetChars(bytes, Span<char>.Empty, flush: false);
            return string.Empty;
        }

        Span<char> chars = maxChars <= 512 ? stackalloc char[maxChars] : new char[maxChars];
        int written = utf8Decoder.GetChars(bytes, chars, flush: false);
        return written > 0 ? new string(chars.Slice(0, written)) : string.Empty;
    }

    public string Decode(ReadOnlySpan<int> tokenIds)
    {
        if (tokenIds.IsEmpty) return string.Empty;
        var bytes = new List<byte>(tokenIds.Length * 4);
        var fallback = new StringBuilder();
        Span<byte> stackScratch = stackalloc byte[256];

        foreach (int id in tokenIds)
        {
            if ((uint)id >= (uint)_tokens.Length) continue;
            string raw = _tokens[id];
            if (_specialTokens.ContainsKey(raw)) continue;

            if (raw.StartsWith("<0x", StringComparison.Ordinal) && raw.EndsWith(">", StringComparison.Ordinal) && raw.Length == 6 &&
                byte.TryParse(raw.AsSpan(3, 2), System.Globalization.NumberStyles.HexNumber, null, out byte hexByte))
            {
                bytes.Add(hexByte);
                continue;
            }

            if (_isByteLevelBpe)
            {
                Span<byte> tokenBytes = raw.Length <= stackScratch.Length ? stackScratch.Slice(0, raw.Length) : new byte[raw.Length];
                bool ok = true;
                for (int i = 0; i < raw.Length; i++)
                {
                    if (CharToByte.TryGetValue(raw[i], out byte b))
                        tokenBytes[i] = b;
                    else
                    {
                        ok = false;
                        break;
                    }
                }
                if (ok)
                {
                    for (int i = 0; i < raw.Length; i++)
                        bytes.Add(tokenBytes[i]);
                    continue;
                }
            }

            if (bytes.Count > 0)
            {
                fallback.Append(Encoding.UTF8.GetString(bytes.ToArray()));
                bytes.Clear();
            }
            fallback.Append(DecodeToken(id));
        }

        if (bytes.Count > 0)
            fallback.Append(Encoding.UTF8.GetString(bytes.ToArray()));

        return fallback.ToString();
    }

    private ChatTemplateKind DetectTemplateKind(string? chatTemplate)
    {
        if (!string.IsNullOrEmpty(chatTemplate))
        {
            if (chatTemplate.Contains(DeepSeekUser, StringComparison.Ordinal) ||
                chatTemplate.Contains(DeepSeekAssistant, StringComparison.Ordinal))
            {
                return ChatTemplateKind.DeepSeekR1;
            }
            if (chatTemplate.Contains("<|im_start|>", StringComparison.Ordinal))
                return ChatTemplateKind.ChatML;
            if (chatTemplate.Contains("<|start_header_id|>", StringComparison.Ordinal))
                return ChatTemplateKind.Llama3;
        }

        if (_specialTokens.ContainsKey(DeepSeekUser) && _specialTokens.ContainsKey(DeepSeekAssistant))
            return ChatTemplateKind.DeepSeekR1;
        if (_specialTokens.ContainsKey("<|im_start|>"))
            return ChatTemplateKind.ChatML;
        if (_specialTokens.ContainsKey("<|start_header_id|>"))
            return ChatTemplateKind.Llama3;

        return ChatTemplateKind.Plain;
    }

    private static string NormalizeRole(string? role) =>
        string.IsNullOrWhiteSpace(role) ? "user" : role.Trim().ToLowerInvariant();

    private static string StripThinkHistory(string content)
    {
        if (string.IsNullOrEmpty(content))
            return string.Empty;
        int closeIdx = content.IndexOf(ThinkClose, StringComparison.Ordinal);
        if (closeIdx >= 0)
            return content[(closeIdx + ThinkClose.Length)..].TrimStart('\r', '\n');
        return content;
    }

    private static void AppendDeepSeekTurn(StringBuilder sb, string role, string? content)
    {
        string body = content ?? string.Empty;
        if (role == "assistant")
        {
            sb.Append(DeepSeekAssistant).Append(StripThinkHistory(body)).Append(DeepSeekEos);
        }
        else
        {
            sb.Append(DeepSeekUser).Append(body);
        }
    }

    private static void AppendChatMlTurn(StringBuilder sb, string role, string? content)
    {
        string body = content ?? string.Empty;
        if (role == "assistant")
            body = StripThinkHistory(body);
        else if (role == "tool")
        {
            sb.Append("<|im_start|>user\n<tool_response>\n").Append(body).Append("\n</tool_response><|im_end|>\n");
            return;
        }

        sb.Append("<|im_start|>").Append(role).Append('\n').Append(body).Append("<|im_end|>\n");
    }

    private static void AppendLlama3Turn(StringBuilder sb, string role, string? content)
    {
        sb.Append("<|start_header_id|>").Append(role).Append("<|end_header_id|>\n\n")
          .Append(content ?? string.Empty).Append("<|eot_id|>");
    }

    private static void AppendPlainTurn(StringBuilder sb, string role, string? content)
    {
        string label = role switch
        {
            "assistant" => "Assistant",
            "tool" => "Tool",
            _ => "User"
        };
        sb.Append(label).Append(": ").Append(content ?? string.Empty);
        sb.Append(role == "assistant" ? "\n\n" : "\n");
    }

    private void EncodeTextChunk(string chunk, List<int> ids)
    {
        if (_isByteLevelBpe)
        {
            foreach (Match m in Gpt2SplitRegex().Matches(chunk))
            {
                byte[] utf8 = Encoding.UTF8.GetBytes(m.Value);
                var word = new List<string>(utf8.Length);
                for (int i = 0; i < utf8.Length; i++)
                    word.Add(ByteToChar[utf8[i]].ToString());

                RunBpeMerges(word);
                for (int i = 0; i < word.Count; i++)
                {
                    if (_tokenToId.TryGetValue(word[i], out int tokId))
                    {
                        ids.Add(tokId);
                    }
                    else
                    {
                        foreach (byte b in Encoding.UTF8.GetBytes(word[i]))
                        {
                            string hexTok = $"<0x{b:X2}>";
                            if (_tokenToId.TryGetValue(hexTok, out int hexId))
                                ids.Add(hexId);
                        }
                    }
                }
            }
            return;
        }

        string normalized = chunk.Replace(' ', '▁');
        int pos = 0;
        while (pos < normalized.Length)
        {
            int bestLen = 0;
            int bestId = -1;
            float bestScore = float.NegativeInfinity;
            int maxLen = Math.Min(32, normalized.Length - pos);
            for (int len = maxLen; len >= 1; len--)
            {
                string sub = normalized.Substring(pos, len);
                if (_tokenToId.TryGetValue(sub, out int id))
                {
                    float sc = _scores != null && (uint)id < (uint)_scores.Length ? _scores[id] : len;
                    if (len > bestLen || (len == bestLen && sc > bestScore))
                    {
                        bestLen = len;
                        bestId = id;
                        bestScore = sc;
                        break;
                    }
                }
            }

            if (bestId >= 0)
            {
                ids.Add(bestId);
                pos += bestLen;
            }
            else
            {
                foreach (byte b in Encoding.UTF8.GetBytes(normalized[pos].ToString()))
                {
                    if (_tokenToId.TryGetValue($"<0x{b:X2}>", out int hexId))
                        ids.Add(hexId);
                }
                pos++;
            }
        }
    }

    private void RunBpeMerges(List<string> word)
    {
        while (word.Count >= 2)
        {
            int bestRank = int.MaxValue;
            int bestIdx = -1;
            for (int i = 0; i < word.Count - 1; i++)
            {
                string pair = $"{word[i]} {word[i + 1]}";
                if (_bpeRanks.TryGetValue(pair, out int rank) && rank < bestRank)
                {
                    bestRank = rank;
                    bestIdx = i;
                }
            }

            if (bestIdx < 0) break;
            word[bestIdx] = word[bestIdx] + word[bestIdx + 1];
            word.RemoveAt(bestIdx + 1);
        }
    }

    private void RegisterBuiltInSpecial(string token)
    {
        if (_tokenToId.TryGetValue(token, out int id))
            _specialTokens.TryAdd(token, id);
    }

    private void RegisterStop(string token)
    {
        if (_tokenToId.TryGetValue(token, out int id))
            _stopTokens.Add(id);
    }
}
