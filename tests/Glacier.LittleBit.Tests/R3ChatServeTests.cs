namespace Glacier.LittleBit.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.IO;
using Glacier.LittleBit.Runtime;
using Glacier.Quant.Kernels;
using Xunit;

public sealed class R3ChatServeTests
{
    private static SimpleBpeTokenizer CreateDeepSeekQwen3Tokenizer(bool includeChatTemplate)
    {
        var tokens = new string[151672];
        for (int i = 0; i < tokens.Length; i++)
            tokens[i] = $"t{i}";

        tokens[0] = "!";
        tokens[1] = "H";
        tokens[2] = "i";
        tokens[3] = "S";
        tokens[4] = "y";
        tokens[5] = "s";
        tokens[6] = "A";
        tokens[7] = "B";
        tokens[8] = "Hi";
        tokens[9] = "Sy";
        tokens[10] = "Sys";
        tokens[151643] = "<｜begin▁of▁sentence｜>";
        tokens[151644] = "<|im_start|>";
        tokens[151645] = "<｜end▁of▁sentence｜>";
        tokens[151667] = "<think>";
        tokens[151668] = "</think>";
        tokens[151669] = "<｜User｜>";
        tokens[151670] = "<｜Assistant｜>";

        var added = new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["<｜begin▁of▁sentence｜>"] = 151643,
            ["<|im_start|>"] = 151644,
            ["<｜end▁of▁sentence｜>"] = 151645,
            ["<think>"] = 151667,
            ["</think>"] = 151668,
            ["<｜User｜>"] = 151669,
            ["<｜Assistant｜>"] = 151670
        };

        var data = new GltbTokenizerData
        {
            Tokens = tokens,
            Merges = ["H i", "S y", "Sy s"],
            ModelType = "gpt2",
            AddedTokens = added,
            ChatTemplate = includeChatTemplate
                ? "{{ bos_token }}{{ ns.system_prompt }}<｜User｜>{{ message['content'] }}<｜Assistant｜>"
                : null,
            AddBosToken = false
        };

        var cfg = new GltbModelConfig
        {
            Architecture = GltbArchitecture.Qwen3,
            VocabSize = tokens.Length,
            BosTokenId = 151643,
            EosTokenIds = [151645]
        };

        return new SimpleBpeTokenizer(data, cfg);
    }

    private static SimpleBpeTokenizer CreateDeepSeekLlamaTokenizer(bool includeChatTemplate)
    {
        var tokens = new string[128020];
        for (int i = 0; i < tokens.Length; i++)
            tokens[i] = $"t{i}";

        tokens[1] = "H";
        tokens[2] = "i";
        tokens[3] = "B";
        tokens[4] = "y";
        tokens[5] = "e";
        tokens[128000] = "<｜begin▁of▁sentence｜>";
        tokens[128001] = "<｜end▁of▁sentence｜>";
        tokens[128006] = "<|start_header_id|>";
        tokens[128009] = "<|eot_id|>";
        tokens[128011] = "<｜User｜>";
        tokens[128012] = "<｜Assistant｜>";

        var added = new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["<｜begin▁of▁sentence｜>"] = 128000,
            ["<｜end▁of▁sentence｜>"] = 128001,
            ["<|start_header_id|>"] = 128006,
            ["<|eot_id|>"] = 128009,
            ["<｜User｜>"] = 128011,
            ["<｜Assistant｜>"] = 128012
        };

        var data = new GltbTokenizerData
        {
            Tokens = tokens,
            Merges = ["H i", "B y", "By e"],
            ModelType = "gpt2",
            AddedTokens = added,
            ChatTemplate = includeChatTemplate
                ? "{% if message['role'] == 'user' %}<｜User｜>{{ message['content'] }}{% endif %}<｜Assistant｜>"
                : null,
            AddBosToken = true
        };

        var cfg = new GltbModelConfig
        {
            Architecture = GltbArchitecture.Llama,
            VocabSize = tokens.Length,
            BosTokenId = 128000,
            EosTokenIds = [128001]
        };

        return new SimpleBpeTokenizer(data, cfg);
    }

    private static SimpleBpeTokenizer CreateChatMlTokenizer()
    {
        var tokens = new string[64];
        for (int i = 0; i < tokens.Length; i++) tokens[i] = $"w{i}";
        tokens[0] = "<|endoftext|>";
        tokens[1] = "<|im_start|>";
        tokens[2] = "<|im_end|>";
        tokens[3] = "<think>";
        tokens[4] = "</think>";
        // Byte-level BPE single-char tokens for ASCII + UTF-8 bytes
        tokens[10] = "H";
        tokens[11] = "i";
        tokens[12] = "s";
        tokens[13] = "y";
        tokens[14] = "u";
        tokens[15] = "e";
        tokens[16] = "r";
        tokens[17] = "a";
        tokens[18] = "t";
        tokens[19] = "n";
        tokens[20] = "m";
        tokens[21] = "o";
        tokens[22] = "Ċ"; // '\n' in GPT-2 byte-to-char
        tokens[23] = "ð"; // 0xF0
        tokens[24] = "Ł"; // 0x9F (U+0141)
        tokens[25] = "ĺ"; // 0x98 (U+013A? Let's test via actual Tokenizer mapping)

        var added = new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["<|endoftext|>"] = 0,
            ["<|im_start|>"] = 1,
            ["<|im_end|>"] = 2,
            ["<think>"] = 3,
            ["</think>"] = 4
        };

        return new SimpleBpeTokenizer(
            new GltbTokenizerData
            {
                Tokens = tokens,
                Merges = ["H i"],
                ModelType = "gpt2",
                AddedTokens = added,
                ChatTemplate = "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n",
                AddBosToken = false
            },
            new GltbModelConfig
            {
                Architecture = GltbArchitecture.Qwen3,
                VocabSize = tokens.Length,
                BosTokenId = 0,
                EosTokenIds = [2, 0]
            });
    }

    private static SimpleBpeTokenizer CreateLlama3Tokenizer()
    {
        var tokens = new string[32];
        for (int i = 0; i < tokens.Length; i++) tokens[i] = $"l{i}";
        tokens[0] = "<|begin_of_text|>";
        tokens[1] = "<|end_of_text|>";
        tokens[2] = "<|start_header_id|>";
        tokens[3] = "<|end_header_id|>";
        tokens[4] = "<|eot_id|>";

        var added = new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["<|begin_of_text|>"] = 0,
            ["<|end_of_text|>"] = 1,
            ["<|start_header_id|>"] = 2,
            ["<|end_header_id|>"] = 3,
            ["<|eot_id|>"] = 4
        };

        return new SimpleBpeTokenizer(
            new GltbTokenizerData
            {
                Tokens = tokens,
                Merges = [],
                ModelType = "gpt2",
                AddedTokens = added,
                ChatTemplate = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n",
                AddBosToken = false
            },
            new GltbModelConfig
            {
                Architecture = GltbArchitecture.Llama,
                VocabSize = tokens.Length,
                BosTokenId = 0,
                EosTokenIds = [4, 1]
            });
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void DeepSeekR1_Qwen3_Beats_ChatMl_Collision(bool includeChatTemplate)
    {
        var tok = CreateDeepSeekQwen3Tokenizer(includeChatTemplate);

        Assert.Equal(ChatTemplateKind.DeepSeekR1, tok.TemplateKind);
        string prompt = tok.FormatChatPrompt("Hi", "Sys");
        Assert.Equal("<｜begin▁of▁sentence｜>Sys<｜User｜>Hi<｜Assistant｜>", prompt);
        Assert.DoesNotContain("<|im_start|>", prompt);

        int[] ids = tok.Encode(prompt);
        Assert.Equal([151643, 10, 151669, 8, 151670], ids);
        Assert.True(tok.IsStopToken(151645));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void DeepSeekR1_Llama_Beats_Llama3_Collision_And_Deduplicates_Bos(bool includeChatTemplate)
    {
        var tok = CreateDeepSeekLlamaTokenizer(includeChatTemplate);

        Assert.Equal(ChatTemplateKind.DeepSeekR1, tok.TemplateKind);
        string prompt = tok.FormatChatPrompt("Hi", "Sys");
        Assert.Equal("<｜begin▁of▁sentence｜>Sys<｜User｜>Hi<｜Assistant｜>", prompt);

        int[] ids = tok.Encode(prompt);
        Assert.Equal(128000, ids[0]);
        Assert.NotEqual(128000, ids[1]); // No double BOS even with AddBosToken=true
        Assert.True(tok.IsStopToken(128001));

        string delta = tok.FormatChatTurnDelta([new ChatMessage("user", "Bye")]);
        Assert.Equal("<｜end▁of▁sentence｜><｜User｜>Bye<｜Assistant｜>", delta);
        int[] deltaIds = tok.Encode(delta, prependBos: false);
        Assert.DoesNotContain(128000, deltaIds);
        Assert.Equal(128001, deltaIds[0]);
    }

    [Fact]
    public void ChatMl_Llama3_And_Plain_Templates_Are_Detected_And_Formatted()
    {
        var chatMl = CreateChatMlTokenizer();
        Assert.Equal(ChatTemplateKind.ChatML, chatMl.TemplateKind);
        Assert.Equal(
            "<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
            chatMl.FormatChatPrompt("Hi", "Sys"));

        var llama3 = CreateLlama3Tokenizer();
        Assert.Equal(ChatTemplateKind.Llama3, llama3.TemplateKind);
        Assert.Equal(
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
            llama3.FormatChatPrompt("Hi"));

        var plain = new SimpleBpeTokenizer(
            new GltbTokenizerData { Tokens = ["a", "b"], ModelType = "llama" },
            new GltbModelConfig { VocabSize = 2 });
        Assert.Equal(ChatTemplateKind.Plain, plain.TemplateKind);
        Assert.Equal("Sys\n\nHi", plain.FormatChatPrompt("Hi", "Sys"));
        Assert.Equal("Sys\n\nUser: Hi\nAssistant: Yo\n\nUser: Next\nAssistant: ",
            plain.FormatChatMessages([
                new ChatMessage("system", "Sys"),
                new ChatMessage("user", "Hi"),
                new ChatMessage("assistant", "Yo"),
                new ChatMessage("user", "Next")
            ]));
    }

    [Fact]
    public void FormatChatMessages_Strips_Think_From_History_And_Delta_Matches_MultiTurn()
    {
        var tok = CreateDeepSeekQwen3Tokenizer(includeChatTemplate: true);
        string full = tok.FormatChatMessages([
            new ChatMessage("system", "Sys"),
            new ChatMessage("user", "Hi"),
            new ChatMessage("assistant", "<think>secret</think>\nA"),
            new ChatMessage("user", "B")
        ]);
        Assert.Equal(
            "<｜begin▁of▁sentence｜>Sys<｜User｜>Hi<｜Assistant｜>A<｜end▁of▁sentence｜><｜User｜>B<｜Assistant｜>",
            full);

        string turn1 = tok.FormatChatMessages([
            new ChatMessage("system", "Sys"),
            new ChatMessage("user", "Hi")
        ]);
        string delta = tok.FormatChatTurnDelta([new ChatMessage("user", "B")]);
        Assert.Equal(full, turn1 + "A" + delta);
    }

    [Fact]
    public void DecodeTokenIncremental_Preserves_MultiByte_Utf8_And_Think_Tags()
    {
        // Build byte-level BPE mapping for "😀" (F0 9F 98 80) split into 2 tokens + <think> + </think> + EOS
        string bpeChar(byte b)
        {
            // Construct GPT-2 char for raw bytes >= 0x80 via SimpleBpeTokenizer's own static encoding isn't public,
            // so map ASCII chars + UTF-8 via <0xNN> hex tokens or standard ISO-8859-1 printable range.
            // Wait: 0xC3 0xA9 ('é') in GPT-2 byte-to-char maps 0xC3 -> 'Ã' (195) and 0xA9 -> '©' (169) directly!
            return ((char)b).ToString();
        }

        string[] tokens =
        [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            bpeChar(0xC3), // first byte of UTF-8 'é' (C3 A9)
            bpeChar(0xA9), // second byte of UTF-8 'é'
            "o",
            "k"
        ];

        var tok = new SimpleBpeTokenizer(
            new GltbTokenizerData
            {
                Tokens = tokens,
                Merges = ["o k"],
                ModelType = "gpt2",
                AddedTokens = new Dictionary<string, int>(StringComparer.Ordinal)
                {
                    ["<|endoftext|>"] = 0,
                    ["<|im_start|>"] = 1,
                    ["<|im_end|>"] = 2,
                    ["<think>"] = 3,
                    ["</think>"] = 4
                }
            },
            new GltbModelConfig
            {
                VocabSize = tokens.Length,
                BosTokenId = 0,
                EosTokenIds = [2, 0]
            });

        Decoder dec = Encoding.UTF8.GetDecoder();
        var sb = new StringBuilder();
        sb.Append(tok.DecodeTokenIncremental(3, dec)); // <think>
        sb.Append(tok.DecodeTokenIncremental(5, dec)); // 0xC3 (buffered)
        Assert.Equal("<think>", sb.ToString());        // No premature \uFFFD!
        sb.Append(tok.DecodeTokenIncremental(6, dec)); // 0xA9 -> completes 'é'
        sb.Append(tok.DecodeTokenIncremental(4, dec)); // </think>
        sb.Append(tok.DecodeTokenIncremental(7, dec)); // o
        sb.Append(tok.DecodeTokenIncremental(8, dec)); // k
        sb.Append(tok.DecodeTokenIncremental(2, dec)); // <|im_end|> (omitted)
        sb.Append(SimpleBpeTokenizer.FlushUtf8Decoder(dec));

        Assert.Equal("<think>é</think>ok", sb.ToString());
    }

    [Fact]
    public void GltbChatSession_Reuses_Kv_Across_Turns_Rewinds_Handles_MaxTokens_And_StopStrings()
    {
        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_r3_test_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinySyntheticGltb(tempPath);
            // Scripted greedy output tokens:
            // Turn 1: emits "a" (5), "b" (6), EOS (2)
            // Turn 2 (prefill delta): emits "c" (7), "d" (8), "e" (9) (stops at MaxTokens=2 => emits "c", "d", pending="d")
            // Turn 3 (continuation after MaxTokens): forwards pending "d" + Turn 3 delta, emits "e" (9), EOS (2)
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [5, 6, 2, 7, 8, 9, 2]);
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);
            var session = new GltbChatSession(runner, systemPrompt: "S");

            // Turn 1
            var t1 = session.SendUserMessage("U", new ChatGenerationOptions { MaxTokens = 8, RepetitionPenalty = 1.0f });
            Assert.Equal("ab", t1.Text);
            Assert.Equal("stop", t1.Stats.FinishReason);
            Assert.Equal(0, t1.Stats.ReusedKvTokens);
            int turn1KvEnd = session.CurrentKvPos;
            Assert.True(turn1KvEnd > 0);
            var firstPrefill = Assert.Single(backend.PrefillCalls);
            Assert.Equal(0, firstPrefill.StartPos);

            // Turn 2 with MaxTokens = 2 (leaves 2nd token pending, unforwarded)
            var t2 = session.SendUserMessage("V", new ChatGenerationOptions { MaxTokens = 2, RepetitionPenalty = 1.0f });
            Assert.Equal("cd", t2.Text);
            Assert.Equal("length", t2.Stats.FinishReason);
            Assert.Equal(turn1KvEnd, t2.Stats.ReusedKvTokens);
            Assert.Equal(2, backend.PrefillCalls.Count);
            Assert.Equal(turn1KvEnd, backend.PrefillCalls[1].StartPos);
            Assert.True(t2.Stats.PromptTokensEvaluated < t2.Stats.TotalPromptTokens);

            // Turn 3 continues from Turn 2 (must include pending token 'd' in prefill delta!)
            int turn2KvEnd = session.CurrentKvPos;
            var t3 = session.SendUserMessage("W", new ChatGenerationOptions { MaxTokens = 8, RepetitionPenalty = 1.0f });
            Assert.Equal("e", t3.Text);
            Assert.Equal(turn2KvEnd, t3.Stats.ReusedKvTokens);
            Assert.Equal(8, backend.PrefillCalls[2].TokenIds[0]); // pending 'd' token (id=8)

            // Rewind via CompleteMessages editing Turn 2's user message ("V" -> "X")
            backend.ResetScript([7, 2]);
            var editMsgs = new List<ChatMessage>
            {
                new("system", "S"),
                new("user", "U"),
                new("assistant", "ab"),
                new("user", "X")
            };
            var tEdit = session.CompleteMessages(editMsgs, new ChatGenerationOptions { MaxTokens = 8, RepetitionPenalty = 1.0f });
            Assert.Equal("c", tEdit.Text);
            Assert.Equal(turn1KvEnd, tEdit.Stats.ReusedKvTokens);
            Assert.Equal(turn1KvEnd, backend.PrefillCalls[3].StartPos);

            // StopStrings holdback + truncation
            backend.ResetScript([5, 6, 7, 2]); // "abc"
            var tStop = session.CompleteMessages(
                [new ChatMessage("system", "S"), new ChatMessage("user", "U")],
                new ChatGenerationOptions { MaxTokens = 8, RepetitionPenalty = 1.0f, StopStrings = ["bc"] });
            Assert.Equal("a", tStop.Text);
            Assert.Equal("stop", tStop.Stats.FinishReason);

            // Reset clears KV position back to 0
            session.Reset();
            Assert.Equal(0, session.CurrentKvPos);
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }


    [Fact]
    public void GltbChatSession_RewindAfterMaxTokens_PreservesPendingTokenAtMessageBoundary()
    {
        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_r3_rewind_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinySyntheticGltb(tempPath);

            // Turn 1 (MaxTokens=3): emits "a" (5), "b" (6), "c" (7); token 7 is pending.
            // Turn 2 (MaxTokens=2): forwards pending 7 + Turn 2 delta, emits "d" (8), "e" (9); token 9 is pending.
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [5, 6, 7, 8, 9]);
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);
            var session = new GltbChatSession(runner, systemPrompt: "S");

            var t1 = session.SendUserMessage("U", new ChatGenerationOptions { MaxTokens = 3, RepetitionPenalty = 1.0f });
            Assert.Equal("abc", t1.Text);
            Assert.Equal("length", t1.Stats.FinishReason);
            int turn1KvBeforePending = session.CurrentKvPos;

            var t2 = session.SendUserMessage("V", new ChatGenerationOptions { MaxTokens = 2, RepetitionPenalty = 1.0f });
            Assert.Equal("de", t2.Text);
            Assert.Equal(turn1KvBeforePending, t2.Stats.ReusedKvTokens);
            Assert.Equal(7, backend.PrefillCalls[1].TokenIds[0]); // pending 'c' (id=7) forwarded at pos=turn1KvBeforePending

            // Branch rewind: edit Turn 2 ("V" -> "X"). Must preserve token 7 ('c') in KV prefix!
            backend.ResetScript([5, 2]);
            var rewindMessages = new List<ChatMessage>
            {
                new("system", "S"),
                new("user", "U"),
                new("assistant", "abc"),
                new("user", "X")
            };
            var tRewind = session.CompleteMessages(rewindMessages, new ChatGenerationOptions { MaxTokens = 4, RepetitionPenalty = 1.0f });
            Assert.Equal("a", tRewind.Text);
            Assert.Equal(turn1KvBeforePending + 1, tRewind.Stats.ReusedKvTokens);
            Assert.Equal(turn1KvBeforePending + 1, backend.PrefillCalls[2].StartPos);

            int[] rewindPrefix = session.CachedTokenIds.Slice(0, tRewind.Stats.TotalPromptTokens).ToArray();
            Assert.Equal(7, rewindPrefix[turn1KvBeforePending]);

            // Compare exact prompt token sequence against a fresh session
            var freshBackend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [5, 2]);
            using var freshRunner = GltbGpuRunner.Load(tempPath, freshBackend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);
            var freshSession = new GltbChatSession(freshRunner, systemPrompt: "S");
            var tFresh = freshSession.CompleteMessages(rewindMessages, new ChatGenerationOptions { MaxTokens = 4, RepetitionPenalty = 1.0f });
            int[] freshPrefix = freshSession.CachedTokenIds.Slice(0, tFresh.Stats.TotalPromptTokens).ToArray();

            Assert.Equal(freshPrefix.Length, tRewind.Stats.TotalPromptTokens);
            Assert.Equal(freshPrefix, rewindPrefix);
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }


    [Fact]
    public async Task OpenAiServer_Loopback_RejectsMissingContent_HandlesSseOverflow_AndStreamsDone()
    {
        Assembly cliAsm = LoadCliAssembly();
        Type serverType = cliAsm.GetType("Glacier.LittleBit.Cli.OpenAiServer", throwOnError: true)!;

        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_r3_srv_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinySyntheticGltb(tempPath);
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [5, 6, 2]);
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);
            var session = new GltbChatSession(runner, systemPrompt: null);

            using var server = (IDisposable)Activator.CreateInstance(
                serverType,
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic,
                binder: null,
                args: [session, "test-model", "127.0.0.1", 0, 16],
                culture: null)!;

            serverType.GetMethod("Start", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, null);
            int port = (int)serverType.GetProperty("BoundPort", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.GetValue(server)!;

            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(15));
            var runTask = (Task)serverType.GetMethod("RunAsync", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, [cts.Token])!;

            using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}") };

            // 1. Missing 'content' field must return 400 BadRequest (invalid_messages)
            using (var respMissing = await http.PostAsync(
                "/v1/chat/completions",
                new StringContent("{\"messages\":[{\"role\":\"user\"}]}", Encoding.UTF8, "application/json"),
                cts.Token))
            {
                Assert.Equal(HttpStatusCode.BadRequest, respMissing.StatusCode);
                string body = await respMissing.Content.ReadAsStringAsync(cts.Token);
                using var doc = JsonDocument.Parse(body);
                Assert.Equal("invalid_messages", doc.RootElement.GetProperty("error").GetProperty("code").GetString());
            }

            // 2. stream: true context overflow must return clean 400 JSON (NOT 200 OK chunked stream)
            string longContent = string.Join(' ', Enumerable.Repeat("U", 80));
            string overflowPayload = $"{{\"stream\":true,\"max_tokens\":4,\"messages\":[{{\"role\":\"user\",\"content\":\"{longContent}\"}}]}}";
            using (var respOverflow = await http.PostAsync(
                "/v1/chat/completions",
                new StringContent(overflowPayload, Encoding.UTF8, "application/json"),
                cts.Token))
            {
                Assert.Equal(HttpStatusCode.BadRequest, respOverflow.StatusCode);
                string body = await respOverflow.Content.ReadAsStringAsync(cts.Token);
                using var doc = JsonDocument.Parse(body);
                Assert.Equal("context_length_exceeded", doc.RootElement.GetProperty("error").GetProperty("code").GetString());
            }

            // 3. Valid stream: true request must still succeed after overflow with 200 OK SSE [DONE]
            using (var respStream = await http.PostAsync(
                "/v1/chat/completions",
                new StringContent("{\"stream\":true,\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}", Encoding.UTF8, "application/json"),
                cts.Token))
            {
                Assert.Equal(HttpStatusCode.OK, respStream.StatusCode);
                Assert.Equal("text/event-stream", respStream.Content.Headers.ContentType?.MediaType);
                string sseBody = await respStream.Content.ReadAsStringAsync(cts.Token);
                Assert.Contains("data: [DONE]", sseBody);
                Assert.Contains("\"role\":\"assistant\"", sseBody);
                Assert.Contains("\"content\":\"a\"", sseBody);
                Assert.Contains("\"content\":\"b\"", sseBody);
            }

            // 4. Invalid Content-Length framing must return 400 Bad Request
            using (var tcp = new TcpClient("127.0.0.1", port))
            await using (var net = tcp.GetStream())
            {
                byte[] badReq = Encoding.ASCII.GetBytes("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: -5\r\nConnection: close\r\n\r\n");
                await net.WriteAsync(badReq, cts.Token);
                await net.FlushAsync(cts.Token);
                using var sr = new StreamReader(net, Encoding.ASCII);
                string rawResp = await sr.ReadToEndAsync(cts.Token);
                Assert.StartsWith("HTTP/1.1 400 Bad Request", rawResp);
            }

            cts.Cancel();
            try { await runTask; } catch (OperationCanceledException) { }
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }


    [Theory]
    [InlineData("bench", "--bogus-flag-xyz")]
    [InlineData("run", "missing.gltb", "--bogus-flag-xyz")]
    [InlineData("chat", "missing.gltb", "--bogus-flag-xyz")]
    [InlineData("serve", "missing.gltb", "--bogus-flag-xyz")]
    [InlineData("inspect", "missing.gltb", "--bogus-flag-xyz")]
    [InlineData("convert", "--input", "a", "--output", "b", "--bogus-flag-xyz")]
    [InlineData("devices", "--bogus-flag-xyz")]
    [InlineData("--bogus-flag-xyz")]
    [InlineData("run", "missing.gltb", "--prompt")]
    [InlineData("bench", "--rows=abc")]
    [InlineData("encode", "in.gguf", "out.gltb", "--salient-method=bogus")]
    [InlineData("encode", "in.gguf", "out.gltb", "--salient-kind=fp8")]
    [InlineData("qat-train", "in.gguf", "ckpt", "--mode=bogus")]
    [InlineData("qat-train", "in.gguf", "ckpt", "--ste=bogus")]
    [InlineData("qat-train", "in.gguf", "ckpt", "--lr=-1")]
    [InlineData("qat-train", "in.gguf", "ckpt", "--kd-alpha=2")]
    [InlineData("eval", "in.gltb", "--ref-cache-mb=9999999999999")]
    [InlineData("eval", "in.gltb", "--source")]
    [InlineData("encode", "--bogus-flag-xyz")]
    [InlineData("qat-train", "--bogus-flag-xyz")]
    [InlineData("eval", "--bogus-flag-xyz")]
    public void Cli_Main_RejectsUnknownFlags_AndInvalidFlagValues(params string[] args)
    {
        Assembly cliAsm = LoadCliAssembly();
        Type programType = cliAsm.GetType("Glacier.LittleBit.Cli.Program", throwOnError: true)!;
        MethodInfo mainMethod = programType.GetMethod("Main", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)!;
        int exitCode = (int)mainMethod.Invoke(null, [args])!;
        Assert.NotEqual(0, exitCode);
    }

    // ==================== Tier 5 Adversarial Unit Tests (T5-U01 .. T5-U10) ====================

    [Fact]
    public async Task T5_U01_Serve_SystemPrompt_PrependedWhenClientOmitsSystem()
    {
        Assembly cliAsm = LoadCliAssembly();
        Type serverType = cliAsm.GetType("Glacier.LittleBit.Cli.OpenAiServer", throwOnError: true)!;

        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_t5_u01_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinySyntheticGltb(tempPath);
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [5, 2, 6, 2]);
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);
            var session = new GltbChatSession(runner, systemPrompt: "S");

            using var server = (IDisposable)Activator.CreateInstance(
                serverType,
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic,
                binder: null,
                args: [session, "test-model", "127.0.0.1", 0, 16],
                culture: null)!;

            serverType.GetMethod("Start", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, null);
            int port = (int)serverType.GetProperty("BoundPort", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.GetValue(server)!;

            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(15));
            var runTask = (Task)serverType.GetMethod("RunAsync", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, [cts.Token])!;

            using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}") };

            // 1. Client omits system -> session prepends configured system prompt "S" (token 3)
            using (var resp1 = await http.PostAsync(
                "/v1/chat/completions",
                new StringContent("{\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}", Encoding.UTF8, "application/json"),
                cts.Token))
            {
                Assert.Equal(HttpStatusCode.OK, resp1.StatusCode);
            }

            int[] expectedSysUser = runner.Tokenizer.Encode(
                runner.Tokenizer.FormatChatMessages([new ChatMessage("system", "S"), new ChatMessage("user", "U")], addGenerationPrompt: true));
            Assert.NotEmpty(backend.PrefillCalls);
            Assert.Equal(expectedSysUser, backend.PrefillCalls[0].TokenIds);
            Assert.Contains(3, backend.PrefillCalls[0].TokenIds); // "S"
            Assert.Contains(4, backend.PrefillCalls[0].TokenIds); // "U"

            // 2. Explicit system "X" (token 12) must NOT duplicate "S"
            using (var resp2 = await http.PostAsync(
                "/v1/chat/completions",
                new StringContent("{\"max_tokens\":4,\"messages\":[{\"role\":\"system\",\"content\":\"X\"},{\"role\":\"user\",\"content\":\"U\"}]}", Encoding.UTF8, "application/json"),
                cts.Token))
            {
                Assert.Equal(HttpStatusCode.OK, resp2.StatusCode);
            }

            int[] expectedExplicit = runner.Tokenizer.Encode(
                runner.Tokenizer.FormatChatMessages([new ChatMessage("system", "X"), new ChatMessage("user", "U")], addGenerationPrompt: true));
            Assert.Contains(12, expectedExplicit);
            Assert.DoesNotContain(3, expectedExplicit);
            // Token LCP may reuse <|im_start|> prefix (index 0..1), so verify suffix starts with "X" not "S"
            int[] lastPrefill = backend.PrefillCalls[^1].TokenIds;
            Assert.Contains(12, lastPrefill);
            Assert.DoesNotContain(3, lastPrefill);

            cts.Cancel();
            try { await runTask; } catch (OperationCanceledException) { }
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }


    [Fact]
    public async Task T5_U02_OpenAiServer_ShutdownWithInFlightInference_DrainsCleanlyWithoutDisposeCrash()
    {
        Assembly cliAsm = LoadCliAssembly();
        Type serverType = cliAsm.GetType("Glacier.LittleBit.Cli.OpenAiServer", throwOnError: true)!;

        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_t5_u02_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinySyntheticGltb(tempPath);
            using var entered = new ManualResetEventSlim(false);
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [5, 2])
            {
                OnDenseGemv = () =>
                {
                    entered.Set();
                    Thread.Sleep(200);
                }
            };
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);
            var session = new GltbChatSession(runner, systemPrompt: null);

            using var server = (IDisposable)Activator.CreateInstance(
                serverType,
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic,
                binder: null,
                args: [session, "test-model", "127.0.0.1", 0, 16],
                culture: null)!;

            serverType.GetMethod("Start", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, null);
            int port = (int)serverType.GetProperty("BoundPort", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.GetValue(server)!;

            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(15));
            var runTask = (Task)serverType.GetMethod("RunAsync", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, [cts.Token])!;

            using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}") };
            Task<HttpResponseMessage> postTask = http.PostAsync(
                "/v1/chat/completions",
                new StringContent("{\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}", Encoding.UTF8, "application/json"),
                CancellationToken.None);

            Assert.True(entered.Wait(TimeSpan.FromSeconds(5)), "In-flight request did not reach inference lock in time.");
            cts.Cancel();

            // RunAsync must wait for the in-flight request to finish before returning
            await runTask;
            using HttpResponseMessage resp = await postTask.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }


    [Fact]
    public void T5_U03_GltbChatSession_PlainTemplate_MultiTurnAndTrailingSystem_MatchesFreshFormat()
    {
        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_t5_u03_{Guid.NewGuid():N}.gltb");
        try
        {
            WritePlainSyntheticGltb(tempPath);
            var backendA = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [6, 2, 7, 2, 8, 2]);
            var backendB = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [7, 2]);
            var backendC = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [8, 2]);

            using var runnerA = GltbGpuRunner.Load(tempPath, backendA, ownsBackend: true, maxSeqLen: 128, KvCacheMode.Fp16);
            using var runnerB = GltbGpuRunner.Load(tempPath, backendB, ownsBackend: true, maxSeqLen: 128, KvCacheMode.Fp16);
            using var runnerC = GltbGpuRunner.Load(tempPath, backendC, ownsBackend: true, maxSeqLen: 128, KvCacheMode.Fp16);
            Assert.Equal(ChatTemplateKind.Plain, runnerA.Tokenizer.TemplateKind);

            var sessionA = new GltbChatSession(runnerA);
            var t1 = sessionA.SendUserMessage("U", new ChatGenerationOptions { MaxTokens = 4, Temperature = 0.0f });
            var t2 = sessionA.SendUserMessage("V", new ChatGenerationOptions { MaxTokens = 4, Temperature = 0.0f });

            var sessionB = new GltbChatSession(runnerB);
            var tFresh2 = sessionB.CompleteMessages([
                new ChatMessage("user", "U"),
                new ChatMessage("assistant", t1.Text),
                new ChatMessage("user", "V")
            ], new ChatGenerationOptions { MaxTokens = 4, Temperature = 0.0f });

            int[] prefixA2 = sessionA.CachedTokenIds.Slice(0, t2.Stats.TotalPromptTokens).ToArray();
            int[] prefixB2 = sessionB.CachedTokenIds.Slice(0, tFresh2.Stats.TotalPromptTokens).ToArray();
            Assert.Equal(prefixB2, prefixA2);

            // Trailing system message in Plain must also fall back safely and match fresh FormatChatMessages
            ChatMessage[] trailingSysMsgs =
            [
                new ChatMessage("user", "U"),
                new ChatMessage("assistant", t1.Text),
                new ChatMessage("system", "S"),
                new ChatMessage("user", "V")
            ];
            var t3 = sessionA.CompleteMessages(trailingSysMsgs, new ChatGenerationOptions { MaxTokens = 4, Temperature = 0.0f });
            var sessionC = new GltbChatSession(runnerC);
            var tFresh3 = sessionC.CompleteMessages(trailingSysMsgs, new ChatGenerationOptions { MaxTokens = 4, Temperature = 0.0f });

            int[] prefixA3 = sessionA.CachedTokenIds.Slice(0, t3.Stats.TotalPromptTokens).ToArray();
            int[] prefixC3 = sessionC.CachedTokenIds.Slice(0, tFresh3.Stats.TotalPromptTokens).ToArray();
            Assert.Equal(prefixC3, prefixA3);
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }


    [Fact]
    public void T5_U04_SimpleBpeTokenizer_Gpt2EmptyMerges_RoundTripsSpacesAndBytes()
    {
        var tokData = new GltbTokenizerData
        {
            Tokens = ["<|endoftext|>", "a", "b", "\u0120", "\u2581"],
            Merges = [],
            ModelType = "gpt2",
            AddedTokens = new Dictionary<string, int>(StringComparer.Ordinal) { ["<|endoftext|>"] = 0 }
        };
        var tok = new SimpleBpeTokenizer(tokData, new GltbModelConfig());
        int[] ids = tok.Encode("a b", prependBos: false);
        Assert.Contains(3, ids); // '\u0120' (Ġ)
        Assert.DoesNotContain(4, ids); // '\u2581' (▁)
        Assert.Equal("a b", tok.Decode(ids));
    }

    [Fact]
    public void T5_U05_GltbGpuRunner_Generate_MaxTokensOverflow_And_StreamingUtf8Parity()
    {
        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_t5_u05_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinyUtf8SyntheticGltb(tempPath);
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [7, 2, 5, 6, 2]);
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 32, KvCacheMode.Fp16);

            // 1. int.MaxValue MaxTokens must clamp cleanly without OverflowException
            var (tMax, _) = runner.Generate("U", new GenerationOptions { MaxTokens = int.MaxValue, Temperature = 0.0f });
            Assert.Equal("a", tMax);

            // 2. Multi-byte UTF-8 split tokens (0xC3 + 0xA9 -> "é") must stream cleanly without '\uFFFD'
            var streamed = new List<string>();
            var (text, _) = runner.Generate("U", new GenerationOptions { MaxTokens = 8, Temperature = 0.0f }, s => streamed.Add(s));
            string joined = string.Concat(streamed);
            Assert.Equal("\u00E9", text);
            Assert.Equal("\u00E9", joined);
            Assert.DoesNotContain("\uFFFD", joined);
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }


    [Fact]
    public void T5_U06_GltbChatSession_ShouldContinueAbort_PreservesCacheAndRespectsCancellation()
    {
        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_t5_u06_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinySyntheticGltb(tempPath);
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [5, 5, 2, 5, 6, 7, 2]);
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);
            var session = new GltbChatSession(runner);

            // 1. Immediate abort at step 0 must NOT commit empty assistant("") to _cachedMessages
            var aborted = session.CompleteMessages(
                [new ChatMessage("user", "U")],
                new ChatGenerationOptions { MaxTokens = 4, Temperature = 0.0f },
                shouldContinue: () => false);
            Assert.Equal(string.Empty, aborted.Text);
            Assert.Equal(0, aborted.Stats.GeneratedTokens);

            // Subsequent request with same user prompt must still produce full response (not match empty assistant)
            var recovered = session.CompleteMessages(
                [new ChatMessage("user", "U")],
                new ChatGenerationOptions { MaxTokens = 4, Temperature = 0.0f });
            Assert.Equal("a", recovered.Text);

            // 2. Abort mid-stream with StopStrings holdback must NOT emit held-back text after shouldContinue returns false
            session.Reset();
            int checkCalls = 0;
            bool stopped = false;
            bool emittedAfterStop = false;
            var chunks = new List<string>();
            session.CompleteMessages(
                [new ChatMessage("user", "U")],
                new ChatGenerationOptions { MaxTokens = 8, Temperature = 0.0f, StopStrings = ["XY"] },
                onTokenText: s =>
                {
                    if (stopped) emittedAfterStop = true;
                    chunks.Add(s);
                },
                shouldContinue: () =>
                {
                    bool ok = ++checkCalls <= 2; // allows step 0 ('a'), step 1 check -> step 1 ('b'), then aborts before step 2
                    if (!ok) stopped = true;
                    return ok;
                });

            Assert.True(stopped);
            Assert.False(emittedAfterStop, "Held-back onTokenText must not be emitted after shouldContinue() returned false.");
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }


    [Fact]
    public void T5_U07_GltbGpuRunner_SampleNextToken_HandlesInfinityAndNaNLogits()
    {
        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_t5_u07_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinySyntheticGltb(tempPath);
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [2]);
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 32, KvCacheMode.Fp16);

            foreach (int topK in new[] { 2, 3 })
            {
                for (int seed = 0; seed < 10; seed++)
                {
                    var rng = new Random(seed);
                    int tokPosInf = runner.SampleNextToken(
                        [float.PositiveInfinity, float.PositiveInfinity, 0.0f],
                        temperature: 1.0f, topP: 0.9f, topK: topK, repetitionPenalty: 1.0f,
                        history: [], rng: rng);
                    Assert.InRange(tokPosInf, 0, 1);

                    int tokNegInf = runner.SampleNextToken(
                        [float.NegativeInfinity, float.NegativeInfinity, float.NegativeInfinity],
                        temperature: 1.0f, topP: 0.9f, topK: topK, repetitionPenalty: 1.0f,
                        history: [], rng: rng);
                    Assert.InRange(tokNegInf, 0, 2);

                    int tokNaN = runner.SampleNextToken(
                        [float.NaN, 1.0f, 2.0f],
                        temperature: 1.0f, topP: 0.9f, topK: topK, repetitionPenalty: 1.0f,
                        history: [], rng: rng);
                    Assert.InRange(tokNaN, 1, 2);
                }
            }
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }


    [Fact]
    public void T5_U08_Cli_ArgParser_DoesNotConfuseFlagValuesWithFlags()
    {
        Assembly cliAsm = LoadCliAssembly();
        Type programType = cliAsm.GetType("Glacier.LittleBit.Cli.Program", throwOnError: true)!;
        MethodInfo mainMethod = programType.GetMethod("Main", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)!;

        // "--prompt --help" must NOT trigger usage and return 0; must attempt to open missing_xyz.gltb and return 1
        int rcHelpVal = (int)mainMethod.Invoke(null, [new[] { "run", "missing_xyz.gltb", "--prompt", "--help" }])!;
        Assert.NotEqual(0, rcHelpVal);

        // "--system --prompt --prompt hello" must consume "--prompt" as value of "--system"
        int rcFlagVal = (int)mainMethod.Invoke(null, [new[] { "run", "missing_xyz.gltb", "--system", "--prompt", "--prompt", "hello" }])!;
        Assert.NotEqual(0, rcFlagVal);

        // Verify GetArg directly resolves "--prompt" -> "hello" and "--system" -> "--prompt"
        MethodInfo getArg = programType.GetMethod("GetArg", BindingFlags.Static | BindingFlags.NonPublic)!;
        string? pVal = (string?)getArg.Invoke(null, [new[] { "--system", "--prompt", "--prompt", "hello" }, "--prompt", "-p", null]);
        string? sVal = (string?)getArg.Invoke(null, [new[] { "--system", "--prompt", "--prompt", "hello" }, "--system", null, null]);
        Assert.Equal("hello", pVal);
        Assert.Equal("--prompt", sVal);
    }

    [Fact]
    public async Task T5_U09_OpenAiServer_HttpFraming_Chunked_Concurrent_And_Validation()
    {
        Assembly cliAsm = LoadCliAssembly();
        Type serverType = cliAsm.GetType("Glacier.LittleBit.Cli.OpenAiServer", throwOnError: true)!;

        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_t5_u09_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinySyntheticGltb(tempPath);
            var scripted = new List<int>();
            for (int i = 0; i < 20; i++) { scripted.Add(5); scripted.Add(6); scripted.Add(2); }
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: scripted);
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);
            var session = new GltbChatSession(runner);

            using var server = (IDisposable)Activator.CreateInstance(
                serverType,
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic,
                binder: null,
                args: [session, "test-model", "127.0.0.1", 0, 16],
                culture: null)!;

            serverType.GetMethod("Start", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, null);
            int port = (int)serverType.GetProperty("BoundPort", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.GetValue(server)!;

            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(20));
            var runTask = (Task)serverType.GetMethod("RunAsync", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, [cts.Token])!;
            using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}") };

            // 1. Duplicate conflicting Content-Length, signed Content-Length: +58, and simultaneous TE + CL -> 400
            foreach (string rawReq in new[]
            {
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 999\r\nContent-Length: 58\r\nConnection: close\r\n\r\n",
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: +58\r\nConnection: close\r\n\r\n",
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 999\r\nConnection: close\r\n\r\n"
            })
            {
                using var tcp = new TcpClient("127.0.0.1", port);
                await using var net = tcp.GetStream();
                await net.WriteAsync(Encoding.ASCII.GetBytes(rawReq), cts.Token);
                await net.FlushAsync(cts.Token);
                using var sr = new StreamReader(net, Encoding.ASCII);
                string rawResp = await sr.ReadToEndAsync(cts.Token);
                Assert.StartsWith("HTTP/1.1 400 Bad Request", rawResp);
            }

            // 2. Chunked + Expect: 100-continue -> 100 Continue + 200 OK
            using (var tcp = new TcpClient("127.0.0.1", port))
            await using (var net = tcp.GetStream())
            {
                string json = "{\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}";
                string hdr = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nExpect: 100-continue\r\nConnection: close\r\n\r\n";
                await net.WriteAsync(Encoding.ASCII.GetBytes(hdr), cts.Token);
                await net.FlushAsync(cts.Token);
                string chunkPayload = $"{json.Length:x}\r\n{json}\r\n0\r\n\r\n";
                await net.WriteAsync(Encoding.ASCII.GetBytes(chunkPayload), cts.Token);
                await net.FlushAsync(cts.Token);
                using var sr = new StreamReader(net, Encoding.UTF8);
                string fullResp = await sr.ReadToEndAsync(cts.Token);
                Assert.Contains("HTTP/1.1 100 Continue", fullResp);
                Assert.Contains("HTTP/1.1 200 OK", fullResp);
            }

            // 3. OPTIONS CORS preflight -> 204 No Content
            using (var optReq = new HttpRequestMessage(HttpMethod.Options, "/v1/chat/completions"))
            using (var optResp = await http.SendAsync(optReq, cts.Token))
                Assert.Equal(HttpStatusCode.NoContent, optResp.StatusCode);

            // 4. Invalid sampling parameters -> 400 invalid_parameter
            foreach (string badBody in new[]
            {
                "{\"max_tokens\":0,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}",
                "{\"temperature\":-1,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}",
                "{\"top_p\":0,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}",
                "{\"top_k\":-1,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}",
                "{\"repetition_penalty\":0,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}",
                "{\"stop\":123,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}"
            })
            {
                using var badResp = await http.PostAsync("/v1/chat/completions", new StringContent(badBody, Encoding.UTF8, "application/json"), cts.Token);
                Assert.Equal(HttpStatusCode.BadRequest, badResp.StatusCode);
                string body = await badResp.Content.ReadAsStringAsync(cts.Token);
                Assert.Contains("invalid_parameter", body);
            }

            // 5. stream: true + include_usage + stop: ["b"]
            using (var sResp = await http.PostAsync(
                "/v1/chat/completions",
                new StringContent("{\"stream\":true,\"stream_options\":{\"include_usage\":true},\"stop\":[\"b\"],\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}", Encoding.UTF8, "application/json"),
                cts.Token))
            {
                Assert.Equal(HttpStatusCode.OK, sResp.StatusCode);
                string sse = await sResp.Content.ReadAsStringAsync(cts.Token);
                Assert.Contains("\"usage\"", sse);
                Assert.Contains("\"content\":\"a\"", sse);
                Assert.DoesNotContain("\"content\":\"b\"", sse);
            }

            // 6. 4 concurrent POST requests serialize cleanly via _inferenceLock
            Task<HttpResponseMessage>[] concTasks = Enumerable.Range(0, 4).Select(_ =>
                http.PostAsync("/v1/chat/completions",
                    new StringContent("{\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}", Encoding.UTF8, "application/json"),
                    cts.Token)).ToArray();
            HttpResponseMessage[] concResps = await Task.WhenAll(concTasks);
            foreach (var r in concResps)
            {
                Assert.Equal(HttpStatusCode.OK, r.StatusCode);
                r.Dispose();
            }

            cts.Cancel();
            try { await runTask; } catch (OperationCanceledException) { }
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }


    [Fact]
    public void T5_U10_GltbGpuRunner_PrefillTokens_MultiChunkBoundaryAndValidation()
    {
        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_t5_u10_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinySyntheticGltb(tempPath);
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [5, 2]);
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 128, KvCacheMode.Fp16);

            // Multi-chunk prefill with PrefillBatchSize + 1 (= 33) tokens hits batched chunk [0..31] + 1-token ForwardToken fallback at pos=32
            int[] tokens33 = Enumerable.Repeat(4, 33).ToArray();
            float[] logits = new float[runner.Config.VocabSize];
            runner.PrefillTokens(tokens33, startPos: 0, logits, computeLastLogits: true);
            Assert.Contains(32, backend.ForwardPositions);

            // Validation edge cases
            Assert.Throws<ArgumentException>(() => runner.PrefillTokens([], 0, logits, computeLastLogits: true));
            Assert.Throws<ArgumentOutOfRangeException>(() => runner.PrefillTokens([-1], 0, logits, computeLastLogits: true));
            Assert.Throws<ArgumentOutOfRangeException>(() => runner.PrefillTokens([999], 0, logits, computeLastLogits: true));
            Assert.Throws<ArgumentOutOfRangeException>(() => runner.PrefillTokens([4, 4], startPos: 127, logits, computeLastLogits: true));
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }

    [Fact]
    public async Task OpenAiServer_ApiKeyAuth_And_ConfigurableCors_EnforcedCorrectly()
    {
        Assembly cliAsm = LoadCliAssembly();
        Type serverType = cliAsm.GetType("Glacier.LittleBit.Cli.OpenAiServer", throwOnError: true)!;

        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_auth_cors_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinySyntheticGltb(tempPath);
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [5, 2, 6, 2]);
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);
            var session = new GltbChatSession(runner);

            string authValue = "test-auth-" + Guid.NewGuid().ToString("N");
            using var server = (IDisposable)Activator.CreateInstance(
                serverType,
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic,
                binder: null,
                args: [session, "test-model", "127.0.0.1", 0, 16, authValue, "https://allowed.example"],
                culture: null)!;

            serverType.GetMethod("Start", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, null);
            int port = (int)serverType.GetProperty("BoundPort", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.GetValue(server)!;

            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(15));
            var runTask = (Task)serverType.GetMethod("RunAsync", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, [cts.Token])!;
            using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}") };

            // 1. /health and OPTIONS remain open even with API key configured
            using (var health = await http.GetAsync("/health", cts.Token))
            {
                Assert.Equal(HttpStatusCode.OK, health.StatusCode);
                Assert.False(health.Headers.Contains("Access-Control-Allow-Origin"));
            }
            using (var optAllowed = new HttpRequestMessage(HttpMethod.Options, "/v1/chat/completions"))
            {
                optAllowed.Headers.Add("Origin", "https://allowed.example");
                using var optResp = await http.SendAsync(optAllowed, cts.Token);
                Assert.Equal(HttpStatusCode.NoContent, optResp.StatusCode);
                Assert.True(optResp.Headers.TryGetValues("Access-Control-Allow-Origin", out var origins));
                Assert.Contains("https://allowed.example", origins);
                Assert.Contains("Vary", optResp.Headers.Select(h => h.Key));
            }
            using (var optEvil = new HttpRequestMessage(HttpMethod.Options, "/v1/chat/completions"))
            {
                optEvil.Headers.Add("Origin", "https://evil.example");
                using var optResp = await http.SendAsync(optEvil, cts.Token);
                Assert.Equal(HttpStatusCode.NoContent, optResp.StatusCode);
                Assert.False(optResp.Headers.Contains("Access-Control-Allow-Origin"));
            }

            // 2. Missing or invalid input (different length and same length) -> 401
            foreach (string? badHeader in new[] { null, "short", "test-auth-00000000000000000000000X" })
            {
                using var reqModels = new HttpRequestMessage(HttpMethod.Get, "/v1/models");
                if (badHeader != null)
                    reqModels.Headers.Add("Authorization", $"Bearer {badHeader}");
                using var respModels = await http.SendAsync(reqModels, cts.Token);
                Assert.Equal(HttpStatusCode.Unauthorized, respModels.StatusCode);
                string body = await respModels.Content.ReadAsStringAsync(cts.Token);
                Assert.Contains("invalid_api_key", body);

                using var reqChat = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions")
                {
                    Content = new StringContent("{\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}", Encoding.UTF8, "application/json")
                };
                if (badHeader != null)
                    reqChat.Headers.Add("X-API-Key", badHeader);
                using var respChat = await http.SendAsync(reqChat, cts.Token);
                Assert.Equal(HttpStatusCode.Unauthorized, respChat.StatusCode);
            }

            // 3. Valid Bearer and valid X-API-Key -> 200
            using (var okModels = new HttpRequestMessage(HttpMethod.Get, "/v1/models"))
            {
                okModels.Headers.Add("Authorization", $"Bearer {authValue}");
                using var resp = await http.SendAsync(okModels, cts.Token);
                Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
            }
            using (var okChat = new HttpRequestMessage(HttpMethod.Post, "/v1/chat/completions")
            {
                Content = new StringContent("{\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}", Encoding.UTF8, "application/json")
            })
            {
                okChat.Headers.Add("X-API-Key", authValue);
                using var resp = await http.SendAsync(okChat, cts.Token);
                Assert.Equal(HttpStatusCode.OK, resp.StatusCode);
            }

            cts.Cancel();
            try { await runTask; } catch (OperationCanceledException) { }
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }

    [Fact]
    public async Task OpenAiServer_HttpFraming_RejectsSlowloris_OversizedHeaders_HeaderWhitespace_AndUnsupportedTe()
    {
        Assembly cliAsm = LoadCliAssembly();
        Type serverType = cliAsm.GetType("Glacier.LittleBit.Cli.OpenAiServer", throwOnError: true)!;

        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_framing_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinySyntheticGltb(tempPath);
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [5, 2]);
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);
            var session = new GltbChatSession(runner);

            using var server = (IDisposable)Activator.CreateInstance(
                serverType,
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic,
                binder: null,
                args: [session, "test-model", "127.0.0.1", 0, 16],
                culture: null)!;

            // Tighten cumulative HeaderReadTimeout for deterministic Slowloris test
            serverType.GetProperty("HeaderReadTimeout", BindingFlags.Instance | BindingFlags.NonPublic)!
                .SetValue(server, TimeSpan.FromMilliseconds(250));

            serverType.GetMethod("Start", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, null);
            int port = (int)serverType.GetProperty("BoundPort", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.GetValue(server)!;

            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(15));
            var runTask = (Task)serverType.GetMethod("RunAsync", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, [cts.Token])!;

            // 1. Slowloris cumulative header timeout -> 408 Request Timeout
            using (var tcp = new TcpClient("127.0.0.1", port))
            await using (var net = tcp.GetStream())
            {
                await net.WriteAsync(Encoding.ASCII.GetBytes("GET /health HTTP/1.1\r\n"), cts.Token);
                await net.FlushAsync(cts.Token);
                await Task.Delay(100, cts.Token);
                await net.WriteAsync(Encoding.ASCII.GetBytes("Host: 127.0.0.1\r\n"), cts.Token);
                await net.FlushAsync(cts.Token);
                using var sr = new StreamReader(net, Encoding.ASCII);
                string resp = await sr.ReadToEndAsync(cts.Token);
                Assert.StartsWith("HTTP/1.1 408 Request Timeout", resp);
            }

            // 2. >64 KB header block -> 431 Request Header Fields Too Large
            using (var tcp = new TcpClient("127.0.0.1", port))
            await using (var net = tcp.GetStream())
            {
                string bigVal = new string('A', 66 * 1024);
                string bigReq = $"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: {bigVal}\r\nConnection: close\r\n\r\n";
                await net.WriteAsync(Encoding.ASCII.GetBytes(bigReq), cts.Token);
                await net.FlushAsync(cts.Token);
                using var sr = new StreamReader(net, Encoding.ASCII);
                string resp = await sr.ReadToEndAsync(cts.Token);
                Assert.StartsWith("HTTP/1.1 431 Request Header Fields Too Large", resp);
            }

            // 3. Whitespace before ':' in header name -> 400 Bad Request
            using (var tcp = new TcpClient("127.0.0.1", port))
            await using (var net = tcp.GetStream())
            {
                string badHdr = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length : 0\r\nConnection: close\r\n\r\n";
                await net.WriteAsync(Encoding.ASCII.GetBytes(badHdr), cts.Token);
                await net.FlushAsync(cts.Token);
                using var sr = new StreamReader(net, Encoding.ASCII);
                string resp = await sr.ReadToEndAsync(cts.Token);
                Assert.StartsWith("HTTP/1.1 400 Bad Request", resp);
            }

            // 4. Unsupported Transfer-Encoding: gzip -> 501 Not Implemented
            using (var tcp = new TcpClient("127.0.0.1", port))
            await using (var net = tcp.GetStream())
            {
                string badTe = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: gzip\r\nConnection: close\r\n\r\n";
                await net.WriteAsync(Encoding.ASCII.GetBytes(badTe), cts.Token);
                await net.FlushAsync(cts.Token);
                using var sr = new StreamReader(net, Encoding.ASCII);
                string resp = await sr.ReadToEndAsync(cts.Token);
                Assert.StartsWith("HTTP/1.1 501 Not Implemented", resp);
            }

            cts.Cancel();
            try { await runTask; } catch (OperationCanceledException) { }
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }

    [Fact]
    public async Task OpenAiServer_QueueSaturation_Returns503ServiceUnavailable()
    {
        Assembly cliAsm = LoadCliAssembly();
        Type serverType = cliAsm.GetType("Glacier.LittleBit.Cli.OpenAiServer", throwOnError: true)!;

        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_sat_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinySyntheticGltb(tempPath);
            using var entered = new ManualResetEventSlim(false);
            using var release = new ManualResetEventSlim(false);
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [5, 2, 5, 2])
            {
                OnDenseGemv = () =>
                {
                    entered.Set();
                    release.Wait(TimeSpan.FromSeconds(10));
                }
            };
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);
            var session = new GltbChatSession(runner);

            using var server = (IDisposable)Activator.CreateInstance(
                serverType,
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic,
                binder: null,
                args: [session, "test-model", "127.0.0.1", 0, 16],
                culture: null)!;

            // 1 in-flight + 1 queued waiter -> 3rd concurrent POST immediately receives 503
            serverType.GetProperty("MaxQueuedInferenceWaitersLimit", BindingFlags.Instance | BindingFlags.NonPublic)!
                .SetValue(server, 1);

            serverType.GetMethod("Start", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, null);
            int port = (int)serverType.GetProperty("BoundPort", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.GetValue(server)!;

            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(15));
            var runTask = (Task)serverType.GetMethod("RunAsync", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, [cts.Token])!;
            using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}") };

            Task<HttpResponseMessage> req1 = http.PostAsync(
                "/v1/chat/completions",
                new StringContent("{\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}", Encoding.UTF8, "application/json"),
                cts.Token);

            Assert.True(entered.Wait(TimeSpan.FromSeconds(5)));

            Task<HttpResponseMessage> req2 = http.PostAsync(
                "/v1/chat/completions",
                new StringContent("{\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}", Encoding.UTF8, "application/json"),
                cts.Token);

            await Task.Delay(100, cts.Token);

            using HttpResponseMessage resp3 = await http.PostAsync(
                "/v1/chat/completions",
                new StringContent("{\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}", Encoding.UTF8, "application/json"),
                cts.Token);
            Assert.Equal(HttpStatusCode.ServiceUnavailable, resp3.StatusCode);
            string body3 = await resp3.Content.ReadAsStringAsync(cts.Token);
            Assert.Contains("server_busy", body3);

            release.Set();
            using HttpResponseMessage resp1 = await req1;
            using HttpResponseMessage resp2 = await req2;
            Assert.Equal(HttpStatusCode.OK, resp1.StatusCode);
            Assert.Equal(HttpStatusCode.OK, resp2.StatusCode);

            cts.Cancel();
            try { await runTask; } catch (OperationCanceledException) { }
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }

    [Fact]
    public async Task OpenAiServer_DisposeBeforeCancellation_ExitsRunAsyncCleanlyWithoutAcceptErrorLoop()
    {
        Assembly cliAsm = LoadCliAssembly();
        Type serverType = cliAsm.GetType("Glacier.LittleBit.Cli.OpenAiServer", throwOnError: true)!;

        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_disp_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinySyntheticGltb(tempPath);
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [5, 2]);
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);
            var session = new GltbChatSession(runner);

            using var server = (IDisposable)Activator.CreateInstance(
                serverType,
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic,
                binder: null,
                args: [session, "test-model", "127.0.0.1", 0, 16],
                culture: null)!;

            MethodInfo startMethod = serverType.GetMethod("Start", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!;
            startMethod.Invoke(server, null);

            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(10));
            var runTask = (Task)serverType.GetMethod("RunAsync", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, [cts.Token])!;

            await Task.Delay(50, CancellationToken.None);
            Assert.False(runTask.IsCompleted);
            Assert.False(cts.IsCancellationRequested);

            // Dispose BEFORE cancelling cts — RunAsync must exit promptly without tight-looping on Not listening.
            server.Dispose();
            server.Dispose(); // Idempotent

            await runTask.WaitAsync(TimeSpan.FromSeconds(2), CancellationToken.None);
            Assert.False(cts.IsCancellationRequested);

            var tie = Assert.Throws<TargetInvocationException>(() => startMethod.Invoke(server, null));
            Assert.IsType<ObjectDisposedException>(tie.InnerException);
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }

    [Fact]
    public async Task OpenAiServer_MaxConcurrentConnectionsLimit_Returns503ToHttpClientWithoutRst()
    {
        Assembly cliAsm = LoadCliAssembly();
        Type serverType = cliAsm.GetType("Glacier.LittleBit.Cli.OpenAiServer", throwOnError: true)!;

        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_connsat_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinySyntheticGltb(tempPath);
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [5, 2]);
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);
            var session = new GltbChatSession(runner);

            using var server = (IDisposable)Activator.CreateInstance(
                serverType,
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic,
                binder: null,
                args: [session, "test-model", "127.0.0.1", 0, 16],
                culture: null)!;

            serverType.GetProperty("MaxConcurrentConnectionsLimit", BindingFlags.Instance | BindingFlags.NonPublic)!
                .SetValue(server, 2);

            serverType.GetMethod("Start", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, null);
            int port = (int)serverType.GetProperty("BoundPort", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.GetValue(server)!;

            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(15));
            var runTask = (Task)serverType.GetMethod("RunAsync", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, [cts.Token])!;

            // Hold 2 connections open by sending an incomplete HTTP request line on each.
            using var held1 = new TcpClient("127.0.0.1", port);
            using var held2 = new TcpClient("127.0.0.1", port);
            await using var net1 = held1.GetStream();
            await using var net2 = held2.GetStream();
            byte[] partialReq = "GET /health "u8.ToArray();
            await net1.WriteAsync(partialReq, cts.Token);
            await net2.WriteAsync(partialReq, cts.Token);
            await net1.FlushAsync(cts.Token);
            await net2.FlushAsync(cts.Token);
            await Task.Delay(100, cts.Token);

            // 3rd client via HttpClient must cleanly receive HTTP 503 ServiceUnavailable without HttpRequestException / TCP RST.
            using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}") };
            using HttpResponseMessage resp = await http.GetAsync("/health", cts.Token);
            Assert.Equal(HttpStatusCode.ServiceUnavailable, resp.StatusCode);
            string body = await resp.Content.ReadAsStringAsync(cts.Token);
            Assert.Contains("server_busy", body);

            // Also verify a raw TcpClient with unread request bytes receives 503 + clean EOF without SocketException (10054).
            using (var rawTcp = new TcpClient("127.0.0.1", port))
            await using (var rawStream = rawTcp.GetStream())
            {
                await rawStream.WriteAsync("GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"u8.ToArray(), cts.Token);
                await rawStream.FlushAsync(cts.Token);
                using var sr = new StreamReader(rawStream, Encoding.ASCII);
                string rawResp = await sr.ReadToEndAsync(cts.Token);
                Assert.StartsWith("HTTP/1.1 503 Service Unavailable", rawResp);
                Assert.Contains("server_busy", rawResp);
            }

            held1.Close();
            held2.Close();
            cts.Cancel();
            try { await runTask; } catch (OperationCanceledException) { }
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }

    [Fact]
    public async Task OpenAiServer_DisposeDuringActiveInference_CompletesRequestWithoutSemaphoreObjectDisposedException()
    {
        Assembly cliAsm = LoadCliAssembly();
        Type serverType = cliAsm.GetType("Glacier.LittleBit.Cli.OpenAiServer", throwOnError: true)!;

        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_dispinf_{Guid.NewGuid():N}.gltb");
        TextWriter originalErr = Console.Error;
        using var stderrWriter = new StringWriter();
        Console.SetError(TextWriter.Synchronized(stderrWriter));
        try
        {
            WriteTinySyntheticGltb(tempPath);
            using var entered = new ManualResetEventSlim(false);
            using var release = new ManualResetEventSlim(false);
            int gemvCalls = 0;
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [5, 2, 5, 2])
            {
                OnDenseGemv = () =>
                {
                    if (Interlocked.Increment(ref gemvCalls) == 1)
                    {
                        entered.Set();
                        release.Wait(TimeSpan.FromSeconds(10));
                    }
                }
            };
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);
            var session = new GltbChatSession(runner);

            using var server = (IDisposable)Activator.CreateInstance(
                serverType,
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic,
                binder: null,
                args: [session, "test-model", "127.0.0.1", 0, 16],
                culture: null)!;

            serverType.GetMethod("Start", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, null);
            int port = (int)serverType.GetProperty("BoundPort", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.GetValue(server)!;

            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(15));
            var runTask = (Task)serverType.GetMethod("RunAsync", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, [cts.Token])!;
            using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}") };

            Task<HttpResponseMessage> req1 = http.PostAsync(
                "/v1/chat/completions",
                new StringContent("{\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}", Encoding.UTF8, "application/json"),
                cts.Token);

            Assert.True(entered.Wait(TimeSpan.FromSeconds(5)));

            // Queue a second request waiting on _inferenceLock before Dispose() is invoked.
            Task<HttpResponseMessage> req2 = http.PostAsync(
                "/v1/chat/completions",
                new StringContent("{\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"U\"}]}", Encoding.UTF8, "application/json"),
                cts.Token);

            PropertyInfo queuedProp = serverType.GetProperty("QueuedInferenceWaitersCount", BindingFlags.Instance | BindingFlags.NonPublic)!;
            var sw = System.Diagnostics.Stopwatch.StartNew();
            while ((int)queuedProp.GetValue(server)! < 1 && sw.Elapsed < TimeSpan.FromSeconds(5))
            {
                await Task.Delay(10, cts.Token);
            }
            Assert.True((int)queuedProp.GetValue(server)! >= 1, "req2 did not enter _inferenceLock.WaitAsync in time.");

            // Dispose while req1 is paused inside inference and req2 is waiting on _inferenceLock.
            server.Dispose();
            server.Dispose(); // Verify idempotency during active drain.

            release.Set();

            using HttpResponseMessage resp1 = await req1.WaitAsync(TimeSpan.FromSeconds(5), cts.Token);
            using HttpResponseMessage resp2 = await req2.WaitAsync(TimeSpan.FromSeconds(5), cts.Token);
            Assert.Equal(HttpStatusCode.OK, resp1.StatusCode);
            Assert.Equal(HttpStatusCode.OK, resp2.StatusCode);

            await runTask.WaitAsync(TimeSpan.FromSeconds(5), cts.Token);

            string errLog = stderrWriter.ToString();
            Assert.DoesNotContain("ObjectDisposedException", errLog, StringComparison.Ordinal);
            Assert.DoesNotContain("Cannot access a disposed object", errLog, StringComparison.Ordinal);
            Assert.DoesNotContain("SemaphoreSlim", errLog, StringComparison.Ordinal);
            Assert.DoesNotContain("Unhandled error", errLog, StringComparison.Ordinal);
        }
        finally
        {
            Console.SetError(originalErr);
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }

    [Fact]
    public async Task OpenAiServer_MaxConcurrentConnectionsLimit_LargePostOver64KB_Returns503WithoutRst()
    {
        Assembly cliAsm = LoadCliAssembly();
        Type serverType = cliAsm.GetType("Glacier.LittleBit.Cli.OpenAiServer", throwOnError: true)!;

        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_connsat256k_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinySyntheticGltb(tempPath);
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [5, 2]);
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);
            var session = new GltbChatSession(runner);

            using var server = (IDisposable)Activator.CreateInstance(
                serverType,
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic,
                binder: null,
                args: [session, "test-model", "127.0.0.1", 0, 16],
                culture: null)!;

            serverType.GetProperty("MaxConcurrentConnectionsLimit", BindingFlags.Instance | BindingFlags.NonPublic)!
                .SetValue(server, 2);

            serverType.GetMethod("Start", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, null);
            int port = (int)serverType.GetProperty("BoundPort", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.GetValue(server)!;

            using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(15));
            var runTask = (Task)serverType.GetMethod("RunAsync", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)!.Invoke(server, [cts.Token])!;

            using var held1 = new TcpClient("127.0.0.1", port);
            using var held2 = new TcpClient("127.0.0.1", port);
            await using var net1 = held1.GetStream();
            await using var net2 = held2.GetStream();
            byte[] partialReq = "GET /health "u8.ToArray();
            await net1.WriteAsync(partialReq, cts.Token);
            await net2.WriteAsync(partialReq, cts.Token);
            await net1.FlushAsync(cts.Token);
            await net2.FlushAsync(cts.Token);
            await Task.Delay(100, cts.Token);

            string largePayload = "{\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"" + new string('x', 256 * 1024) + "\"}]}";
            using var http = new HttpClient { BaseAddress = new Uri($"http://127.0.0.1:{port}") };

            for (int iter = 0; iter < 5; iter++)
            {
                using var content = new StringContent(largePayload, Encoding.UTF8, "application/json");
                using HttpResponseMessage resp = await http.PostAsync("/v1/chat/completions", content, cts.Token);
                Assert.Equal(HttpStatusCode.ServiceUnavailable, resp.StatusCode);
                string body = await resp.Content.ReadAsStringAsync(cts.Token);
                Assert.Contains("server_busy", body);
            }

            held1.Close();
            held2.Close();
            cts.Cancel();
            try { await runTask; } catch (OperationCanceledException) { }
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }

    [Fact]
    public void GltbGpuRunner_ForwardToken_And_Prefill_ThrowInvalidOperationException_OnAllNaNArgMaxSentinel()
    {
        string tempPath = Path.Combine(Path.GetTempPath(), $"gltb_nan_{Guid.NewGuid():N}.gltb");
        try
        {
            WriteTinySyntheticGltb(tempPath);
            var backend = new ScriptedMockBackend(vocabSize: 16, scriptedNextTokens: [-1, -1, -1, -1]);
            using var runner = GltbGpuRunner.Load(tempPath, backend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);

            float[] logits = new float[runner.Config.VocabSize];

            Assert.Throws<InvalidOperationException>(() => runner.ForwardToken(4, 0, default, computeLogits: true));
            Assert.Throws<InvalidOperationException>(() => runner.ForwardToken(4, 0, logits, computeLogits: true));
            Assert.Throws<InvalidOperationException>(() => runner.PrefillTokens([4, 4], 0, logits, computeLastLogits: true));
            Assert.Throws<InvalidOperationException>(() => runner.SampleNextToken([float.NaN, float.NaN], temperature: 0.0f, topP: 0.9f, topK: 2, repetitionPenalty: 1.0f, history: []));
            Assert.Throws<InvalidOperationException>(() => runner.SampleNextToken([float.NaN, float.NaN], temperature: 1.0f, topP: 0.9f, topK: 2, repetitionPenalty: 1.0f, history: []));
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }


    [Fact]
    public void T5_U11_SimpleBpeTokenizer_Decode_HandlesHexBytesAndMixedTokensInByteLevelMode()
    {
        var llamaWithMerges = new GltbTokenizerData
        {
            ModelType = "llama",
            Tokens = ["<unk>", "<bos>", "<eos>", "<0xC3>", "<0xA9>", "a", "b"],
            Merges = ["a b"],
            AddedTokens = new Dictionary<string, int>(StringComparer.Ordinal)
            {
                ["<unk>"] = 0,
                ["<bos>"] = 1,
                ["<eos>"] = 2
            }
        };
        var tokLlama = new SimpleBpeTokenizer(llamaWithMerges, new GltbModelConfig
        {
            VocabSize = llamaWithMerges.Tokens.Length,
            BosTokenId = 1,
            EosTokenIds = [2]
        });
        Assert.Equal("é", tokLlama.Decode([3, 4]));

        var gpt2Mixed = new GltbTokenizerData
        {
            ModelType = "gpt2",
            Tokens = ["<|endoftext|>", "a\u2581b"],
            Merges = ["a b"],
            AddedTokens = new Dictionary<string, int>(StringComparer.Ordinal)
            {
                ["<|endoftext|>"] = 0
            }
        };
        var tokGpt2 = new SimpleBpeTokenizer(gpt2Mixed, new GltbModelConfig
        {
            VocabSize = gpt2Mixed.Tokens.Length,
            EosTokenIds = [0]
        });
        Assert.Equal("a b", tokGpt2.Decode([1]));
    }

    private static void WritePlainSyntheticGltb(string path)
    {
        const int vocab = 16;
        const int hidden = 64;
        const int interm = 64;
        const int heads = 2;
        const int kvHeads = 2;
        const int headDim = 32;

        string[] tokens =
        [
            "<unk>", "<bos>", "<eos>", "S", "U", "V", "a", "b", "c", "User", "Assistant", ":", " ", "\n", "s", "t"
        ];
        var added = new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["<unk>"] = 0,
            ["<bos>"] = 1,
            ["<eos>"] = 2
        };

        var cfg = new GltbModelConfig
        {
            Architecture = GltbArchitecture.Llama,
            ModelName = "tiny-plain",
            VocabSize = vocab,
            HiddenSize = hidden,
            IntermediateSize = interm,
            NumLayers = 1,
            NumAttentionHeads = heads,
            NumKeyValueHeads = kvHeads,
            HeadDim = headDim,
            MaxPositionEmbeddings = 128,
            BosTokenId = 1,
            EosTokenIds = [2],
            TiedEmbeddings = true,
            EmbedQuantKind = GltbTensorKind.F32,
            LmHeadQuantKind = GltbTensorKind.F32
        };
        var tokData = new GltbTokenizerData
        {
            Tokens = tokens,
            Merges = [],
            ModelType = "llama",
            AddedTokens = added,
            ChatTemplate = null
        };
        WriteSyntheticGltbFromTokens(path, cfg, tokData);
    }

    private static void WriteTinyUtf8SyntheticGltb(string path)
    {
        const int vocab = 16;
        const int hidden = 64;
        const int interm = 64;
        const int heads = 2;
        const int kvHeads = 2;
        const int headDim = 32;

        string[] tokens =
        [
            "<|endoftext|>", "<|im_start|>", "<|im_end|>", "S", "U", "\u00C3", "\u00A9", "a", "b", "c", "d", "e", "X", "u", "s", "n"
        ];
        var added = new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["<|endoftext|>"] = 0,
            ["<|im_start|>"] = 1,
            ["<|im_end|>"] = 2
        };

        var cfg = new GltbModelConfig
        {
            Architecture = GltbArchitecture.Qwen3,
            ModelName = "tiny-utf8",
            VocabSize = vocab,
            HiddenSize = hidden,
            IntermediateSize = interm,
            NumLayers = 1,
            NumAttentionHeads = heads,
            NumKeyValueHeads = kvHeads,
            HeadDim = headDim,
            MaxPositionEmbeddings = 64,
            BosTokenId = 0,
            EosTokenIds = [2],
            TiedEmbeddings = true,
            EmbedQuantKind = GltbTensorKind.F32,
            LmHeadQuantKind = GltbTensorKind.F32
        };
        var tokData = new GltbTokenizerData
        {
            Tokens = tokens,
            Merges = [],
            ModelType = "gpt2",
            AddedTokens = added,
            ChatTemplate = "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
        };
        WriteSyntheticGltbFromTokens(path, cfg, tokData);
    }

    private static void WriteSyntheticGltbFromTokens(string path, GltbModelConfig cfg, GltbTokenizerData tokData)
    {
        LittleBit2Tensor MakeLtb2(int r, int c)
        {
            int rank = 1;
            int uStride = 1;
            int vStride = (c + 63) >> 6;
            var path0 = new LittleBit2Path(
                r, c, rank,
                new ulong[r * uStride],
                new ulong[rank * vStride],
                new Half[r],
                new Half[c],
                new Half[rank]);
            return new LittleBit2Tensor(r, c, path0, null);
        }

        int qDim = cfg.NumAttentionHeads * cfg.HeadDim;
        int kvDim = cfg.NumKeyValueHeads * cfg.HeadDim;
        using var writer = new GltbWriter(path);
        writer.WriteFloatTensor(CanonicalNames.TokenEmbd, cfg.VocabSize, cfg.HiddenSize, new float[cfg.VocabSize * cfg.HiddenSize]);
        writer.WriteFloatTensor(CanonicalNames.OutputNorm, cfg.HiddenSize, 1, new float[cfg.HiddenSize]);
        writer.WriteFloatTensor(CanonicalNames.LayerAttnNorm(0), cfg.HiddenSize, 1, new float[cfg.HiddenSize]);
        writer.WriteFloatTensor(CanonicalNames.LayerFfnNorm(0), cfg.HiddenSize, 1, new float[cfg.HiddenSize]);
        writer.WriteLittleBit2Tensor(CanonicalNames.LayerAttnQ(0), MakeLtb2(qDim, cfg.HiddenSize));
        writer.WriteLittleBit2Tensor(CanonicalNames.LayerAttnK(0), MakeLtb2(kvDim, cfg.HiddenSize));
        writer.WriteLittleBit2Tensor(CanonicalNames.LayerAttnV(0), MakeLtb2(kvDim, cfg.HiddenSize));
        writer.WriteLittleBit2Tensor(CanonicalNames.LayerAttnOutput(0), MakeLtb2(cfg.HiddenSize, qDim));
        writer.WriteLittleBit2Tensor(CanonicalNames.LayerFfnGate(0), MakeLtb2(cfg.IntermediateSize, cfg.HiddenSize));
        writer.WriteLittleBit2Tensor(CanonicalNames.LayerFfnUp(0), MakeLtb2(cfg.IntermediateSize, cfg.HiddenSize));
        writer.WriteLittleBit2Tensor(CanonicalNames.LayerFfnDown(0), MakeLtb2(cfg.HiddenSize, cfg.IntermediateSize));
        writer.Finish(cfg, tokData);
    }

    internal static GltbGpuRunner CreateTinyMockRunner(string gltbPath, int vocabSize = 16)
    {
        WriteTinySyntheticGltb(gltbPath);
        var backend = new ScriptedMockBackend(vocabSize: vocabSize, scriptedNextTokens: [5, 2]);
        return GltbGpuRunner.Load(gltbPath, backend, ownsBackend: true, maxSeqLen: 64, KvCacheMode.Fp16);
    }

    private static Assembly LoadCliAssembly()
    {
        string baseDir = AppContext.BaseDirectory;
        string direct = Path.Combine(baseDir, "glacier-lbit.dll");
        if (File.Exists(direct))
            return Assembly.LoadFrom(direct);

        bool preferDebug =
            baseDir.Contains($"{Path.DirectorySeparatorChar}Debug{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase) ||
            baseDir.Contains($"{Path.DirectorySeparatorChar}debug", StringComparison.OrdinalIgnoreCase);

        string[] configs = preferDebug
            ? ["Debug", "debug", "Release", "release"]
            : ["Release", "release", "Debug", "debug"];

        string? dir = baseDir;
        for (int i = 0; i < 8 && dir != null; i++)
        {
            foreach (string cfg in configs)
            {
                string[] candidates =
                [
                    Path.Combine(dir, "src", "Glacier.LittleBit.Cli", "bin", cfg, "net10.0", "glacier-lbit.dll"),
                    Path.Combine(dir, "Glacier.LittleBit.Cli", cfg, "glacier-lbit.dll"),
                    Path.Combine(dir, "Glacier.LittleBit.Cli", cfg, "net10.0", "glacier-lbit.dll"),
                    Path.Combine(dir, "Glacier.LittleBit.Cli", $"{cfg}_net10.0", "glacier-lbit.dll"),
                    Path.Combine(dir, "bin", "Glacier.LittleBit.Cli", cfg, "glacier-lbit.dll"),
                    Path.Combine(dir, "bin", "Glacier.LittleBit.Cli", cfg, "net10.0", "glacier-lbit.dll"),
                    Path.Combine(dir, "bin", "Glacier.LittleBit.Cli", $"{cfg}_net10.0", "glacier-lbit.dll")
                ];

                foreach (string candidate in candidates)
                {
                    if (File.Exists(candidate))
                        return Assembly.LoadFrom(candidate);
                }
            }
            dir = Directory.GetParent(dir)?.FullName;
        }

        throw new FileNotFoundException($"Could not locate compiled glacier-lbit.dll for CLI/OpenAiServer tests starting from '{baseDir}'.");
    }

    private static void WriteTinySyntheticGltb(string path)
    {
        const int vocab = 16;
        const int hidden = 64;
        const int interm = 64;
        const int heads = 2;
        const int kvHeads = 2;
        const int headDim = 32;

        string[] tokens =
        [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "S",
            "U",
            "a",
            "b",
            "c",
            "d",
            "e",
            "V",
            "W",
            "X",
            "u",
            "s",
            "n"
        ];

        var added = new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["<|endoftext|>"] = 0,
            ["<|im_start|>"] = 1,
            ["<|im_end|>"] = 2
        };

        var cfg = new GltbModelConfig
        {
            Architecture = GltbArchitecture.Qwen3,
            ModelName = "tiny-r3-mock",
            VocabSize = vocab,
            HiddenSize = hidden,
            IntermediateSize = interm,
            NumLayers = 1,
            NumAttentionHeads = heads,
            NumKeyValueHeads = kvHeads,
            HeadDim = headDim,
            MaxPositionEmbeddings = 64,
            BosTokenId = 0,
            EosTokenIds = [2],
            TiedEmbeddings = true,
            EmbedQuantKind = GltbTensorKind.F32,
            LmHeadQuantKind = GltbTensorKind.F32
        };

        var tokData = new GltbTokenizerData
        {
            Tokens = tokens,
            Merges = [],
            ModelType = "gpt2",
            AddedTokens = added,
            ChatTemplate = "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
        };

        LittleBit2Tensor MakeLtb2(int r, int c)
        {
            int rank = 1;
            int uStride = 1;
            int vStride = (c + 63) >> 6;
            var path0 = new LittleBit2Path(
                r,
                c,
                rank,
                new ulong[r * uStride],
                new ulong[rank * vStride],
                new Half[r],
                new Half[c],
                new Half[rank]);
            return new LittleBit2Tensor(r, c, path0, null);
        }

        using var writer = new GltbWriter(path);
        writer.WriteFloatTensor(CanonicalNames.TokenEmbd, vocab, hidden, new float[vocab * hidden]);
        writer.WriteFloatTensor(CanonicalNames.OutputNorm, hidden, 1, new float[hidden]);
        writer.WriteFloatTensor(CanonicalNames.LayerAttnNorm(0), hidden, 1, new float[hidden]);
        writer.WriteFloatTensor(CanonicalNames.LayerFfnNorm(0), hidden, 1, new float[hidden]);
        writer.WriteLittleBit2Tensor(CanonicalNames.LayerAttnQ(0), MakeLtb2(heads * headDim, hidden));
        writer.WriteLittleBit2Tensor(CanonicalNames.LayerAttnK(0), MakeLtb2(kvHeads * headDim, hidden));
        writer.WriteLittleBit2Tensor(CanonicalNames.LayerAttnV(0), MakeLtb2(kvHeads * headDim, hidden));
        writer.WriteLittleBit2Tensor(CanonicalNames.LayerAttnOutput(0), MakeLtb2(hidden, heads * headDim));
        writer.WriteLittleBit2Tensor(CanonicalNames.LayerFfnGate(0), MakeLtb2(interm, hidden));
        writer.WriteLittleBit2Tensor(CanonicalNames.LayerFfnUp(0), MakeLtb2(interm, hidden));
        writer.WriteLittleBit2Tensor(CanonicalNames.LayerFfnDown(0), MakeLtb2(hidden, interm));
        writer.Finish(cfg, tokData);
    }

    private sealed class ScriptedMockBackend : ILittleBitBackend
    {
        private readonly int _vocabSize;
        private readonly Queue<int> _script = new();
        private int _lastLogitToken;

        public List<(int StartPos, int[] TokenIds)> PrefillCalls { get; } = [];
        public List<int> ForwardPositions { get; } = [];
        public Action? OnDenseGemv { get; set; }
        public GpuDeviceDescriptor DeviceDescriptor { get; } = new()
        {
            AdapterIndex = 0,
            Name = "MockGPU",
            DedicatedVideoMemory = 8UL * 1024 * 1024 * 1024,
            SharedSystemMemory = 16UL * 1024 * 1024 * 1024,
            LiveLocalBudget = 7UL * 1024 * 1024 * 1024
        };

        public ScriptedMockBackend(int vocabSize, IEnumerable<int> scriptedNextTokens)
        {
            _vocabSize = vocabSize;
            foreach (int t in scriptedNextTokens)
                _script.Enqueue(t);
        }

        public void ResetScript(IEnumerable<int> scriptedNextTokens)
        {
            _script.Clear();
            foreach (int t in scriptedNextTokens)
                _script.Enqueue(t);
        }

        public IGpuTensorBuffer CreateBuffer(ulong byteSize) => new MockBuffer(byteSize);
        public IGpuTensorBuffer UploadBuffer(ReadOnlySpan<byte> data) => new MockBuffer((ulong)data.Length);
        public IGpuTensorBuffer UploadFloatBuffer(ReadOnlySpan<float> data) => new MockBuffer((ulong)data.Length * sizeof(float));

        public void DownloadFloats(IGpuTensorBuffer buffer, Span<float> dst)
        {
            if (_lastLogitToken < 0)
            {
                dst.Fill(float.NaN);
                return;
            }
            dst.Clear();
            if ((uint)_lastLogitToken < (uint)dst.Length)
                dst[_lastLogitToken] = 10.0f;
        }

        public uint DownloadSingleUInt32(IGpuTensorBuffer buffer) => unchecked((uint)_lastLogitToken);

        public IGpuPackedLayer UploadLayer(
            LittleBit2Tensor q, LittleBit2Tensor k, LittleBit2Tensor v, LittleBit2Tensor o,
            LittleBit2Tensor gate, LittleBit2Tensor up, LittleBit2Tensor down,
            ReadOnlySpan<float> attnNorm, ReadOnlySpan<float> ffnNorm,
            ReadOnlySpan<float> qBias, ReadOnlySpan<float> kBias, ReadOnlySpan<float> vBias,
            ReadOnlySpan<float> qNorm, ReadOnlySpan<float> kNorm) => new MockLayer();

        public (IGpuTensorBuffer Buffer, IGpuLittleBitMatrix Matrix) UploadStandaloneMatrix(LittleBit2Tensor tensor) =>
            (new MockBuffer(64), new MockMatrix(tensor.Rows, tensor.Cols));

        public IGpuPackedLayer UploadHybridLayer(
            LittleBit2Tensor q, GltbSalientBlock? qSalient, LittleBit2Tensor k, GltbSalientBlock? kSalient,
            LittleBit2Tensor v, GltbSalientBlock? vSalient, LittleBit2Tensor o, GltbSalientBlock? oSalient,
            LittleBit2Tensor gate, GltbSalientBlock? gateSalient, LittleBit2Tensor up, GltbSalientBlock? upSalient,
            LittleBit2Tensor down, GltbSalientBlock? downSalient,
            ReadOnlySpan<float> attnNorm, ReadOnlySpan<float> ffnNorm,
            ReadOnlySpan<float> qBias, ReadOnlySpan<float> kBias, ReadOnlySpan<float> vBias,
            ReadOnlySpan<float> qNorm, ReadOnlySpan<float> kNorm) => new MockLayer();

        public (IGpuTensorBuffer Buffer, IGpuLittleBitMatrix Matrix) UploadStandaloneHybridMatrix(LittleBit2Tensor tensor, GltbSalientBlock? salient) =>
            (new MockBuffer(64), new MockMatrix(tensor.Rows, tensor.Cols));

        public void DispatchSalientMatVec(PackedSalientOffsets salient, IGpuTensorBuffer layerBuffer, IGpuTensorBuffer x, IGpuTensorBuffer y, bool accumulateY = true) { }
        public void DispatchSalientMatMulBatch(PackedSalientOffsets salient, IGpuTensorBuffer layerBuffer, IGpuTensorBuffer x, IGpuTensorBuffer y, int batchSize, bool accumulateY = true) { }
        public void BeginCommandList() { }
        public void EndAndSubmit(bool wait = true) { }
        public void Synchronize() { }
        public void Barrier() { }
        public void Barrier(IGpuTensorBuffer buffer) { }
        public void Barrier(ReadOnlySpan<IGpuTensorBuffer> buffers) { }

        public void UpdateBuffer(IGpuTensorBuffer dst, ReadOnlySpan<byte> data)
        {
            if (dst is MockBuffer mb)
                mb.LastTokenIds = MemoryMarshal.Cast<byte, int>(data).ToArray();
        }

        public void DispatchLtb2MatVec(IGpuLittleBitMatrix matrix, IGpuTensorBuffer x, IGpuTensorBuffer zScratch, IGpuTensorBuffer y, IGpuPackedLayer? ownerLayer = null, uint biasByteOffset = 0, bool hasBias = false, bool accumulateY = false) { }
        public void DispatchLtb2MatVecGroup(ReadOnlySpan<Ltb2MatVecDispatch> dispatches) { }
        public void DispatchRmsNormHeadsRoPE(IGpuTensorBuffer q, IGpuTensorBuffer k, IGpuTensorBuffer normWeights, ulong qNormByteOffset, ulong kNormByteOffset, bool hasQNorm, bool hasKNorm, int nHeadsQ, int nHeadsKv, int headDim, float eps, int pos, float ropeTheta, float freqScale, GltbRopeLayout layout) { }
        public void DispatchRmsNormHeadsRoPE(IGpuTensorBuffer q, IGpuTensorBuffer k, IGpuTensorBuffer normWeights, ulong qNormByteOffset, ulong kNormByteOffset, bool hasQNorm, bool hasKNorm, int nHeadsQ, int nHeadsKv, int headDim, float eps, int pos, float ropeTheta, float freqScale, GltbRopeLayout layout, float yarnLow, float yarnHigh, float yarnInvFactor, float yarnAttnFactor) { }

        public void DispatchDenseGemv(GltbTensorKind kind, IGpuTensorBuffer weight, IGpuTensorBuffer x, IGpuTensorBuffer y, int rows, int cols)
        {
            if (rows == _vocabSize)
            {
                OnDenseGemv?.Invoke();
                _lastLogitToken = _script.Count > 0 ? _script.Dequeue() : 0;
            }
        }

        public void DispatchEmbedLookup(GltbTensorKind kind, IGpuTensorBuffer embd, int tokenId, IGpuTensorBuffer dst, int hiddenSize) { }
        public void DispatchRmsNorm(IGpuTensorBuffer x, IGpuTensorBuffer weight, ulong weightByteOffset, IGpuTensorBuffer dst, int size, float eps) { }
        public void DispatchRmsNormHeads(IGpuTensorBuffer x, IGpuTensorBuffer weight, ulong weightByteOffset, int nHeads, int headDim, float eps) { }
        public void DispatchRoPE(IGpuTensorBuffer q, IGpuTensorBuffer k, int nHeadsQ, int nHeadsKv, int headDim, int pos, float ropeTheta, float freqScale, GltbRopeLayout layout) { }
        public void DispatchRoPE(IGpuTensorBuffer q, IGpuTensorBuffer k, int nHeadsQ, int nHeadsKv, int headDim, int pos, float ropeTheta, float freqScale, GltbRopeLayout layout, float yarnLow, float yarnHigh, float yarnInvFactor, float yarnAttnFactor) { }
        public void DispatchKvCacheStore(KvCacheMode mode, IGpuTensorBuffer k, IGpuTensorBuffer v, IGpuTensorBuffer kCache, IGpuTensorBuffer vCache, int nHeadsKv, int headDim, int maxSeqLen, int pos) => ForwardPositions.Add(pos);
        public void DispatchAttentionGqa(KvCacheMode mode, IGpuTensorBuffer q, IGpuTensorBuffer kCache, IGpuTensorBuffer vCache, IGpuTensorBuffer attnOut, int nHeadsQ, int nHeadsKv, int headDim, int maxSeqLen, int pos, float attnScale) { }
        public void DispatchSwiGLU(IGpuTensorBuffer gate, IGpuTensorBuffer up, IGpuTensorBuffer dst, int size) { }
        public void DispatchVecAdd(IGpuTensorBuffer src, IGpuTensorBuffer dst, int size) { }
        public void DispatchArgMax(IGpuTensorBuffer logits, IGpuTensorBuffer bestTokenOut, int size) { }

        public void DispatchEmbedLookupBatch(GltbTensorKind kind, IGpuTensorBuffer embd, IGpuTensorBuffer tokenIds, IGpuTensorBuffer dst, int batchSize, int hiddenSize, int tokenOffset = 0)
        {
            if (tokenOffset == 0 && tokenIds is MockBuffer mb && mb.LastTokenIds != null)
                _pendingBatchIds = mb.LastTokenIds;
        }

        private int[]? _pendingBatchIds;

        public void DispatchRmsNormBatch(IGpuTensorBuffer x, IGpuTensorBuffer weight, ulong weightByteOffset, IGpuTensorBuffer dst, int size, int batchSize, float eps, ulong srcByteOffset = 0, ulong dstByteOffset = 0) { }
        public void DispatchRmsNormHeadsBatch(IGpuTensorBuffer x, IGpuTensorBuffer weight, ulong weightByteOffset, int nHeads, int headDim, int batchSize, float eps) { }
        public void DispatchLtb2MatMulBatch(IGpuLittleBitMatrix matrix, IGpuTensorBuffer x, IGpuTensorBuffer zScratch, IGpuTensorBuffer y, int batchSize, IGpuPackedLayer? ownerLayer = null, uint biasByteOffset = 0, bool hasBias = false, bool accumulateY = false) { }
        public void DispatchRoPEBatch(IGpuTensorBuffer q, IGpuTensorBuffer k, int nHeadsQ, int nHeadsKv, int headDim, int startPos, int batchSize, float ropeTheta, float freqScale, GltbRopeLayout layout) { }
        public void DispatchRoPEBatch(IGpuTensorBuffer q, IGpuTensorBuffer k, int nHeadsQ, int nHeadsKv, int headDim, int startPos, int batchSize, float ropeTheta, float freqScale, GltbRopeLayout layout, float yarnLow, float yarnHigh, float yarnInvFactor, float yarnAttnFactor) { }

        public void DispatchKvCacheStoreBatch(KvCacheMode mode, IGpuTensorBuffer k, IGpuTensorBuffer v, IGpuTensorBuffer kCache, IGpuTensorBuffer vCache, int nHeadsKv, int headDim, int maxSeqLen, int startPos, int batchSize)
        {
            // Capture the first layer's batch prefill call!
            if (_pendingBatchIds != null && (PrefillCalls.Count == 0 || PrefillCalls[^1].StartPos != startPos))
            {
                PrefillCalls.Add((startPos, _pendingBatchIds));
                _pendingBatchIds = null;
            }
        }

        public void DispatchAttentionGqaBatch(KvCacheMode mode, IGpuTensorBuffer q, IGpuTensorBuffer kCache, IGpuTensorBuffer vCache, IGpuTensorBuffer attnOut, int nHeadsQ, int nHeadsKv, int headDim, int maxSeqLen, int startPos, int batchSize, float attnScale) { }
        public void DispatchSwiGLUBatch(IGpuTensorBuffer gate, IGpuTensorBuffer up, IGpuTensorBuffer dst, int size, int batchSize) { }
        public void DispatchVecAddBatch(IGpuTensorBuffer src, IGpuTensorBuffer dst, int size, int batchSize) { }
        public void DispatchTiledGemm(IGpuTensorBuffer a, IGpuTensorBuffer b, IGpuTensorBuffer c, int m, int n, int k, bool transA = false, bool transB = false, bool subtractMode = false) { }
        public void DispatchColScale(IGpuTensorBuffer w, IGpuTensorBuffer scales, int rows, int cols) { }
        public void ComputeLittleBit2ResidualOnGpu(LittleBit2Path primary, IGpuTensorBuffer wTarget, int rows, int cols) { }
        public bool TryComputePolarTransposeOnGpu(ReadOnlySpan<float> mRowMajor, int r, Span<float> rOutRowMajor, int maxSteps = 18) => false;
        public void Dispose() { }

        private sealed class MockBuffer(ulong len) : IGpuTensorBuffer
        {
            public ulong ByteLength { get; } = len;
            public int[]? LastTokenIds { get; set; }
            public void Dispose() { }
        }

        private sealed class MockMatrix(int rows, int cols) : IGpuLittleBitMatrix
        {
            public int Rows { get; } = rows;
            public int Cols { get; } = cols;
            public PackedPathOffsets Primary { get; } = default;
            public PackedPathOffsets? Residual => null;
        }

        private sealed class MockLayer : IGpuPackedLayer
        {
            public IGpuTensorBuffer LayerBuffer { get; } = new MockBuffer(64);
            public IGpuLittleBitMatrix AttnQ { get; } = new MockMatrix(64, 64);
            public IGpuLittleBitMatrix AttnK { get; } = new MockMatrix(64, 64);
            public IGpuLittleBitMatrix AttnV { get; } = new MockMatrix(64, 64);
            public IGpuLittleBitMatrix AttnOutput { get; } = new MockMatrix(64, 64);
            public IGpuLittleBitMatrix FfnGate { get; } = new MockMatrix(64, 64);
            public IGpuLittleBitMatrix FfnUp { get; } = new MockMatrix(64, 64);
            public IGpuLittleBitMatrix FfnDown { get; } = new MockMatrix(64, 64);
            public uint AttnNormOffset => 0;
            public uint FfnNormOffset => 0;
            public uint QBiasOffset => 0;
            public uint KBiasOffset => 0;
            public uint VBiasOffset => 0;
            public uint QNormOffset => 0;
            public uint KNormOffset => 0;
            public bool HasQBias => false;
            public bool HasKBias => false;
            public bool HasVBias => false;
            public bool HasQNorm => false;
            public bool HasKNorm => false;
            public void Dispose() { }
        }
    }
}
