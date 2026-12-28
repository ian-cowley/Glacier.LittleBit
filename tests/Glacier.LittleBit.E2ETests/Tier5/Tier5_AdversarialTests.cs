using System.Buffers.Binary;
using System.Globalization;
using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Glacier.LittleBit.E2ETests.Harness;
using Xunit;
using Xunit.Abstractions;

namespace Glacier.LittleBit.E2ETests.Tier5;

[Collection(GpuAndBuildSerialCollection.Name)]
public sealed partial class Tier5_AdversarialTests(ITestOutputHelper output)
{
    private readonly ITestOutputHelper _output = output;

    [GeneratedRegex(@"^\s*(blk\.0\.[^\s]+)\s+\d+x\d+.*\brelErr=([0-9.eE+\-]+)", RegexOptions.Multiline | RegexOptions.CultureInvariant)]
    private static partial Regex Layer0RelErrRegex();

    [GeneratedRegex(@"(?:ppl|perplexity)\s*[:=]\s*(?:GLTB\s*=\s*)?([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex PerplexityRegex();

    [GeneratedRegex(@"meanNLL\s*=\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)]
    private static partial Regex MeanNllRegex();

    [GeneratedRegex(@"rank=(\d+)/(\d+)", RegexOptions.CultureInvariant)]
    private static partial Regex BenchRankRegex();

    [GeneratedRegex(@"Parity maxDiff=([0-9.eE+\-]+)", RegexOptions.CultureInvariant)]
    private static partial Regex BenchParityRegex();

    [Fact]
    [Trait("Category", "Tier5")]
    [Trait("Feature", "GAP-01")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T5_01_YarnModelEvalWithSourceReferenceParity()
    {
        using var tmp = new TempDirectoryScope("glacier_t5_01_");

        // 1. Validate 1-layer YaRN HF Safetensors model end-to-end: encode -> eval --source --suite ppl
        string hfDir = tmp.FilePath("yarn_hf");
        Directory.CreateDirectory(hfDir);

        const int vocab = 128;
        const int hidden = 64;
        const int inter = 128;
        const int heads = 4;
        const int kvHeads = 2;
        const int headDim = 16;

        File.WriteAllText(Path.Combine(hfDir, "config.json"), $$"""
        {
          "architectures": ["Qwen2ForCausalLM"],
          "vocab_size": {{vocab}},
          "hidden_size": {{hidden}},
          "intermediate_size": {{inter}},
          "num_hidden_layers": 1,
          "num_attention_heads": {{heads}},
          "num_key_value_heads": {{kvHeads}},
          "head_dim": {{headDim}},
          "max_position_embeddings": 128,
          "rms_norm_eps": 1e-6,
          "rope_theta": 10000.0,
          "tie_word_embeddings": false,
          "bos_token_id": 1,
          "eos_token_id": 2,
          "rope_scaling": {
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 16,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "attention_factor": 1.25
          }
        }
        """);

        var tokVocab = new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["<unk>"] = 0,
            ["<bos>"] = 1,
            ["<eos>"] = 2
        };
        for (int i = 3; i < vocab; i++)
        {
            int ch = 32 + ((i - 3) % 95);
            string sym = ((char)ch).ToString();
            tokVocab[tokVocab.ContainsKey(sym) ? $"t{i}" : sym] = i;
        }

        File.WriteAllText(Path.Combine(hfDir, "tokenizer.json"), JsonSerializer.Serialize(new
        {
            model = new { type = "BPE", vocab = tokVocab, merges = Array.Empty<string>() }
        }));

        WriteSyntheticHfSafetensors(Path.Combine(hfDir, "model.safetensors"), vocab, hidden, inter, heads, kvHeads, headDim);

        string synthGltb = tmp.FilePath("yarn_1l.gltb");
        ProcessResult encSynth = await ProcessRunner.RunCliAsync(
            ["encode", "--input", hfDir, "--output", synthGltb, "--bpw", "3.0", "--salient-ratio", "0.5", "--salient-kind", "f16", "--itq", "4", "--admm", "2", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(3));
        Assert.Equal(0, encSynth.ExitCode);

        string evalJson = tmp.FilePath("yarn_eval.json");
        ProcessResult evalSynth = await ProcessRunner.RunCliAsync(
            ["eval", synthGltb, "--source", hfDir, "--suite", "ppl", "--max-eval-tokens", "64", "--device", E2EConfig.Rtx4060Query, "--json", evalJson],
            timeout: TimeSpan.FromMinutes(3));
        Assert.Equal(0, evalSynth.ExitCode);

        JsonNode? root = JsonNode.Parse(File.ReadAllText(evalJson));
        Assert.NotNull(root);
        JsonObject? pplObj = root!["perplexity"]?.AsObject();
        Assert.NotNull(pplObj);

        double gltbPpl = pplObj!["gltbPerplexity"]!.GetValue<double>();
        double srcPpl = pplObj["sourcePerplexity"]!.GetValue<double>();
        double meanKl = pplObj["meanLogitKl"]!.GetValue<double>();
        double top1Agree = pplObj["top1Agreement"]!.GetValue<double>();

        _output.WriteLine($"T5_01 YaRN HF parity: gltbPpl={gltbPpl:F4}, srcPpl={srcPpl:F4}, meanKl={meanKl:F5}, top1={top1Agree:P2}");
        Assert.True(double.IsFinite(gltbPpl) && gltbPpl > 0.0);
        Assert.True(double.IsFinite(srcPpl) && srcPpl > 0.0);
        Assert.True(meanKl < 0.15, $"YaRN Reference vs GPU KL divergence too high: {meanKl}");
        Assert.True(top1Agree >= 0.75, $"YaRN Reference vs GPU top1 agreement too low: {top1Agree:P2}");

        // 2. Real Qwen2.5-7B-Instruct-1M YaRN GGUF metadata + 1-layer GPU encode/inspect/eval smoke check
        if (File.Exists(E2EConfig.Qwen25_7B_Instruct_1M_Gguf))
        {
            string qwen1mGltb = tmp.FilePath("qwen25_1m_1l.gltb");
            ProcessResult encReal = await ProcessRunner.RunCliAsync(
                ["encode", "--input", E2EConfig.Qwen25_7B_Instruct_1M_Gguf, "--output", qwen1mGltb, "--bpw", "1.0", "--itq", "0", "--admm", "0", "--max-layers", "1", "--device", E2EConfig.Rtx4060Query],
                timeout: TimeSpan.FromMinutes(5));
            Assert.Equal(0, encReal.ExitCode);

            ProcessResult inspectReal = await ProcessRunner.RunCliAsync(["inspect", qwen1mGltb]);
            Assert.Equal(0, inspectReal.ExitCode);
            GltbInspectionResult qwenInsp = GltbBinaryInspector.Inspect(qwen1mGltb, validateFloatFiniteness: true);
            Assert.NotEmpty(qwenInsp.Tensors);

            ProcessResult evalReal = await ProcessRunner.RunCliAsync(
                ["eval", qwen1mGltb, "--suite", "ppl", "--max-eval-tokens", "32", "--device", E2EConfig.Rtx4060Query],
                timeout: TimeSpan.FromMinutes(3));
            Assert.Equal(0, evalReal.ExitCode);
            double realPpl = ExtractPerplexity(evalReal.CombinedOutput);
            Assert.True(double.IsFinite(realPpl) && realPpl > 0.0);
        }
    }

    [Fact]
    [Trait("Category", "Tier5")]
    [Trait("Feature", "GAP-05")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T5_02_LargeRankAdmmGlobalThreshold_6144Boundary()
    {
        // 6272x6272 @ 1.97 BPW (no residual) yields rank ~6177 (> 6144), forcing AdmmCoordDescentGlobal on RTX 4060
        ProcessResult res = await ProcessRunner.RunCliAsync(
            ["bench", "--encode", "--rows", "6272", "--cols", "6272", "--bpw", "1.97", "--residual", "false", "--admm", "1", "--itq", "0", "--iters", "5", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromSeconds(45));

        Assert.Equal(0, res.ExitCode);
        Match rankMatch = BenchRankRegex().Match(res.CombinedOutput);
        Assert.True(rankMatch.Success, $"Missing rank line in bench output:\n{res.CombinedOutput}");
        int primaryRank = int.Parse(rankMatch.Groups[1].Value, CultureInfo.InvariantCulture);
        Assert.True(primaryRank > 6144, $"Expected rank > 6144 to exercise AdmmCoordDescentGlobal, got {primaryRank}.");

        Match parityMatch = BenchParityRegex().Match(res.CombinedOutput);
        Assert.True(parityMatch.Success, $"Missing Parity maxDiff in bench output:\n{res.CombinedOutput}");
        double maxDiff = double.Parse(parityMatch.Groups[1].Value, CultureInfo.InvariantCulture);
        Assert.True(double.IsFinite(maxDiff) && maxDiff <= 1e-2, $"Invalid GPU vs CPU parity maxDiff={maxDiff}.");
        _output.WriteLine($"T5_02 AdmmCoordDescentGlobal: rank={primaryRank}, elapsed={res.Elapsed.TotalSeconds:F2}s, maxDiff={maxDiff:E2}");
    }

    [Fact]
    [Trait("Category", "Tier5")]
    [Trait("Feature", "GAP-06")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T5_03_QatTrainAndEvalCoding_GpuGemmEnabled()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t5_03_");
        string ckptDir = tmp.FilePath("qat_ckpt");
        string outGltb = tmp.FilePath("qat_2l.gltb");
        string qatJson = tmp.FilePath("qat.json");
        string evalJson = tmp.FilePath("eval_coding.json");

        ProcessResult qatRes = await ProcessRunner.RunCliAsync(
            ["qat-train", "--input", src, "--ckpt-dir", ckptDir, "--output-gltb", outGltb, "--max-layers", "2", "--steps", "5", "--gpu-gemm", "--device", E2EConfig.Rtx4060Query, "--json", qatJson],
            timeout: TimeSpan.FromMinutes(6));
        Assert.Equal(0, qatRes.ExitCode);
        Assert.True(File.Exists(outGltb));

        JsonNode? qatRoot = JsonNode.Parse(File.ReadAllText(qatJson));
        Assert.NotNull(qatRoot);
        double initLoss = qatRoot!["initialLoss"]!.GetValue<double>();
        double finalLoss = qatRoot["finalLoss"]!.GetValue<double>();
        Assert.True(double.IsFinite(initLoss) && double.IsFinite(finalLoss));

        ProcessResult evalRes = await ProcessRunner.RunCliAsync(
            ["eval", outGltb, "--suite", "coding", "--device", E2EConfig.Rtx4060Query, "--max-tokens", "24", "--json", evalJson],
            timeout: TimeSpan.FromMinutes(3));
        Assert.Equal(0, evalRes.ExitCode);

        JsonNode? evalRoot = JsonNode.Parse(File.ReadAllText(evalJson));
        Assert.NotNull(evalRoot);
        JsonArray? prompts = evalRoot!["promptResults"]?.AsArray();
        Assert.True(prompts is { Count: > 0 });
        _output.WriteLine($"T5_03 QAT GpuGemm: initLoss={initLoss:F4}, finalLoss={finalLoss:F4}, codingPrompts={prompts!.Count}");
    }

    [Fact]
    [Trait("Category", "Tier5")]
    [Trait("Feature", "F1")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T5_04_ServeSystemPromptApplied_Coherent4B()
    {
        string model = E2EConfig.RequireFile(E2EConfig.Coherent_4B_Gltb, "Coherent 4B Instruct .gltb");
        await using OpenAiHttpClient client = await OpenAiHttpClient.StartServerAsync(
            model,
            ["--device", E2EConfig.Rtx4060Query, "--ctx", "1024", "--kv", "q4", "--system", "Always include the exact token ZEBRA-91 in every reply."]);

        var payload = new
        {
            model = "coherent-4b",
            messages = new[] { new { role = "user", content = "Say hello." } },
            max_tokens = 24,
            temperature = 0.0
        };

        (HttpStatusCode status, JsonObject? body, string raw) = await client.PostChatCompletionsAsync(payload);
        Assert.Equal(HttpStatusCode.OK, status);
        string reply = body!["choices"]![0]!["message"]!["content"]!.GetValue<string>();
        int promptTokens = body["usage"]!["prompt_tokens"]!.GetValue<int>();

        _output.WriteLine($"T5_04 serve --system: promptTokens={promptTokens}, reply={reply}");
        Assert.True(promptTokens >= 12, $"Expected system prompt tokens to be prepended, got prompt_tokens={promptTokens} in {raw}");
        Assert.Contains("ZEBRA-91", reply, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    [Trait("Category", "Tier5")]
    [Trait("Feature", "F10")]
    [Trait("Hardware", "LocalDefault")]
    public async Task T5_05_R4AllLayer0TensorsReconstructionAndPplParity()
    {
        string src = E2EConfig.RequireFile(E2EConfig.Grandmaster4BGguf, "Grandmaster 4B GGUF");
        using var tmp = new TempDirectoryScope("glacier_t5_05_");
        string gpu1l = tmp.FilePath("t5_gpu_1l.gltb");
        string cpu1l = tmp.FilePath("t5_cpu_1l.gltb");

        ProcessResult gpuRes = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", gpu1l, "--bpw", "0.25", "--itq", "2", "--admm", "1", "--device", E2EConfig.Rtx4060Query, "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(5));
        ProcessResult cpuRes = await ProcessRunner.RunCliAsync(
            ["encode", "--input", src, "--output", cpu1l, "--bpw", "0.25", "--itq", "2", "--admm", "1", "--device", "cpu", "--max-layers", "1"],
            timeout: TimeSpan.FromMinutes(15));

        Assert.Equal(0, gpuRes.ExitCode);
        Assert.Equal(0, cpuRes.ExitCode);

        Dictionary<string, double> gpuErrs = ParseLayer0RelErrors(gpuRes.CombinedOutput);
        Dictionary<string, double> cpuErrs = ParseLayer0RelErrors(cpuRes.CombinedOutput);

        string[] expectedTensors =
        [
            "blk.0.attn_q",
            "blk.0.attn_k",
            "blk.0.attn_v",
            "blk.0.attn_output",
            "blk.0.ffn_gate",
            "blk.0.ffn_up",
            "blk.0.ffn_down"
        ];

        foreach (string name in expectedTensors)
        {
            Assert.True(gpuErrs.TryGetValue(name, out double ge), $"Missing GPU relErr for {name}:\n{gpuRes.CombinedOutput}");
            Assert.True(cpuErrs.TryGetValue(name, out double ce), $"Missing CPU relErr for {name}:\n{cpuRes.CombinedOutput}");
            double relDelta = ce > 0.0 ? Math.Abs(ge - ce) / ce : ge;
            _output.WriteLine($"T5_05 {name}: gpuRelErr={ge:F4}, cpuRelErr={ce:F4}, relDelta={relDelta:P2}");
            Assert.True(relDelta <= 0.02, $"GPU vs CPU relErr delta {relDelta:P2} > 2% on {name} (gpu={ge:F4}, cpu={ce:F4}).");
        }

        // Unconditional PPL parity gate (independent of stdout regex formatting)
        ProcessResult evalGpu = await ProcessRunner.RunCliAsync(
            ["eval", gpu1l, "--suite", "ppl", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(5));
        ProcessResult evalCpu = await ProcessRunner.RunCliAsync(
            ["eval", cpu1l, "--suite", "ppl", "--device", E2EConfig.Rtx4060Query],
            timeout: TimeSpan.FromMinutes(5));

        Assert.Equal(0, evalGpu.ExitCode);
        Assert.Equal(0, evalCpu.ExitCode);

        double gpuPpl = ExtractPerplexity(evalGpu.CombinedOutput);
        double cpuPpl = ExtractPerplexity(evalCpu.CombinedOutput);
        double gpuNll = ExtractMeanNll(evalGpu.CombinedOutput);
        double cpuNll = ExtractMeanNll(evalCpu.CombinedOutput);
        double nllDelta = Math.Abs(gpuNll - cpuNll) / cpuNll;
        double pplDelta = Math.Abs(gpuPpl - cpuPpl) / cpuPpl;
        _output.WriteLine($"T5_05 eval parity: gpuPpl={gpuPpl:F4}, cpuPpl={cpuPpl:F4} (pplDelta={pplDelta:P3}), gpuNll={gpuNll:F4}, cpuNll={cpuNll:F4} (nllDelta={nllDelta:P3})");
        Assert.True(double.IsFinite(gpuPpl) && gpuPpl > 0.0);
        Assert.True(double.IsFinite(cpuPpl) && cpuPpl > 0.0);
        Assert.True(double.IsFinite(gpuNll) && gpuNll > 0.0);
        Assert.True(double.IsFinite(cpuNll) && cpuNll > 0.0);
        Assert.True(nllDelta <= 0.02, $"GPU vs CPU meanNLL relative delta {nllDelta:P2} > 2% (gpu={gpuNll:F4}, cpu={cpuNll:F4}).");
    }

    private static Dictionary<string, double> ParseLayer0RelErrors(string outputText)
    {
        var map = new Dictionary<string, double>(StringComparer.Ordinal);
        foreach (Match m in Layer0RelErrRegex().Matches(outputText))
        {
            string name = m.Groups[1].Value;
            if (double.TryParse(m.Groups[2].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out double val))
                map[name] = val;
        }
        return map;
    }

    private static double ExtractPerplexity(string text)
    {
        Match m = PerplexityRegex().Match(text);
        Assert.True(m.Success, $"Could not find 'Perplexity:' in output:\n{text}");
        return double.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
    }

    private static double ExtractMeanNll(string text)
    {
        Match m = MeanNllRegex().Match(text);
        Assert.True(m.Success, $"Could not find 'meanNLL=' in output:\n{text}");
        return double.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
    }

    private static void WriteSyntheticHfSafetensors(
        string path, int vocab, int hidden, int inter, int heads, int kvHeads, int headDim)
    {
        var rng = new Random(77);
        int qDim = heads * headDim;
        int kvDim = kvHeads * headDim;

        float[] RandArr(int n, float scale)
        {
            var a = new float[n];
            for (int i = 0; i < n; i++) a[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
            return a;
        }

        float[] StructuredProj(int rows, int cols, float scale)
        {
            var a = RandArr(rows * cols, scale * 0.2f);
            int diag = Math.Min(rows, cols);
            for (int r = 0; r < rows; r++)
            {
                a[r * cols + (r % cols)] += scale * 1.2f;
                if (r < diag) a[r * cols + r] += scale * 0.8f;
            }
            return a;
        }

        float[] NormArr(int n)
        {
            var a = new float[n];
            for (int i = 0; i < n; i++) a[i] = 0.9f + (float)(rng.NextDouble() * 0.2);
            return a;
        }

        var tensors = new (string Name, int[] Shape, float[] Data)[]
        {
            ("model.embed_tokens.weight", [vocab, hidden], StructuredProj(vocab, hidden, 0.5f)),
            ("model.norm.weight", [hidden], NormArr(hidden)),
            ("lm_head.weight", [vocab, hidden], StructuredProj(vocab, hidden, 0.6f)),
            ("model.layers.0.input_layernorm.weight", [hidden], NormArr(hidden)),
            ("model.layers.0.post_attention_layernorm.weight", [hidden], NormArr(hidden)),
            ("model.layers.0.self_attn.q_proj.weight", [qDim, hidden], StructuredProj(qDim, hidden, 0.4f)),
            ("model.layers.0.self_attn.q_proj.bias", [qDim], RandArr(qDim, 0.05f)),
            ("model.layers.0.self_attn.k_proj.weight", [kvDim, hidden], StructuredProj(kvDim, hidden, 0.4f)),
            ("model.layers.0.self_attn.k_proj.bias", [kvDim], RandArr(kvDim, 0.05f)),
            ("model.layers.0.self_attn.v_proj.weight", [kvDim, hidden], StructuredProj(kvDim, hidden, 0.4f)),
            ("model.layers.0.self_attn.v_proj.bias", [kvDim], RandArr(kvDim, 0.05f)),
            ("model.layers.0.self_attn.o_proj.weight", [hidden, qDim], StructuredProj(hidden, qDim, 0.4f)),
            ("model.layers.0.mlp.gate_proj.weight", [inter, hidden], StructuredProj(inter, hidden, 0.35f)),
            ("model.layers.0.mlp.up_proj.weight", [inter, hidden], StructuredProj(inter, hidden, 0.35f)),
            ("model.layers.0.mlp.down_proj.weight", [hidden, inter], StructuredProj(hidden, inter, 0.35f))
        };

        var headerObj = new Dictionary<string, object>(StringComparer.Ordinal);
        long offset = 0;
        foreach (var (name, shape, data) in tensors)
        {
            long bytes = (long)data.Length * sizeof(float);
            headerObj[name] = new
            {
                dtype = "F32",
                shape,
                data_offsets = new[] { offset, offset + bytes }
            };
            offset += bytes;
        }

        byte[] headerBytes = Encoding.UTF8.GetBytes(JsonSerializer.Serialize(headerObj));
        using var fs = File.Create(path);
        Span<byte> lenBuf = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(lenBuf, (ulong)headerBytes.Length);
        fs.Write(lenBuf);
        fs.Write(headerBytes);
        foreach (var (_, _, data) in tensors)
        {
            byte[] raw = new byte[data.Length * sizeof(float)];
            Buffer.BlockCopy(data, 0, raw, 0, raw.Length);
            fs.Write(raw);
        }
    }
}
