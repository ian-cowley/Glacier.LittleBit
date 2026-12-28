namespace Glacier.LittleBit.Tests;

using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Glacier.LittleBit.Encoder;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.IO;
using Glacier.LittleBit.Runtime;
using Xunit;

public sealed class EndToEndPipelineTests : IDisposable
{
    private readonly string _tempRoot = Path.Combine(Path.GetTempPath(), $"glacier_lbit_e2e_{Guid.NewGuid():N}");

    public static IEnumerable<object[]> AllHardwareAdapters() => GpuKernelParityTests.AllHardwareAdapters();

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_tempRoot))
                Directory.Delete(_tempRoot, recursive: true);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Best-effort temp directory cleanup.
            System.Diagnostics.Debug.WriteLine($"Temp directory cleanup ignored: {ex.Message}");
        }
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [MemberData(nameof(AllHardwareAdapters))]
    public void SafetensorsQwen3ShardedBf16_EncodesAndRunsExactParity_OnBothKvModes(int adapterIndex, string adapterName)
    {
        string hfDir = Path.Combine(_tempRoot, $"qwen3_hf_{adapterIndex}");
        string gltbPath = Path.Combine(_tempRoot, $"qwen3_{adapterIndex}.gltb");
        CreateSyntheticQwen3SafetensorsDirectory(hfDir);

        using var backend = new D3D12LittleBitBackend(adapterIndex.ToString());
        var encOpts = new EncoderOptions
        {
            TargetBpw = 1.0,
            UseResidualCompensation = true,
            JointItqIterations = 10,
            AdmmIterations = 2,
            CalibrationAlpha = 0.0f,
            EmbeddingQuantKind = GltbTensorKind.Q8_0Aligned,
            LmHeadQuantKind = GltbTensorKind.Q8_0Aligned,
            UseGpu = true
        };

        var finalCfg = ModelEncoder.EncodeModel(hfDir, gltbPath, encOpts, backend);
        Assert.Equal(GltbArchitecture.Qwen3, finalCfg.Architecture);
        Assert.True(finalCfg.HasQkNorm);
        Assert.Equal(GltbRopeLayout.NeoX, finalCfg.RopeLayout);

        using var reader = new GltbReader(gltbPath);
        int[] prompt = [1, 5, 11, 23, 7];

        foreach (KvCacheMode kvMode in new[] { KvCacheMode.Fp16, KvCacheMode.Q4_0 })
        {
            using var runner = GltbGpuRunner.Load(gltbPath, backend, ownsBackend: false, maxSeqLen: 32, kvMode: kvMode);
            var cpuRef = new CpuReferenceTransformer(reader, kvMode);

            float[] gpuLogits = new float[finalCfg.VocabSize];
            float[] cpuLogits = new float[finalCfg.VocabSize];

            int token = prompt[0];
            for (int pos = 0; pos < 7; pos++)
            {
                int gpuArgmax = runner.ForwardToken(token, pos, gpuLogits);
                int cpuArgmax = cpuRef.ForwardToken(token, pos, cpuLogits);

                float maxDiff = 0.0f;
                for (int v = 0; v < finalCfg.VocabSize; v++)
                    maxDiff = Math.Max(maxDiff, Math.Abs(cpuLogits[v] - gpuLogits[v]));

                float tol = 2e-3f;
                Assert.True(maxDiff < tol, $"[{adapterName}] Qwen3 {kvMode} pos={pos} logits diff={maxDiff}");
                Assert.Equal(cpuArgmax, gpuArgmax);

                // Also verify zero-readback GPU ArgMax matches logits argmax.
                token = pos + 1 < prompt.Length ? prompt[pos + 1] : gpuArgmax;
            }

            // Greedy Generate() end-to-end smoke check with BPE tokenizer
            var (text, stats) = runner.Generate("hello", new GenerationOptions { MaxTokens = 4, Temperature = 0.0f });
            Assert.NotNull(text);
            Assert.True(stats.GeneratedTokens > 0);
        }
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [MemberData(nameof(AllHardwareAdapters))]
    public void GgufLlamaInterleavedRope_EncodesAndRunsExactParity(int adapterIndex, string adapterName)
    {
        string ggufPath = Path.Combine(_tempRoot, $"llama_{adapterIndex}.gguf");
        string gltbPath = Path.Combine(_tempRoot, $"llama_{adapterIndex}.gltb");
        Directory.CreateDirectory(_tempRoot);
        CreateSyntheticLlamaGguf(ggufPath);

        using var backend = new D3D12LittleBitBackend(adapterIndex.ToString());
        var encOpts = new EncoderOptions
        {
            TargetBpw = 1.0,
            UseResidualCompensation = true,
            JointItqIterations = 10,
            AdmmIterations = 2,
            CalibrationAlpha = 0.5f,
            EmbeddingQuantKind = GltbTensorKind.Q4_0Aligned,
            LmHeadQuantKind = GltbTensorKind.Q4_0Aligned,
            UseGpu = true
        };

        var cfg = ModelEncoder.EncodeModel(ggufPath, gltbPath, encOpts, backend);
        Assert.Equal(GltbArchitecture.Llama, cfg.Architecture);
        Assert.Equal(GltbRopeLayout.Interleaved, cfg.RopeLayout);
        Assert.True(cfg.HasQkvBias);

        using var reader = new GltbReader(gltbPath);
        using var runner = GltbGpuRunner.Load(gltbPath, backend, ownsBackend: false, maxSeqLen: 32, kvMode: KvCacheMode.Fp16);
        var cpuRef = new CpuReferenceTransformer(reader, KvCacheMode.Fp16);

        float[] gpuLogits = new float[cfg.VocabSize];
        float[] cpuLogits = new float[cfg.VocabSize];
        int[] seq = [1, 4, 9, 12];

        for (int pos = 0; pos < seq.Length; pos++)
        {
            int gTok = runner.ForwardToken(seq[pos], pos, gpuLogits);
            int cTok = cpuRef.ForwardToken(seq[pos], pos, cpuLogits);

            float maxDiff = 0.0f;
            for (int v = 0; v < cfg.VocabSize; v++)
                maxDiff = Math.Max(maxDiff, Math.Abs(cpuLogits[v] - gpuLogits[v]));

            Assert.True(maxDiff < 2e-3f, $"[{adapterName}] Llama GGUF pos={pos} logits diff={maxDiff}");
            Assert.Equal(cTok, gTok);
        }

        // Verify standalone GPU ArgMax (zero logits readback) matches CPU argmax at the next step.
        int argmaxOnly = runner.ForwardToken(seq[0], seq.Length);
        int cpuNext = cpuRef.ForwardToken(seq[0], seq.Length, cpuLogits);
        Assert.Equal(cpuNext, argmaxOnly);
    }

    [Fact]
    public void VramBudgetGuard_BlocksPciSpillOnDiscrete8GbGpu_AllowsUnifiedApu()
    {
        var cfg70B = new GltbModelConfig
        {
            Architecture = GltbArchitecture.Llama,
            VocabSize = 128256,
            HiddenSize = 8192,
            IntermediateSize = 28672,
            NumLayers = 80,
            NumAttentionHeads = 64,
            NumKeyValueHeads = 8,
            HeadDim = 128,
            MaxPositionEmbeddings = 131072
        };

        // 4.5 GiB body + 1.1 GiB embed/head = 5.6 GiB fixed weights
        var entries = new List<GltbTensorEntry>
        {
            new() { Name = CanonicalNames.TokenEmbd, Kind = GltbTensorKind.Q4_0Aligned, Rows = 128256, Cols = 8192, ByteLength = 600L * 1024 * 1024 },
            new() { Name = CanonicalNames.Output, Kind = GltbTensorKind.Q4_0Aligned, Rows = 128256, Cols = 8192, ByteLength = 600L * 1024 * 1024 },
            new() { Name = "blk.0.attn_q", Kind = GltbTensorKind.LittleBit2, Rows = 8192, Cols = 8192, ByteLength = 4_500L * 1024 * 1024, PrimaryRank = 256, ResidualRank = 256 }
        };

        var rtx4060 = new GpuDeviceDescriptor
        {
            AdapterIndex = 0,
            Name = "NVIDIA GeForce RTX 4060 Laptop GPU",
            VendorId = 0x10DE,
            DedicatedVideoMemory = 8188UL * 1024 * 1024,
            SharedSystemMemory = 16000UL * 1024 * 1024,
            LiveLocalBudget = 7400UL * 1024 * 1024,
            LiveLocalUsage = 400UL * 1024 * 1024,
            IsUnifiedMemoryApu = false
        };

        // At 65536 FP16 context, 80-layer KV cache exceeds 8 GB -> MUST throw VramBudgetExceededException instead of spilling over PCIe.
        Assert.Throws<VramBudgetExceededException>(() =>
            VramBudgetGuard.ValidateOrThrow(cfg70B, entries, rtx4060, maxSeqLen: 65536, KvCacheMode.Fp16));

        // At 4096 Q4_0 context, fits cleanly inside RTX 4060 8 GB!
        var fit4060 = VramBudgetGuard.ValidateOrThrow(cfg70B, entries, rtx4060, maxSeqLen: 4096, KvCacheMode.Q4_0);
        Assert.True(fit4060.FitsInBudget);

        // AMD 890M APU pools shared DDR5/LPDDR5X unified memory so even 32768 FP16 fits!
        var amd890m = new GpuDeviceDescriptor
        {
            AdapterIndex = 1,
            Name = "AMD Radeon(TM) 890M Graphics",
            VendorId = 0x1002,
            DedicatedVideoMemory = 512UL * 1024 * 1024,
            SharedSystemMemory = 24000UL * 1024 * 1024,
            LiveLocalBudget = 16000UL * 1024 * 1024,
            LiveLocalUsage = 200UL * 1024 * 1024,
            IsUnifiedMemoryApu = true
        };
        var fit890m = VramBudgetGuard.ValidateOrThrow(cfg70B, entries, amd890m, maxSeqLen: 32768, KvCacheMode.Fp16);
        Assert.True(fit890m.FitsInBudget);
    }

    [Fact]
    public void GgufModelSource_DequantizesQ4K_Q5K_AndQ6K_Accurately()
    {
        Directory.CreateDirectory(_tempRoot);
        string ggufPath = Path.Combine(_tempRoot, "kquants_test.gguf");

        // Build deterministic 1x256 blocks for Q4_K (type 12), Q5_K (type 13), and Q6_K (type 14).
        byte[] q4k = new byte[144];
        MemoryMarshal.Write(q4k.AsSpan(0, 2), (Half)0.5f);   // d = 0.5
        MemoryMarshal.Write(q4k.AsSpan(2, 2), (Half)0.25f);  // dmin = 0.25
        for (int i = 0; i < 8; i++) q4k[4 + i] = (byte)(i < 4 ? 2 : 1); // sc0..3=2, m0..3=1
        for (int i = 0; i < 128; i++) q4k[16 + i] = (byte)((3) | (5 << 4)); // lo=3, hi=5

        byte[] q5k = new byte[176];
        MemoryMarshal.Write(q5k.AsSpan(0, 2), (Half)0.5f);
        MemoryMarshal.Write(q5k.AsSpan(2, 2), (Half)0.25f);
        for (int i = 0; i < 8; i++) q5k[4 + i] = (byte)(i < 4 ? 2 : 1);
        Array.Fill(q5k, (byte)0xFF, 16, 32); // all high bits set (+16)
        for (int i = 0; i < 128; i++) q5k[48 + i] = (byte)((2) | (4 << 4));

        byte[] q6k = new byte[210];
        for (int i = 0; i < 128; i++) q6k[i] = (byte)((3) | (4 << 4)); // lo=3, hi=4
        for (int i = 0; i < 64; i++) q6k[128 + i] = 0b01_01_01_01;    // +16 -> q1,q3=19-32=-13, q2,q4=20-32=-12
        for (int i = 0; i < 16; i++) q6k[192 + i] = 2;
        MemoryMarshal.Write(q6k.AsSpan(208, 2), (Half)0.5f);

        var tensors = new List<(string Name, ulong[] Dims, uint Type, byte[] Data)>
        {
            ("token_embd.weight", [256UL, 1UL], 12u, q4k),
            ("output_norm.weight", [256UL], 0u, new byte[256 * 4]),
            ("blk.0.attn_q.weight", [256UL, 1UL], 13u, q5k),
            ("blk.0.attn_k.weight", [256UL, 1UL], 14u, q6k)
        };

        using (var fs = new FileStream(ggufPath, FileMode.Create, FileAccess.Write))
        using (var bw = new BinaryWriter(fs, Encoding.UTF8))
        {
            bw.Write(0x46554747u);
            bw.Write(3u);
            bw.Write((ulong)tensors.Count);
            bw.Write(2UL);

            WriteGgufString(bw, "general.architecture"); bw.Write(8u); WriteGgufString(bw, "llama");
            WriteGgufString(bw, "llama.embedding_length"); bw.Write(4u); bw.Write(256u);

            ulong off = 0;
            var offs = new ulong[tensors.Count];
            for (int i = 0; i < tensors.Count; i++)
            {
                off = (off + 31UL) & ~31UL;
                offs[i] = off;
                off += (ulong)tensors[i].Data.Length;
            }
            for (int i = 0; i < tensors.Count; i++)
            {
                WriteGgufString(bw, tensors[i].Name);
                bw.Write((uint)tensors[i].Dims.Length);
                foreach (ulong d in tensors[i].Dims) bw.Write(d);
                bw.Write(tensors[i].Type);
                bw.Write(offs[i]);
            }
            long dataStart = (fs.Position + 31L) & ~31L;
            if (dataStart > fs.Position) bw.Write(new byte[dataStart - fs.Position]);
            for (int i = 0; i < tensors.Count; i++)
            {
                long target = dataStart + (long)offs[i];
                if (target > fs.Position) bw.Write(new byte[target - fs.Position]);
                bw.Write(tensors[i].Data);
            }
        }

        using var src = new GgufModelSource(ggufPath);
        float[] v4k = src.ReadTensorF32(CanonicalNames.TokenEmbd);
        // Sub-block 0: d1 = 0.5 * 2 = 1.0, m1 = 0.25 * 1 = 0.25 -> 1.0*3 - 0.25 = 2.75
        Assert.Equal(2.75f, v4k[0], precision: 4);
        // Sub-block 1: 1.0*5 - 0.25 = 4.75
        Assert.Equal(4.75f, v4k[32], precision: 4);

        float[] v5k = src.ReadTensorF32(CanonicalNames.LayerAttnQ(0));
        // Sub-block 0: q0 = 2 + 16 = 18 -> 1.0*18 - 0.25 = 17.75
        Assert.Equal(17.75f, v5k[0], precision: 4);
        // Sub-block 1: q1 = 4 + 16 = 20 -> 1.0*20 - 0.25 = 19.75
        Assert.Equal(19.75f, v5k[32], precision: 4);

        float[] v6k = src.ReadTensorF32(CanonicalNames.LayerAttnK(0));
        // d=0.5, sc=2 -> 1.0 * (-13) = -13.0 at index 0 & 32, and 1.0 * (-12) = -12.0 at index 64 & 96
        Assert.Equal(-13.0f, v6k[0], precision: 4);
        Assert.Equal(-13.0f, v6k[32], precision: 4);
        Assert.Equal(-12.0f, v6k[64], precision: 4);
        Assert.Equal(-12.0f, v6k[96], precision: 4);
    }

    private static void CreateSyntheticQwen3SafetensorsDirectory(string dir)
    {
        Directory.CreateDirectory(dir);
        const int vocab = 128;
        const int hidden = 128;
        const int interm = 256;
        const int layers = 2;
        const int heads = 4;
        const int kvHeads = 2;
        const int headDim = 32;

        File.WriteAllText(Path.Combine(dir, "config.json"), $$"""
        {
          "model_type": "qwen3",
          "vocab_size": {{vocab}},
          "hidden_size": {{hidden}},
          "intermediate_size": {{interm}},
          "num_hidden_layers": {{layers}},
          "num_attention_heads": {{heads}},
          "num_key_value_heads": {{kvHeads}},
          "head_dim": {{headDim}},
          "max_position_embeddings": 1024,
          "rms_norm_eps": 1e-6,
          "rope_theta": 1000000.0,
          "tie_word_embeddings": false,
          "bos_token_id": 1,
          "eos_token_id": [2, 127]
        }
        """);

        // Minimal GPT-2 style tokenizer.json
        var tokVocab = new Dictionary<string, int>();
        for (int i = 0; i < vocab - 3; i++)
        {
            char c = (char)('a' + (i % 26));
            tokVocab[$"{c}{i}"] = i;
        }
        tokVocab["hello"] = 10;
        tokVocab["<|im_start|>"] = 125;
        tokVocab["<|im_end|>"] = 126;
        tokVocab["<|endoftext|>"] = 127;

        var tokObj = new
        {
            model = new
            {
                type = "BPE",
                vocab = tokVocab,
                merges = new[] { new[] { "h", "e" } }
            },
            added_tokens = new[]
            {
                new { id = 125, content = "<|im_start|>", special = true },
                new { id = 126, content = "<|im_end|>", special = true },
                new { id = 127, content = "<|endoftext|>", special = true }
            }
        };
        File.WriteAllText(Path.Combine(dir, "tokenizer.json"), JsonSerializer.Serialize(tokObj));

        var rng = new Random(555);
        var shard1 = new List<(string Name, long[] Shape, float[] Data)>();
        var shard2 = new List<(string Name, long[] Shape, float[] Data)>();

        shard1.Add(("model.embed_tokens.weight", [vocab, hidden], MakeFloats(rng, vocab * hidden, 0.2f)));
        shard2.Add(("model.norm.weight", [hidden], MakeOnes(hidden)));
        shard2.Add(("lm_head.weight", [vocab, hidden], MakeFloats(rng, vocab * hidden, 0.1f)));

        for (int l = 0; l < layers; l++)
        {
            var target = l == 0 ? shard1 : shard2;
            target.Add(($"model.layers.{l}.input_layernorm.weight", [hidden], MakeOnes(hidden)));
            target.Add(($"model.layers.{l}.post_attention_layernorm.weight", [hidden], MakeOnes(hidden)));
            target.Add(($"model.layers.{l}.self_attn.q_proj.weight", [heads * headDim, hidden], MakeFloats(rng, heads * headDim * hidden, 0.1f)));
            target.Add(($"model.layers.{l}.self_attn.k_proj.weight", [kvHeads * headDim, hidden], MakeFloats(rng, kvHeads * headDim * hidden, 0.1f)));
            target.Add(($"model.layers.{l}.self_attn.v_proj.weight", [kvHeads * headDim, hidden], MakeFloats(rng, kvHeads * headDim * hidden, 0.1f)));
            target.Add(($"model.layers.{l}.self_attn.q_norm.weight", [headDim], MakeOnes(headDim)));
            target.Add(($"model.layers.{l}.self_attn.k_norm.weight", [headDim], MakeOnes(headDim)));
            target.Add(($"model.layers.{l}.self_attn.o_proj.weight", [hidden, heads * headDim], MakeFloats(rng, hidden * heads * headDim, 0.1f)));
            target.Add(($"model.layers.{l}.mlp.gate_proj.weight", [interm, hidden], MakeFloats(rng, interm * hidden, 0.1f)));
            target.Add(($"model.layers.{l}.mlp.up_proj.weight", [interm, hidden], MakeFloats(rng, interm * hidden, 0.1f)));
            target.Add(($"model.layers.{l}.mlp.down_proj.weight", [hidden, interm], MakeFloats(rng, hidden * interm, 0.1f)));
        }

        WriteSafetensorsBf16Shard(Path.Combine(dir, "model-00001-of-00002.safetensors"), shard1);
        WriteSafetensorsBf16Shard(Path.Combine(dir, "model-00002-of-00002.safetensors"), shard2);

        var weightMap = new Dictionary<string, string>();
        foreach (var (name, _, _) in shard1) weightMap[name] = "model-00001-of-00002.safetensors";
        foreach (var (name, _, _) in shard2) weightMap[name] = "model-00002-of-00002.safetensors";
        File.WriteAllText(
            Path.Combine(dir, "model.safetensors.index.json"),
            JsonSerializer.Serialize(new { weight_map = weightMap }));
    }

    private static void WriteSafetensorsBf16Shard(string path, List<(string Name, long[] Shape, float[] Data)> tensors)
    {
        var headerDict = new Dictionary<string, object>();
        long offset = 0;
        var payloads = new List<byte[]>(tensors.Count);
        foreach (var (name, shape, data) in tensors)
        {
            byte[] bf16 = new byte[data.Length * 2];
            Span<ushort> u16 = MemoryMarshal.Cast<byte, ushort>(bf16.AsSpan());
            for (int i = 0; i < data.Length; i++)
            {
                uint fBits = BitConverter.SingleToUInt32Bits(data[i]);
                u16[i] = (ushort)(fBits >> 16);
            }
            headerDict[name] = new { dtype = "BF16", shape, data_offsets = new[] { offset, offset + bf16.Length } };
            offset += bf16.Length;
            payloads.Add(bf16);
        }

        byte[] headerBytes = JsonSerializer.SerializeToUtf8Bytes(headerDict);
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        Span<byte> lenBuf = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(lenBuf, (ulong)headerBytes.Length);
        fs.Write(lenBuf);
        fs.Write(headerBytes);
        foreach (byte[] p in payloads) fs.Write(p);
    }

    private static void CreateSyntheticLlamaGguf(string path)
    {
        const int vocab = 64;
        const int hidden = 128;
        const int interm = 256;
        const int layers = 1;
        const int heads = 4;
        const int kvHeads = 2;
        const int headDim = 32;
        var rng = new Random(888);

        var kv = new List<(string Key, uint Type, object Val)>
        {
            ("general.architecture", 8u, "llama"),
            ("general.name", 8u, "MiniLlamaTest"),
            ("llama.embedding_length", 4u, (uint)hidden),
            ("llama.feed_forward_length", 4u, (uint)interm),
            ("llama.block_count", 4u, (uint)layers),
            ("llama.attention.head_count", 4u, (uint)heads),
            ("llama.attention.head_count_kv", 4u, (uint)kvHeads),
            ("llama.attention.key_length", 4u, (uint)headDim),
            ("llama.context_length", 4u, 512u),
            ("llama.attention.layer_norm_rms_epsilon", 6u, 1e-5f),
            ("llama.rope.freq_base", 6u, 10000.0f),
            ("tokenizer.ggml.bos_token_id", 4u, 1u),
            ("tokenizer.ggml.eos_token_id", 4u, 2u),
            ("tokenizer.ggml.model", 8u, "llama"),
            ("tokenizer.ggml.tokens", 9u, BuildVocabList(vocab))
        };

        var tensors = new List<(string Name, ulong[] Dims, uint Type, byte[] Data)>
        {
            // Store token_embd in GGML Q8_0 (dims: [ne0=hidden, ne1=vocab])
            MakeGgufQ8("token_embd.weight", vocab, hidden, MakeFloats(rng, vocab * hidden, 0.2f)),
            MakeGgufF32("output_norm.weight", [hidden], MakeOnes(hidden)),
            // Tied embeddings (omit output.weight) + layer 0 in F16 + Q8_0 + F32 biases
            MakeGgufF32("blk.0.attn_norm.weight", [hidden], MakeOnes(hidden)),
            MakeGgufF32("blk.0.ffn_norm.weight", [hidden], MakeOnes(hidden)),
            MakeGgufQ8("blk.0.attn_q.weight", heads * headDim, hidden, MakeFloats(rng, heads * headDim * hidden, 0.1f)),
            MakeGgufF16("blk.0.attn_k.weight", kvHeads * headDim, hidden, MakeFloats(rng, kvHeads * headDim * hidden, 0.1f)),
            MakeGgufF16("blk.0.attn_v.weight", kvHeads * headDim, hidden, MakeFloats(rng, kvHeads * headDim * hidden, 0.1f)),
            MakeGgufF32("blk.0.attn_q.bias", [heads * headDim], MakeFloats(rng, heads * headDim, 0.05f)),
            MakeGgufF32("blk.0.attn_k.bias", [kvHeads * headDim], MakeFloats(rng, kvHeads * headDim, 0.05f)),
            MakeGgufF32("blk.0.attn_v.bias", [kvHeads * headDim], MakeFloats(rng, kvHeads * headDim, 0.05f)),
            MakeGgufF16("blk.0.attn_output.weight", hidden, heads * headDim, MakeFloats(rng, hidden * heads * headDim, 0.1f)),
            MakeGgufQ8("blk.0.ffn_gate.weight", interm, hidden, MakeFloats(rng, interm * hidden, 0.1f)),
            MakeGgufF16("blk.0.ffn_up.weight", interm, hidden, MakeFloats(rng, interm * hidden, 0.1f)),
            MakeGgufF16("blk.0.ffn_down.weight", hidden, interm, MakeFloats(rng, hidden * interm, 0.1f))
        };

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        using var bw = new BinaryWriter(fs, Encoding.UTF8);

        bw.Write(0x46554747u); // "GGUF"
        bw.Write(3u);          // version 3
        bw.Write((ulong)tensors.Count);
        bw.Write((ulong)kv.Count);

        foreach (var (key, type, val) in kv)
        {
            WriteGgufString(bw, key);
            bw.Write(type);
            if (type == 8u) WriteGgufString(bw, (string)val);
            else if (type == 4u) bw.Write((uint)val);
            else if (type == 6u) bw.Write((float)val);
            else if (type == 9u)
            {
                var list = (List<string>)val;
                bw.Write(8u); // string array
                bw.Write((ulong)list.Count);
                foreach (string s in list) WriteGgufString(bw, s);
            }
        }

        ulong offset = 0;
        var offsets = new ulong[tensors.Count];
        for (int i = 0; i < tensors.Count; i++)
        {
            offset = (offset + 31UL) & ~31UL;
            offsets[i] = offset;
            offset += (ulong)tensors[i].Data.Length;
        }

        for (int i = 0; i < tensors.Count; i++)
        {
            var (name, dims, tType, _) = tensors[i];
            WriteGgufString(bw, name);
            bw.Write((uint)dims.Length);
            foreach (ulong d in dims) bw.Write(d);
            bw.Write(tType);
            bw.Write(offsets[i]);
        }

        long pos = fs.Position;
        long dataStart = (pos + 31L) & ~31L;
        if (dataStart > pos) bw.Write(new byte[dataStart - pos]);

        for (int i = 0; i < tensors.Count; i++)
        {
            long target = dataStart + (long)offsets[i];
            if (target > fs.Position) bw.Write(new byte[target - fs.Position]);
            bw.Write(tensors[i].Data);
        }
    }

    private static List<string> BuildVocabList(int count)
    {
        var list = new List<string>(count);
        for (int i = 0; i < count; i++) list.Add(i == 1 ? "<s>" : i == 2 ? "</s>" : $"tok{i}");
        return list;
    }

    private static void WriteGgufString(BinaryWriter bw, string s)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(s);
        bw.Write((ulong)bytes.Length);
        bw.Write(bytes);
    }

    private static (string, ulong[], uint, byte[]) MakeGgufF32(string name, ulong[] dims, float[] data) =>
        (name, dims, 0u, MemoryMarshal.AsBytes(data.AsSpan()).ToArray());

    private static (string, ulong[], uint, byte[]) MakeGgufF16(string name, int rows, int cols, float[] data)
    {
        byte[] bytes = new byte[data.Length * 2];
        var h = MemoryMarshal.Cast<byte, Half>(bytes.AsSpan());
        for (int i = 0; i < data.Length; i++) h[i] = (Half)data[i];
        return (name, [(ulong)cols, (ulong)rows], 1u, bytes);
    }

    private static (string, ulong[], uint, byte[]) MakeGgufQ8(string name, int rows, int cols, float[] data)
    {
        int blocks = cols / 32;
        byte[] bytes = new byte[rows * blocks * 34];
        for (int r = 0; r < rows; r++)
        {
            for (int b = 0; b < blocks; b++)
            {
                int srcBase = r * cols + b * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) amax = Math.Max(amax, MathF.Abs(data[srcBase + i]));
                float d = amax / 127.0f;
                float invD = d > 0.0f ? 1.0f / d : 0.0f;
                int dstBase = (r * blocks + b) * 34;
                MemoryMarshal.Write(bytes.AsSpan(dstBase, 2), (Half)d);
                for (int i = 0; i < 32; i++)
                    bytes[dstBase + 2 + i] = unchecked((byte)(sbyte)Math.Clamp((int)MathF.Round(data[srcBase + i] * invD), -127, 127));
            }
        }
        return (name, [(ulong)cols, (ulong)rows], 8u, bytes);
    }

    private static float[] MakeFloats(Random rng, int count, float scale)
    {
        float[] a = new float[count];
        for (int i = 0; i < count; i++) a[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * scale;
        return a;
    }

    private static float[] MakeOnes(int count)
    {
        float[] a = new float[count];
        Array.Fill(a, 1.0f);
        return a;
    }

    /// <summary>
    /// Independent FP32 CPU reference transformer reading the exact same encoded .gltb tensors.
    /// </summary>
    private sealed class CpuReferenceTransformer
    {
        private readonly GltbModelConfig _cfg;
        private readonly KvCacheMode _kvMode;
        private readonly float[] _embd;
        private readonly float[] _outNorm;
        private readonly float[] _lmHead;
        private readonly float[][,] _kCache;
        private readonly float[][,] _vCache;
        private readonly LayerWeights[] _layers;

        private sealed record LayerWeights(
            float[] AttnNorm, float[] FfnNorm,
            float[] Q, float[] K, float[] V, float[] O,
            float[] Gate, float[] Up, float[] Down,
            float[]? QBias, float[]? KBias, float[]? VBias,
            float[]? QNorm, float[]? KNorm);

        public CpuReferenceTransformer(GltbReader reader, KvCacheMode kvMode)
        {
            _cfg = reader.Config;
            _kvMode = kvMode;
            _embd = reader.ReadFloatTensor(CanonicalNames.TokenEmbd);
            _outNorm = reader.ReadFloatTensor(CanonicalNames.OutputNorm);
            _lmHead = (!_cfg.TiedEmbeddings && reader.HasTensor(CanonicalNames.Output))
                ? reader.ReadFloatTensor(CanonicalNames.Output)
                : _embd;

            _kCache = new float[_cfg.NumLayers][,];
            _vCache = new float[_cfg.NumLayers][,];
            _layers = new LayerWeights[_cfg.NumLayers];

            for (int l = 0; l < _cfg.NumLayers; l++)
            {
                _kCache[l] = new float[32, _cfg.NumKeyValueHeads * _cfg.HeadDim];
                _vCache[l] = new float[32, _cfg.NumKeyValueHeads * _cfg.HeadDim];
                _layers[l] = new LayerWeights(
                    reader.ReadFloatTensor(CanonicalNames.LayerAttnNorm(l)),
                    reader.ReadFloatTensor(CanonicalNames.LayerFfnNorm(l)),
                    reader.ReadFloatTensor(CanonicalNames.LayerAttnQ(l)),
                    reader.ReadFloatTensor(CanonicalNames.LayerAttnK(l)),
                    reader.ReadFloatTensor(CanonicalNames.LayerAttnV(l)),
                    reader.ReadFloatTensor(CanonicalNames.LayerAttnOutput(l)),
                    reader.ReadFloatTensor(CanonicalNames.LayerFfnGate(l)),
                    reader.ReadFloatTensor(CanonicalNames.LayerFfnUp(l)),
                    reader.ReadFloatTensor(CanonicalNames.LayerFfnDown(l)),
                    reader.HasTensor(CanonicalNames.LayerAttnQBias(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnQBias(l)) : null,
                    reader.HasTensor(CanonicalNames.LayerAttnKBias(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnKBias(l)) : null,
                    reader.HasTensor(CanonicalNames.LayerAttnVBias(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnVBias(l)) : null,
                    reader.HasTensor(CanonicalNames.LayerAttnQNorm(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnQNorm(l)) : null,
                    reader.HasTensor(CanonicalNames.LayerAttnKNorm(l)) ? reader.ReadFloatTensor(CanonicalNames.LayerAttnKNorm(l)) : null);
            }
        }

        public int ForwardToken(int tokenId, int pos, Span<float> logitsOut)
        {
            int h = _cfg.HiddenSize;
            int qDim = _cfg.NumAttentionHeads * _cfg.HeadDim;
            int kvDim = _cfg.NumKeyValueHeads * _cfg.HeadDim;
            int interm = _cfg.IntermediateSize;

            float[] x = new float[h];
            Array.Copy(_embd, tokenId * h, x, 0, h);

            float[] xNorm = new float[h];
            float[] q = new float[qDim];
            float[] k = new float[kvDim];
            float[] v = new float[kvDim];
            float[] attnOut = new float[qDim];
            float[] gate = new float[interm];
            float[] up = new float[interm];

            for (int l = 0; l < _cfg.NumLayers; l++)
            {
                var lw = _layers[l];
                RmsNorm(x, lw.AttnNorm, xNorm, _cfg.RmsNormEps);
                MatVec(lw.Q, xNorm, q, qDim, h, lw.QBias);
                MatVec(lw.K, xNorm, k, kvDim, h, lw.KBias);
                MatVec(lw.V, xNorm, v, kvDim, h, lw.VBias);

                if (lw.QNorm != null) RmsNormHeads(q, lw.QNorm, _cfg.NumAttentionHeads, _cfg.HeadDim, _cfg.RmsNormEps);
                if (lw.KNorm != null) RmsNormHeads(k, lw.KNorm, _cfg.NumKeyValueHeads, _cfg.HeadDim, _cfg.RmsNormEps);

                ApplyRope(q, _cfg.NumAttentionHeads, _cfg.HeadDim, pos, _cfg.RopeTheta, _cfg.RopeFreqScale, _cfg.RopeLayout);
                ApplyRope(k, _cfg.NumKeyValueHeads, _cfg.HeadDim, pos, _cfg.RopeTheta, _cfg.RopeFreqScale, _cfg.RopeLayout);

                if (_kvMode == KvCacheMode.Fp16)
                {
                    for (int i = 0; i < kvDim; i++)
                    {
                        _kCache[l][pos, i] = (float)(Half)k[i];
                        _vCache[l][pos, i] = (float)(Half)v[i];
                    }
                }
                else
                {
                    QuantizeDequantizeQ4Kv(k, _kCache[l], pos, _cfg.NumKeyValueHeads, _cfg.HeadDim);
                    QuantizeDequantizeQ4Kv(v, _vCache[l], pos, _cfg.NumKeyValueHeads, _cfg.HeadDim);
                }

                int grpSize = _cfg.NumAttentionHeads / _cfg.NumKeyValueHeads;
                float scale = 1.0f / MathF.Sqrt(_cfg.HeadDim);
                for (int head = 0; head < _cfg.NumAttentionHeads; head++)
                {
                    int hKv = head / grpSize;
                    float[] scores = new float[pos + 1];
                    float maxS = float.NegativeInfinity;
                    for (int t = 0; t <= pos; t++)
                    {
                        float dot = 0.0f;
                        for (int d = 0; d < _cfg.HeadDim; d++)
                            dot += q[head * _cfg.HeadDim + d] * _kCache[l][t, hKv * _cfg.HeadDim + d];
                        scores[t] = dot * scale;
                        if (scores[t] > maxS) maxS = scores[t];
                    }

                    double sumExp = 0.0;
                    for (int t = 0; t <= pos; t++)
                    {
                        scores[t] = MathF.Exp(scores[t] - maxS);
                        sumExp += scores[t];
                    }

                    for (int d = 0; d < _cfg.HeadDim; d++)
                    {
                        double acc = 0.0;
                        for (int t = 0; t <= pos; t++)
                            acc += (scores[t] / sumExp) * _vCache[l][t, hKv * _cfg.HeadDim + d];
                        attnOut[head * _cfg.HeadDim + d] = (float)acc;
                    }
                }

                MatVec(lw.O, attnOut, xNorm, h, qDim, null);
                for (int i = 0; i < h; i++) x[i] += xNorm[i];

                RmsNorm(x, lw.FfnNorm, xNorm, _cfg.RmsNormEps);
                MatVec(lw.Gate, xNorm, gate, interm, h, null);
                MatVec(lw.Up, xNorm, up, interm, h, null);
                for (int i = 0; i < interm; i++)
                {
                    float g = gate[i];
                    gate[i] = (g / (1.0f + MathF.Exp(-g))) * up[i];
                }
                MatVec(lw.Down, gate, xNorm, h, interm, null);
                for (int i = 0; i < h; i++) x[i] += xNorm[i];
            }

            RmsNorm(x, _outNorm, xNorm, _cfg.RmsNormEps);
            MatVec(_lmHead, xNorm, logitsOut, _cfg.VocabSize, h, null);

            int best = 0;
            for (int i = 1; i < _cfg.VocabSize; i++)
                if (logitsOut[i] > logitsOut[best]) best = i;
            return best;
        }

        private static void RmsNorm(float[] x, float[] w, float[] dst, float eps)
        {
            double ss = 0.0;
            for (int i = 0; i < x.Length; i++) ss += x[i] * x[i];
            float inv = 1.0f / MathF.Sqrt((float)(ss / x.Length) + eps);
            for (int i = 0; i < x.Length; i++) dst[i] = x[i] * inv * w[i];
        }

        private static void RmsNormHeads(float[] x, float[] w, int nHeads, int headDim, float eps)
        {
            for (int h = 0; h < nHeads; h++)
            {
                int off = h * headDim;
                double ss = 0.0;
                for (int d = 0; d < headDim; d++) ss += x[off + d] * x[off + d];
                float inv = 1.0f / MathF.Sqrt((float)(ss / headDim) + eps);
                for (int d = 0; d < headDim; d++) x[off + d] = x[off + d] * inv * w[d];
            }
        }

        private static void ApplyRope(float[] vec, int nHeads, int headDim, int pos, float theta, float scale, GltbRopeLayout layout)
        {
            int half = headDim / 2;
            for (int h = 0; h < nHeads; h++)
            {
                int off = h * headDim;
                for (int i = 0; i < half; i++)
                {
                    float freq = 1.0f / MathF.Pow(theta, (2.0f * i) / headDim);
                    float ang = pos * freq * scale;
                    float c = MathF.Cos(ang);
                    float s = MathF.Sin(ang);
                    int i0 = layout == GltbRopeLayout.NeoX ? off + i : off + 2 * i;
                    int i1 = layout == GltbRopeLayout.NeoX ? off + i + half : off + 2 * i + 1;
                    float v0 = vec[i0];
                    float v1 = vec[i1];
                    vec[i0] = v0 * c - v1 * s;
                    vec[i1] = v0 * s + v1 * c;
                }
            }
        }

        private static void QuantizeDequantizeQ4Kv(float[] src, float[,] cache, int pos, int nHeadsKv, int headDim)
        {
            for (int h = 0; h < nHeadsKv; h++)
            {
                int hOff = h * headDim;
                for (int blk = 0; blk < headDim; blk += 32)
                {
                    int len = Math.Min(32, headDim - blk);
                    float amax = 0.0f;
                    for (int i = 0; i < len; i++)
                        amax = Math.Max(amax, MathF.Abs(src[hOff + blk + i]));
                    float d = (float)(Half)Math.Clamp(amax / 7.0f, 0.0f, 65504.0f);
                    float invD = d > 0.0f ? 1.0f / d : 0.0f;
                    for (int i = 0; i < len; i++)
                    {
                        int q = d > 0.0f ? Math.Clamp((int)MathF.Round(src[hOff + blk + i] * invD) + 8, 0, 15) : 8;
                        cache[pos, hOff + blk + i] = (q - 8) * d;
                    }
                }
            }
        }

        private static void MatVec(float[] w, float[] x, Span<float> y, int rows, int cols, float[]? bias)
        {
            for (int r = 0; r < rows; r++)
            {
                double sum = 0.0;
                int off = r * cols;
                for (int c = 0; c < cols; c++) sum += w[off + c] * x[c];
                if (bias != null) sum += bias[r];
                y[r] = (float)sum;
            }
        }
    }
}
