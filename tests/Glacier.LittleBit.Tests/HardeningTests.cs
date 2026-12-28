namespace Glacier.LittleBit.Tests;

using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.IO;
using Glacier.LittleBit.Runtime;
using Xunit;

public sealed class HardeningTests : IDisposable
{
    private readonly string _tempRoot = Path.Combine(Path.GetTempPath(), $"glacier_lbit_harden_{Guid.NewGuid():N}");

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(_tempRoot))
                Directory.Delete(_tempRoot, recursive: true);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            System.Diagnostics.Debug.WriteLine($"HardeningTests cleanup ignored: {ex.Message}");
        }
    }

    [Fact]
    public void ArgMaxHost_ReturnsMinusOne_OnEmptyAndAllNaN_AndHandlesExtremeNegatives()
    {
        Assert.Equal(-1, GltbGpuRunner.ArgMaxHost(ReadOnlySpan<float>.Empty));
        Assert.Equal(-1, GltbGpuRunner.ArgMaxHost([float.NaN, float.NaN, float.NaN]));

        // Skips NaN and selects largest valid finite/infinite logit
        Assert.Equal(2, GltbGpuRunner.ArgMaxHost([float.NaN, -10.0f, 3.5f, float.NaN]));

        // Handles logits below -1e38f and -Infinity properly
        Assert.Equal(1, GltbGpuRunner.ArgMaxHost([float.NegativeInfinity, -2e38f, -3e38f]));
        Assert.Equal(0, GltbGpuRunner.ArgMaxHost([float.NegativeInfinity, float.NegativeInfinity]));
    }

    [Fact]
    public void SampleNextToken_ExcludesNaN_WhenAllNonNaNLogitsAreNegativeInfinity_ForFullAndTopKPaths()
    {
        string tempPath = Path.Combine(_tempRoot, "sample_nan_neginf.gltb");
        Directory.CreateDirectory(_tempRoot);
        using var runner = R3ChatServeTests.CreateTinyMockRunner(tempPath);
        var rng = new Random(12345);

        // k == n path: [ -Inf, NaN ] must pick 0, never NaN index 1
        for (int trial = 0; trial < 8; trial++)
        {
            int pickedFull = runner.SampleNextToken(
                [float.NegativeInfinity, float.NaN],
                temperature: 1.0f,
                topP: 1.0f,
                topK: 2,
                repetitionPenalty: 1.0f,
                history: [],
                rng: rng);
            Assert.Equal(0, pickedFull);

            int pickedFullLeadingNaN = runner.SampleNextToken(
                [float.NaN, float.NegativeInfinity],
                temperature: 1.0f,
                topP: 1.0f,
                topK: 2,
                repetitionPenalty: 1.0f,
                history: [],
                rng: rng);
            Assert.Equal(1, pickedFullLeadingNaN);
        }

        // k < n (min-heap) path: leading NaNs >= topK followed by -Inf tail must pick index 2, never a NaN index
        for (int trial = 0; trial < 8; trial++)
        {
            int pickedTopK = runner.SampleNextToken(
                [float.NaN, float.NaN, float.NegativeInfinity, float.NaN],
                temperature: 1.0f,
                topP: 1.0f,
                topK: 2,
                repetitionPenalty: 1.0f,
                history: [],
                rng: rng);
            Assert.Equal(2, pickedTopK);

            int pickedTopKMultipleNegInf = runner.SampleNextToken(
                [float.NaN, float.NaN, float.NegativeInfinity, float.NegativeInfinity, float.NaN],
                temperature: 1.0f,
                topP: 1.0f,
                topK: 2,
                repetitionPenalty: 1.0f,
                history: [],
                rng: rng);
            Assert.True(pickedTopKMultipleNegInf is 2 or 3, $"Expected non-NaN index 2 or 3, got {pickedTopKMultipleNegInf}");
        }

        // All-NaN across k < n and k == n must throw InvalidOperationException
        Assert.Throws<InvalidOperationException>(() =>
            runner.SampleNextToken([float.NaN, float.NaN, float.NaN], temperature: 1.0f, topP: 1.0f, topK: 2, repetitionPenalty: 1.0f, history: [], rng: rng));
        Assert.Throws<InvalidOperationException>(() =>
            runner.SampleNextToken([float.NaN, float.NaN], temperature: 1.0f, topP: 1.0f, topK: 2, repetitionPenalty: 1.0f, history: [], rng: rng));
    }

    [Fact]
    public void SafetensorsModelSource_RejectsPathTraversal_Rooted_NullByte_Empty_AndSymlinkEscape()
    {
        string modelDir = Path.Combine(_tempRoot, "model_dir");
        string outsideDir = Path.Combine(_tempRoot, "outside_dir");
        Directory.CreateDirectory(modelDir);
        Directory.CreateDirectory(outsideDir);

        File.WriteAllText(Path.Combine(modelDir, "config.json"), """{"model_type":"llama","vocab_size":8,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2}""");
        string outsideFile = Path.Combine(outsideDir, "secret.safetensors");
        File.WriteAllBytes(outsideFile, [0, 0, 0, 0, 0, 0, 0, 0]);

        string[] maliciousPaths =
        [
            "",
            "   ",
            "../outside_dir/secret.safetensors",
            @"..\outside_dir\secret.safetensors",
            "subdir/../../outside_dir/secret.safetensors",
            outsideFile,
            "/etc/passwd",
            "model.safetensors\0.evil"
        ];

        foreach (string badPath in maliciousPaths)
        {
            Assert.Throws<InvalidDataException>(() =>
                SafetensorsModelSource.ResolveContainedShardPath(modelDir, badPath));

            File.WriteAllText(
                Path.Combine(modelDir, "model.safetensors.index.json"),
                $$$"""{"weight_map":{"model.embed_tokens.weight":{{{System.Text.Json.JsonSerializer.Serialize(badPath)}}}}}""");

            Assert.Throws<InvalidDataException>(() => new SafetensorsModelSource(modelDir));
        }

        // singleShardFileName constructor argument must also enforce containment
        Assert.Throws<InvalidDataException>(() => new SafetensorsModelSource(modelDir, "../outside_dir/secret.safetensors"));

        // Valid nested shard stays accepted
        string subDir = Path.Combine(modelDir, "shards");
        Directory.CreateDirectory(subDir);
        string validResolved = SafetensorsModelSource.ResolveContainedShardPath(modelDir, "shards/model-00001.safetensors");
        Assert.StartsWith(Path.GetFullPath(modelDir) + Path.DirectorySeparatorChar, validResolved, StringComparison.OrdinalIgnoreCase);

        // Symlink escape guard (tested when OS allows unprivileged symlink creation)
        string linkPath = Path.Combine(modelDir, "escape_link.safetensors");
        bool linkCreated = false;
        try
        {
            File.CreateSymbolicLink(linkPath, outsideFile);
            linkCreated = true;
        }
        catch (Exception ex) when (ex is UnauthorizedAccessException or IOException)
        {
            // Symlink creation may require Developer Mode / admin privilege on restricted Windows runners.
        }

        if (linkCreated)
        {
            Assert.Throws<InvalidDataException>(() =>
                SafetensorsModelSource.ResolveContainedShardPath(modelDir, "escape_link.safetensors"));
        }
    }

    [Fact]
    public void LittleBitCheckpointConverter_RejectsPathTraversal_InWeightMap()
    {
        string ckptDir = Path.Combine(_tempRoot, "ckpt_traversal");
        Directory.CreateDirectory(ckptDir);
        File.WriteAllText(Path.Combine(ckptDir, "config.json"), """{"model_type":"llama","vocab_size":8,"hidden_size":8,"intermediate_size":16,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2}""");
        File.WriteAllText(
            Path.Combine(ckptDir, "model.safetensors.index.json"),
            """{"weight_map":{"model.layers.0.self_attn.q_proj.U_packed":"../outside.safetensors"}}""");

        Assert.False(LittleBitCheckpointConverter.IsLittleBitCheckpoint(ckptDir));
        Assert.Throws<InvalidDataException>(() =>
            LittleBitCheckpointConverter.ConvertToGltb(ckptDir, Path.Combine(_tempRoot, "out.gltb")));
    }

    public static IEnumerable<object[]> AllHardwareAdapters() => GpuKernelParityTests.AllHardwareAdapters();

    [Theory]
    [Trait("Hardware", "Gpu")]
    [MemberData(nameof(AllHardwareAdapters))]
    public void ArgMaxShader_HandlesAllNaN_PartialNaN_And_ExtremeNegatives(int adapterIndex, string adapterName)
    {
        using var backend = new D3D12LittleBitBackend(adapterIndex.ToString());

        // 1. All-NaN logits -> 0xFFFFFFFFu (-1)
        float[] allNan = Enumerable.Repeat(float.NaN, 513).ToArray();
        using (var dLogits = backend.UploadFloatBuffer(allNan))
        using (var dOut = backend.CreateBuffer(16UL))
        {
            backend.BeginCommandList();
            backend.DispatchArgMax(dLogits, dOut, allNan.Length);
            backend.EndAndSubmit(wait: true);
            uint actual = backend.DownloadSingleUInt32(dOut);
            Assert.Equal(uint.MaxValue, actual);
        }

        // 2. Partial NaN logits -> skips NaN and picks largest finite logit
        float[] mixedNan = Enumerable.Repeat(float.NaN, 513).ToArray();
        mixedNan[17] = -5.0f;
        mixedNan[400] = 2.25f;
        using (var dLogits = backend.UploadFloatBuffer(mixedNan))
        using (var dOut = backend.CreateBuffer(16UL))
        {
            backend.BeginCommandList();
            backend.DispatchArgMax(dLogits, dOut, mixedNan.Length);
            backend.EndAndSubmit(wait: true);
            uint actual = backend.DownloadSingleUInt32(dOut);
            Assert.Equal(400u, actual);
        }

        // 3. Logits < -1e38f and -Infinity -> picks -2e38f over -3e38f and -Infinity
        float[] extremeNeg = [float.NegativeInfinity, -3e38f, -2e38f, float.NegativeInfinity];
        using (var dLogits = backend.UploadFloatBuffer(extremeNeg))
        using (var dOut = backend.CreateBuffer(16UL))
        {
            backend.BeginCommandList();
            backend.DispatchArgMax(dLogits, dOut, extremeNeg.Length);
            backend.EndAndSubmit(wait: true);
            uint actual = backend.DownloadSingleUInt32(dOut);
            Assert.Equal(2u, actual);
        }

        _ = adapterName;
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [MemberData(nameof(AllHardwareAdapters))]
    public void RmsNormHeadsRoPE_HeadDim512_MatchesSeparateDispatches(int adapterIndex, string adapterName)
    {
        using var backend = new D3D12LittleBitBackend(adapterIndex.ToString());
        var rng = new Random(777);
        const int nHeadsQ = 8;
        const int nHeadsKv = 2;
        const int headDim = 512;

        foreach (var layout in new[] { GltbRopeLayout.NeoX, GltbRopeLayout.Interleaved })
        {
            float[] qInit = new float[nHeadsQ * headDim];
            float[] kInit = new float[nHeadsKv * headDim];
            float[] normW = new float[headDim * 2];
            for (int i = 0; i < qInit.Length; i++) qInit[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            for (int i = 0; i < kInit.Length; i++) kInit[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            for (int i = 0; i < normW.Length; i++) normW[i] = 0.5f + (float)rng.NextDouble();

            using var dW = backend.UploadFloatBuffer(normW);
            using var dQRef = backend.UploadFloatBuffer(qInit);
            using var dKRef = backend.UploadFloatBuffer(kInit);
            using var dQFused = backend.UploadFloatBuffer(qInit);
            using var dKFused = backend.UploadFloatBuffer(kInit);

            ulong qOff = 0UL;
            ulong kOff = (ulong)headDim * sizeof(float);

            backend.BeginCommandList();
            backend.DispatchRmsNormHeads(dQRef, dW, qOff, nHeadsQ, headDim, 1e-6f);
            backend.DispatchRmsNormHeads(dKRef, dW, kOff, nHeadsKv, headDim, 1e-6f);
            backend.Barrier([dQRef, dKRef]);
            backend.DispatchRoPE(dQRef, dKRef, nHeadsQ, nHeadsKv, headDim, 19, 1_000_000f, 1.0f, layout);
            backend.EndAndSubmit(wait: true);

            backend.BeginCommandList();
            backend.DispatchRmsNormHeadsRoPE(dQFused, dKFused, dW, qOff, kOff, true, true, nHeadsQ, nHeadsKv, headDim, 1e-6f, 19, 1_000_000f, 1.0f, layout);
            backend.EndAndSubmit(wait: true);

            float[] qRef = new float[qInit.Length], qFused = new float[qInit.Length];
            float[] kRef = new float[kInit.Length], kFused = new float[kInit.Length];
            backend.DownloadFloats(dQRef, qRef);
            backend.DownloadFloats(dQFused, qFused);
            backend.DownloadFloats(dKRef, kRef);
            backend.DownloadFloats(dKFused, kFused);

            float maxQDiff = 0.0f;
            for (int i = 0; i < qRef.Length; i++) maxQDiff = Math.Max(maxQDiff, Math.Abs(qRef[i] - qFused[i]));
            float maxKDiff = 0.0f;
            for (int i = 0; i < kRef.Length; i++) maxKDiff = Math.Max(maxKDiff, Math.Abs(kRef[i] - kFused[i]));

            Assert.True(maxQDiff < 1e-4f, $"[{adapterName}] headDim=512 Q diff={maxQDiff} ({layout})");
            Assert.True(maxKDiff < 1e-4f, $"[{adapterName}] headDim=512 K diff={maxKDiff} ({layout})");
        }
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [MemberData(nameof(AllHardwareAdapters))]
    public void D3D12ComputeDevice_DoubleBufferedUploadOver32MiB_RoundTripsExactBytes(int adapterIndex, string adapterName)
    {
        using var device = new D3D12ComputeDevice(adapterIndex.ToString());
        const int byteCount = 40 * 1024 * 1024 + 12345; // Exercises >2x 16 MiB double-buffered staging slots + tail
        byte[] src = new byte[byteCount];
        new Random(20261127).NextBytes(src);

        using var defaultBuf = device.CreateDefaultBuffer((ulong)byteCount);
        device.UploadToDefault(defaultBuf, src);

        byte[] dst = new byte[byteCount];
        device.DownloadFromDefault(defaultBuf, dst);
        Assert.Equal(src, dst);
        _ = adapterName;
    }

    [Theory]
    [Trait("Hardware", "Gpu")]
    [MemberData(nameof(AllHardwareAdapters))]
    public void D3D12EncoderBackend_DeterministicDisposal_LeavesNoTmpFiles(int adapterIndex, string adapterName)
    {
        using (var device = new D3D12ComputeDevice(adapterIndex.ToString()))
        {
            for (int i = 0; i < 3; i++)
            {
                using var enc = new D3D12EncoderBackend(device);
                float[] data = new float[64 * 64];
                using var buf = enc.UploadFloats(data);
                enc.ReturnBuffer(buf);
            }
        }

        GC.Collect();
        GC.WaitForPendingFinalizers();

        string cacheDir = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "GlacierLittleBit",
            "ShaderCache");
        if (Directory.Exists(cacheDir))
        {
            Assert.Empty(Directory.GetFiles(cacheDir, "*.tmp"));
        }

        _ = adapterName;
    }
}
