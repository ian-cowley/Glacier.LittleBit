namespace Glacier.LittleBit.Tests;

using System;
using System.Buffers.Binary;
using System.IO;
using System.Text;
using Glacier.LittleBit.Encoder;
using Glacier.LittleBit.Format;
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.Runtime;
using Xunit;

public sealed class BoundaryValidationTests
{
    private static MemoryStream BuildRawGltbStream(string headerJson, int payloadBytes = 64)
    {
        byte[] jsonBytes = Encoding.UTF8.GetBytes(headerJson);
        var ms = new MemoryStream();
        Span<byte> prefix = stackalloc byte[GltbWriter.DataAlignment];
        prefix.Clear();
        BinaryPrimitives.WriteUInt32LittleEndian(prefix.Slice(0, 4), GltbWriter.Magic);
        BinaryPrimitives.WriteUInt32LittleEndian(prefix.Slice(4, 4), GltbWriter.Version);
        ulong jsonOffset = (ulong)(GltbWriter.DataAlignment + payloadBytes);
        BinaryPrimitives.WriteUInt64LittleEndian(prefix.Slice(8, 8), jsonOffset);
        BinaryPrimitives.WriteUInt64LittleEndian(prefix.Slice(16, 8), (ulong)jsonBytes.Length);
        BinaryPrimitives.WriteUInt64LittleEndian(prefix.Slice(24, 8), GltbWriter.DataAlignment);
        ms.Write(prefix);
        if (payloadBytes > 0)
            ms.Write(new byte[payloadBytes]);
        ms.Write(jsonBytes);
        ms.Seek(0, SeekOrigin.Begin);
        return ms;
    }

    [Fact]
    public void GltbReader_RejectsUndefinedTensorKindAndInvalidDimensions()
    {
        string badKindJson = """
        {"Config":{},"Tokenizer":{},"Tensors":[{"Name":"token_embd.weight","Kind":99,"Rows":4,"Cols":4,"ByteOffset":64,"ByteLength":16}]}
        """;
        using (var ms = BuildRawGltbStream(badKindJson))
        {
            var ex = Assert.Throws<InvalidDataException>(() => new GltbReader(ms, leaveOpen: true));
            Assert.Contains("token_embd.weight", ex.Message, StringComparison.Ordinal);
        }

        string badSalientKindJson = """
        {"Config":{},"Tokenizer":{},"Tensors":[{"Name":"blk.0.attn_q.weight","Kind":6,"SalientWeightKind":77,"Rows":4,"Cols":4,"ByteOffset":64,"ByteLength":16}]}
        """;
        using (var ms = BuildRawGltbStream(badSalientKindJson))
        {
            Assert.Throws<InvalidDataException>(() => new GltbReader(ms, leaveOpen: true));
        }

        string zeroRowsJson = """
        {"Config":{},"Tokenizer":{},"Tensors":[{"Name":"blk.0.attn_q.weight","Kind":1,"Rows":0,"Cols":4,"ByteOffset":64,"ByteLength":16}]}
        """;
        using (var ms = BuildRawGltbStream(zeroRowsJson))
        {
            Assert.Throws<InvalidDataException>(() => new GltbReader(ms, leaveOpen: true));
        }
    }

    [Theory]
    [InlineData("""{"Config":{"RopeFreqScale":0.0},"Tokenizer":{},"Tensors":[]}""")]
    [InlineData("""{"Config":{"RopeFreqScale":-0.5},"Tokenizer":{},"Tensors":[]}""")]
    [InlineData("""{"Config":{"RopeTheta":0.0},"Tokenizer":{},"Tensors":[]}""")]
    [InlineData("""{"Config":{"RmsNormEps":0.0},"Tokenizer":{},"Tensors":[]}""")]
    [InlineData("""{"Config":{"RopeScalingFactor":-1.0},"Tokenizer":{},"Tensors":[]}""")]
    [InlineData("""{"Config":{"RopeScalingType":"yarn","RopeScalingFactor":0.0},"Tokenizer":{},"Tensors":[]}""")]
    [InlineData("""{"Config":{"RopeScalingType":"yarn","RopeScalingFactor":-2.0},"Tokenizer":{},"Tensors":[]}""")]
    [InlineData("""{"Config":{"RopeScalingType":"linear","RopeScalingFactor":0.0},"Tokenizer":{},"Tensors":[]}""")]
    [InlineData("""{"Config":{"RopeScalingType":"yarn","RopeScalingFactor":4.0,"RopeYarnBetaFast":0.0},"Tokenizer":{},"Tensors":[]}""")]
    [InlineData("""{"Config":{"RopeScalingType":"yarn","RopeScalingFactor":4.0,"RopeYarnBetaSlow":-1.0},"Tokenizer":{},"Tensors":[]}""")]
    [InlineData("""{"Config":{"RopeScalingType":"yarn","RopeScalingFactor":4.0,"RopeYarnAttnFactor":0.0},"Tokenizer":{},"Tensors":[]}""")]
    [InlineData("""{"Config":{"Architecture":99},"Tokenizer":{},"Tensors":[]}""")]
    [InlineData("""{"Config":{"RopeLayout":99},"Tokenizer":{},"Tensors":[]}""")]
    [InlineData("""{"Config":{"EmbedQuantKind":99},"Tokenizer":{},"Tensors":[]}""")]
    [InlineData("""{"Config":{"LmHeadQuantKind":99},"Tokenizer":{},"Tensors":[]}""")]
    public void GltbReader_RejectsInvalidConfigHyperparametersBeforeNormalization(string headerJson)
    {
        using var ms = BuildRawGltbStream(headerJson, payloadBytes: 0);
        var ex = Assert.Throws<InvalidDataException>(() => new GltbReader(ms, leaveOpen: true));
        Assert.DoesNotContain("NaN", ex.Message, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("Infinity", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void ComputeYarnParameters_RejectsNonPositiveAndNonFiniteRopeParametersWithoutEmittingNaN()
    {
        var baseCfg = new GltbModelConfig
        {
            HeadDim = 128,
            MaxPositionEmbeddings = 131072,
            RopeTheta = 1_000_000f,
            RopeFreqScale = 1.0f,
            RopeScalingType = "yarn",
            RopeScalingFactor = 4.0f,
            RopeYarnBetaFast = 32.0f,
            RopeYarnBetaSlow = 1.0f,
            RopeYarnAttnFactor = 1.1386f
        };

        GltbModelConfig[] invalidCases =
        [
            baseCfg with { RopeFreqScale = 0.0f },
            baseCfg with { RopeFreqScale = float.NaN },
            baseCfg with { RopeTheta = -10.0f },
            baseCfg with { RopeTheta = float.PositiveInfinity },
            baseCfg with { RopeScalingFactor = 0.0f },
            baseCfg with { RopeScalingFactor = -1.0f },
            baseCfg with { RopeScalingFactor = float.NaN },
            baseCfg with { RopeYarnBetaFast = 0.0f },
            baseCfg with { RopeYarnBetaSlow = -0.5f },
            baseCfg with { RopeYarnAttnFactor = 0.0f },
            baseCfg with { RopeYarnAttnFactor = float.NaN }
        ];

        foreach (var bad in invalidCases)
        {
            var ex = Assert.Throws<InvalidDataException>(() => GltbGpuRunner.ComputeYarnParameters(bad));
            Assert.DoesNotContain("NaN", ex.Message, StringComparison.OrdinalIgnoreCase);
            Assert.DoesNotContain("Infinity", ex.Message, StringComparison.OrdinalIgnoreCase);
        }

        // Valid RopeScalingFactor = 1.0f with Yarn remains accepted as no-op scaling
        var (_, _, inv, attn) = GltbGpuRunner.ComputeYarnParameters(baseCfg with { RopeScalingFactor = 1.0f, RopeYarnAttnFactor = 1.0f });
        Assert.Equal(1.0f, inv);
        Assert.Equal(1.0f, attn);
    }

    [Fact]
    public void VramBudgetGuard_RejectsUndefinedTensorKind()
    {
        var cfg = new GltbModelConfig
        {
            NumLayers = 1,
            HiddenSize = 64,
            IntermediateSize = 128,
            VocabSize = 64,
            NumAttentionHeads = 2,
            NumKeyValueHeads = 2,
            HeadDim = 32,
            MaxPositionEmbeddings = 1024
        };
        var dev = new GpuDeviceDescriptor
        {
            AdapterIndex = 0,
            Name = "Test GPU",
            DedicatedVideoMemory = 8UL * 1024 * 1024 * 1024,
            LiveLocalBudget = 7_500_000_000UL
        };
        var badEntries = new[]
        {
            new GltbTensorEntry
            {
                Name = "token_embd.weight",
                Kind = (GltbTensorKind)99,
                Rows = 64,
                Cols = 64,
                ByteLength = 4096
            }
        };

        Assert.Throws<InvalidDataException>(() =>
            VramBudgetGuard.EstimateRequirements(cfg, badEntries, dev, maxSeqLen: 512, KvCacheMode.Fp16));
    }

    [Fact]
    public void LittleBit2GpuEncoder_RejectsInvalidEncoderOptions()
    {
        using var encoder = new LittleBit2GpuEncoder(backend: null);
        float[] weights = new float[16 * 16];

        EncoderOptions[] invalidOpts =
        [
            new EncoderOptions { TargetBpw = 0.0 },
            new EncoderOptions { TargetBpw = -0.5 },
            new EncoderOptions { TargetBpw = 16.0 },
            new EncoderOptions { TargetBpw = double.NaN },
            new EncoderOptions { AdmmIterations = -1 },
            new EncoderOptions { JointItqIterations = -1 },
            new EncoderOptions { CalibrationAlpha = -0.1f },
            new EncoderOptions { CalibrationAlpha = float.NaN },
            new EncoderOptions { ExplicitRank = 0 }
        ];

        foreach (var opts in invalidOpts)
        {
            var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
                encoder.EncodeMatrix("test.weight", weights, 16, 16, opts));
            Assert.DoesNotContain("NaN", ex.Message, StringComparison.OrdinalIgnoreCase);
            Assert.DoesNotContain("Infinity", ex.Message, StringComparison.OrdinalIgnoreCase);
        }

        // Valid boundary edge options must succeed
        var (ltb, _) = encoder.EncodeMatrix("test.weight", weights, 16, 16, new EncoderOptions
        {
            TargetBpw = 0.10,
            AdmmIterations = 0,
            JointItqIterations = 0,
            CalibrationAlpha = 0.0f,
            UseGpu = false
        });
        Assert.True(ltb.Primary.Rank >= 1);
    }
}
