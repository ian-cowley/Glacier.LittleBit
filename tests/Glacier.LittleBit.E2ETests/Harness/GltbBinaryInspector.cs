using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Glacier.LittleBit.E2ETests.Harness;

public sealed record GltbHeader(
    string Magic,
    uint Version,
    ulong MetadataOffset,
    ulong MetadataLength,
    ulong TensorDataOffset,
    byte[] Reserved);

public sealed record Ltb2SubHeader(
    string Magic,
    uint Version,
    uint Rows,
    uint Cols,
    uint Stages,
    uint Rank);

public sealed record Slt1SalientBlock(
    long BlockFileOffset,
    uint Magic,
    uint SalientCount,
    uint WeightKind,
    uint Reserved,
    IReadOnlyList<uint> ColumnIndices,
    long DenseWeightsBytes);

public sealed record GltbTensorInfo(
    string Name,
    int Kind,
    int Rows,
    int Cols,
    ulong ByteOffset,
    ulong ByteLength,
    int PrimaryRank,
    int ResidualRank,
    int SalientCount,
    Ltb2SubHeader? Ltb2Header,
    Slt1SalientBlock? SalientBlock);

public sealed record GltbInspectionResult(
    long FileSize,
    GltbHeader Header,
    JsonObject MetadataRoot,
    JsonObject Config,
    JsonObject Tokenizer,
    IReadOnlyList<GltbTensorInfo> Tensors);

public static class GltbBinaryInspector
{
    public const uint Slt1Magic = 0x534C5431; // "SLT1" little-endian ASCII
    public const int KindLittleBit2 = 1;
    public const int KindQ8_0Aligned = 2;
    public const int KindQ4_0Aligned = 3;
    public const int KindF16 = 4;
    public const int KindF32 = 5;
    public const int KindLittleBit2Hybrid = 6;

    public static GltbInspectionResult Inspect(string path, bool validateFloatFiniteness = true)
    {
        if (!File.Exists(path))
        {
            throw new FileNotFoundException($"GLTB file not found: '{path}'.", path);
        }

        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        long fileSize = fs.Length;
        if (fileSize < 64)
        {
            throw new InvalidDataException($"GLTB file '{path}' is too small ({fileSize} bytes < 64-byte header).");
        }

        Span<byte> hdrBytes = stackalloc byte[64];
        fs.ReadExactly(hdrBytes);

        string magic = Encoding.ASCII.GetString(hdrBytes[..4]);
        if (magic != "GLTB")
        {
            throw new InvalidDataException($"Invalid GLTB magic '{magic}' (expected 'GLTB').");
        }

        uint version = BinaryPrimitives.ReadUInt32LittleEndian(hdrBytes.Slice(4, 4));
        ulong metaOffset = BinaryPrimitives.ReadUInt64LittleEndian(hdrBytes.Slice(8, 8));
        ulong metaLength = BinaryPrimitives.ReadUInt64LittleEndian(hdrBytes.Slice(16, 8));
        ulong tensorDataOffset = BinaryPrimitives.ReadUInt64LittleEndian(hdrBytes.Slice(24, 8));
        byte[] reserved = hdrBytes.Slice(32, 32).ToArray();

        if (version != 1u)
        {
            throw new InvalidDataException($"Unsupported GLTB version {version} (expected 1).");
        }

        if (tensorDataOffset != 64ul)
        {
            throw new InvalidDataException($"Expected TensorDataOffset == 64, found {tensorDataOffset}.");
        }

        if (reserved.Any(b => b != 0))
        {
            throw new InvalidDataException("GLTB header Reserved[32] must be all zero bytes.");
        }

        if (metaOffset < 64ul || metaOffset % 64ul != 0ul)
        {
            throw new InvalidDataException($"MetadataOffset {metaOffset} must be >= 64 and 64-byte aligned.");
        }

        if (metaOffset + metaLength > (ulong)fileSize || metaLength == 0)
        {
            throw new InvalidDataException($"Metadata range [{metaOffset}..{metaOffset + metaLength}) exceeds file size {fileSize}.");
        }

        var header = new GltbHeader(magic, version, metaOffset, metaLength, tensorDataOffset, reserved);

        byte[] metaBuf = new byte[checked((int)metaLength)];
        fs.Position = checked((long)metaOffset);
        fs.ReadExactly(metaBuf);

        JsonObject root = JsonNode.Parse(metaBuf)?.AsObject()
            ?? throw new InvalidDataException("GLTB metadata trailer did not parse as a JSON object.");

        JsonObject config = root["Config"]?.AsObject()
            ?? throw new InvalidDataException("GLTB metadata missing 'Config' object.");
        JsonObject tokenizer = root["Tokenizer"]?.AsObject()
            ?? throw new InvalidDataException("GLTB metadata missing 'Tokenizer' object.");
        JsonArray tensorsArr = root["Tensors"]?.AsArray()
            ?? throw new InvalidDataException("GLTB metadata missing 'Tensors' array.");

        var tensors = new List<GltbTensorInfo>(tensorsArr.Count);
        Span<byte> ltbBytes = stackalloc byte[24];
        foreach (JsonNode? node in tensorsArr)
        {
            JsonObject obj = node?.AsObject()
                ?? throw new InvalidDataException("GLTB 'Tensors' element is not an object.");

            string name = obj["Name"]?.GetValue<string>() ?? throw new InvalidDataException("Tensor missing Name.");
            int kind = obj["Kind"]?.GetValue<int>() ?? throw new InvalidDataException($"Tensor '{name}' missing Kind.");
            int rows = obj["Rows"]?.GetValue<int>() ?? throw new InvalidDataException($"Tensor '{name}' missing Rows.");
            int cols = obj["Cols"]?.GetValue<int>() ?? throw new InvalidDataException($"Tensor '{name}' missing Cols.");
            ulong byteOffset = obj["ByteOffset"]?.GetValue<ulong>() ?? throw new InvalidDataException($"Tensor '{name}' missing ByteOffset.");
            ulong byteLength = obj["ByteLength"]?.GetValue<ulong>() ?? throw new InvalidDataException($"Tensor '{name}' missing ByteLength.");
            int primaryRank = obj["PrimaryRank"]?.GetValue<int>() ?? 0;
            int residualRank = obj["ResidualRank"]?.GetValue<int>() ?? 0;
            int salientCountJson = obj["SalientCount"]?.GetValue<int>() ?? 0;

            if (byteOffset < tensorDataOffset || byteOffset % 16ul != 0ul)
            {
                throw new InvalidDataException($"Tensor '{name}' ByteOffset {byteOffset} is unaligned or inside header.");
            }

            if (byteOffset + byteLength > metaOffset)
            {
                throw new InvalidDataException($"Tensor '{name}' range [{byteOffset}..{byteOffset + byteLength}) overlaps metadata at {metaOffset}.");
            }

            Ltb2SubHeader? ltb2 = null;
            Slt1SalientBlock? slt1 = null;

            if (kind == KindLittleBit2 || kind == KindLittleBit2Hybrid)
            {
                if (byteLength < 24ul)
                {
                    throw new InvalidDataException($"Tensor '{name}' Kind={kind} ByteLength {byteLength} < 24.");
                }

                fs.Position = checked((long)byteOffset);
                fs.ReadExactly(ltbBytes);

                string ltbMagic = Encoding.ASCII.GetString(ltbBytes[..4]);
                if (ltbMagic != "LTB2")
                {
                    throw new InvalidDataException($"Tensor '{name}' Kind={kind} expected 'LTB2' magic, found '{ltbMagic}'.");
                }

                ltb2 = new Ltb2SubHeader(
                    ltbMagic,
                    BinaryPrimitives.ReadUInt32LittleEndian(ltbBytes.Slice(4, 4)),
                    BinaryPrimitives.ReadUInt32LittleEndian(ltbBytes.Slice(8, 4)),
                    BinaryPrimitives.ReadUInt32LittleEndian(ltbBytes.Slice(12, 4)),
                    BinaryPrimitives.ReadUInt32LittleEndian(ltbBytes.Slice(16, 4)),
                    BinaryPrimitives.ReadUInt32LittleEndian(ltbBytes.Slice(20, 4)));

                if (ltb2.Rows != (uint)rows || ltb2.Cols != (uint)cols)
                {
                    throw new InvalidDataException(
                        $"Tensor '{name}' LTB2 shape ({ltb2.Rows}x{ltb2.Cols}) mismatches metadata ({rows}x{cols}).");
                }

                if (kind == KindLittleBit2Hybrid)
                {
                    slt1 = ParseSlt1Block(fs, name, byteOffset, byteLength, rows, cols, salientCountJson);
                }
            }
            else if (kind == KindF32 && validateFloatFiniteness)
            {
                ValidateF32TensorFinite(fs, name, byteOffset, byteLength);
            }

            tensors.Add(new GltbTensorInfo(
                name,
                kind,
                rows,
                cols,
                byteOffset,
                byteLength,
                primaryRank,
                residualRank,
                salientCountJson,
                ltb2,
                slt1));
        }

        return new GltbInspectionResult(fileSize, header, root, config, tokenizer, tensors);
    }

    private static Slt1SalientBlock ParseSlt1Block(
        FileStream fs,
        string tensorName,
        ulong byteOffset,
        ulong byteLength,
        int rows,
        int cols,
        int expectedSalientCount)
    {
        byte[] payload = new byte[checked((int)byteLength)];
        fs.Position = checked((long)byteOffset);
        fs.ReadExactly(payload);

        // Find 16-byte aligned "SLT1" header inside the tensor payload (after the 24-byte LTB2 header).
        int foundOffset = -1;
        for (int off = 32; off <= payload.Length - 16; off += 16)
        {
            uint candidateMagic = BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(off, 4));
            if (candidateMagic != Slt1Magic)
            {
                continue;
            }

            uint salCount = BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(off + 4, 4));
            uint wKind = BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(off + 8, 4));
            uint res = BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(off + 12, 4));

            if (res == 0 &&
                (wKind == KindF16 || wKind == KindQ8_0Aligned) &&
                salCount > 0 &&
                salCount <= (uint)cols &&
                (expectedSalientCount <= 0 || salCount == (uint)expectedSalientCount))
            {
                long idxBytes = Align16((long)salCount * 4L);
                long denseBytes = ComputeDenseSalientBytes(rows, (int)salCount, (int)wKind);
                long endOffset = off + 16L + idxBytes + denseBytes;
                if (endOffset <= payload.Length)
                {
                    if (payload.Length - endOffset < 64L)
                    {
                        foundOffset = off;
                        break;
                    }

                    if (foundOffset < 0)
                    {
                        foundOffset = off;
                    }
                }
            }
        }

        if (foundOffset < 0)
        {
            throw new InvalidDataException($"Hybrid tensor '{tensorName}' (Kind=6) missing valid 16B-aligned 'SLT1' SalientBlock.");
        }

        uint salientCount = BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(foundOffset + 4, 4));
        uint weightKind = BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(foundOffset + 8, 4));
        uint reserved = BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(foundOffset + 12, 4));

        if (expectedSalientCount > 0 && salientCount != (uint)expectedSalientCount)
        {
            throw new InvalidDataException(
                $"Hybrid tensor '{tensorName}' SLT1 SalientCount={salientCount} mismatches metadata SalientCount={expectedSalientCount}.");
        }

        int idxStart = foundOffset + 16;
        var colIndices = new uint[salientCount];
        for (int i = 0; i < (int)salientCount; i++)
        {
            uint colIdx = BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(idxStart + i * 4, 4));
            if (colIdx >= (uint)cols)
            {
                throw new InvalidDataException($"Hybrid tensor '{tensorName}' salient colIdx[{i}]={colIdx} >= Cols={cols}.");
            }
            colIndices[i] = colIdx;
        }

        long denseWeightBytes = ComputeDenseSalientBytes(rows, (int)salientCount, (int)weightKind);
        long blockFileOffset = checked((long)byteOffset) + foundOffset;
        if (blockFileOffset % 16 != 0)
        {
            throw new InvalidDataException($"Hybrid tensor '{tensorName}' SLT1 block file offset {blockFileOffset} is not 16-byte aligned.");
        }

        return new Slt1SalientBlock(blockFileOffset, Slt1Magic, salientCount, weightKind, reserved, colIndices, denseWeightBytes);
    }

    private static long ComputeDenseSalientBytes(int rows, int salientCount, int weightKind)
    {
        if (weightKind == KindF16)
        {
            return Align16((long)rows * salientCount * 2L);
        }

        // Q8_0Aligned: 32 elements per block -> 36 bytes/block (2B F16 scale + 2B pad + 32B int8 quants).
        long blocksPerRow = (salientCount + 31L) / 32L;
        return Align16((long)rows * blocksPerRow * 36L);
    }

    private static long Align16(long value) => (value + 15L) & ~15L;

    private static void ValidateF32TensorFinite(FileStream fs, string name, ulong byteOffset, ulong byteLength)
    {
        if (byteLength > 16 * 1024 * 1024)
        {
            return;
        }

        byte[] buf = new byte[checked((int)byteLength)];
        fs.Position = checked((long)byteOffset);
        fs.ReadExactly(buf);

        for (int i = 0; i + 4 <= buf.Length; i += 4)
        {
            float val = BinaryPrimitives.ReadSingleLittleEndian(buf.AsSpan(i, 4));
            if (!float.IsFinite(val))
            {
                throw new InvalidDataException($"Tensor '{name}' contains non-finite float value {val} at offset {i}.");
            }
        }
    }

    public static void CreateMinimalSyntheticGltb(
        string outputPath,
        int rows = 16,
        int cols = 64,
        int tensorKind = KindLittleBit2,
        double ropeTheta = 500000.0,
        JsonObject? extraConfigFields = null)
    {
        // Build a minimal valid 1-layer .gltb v1 file with 64B alignment for Tier 2 boundary tests.
        int tensorBytesLen = Math.Max(64, Align64Int(rows * cols));
        byte[] tensorBytes = new byte[tensorBytesLen];
        if (tensorKind == KindLittleBit2 || tensorKind == KindLittleBit2Hybrid)
        {
            Encoding.ASCII.GetBytes("LTB2", tensorBytes.AsSpan(0, 4));
            BinaryPrimitives.WriteUInt32LittleEndian(tensorBytes.AsSpan(4, 4), 1u);
            BinaryPrimitives.WriteUInt32LittleEndian(tensorBytes.AsSpan(8, 4), (uint)rows);
            BinaryPrimitives.WriteUInt32LittleEndian(tensorBytes.AsSpan(12, 4), (uint)cols);
            BinaryPrimitives.WriteUInt32LittleEndian(tensorBytes.AsSpan(16, 4), 1u);
            BinaryPrimitives.WriteUInt32LittleEndian(tensorBytes.AsSpan(20, 4), 16u);
        }

        var config = new JsonObject
        {
            ["Architecture"] = "Qwen3",
            ["ModelName"] = "synthetic-e2e-boundary",
            ["VocabSize"] = rows,
            ["HiddenSize"] = cols,
            ["IntermediateSize"] = cols,
            ["NumLayers"] = 1,
            ["NumAttentionHeads"] = 1,
            ["NumKeyValueHeads"] = 1,
            ["HeadDim"] = cols,
            ["MaxPositionEmbeddings"] = 64,
            ["RmsNormEps"] = 1e-6,
            ["RopeTheta"] = ropeTheta,
            ["RopeFreqScale"] = 1.0,
            ["RopeLayout"] = "NeoX",
            ["HasQkvBias"] = false,
            ["HasQkNorm"] = false,
            ["TiedEmbeddings"] = true,
            ["BosTokenId"] = 0,
            ["EosTokenIds"] = new JsonArray(1),
            ["TargetBpw"] = 1.0,
            ["ActualBodyBpw"] = 1.0,
            ["EmbedQuantKind"] = KindQ8_0Aligned,
            ["LmHeadQuantKind"] = KindQ8_0Aligned
        };

        if (extraConfigFields is not null)
        {
            foreach (KeyValuePair<string, JsonNode?> kv in extraConfigFields)
            {
                config[kv.Key] = kv.Value?.DeepClone();
            }
        }

        var tokens = new JsonArray();
        for (int i = 0; i < rows; i++)
        {
            tokens.Add($"<tok_{i}>");
        }

        var tokenizer = new JsonObject
        {
            ["Tokens"] = tokens,
            ["Scores"] = new JsonArray(),
            ["Merges"] = new JsonArray(),
            ["ModelType"] = "bpe",
            ["AddedTokens"] = new JsonObject(),
            ["ChatTemplate"] = "",
            ["AddBosToken"] = false,
            ["AddEosToken"] = false
        };

        var tensors = new JsonArray
        {
            new JsonObject
            {
                ["Name"] = "blk.0.attn_q",
                ["Kind"] = tensorKind,
                ["Rows"] = rows,
                ["Cols"] = cols,
                ["ByteOffset"] = 64ul,
                ["ByteLength"] = (ulong)tensorBytesLen,
                ["PrimaryRank"] = 16,
                ["ResidualRank"] = 0
            }
        };

        var root = new JsonObject
        {
            ["Config"] = config,
            ["Tokenizer"] = tokenizer,
            ["Tensors"] = tensors
        };

        byte[] metaBytes = Encoding.UTF8.GetBytes(root.ToJsonString());
        ulong metaOffset = 64ul + (ulong)tensorBytesLen;

        byte[] hdr = new byte[64];
        Encoding.ASCII.GetBytes("GLTB", hdr.AsSpan(0, 4));
        BinaryPrimitives.WriteUInt32LittleEndian(hdr.AsSpan(4, 4), 1u);
        BinaryPrimitives.WriteUInt64LittleEndian(hdr.AsSpan(8, 8), metaOffset);
        BinaryPrimitives.WriteUInt64LittleEndian(hdr.AsSpan(16, 8), (ulong)metaBytes.LongLength);
        BinaryPrimitives.WriteUInt64LittleEndian(hdr.AsSpan(24, 8), 64ul);

        using var fs = new FileStream(outputPath, FileMode.Create, FileAccess.Write, FileShare.None);
        fs.Write(hdr);
        fs.Write(tensorBytes);
        fs.Write(metaBytes);
    }

    public static void CloneAndPatchGltbMetadata(string sourcePath, string destPath, Action<JsonObject> mutateMetadata)
    {
        GltbInspectionResult parsed = Inspect(sourcePath, validateFloatFiniteness: false);
        JsonObject root = parsed.MetadataRoot.DeepClone().AsObject();
        mutateMetadata(root);
        byte[] newMeta = Encoding.UTF8.GetBytes(root.ToJsonString());

        using var src = new FileStream(sourcePath, FileMode.Open, FileAccess.Read, FileShare.Read);
        using var dst = new FileStream(destPath, FileMode.Create, FileAccess.Write, FileShare.None);

        byte[] header = new byte[64];
        src.ReadExactly(header);
        BinaryPrimitives.WriteUInt64LittleEndian(header.AsSpan(16, 8), (ulong)newMeta.LongLength);
        dst.Write(header);

        long tensorRegionBytes = checked((long)parsed.Header.MetadataOffset - 64L);
        CopyBytes(src, dst, tensorRegionBytes);
        dst.Write(newMeta);
    }

    public static void CreateCorruptGguf(string path, string headerText = "NOT_GGUF_CORRUPT_HEADER")
    {
        File.WriteAllBytes(path, Encoding.ASCII.GetBytes(headerText));
    }

    private static void CopyBytes(Stream src, Stream dst, long count)
    {
        byte[] buffer = new byte[1024 * 1024];
        long remaining = count;
        while (remaining > 0)
        {
            int toRead = (int)Math.Min(buffer.Length, remaining);
            int read = src.Read(buffer, 0, toRead);
            if (read <= 0)
            {
                throw new EndOfStreamException("Unexpected EOF while cloning GLTB tensor payload.");
            }
            dst.Write(buffer, 0, read);
            remaining -= read;
        }
    }

    private static int Align64Int(int value) => (value + 63) & ~63;
}
