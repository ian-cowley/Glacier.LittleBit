namespace Glacier.LittleBit.Gpu;

using System;
using Glacier.LittleBit.Format;
using Glacier.Quant.Kernels;

/// <summary>
/// Byte-offset layout of a single <see cref="LittleBit2Path"/> inside a packed GPU buffer.
/// All offsets are 16-byte aligned.
/// </summary>
public readonly record struct PackedPathOffsets(
    int Rows,
    int Cols,
    int Rank,
    uint UStrideU32,
    uint VStrideU32,
    uint UBitsOffset,
    uint VBitsOffset,
    uint RowScalesOffset,
    uint ColScalesOffset,
    uint LatentScalesOffset);

/// <summary>
/// Byte-offset layout of a <see cref="GltbSalientBlock"/> inside a packed GPU layer or matrix buffer.
/// All offsets are 16-byte aligned.
/// </summary>
public readonly record struct PackedSalientOffsets(
    int Rows,
    int Cols,
    int SalientCount,
    GltbTensorKind WeightKind,
    uint SalRowStrideU32,
    uint BlocksPerRow,
    uint ColIndicesOffset,
    uint WeightsOffset);

/// <summary>
/// Descriptor for a single LittleBit-2 matrix-vector dispatch in a barrier-grouped batch.
/// </summary>
public readonly record struct Ltb2MatVecDispatch(
    IGpuLittleBitMatrix Matrix,
    IGpuTensorBuffer X,
    IGpuTensorBuffer ZScratch,
    IGpuTensorBuffer Y,
    IGpuPackedLayer? OwnerLayer = null,
    uint BiasByteOffset = 0,
    bool HasBias = false,
    bool AccumulateY = false);

/// <summary>
/// GPU-resident handle to a packed LittleBit-2 weight matrix (primary + optional residual path + optional salient block).
/// </summary>
public interface IGpuLittleBitMatrix
{
    int Rows { get; }
    int Cols { get; }
    PackedPathOffsets Primary { get; }
    PackedPathOffsets? Residual { get; }
    PackedSalientOffsets? Salient => null;
}

/// <summary>
/// GPU-resident handle to a dense quantized or FP32 tensor buffer.
/// </summary>
public interface IGpuTensorBuffer : IDisposable
{
    ulong ByteLength { get; }
}

/// <summary>
/// GPU-resident handle to a single layer's weights packed in one contiguous buffer.
/// </summary>
public interface IGpuPackedLayer : IDisposable
{
    IGpuTensorBuffer LayerBuffer { get; }
    IGpuLittleBitMatrix AttnQ { get; }
    IGpuLittleBitMatrix AttnK { get; }
    IGpuLittleBitMatrix AttnV { get; }
    IGpuLittleBitMatrix AttnOutput { get; }
    IGpuLittleBitMatrix FfnGate { get; }
    IGpuLittleBitMatrix FfnUp { get; }
    IGpuLittleBitMatrix FfnDown { get; }
    uint AttnNormOffset { get; }
    uint FfnNormOffset { get; }
    uint QBiasOffset { get; }
    uint KBiasOffset { get; }
    uint VBiasOffset { get; }
    uint QNormOffset { get; }
    uint KNormOffset { get; }
    bool HasQBias { get; }
    bool HasKBias { get; }
    bool HasVBias { get; }
    bool HasQNorm { get; }
    bool HasKNorm { get; }
}

/// <summary>
/// Backend abstraction isolating GPU kernel execution (Phase 1: D3D12 Compute; Phase 2: CUDA sm_86/sm_89).
/// </summary>
public interface ILittleBitBackend : IDisposable
{
    GpuDeviceDescriptor DeviceDescriptor { get; }

    IGpuTensorBuffer CreateBuffer(ulong byteSize);
    IGpuTensorBuffer UploadBuffer(ReadOnlySpan<byte> data);
    IGpuTensorBuffer UploadFloatBuffer(ReadOnlySpan<float> data);
    void DownloadFloats(IGpuTensorBuffer buffer, Span<float> dst);
    uint DownloadSingleUInt32(IGpuTensorBuffer buffer);

    IGpuPackedLayer UploadLayer(
        LittleBit2Tensor q,
        LittleBit2Tensor k,
        LittleBit2Tensor v,
        LittleBit2Tensor o,
        LittleBit2Tensor gate,
        LittleBit2Tensor up,
        LittleBit2Tensor down,
        ReadOnlySpan<float> attnNorm,
        ReadOnlySpan<float> ffnNorm,
        ReadOnlySpan<float> qBias,
        ReadOnlySpan<float> kBias,
        ReadOnlySpan<float> vBias,
        ReadOnlySpan<float> qNorm,
        ReadOnlySpan<float> kNorm);

    (IGpuTensorBuffer Buffer, IGpuLittleBitMatrix Matrix) UploadStandaloneMatrix(LittleBit2Tensor tensor);

    IGpuPackedLayer UploadHybridLayer(
        LittleBit2Tensor q, GltbSalientBlock? qSalient,
        LittleBit2Tensor k, GltbSalientBlock? kSalient,
        LittleBit2Tensor v, GltbSalientBlock? vSalient,
        LittleBit2Tensor o, GltbSalientBlock? oSalient,
        LittleBit2Tensor gate, GltbSalientBlock? gateSalient,
        LittleBit2Tensor up, GltbSalientBlock? upSalient,
        LittleBit2Tensor down, GltbSalientBlock? downSalient,
        ReadOnlySpan<float> attnNorm,
        ReadOnlySpan<float> ffnNorm,
        ReadOnlySpan<float> qBias,
        ReadOnlySpan<float> kBias,
        ReadOnlySpan<float> vBias,
        ReadOnlySpan<float> qNorm,
        ReadOnlySpan<float> kNorm);

    (IGpuTensorBuffer Buffer, IGpuLittleBitMatrix Matrix) UploadStandaloneHybridMatrix(LittleBit2Tensor tensor, GltbSalientBlock? salient);

    void DispatchSalientMatVec(
        PackedSalientOffsets salient,
        IGpuTensorBuffer layerBuffer,
        IGpuTensorBuffer x,
        IGpuTensorBuffer y,
        bool accumulateY = true);

    void DispatchSalientMatMulBatch(
        PackedSalientOffsets salient,
        IGpuTensorBuffer layerBuffer,
        IGpuTensorBuffer x,
        IGpuTensorBuffer y,
        int batchSize,
        bool accumulateY = true);

    void BeginCommandList();
    void EndAndSubmit(bool wait = true);
    void Synchronize();
    void Barrier();
    void Barrier(IGpuTensorBuffer buffer);
    void Barrier(ReadOnlySpan<IGpuTensorBuffer> buffers);
    void UpdateBuffer(IGpuTensorBuffer dst, ReadOnlySpan<byte> data);

    void DispatchLtb2MatVec(
        IGpuLittleBitMatrix matrix,
        IGpuTensorBuffer x,
        IGpuTensorBuffer zScratch,
        IGpuTensorBuffer y,
        IGpuPackedLayer? ownerLayer = null,
        uint biasByteOffset = 0,
        bool hasBias = false,
        bool accumulateY = false);

    void DispatchLtb2MatVecGroup(ReadOnlySpan<Ltb2MatVecDispatch> dispatches);

    void DispatchRmsNormHeadsRoPE(
        IGpuTensorBuffer q,
        IGpuTensorBuffer k,
        IGpuTensorBuffer normWeights,
        ulong qNormByteOffset,
        ulong kNormByteOffset,
        bool hasQNorm,
        bool hasKNorm,
        int nHeadsQ,
        int nHeadsKv,
        int headDim,
        float eps,
        int pos,
        float ropeTheta,
        float freqScale,
        GltbRopeLayout layout);

    void DispatchRmsNormHeadsRoPE(
        IGpuTensorBuffer q,
        IGpuTensorBuffer k,
        IGpuTensorBuffer normWeights,
        ulong qNormByteOffset,
        ulong kNormByteOffset,
        bool hasQNorm,
        bool hasKNorm,
        int nHeadsQ,
        int nHeadsKv,
        int headDim,
        float eps,
        int pos,
        float ropeTheta,
        float freqScale,
        GltbRopeLayout layout,
        float yarnLow,
        float yarnHigh,
        float yarnInvFactor,
        float yarnAttnFactor);

    void DispatchDenseGemv(GltbTensorKind kind, IGpuTensorBuffer weight, IGpuTensorBuffer x, IGpuTensorBuffer y, int rows, int cols);
    void DispatchEmbedLookup(GltbTensorKind kind, IGpuTensorBuffer embd, int tokenId, IGpuTensorBuffer dst, int hiddenSize);
    void DispatchRmsNorm(IGpuTensorBuffer x, IGpuTensorBuffer weight, ulong weightByteOffset, IGpuTensorBuffer dst, int size, float eps);
    void DispatchRmsNormHeads(IGpuTensorBuffer x, IGpuTensorBuffer weight, ulong weightByteOffset, int nHeads, int headDim, float eps);
    void DispatchRoPE(IGpuTensorBuffer q, IGpuTensorBuffer k, int nHeadsQ, int nHeadsKv, int headDim, int pos, float ropeTheta, float freqScale, GltbRopeLayout layout);
    void DispatchRoPE(IGpuTensorBuffer q, IGpuTensorBuffer k, int nHeadsQ, int nHeadsKv, int headDim, int pos, float ropeTheta, float freqScale, GltbRopeLayout layout, float yarnLow, float yarnHigh, float yarnInvFactor, float yarnAttnFactor);
    void DispatchKvCacheStore(KvCacheMode mode, IGpuTensorBuffer k, IGpuTensorBuffer v, IGpuTensorBuffer kCache, IGpuTensorBuffer vCache, int nHeadsKv, int headDim, int maxSeqLen, int pos);
    void DispatchAttentionGqa(KvCacheMode mode, IGpuTensorBuffer q, IGpuTensorBuffer kCache, IGpuTensorBuffer vCache, IGpuTensorBuffer attnOut, int nHeadsQ, int nHeadsKv, int headDim, int maxSeqLen, int pos, float attnScale);
    void DispatchSwiGLU(IGpuTensorBuffer gate, IGpuTensorBuffer up, IGpuTensorBuffer dst, int size);
    void DispatchVecAdd(IGpuTensorBuffer src, IGpuTensorBuffer dst, int size);
    void DispatchArgMax(IGpuTensorBuffer logits, IGpuTensorBuffer bestTokenOut, int size);

    void DispatchEmbedLookupBatch(GltbTensorKind kind, IGpuTensorBuffer embd, IGpuTensorBuffer tokenIds, IGpuTensorBuffer dst, int batchSize, int hiddenSize, int tokenOffset = 0);
    void DispatchRmsNormBatch(IGpuTensorBuffer x, IGpuTensorBuffer weight, ulong weightByteOffset, IGpuTensorBuffer dst, int size, int batchSize, float eps, ulong srcByteOffset = 0, ulong dstByteOffset = 0);
    void DispatchRmsNormHeadsBatch(IGpuTensorBuffer x, IGpuTensorBuffer weight, ulong weightByteOffset, int nHeads, int headDim, int batchSize, float eps);
    void DispatchLtb2MatMulBatch(IGpuLittleBitMatrix matrix, IGpuTensorBuffer x, IGpuTensorBuffer zScratch, IGpuTensorBuffer y, int batchSize, IGpuPackedLayer? ownerLayer = null, uint biasByteOffset = 0, bool hasBias = false, bool accumulateY = false);
    void DispatchRoPEBatch(IGpuTensorBuffer q, IGpuTensorBuffer k, int nHeadsQ, int nHeadsKv, int headDim, int startPos, int batchSize, float ropeTheta, float freqScale, GltbRopeLayout layout);
    void DispatchRoPEBatch(IGpuTensorBuffer q, IGpuTensorBuffer k, int nHeadsQ, int nHeadsKv, int headDim, int startPos, int batchSize, float ropeTheta, float freqScale, GltbRopeLayout layout, float yarnLow, float yarnHigh, float yarnInvFactor, float yarnAttnFactor);
    void DispatchKvCacheStoreBatch(KvCacheMode mode, IGpuTensorBuffer k, IGpuTensorBuffer v, IGpuTensorBuffer kCache, IGpuTensorBuffer vCache, int nHeadsKv, int headDim, int maxSeqLen, int startPos, int batchSize);
    void DispatchAttentionGqaBatch(KvCacheMode mode, IGpuTensorBuffer q, IGpuTensorBuffer kCache, IGpuTensorBuffer vCache, IGpuTensorBuffer attnOut, int nHeadsQ, int nHeadsKv, int headDim, int maxSeqLen, int startPos, int batchSize, float attnScale);
    void DispatchSwiGLUBatch(IGpuTensorBuffer gate, IGpuTensorBuffer up, IGpuTensorBuffer dst, int size, int batchSize);
    void DispatchVecAddBatch(IGpuTensorBuffer src, IGpuTensorBuffer dst, int size, int batchSize);

    void DispatchTiledGemm(IGpuTensorBuffer a, IGpuTensorBuffer b, IGpuTensorBuffer c, int m, int n, int k, bool transA = false, bool transB = false, bool subtractMode = false);
    void DispatchColScale(IGpuTensorBuffer w, IGpuTensorBuffer scales, int rows, int cols);
    void ComputeLittleBit2ResidualOnGpu(LittleBit2Path primary, IGpuTensorBuffer wTarget, int rows, int cols);
    bool TryComputePolarTransposeOnGpu(ReadOnlySpan<float> mRowMajor, int r, Span<float> rOutRowMajor, int maxSteps = 18);
}
