namespace Glacier.LittleBit.Gpu;

using System;
using System.IO;
using System.Runtime.InteropServices;
using Glacier.LittleBit.Format;
using Glacier.Quant.Kernels;
using Vortice.Direct3D12;

/// <summary>
/// Direct3D 12 Compute implementation of <see cref="ILittleBitBackend"/>.
/// Runs identically on discrete NVIDIA (RTX 4060/3060) and AMD unified-memory APUs (890M/680M).
/// </summary>
public sealed unsafe class D3D12LittleBitBackend : ILittleBitBackend
{
    private const int GemvChunkRows = 65536;

    private sealed class D3D12BufferHandle : IGpuTensorBuffer
    {
        public ID3D12Resource Resource { get; }
        public ulong ByteLength { get; }
        private bool _disposed;

        public D3D12BufferHandle(ID3D12Resource resource, ulong byteLength)
        {
            Resource = resource;
            ByteLength = byteLength;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            Resource.Dispose();
        }
    }

    private sealed class D3D12MatrixHandle : IGpuLittleBitMatrix
    {
        public D3D12BufferHandle Buffer { get; }
        public int Rows { get; }
        public int Cols { get; }
        public PackedPathOffsets Primary { get; }
        public PackedPathOffsets? Residual { get; }
        public PackedSalientOffsets? Salient { get; }

        public D3D12MatrixHandle(
            D3D12BufferHandle buffer,
            int rows,
            int cols,
            PackedPathOffsets primary,
            PackedPathOffsets? residual,
            PackedSalientOffsets? salient = null)
        {
            Buffer = buffer;
            Rows = rows;
            Cols = cols;
            Primary = primary;
            Residual = residual;
            Salient = salient;
        }
    }

    private sealed class D3D12PackedLayerHandle : IGpuPackedLayer
    {
        public D3D12BufferHandle BackingBuffer { get; }
        public IGpuTensorBuffer LayerBuffer => BackingBuffer;
        public IGpuLittleBitMatrix AttnQ { get; }
        public IGpuLittleBitMatrix AttnK { get; }
        public IGpuLittleBitMatrix AttnV { get; }
        public IGpuLittleBitMatrix AttnOutput { get; }
        public IGpuLittleBitMatrix FfnGate { get; }
        public IGpuLittleBitMatrix FfnUp { get; }
        public IGpuLittleBitMatrix FfnDown { get; }
        public uint AttnNormOffset { get; }
        public uint FfnNormOffset { get; }
        public uint QBiasOffset { get; }
        public uint KBiasOffset { get; }
        public uint VBiasOffset { get; }
        public uint QNormOffset { get; }
        public uint KNormOffset { get; }
        public bool HasQBias { get; }
        public bool HasKBias { get; }
        public bool HasVBias { get; }
        public bool HasQNorm { get; }
        public bool HasKNorm { get; }

        public D3D12PackedLayerHandle(
            D3D12BufferHandle buffer,
            IGpuLittleBitMatrix q,
            IGpuLittleBitMatrix k,
            IGpuLittleBitMatrix v,
            IGpuLittleBitMatrix o,
            IGpuLittleBitMatrix gate,
            IGpuLittleBitMatrix up,
            IGpuLittleBitMatrix down,
            uint attnNormOffset,
            uint ffnNormOffset,
            uint qBiasOffset,
            uint kBiasOffset,
            uint vBiasOffset,
            uint qNormOffset,
            uint kNormOffset,
            bool hasQBias,
            bool hasKBias,
            bool hasVBias,
            bool hasQNorm,
            bool hasKNorm)
        {
            BackingBuffer = buffer;
            AttnQ = q;
            AttnK = k;
            AttnV = v;
            AttnOutput = o;
            FfnGate = gate;
            FfnUp = up;
            FfnDown = down;
            AttnNormOffset = attnNormOffset;
            FfnNormOffset = ffnNormOffset;
            QBiasOffset = qBiasOffset;
            KBiasOffset = kBiasOffset;
            VBiasOffset = vBiasOffset;
            QNormOffset = qNormOffset;
            KNormOffset = kNormOffset;
            HasQBias = hasQBias;
            HasKBias = hasKBias;
            HasVBias = hasVBias;
            HasQNorm = hasQNorm;
            HasKNorm = hasKNorm;
        }

        public void Dispose() => BackingBuffer.Dispose();
    }

    private readonly D3D12ComputeDevice _device;
    private readonly bool _ownsDevice;
    private D3D12EncoderBackend? _qatEncoderBackend;
    private bool _disposed;

    // Root signatures & pipelines
    private ID3D12RootSignature? _sigLtb2Stage1;
    private ID3D12PipelineState? _psoLtb2Stage1;
    private ID3D12RootSignature? _sigLtb2Stage2;
    private ID3D12PipelineState? _psoLtb2Stage2;
    private ID3D12RootSignature? _sigLtb2Stage1Fused;
    private ID3D12PipelineState? _psoLtb2Stage1Fused;
    private ID3D12RootSignature? _sigLtb2Stage2Fused;
    private ID3D12PipelineState? _psoLtb2Stage2Fused;
    private ID3D12RootSignature? _sigDenseGemv;
    private ID3D12PipelineState? _psoQ8Gemv;
    private ID3D12PipelineState? _psoQ4Gemv;
    private ID3D12RootSignature? _sigEmbed;
    private ID3D12PipelineState? _psoEmbedQ8;
    private ID3D12PipelineState? _psoEmbedQ4;
    private ID3D12RootSignature? _sigRmsNorm;
    private ID3D12PipelineState? _psoRmsNorm;
    private ID3D12RootSignature? _sigRmsNormHeads;
    private ID3D12PipelineState? _psoRmsNormHeads;
    private ID3D12RootSignature? _sigRoPE;
    private ID3D12PipelineState? _psoRoPE;
    private ID3D12RootSignature? _sigRmsNormHeadsRoPE;
    private ID3D12PipelineState? _psoRmsNormHeadsRoPE;
    private ID3D12RootSignature? _sigKvStore;
    private ID3D12PipelineState? _psoKvStoreF16;
    private ID3D12PipelineState? _psoKvStoreQ4;
    private ID3D12RootSignature? _sigAttnGqa;
    private ID3D12PipelineState? _psoAttnGqaF16;
    private ID3D12PipelineState? _psoAttnGqaQ4;
    private ID3D12RootSignature? _sigSwiGLU;
    private ID3D12PipelineState? _psoSwiGLU;
    private ID3D12RootSignature? _sigVecAdd;
    private ID3D12PipelineState? _psoVecAdd;
    private ID3D12RootSignature? _sigArgMax;
    private ID3D12PipelineState? _psoArgMax;
    private ID3D12RootSignature? _sigEmbedBatch;
    private ID3D12PipelineState? _psoEmbedQ8Batch;
    private ID3D12PipelineState? _psoEmbedQ4Batch;
    private ID3D12RootSignature? _sigLtb2Stage1Gemm;
    private ID3D12PipelineState? _psoLtb2Stage1Gemm;
    private ID3D12RootSignature? _sigLtb2Stage2Gemm;
    private ID3D12PipelineState? _psoLtb2Stage2Gemm;
    private ID3D12RootSignature? _sigSalientGemv;
    private ID3D12PipelineState? _psoSalientF16Gemv;
    private ID3D12PipelineState? _psoSalientQ8Gemv;
    private ID3D12RootSignature? _sigSalientGemm;
    private ID3D12PipelineState? _psoSalientF16Gemm;
    private ID3D12PipelineState? _psoSalientQ8Gemm;
    private ID3D12RootSignature? _sigRmsNormBatch;
    private ID3D12PipelineState? _psoRmsNormBatch;
    private ID3D12RootSignature? _sigRmsNormHeadsBatch;
    private ID3D12PipelineState? _psoRmsNormHeadsBatch;
    private ID3D12RootSignature? _sigRoPEBatch;
    private ID3D12PipelineState? _psoRoPEBatch;
    private ID3D12RootSignature? _sigKvStoreBatch;
    private ID3D12PipelineState? _psoKvStoreF16Batch;
    private ID3D12PipelineState? _psoKvStoreQ4Batch;
    private ID3D12RootSignature? _sigAttnGqaBatch;
    private ID3D12PipelineState? _psoAttnGqaF16Batch;
    private ID3D12PipelineState? _psoAttnGqaQ4Batch;
    private ID3D12RootSignature? _sigSwiGLUBatch;
    private ID3D12PipelineState? _psoSwiGLUBatch;
    private ID3D12RootSignature? _sigVecAddBatch;
    private ID3D12PipelineState? _psoVecAddBatch;
    private ID3D12RootSignature? _sigTiledGemm;
    private ID3D12PipelineState? _psoTiledGemm;
    private ID3D12RootSignature? _sigColScale;
    private ID3D12PipelineState? _psoColScale;
    private ID3D12RootSignature? _sigUnpackU;
    private ID3D12PipelineState? _psoUnpackU;
    private ID3D12RootSignature? _sigUnpackV;
    private ID3D12PipelineState? _psoUnpackV;
    private ID3D12RootSignature? _sigNewtonSchulzPrep;
    private ID3D12PipelineState? _psoNewtonSchulzPrep;

    public D3D12ComputeDevice ComputeDevice => _device;
    public GpuDeviceDescriptor DeviceDescriptor => _device.Descriptor;

    internal D3D12EncoderBackend GetOrCreateQatEncoderBackend()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _qatEncoderBackend ??= new D3D12EncoderBackend(_device);
    }

    public D3D12LittleBitBackend(string? deviceQuery = null)
    {
        _device = new D3D12ComputeDevice(deviceQuery);
        _ownsDevice = true;
    }

    public D3D12LittleBitBackend(D3D12ComputeDevice device, bool ownsDevice = false)
    {
        _device = device ?? throw new ArgumentNullException(nameof(device));
        _ownsDevice = ownsDevice;
    }

    public IGpuTensorBuffer CreateBuffer(ulong byteSize)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return new D3D12BufferHandle(_device.CreateDefaultBuffer(byteSize), byteSize);
    }

    public IGpuTensorBuffer UploadBuffer(ReadOnlySpan<byte> data)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ulong size = (ulong)Math.Max(16, data.Length);
        var res = _device.CreateDefaultBuffer(size);
        if (!data.IsEmpty)
            _device.UploadToDefault(res, data);
        return new D3D12BufferHandle(res, size);
    }

    public IGpuTensorBuffer UploadFloatBuffer(ReadOnlySpan<float> data) =>
        UploadBuffer(MemoryMarshal.AsBytes(data));

    public void DownloadFloats(IGpuTensorBuffer buffer, Span<float> dst)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var buf = Unwrap(buffer);
        _device.DownloadFromDefault(buf.Resource, MemoryMarshal.AsBytes(dst));
    }

    public uint DownloadSingleUInt32(IGpuTensorBuffer buffer)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var buf = Unwrap(buffer);
        Span<uint> tmp = stackalloc uint[1];
        _device.DownloadFromDefault(buf.Resource, MemoryMarshal.AsBytes(tmp));
        return tmp[0];
    }

    public IGpuPackedLayer UploadLayer(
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
        ReadOnlySpan<float> kNorm) =>
        UploadHybridLayer(
            q, null,
            k, null,
            v, null,
            o, null,
            gate, null,
            up, null,
            down, null,
            attnNorm, ffnNorm,
            qBias, kBias, vBias,
            qNorm, kNorm);

    public IGpuPackedLayer UploadHybridLayer(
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
        ReadOnlySpan<float> kNorm)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        using var ms = new MemoryStream(16 * 1024 * 1024);

        var (qPri, qRes, qSal) = WriteHybridMatrixPayload(ms, q, qSalient);
        var (kPri, kRes, kSal) = WriteHybridMatrixPayload(ms, k, kSalient);
        var (vPri, vRes, vSal) = WriteHybridMatrixPayload(ms, v, vSalient);
        var (oPri, oRes, oSal) = WriteHybridMatrixPayload(ms, o, oSalient);
        var (gPri, gRes, gSal) = WriteHybridMatrixPayload(ms, gate, gateSalient);
        var (uPri, uRes, uSal) = WriteHybridMatrixPayload(ms, up, upSalient);
        var (dPri, dRes, dSal) = WriteHybridMatrixPayload(ms, down, downSalient);

        uint attnNormOff = WriteAlignedFloats(ms, attnNorm);
        uint ffnNormOff = WriteAlignedFloats(ms, ffnNorm);
        uint qBiasOff = !qBias.IsEmpty ? WriteAlignedFloats(ms, qBias) : 0u;
        uint kBiasOff = !kBias.IsEmpty ? WriteAlignedFloats(ms, kBias) : 0u;
        uint vBiasOff = !vBias.IsEmpty ? WriteAlignedFloats(ms, vBias) : 0u;
        uint qNormOff = !qNorm.IsEmpty ? WriteAlignedFloats(ms, qNorm) : 0u;
        uint kNormOff = !kNorm.IsEmpty ? WriteAlignedFloats(ms, kNorm) : 0u;

        byte[] packed = ms.GetBuffer();
        int totalBytes = checked((int)ms.Length);
        var bufHandle = (D3D12BufferHandle)UploadBuffer(packed.AsSpan(0, totalBytes));

        return new D3D12PackedLayerHandle(
            bufHandle,
            new D3D12MatrixHandle(bufHandle, q.Rows, q.Cols, qPri, qRes, qSal),
            new D3D12MatrixHandle(bufHandle, k.Rows, k.Cols, kPri, kRes, kSal),
            new D3D12MatrixHandle(bufHandle, v.Rows, v.Cols, vPri, vRes, vSal),
            new D3D12MatrixHandle(bufHandle, o.Rows, o.Cols, oPri, oRes, oSal),
            new D3D12MatrixHandle(bufHandle, gate.Rows, gate.Cols, gPri, gRes, gSal),
            new D3D12MatrixHandle(bufHandle, up.Rows, up.Cols, uPri, uRes, uSal),
            new D3D12MatrixHandle(bufHandle, down.Rows, down.Cols, dPri, dRes, dSal),
            attnNormOff,
            ffnNormOff,
            qBiasOff,
            kBiasOff,
            vBiasOff,
            qNormOff,
            kNormOff,
            !qBias.IsEmpty,
            !kBias.IsEmpty,
            !vBias.IsEmpty,
            !qNorm.IsEmpty,
            !kNorm.IsEmpty);
    }

    public (IGpuTensorBuffer Buffer, IGpuLittleBitMatrix Matrix) UploadStandaloneMatrix(LittleBit2Tensor tensor) =>
        UploadStandaloneHybridMatrix(tensor, null);

    public (IGpuTensorBuffer Buffer, IGpuLittleBitMatrix Matrix) UploadStandaloneHybridMatrix(LittleBit2Tensor tensor, GltbSalientBlock? salient)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(tensor);
        int extraPad = EstimateOddStridePadBytes(tensor.Primary)
            + (tensor.Residual is { } resPath ? EstimateOddStridePadBytes(resPath) : 0)
            + EstimateSalientBytes(tensor.Rows, salient);
        using var ms = new MemoryStream(checked((int)tensor.CompressedByteSize + extraPad + 512));
        var (pri, res, sal) = WriteHybridMatrixPayload(ms, tensor, salient);
        byte[] packed = ms.GetBuffer();
        var buf = (D3D12BufferHandle)UploadBuffer(packed.AsSpan(0, checked((int)ms.Length)));
        return (buf, new D3D12MatrixHandle(buf, tensor.Rows, tensor.Cols, pri, res, sal));
    }

    public void BeginCommandList() => _device.BeginCommands();

    public void EndAndSubmit(bool wait = true)
    {
        _device.EndCommandsAndExecute();
        if (wait)
            _device.Synchronize();
    }

    public void Synchronize() => _device.Synchronize();

    public void Barrier() => _device.UavBarrier();

    public void Barrier(IGpuTensorBuffer buffer)
    {
        var buf = Unwrap(buffer);
        _device.CommandList.ResourceBarrierUnorderedAccessView(buf.Resource);
    }

    public void Barrier(ReadOnlySpan<IGpuTensorBuffer> buffers)
    {
        if (buffers.IsEmpty) return;
        if (buffers.Length == 1)
        {
            Barrier(buffers[0]);
            return;
        }
        var cmd = _device.CommandList;
        Span<ResourceBarrier> barriers = buffers.Length <= 16
            ? stackalloc ResourceBarrier[buffers.Length]
            : new ResourceBarrier[buffers.Length];
        for (int i = 0; i < buffers.Length; i++)
            barriers[i] = ResourceBarrier.BarrierUnorderedAccessView(Unwrap(buffers[i]).Resource);
        cmd.ResourceBarrier(barriers);
    }

    public void UpdateBuffer(IGpuTensorBuffer dst, ReadOnlySpan<byte> data)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var buf = Unwrap(dst);
        if (data.IsEmpty) return;
        if ((ulong)data.Length > buf.ByteLength)
            throw new ArgumentException($"Data length ({data.Length}) exceeds destination buffer size ({buf.ByteLength}).", nameof(data));
        _device.UploadToDefault(buf.Resource, data);
    }

    public void DispatchLtb2MatVec(
        IGpuLittleBitMatrix matrix,
        IGpuTensorBuffer x,
        IGpuTensorBuffer zScratch,
        IGpuTensorBuffer y,
        IGpuPackedLayer? ownerLayer = null,
        uint biasByteOffset = 0,
        bool hasBias = false,
        bool accumulateY = false)
    {
        var mat = matrix as D3D12MatrixHandle ?? throw new ArgumentException("Matrix was not created by D3D12LittleBitBackend.", nameof(matrix));
        var xBuf = Unwrap(x);
        var zBuf = Unwrap(zScratch);
        var yBuf = Unwrap(y);
        var biasRes = (hasBias && ownerLayer is D3D12PackedLayerHandle layer)
            ? layer.BackingBuffer.Resource
            : _device.DummyBuffer;

        if (mat.Residual is { } resPath)
        {
            uint zResFloatOff = ((uint)mat.Primary.Rank + 3u) & ~3u;
            ulong fusedBytes = (ulong)(zResFloatOff + (uint)resPath.Rank) * sizeof(float);
            if (zBuf.ByteLength >= fusedBytes)
            {
                DispatchLtb2Stage1Fused(mat.Buffer.Resource, mat.Primary, resPath, xBuf.Resource, zBuf.Resource, zResFloatOff);
                Barrier(zScratch);
                DispatchLtb2Stage2Fused(mat.Buffer.Resource, mat.Primary, resPath, zBuf.Resource, yBuf.Resource, biasRes, biasByteOffset, hasBias, accumulateY, zResFloatOff);
            }
            else
            {
                DispatchLtb2Path(mat.Buffer.Resource, mat.Primary, xBuf.Resource, zBuf.Resource, yBuf.Resource, biasRes, biasByteOffset, hasBias, accumulateY);
                Barrier([zScratch, y]);
                DispatchLtb2Path(mat.Buffer.Resource, resPath, xBuf.Resource, zBuf.Resource, yBuf.Resource, _device.DummyBuffer, 0u, hasBias: false, accumulateY: true);
            }
        }
        else
        {
            DispatchLtb2Path(mat.Buffer.Resource, mat.Primary, xBuf.Resource, zBuf.Resource, yBuf.Resource, biasRes, biasByteOffset, hasBias, accumulateY);
        }

        if (mat.Salient is { } sal)
        {
            Barrier(y);
            DispatchSalientMatVec(sal, mat.Buffer, x, y, accumulateY: true);
        }
    }

    public void DispatchLtb2MatVecGroup(ReadOnlySpan<Ltb2MatVecDispatch> dispatches)
    {
        if (dispatches.IsEmpty) return;
        if (dispatches.Length == 1)
        {
            var d = dispatches[0];
            DispatchLtb2MatVec(d.Matrix, d.X, d.ZScratch, d.Y, d.OwnerLayer, d.BiasByteOffset, d.HasBias, d.AccumulateY);
            return;
        }

        // Verify all items fit fused Z layout; fall back sequentially if any caller passed a 1x-rank zScratch.
        bool allFitFused = true;
        for (int i = 0; i < dispatches.Length; i++)
        {
            var d = dispatches[i];
            var mat = d.Matrix as D3D12MatrixHandle ?? throw new ArgumentException("Matrix was not created by D3D12LittleBitBackend.", nameof(dispatches));
            if (mat.Residual is { } resPath)
            {
                uint zResFloatOff = ((uint)mat.Primary.Rank + 3u) & ~3u;
                ulong fusedBytes = (ulong)(zResFloatOff + (uint)resPath.Rank) * sizeof(float);
                if (Unwrap(d.ZScratch).ByteLength < fusedBytes)
                {
                    allFitFused = false;
                    break;
                }
            }
        }

        if (!allFitFused)
        {
            for (int i = 0; i < dispatches.Length; i++)
            {
                var d = dispatches[i];
                DispatchLtb2MatVec(d.Matrix, d.X, d.ZScratch, d.Y, d.OwnerLayer, d.BiasByteOffset, d.HasBias, d.AccumulateY);
                if (i + 1 < dispatches.Length)
                    Barrier([d.ZScratch, d.Y]);
            }
            return;
        }

        // Pass 1: all Stage 1s without barriers between independent projections
        for (int i = 0; i < dispatches.Length; i++)
        {
            var d = dispatches[i];
            var mat = (D3D12MatrixHandle)d.Matrix;
            uint zResFloatOff = ((uint)mat.Primary.Rank + 3u) & ~3u;
            DispatchLtb2Stage1Fused(
                mat.Buffer.Resource,
                mat.Primary,
                mat.Residual,
                Unwrap(d.X).Resource,
                Unwrap(d.ZScratch).Resource,
                zResFloatOff);
        }

        // Single batched barrier for all Z scratch buffers
        IGpuTensorBuffer[] zBufs = new IGpuTensorBuffer[dispatches.Length];
        for (int i = 0; i < dispatches.Length; i++)
            zBufs[i] = dispatches[i].ZScratch;
        Barrier(zBufs);

        // Pass 2: all Stage 2s without barriers between independent projections
        for (int i = 0; i < dispatches.Length; i++)
        {
            var d = dispatches[i];
            var mat = (D3D12MatrixHandle)d.Matrix;
            uint zResFloatOff = ((uint)mat.Primary.Rank + 3u) & ~3u;
            var biasRes = (d.HasBias && d.OwnerLayer is D3D12PackedLayerHandle layer)
                ? layer.BackingBuffer.Resource
                : _device.DummyBuffer;
            DispatchLtb2Stage2Fused(
                mat.Buffer.Resource,
                mat.Primary,
                mat.Residual,
                Unwrap(d.ZScratch).Resource,
                Unwrap(d.Y).Resource,
                biasRes,
                d.BiasByteOffset,
                d.HasBias,
                d.AccumulateY,
                zResFloatOff);
        }

        // Pass 3 (hybrid only): zero barriers/dispatches emitted when all items are non-hybrid.
        int hybridCount = 0;
        for (int i = 0; i < dispatches.Length; i++)
        {
            if (((D3D12MatrixHandle)dispatches[i].Matrix).Salient.HasValue)
                hybridCount++;
        }

        if (hybridCount > 0)
        {
            IGpuTensorBuffer[] yBarriers = new IGpuTensorBuffer[hybridCount];
            int bCount = 0;
            for (int i = 0; i < dispatches.Length; i++)
            {
                var d = dispatches[i];
                if (!((D3D12MatrixHandle)d.Matrix).Salient.HasValue) continue;
                bool seen = false;
                for (int j = 0; j < bCount; j++)
                {
                    if (ReferenceEquals(yBarriers[j], d.Y))
                    {
                        seen = true;
                        break;
                    }
                }
                if (!seen)
                    yBarriers[bCount++] = d.Y;
            }
            Barrier(yBarriers.AsSpan(0, bCount));

            IGpuTensorBuffer[] writtenY = new IGpuTensorBuffer[hybridCount];
            int writtenCount = 0;
            for (int i = 0; i < dispatches.Length; i++)
            {
                var d = dispatches[i];
                var mat = (D3D12MatrixHandle)d.Matrix;
                if (mat.Salient is { } sal)
                {
                    for (int j = 0; j < writtenCount; j++)
                    {
                        if (ReferenceEquals(writtenY[j], d.Y))
                        {
                            Barrier(d.Y);
                            writtenY[j] = writtenY[--writtenCount];
                            break;
                        }
                    }
                    DispatchSalientMatVec(sal, mat.Buffer, d.X, d.Y, accumulateY: true);
                    writtenY[writtenCount++] = d.Y;
                }
            }
        }
    }

    public void DispatchSalientMatVec(
        PackedSalientOffsets salient,
        IGpuTensorBuffer layerBuffer,
        IGpuTensorBuffer x,
        IGpuTensorBuffer y,
        bool accumulateY = true)
    {
        EnsureLtb2Pipelines();
        var cmd = _device.CommandList;
        var layerRes = Unwrap(layerBuffer).Resource;
        var xRes = Unwrap(x).Resource;
        var yRes = Unwrap(y).Resource;

        ID3D12PipelineState pso = salient.WeightKind switch
        {
            GltbTensorKind.F16 => _psoSalientF16Gemv!,
            GltbTensorKind.Q8_0Aligned => _psoSalientQ8Gemv!,
            _ => throw new NotSupportedException($"Unsupported salient weight kind: {salient.WeightKind}.")
        };

        cmd.SetComputeRootSignature(_sigSalientGemv!);
        cmd.SetPipelineState(pso);
        cmd.SetComputeRootShaderResourceView(1, layerRes.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, xRes.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, yRes.GPUVirtualAddress);

        uint* p = stackalloc uint[8];
        p[0] = (uint)salient.Rows;
        p[1] = (uint)salient.Cols;
        p[2] = (uint)salient.SalientCount;
        p[3] = salient.WeightKind == GltbTensorKind.F16 ? salient.SalRowStrideU32 : salient.BlocksPerRow;
        p[4] = salient.ColIndicesOffset;
        p[5] = salient.WeightsOffset;
        p[6] = accumulateY ? 1u : 0u;

        for (int r = 0; r < salient.Rows; r += GemvChunkRows)
        {
            int chunk = Math.Min(salient.Rows - r, GemvChunkRows);
            p[7] = (uint)r;
            cmd.SetComputeRoot32BitConstants(0, 8, (IntPtr)p, 0);
            cmd.Dispatch((uint)((chunk + 3) / 4), 1, 1);
        }
    }

    public void DispatchSalientMatMulBatch(
        PackedSalientOffsets salient,
        IGpuTensorBuffer layerBuffer,
        IGpuTensorBuffer x,
        IGpuTensorBuffer y,
        int batchSize,
        bool accumulateY = true)
    {
        if (batchSize <= 0) return;
        if (batchSize == 1)
        {
            DispatchSalientMatVec(salient, layerBuffer, x, y, accumulateY);
            return;
        }

        EnsureLtb2Pipelines();
        var cmd = _device.CommandList;
        var layerRes = Unwrap(layerBuffer).Resource;
        var xRes = Unwrap(x).Resource;
        var yRes = Unwrap(y).Resource;

        ID3D12PipelineState pso = salient.WeightKind switch
        {
            GltbTensorKind.F16 => _psoSalientF16Gemm!,
            GltbTensorKind.Q8_0Aligned => _psoSalientQ8Gemm!,
            _ => throw new NotSupportedException($"Unsupported salient weight kind: {salient.WeightKind}.")
        };

        cmd.SetComputeRootSignature(_sigSalientGemm!);
        cmd.SetPipelineState(pso);
        cmd.SetComputeRootShaderResourceView(1, layerRes.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, xRes.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, yRes.GPUVirtualAddress);

        uint* p = stackalloc uint[9];
        p[0] = (uint)salient.Rows;
        p[1] = (uint)salient.Cols;
        p[2] = (uint)salient.SalientCount;
        p[3] = (uint)batchSize;
        p[4] = salient.WeightKind == GltbTensorKind.F16 ? salient.SalRowStrideU32 : salient.BlocksPerRow;
        p[5] = salient.ColIndicesOffset;
        p[6] = salient.WeightsOffset;
        p[7] = accumulateY ? 1u : 0u;

        uint groupsX = (uint)((batchSize + 15) / 16);
        for (int r = 0; r < salient.Rows; r += GemvChunkRows)
        {
            int chunk = Math.Min(salient.Rows - r, GemvChunkRows);
            p[8] = (uint)r;
            cmd.SetComputeRoot32BitConstants(0, 9, (IntPtr)p, 0);
            cmd.Dispatch(groupsX, (uint)((chunk + 31) / 32), 1);
        }
    }

    private void DispatchLtb2Stage1Fused(
        ID3D12Resource layerRes,
        PackedPathOffsets pri,
        PackedPathOffsets? res,
        ID3D12Resource xRes,
        ID3D12Resource zRes,
        uint zResFloatOff)
    {
        EnsureLtb2Pipelines();
        var cmd = _device.CommandList;

        cmd.SetComputeRootSignature(_sigLtb2Stage1Fused!);
        cmd.SetPipelineState(_psoLtb2Stage1Fused!);
        cmd.SetComputeRootShaderResourceView(1, layerRes.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, xRes.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, zRes.GPUVirtualAddress);

        int rankP = pri.Rank;
        int rankR = res?.Rank ?? 0;
        int totalRank = rankP + rankR;

        uint* p = stackalloc uint[13];
        p[0] = (uint)pri.Cols;
        p[1] = (uint)rankP;
        p[2] = pri.VStrideU32;
        p[3] = pri.VBitsOffset;
        p[4] = pri.ColScalesOffset;
        p[5] = pri.LatentScalesOffset;
        if (res is { } r)
        {
            p[6] = (uint)r.Rank;
            p[7] = r.VStrideU32;
            p[8] = r.VBitsOffset;
            p[9] = r.ColScalesOffset;
            p[10] = r.LatentScalesOffset;
        }
        else
        {
            p[6] = 0u;
            p[7] = 0u;
            p[8] = 0u;
            p[9] = 0u;
            p[10] = 0u;
        }
        p[11] = zResFloatOff;

        for (int row = 0; row < totalRank; row += GemvChunkRows)
        {
            int chunk = Math.Min(totalRank - row, GemvChunkRows);
            p[12] = (uint)row;
            cmd.SetComputeRoot32BitConstants(0, 13, (IntPtr)p, 0);
            cmd.Dispatch((uint)((chunk + 3) / 4), 1, 1);
        }
    }

    private void DispatchLtb2Stage2Fused(
        ID3D12Resource layerRes,
        PackedPathOffsets pri,
        PackedPathOffsets? res,
        ID3D12Resource zRes,
        ID3D12Resource yRes,
        ID3D12Resource biasRes,
        uint biasOffset,
        bool hasBias,
        bool accumulateY,
        uint zResFloatOff)
    {
        EnsureLtb2Pipelines();
        var cmd = _device.CommandList;

        cmd.SetComputeRootSignature(_sigLtb2Stage2Fused!);
        cmd.SetPipelineState(_psoLtb2Stage2Fused!);
        cmd.SetComputeRootShaderResourceView(1, layerRes.GPUVirtualAddress);
        cmd.SetComputeRootShaderResourceView(2, biasRes.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, zRes.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(4, yRes.GPUVirtualAddress);

        uint* p = stackalloc uint[13];
        p[0] = (uint)pri.Rows;
        p[1] = (accumulateY ? 1u : 0u) | (hasBias ? 2u : 0u);
        p[3] = biasOffset;
        p[4] = (uint)pri.Rank;
        p[5] = pri.UStrideU32;
        p[6] = pri.UBitsOffset;
        p[7] = pri.RowScalesOffset;
        if (res is { } r)
        {
            p[8] = (uint)r.Rank;
            p[9] = r.UStrideU32;
            p[10] = r.UBitsOffset;
            p[11] = r.RowScalesOffset;
        }
        else
        {
            p[8] = 0u;
            p[9] = 0u;
            p[10] = 0u;
            p[11] = 0u;
        }
        p[12] = zResFloatOff;

        for (int row = 0; row < pri.Rows; row += GemvChunkRows)
        {
            int chunk = Math.Min(pri.Rows - row, GemvChunkRows);
            p[2] = (uint)row;
            cmd.SetComputeRoot32BitConstants(0, 13, (IntPtr)p, 0);
            cmd.Dispatch((uint)((chunk + 3) / 4), 1, 1);
        }
    }

    private void DispatchLtb2Path(
        ID3D12Resource layerRes,
        PackedPathOffsets path,
        ID3D12Resource xRes,
        ID3D12Resource zRes,
        ID3D12Resource yRes,
        ID3D12Resource biasRes,
        uint biasOffset,
        bool hasBias,
        bool accumulateY)
    {
        EnsureLtb2Pipelines();
        var cmd = _device.CommandList;

        // Stage 1: Z[rank] = Ltb2Stage1(X[cols])
        cmd.SetComputeRootSignature(_sigLtb2Stage1!);
        cmd.SetPipelineState(_psoLtb2Stage1!);
        cmd.SetComputeRootShaderResourceView(1, layerRes.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, xRes.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, zRes.GPUVirtualAddress);

        uint* p1 = stackalloc uint[8];
        p1[0] = (uint)path.Cols;
        p1[1] = (uint)path.Rank;
        p1[2] = path.VStrideU32;
        p1[3] = path.VBitsOffset;
        p1[4] = path.ColScalesOffset;
        p1[5] = path.LatentScalesOffset;
        p1[7] = 0u;

        for (int r = 0; r < path.Rank; r += GemvChunkRows)
        {
            int chunk = Math.Min(path.Rank - r, GemvChunkRows);
            p1[6] = (uint)r;
            cmd.SetComputeRoot32BitConstants(0, 8, (IntPtr)p1, 0);
            cmd.Dispatch((uint)((chunk + 3) / 4), 1, 1);
        }

        cmd.ResourceBarrierUnorderedAccessView(zRes);

        // Stage 2: Y[rows] (+)= Ltb2Stage2(Z[rank]) (+ bias)
        cmd.SetComputeRootSignature(_sigLtb2Stage2!);
        cmd.SetPipelineState(_psoLtb2Stage2!);
        cmd.SetComputeRootShaderResourceView(1, layerRes.GPUVirtualAddress);
        cmd.SetComputeRootShaderResourceView(2, biasRes.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, zRes.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(4, yRes.GPUVirtualAddress);

        uint* p2 = stackalloc uint[8];
        p2[0] = (uint)path.Rows;
        p2[1] = (uint)path.Rank;
        p2[2] = path.UStrideU32;
        p2[3] = path.UBitsOffset;
        p2[4] = path.RowScalesOffset;
        p2[5] = (accumulateY ? 1u : 0u) | (hasBias ? 2u : 0u);
        p2[7] = biasOffset;

        for (int r = 0; r < path.Rows; r += GemvChunkRows)
        {
            int chunk = Math.Min(path.Rows - r, GemvChunkRows);
            p2[6] = (uint)r;
            cmd.SetComputeRoot32BitConstants(0, 8, (IntPtr)p2, 0);
            cmd.Dispatch((uint)((chunk + 3) / 4), 1, 1);
        }
    }

    public void DispatchDenseGemv(GltbTensorKind kind, IGpuTensorBuffer weight, IGpuTensorBuffer x, IGpuTensorBuffer y, int rows, int cols)
    {
        EnsureDenseGemvPipelines();
        var cmd = _device.CommandList;
        var wBuf = Unwrap(weight);
        var xBuf = Unwrap(x);
        var yBuf = Unwrap(y);

        ID3D12PipelineState pso = kind switch
        {
            GltbTensorKind.Q8_0Aligned => _psoQ8Gemv!,
            GltbTensorKind.Q4_0Aligned => _psoQ4Gemv!,
            _ => throw new NotSupportedException($"Unsupported dense GEMV tensor kind: {kind}.")
        };

        cmd.SetComputeRootSignature(_sigDenseGemv!);
        cmd.SetPipelineState(pso);
        cmd.SetComputeRootShaderResourceView(1, wBuf.Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, xBuf.Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, yBuf.Resource.GPUVirtualAddress);

        uint blocksPerRow = (uint)GpuQuantBlocks.GetBlocksPerRow(cols);
        uint* p = stackalloc uint[4];
        p[0] = (uint)cols;
        p[1] = (uint)rows;
        p[2] = blocksPerRow;

        for (int r = 0; r < rows; r += GemvChunkRows)
        {
            int chunk = Math.Min(rows - r, GemvChunkRows);
            p[3] = (uint)r;
            cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)p, 0);
            cmd.Dispatch((uint)((chunk + 3) / 4), 1, 1);
        }
    }

    public void DispatchEmbedLookup(GltbTensorKind kind, IGpuTensorBuffer embd, int tokenId, IGpuTensorBuffer dst, int hiddenSize)
    {
        EnsureEmbedPipelines();
        var cmd = _device.CommandList;
        var eBuf = Unwrap(embd);
        var dBuf = Unwrap(dst);

        ID3D12PipelineState pso = kind switch
        {
            GltbTensorKind.Q8_0Aligned => _psoEmbedQ8!,
            GltbTensorKind.Q4_0Aligned => _psoEmbedQ4!,
            _ => throw new NotSupportedException($"Unsupported embedding tensor kind: {kind}.")
        };

        cmd.SetComputeRootSignature(_sigEmbed!);
        cmd.SetPipelineState(pso);
        cmd.SetComputeRootShaderResourceView(1, eBuf.Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, dBuf.Resource.GPUVirtualAddress);

        uint* p = stackalloc uint[4];
        p[0] = (uint)hiddenSize;
        p[1] = (uint)tokenId;
        p[2] = (uint)GpuQuantBlocks.GetBlocksPerRow(hiddenSize);
        p[3] = 0u;
        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)p, 0);
        cmd.Dispatch((uint)((hiddenSize + 255) / 256), 1, 1);
    }

    public void DispatchRmsNorm(IGpuTensorBuffer x, IGpuTensorBuffer weight, ulong weightByteOffset, IGpuTensorBuffer dst, int size, float eps)
    {
        EnsureTransformerPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigRmsNorm!);
        cmd.SetPipelineState(_psoRmsNorm!);

        uint* p = stackalloc uint[4];
        p[0] = (uint)size;
        p[1] = BitConverter.SingleToUInt32Bits(eps);
        p[2] = checked((uint)weightByteOffset);
        p[3] = 0u;
        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, Unwrap(weight).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, Unwrap(x).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, Unwrap(dst).Resource.GPUVirtualAddress);
        cmd.Dispatch(1, 1, 1);
    }

    public void DispatchRmsNormHeads(IGpuTensorBuffer x, IGpuTensorBuffer weight, ulong weightByteOffset, int nHeads, int headDim, float eps)
    {
        EnsureTransformerPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigRmsNormHeads!);
        cmd.SetPipelineState(_psoRmsNormHeads!);

        uint* p = stackalloc uint[4];
        p[0] = (uint)headDim;
        p[1] = (uint)nHeads;
        p[2] = BitConverter.SingleToUInt32Bits(eps);
        p[3] = checked((uint)weightByteOffset);
        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, Unwrap(weight).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, Unwrap(x).Resource.GPUVirtualAddress);
        cmd.Dispatch((uint)nHeads, 1, 1);
    }

    public void DispatchRoPE(IGpuTensorBuffer q, IGpuTensorBuffer k, int nHeadsQ, int nHeadsKv, int headDim, int pos, float ropeTheta, float freqScale, GltbRopeLayout layout) =>
        DispatchRoPE(q, k, nHeadsQ, nHeadsKv, headDim, pos, ropeTheta, freqScale, layout, 0.0f, 1.0f, 1.0f, 1.0f);

    public void DispatchRoPE(IGpuTensorBuffer q, IGpuTensorBuffer k, int nHeadsQ, int nHeadsKv, int headDim, int pos, float ropeTheta, float freqScale, GltbRopeLayout layout, float yarnLow, float yarnHigh, float yarnInvFactor, float yarnAttnFactor)
    {
        EnsureTransformerPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigRoPE!);
        cmd.SetPipelineState(_psoRoPE!);

        uint* p = stackalloc uint[11];
        p[0] = (uint)nHeadsQ;
        p[1] = (uint)nHeadsKv;
        p[2] = (uint)headDim;
        p[3] = (uint)pos;
        p[4] = BitConverter.SingleToUInt32Bits(ropeTheta);
        p[5] = BitConverter.SingleToUInt32Bits(freqScale);
        p[6] = (uint)layout;
        p[7] = BitConverter.SingleToUInt32Bits(yarnLow);
        p[8] = BitConverter.SingleToUInt32Bits(yarnHigh);
        p[9] = BitConverter.SingleToUInt32Bits(yarnInvFactor);
        p[10] = BitConverter.SingleToUInt32Bits(yarnAttnFactor);
        cmd.SetComputeRoot32BitConstants(0, 11, (IntPtr)p, 0);
        cmd.SetComputeRootUnorderedAccessView(1, Unwrap(q).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, Unwrap(k).Resource.GPUVirtualAddress);

        uint totalHalf = (uint)((nHeadsQ + nHeadsKv) * (headDim >> 1));
        cmd.Dispatch((totalHalf + 255u) / 256u, 1, 1);
    }

    public void DispatchKvCacheStore(KvCacheMode mode, IGpuTensorBuffer k, IGpuTensorBuffer v, IGpuTensorBuffer kCache, IGpuTensorBuffer vCache, int nHeadsKv, int headDim, int maxSeqLen, int pos)
    {
        EnsureTransformerPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigKvStore!);
        cmd.SetPipelineState(mode == KvCacheMode.Fp16 ? _psoKvStoreF16! : _psoKvStoreQ4!);

        uint* p = stackalloc uint[4];
        p[0] = (uint)nHeadsKv;
        p[1] = (uint)headDim;
        p[2] = (uint)maxSeqLen;
        p[3] = (uint)pos;
        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)p, 0);
        cmd.SetComputeRootUnorderedAccessView(1, Unwrap(k).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, Unwrap(v).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, Unwrap(kCache).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(4, Unwrap(vCache).Resource.GPUVirtualAddress);

        if (mode == KvCacheMode.Fp16)
        {
            uint pairs = (uint)((headDim + 1) >> 1);
            uint total = (uint)nHeadsKv * pairs;
            cmd.Dispatch((total + 127u) / 128u, 1, 1);
        }
        else
        {
            int nb = (headDim + 31) >> 5;
            int numPairs = (nb + 1) >> 1;
            cmd.Dispatch((uint)(nHeadsKv * numPairs), 1, 1);
        }
    }

    public void DispatchAttentionGqa(KvCacheMode mode, IGpuTensorBuffer q, IGpuTensorBuffer kCache, IGpuTensorBuffer vCache, IGpuTensorBuffer attnOut, int nHeadsQ, int nHeadsKv, int headDim, int maxSeqLen, int pos, float attnScale)
    {
        ValidateAttentionGqaArgs(nHeadsQ, nHeadsKv, headDim);
        EnsureTransformerPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigAttnGqa!);
        cmd.SetPipelineState(mode == KvCacheMode.Fp16 ? _psoAttnGqaF16! : _psoAttnGqaQ4!);

        uint* p = stackalloc uint[6];
        p[0] = (uint)nHeadsQ;
        p[1] = (uint)nHeadsKv;
        p[2] = (uint)headDim;
        p[3] = (uint)maxSeqLen;
        p[4] = (uint)pos;
        p[5] = BitConverter.SingleToUInt32Bits(attnScale);
        cmd.SetComputeRoot32BitConstants(0, 6, (IntPtr)p, 0);
        cmd.SetComputeRootUnorderedAccessView(1, Unwrap(q).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, Unwrap(kCache).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, Unwrap(vCache).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(4, Unwrap(attnOut).Resource.GPUVirtualAddress);
        cmd.Dispatch((uint)nHeadsQ, 1, 1);
    }

    public void DispatchSwiGLU(IGpuTensorBuffer gate, IGpuTensorBuffer up, IGpuTensorBuffer dst, int size)
    {
        EnsureTransformerPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigSwiGLU!);
        cmd.SetPipelineState(_psoSwiGLU!);
        uint uSize = (uint)size;
        cmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)(&uSize), 0);
        cmd.SetComputeRootUnorderedAccessView(1, Unwrap(gate).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, Unwrap(up).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, Unwrap(dst).Resource.GPUVirtualAddress);
        cmd.Dispatch((uint)((size + 255) / 256), 1, 1);
    }

    public void DispatchVecAdd(IGpuTensorBuffer src, IGpuTensorBuffer dst, int size)
    {
        EnsureTransformerPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigVecAdd!);
        cmd.SetPipelineState(_psoVecAdd!);
        uint uSize = (uint)size;
        cmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)(&uSize), 0);
        cmd.SetComputeRootUnorderedAccessView(1, Unwrap(src).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, Unwrap(dst).Resource.GPUVirtualAddress);
        cmd.Dispatch((uint)((size + 255) / 256), 1, 1);
    }

    public void DispatchArgMax(IGpuTensorBuffer logits, IGpuTensorBuffer bestTokenOut, int size)
    {
        EnsureTransformerPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigArgMax!);
        cmd.SetPipelineState(_psoArgMax!);
        uint uSize = (uint)size;
        cmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)(&uSize), 0);
        cmd.SetComputeRootUnorderedAccessView(1, Unwrap(logits).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, Unwrap(bestTokenOut).Resource.GPUVirtualAddress);
        cmd.Dispatch(1, 1, 1);
    }

    public void DispatchRmsNormHeadsRoPE(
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
        GltbRopeLayout layout) =>
        DispatchRmsNormHeadsRoPE(q, k, normWeights, qNormByteOffset, kNormByteOffset, hasQNorm, hasKNorm, nHeadsQ, nHeadsKv, headDim, eps, pos, ropeTheta, freqScale, layout, 0.0f, 1.0f, 1.0f, 1.0f);

    public void DispatchRmsNormHeadsRoPE(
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
        float yarnAttnFactor)
    {
        if (headDim <= 512 && (headDim & 1) == 0)
        {
            EnsureTransformerPipelines();
            var cmd = _device.CommandList;
            cmd.SetComputeRootSignature(_sigRmsNormHeadsRoPE!);
            cmd.SetPipelineState(_psoRmsNormHeadsRoPE!);

            uint* p = stackalloc uint[15];
            p[0] = (uint)nHeadsQ;
            p[1] = (uint)nHeadsKv;
            p[2] = (uint)headDim;
            p[3] = (uint)pos;
            p[4] = BitConverter.SingleToUInt32Bits(ropeTheta);
            p[5] = BitConverter.SingleToUInt32Bits(freqScale);
            p[6] = (uint)layout;
            p[7] = BitConverter.SingleToUInt32Bits(eps);
            p[8] = checked((uint)qNormByteOffset);
            p[9] = checked((uint)kNormByteOffset);
            p[10] = (hasQNorm ? 1u : 0u) | (hasKNorm ? 2u : 0u);
            p[11] = BitConverter.SingleToUInt32Bits(yarnLow);
            p[12] = BitConverter.SingleToUInt32Bits(yarnHigh);
            p[13] = BitConverter.SingleToUInt32Bits(yarnInvFactor);
            p[14] = BitConverter.SingleToUInt32Bits(yarnAttnFactor);

            cmd.SetComputeRoot32BitConstants(0, 15, (IntPtr)p, 0);
            cmd.SetComputeRootShaderResourceView(1, Unwrap(normWeights).Resource.GPUVirtualAddress);
            cmd.SetComputeRootUnorderedAccessView(2, Unwrap(q).Resource.GPUVirtualAddress);
            cmd.SetComputeRootUnorderedAccessView(3, Unwrap(k).Resource.GPUVirtualAddress);
            cmd.Dispatch((uint)(nHeadsQ + nHeadsKv), 1, 1);
            return;
        }

        if (hasQNorm)
            DispatchRmsNormHeads(q, normWeights, qNormByteOffset, nHeadsQ, headDim, eps);
        if (hasKNorm)
            DispatchRmsNormHeads(k, normWeights, kNormByteOffset, nHeadsKv, headDim, eps);
        if (hasQNorm && hasKNorm)
            Barrier([q, k]);
        else if (hasQNorm)
            Barrier(q);
        else if (hasKNorm)
            Barrier(k);

        DispatchRoPE(q, k, nHeadsQ, nHeadsKv, headDim, pos, ropeTheta, freqScale, layout, yarnLow, yarnHigh, yarnInvFactor, yarnAttnFactor);
    }

    public void DispatchEmbedLookupBatch(GltbTensorKind kind, IGpuTensorBuffer embd, IGpuTensorBuffer tokenIds, IGpuTensorBuffer dst, int batchSize, int hiddenSize, int tokenOffset = 0)
    {
        if (batchSize <= 0) return;
        EnsureEmbedPipelines();
        var cmd = _device.CommandList;
        var eBuf = Unwrap(embd);
        var idsBuf = Unwrap(tokenIds);
        var dBuf = Unwrap(dst);

        ID3D12PipelineState pso = kind switch
        {
            GltbTensorKind.Q8_0Aligned => _psoEmbedQ8Batch!,
            GltbTensorKind.Q4_0Aligned => _psoEmbedQ4Batch!,
            _ => throw new NotSupportedException($"Unsupported batch embedding tensor kind: {kind}.")
        };

        cmd.SetComputeRootSignature(_sigEmbedBatch!);
        cmd.SetPipelineState(pso);
        cmd.SetComputeRootShaderResourceView(1, eBuf.Resource.GPUVirtualAddress);
        cmd.SetComputeRootShaderResourceView(2, idsBuf.Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, dBuf.Resource.GPUVirtualAddress);

        uint* p = stackalloc uint[4];
        p[0] = (uint)hiddenSize;
        p[1] = (uint)batchSize;
        p[2] = (uint)GpuQuantBlocks.GetBlocksPerRow(hiddenSize);
        p[3] = (uint)tokenOffset;
        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)p, 0);
        cmd.Dispatch((uint)((hiddenSize + 255) / 256), (uint)batchSize, 1);
    }

    public void DispatchRmsNormBatch(IGpuTensorBuffer x, IGpuTensorBuffer weight, ulong weightByteOffset, IGpuTensorBuffer dst, int size, int batchSize, float eps, ulong srcByteOffset = 0, ulong dstByteOffset = 0)
    {
        if (batchSize <= 0) return;
        EnsureTransformerPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigRmsNormBatch!);
        cmd.SetPipelineState(_psoRmsNormBatch!);

        uint* p = stackalloc uint[6];
        p[0] = (uint)size;
        p[1] = (uint)batchSize;
        p[2] = BitConverter.SingleToUInt32Bits(eps);
        p[3] = checked((uint)weightByteOffset);
        p[4] = checked((uint)srcByteOffset);
        p[5] = checked((uint)dstByteOffset);
        cmd.SetComputeRoot32BitConstants(0, 6, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, Unwrap(weight).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, Unwrap(x).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, Unwrap(dst).Resource.GPUVirtualAddress);
        cmd.Dispatch((uint)batchSize, 1, 1);
    }

    public void DispatchRmsNormHeadsBatch(IGpuTensorBuffer x, IGpuTensorBuffer weight, ulong weightByteOffset, int nHeads, int headDim, int batchSize, float eps)
    {
        if (batchSize <= 0) return;
        EnsureTransformerPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigRmsNormHeadsBatch!);
        cmd.SetPipelineState(_psoRmsNormHeadsBatch!);

        uint* p = stackalloc uint[5];
        p[0] = (uint)headDim;
        p[1] = (uint)nHeads;
        p[2] = (uint)batchSize;
        p[3] = BitConverter.SingleToUInt32Bits(eps);
        p[4] = checked((uint)weightByteOffset);
        cmd.SetComputeRoot32BitConstants(0, 5, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, Unwrap(weight).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, Unwrap(x).Resource.GPUVirtualAddress);
        cmd.Dispatch((uint)nHeads, (uint)batchSize, 1);
    }

    public void DispatchLtb2MatMulBatch(
        IGpuLittleBitMatrix matrix,
        IGpuTensorBuffer x,
        IGpuTensorBuffer zScratch,
        IGpuTensorBuffer y,
        int batchSize,
        IGpuPackedLayer? ownerLayer = null,
        uint biasByteOffset = 0,
        bool hasBias = false,
        bool accumulateY = false)
    {
        if (batchSize <= 0) return;
        if (batchSize == 1)
        {
            DispatchLtb2MatVec(matrix, x, zScratch, y, ownerLayer, biasByteOffset, hasBias, accumulateY);
            return;
        }

        var mat = matrix as D3D12MatrixHandle ?? throw new ArgumentException("Matrix was not created by D3D12LittleBitBackend.", nameof(matrix));
        var xBuf = Unwrap(x);
        var zBuf = Unwrap(zScratch);
        var yBuf = Unwrap(y);
        var biasRes = (hasBias && ownerLayer is D3D12PackedLayerHandle layer)
            ? layer.BackingBuffer.Resource
            : _device.DummyBuffer;

        DispatchLtb2PathBatch(mat.Buffer.Resource, mat.Primary, xBuf.Resource, zBuf.Resource, yBuf.Resource, biasRes, biasByteOffset, hasBias, accumulateY, batchSize);
        if (mat.Residual is { } resPath)
        {
            Barrier([zScratch, y]);
            DispatchLtb2PathBatch(mat.Buffer.Resource, resPath, xBuf.Resource, zBuf.Resource, yBuf.Resource, _device.DummyBuffer, 0u, hasBias: false, accumulateY: true, batchSize);
        }
        if (mat.Salient is { } sal)
        {
            Barrier(y);
            DispatchSalientMatMulBatch(sal, mat.Buffer, x, y, batchSize, accumulateY: true);
        }
    }

    private void DispatchLtb2PathBatch(
        ID3D12Resource layerRes,
        PackedPathOffsets path,
        ID3D12Resource xRes,
        ID3D12Resource zRes,
        ID3D12Resource yRes,
        ID3D12Resource biasRes,
        uint biasOffset,
        bool hasBias,
        bool accumulateY,
        int batchSize)
    {
        EnsureLtb2Pipelines();
        var cmd = _device.CommandList;
        uint zStrideFloats = (uint)path.Rank;
        uint groupsX = (uint)((batchSize + 15) / 16);

        // Stage 1: Z[t, rank] = Ltb2Stage1Gemm(X[t, cols])
        cmd.SetComputeRootSignature(_sigLtb2Stage1Gemm!);
        cmd.SetPipelineState(_psoLtb2Stage1Gemm!);
        cmd.SetComputeRootShaderResourceView(1, layerRes.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, xRes.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, zRes.GPUVirtualAddress);

        uint* p1 = stackalloc uint[9];
        p1[0] = (uint)path.Cols;
        p1[1] = (uint)path.Rank;
        p1[2] = (uint)batchSize;
        p1[3] = path.VStrideU32;
        p1[4] = path.VBitsOffset;
        p1[5] = path.ColScalesOffset;
        p1[6] = path.LatentScalesOffset;
        p1[8] = zStrideFloats;

        for (int r = 0; r < path.Rank; r += GemvChunkRows)
        {
            int chunk = Math.Min(path.Rank - r, GemvChunkRows);
            p1[7] = (uint)r;
            cmd.SetComputeRoot32BitConstants(0, 9, (IntPtr)p1, 0);
            cmd.Dispatch(groupsX, (uint)((chunk + 31) / 32), 1);
        }

        cmd.ResourceBarrierUnorderedAccessView(zRes);

        // Stage 2: Y[t, rows] (+)= Ltb2Stage2Gemm(Z[t, rank]) (+ bias)
        cmd.SetComputeRootSignature(_sigLtb2Stage2Gemm!);
        cmd.SetPipelineState(_psoLtb2Stage2Gemm!);
        cmd.SetComputeRootShaderResourceView(1, layerRes.GPUVirtualAddress);
        cmd.SetComputeRootShaderResourceView(2, biasRes.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, zRes.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(4, yRes.GPUVirtualAddress);

        uint* p2 = stackalloc uint[11];
        p2[0] = (uint)path.Rows;
        p2[1] = (uint)path.Rank;
        p2[2] = (uint)batchSize;
        p2[3] = path.UStrideU32;
        p2[4] = path.UBitsOffset;
        p2[5] = path.RowScalesOffset;
        p2[6] = (accumulateY ? 1u : 0u) | (hasBias ? 2u : 0u);
        p2[8] = biasOffset;
        p2[9] = zStrideFloats;
        p2[10] = 0u;

        for (int r = 0; r < path.Rows; r += GemvChunkRows)
        {
            int chunk = Math.Min(path.Rows - r, GemvChunkRows);
            p2[7] = (uint)r;
            cmd.SetComputeRoot32BitConstants(0, 11, (IntPtr)p2, 0);
            cmd.Dispatch(groupsX, (uint)((chunk + 31) / 32), 1);
        }
    }

    public void DispatchRoPEBatch(IGpuTensorBuffer q, IGpuTensorBuffer k, int nHeadsQ, int nHeadsKv, int headDim, int startPos, int batchSize, float ropeTheta, float freqScale, GltbRopeLayout layout) =>
        DispatchRoPEBatch(q, k, nHeadsQ, nHeadsKv, headDim, startPos, batchSize, ropeTheta, freqScale, layout, 0.0f, 1.0f, 1.0f, 1.0f);

    public void DispatchRoPEBatch(IGpuTensorBuffer q, IGpuTensorBuffer k, int nHeadsQ, int nHeadsKv, int headDim, int startPos, int batchSize, float ropeTheta, float freqScale, GltbRopeLayout layout, float yarnLow, float yarnHigh, float yarnInvFactor, float yarnAttnFactor)
    {
        if (batchSize <= 0) return;
        EnsureTransformerPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigRoPEBatch!);
        cmd.SetPipelineState(_psoRoPEBatch!);

        uint* p = stackalloc uint[12];
        p[0] = (uint)nHeadsQ;
        p[1] = (uint)nHeadsKv;
        p[2] = (uint)headDim;
        p[3] = (uint)startPos;
        p[4] = (uint)batchSize;
        p[5] = BitConverter.SingleToUInt32Bits(ropeTheta);
        p[6] = BitConverter.SingleToUInt32Bits(freqScale);
        p[7] = (uint)layout;
        p[8] = BitConverter.SingleToUInt32Bits(yarnLow);
        p[9] = BitConverter.SingleToUInt32Bits(yarnHigh);
        p[10] = BitConverter.SingleToUInt32Bits(yarnInvFactor);
        p[11] = BitConverter.SingleToUInt32Bits(yarnAttnFactor);
        cmd.SetComputeRoot32BitConstants(0, 12, (IntPtr)p, 0);
        cmd.SetComputeRootUnorderedAccessView(1, Unwrap(q).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, Unwrap(k).Resource.GPUVirtualAddress);

        uint totalHalf = (uint)((nHeadsQ + nHeadsKv) * (headDim >> 1));
        cmd.Dispatch((totalHalf + 255u) / 256u, (uint)batchSize, 1);
    }

    public void DispatchKvCacheStoreBatch(KvCacheMode mode, IGpuTensorBuffer k, IGpuTensorBuffer v, IGpuTensorBuffer kCache, IGpuTensorBuffer vCache, int nHeadsKv, int headDim, int maxSeqLen, int startPos, int batchSize)
    {
        if (batchSize <= 0) return;
        EnsureTransformerPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigKvStoreBatch!);
        cmd.SetPipelineState(mode == KvCacheMode.Fp16 ? _psoKvStoreF16Batch! : _psoKvStoreQ4Batch!);

        uint* p = stackalloc uint[5];
        p[0] = (uint)nHeadsKv;
        p[1] = (uint)headDim;
        p[2] = (uint)maxSeqLen;
        p[3] = (uint)startPos;
        p[4] = (uint)batchSize;
        cmd.SetComputeRoot32BitConstants(0, 5, (IntPtr)p, 0);
        cmd.SetComputeRootUnorderedAccessView(1, Unwrap(k).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, Unwrap(v).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, Unwrap(kCache).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(4, Unwrap(vCache).Resource.GPUVirtualAddress);

        if (mode == KvCacheMode.Fp16)
        {
            uint pairs = (uint)((headDim + 1) >> 1);
            uint total = (uint)nHeadsKv * pairs;
            cmd.Dispatch((total + 127u) / 128u, (uint)batchSize, 1);
        }
        else
        {
            int nb = (headDim + 31) >> 5;
            int numPairs = (nb + 1) >> 1;
            cmd.Dispatch((uint)(nHeadsKv * numPairs), (uint)batchSize, 1);
        }
    }

    public void DispatchAttentionGqaBatch(KvCacheMode mode, IGpuTensorBuffer q, IGpuTensorBuffer kCache, IGpuTensorBuffer vCache, IGpuTensorBuffer attnOut, int nHeadsQ, int nHeadsKv, int headDim, int maxSeqLen, int startPos, int batchSize, float attnScale)
    {
        if (batchSize <= 0) return;
        ValidateAttentionGqaArgs(nHeadsQ, nHeadsKv, headDim);
        EnsureTransformerPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigAttnGqaBatch!);
        cmd.SetPipelineState(mode == KvCacheMode.Fp16 ? _psoAttnGqaF16Batch! : _psoAttnGqaQ4Batch!);

        uint* p = stackalloc uint[7];
        p[0] = (uint)nHeadsQ;
        p[1] = (uint)nHeadsKv;
        p[2] = (uint)headDim;
        p[3] = (uint)maxSeqLen;
        p[4] = (uint)startPos;
        p[5] = (uint)batchSize;
        p[6] = BitConverter.SingleToUInt32Bits(attnScale);
        cmd.SetComputeRoot32BitConstants(0, 7, (IntPtr)p, 0);
        cmd.SetComputeRootUnorderedAccessView(1, Unwrap(q).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, Unwrap(kCache).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, Unwrap(vCache).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(4, Unwrap(attnOut).Resource.GPUVirtualAddress);
        cmd.Dispatch((uint)nHeadsQ, (uint)batchSize, 1);
    }

    public void DispatchSwiGLUBatch(IGpuTensorBuffer gate, IGpuTensorBuffer up, IGpuTensorBuffer dst, int size, int batchSize)
    {
        if (batchSize <= 0) return;
        EnsureTransformerPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigSwiGLUBatch!);
        cmd.SetPipelineState(_psoSwiGLUBatch!);

        uint* p = stackalloc uint[2];
        p[0] = (uint)size;
        p[1] = (uint)batchSize;
        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)p, 0);
        cmd.SetComputeRootUnorderedAccessView(1, Unwrap(gate).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, Unwrap(up).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, Unwrap(dst).Resource.GPUVirtualAddress);
        cmd.Dispatch((uint)((size + 255) / 256), (uint)batchSize, 1);
    }

    public void DispatchVecAddBatch(IGpuTensorBuffer src, IGpuTensorBuffer dst, int size, int batchSize)
    {
        if (batchSize <= 0) return;
        EnsureTransformerPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigVecAddBatch!);
        cmd.SetPipelineState(_psoVecAddBatch!);

        uint* p = stackalloc uint[2];
        p[0] = (uint)size;
        p[1] = (uint)batchSize;
        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)p, 0);
        cmd.SetComputeRootUnorderedAccessView(1, Unwrap(src).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, Unwrap(dst).Resource.GPUVirtualAddress);
        cmd.Dispatch((uint)((size + 255) / 256), (uint)batchSize, 1);
    }

    public void DispatchTiledGemm(
        IGpuTensorBuffer a,
        IGpuTensorBuffer b,
        IGpuTensorBuffer c,
        int m,
        int n,
        int k,
        bool transA = false,
        bool transB = false,
        bool subtractMode = false)
    {
        EnsureEncoderPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigTiledGemm!);
        cmd.SetPipelineState(_psoTiledGemm!);

        uint* p = stackalloc uint[6];
        p[0] = (uint)m;
        p[1] = (uint)n;
        p[2] = (uint)k;
        p[3] = transA ? 1u : 0u;
        p[4] = transB ? 1u : 0u;
        p[5] = subtractMode ? 1u : 0u;
        cmd.SetComputeRoot32BitConstants(0, 6, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, Unwrap(a).Resource.GPUVirtualAddress);
        cmd.SetComputeRootShaderResourceView(2, Unwrap(b).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(3, Unwrap(c).Resource.GPUVirtualAddress);
        cmd.Dispatch((uint)((n + 15) / 16), (uint)((m + 15) / 16), 1);
    }

    public void DispatchColScale(IGpuTensorBuffer w, IGpuTensorBuffer scales, int rows, int cols)
    {
        EnsureEncoderPipelines();
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_sigColScale!);
        cmd.SetPipelineState(_psoColScale!);

        uint* p = stackalloc uint[2];
        p[0] = (uint)rows;
        p[1] = (uint)cols;
        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, Unwrap(scales).Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, Unwrap(w).Resource.GPUVirtualAddress);

        uint total = checked((uint)((long)rows * cols));
        cmd.Dispatch((total + 255u) / 256u, 1, 1);
    }

    public void ComputeLittleBit2ResidualOnGpu(LittleBit2Path primary, IGpuTensorBuffer wTarget, int rows, int cols)
    {
        ArgumentNullException.ThrowIfNull(primary);
        EnsureEncoderPipelines();

        using var ms = new MemoryStream(checked((int)primary.PackedByteCount + EstimateOddStridePadBytes(primary) + 128));
        var offsets = WritePathPayload(ms, primary);
        using var pathBuf = (D3D12BufferHandle)UploadBuffer(ms.GetBuffer().AsSpan(0, checked((int)ms.Length)));
        using var uMat = (D3D12BufferHandle)CreateBuffer(checked((ulong)rows * (ulong)primary.Rank * sizeof(float)));
        using var vMat = (D3D12BufferHandle)CreateBuffer(checked((ulong)primary.Rank * (ulong)cols * sizeof(float)));

        BeginCommandList();
        var cmd = _device.CommandList;

        cmd.SetComputeRootSignature(_sigUnpackU!);
        cmd.SetPipelineState(_psoUnpackU!);
        uint* pu = stackalloc uint[6];
        pu[0] = (uint)rows;
        pu[1] = (uint)primary.Rank;
        pu[2] = offsets.UStrideU32;
        pu[3] = offsets.UBitsOffset;
        pu[4] = offsets.RowScalesOffset;
        pu[5] = offsets.LatentScalesOffset;
        cmd.SetComputeRoot32BitConstants(0, 6, (IntPtr)pu, 0);
        cmd.SetComputeRootShaderResourceView(1, pathBuf.Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, uMat.Resource.GPUVirtualAddress);
        cmd.Dispatch((uint)((rows * primary.Rank + 255) / 256), 1, 1);

        cmd.SetComputeRootSignature(_sigUnpackV!);
        cmd.SetPipelineState(_psoUnpackV!);
        uint* pv = stackalloc uint[5];
        pv[0] = (uint)primary.Rank;
        pv[1] = (uint)cols;
        pv[2] = offsets.VStrideU32;
        pv[3] = offsets.VBitsOffset;
        pv[4] = offsets.ColScalesOffset;
        cmd.SetComputeRoot32BitConstants(0, 5, (IntPtr)pv, 0);
        cmd.SetComputeRootShaderResourceView(1, pathBuf.Resource.GPUVirtualAddress);
        cmd.SetComputeRootUnorderedAccessView(2, vMat.Resource.GPUVirtualAddress);
        cmd.Dispatch((uint)((primary.Rank * cols + 255) / 256), 1, 1);

        Barrier();
        DispatchTiledGemm(uMat, vMat, wTarget, rows, cols, primary.Rank, transA: false, transB: false, subtractMode: true);
        EndAndSubmit(wait: true);
    }

    public bool TryComputePolarTransposeOnGpu(ReadOnlySpan<float> mRowMajor, int r, Span<float> rOutRowMajor, int maxSteps = 18)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (r <= 0) return false;
        int total = checked(r * r);
        if (mRowMajor.Length < total || rOutRowMajor.Length < total)
            throw new ArgumentException($"Matrix buffers must contain at least {total} elements.");

        double frobSq = 0.0;
        double[] colSums = new double[r];
        double infNorm = 0.0;
        for (int i = 0; i < r; i++)
        {
            int rowOff = i * r;
            double rowSum = 0.0;
            for (int j = 0; j < r; j++)
            {
                float val = mRowMajor[rowOff + j];
                if (!float.IsFinite(val)) return false;
                double av = Math.Abs(val);
                frobSq += av * av;
                rowSum += av;
                colSums[j] += av;
            }
            if (rowSum > infNorm) infNorm = rowSum;
        }

        double oneNorm = 0.0;
        for (int j = 0; j < r; j++)
            if (colSums[j] > oneNorm) oneNorm = colSums[j];

        double frobNorm = Math.Sqrt(frobSq);
        double normBound = Math.Min(frobNorm, Math.Sqrt(oneNorm * infNorm));
        if (normBound <= 1e-12 || !double.IsFinite(normBound))
            return false;

        float invScale = (float)(1.0 / (normBound * 1.001));
        float[] x0Host = new float[total];
        for (int i = 0; i < r; i++)
        {
            int srcOff = i * r;
            for (int j = 0; j < r; j++)
                x0Host[j * r + i] = mRowMajor[srcOff + j] * invScale;
        }

        EnsureEncoderPipelines();
        ulong byteCount = (ulong)total * sizeof(float);
        using var dX0 = (D3D12BufferHandle)UploadBuffer(MemoryMarshal.AsBytes(x0Host.AsSpan()));
        using var dX1 = (D3D12BufferHandle)CreateBuffer(byteCount);
        using var dG = (D3D12BufferHandle)CreateBuffer(byteCount);

        IGpuTensorBuffer cur = dX0;
        IGpuTensorBuffer next = dX1;
        uint dispatchGroups = (uint)((total + 255) / 256);
        uint ur = (uint)r;

        BeginCommandList();
        var cmd = _device.CommandList;
        for (int step = 0; step < maxSteps; step++)
        {
            DispatchTiledGemm(cur, cur, dG, r, r, r, transA: true, transB: false, subtractMode: false);
            Barrier();

            cmd.SetComputeRootSignature(_sigNewtonSchulzPrep!);
            cmd.SetPipelineState(_psoNewtonSchulzPrep!);
            cmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)(&ur), 0);
            cmd.SetComputeRootUnorderedAccessView(1, dG.Resource.GPUVirtualAddress);
            cmd.Dispatch(dispatchGroups, 1, 1);
            Barrier();

            DispatchTiledGemm(cur, dG, next, r, r, r, transA: false, transB: false, subtractMode: false);
            Barrier();

            (cur, next) = (next, cur);
        }

        DispatchTiledGemm(cur, cur, dG, r, r, r, transA: true, transB: false, subtractMode: false);
        EndAndSubmit(wait: true);

        float[] gramCheck = new float[total];
        DownloadFloats(dG, gramCheck);
        float maxErr = 0.0f;
        for (int i = 0; i < r; i++)
        {
            int rowOff = i * r;
            for (int j = 0; j < r; j++)
            {
                float gVal = gramCheck[rowOff + j];
                if (!float.IsFinite(gVal))
                    return false;
                float diff = MathF.Abs(gVal - (i == j ? 1.0f : 0.0f));
                if (diff > maxErr) maxErr = diff;
            }
        }

        if (maxErr >= 1e-2f)
            return false;

        DownloadFloats(cur, rOutRowMajor.Slice(0, total));
        return true;
    }

    private void EnsureLtb2Pipelines()
    {
        if (_psoLtb2Stage1 != null) return;

        var s1Params = new RootParameter[]
        {
            new(new RootConstants(0, 0, 8), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigLtb2Stage1 = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, s1Params));
        _psoLtb2Stage1 = _device.CreatePipelineState(_sigLtb2Stage1, _device.CompileShader(LittleBit2GpuShaders.Ltb2Stage1Gemv));

        var s2Params = new RootParameter[]
        {
            new(new RootConstants(0, 0, 8), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigLtb2Stage2 = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, s2Params));
        _psoLtb2Stage2 = _device.CreatePipelineState(_sigLtb2Stage2, _device.CompileShader(LittleBit2GpuShaders.Ltb2Stage2Gemv));

        var s1FusedParams = new RootParameter[]
        {
            new(new RootConstants(0, 0, 13), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigLtb2Stage1Fused = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, s1FusedParams));
        _psoLtb2Stage1Fused = _device.CreatePipelineState(_sigLtb2Stage1Fused, _device.CompileShader(LittleBit2GpuShaders.Ltb2Stage1FusedGemv));

        var s2FusedParams = new RootParameter[]
        {
            new(new RootConstants(0, 0, 13), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigLtb2Stage2Fused = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, s2FusedParams));
        _psoLtb2Stage2Fused = _device.CreatePipelineState(_sigLtb2Stage2Fused, _device.CompileShader(LittleBit2GpuShaders.Ltb2Stage2FusedGemv));

        var s1GemmParams = new RootParameter[]
        {
            new(new RootConstants(0, 0, 9), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigLtb2Stage1Gemm = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, s1GemmParams));
        _psoLtb2Stage1Gemm = _device.CreatePipelineState(_sigLtb2Stage1Gemm, _device.CompileShader(LittleBit2GpuShaders.Ltb2Stage1Gemm));

        var s2GemmParams = new RootParameter[]
        {
            new(new RootConstants(0, 0, 11), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigLtb2Stage2Gemm = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, s2GemmParams));
        _psoLtb2Stage2Gemm = _device.CreatePipelineState(_sigLtb2Stage2Gemm, _device.CompileShader(LittleBit2GpuShaders.Ltb2Stage2Gemm));

        var salGemvParams = new RootParameter[]
        {
            new(new RootConstants(0, 0, 8), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigSalientGemv = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, salGemvParams));
        _psoSalientF16Gemv = _device.CreatePipelineState(_sigSalientGemv, _device.CompileShader(LittleBit2GpuShaders.SalientColF16Gemv));
        _psoSalientQ8Gemv = _device.CreatePipelineState(_sigSalientGemv, _device.CompileShader(LittleBit2GpuShaders.SalientColQ8Gemv));

        var salGemmParams = new RootParameter[]
        {
            new(new RootConstants(0, 0, 9), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigSalientGemm = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, salGemmParams));
        _psoSalientF16Gemm = _device.CreatePipelineState(_sigSalientGemm, _device.CompileShader(LittleBit2GpuShaders.SalientColF16Gemm));
        _psoSalientQ8Gemm = _device.CreatePipelineState(_sigSalientGemm, _device.CompileShader(LittleBit2GpuShaders.SalientColQ8Gemm));
    }

    private void EnsureDenseGemvPipelines()
    {
        if (_psoQ8Gemv != null) return;
        var p = new RootParameter[]
        {
            new(new RootConstants(0, 0, 4), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigDenseGemv = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, p));
        _psoQ8Gemv = _device.CreatePipelineState(_sigDenseGemv, _device.CompileShader(LittleBit2GpuShaders.Q8_0AlignedGemv));
        _psoQ4Gemv = _device.CreatePipelineState(_sigDenseGemv, _device.CompileShader(LittleBit2GpuShaders.Q4_0AlignedGemv));
    }

    private void EnsureEmbedPipelines()
    {
        if (_psoEmbedQ8 != null) return;
        var p = new RootParameter[]
        {
            new(new RootConstants(0, 0, 4), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All)
        };
        _sigEmbed = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, p));
        _psoEmbedQ8 = _device.CreatePipelineState(_sigEmbed, _device.CompileShader(LittleBit2GpuShaders.EmbedLookupQ8_0Aligned));
        _psoEmbedQ4 = _device.CreatePipelineState(_sigEmbed, _device.CompileShader(LittleBit2GpuShaders.EmbedLookupQ4_0Aligned));

        var pBatch = new RootParameter[]
        {
            new(new RootConstants(0, 0, 4), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All)
        };
        _sigEmbedBatch = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, pBatch));
        _psoEmbedQ8Batch = _device.CreatePipelineState(_sigEmbedBatch, _device.CompileShader(LittleBit2GpuShaders.EmbedLookupQ8_0AlignedBatch));
        _psoEmbedQ4Batch = _device.CreatePipelineState(_sigEmbedBatch, _device.CompileShader(LittleBit2GpuShaders.EmbedLookupQ4_0AlignedBatch));
    }

    private void EnsureTransformerPipelines()
    {
        if (_psoRmsNorm != null) return;

        var rmsP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 4), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigRmsNorm = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, rmsP));
        _psoRmsNorm = _device.CreatePipelineState(_sigRmsNorm, _device.CompileShader(TransformerGpuShaders.RmsNorm));

        var rmsHeadsP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 4), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All)
        };
        _sigRmsNormHeads = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, rmsHeadsP));
        _psoRmsNormHeads = _device.CreatePipelineState(_sigRmsNormHeads, _device.CompileShader(TransformerGpuShaders.RmsNormHeads));

        var ropeP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 11), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigRoPE = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, ropeP));
        _psoRoPE = _device.CreatePipelineState(_sigRoPE, _device.CompileShader(TransformerGpuShaders.RoPE));

        var kvP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 4), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(3, 0), ShaderVisibility.All)
        };
        _sigKvStore = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, kvP));
        _psoKvStoreF16 = _device.CreatePipelineState(_sigKvStore, _device.CompileShader(TransformerGpuShaders.KvCacheStoreF16));
        _psoKvStoreQ4 = _device.CreatePipelineState(_sigKvStore, _device.CompileShader(TransformerGpuShaders.KvCacheStoreQ4_0));

        var attnP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 6), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(3, 0), ShaderVisibility.All)
        };
        _sigAttnGqa = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, attnP));
        _psoAttnGqaF16 = _device.CreatePipelineState(_sigAttnGqa, _device.CompileShader(TransformerGpuShaders.AttentionGqaF16));
        _psoAttnGqaQ4 = _device.CreatePipelineState(_sigAttnGqa, _device.CompileShader(TransformerGpuShaders.AttentionGqaQ4_0));

        var swiP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 1), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All)
        };
        _sigSwiGLU = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, swiP));
        _psoSwiGLU = _device.CreatePipelineState(_sigSwiGLU, _device.CompileShader(TransformerGpuShaders.SwiGLU));

        var vecP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 1), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigVecAdd = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, vecP));
        _psoVecAdd = _device.CreatePipelineState(_sigVecAdd, _device.CompileShader(TransformerGpuShaders.VecAdd));

        _sigArgMax = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, vecP));
        _psoArgMax = _device.CreatePipelineState(_sigArgMax, _device.CompileShader(TransformerGpuShaders.ArgMax));

        var fusedNormRopeP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 15), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigRmsNormHeadsRoPE = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, fusedNormRopeP));
        _psoRmsNormHeadsRoPE = _device.CreatePipelineState(_sigRmsNormHeadsRoPE, _device.CompileShader(TransformerGpuShaders.RmsNormHeadsRoPE));

        var rmsBatchP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 6), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigRmsNormBatch = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, rmsBatchP));
        _psoRmsNormBatch = _device.CreatePipelineState(_sigRmsNormBatch, _device.CompileShader(TransformerGpuShaders.RmsNormBatch));

        var rmsHeadsBatchP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 5), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All)
        };
        _sigRmsNormHeadsBatch = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, rmsHeadsBatchP));
        _psoRmsNormHeadsBatch = _device.CreatePipelineState(_sigRmsNormHeadsBatch, _device.CompileShader(TransformerGpuShaders.RmsNormHeadsBatch));

        var ropeBatchP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 12), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigRoPEBatch = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, ropeBatchP));
        _psoRoPEBatch = _device.CreatePipelineState(_sigRoPEBatch, _device.CompileShader(TransformerGpuShaders.RoPEBatch));

        var kvBatchP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 5), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(3, 0), ShaderVisibility.All)
        };
        _sigKvStoreBatch = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, kvBatchP));
        _psoKvStoreF16Batch = _device.CreatePipelineState(_sigKvStoreBatch, _device.CompileShader(TransformerGpuShaders.KvCacheStoreF16Batch));
        _psoKvStoreQ4Batch = _device.CreatePipelineState(_sigKvStoreBatch, _device.CompileShader(TransformerGpuShaders.KvCacheStoreQ4_0Batch));

        var attnBatchP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 7), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(3, 0), ShaderVisibility.All)
        };
        _sigAttnGqaBatch = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, attnBatchP));
        _psoAttnGqaF16Batch = _device.CreatePipelineState(_sigAttnGqaBatch, _device.CompileShader(TransformerGpuShaders.AttentionGqaF16Batch));
        _psoAttnGqaQ4Batch = _device.CreatePipelineState(_sigAttnGqaBatch, _device.CompileShader(TransformerGpuShaders.AttentionGqaQ4_0Batch));

        var swiBatchP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 2), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(2, 0), ShaderVisibility.All)
        };
        _sigSwiGLUBatch = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, swiBatchP));
        _psoSwiGLUBatch = _device.CreatePipelineState(_sigSwiGLUBatch, _device.CompileShader(TransformerGpuShaders.SwiGLUBatch));

        var vecBatchP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 2), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(1, 0), ShaderVisibility.All)
        };
        _sigVecAddBatch = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, vecBatchP));
        _psoVecAddBatch = _device.CreatePipelineState(_sigVecAddBatch, _device.CompileShader(TransformerGpuShaders.VecAddBatch));
    }

    private void EnsureEncoderPipelines()
    {
        if (_psoTiledGemm != null) return;

        var gemmP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 6), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(1, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All)
        };
        _sigTiledGemm = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, gemmP));
        _psoTiledGemm = _device.CreatePipelineState(_sigTiledGemm, _device.CompileShader(EncoderGpuShaders.TiledGemm));

        var colP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 2), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All)
        };
        _sigColScale = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, colP));
        _psoColScale = _device.CreatePipelineState(_sigColScale, _device.CompileShader(EncoderGpuShaders.ColScaleF32));

        var unpackUP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 6), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All)
        };
        _sigUnpackU = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, unpackUP));
        _psoUnpackU = _device.CreatePipelineState(_sigUnpackU, _device.CompileShader(EncoderGpuShaders.UnpackLtb2U));

        var unpackVP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 5), ShaderVisibility.All),
            new(RootParameterType.ShaderResourceView, new RootDescriptor(0, 0), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All)
        };
        _sigUnpackV = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, unpackVP));
        _psoUnpackV = _device.CreatePipelineState(_sigUnpackV, _device.CompileShader(EncoderGpuShaders.UnpackLtb2V));

        var nsP = new RootParameter[]
        {
            new(new RootConstants(0, 0, 1), ShaderVisibility.All),
            new(RootParameterType.UnorderedAccessView, new RootDescriptor(0, 0), ShaderVisibility.All)
        };
        _sigNewtonSchulzPrep = _device.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, nsP));
        _psoNewtonSchulzPrep = _device.CreatePipelineState(_sigNewtonSchulzPrep, _device.CompileShader(EncoderGpuShaders.NewtonSchulzPrep));
    }

    private static (PackedPathOffsets Primary, PackedPathOffsets? Residual, PackedSalientOffsets? Salient) WriteHybridMatrixPayload(
        MemoryStream ms,
        LittleBit2Tensor tensor,
        GltbSalientBlock? salient)
    {
        var pri = WritePathPayload(ms, tensor.Primary);
        PackedPathOffsets? res = tensor.Residual is { } rPath ? WritePathPayload(ms, rPath) : null;
        PackedSalientOffsets? sal = salient != null ? WriteSalientPayload(ms, tensor.Rows, tensor.Cols, salient) : null;
        return (pri, res, sal);
    }

    private static int EstimateSalientBytes(int rows, GltbSalientBlock? salient)
    {
        if (salient == null) return 0;
        int colBytes = checked(salient.SalientCount * 4 + 32);
        int weightPad = salient.WeightKind == GltbTensorKind.F16 && (salient.SalientCount & 7) != 0
            ? checked(rows * (8 - (salient.SalientCount & 7)) * 2)
            : 0;
        return checked(colBytes + salient.WeightBytes.Length + weightPad + 32);
    }

    private static PackedSalientOffsets WriteSalientPayload(MemoryStream ms, int rows, int cols, GltbSalientBlock salient)
    {
        uint colIndicesOff = WriteAlignedBytes(ms, MemoryMarshal.AsBytes(salient.ColIndices.AsSpan()));
        int k = salient.SalientCount;
        uint salRowStrideU32;
        uint blocksPerRow;
        uint weightsOff;

        if (salient.WeightKind == GltbTensorKind.F16)
        {
            int paddedHalfsPerRow = (k + 7) & ~7;
            salRowStrideU32 = (uint)(paddedHalfsPerRow / 2);
            blocksPerRow = 0u;
            if (paddedHalfsPerRow == k)
            {
                weightsOff = WriteAlignedBytes(ms, salient.WeightBytes);
            }
            else
            {
                Align16(ms);
                weightsOff = checked((uint)ms.Position);
                int srcRowBytes = k * 2;
                int padBytes = (paddedHalfsPerRow - k) * 2;
                Span<byte> zeroPad = stackalloc byte[16];
                zeroPad.Clear();
                ReadOnlySpan<byte> raw = salient.WeightBytes;
                for (int r = 0; r < rows; r++)
                {
                    ms.Write(raw.Slice(r * srcRowBytes, srcRowBytes));
                    ms.Write(zeroPad.Slice(0, padBytes));
                }
                Align16(ms);
            }
        }
        else if (salient.WeightKind == GltbTensorKind.Q8_0Aligned)
        {
            salRowStrideU32 = 0u;
            blocksPerRow = (uint)GpuQuantBlocks.GetBlocksPerRow(k);
            weightsOff = WriteAlignedBytes(ms, salient.WeightBytes);
        }
        else
        {
            throw new NotSupportedException($"Unsupported salient weight kind: {salient.WeightKind}.");
        }

        return new PackedSalientOffsets(
            rows,
            cols,
            k,
            salient.WeightKind,
            salRowStrideU32,
            blocksPerRow,
            colIndicesOff,
            weightsOff);
    }

    private static int EstimateOddStridePadBytes(LittleBit2Path path)
    {
        int pad = 0;
        if ((path.UStrideWords & 1) != 0) pad += checked(path.Rows * 8);
        if ((path.VStrideWords & 1) != 0) pad += checked(path.Rank * 8);
        return pad;
    }

    private static PackedPathOffsets WritePathPayload(MemoryStream ms, LittleBit2Path path)
    {
        uint rawU = checked((uint)(path.UStrideWords * 2));
        uint rawV = checked((uint)(path.VStrideWords * 2));
        uint uStrideU32 = (rawU + 3u) & ~3u;
        uint vStrideU32 = (rawV + 3u) & ~3u;

        uint uOff = WritePaddedBitMatrix(ms, path.UBits, path.Rows, path.UStrideWords);
        uint vOff = WritePaddedBitMatrix(ms, path.VBits, path.Rank, path.VStrideWords);
        uint hOff = WriteAlignedBytes(ms, MemoryMarshal.AsBytes(path.RowScales.AsSpan()));
        uint gOff = WriteAlignedBytes(ms, MemoryMarshal.AsBytes(path.ColScales.AsSpan()));
        uint lOff = WriteAlignedBytes(ms, MemoryMarshal.AsBytes(path.LatentScales.AsSpan()));

        return new PackedPathOffsets(
            path.Rows,
            path.Cols,
            path.Rank,
            uStrideU32,
            vStrideU32,
            uOff,
            vOff,
            hOff,
            gOff,
            lOff);
    }

    private static uint WritePaddedBitMatrix(MemoryStream ms, ulong[] bits, int rowCount, int rawStrideWords)
    {
        if ((rawStrideWords & 1) == 0)
            return WriteAlignedBytes(ms, MemoryMarshal.AsBytes(bits.AsSpan()));

        Align16(ms);
        uint offset = checked((uint)ms.Position);
        ReadOnlySpan<byte> rawBytes = MemoryMarshal.AsBytes(bits.AsSpan());
        int rowBytes = rawStrideWords * sizeof(ulong);
        Span<byte> zero8 = stackalloc byte[8];
        zero8.Clear();
        for (int r = 0; r < rowCount; r++)
        {
            ms.Write(rawBytes.Slice(r * rowBytes, rowBytes));
            ms.Write(zero8);
        }
        Align16(ms);
        return offset;
    }

    private static uint WriteAlignedFloats(MemoryStream ms, ReadOnlySpan<float> values) =>
        WriteAlignedBytes(ms, MemoryMarshal.AsBytes(values));

    private static uint WriteAlignedBytes(MemoryStream ms, ReadOnlySpan<byte> bytes)
    {
        Align16(ms);
        uint offset = checked((uint)ms.Position);
        ms.Write(bytes);
        Align16(ms);
        return offset;
    }

    private static void Align16(MemoryStream ms)
    {
        long rem = ms.Position & 15L;
        if (rem != 0L)
        {
            Span<byte> zeros = stackalloc byte[16];
            zeros.Clear();
            ms.Write(zeros.Slice(0, (int)(16L - rem)));
        }
    }

    private static void ValidateAttentionGqaArgs(int nHeadsQ, int nHeadsKv, int headDim)
    {
        if (nHeadsQ <= 0)
            throw new ArgumentOutOfRangeException(nameof(nHeadsQ), nHeadsQ, "Number of query heads must be positive.");
        if (nHeadsKv <= 0)
            throw new ArgumentOutOfRangeException(nameof(nHeadsKv), nHeadsKv, "Number of KV heads must be positive.");
        if (nHeadsQ < nHeadsKv || (nHeadsQ % nHeadsKv) != 0)
            throw new InvalidDataException($"Invalid GQA head ratio: nHeadsQ ({nHeadsQ}) must be a positive multiple of nHeadsKv ({nHeadsKv}).");
        if (headDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(headDim), headDim, "Head dimension must be positive.");
        if (headDim > 512)
            throw new NotSupportedException($"GPU AttentionGqa shaders support headDim <= 512, got {headDim}.");
    }

    private static D3D12BufferHandle Unwrap(IGpuTensorBuffer buffer) =>
        buffer as D3D12BufferHandle ?? throw new ArgumentException("Buffer was not created by D3D12LittleBitBackend.", nameof(buffer));

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        _psoLtb2Stage1?.Dispose(); _sigLtb2Stage1?.Dispose();
        _psoLtb2Stage2?.Dispose(); _sigLtb2Stage2?.Dispose();
        _psoLtb2Stage1Fused?.Dispose(); _sigLtb2Stage1Fused?.Dispose();
        _psoLtb2Stage2Fused?.Dispose(); _sigLtb2Stage2Fused?.Dispose();
        _psoLtb2Stage1Gemm?.Dispose(); _sigLtb2Stage1Gemm?.Dispose();
        _psoLtb2Stage2Gemm?.Dispose(); _sigLtb2Stage2Gemm?.Dispose();
        _psoSalientF16Gemv?.Dispose(); _psoSalientQ8Gemv?.Dispose(); _sigSalientGemv?.Dispose();
        _psoSalientF16Gemm?.Dispose(); _psoSalientQ8Gemm?.Dispose(); _sigSalientGemm?.Dispose();
        _psoQ8Gemv?.Dispose(); _psoQ4Gemv?.Dispose(); _sigDenseGemv?.Dispose();
        _psoEmbedQ8?.Dispose(); _psoEmbedQ4?.Dispose(); _sigEmbed?.Dispose();
        _psoEmbedQ8Batch?.Dispose(); _psoEmbedQ4Batch?.Dispose(); _sigEmbedBatch?.Dispose();
        _psoRmsNorm?.Dispose(); _sigRmsNorm?.Dispose();
        _psoRmsNormHeads?.Dispose(); _sigRmsNormHeads?.Dispose();
        _psoRoPE?.Dispose(); _sigRoPE?.Dispose();
        _psoRmsNormHeadsRoPE?.Dispose(); _sigRmsNormHeadsRoPE?.Dispose();
        _psoKvStoreF16?.Dispose(); _psoKvStoreQ4?.Dispose(); _sigKvStore?.Dispose();
        _psoAttnGqaF16?.Dispose(); _psoAttnGqaQ4?.Dispose(); _sigAttnGqa?.Dispose();
        _psoSwiGLU?.Dispose(); _sigSwiGLU?.Dispose();
        _psoVecAdd?.Dispose(); _sigVecAdd?.Dispose();
        _psoArgMax?.Dispose(); _sigArgMax?.Dispose();
        _psoRmsNormBatch?.Dispose(); _sigRmsNormBatch?.Dispose();
        _psoRmsNormHeadsBatch?.Dispose(); _sigRmsNormHeadsBatch?.Dispose();
        _psoRoPEBatch?.Dispose(); _sigRoPEBatch?.Dispose();
        _psoKvStoreF16Batch?.Dispose(); _psoKvStoreQ4Batch?.Dispose(); _sigKvStoreBatch?.Dispose();
        _psoAttnGqaF16Batch?.Dispose(); _psoAttnGqaQ4Batch?.Dispose(); _sigAttnGqaBatch?.Dispose();
        _psoSwiGLUBatch?.Dispose(); _sigSwiGLUBatch?.Dispose();
        _psoVecAddBatch?.Dispose(); _sigVecAddBatch?.Dispose();
        _psoTiledGemm?.Dispose(); _sigTiledGemm?.Dispose();
        _psoColScale?.Dispose(); _sigColScale?.Dispose();
        _psoUnpackU?.Dispose(); _sigUnpackU?.Dispose();
        _psoUnpackV?.Dispose(); _sigUnpackV?.Dispose();
        _psoNewtonSchulzPrep?.Dispose(); _sigNewtonSchulzPrep?.Dispose();

        _qatEncoderBackend?.Dispose();
        _qatEncoderBackend = null;

        if (_ownsDevice)
            _device.Dispose();
    }
}
