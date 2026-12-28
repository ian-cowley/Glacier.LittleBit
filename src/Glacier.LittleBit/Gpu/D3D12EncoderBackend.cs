namespace Glacier.LittleBit.Gpu;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using Glacier.LittleBit.Encoder;
using SharpGen.Runtime;
using Vortice.Direct3D12;

/// <summary>
/// High-throughput Direct3D 12 compute backend for the LittleBit-2 encoder (F5 &amp; F6).
/// Wraps <see cref="D3D12ComputeDevice"/> directly via <see cref="D3D12LittleBitBackend.ComputeDevice"/>,
/// caches root signatures/PSOs per device, pools scratch buffers, and executes multi-stage
/// QR/SVD/Joint-ITQ/Dual-SVID/ADMM/Frobenius-error pipelines strictly in VRAM using <c>cs_5_0</c>.
/// </summary>
internal sealed unsafe class D3D12EncoderBackend : IDisposable
{
    private const ulong LargeBufferThresholdBytes = 32UL * 1024 * 1024;
    private const ulong MaxRetainedPoolBytes = 1024UL * 1024 * 1024;
    private const uint MaxGrid1DGroups = 16384u;
    private const uint MaxPolarErrGroups = 256u;

    private static readonly ConditionalWeakTable<D3D12ComputeDevice, EncoderPipelines> PipelineCache = new();

    private readonly D3D12ComputeDevice _device;
    private readonly EncoderPipelines _pipes;
    private readonly List<EncoderBuffer> _freeBuffers = new();
    private readonly HashSet<EncoderBuffer> _touchedInBatch = new();
    private readonly EncoderBuffer _dummyBuf;
    private bool _batchOpen;
    private bool _disposed;

    public D3D12ComputeDevice ComputeDevice => _device;

    public D3D12EncoderBackend(D3D12ComputeDevice device)
    {
        _device = device ?? throw new ArgumentNullException(nameof(device));
        _pipes = PipelineCache.GetValue(device, static dev =>
        {
            var pipes = new EncoderPipelines(dev);
            dev.TrackDependentDisposable(pipes);
            return pipes;
        });
        _dummyBuf = new EncoderBuffer(_device.CreateDefaultBuffer(256UL), 256UL);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        for (int i = 0; i < _freeBuffers.Count; i++)
        {
            try
            {
                _freeBuffers[i].Dispose();
            }
            catch (Exception ex) when (ex is SharpGenException or COMException or ObjectDisposedException)
            {
                Debug.WriteLine($"D3D12EncoderBackend pooled buffer dispose ignored: {ex.Message}");
            }
        }
        _freeBuffers.Clear();

        try
        {
            _unitEllBuf?.Dispose();
        }
        catch (Exception ex) when (ex is SharpGenException or COMException or ObjectDisposedException)
        {
            Debug.WriteLine($"D3D12EncoderBackend unit-ell buffer dispose ignored: {ex.Message}");
        }
        _unitEllBuf = null;

        try
        {
            _dummyBuf.Dispose();
        }
        catch (Exception ex) when (ex is SharpGenException or COMException or ObjectDisposedException)
        {
            Debug.WriteLine($"D3D12EncoderBackend dummy buffer dispose ignored: {ex.Message}");
        }
    }

    /// <summary>
    /// Retains pooled buffers across matrices/layers up to 1 GiB total VRAM budget,
    /// evicting largest > 32 MiB buffers first when the retained pool exceeds 1 GiB.
    /// </summary>
    public void EndEncodeScope()
    {
        TrimPoolToMaxBytes(MaxRetainedPoolBytes);
    }

    public void TrimPoolToMaxBytes(ulong maxRetainedBytes)
    {
        if (_disposed) return;

        ulong totalBytes = 0;
        for (int i = 0; i < _freeBuffers.Count; i++)
            totalBytes += _freeBuffers[i].ByteLength;

        while (totalBytes > maxRetainedBytes)
        {
            int victimIdx = -1;
            ulong victimSize = 0;
            for (int i = 0; i < _freeBuffers.Count; i++)
            {
                ulong len = _freeBuffers[i].ByteLength;
                if (len > LargeBufferThresholdBytes && len > victimSize)
                {
                    victimSize = len;
                    victimIdx = i;
                }
            }

            if (victimIdx < 0)
                break;

            totalBytes -= victimSize;
            _freeBuffers[victimIdx].Dispose();
            _freeBuffers.RemoveAt(victimIdx);
        }
    }

    public void ReleaseAllPooledBuffers()
    {
        if (_disposed) return;
        for (int i = 0; i < _freeBuffers.Count; i++)
        {
            try
            {
                _freeBuffers[i].Dispose();
            }
            catch (Exception ex) when (ex is SharpGenException or COMException or ObjectDisposedException)
            {
                Debug.WriteLine($"ReleaseAllPooledBuffers dispose ignored: {ex.Message}");
            }
        }
        _freeBuffers.Clear();
    }

    public EncoderBuffer RentBuffer(ulong minBytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ulong aligned = Math.Max(256UL, (minBytes + 255UL) & ~255UL);
        int bestIdx = -1;
        ulong bestLen = ulong.MaxValue;
        ulong maxAcceptable = aligned * 2UL + 65536UL;

        for (int i = 0; i < _freeBuffers.Count; i++)
        {
            ulong len = _freeBuffers[i].ByteLength;
            if (len >= aligned && len <= maxAcceptable && len < bestLen)
            {
                bestLen = len;
                bestIdx = i;
            }
        }

        if (bestIdx >= 0)
        {
            var buf = _freeBuffers[bestIdx];
            _freeBuffers.RemoveAt(bestIdx);
            buf.CurrentState = ResourceStates.Common;
            buf.NeedsUavBarrier = false;
            return buf;
        }

        return new EncoderBuffer(_device.CreateDefaultBuffer(aligned), aligned);
    }

    public void ReturnBuffer(EncoderBuffer? buf)
    {
        if (buf == null) return;
        if (_disposed)
        {
            try
            {
                buf.Dispose();
            }
            catch (Exception ex) when (ex is SharpGenException or COMException or ObjectDisposedException)
            {
                Debug.WriteLine($"ReturnBuffer post-dispose cleanup ignored: {ex.Message}");
            }
            return;
        }
        buf.CurrentState = ResourceStates.Common;
        buf.NeedsUavBarrier = false;
        _freeBuffers.Add(buf);
    }

    public EncoderBuffer UploadFloats(ReadOnlySpan<float> data)
    {
        ulong bytes = Math.Max(256UL, (ulong)data.Length * sizeof(float));
        var buf = RentBuffer(bytes);
        if (!data.IsEmpty)
        {
            EnsureNoBatchOpen();
            _device.UploadToDefault(buf.Resource, MemoryMarshal.AsBytes(data));
        }
        return buf;
    }

    public void UploadFloatsInto(EncoderBuffer dst, ReadOnlySpan<float> data)
    {
        if (data.IsEmpty) return;
        EnsureNoBatchOpen();
        _device.UploadToDefault(dst.Resource, MemoryMarshal.AsBytes(data));
    }

    public void UploadUIntsInto(EncoderBuffer dst, ReadOnlySpan<uint> data)
    {
        if (data.IsEmpty) return;
        EnsureNoBatchOpen();
        _device.UploadToDefault(dst.Resource, MemoryMarshal.AsBytes(data));
    }

    public void DownloadFloats(EncoderBuffer src, Span<float> dst)
    {
        if (dst.IsEmpty) return;
        EnsureNoBatchOpen();
        _device.DownloadFromDefault(src.Resource, MemoryMarshal.AsBytes(dst));
    }

    public void DownloadUInts(EncoderBuffer src, Span<uint> dst)
    {
        if (dst.IsEmpty) return;
        EnsureNoBatchOpen();
        _device.DownloadFromDefault(src.Resource, MemoryMarshal.AsBytes(dst));
    }

    public uint DownloadSingleUInt32(EncoderBuffer src)
    {
        Span<uint> tmp = stackalloc uint[1];
        DownloadUInts(src, tmp);
        return tmp[0];
    }

    public float DownloadSingleFloat(EncoderBuffer src)
    {
        Span<float> tmp = stackalloc float[1];
        DownloadFloats(src, tmp);
        return tmp[0];
    }

    public void CopyBuffer(EncoderBuffer dst, EncoderBuffer src, ulong bytes)
    {
        if (bytes == 0) return;
        EnsureNoBatchOpen();
        _device.CopyDefaultToDefault(dst.Resource, 0, src.Resource, 0, bytes);
    }

    public void BeginBatch()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_batchOpen)
            throw new InvalidOperationException("D3D12EncoderBackend batch is already open.");
        _device.BeginCommands();
        _batchOpen = true;
        _touchedInBatch.Clear();
    }

    public void EndBatch(bool wait = true)
    {
        if (!_batchOpen)
            throw new InvalidOperationException("No active D3D12EncoderBackend batch.");
        try
        {
            _device.EndCommandsAndExecute();
            if (wait)
                _device.Synchronize();
        }
        catch
        {
            TryAbortDeviceCommands();
            throw;
        }
        finally
        {
            ResetBatchTracking();
        }
    }

    public void AbortBatch()
    {
        if (!_batchOpen)
            return;
        try
        {
            TryAbortDeviceCommands();
        }
        finally
        {
            ResetBatchTracking();
        }
    }

    private void TryAbortDeviceCommands()
    {
        try
        {
            _device.AbortCommands();
        }
        catch (Exception ex) when (ex is SharpGenException or COMException or ObjectDisposedException)
        {
            Debug.WriteLine($"TryAbortDeviceCommands AbortCommands ignored: {ex.Message}");
        }
        try
        {
            _device.Synchronize();
        }
        catch (Exception ex) when (ex is SharpGenException or COMException or ObjectDisposedException or TimeoutException)
        {
            Debug.WriteLine($"TryAbortDeviceCommands Synchronize ignored: {ex.Message}");
        }
    }

    private void ResetBatchTracking()
    {
        _batchOpen = false;
        foreach (var b in _touchedInBatch)
        {
            b.CurrentState = ResourceStates.Common;
            b.NeedsUavBarrier = false;
        }
        _touchedInBatch.Clear();
    }

    private void EnsureNoBatchOpen()
    {
        if (_batchOpen)
            throw new InvalidOperationException("Cannot call synchronous upload/download/copy while a D3D12EncoderBackend batch is open.");
    }

    private void UseSrv(EncoderBuffer buf)
    {
        _touchedInBatch.Add(buf);
        if (buf.CurrentState != ResourceStates.NonPixelShaderResource && buf.CurrentState != ResourceStates.Common)
        {
            _device.CommandList.ResourceBarrierTransition(buf.Resource, buf.CurrentState, ResourceStates.NonPixelShaderResource);
            buf.NeedsUavBarrier = false;
        }
        buf.CurrentState = ResourceStates.NonPixelShaderResource;
    }

    private void UseUav(EncoderBuffer buf, bool writes = true)
    {
        _touchedInBatch.Add(buf);
        if (buf.CurrentState != ResourceStates.UnorderedAccess && buf.CurrentState != ResourceStates.Common)
        {
            _device.CommandList.ResourceBarrierTransition(buf.Resource, buf.CurrentState, ResourceStates.UnorderedAccess);
            buf.NeedsUavBarrier = false;
        }
        else if (buf.NeedsUavBarrier)
        {
            _device.CommandList.ResourceBarrierUnorderedAccessView(buf.Resource);
            buf.NeedsUavBarrier = false;
        }
        buf.CurrentState = ResourceStates.UnorderedAccess;
        if (writes)
            buf.NeedsUavBarrier = true;
    }

    public void CopyInBatch(EncoderBuffer dst, ulong dstOff, EncoderBuffer src, ulong srcOff, ulong bytes)
    {
        if (bytes == 0) return;
        _touchedInBatch.Add(src);
        _touchedInBatch.Add(dst);
        if (src.CurrentState != ResourceStates.CopySource && src.CurrentState != ResourceStates.Common)
            _device.CommandList.ResourceBarrierTransition(src.Resource, src.CurrentState, ResourceStates.CopySource);
        if (dst.CurrentState != ResourceStates.CopyDest && dst.CurrentState != ResourceStates.Common)
            _device.CommandList.ResourceBarrierTransition(dst.Resource, dst.CurrentState, ResourceStates.CopyDest);
        _device.CommandList.CopyBufferRegion(dst.Resource, dstOff, src.Resource, srcOff, bytes);
        src.CurrentState = ResourceStates.CopySource;
        src.NeedsUavBarrier = false;
        dst.CurrentState = ResourceStates.CopyDest;
        dst.NeedsUavBarrier = false;
    }

    public void ZeroU32InBatch(EncoderBuffer buf, int dwordCount)
    {
        if (dwordCount <= 0) return;
        UseUav(buf);
        uint count = (uint)dwordCount;
        uint groups = Math.Min((count + 63u) / 64u, MaxGrid1DGroups);
        uint stride = groups * 64u;
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigZeroU32);
        cmd.SetPipelineState(_pipes.PsoZeroU32);
        uint* p = stackalloc uint[2];
        p[0] = count;
        p[1] = stride;
        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)p, 0);
        cmd.SetComputeRootUnorderedAccessView(1, buf.GpuAddress);
        cmd.Dispatch(groups, 1, 1);
    }

    public void ColScale(EncoderBuffer w, EncoderBuffer scales, int rows, int cols)
    {
        BeginBatch();
        ColScaleInBatch(w, scales, rows, cols);
        EndBatch(wait: true);
    }

    public void ColScaleInBatch(EncoderBuffer w, EncoderBuffer scales, int rows, int cols)
    {
        UseSrv(scales);
        UseUav(w);
        uint total = checked((uint)((long)rows * cols));
        uint groups = Math.Min((total + 255u) / 256u, MaxGrid1DGroups);
        uint stride = groups * 256u;
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigColScaleStrided);
        cmd.SetPipelineState(_pipes.PsoColScaleStrided);
        uint* p = stackalloc uint[3];
        p[0] = (uint)rows;
        p[1] = (uint)cols;
        p[2] = stride;
        cmd.SetComputeRoot32BitConstants(0, 3, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, scales.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(2, w.GpuAddress);
        cmd.Dispatch(groups, 1, 1);
    }

    public void GemmStridedInBatch(
        EncoderBuffer a,
        EncoderBuffer b,
        EncoderBuffer c,
        int m,
        int n,
        int k,
        int lda = -1,
        int ldb = -1,
        int ldc = -1,
        int offA = 0,
        int offB = 0,
        int offC = 0,
        bool transA = false,
        bool transB = false,
        int opMode = 0,
        float alpha = 1.0f)
    {
        if (m <= 0 || n <= 0 || k <= 0) return;

        int effLda = lda >= 0 ? lda : (transA ? m : k);
        int effLdb = ldb >= 0 ? ldb : (transB ? k : n);
        int effLdc = ldc >= 0 ? ldc : n;

        UseSrv(a);
        UseSrv(b);
        UseUav(c);

        bool use32 = m < 128 || n < 128 || (((m + 63) / 64) * ((n + 63) / 64) < 32);
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigGemmStrided);
        cmd.SetPipelineState(use32 ? _pipes.PsoGemmStrided32 : _pipes.PsoGemmStrided64);

        uint* p = stackalloc uint[13];
        p[0] = (uint)m;
        p[1] = (uint)n;
        p[2] = (uint)k;
        p[3] = (uint)effLda;
        p[4] = (uint)effLdb;
        p[5] = (uint)effLdc;
        p[6] = (uint)offA;
        p[7] = (uint)offB;
        p[8] = (uint)offC;
        p[9] = transA ? 1u : 0u;
        p[10] = transB ? 1u : 0u;
        p[11] = (uint)opMode;
        p[12] = BitConverter.SingleToUInt32Bits(alpha);
        cmd.SetComputeRoot32BitConstants(0, 13, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, a.GpuAddress);
        cmd.SetComputeRootShaderResourceView(2, b.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(3, c.GpuAddress);

        if (use32)
            cmd.Dispatch((uint)((n + 31) / 32), (uint)((m + 31) / 32), 1);
        else
            cmd.Dispatch((uint)((n + 63) / 64), (uint)((m + 63) / 64), 1);
    }

    public double SumSquaresF32(EncoderBuffer buf, int totalElements)
    {
        if (totalElements <= 0) return 0.0;
        uint total = (uint)totalElements;
        uint totalWork = (total & 3u) == 0u ? (total >> 2) : total;
        uint groups = Math.Max(1u, Math.Min((totalWork + 255u) / 256u, 4096u));
        uint stride = groups * 256u;

        var dPartials = RentBuffer((ulong)groups * sizeof(float));
        float[] partialsHost = new float[groups];
        try
        {
            BeginBatch();
            UseSrv(buf);
            UseUav(dPartials);
            var cmd = _device.CommandList;
            cmd.SetComputeRootSignature(_pipes.SigSumSquares);
            cmd.SetPipelineState(_pipes.PsoSumSquares);
            uint* p = stackalloc uint[2];
            p[0] = total;
            p[1] = stride;
            cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)p, 0);
            cmd.SetComputeRootShaderResourceView(1, buf.GpuAddress);
            cmd.SetComputeRootUnorderedAccessView(2, dPartials.GpuAddress);
            cmd.Dispatch(groups, 1, 1);
            EndBatch(wait: true);

            DownloadFloats(dPartials, partialsHost);
            double sum = 0.0;
            for (int i = 0; i < partialsHost.Length; i++)
                sum += partialsHost[i];
            return sum;
        }
        finally
        {
            ReturnBuffer(dPartials);
        }
    }

    /// <summary>
    /// Orthonormalizes columns of row-major <paramref name="dA"/> (<c>m x k</c>, <c>m &gt;= k</c>) in-place on GPU
    /// via Blocked 32x32 CholeskyQR2, with automatic Shifted CholeskyQR3 and GPU MGS2 fallback for
    /// ill-conditioned or rank-deficient matrices. Optionally outputs upper-triangular <paramref name="dROut"/> (<c>k x k</c>).
    /// </summary>
    public void QrOrthonormalize(EncoderBuffer dA, int m, int k, EncoderBuffer? dROut = null)
    {
        if (m < k)
            throw new ArgumentException($"QR requires m ({m}) >= k ({k}).");

        ulong mkBytes = (ulong)m * (ulong)k * sizeof(float);
        ulong kkBytes = (ulong)k * (ulong)k * sizeof(float);

        var dG = RentBuffer(kkBytes);
        var dR1 = RentBuffer(kkBytes);
        var dR1Inv = RentBuffer(kkBytes);
        var dR2 = RentBuffer(kkBytes);
        var dR2Inv = RentBuffer(kkBytes);
        var dQ1 = RentBuffer(mkBytes);
        var dQ2 = RentBuffer(mkBytes);
        var dTmp = RentBuffer(kkBytes);
        var dTmp2 = RentBuffer(kkBytes);
        var dMaxDiag = RentBuffer(256UL);
        var dStatus = RentBuffer(256UL);

        try
        {
            // Pass 1: Cholesky on A^T * A
            BeginBatch();
            GemmStridedInBatch(dA, dA, dG, k, k, m, transA: true);
            FactorAndInvertCholeskyInBatch(dG, dR1, dR1Inv, dTmp, dTmp2, dMaxDiag, dStatus, k);
            EndBatch(wait: true);

            if (DownloadSingleUInt32(dStatus) == 0u)
            {
                // Pass 2: Q1 = A * R1^{-1}, Cholesky on Q1^T * Q1, Q2 = Q1 * R2^{-1}
                BeginBatch();
                GemmStridedInBatch(dA, dR1Inv, dQ1, m, k, k);
                GemmStridedInBatch(dQ1, dQ1, dG, k, k, m, transA: true);
                FactorAndInvertCholeskyInBatch(dG, dR2, dR2Inv, dTmp, dTmp2, dMaxDiag, dStatus, k);
                EndBatch(wait: true);

                if (DownloadSingleUInt32(dStatus) == 0u)
                {
                    BeginBatch();
                    GemmStridedInBatch(dQ1, dR2Inv, dQ2, m, k, k);
                    CopyInBatch(dA, 0, dQ2, 0, mkBytes);
                    if (dROut != null)
                        GemmStridedInBatch(dR2, dR1, dROut, k, k, k);
                    EndBatch(wait: true);
                    return;
                }
            }

            // Fallback 1: Shifted CholeskyQR3
            BeginBatch();
            GemmStridedInBatch(dA, dA, dG, k, k, m, transA: true);
            DispatchMaxDiagInBatch(dG, dMaxDiag, k);
            EndBatch(wait: true);

            float maxDiag = DownloadSingleFloat(dMaxDiag);
            if (float.IsFinite(maxDiag) && maxDiag > 1e-24f)
            {
                float shift = MathF.Max(1e-5f * maxDiag, 1e-12f);
                BeginBatch();
                ApplyShiftDiagonalInBatch(dG, k, shift);
                FactorAndInvertCholeskyInBatch(dG, dR1, dR1Inv, dTmp, dTmp2, dMaxDiag, dStatus, k);
                EndBatch(wait: true);

                if (DownloadSingleUInt32(dStatus) == 0u)
                {
                    BeginBatch();
                    GemmStridedInBatch(dA, dR1Inv, dQ1, m, k, k);
                    GemmStridedInBatch(dQ1, dQ1, dG, k, k, m, transA: true);
                    FactorAndInvertCholeskyInBatch(dG, dR2, dR2Inv, dTmp, dTmp2, dMaxDiag, dStatus, k);
                    EndBatch(wait: true);

                    if (DownloadSingleUInt32(dStatus) == 0u)
                    {
                        BeginBatch();
                        GemmStridedInBatch(dQ1, dR2Inv, dQ2, m, k, k);
                        GemmStridedInBatch(dQ2, dQ2, dG, k, k, m, transA: true);
                        FactorAndInvertCholeskyInBatch(dG, dR1, dR1Inv, dTmp, dTmp2, dMaxDiag, dStatus, k);
                        EndBatch(wait: true);

                        if (DownloadSingleUInt32(dStatus) == 0u)
                        {
                            BeginBatch();
                            GemmStridedInBatch(dQ2, dR1Inv, dQ1, m, k, k);
                            if (dROut != null)
                            {
                                GemmStridedInBatch(dQ1, dA, dROut, k, k, m, transA: true);
                                ZeroLowerTriangleInBatch(dROut, k);
                            }
                            CopyInBatch(dA, 0, dQ1, 0, mkBytes);
                            EndBatch(wait: true);
                            return;
                        }
                    }
                }
            }

            // Fallback 2: GPU Twice-Iterated Modified Gram-Schmidt (MGS2) with canonical unit replacement
            Mgs2FallbackGpu(dA, dROut, dStatus, m, k);
        }
        finally
        {
            ReturnBuffer(dG);
            ReturnBuffer(dR1);
            ReturnBuffer(dR1Inv);
            ReturnBuffer(dR2);
            ReturnBuffer(dR2Inv);
            ReturnBuffer(dQ1);
            ReturnBuffer(dQ2);
            ReturnBuffer(dTmp);
            ReturnBuffer(dTmp2);
            ReturnBuffer(dMaxDiag);
            ReturnBuffer(dStatus);
        }
    }

    private void FactorAndInvertCholeskyInBatch(
        EncoderBuffer dG,
        EncoderBuffer dR,
        EncoderBuffer dRInv,
        EncoderBuffer dTmp,
        EncoderBuffer dTmp2,
        EncoderBuffer dMaxDiag,
        EncoderBuffer dStatus,
        int k,
        bool zeroStatus = true)
    {
        if (zeroStatus)
            ZeroU32InBatch(dStatus, 1);
        ZeroU32InBatch(dR, k * k);
        ZeroU32InBatch(dRInv, k * k);
        DispatchMaxDiagInBatch(dG, dMaxDiag, k);

        for (int j0 = 0; j0 < k; j0 += 32)
        {
            int b = Math.Min(32, k - j0);
            DispatchCholeskyDiagBlock32InBatch(dMaxDiag, dG, dR, dRInv, dStatus, k, j0);

            int rem = k - (j0 + b);
            if (rem > 0)
            {
                GemmStridedInBatch(
                    dRInv, dG, dR,
                    m: b, n: rem, k: b,
                    lda: k, ldb: k, ldc: k,
                    offA: j0 * k + j0,
                    offB: j0 * k + (j0 + b),
                    offC: j0 * k + (j0 + b),
                    transA: true, transB: false, opMode: 0);

                GemmStridedInBatch(
                    dR, dR, dG,
                    m: rem, n: rem, k: b,
                    lda: k, ldb: k, ldc: k,
                    offA: j0 * k + (j0 + b),
                    offB: j0 * k + (j0 + b),
                    offC: (j0 + b) * k + (j0 + b),
                    transA: true, transB: false, opMode: 1);
            }
        }

        for (int j0 = 32; j0 < k; j0 += 32)
        {
            int b = Math.Min(32, k - j0);
            GemmStridedInBatch(
                dR, dRInv, dTmp,
                m: j0, n: b, k: b,
                lda: k, ldb: k, ldc: b,
                offA: j0,
                offB: j0 * k + j0,
                offC: 0,
                transA: false, transB: false, opMode: 0, alpha: 1.0f);

            GemmStridedInBatch(
                dRInv, dTmp, dTmp2,
                m: j0, n: b, k: j0,
                lda: k, ldb: b, ldc: b,
                offA: 0,
                offB: 0,
                offC: 0,
                transA: false, transB: false, opMode: 0, alpha: -1.0f);

            CopySubmatrixInBatch(dTmp2, dRInv, j0, b, srcLd: b, dstLd: k, srcOff: 0, dstOff: j0);
        }
    }

    private void Mgs2FallbackGpu(EncoderBuffer dA, EncoderBuffer? dROut, EncoderBuffer dStatus, int m, int k)
    {
        var dDots = RentBuffer((ulong)Math.Max(1, k) * sizeof(float));
        var rTarget = dROut ?? _dummyBuf;
        bool writeR = dROut != null;

        try
        {
            if (writeR)
            {
                BeginBatch();
                ZeroU32InBatch(dROut!, k * k);
                EndBatch(wait: true);
            }

            for (int j = 0; j < k; j++)
            {
                BeginBatch();
                if (j > 0)
                {
                    for (int pass = 0; pass < 2; pass++)
                    {
                        DispatchMgs2DotsInBatch(dA, dDots, m, k, j);
                        DispatchMgs2AxpyInBatch(dDots, dA, rTarget, m, k, j, writeR);
                    }
                }
                ZeroU32InBatch(dStatus, 1);
                DispatchMgs2NormAndScaleInBatch(dA, rTarget, dStatus, m, k, j, writeR);
                EndBatch(wait: true);

                if (DownloadSingleUInt32(dStatus) != 0u)
                {
                    for (int iterS = 0; iterS < m; iterS++)
                    {
                        int s = (j + iterS) % m;
                        BeginBatch();
                        DispatchMgs2InjectCanonicalInBatch(dA, m, k, j, s);
                        if (j > 0)
                        {
                            for (int pass = 0; pass < 2; pass++)
                            {
                                DispatchMgs2DotsInBatch(dA, dDots, m, k, j);
                                DispatchMgs2AxpyInBatch(dDots, dA, _dummyBuf, m, k, j, accumR: false);
                            }
                        }
                        ZeroU32InBatch(dStatus, 1);
                        DispatchMgs2NormAndScaleInBatch(dA, _dummyBuf, dStatus, m, k, j, writeR: false);
                        EndBatch(wait: true);

                        if (DownloadSingleUInt32(dStatus) == 0u)
                            break;
                    }
                }
            }
        }
        finally
        {
            ReturnBuffer(dDots);
        }
    }

    private void DispatchMaxDiagInBatch(EncoderBuffer dG, EncoderBuffer dMaxDiag, int k)
    {
        UseSrv(dG);
        UseUav(dMaxDiag);
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigMaxDiag);
        cmd.SetPipelineState(_pipes.PsoMaxDiag);
        uint* p = stackalloc uint[2];
        p[0] = (uint)k;
        p[1] = (uint)k;
        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, dG.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(2, dMaxDiag.GpuAddress);
        cmd.Dispatch(1, 1, 1);
    }

    private void ApplyShiftDiagonalInBatch(EncoderBuffer dG, int k, float shift)
    {
        UseUav(dG);
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigApplyShift);
        cmd.SetPipelineState(_pipes.PsoApplyShift);
        uint* p = stackalloc uint[3];
        p[0] = (uint)k;
        p[1] = (uint)k;
        p[2] = BitConverter.SingleToUInt32Bits(shift);
        cmd.SetComputeRoot32BitConstants(0, 3, (IntPtr)p, 0);
        cmd.SetComputeRootUnorderedAccessView(1, dG.GpuAddress);
        cmd.Dispatch((uint)((k + 255) / 256), 1, 1);
    }

    private void ZeroLowerTriangleInBatch(EncoderBuffer dR, int k)
    {
        UseUav(dR);
        uint total = (uint)(k * k);
        uint groups = Math.Min((total + 255u) / 256u, MaxGrid1DGroups);
        uint stride = groups * 256u;
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigZeroLowerTri);
        cmd.SetPipelineState(_pipes.PsoZeroLowerTri);
        uint* p = stackalloc uint[3];
        p[0] = (uint)k;
        p[1] = (uint)k;
        p[2] = stride;
        cmd.SetComputeRoot32BitConstants(0, 3, (IntPtr)p, 0);
        cmd.SetComputeRootUnorderedAccessView(1, dR.GpuAddress);
        cmd.Dispatch(groups, 1, 1);
    }

    private void CopySubmatrixInBatch(
        EncoderBuffer src,
        EncoderBuffer dst,
        int rows,
        int cols,
        int srcLd,
        int dstLd,
        int srcOff,
        int dstOff)
    {
        UseSrv(src);
        UseUav(dst);
        uint total = (uint)(rows * cols);
        uint groups = Math.Min((total + 255u) / 256u, MaxGrid1DGroups);
        uint stride = groups * 256u;
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigCopySubmatrix);
        cmd.SetPipelineState(_pipes.PsoCopySubmatrix);
        uint* p = stackalloc uint[7];
        p[0] = (uint)rows;
        p[1] = (uint)cols;
        p[2] = (uint)srcLd;
        p[3] = (uint)dstLd;
        p[4] = (uint)srcOff;
        p[5] = (uint)dstOff;
        p[6] = stride;
        cmd.SetComputeRoot32BitConstants(0, 7, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, src.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(2, dst.GpuAddress);
        cmd.Dispatch(groups, 1, 1);
    }

    private void DispatchCholeskyDiagBlock32InBatch(
        EncoderBuffer dMaxDiag,
        EncoderBuffer dG,
        EncoderBuffer dR,
        EncoderBuffer dRInv,
        EncoderBuffer dStatus,
        int k,
        int j0)
    {
        UseSrv(dMaxDiag);
        UseSrv(dG);
        UseUav(dR);
        UseUav(dRInv);
        UseUav(dStatus);
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigCholeskyBlock);
        cmd.SetPipelineState(_pipes.PsoCholeskyBlock);
        uint* p = stackalloc uint[5];
        p[0] = (uint)k;
        p[1] = (uint)j0;
        p[2] = (uint)k;
        p[3] = (uint)k;
        p[4] = (uint)k;
        cmd.SetComputeRoot32BitConstants(0, 5, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, dMaxDiag.GpuAddress);
        cmd.SetComputeRootShaderResourceView(2, dG.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(3, dR.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(4, dRInv.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(5, dStatus.GpuAddress);
        cmd.Dispatch(1, 1, 1);
    }

    private void DispatchMgs2DotsInBatch(EncoderBuffer dA, EncoderBuffer dDots, int m, int k, int j)
    {
        UseSrv(dA);
        UseUav(dDots);
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigMgs2Dots);
        cmd.SetPipelineState(_pipes.PsoMgs2Dots);
        uint* p = stackalloc uint[3];
        p[0] = (uint)m;
        p[1] = (uint)k;
        p[2] = (uint)j;
        cmd.SetComputeRoot32BitConstants(0, 3, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, dA.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(2, dDots.GpuAddress);
        cmd.Dispatch((uint)j, 1, 1);
    }

    private void DispatchMgs2AxpyInBatch(EncoderBuffer dDots, EncoderBuffer dA, EncoderBuffer dR, int m, int k, int j, bool accumR)
    {
        UseSrv(dDots);
        UseUav(dA);
        UseUav(dR, writes: accumR);
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigMgs2Axpy);
        cmd.SetPipelineState(_pipes.PsoMgs2Axpy);
        uint* p = stackalloc uint[4];
        p[0] = (uint)m;
        p[1] = (uint)k;
        p[2] = (uint)j;
        p[3] = accumR ? 1u : 0u;
        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, dDots.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(2, dA.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(3, dR.GpuAddress);
        cmd.Dispatch((uint)((m + 255) / 256), 1, 1);
    }

    private void DispatchMgs2NormAndScaleInBatch(EncoderBuffer dA, EncoderBuffer dR, EncoderBuffer dStatus, int m, int k, int j, bool writeR)
    {
        UseUav(dA);
        UseUav(dR, writes: writeR);
        UseUav(dStatus);
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigMgs2Norm);
        cmd.SetPipelineState(_pipes.PsoMgs2Norm);
        uint* p = stackalloc uint[4];
        p[0] = (uint)m;
        p[1] = (uint)k;
        p[2] = (uint)j;
        p[3] = writeR ? 1u : 0u;
        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)p, 0);
        cmd.SetComputeRootUnorderedAccessView(1, dA.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(2, dR.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(3, dStatus.GpuAddress);
        cmd.Dispatch(1, 1, 1);
    }

    private void DispatchMgs2InjectCanonicalInBatch(EncoderBuffer dA, int m, int k, int j, int unitIdx)
    {
        UseUav(dA);
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigMgs2Inject);
        cmd.SetPipelineState(_pipes.PsoMgs2Inject);
        uint* p = stackalloc uint[4];
        p[0] = (uint)m;
        p[1] = (uint)k;
        p[2] = (uint)j;
        p[3] = (uint)unitIdx;
        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)p, 0);
        cmd.SetComputeRootUnorderedAccessView(1, dA.GpuAddress);
        cmd.Dispatch((uint)((m + 255) / 256), 1, 1);
    }

    /// <summary>
    /// Runs Joint-ITQ rotation alignment completely in VRAM using symmetric <c>dA [rows x rank]</c>
    /// and <c>dBt [cols x rank]</c>, returning rotated <c>dARot</c> and <c>dBtRot</c>.
    /// </summary>
    public void JointItq(
        EncoderBuffer dA,
        EncoderBuffer dBt,
        int rows,
        int cols,
        int rank,
        int iterations,
        int seed,
        out EncoderBuffer dARot,
        out EncoderBuffer dBtRot)
    {
        float[]? rFloat = null;
        EncoderBuffer dR;
        if (rank > 64)
        {
            float[] gFloat = new float[checked(rank * rank)];
            SvdMath.FillStandardNormal(gFloat, seed);
            dR = UploadFloats(gFloat);
            QrOrthonormalize(dR, rank, rank);
        }
        else
        {
            double[] rDbl = SvdMath.CreateRandomOrthogonal(rank, seed);
            rFloat = new float[rDbl.Length];
            for (int i = 0; i < rDbl.Length; i++) rFloat[i] = (float)rDbl[i];
            dR = UploadFloats(rFloat);
        }

        int totalRows = checked(rows + cols);
        ulong zBytes = (ulong)totalRows * (ulong)rank * sizeof(float);
        ulong rrBytes = (ulong)rank * (ulong)rank * sizeof(float);

        var dZ = RentBuffer(zBytes);
        var dZR = RentBuffer(zBytes);
        var dBSign = RentBuffer(zBytes);
        var dM = RentBuffer(rrBytes);
        var dDiffCount = RentBuffer(256UL);

        PolarWorkspace? polarWs = null;

        float[]? mHost = null;
        double[]? mDouble = null;

        try
        {
            if (iterations > 0)
            {
                BeginBatch();
                CopyInBatch(dZ, 0, dA, 0, (ulong)rows * (ulong)rank * sizeof(float));
                CopyInBatch(dZ, (ulong)rows * (ulong)rank * sizeof(float), dBt, 0, (ulong)cols * (ulong)rank * sizeof(float));
                EndBatch(wait: true);

                if (rank > 128)
                    polarWs = RentPolarWorkspace(rank);

                for (int iter = 0; iter < iterations; iter++)
                {
                    BeginBatch();
                    GemmStridedInBatch(dZ, dR, dZR, totalRows, rank, rank);
                    if (iter > 0)
                        ZeroU32InBatch(dDiffCount, 1);
                    DispatchItqSignInBatch(dZR, dBSign, dDiffCount, totalRows * rank, checkDiff: iter > 0);

                    if (iter > 0)
                    {
                        EndBatch(wait: true);
                        uint changed = DownloadSingleUInt32(dDiffCount);
                        if (changed == 0u)
                            break;
                        BeginBatch();
                    }

                    GemmStridedInBatch(dBSign, dZ, dM, rank, rank, totalRows, transA: true);
                    EndBatch(wait: true);

                    if (rank > 128 && ComputePolarTransposeQdwh(dM, dR, rank, out _, polarWs))
                        continue;

                    mHost ??= new float[checked(rank * rank)];
                    mDouble ??= new double[checked(rank * rank)];
                    rFloat ??= new float[checked(rank * rank)];
                    DownloadFloats(dM, mHost);
                    for (int i = 0; i < mHost.Length; i++) mDouble[i] = mHost[i];
                    SvdMath.ExactSvdSquareOrTall(mDouble, rank, rank, out double[] phi, out _, out double[] psi);
                    Parallel.For(0, rank, p =>
                    {
                        int psiRow = p * rank;
                        int rRow = p * rank;
                        for (int q = 0; q < rank; q++)
                        {
                            int phiRow = q * rank;
                            double sum = 0.0;
                            for (int k = 0; k < rank; k++) sum += psi[psiRow + k] * phi[phiRow + k];
                            rFloat[rRow + q] = (float)sum;
                        }
                    });
                    UploadFloatsInto(dR, rFloat);
                }
            }

            dARot = RentBuffer((ulong)rows * (ulong)rank * sizeof(float));
            dBtRot = RentBuffer((ulong)cols * (ulong)rank * sizeof(float));
            BeginBatch();
            GemmStridedInBatch(dA, dR, dARot, rows, rank, rank);
            GemmStridedInBatch(dBt, dR, dBtRot, cols, rank, rank);
            EndBatch(wait: true);
        }
        finally
        {
            ReturnBuffer(dR);
            ReturnBuffer(dZ);
            ReturnBuffer(dZR);
            ReturnBuffer(dBSign);
            ReturnBuffer(dM);
            ReturnBuffer(dDiffCount);
            if (polarWs != null)
                ReturnPolarWorkspace(polarWs);
        }
    }

    private void DispatchItqSignInBatch(EncoderBuffer dZR, EncoderBuffer dBSign, EncoderBuffer dDiffCount, int totalElems, bool checkDiff)
    {
        UseSrv(dZR);
        UseUav(dBSign);
        UseUav(dDiffCount);
        uint total = (uint)totalElems;
        uint work = (total & 3u) == 0u ? (total >> 2) : total;
        uint groups = Math.Max(1u, Math.Min((work + 255u) / 256u, MaxGrid1DGroups));
        uint stride = groups * 256u;

        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigItqSign);
        cmd.SetPipelineState(_pipes.PsoItqSign);
        uint* p = stackalloc uint[3];
        p[0] = total;
        p[1] = checkDiff ? 1u : 0u;
        p[2] = stride;
        cmd.SetComputeRoot32BitConstants(0, 3, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, dZR.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(2, dBSign.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(3, dDiffCount.GpuAddress);
        cmd.Dispatch(groups, 1, 1);
    }

    internal sealed class PolarWorkspace
    {
        public required EncoderBuffer RowSums { get; init; }
        public required EncoderBuffer ColSums { get; init; }
        public required EncoderBuffer FrobRows { get; init; }
        public required EncoderBuffer InvScale { get; init; }
        public required EncoderBuffer Status { get; init; }
        public required EncoderBuffer ErrOut { get; init; }
        public required EncoderBuffer X0 { get; init; }
        public required EncoderBuffer X1 { get; init; }
        public required EncoderBuffer G { get; init; }
        public required EncoderBuffer B { get; init; }
        public required EncoderBuffer RChol { get; init; }
        public required EncoderBuffer RInvChol { get; init; }
        public required EncoderBuffer Tmp { get; init; }
        public required EncoderBuffer Tmp2 { get; init; }
        public required EncoderBuffer MaxDiag { get; init; }
    }

    internal PolarWorkspace RentPolarWorkspace(int r)
    {
        ulong rVecBytes = Math.Max(256UL, (ulong)r * sizeof(float));
        ulong rrBytes = (ulong)r * (ulong)r * sizeof(float);
        EncoderBuffer? rowSums = null, colSums = null, frobRows = null, invScale = null,
            status = null, errOut = null, x0 = null, x1 = null, g = null,
            b = null, rChol = null, rInvChol = null, tmp = null, tmp2 = null, maxDiag = null;
        try
        {
            rowSums = RentBuffer(rVecBytes);
            colSums = RentBuffer(rVecBytes);
            frobRows = RentBuffer(rVecBytes);
            invScale = RentBuffer(256UL);
            status = RentBuffer(256UL);
            errOut = RentBuffer(MaxPolarErrGroups * 12UL);
            x0 = RentBuffer(rrBytes);
            x1 = RentBuffer(rrBytes);
            g = RentBuffer(rrBytes);
            b = RentBuffer(2UL * rrBytes);
            rChol = RentBuffer(rrBytes);
            rInvChol = RentBuffer(rrBytes);
            tmp = RentBuffer(rrBytes);
            tmp2 = RentBuffer(rrBytes);
            maxDiag = RentBuffer(256UL);

            return new PolarWorkspace
            {
                RowSums = rowSums,
                ColSums = colSums,
                FrobRows = frobRows,
                InvScale = invScale,
                Status = status,
                ErrOut = errOut,
                X0 = x0,
                X1 = x1,
                G = g,
                B = b,
                RChol = rChol,
                RInvChol = rInvChol,
                Tmp = tmp,
                Tmp2 = tmp2,
                MaxDiag = maxDiag
            };
        }
        catch
        {
            ReturnBuffer(rowSums);
            ReturnBuffer(colSums);
            ReturnBuffer(frobRows);
            ReturnBuffer(invScale);
            ReturnBuffer(status);
            ReturnBuffer(errOut);
            ReturnBuffer(x0);
            ReturnBuffer(x1);
            ReturnBuffer(g);
            ReturnBuffer(b);
            ReturnBuffer(rChol);
            ReturnBuffer(rInvChol);
            ReturnBuffer(tmp);
            ReturnBuffer(tmp2);
            ReturnBuffer(maxDiag);
            throw;
        }
    }

    internal void ReturnPolarWorkspace(PolarWorkspace ws)
    {
        ReturnBuffer(ws.RowSums);
        ReturnBuffer(ws.ColSums);
        ReturnBuffer(ws.FrobRows);
        ReturnBuffer(ws.InvScale);
        ReturnBuffer(ws.Status);
        ReturnBuffer(ws.ErrOut);
        ReturnBuffer(ws.X0);
        ReturnBuffer(ws.X1);
        ReturnBuffer(ws.G);
        ReturnBuffer(ws.B);
        ReturnBuffer(ws.RChol);
        ReturnBuffer(ws.RInvChol);
        ReturnBuffer(ws.Tmp);
        ReturnBuffer(ws.Tmp2);
        ReturnBuffer(ws.MaxDiag);
    }

    /// <summary>
    /// Computes the orthogonal polar factor <c>Polar(M^T) = Psi * Phi^T</c> on GPU via QDWH
    /// (QR-based Dynamically Weighted Halley, using <see cref="QrOrthonormalize"/> for <c>c &gt; 100</c>
    /// and Cholesky factorization for <c>c &lt;= 100</c>), plus 2 Newton-Schulz polish steps.
    /// Returns <c>true</c> iff <c>maxGramErr &lt; 1e-2f</c> and <c>||G - I||_F &lt; 0.05f</c>;
    /// <c>false</c> on zero/singular/rank-deficient/non-finite <paramref name="dM"/>.
    /// </summary>
    internal bool ComputePolarTransposeQdwh(
        EncoderBuffer dM,
        EncoderBuffer dROut,
        int r,
        out float maxGramErr,
        PolarWorkspace? workspace = null)
    {
        EnsureNoBatchOpen();
        bool ownsWs = workspace == null;
        var ws = workspace ?? RentPolarWorkspace(r);
        try
        {
            uint ur = (uint)r;
            ulong rrBytes = (ulong)r * (ulong)r * sizeof(float);
            var cmd = _device.CommandList;

            BeginBatch();
            ZeroU32InBatch(ws.Status, 1);

            UseSrv(dM);
            UseUav(ws.RowSums);
            UseUav(ws.ColSums);
            UseUav(ws.FrobRows);
            UseUav(ws.Status);
            cmd.SetComputeRootSignature(_pipes.SigPolarReduce);
            cmd.SetPipelineState(_pipes.PsoPolarReduce);
            cmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)(&ur), 0);
            cmd.SetComputeRootShaderResourceView(1, dM.GpuAddress);
            cmd.SetComputeRootUnorderedAccessView(2, ws.RowSums.GpuAddress);
            cmd.SetComputeRootUnorderedAccessView(3, ws.ColSums.GpuAddress);
            cmd.SetComputeRootUnorderedAccessView(4, ws.FrobRows.GpuAddress);
            cmd.SetComputeRootUnorderedAccessView(5, ws.Status.GpuAddress);
            cmd.Dispatch(ur, 2, 1);

            UseSrv(ws.RowSums);
            UseSrv(ws.ColSums);
            UseSrv(ws.FrobRows);
            UseUav(ws.Status);
            UseUav(ws.InvScale);
            cmd.SetComputeRootSignature(_pipes.SigPolarInvScale);
            cmd.SetPipelineState(_pipes.PsoPolarInvScale);
            cmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)(&ur), 0);
            cmd.SetComputeRootShaderResourceView(1, ws.RowSums.GpuAddress);
            cmd.SetComputeRootShaderResourceView(2, ws.ColSums.GpuAddress);
            cmd.SetComputeRootShaderResourceView(3, ws.FrobRows.GpuAddress);
            cmd.SetComputeRootUnorderedAccessView(4, ws.Status.GpuAddress);
            cmd.SetComputeRootUnorderedAccessView(5, ws.InvScale.GpuAddress);
            cmd.Dispatch(1, 1, 1);

            UseSrv(dM);
            UseSrv(ws.InvScale);
            UseUav(ws.X0);
            cmd.SetComputeRootSignature(_pipes.SigPolarTransposeScale);
            cmd.SetPipelineState(_pipes.PsoPolarTransposeScale);
            cmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)(&ur), 0);
            cmd.SetComputeRootShaderResourceView(1, dM.GpuAddress);
            cmd.SetComputeRootShaderResourceView(2, ws.InvScale.GpuAddress);
            cmd.SetComputeRootUnorderedAccessView(3, ws.X0.GpuAddress);
            uint grid16 = (ur + 15u) / 16u;
            cmd.Dispatch(grid16, grid16, 1);
            EndBatch(wait: true);

            if (DownloadSingleUInt32(ws.Status) != 0u)
            {
                maxGramErr = float.PositiveInfinity;
                return false;
            }

            EncoderBuffer cur = ws.X0;
            EncoderBuffer next = ws.X1;

            // Stage 1: L0 = 1e-2 uses only 1 QrOrthonormalize step (c ~ 736) followed by CholeskyQR (c <= 100),
            // cutting QR fence roundtrips by 3x on typical well-conditioned Procrustes matrices.
            if (!RunQdwhStage(ws, ref cur, ref next, r, lInit: 1e-2, maxQdwhSteps: 5, polishSteps: 2, out uint status, out maxGramErr, out float frobGramErr))
                return false;

            // Stage 2: For ill-conditioned matrices (kappa > 100), continue with L0 = 1e-3 (c <= 1.6e4)
            // to polish sigma_min -> 1.0 unless M is genuinely singular.
            if (status == 0u && float.IsFinite(maxGramErr) && float.IsFinite(frobGramErr) &&
                (maxGramErr >= 1e-3f || frobGramErr >= 1e-2f))
            {
                if (!RunQdwhStage(ws, ref cur, ref next, r, lInit: 1e-3, maxQdwhSteps: 5, polishSteps: 2, out status, out maxGramErr, out frobGramErr))
                    return false;
            }

            if (status == 0u && float.IsFinite(maxGramErr) && float.IsFinite(frobGramErr) &&
                maxGramErr < 1e-2f && frobGramErr < 0.05f)
            {
                CopyBuffer(dROut, cur, rrBytes);
                return true;
            }

            return false;
        }
        finally
        {
            if (ownsWs)
                ReturnPolarWorkspace(ws);
        }
    }

    /// <summary>
    /// Computes balanced factors <c>dAOut [mLeft x r]</c> and <c>dBtOut [nRight x r]</c> from <c>dRb [r x r]</c>
    /// completely on GPU via QDWH polar decomposition + coupled Newton-Schulz matrix square root:
    /// <c>M = W_p * P</c>, <c>Y = P^{1/2}</c>, <c>A = Q_L * (W_p * Y)</c>, <c>B^T = Q_R * Y</c>.
    /// </summary>
    internal bool TryBuildPolarSqrtFactors(
        EncoderBuffer dRb,
        int r,
        bool transposeRb,
        EncoderBuffer dLeftQ,
        int mLeft,
        EncoderBuffer dRightQ,
        int nRight,
        out EncoderBuffer dAOut,
        out EncoderBuffer dBtOut)
    {
        EnsureNoBatchOpen();
        dAOut = null!;
        dBtOut = null!;

        var ws = RentPolarWorkspace(r);
        ulong rrBytes = (ulong)r * (ulong)r * sizeof(float);
        var dWp = RentBuffer(rrBytes);
        EncoderBuffer? dP = null;
        EncoderBuffer? dY = null;
        EncoderBuffer? dYNext = null;
        EncoderBuffer? dZ = null;
        EncoderBuffer? dZNext = null;
        EncoderBuffer? dG = null;

        try
        {
            // ComputePolarTransposeQdwh(dRb) computes Polar(dRb^T).
            // When transposeRb == true (M = dRb^T), Polar(dRb^T) = W_p directly.
            // When transposeRb == false (M = dRb), Polar(dRb^T) = W_p^T.
            if (!ComputePolarTransposeQdwh(dRb, dWp, r, out _, ws))
                return false;

            ReturnPolarWorkspace(ws);
            ws = null;

            dP = RentBuffer(rrBytes);
            dY = RentBuffer(rrBytes);
            dYNext = RentBuffer(rrBytes);
            dZ = RentBuffer(rrBytes);
            dZNext = RentBuffer(rrBytes);
            dG = RentBuffer(rrBytes);

            BeginBatch();
            GemmStridedInBatch(dWp, dRb, dP, r, r, r, transA: transposeRb, transB: transposeRb);
            EndBatch(wait: true);

            double pFrobSq = SumSquaresF32(dP, checked(r * r));
            if (!double.IsFinite(pFrobSq) || pFrobSq <= 1e-24)
                return false;

            double alpha = Math.Sqrt(pFrobSq);
            float invAlpha = (float)(1.0 / alpha);
            float sqrtAlpha = (float)Math.Sqrt(alpha);
            uint total = checked((uint)((long)r * r));

            BeginBatch();
            CopyInBatch(dY, 0, dP, 0, rrBytes);
            DispatchScaleF32InPlaceInBatch(dY, total, invAlpha);
            ZeroU32InBatch(dZ, (int)total);
            DispatchNewtonSchulzPrepStridedInBatch(dZ, r);
            DispatchScaleF32InPlaceInBatch(dZ, total, 2.0f / 3.0f);

            for (int iter = 0; iter < 12; iter++)
            {
                GemmStridedInBatch(dZ, dY, dG, r, r, r);
                DispatchNewtonSchulzPrepStridedInBatch(dG, r);
                GemmStridedInBatch(dY, dG, dYNext, r, r, r);
                GemmStridedInBatch(dG, dZ, dZNext, r, r, r);
                (dY, dYNext) = (dYNext, dY);
                (dZ, dZNext) = (dZNext, dZ);
            }

            DispatchScaleF32InPlaceInBatch(dY, total, sqrtAlpha);
            GemmStridedInBatch(dWp, dY, dG, r, r, r, transA: !transposeRb, transB: false);
            EndBatch(wait: true);

            double yFrobSq = SumSquaresF32(dY, (int)total);
            double gFrobSq = SumSquaresF32(dG, (int)total);
            if (!double.IsFinite(yFrobSq) || !double.IsFinite(gFrobSq) || yFrobSq <= 1e-24 || gFrobSq <= 1e-24)
                return false;

            dAOut = RentBuffer((ulong)mLeft * (ulong)r * sizeof(float));
            dBtOut = RentBuffer((ulong)nRight * (ulong)r * sizeof(float));
            BeginBatch();
            GemmStridedInBatch(dLeftQ, dG, dAOut, mLeft, r, r);
            GemmStridedInBatch(dRightQ, dY, dBtOut, nRight, r, r);
            EndBatch(wait: true);
            return true;
        }
        finally
        {
            if (ws != null)
                ReturnPolarWorkspace(ws);
            ReturnBuffer(dWp);
            ReturnBuffer(dP);
            ReturnBuffer(dY);
            ReturnBuffer(dYNext);
            ReturnBuffer(dZ);
            ReturnBuffer(dZNext);
            ReturnBuffer(dG);
            if (rrBytes >= 32UL * 1024 * 1024)
                TrimPoolToMaxBytes(256UL * 1024 * 1024);
        }
    }

    private bool RunQdwhStage(
        PolarWorkspace ws,
        ref EncoderBuffer cur,
        ref EncoderBuffer next,
        int r,
        double lInit,
        int maxQdwhSteps,
        int polishSteps,
        out uint statusOut,
        out float maxGramErr,
        out float frobGramErr)
    {
        uint total = checked((uint)((long)r * r));
        double l = lInit;
        bool batchOpen = false;

        try
        {
            for (int step = 0; step < maxQdwhSteps; step++)
            {
                if (Math.Abs(1.0 - l) < 1e-6)
                    break;

                double l2 = l * l;
                double dd = Math.Cbrt(4.0 * (1.0 - l2) / (l2 * l2));
                double sqd = Math.Sqrt(1.0 + dd);
                double arg = Math.Max(0.0, 8.0 - 4.0 * dd + 8.0 * (2.0 - l2) / (l2 * sqd));
                double a = sqd + 0.5 * Math.Sqrt(arg);
                double b = (a - 1.0) * (a - 1.0) * 0.25;
                double c = a + b - 1.0;

                l = l * (a + b * l2) / (1.0 + c * l2);

                if (c > 100.0)
                {
                    if (batchOpen)
                    {
                        EndBatch(wait: true);
                        batchOpen = false;
                        if (DownloadSingleUInt32(ws.Status) != 0u)
                        {
                            statusOut = 1u;
                            maxGramErr = float.PositiveInfinity;
                            frobGramErr = float.PositiveInfinity;
                            return false;
                        }
                    }

                    float sqrtC = (float)Math.Sqrt(c);
                    BeginBatch();
                    DispatchQdwhBuildAugmentedBInBatch(cur, ws.B, r, sqrtC);
                    EndBatch(wait: true);

                    QrOrthonormalize(ws.B, 2 * r, r);

                    BeginBatch();
                    batchOpen = true;
                    DispatchScaleF32InPlaceInBatch(cur, total, (float)(b / c));
                    float alpha = (float)((a - b / c) / sqrtC);
                    GemmStridedInBatch(
                        ws.B, ws.B, cur,
                        m: r, n: r, k: r,
                        lda: r, ldb: r, ldc: r,
                        offA: 0, offB: r * r, offC: 0,
                        transA: false, transB: true, opMode: 2, alpha: alpha);
                }
                else
                {
                    if (!batchOpen)
                    {
                        BeginBatch();
                        batchOpen = true;
                    }

                    GemmStridedInBatch(cur, cur, ws.G, r, r, r, transA: true, alpha: (float)c);
                    ApplyShiftDiagonalInBatch(ws.G, r, 1.0f);
                    FactorAndInvertCholeskyInBatch(ws.G, ws.RChol, ws.RInvChol, ws.Tmp, ws.Tmp2, ws.MaxDiag, ws.Status, r, zeroStatus: false);

                    GemmStridedInBatch(cur, ws.RInvChol, next, r, r, r);
                    DispatchScaleF32InPlaceInBatch(cur, total, (float)(b / c));
                    GemmStridedInBatch(next, ws.RInvChol, cur, r, r, r, transB: true, opMode: 2, alpha: (float)(a - b / c));
                }
            }

            if (!batchOpen)
            {
                BeginBatch();
                batchOpen = true;
            }

            for (int p = 0; p < polishSteps; p++)
            {
                GemmStridedInBatch(cur, cur, ws.G, r, r, r, transA: true);
                DispatchNewtonSchulzPrepStridedInBatch(ws.G, r);
                GemmStridedInBatch(cur, ws.G, next, r, r, r);
                (cur, next) = (next, cur);
            }

            GemmStridedInBatch(cur, cur, ws.G, r, r, r, transA: true);
            uint errGroups = DispatchPolarCheckGramErrorInBatch(ws.G, ws.ErrOut, r);
            EndBatch(wait: true);
            batchOpen = false;

            statusOut = DownloadSingleUInt32(ws.Status);
            int partialWords = checked((int)(errGroups * 3u));
            Span<uint> partials = stackalloc uint[partialWords];
            DownloadUInts(ws.ErrOut, partials);

            bool anyNonFinite = false;
            float maxErr = 0.0f;
            double sumSq = 0.0;
            for (int g = 0; g < (int)errGroups; g++)
            {
                int off = g * 3;
                float grpMax = BitConverter.UInt32BitsToSingle(partials[off]);
                float grpSumSq = BitConverter.UInt32BitsToSingle(partials[off + 1]);
                uint grpNonFin = partials[off + 2];
                if (grpNonFin != 0u || !float.IsFinite(grpMax) || !float.IsFinite(grpSumSq))
                {
                    anyNonFinite = true;
                    break;
                }
                if (grpMax > maxErr) maxErr = grpMax;
                sumSq += grpSumSq;
            }

            if (anyNonFinite || !double.IsFinite(sumSq))
            {
                maxGramErr = float.PositiveInfinity;
                frobGramErr = float.PositiveInfinity;
            }
            else
            {
                maxGramErr = maxErr;
                double frobD = Math.Sqrt(sumSq);
                frobGramErr = double.IsFinite(frobD) ? (float)frobD : float.PositiveInfinity;
            }
            return true;
        }
        finally
        {
            if (batchOpen)
                AbortBatch();
        }
    }

    private void DispatchQdwhBuildAugmentedBInBatch(EncoderBuffer dX, EncoderBuffer dB, int r, float sqrtC)
    {
        UseSrv(dX);
        UseUav(dB);
        uint ur = (uint)r;
        uint total = checked(2u * ur * ur);
        uint groups = Math.Max(1u, Math.Min((total + 255u) / 256u, MaxGrid1DGroups));
        uint stride = groups * 256u;
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigQdwhBuildAugmentedB);
        cmd.SetPipelineState(_pipes.PsoQdwhBuildAugmentedB);
        uint* p = stackalloc uint[3];
        p[0] = ur;
        p[1] = BitConverter.SingleToUInt32Bits(sqrtC);
        p[2] = stride;
        cmd.SetComputeRoot32BitConstants(0, 3, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, dX.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(2, dB.GpuAddress);
        cmd.Dispatch(groups, 1, 1);
    }

    private void DispatchScaleF32InPlaceInBatch(EncoderBuffer dX, uint total, float alpha)
    {
        UseUav(dX);
        uint work = (total & 3u) == 0u ? (total >> 2) : total;
        uint groups = Math.Max(1u, Math.Min((work + 255u) / 256u, MaxGrid1DGroups));
        uint stride = groups * 256u;
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigScaleF32InPlace);
        cmd.SetPipelineState(_pipes.PsoScaleF32InPlace);
        uint* p = stackalloc uint[3];
        p[0] = total;
        p[1] = BitConverter.SingleToUInt32Bits(alpha);
        p[2] = stride;
        cmd.SetComputeRoot32BitConstants(0, 3, (IntPtr)p, 0);
        cmd.SetComputeRootUnorderedAccessView(1, dX.GpuAddress);
        cmd.Dispatch(groups, 1, 1);
    }

    private void DispatchNewtonSchulzPrepStridedInBatch(EncoderBuffer dG, int r)
    {
        UseUav(dG);
        uint ur = (uint)r;
        uint total = checked(ur * ur);
        uint groups = Math.Max(1u, Math.Min((total + 255u) / 256u, MaxGrid1DGroups));
        uint stride = groups * 256u;
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigNewtonSchulzPrepStrided);
        cmd.SetPipelineState(_pipes.PsoNewtonSchulzPrepStrided);
        uint* p = stackalloc uint[2];
        p[0] = ur;
        p[1] = stride;
        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)p, 0);
        cmd.SetComputeRootUnorderedAccessView(1, dG.GpuAddress);
        cmd.Dispatch(groups, 1, 1);
    }

    private uint DispatchPolarCheckGramErrorInBatch(EncoderBuffer dG, EncoderBuffer dErrOut, int r)
    {
        UseSrv(dG);
        UseUav(dErrOut);
        uint ur = (uint)r;
        uint total = checked(ur * ur);
        uint errGroups = Math.Clamp((total + 255u) / 256u, 1u, MaxPolarErrGroups);
        uint errStride = errGroups * 256u;
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigPolarCheckGram);
        cmd.SetPipelineState(_pipes.PsoPolarCheckGram);
        uint* ep = stackalloc uint[2];
        ep[0] = ur;
        ep[1] = errStride;
        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)ep, 0);
        cmd.SetComputeRootShaderResourceView(1, dG.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(2, dErrOut.GpuAddress);
        cmd.Dispatch(errGroups, 1, 1);
        return errGroups;
    }

    /// <summary>
    /// Packs row-major sign bits for <c>dARot [rows x rank]</c> and <c>dBtRot [cols x rank]</c>
    /// and executes GPU Dual-SVID rank-1 non-negative SVD entirely in VRAM.
    /// </summary>
    public void DualSvid(
        EncoderBuffer dARot,
        EncoderBuffer dBtRot,
        int rows,
        int cols,
        int rank,
        int rank1Iterations,
        out EncoderBuffer dUBits,
        out EncoderBuffer dVtBits,
        out EncoderBuffer dH,
        out EncoderBuffer dG,
        out EncoderBuffer dEll)
    {
        int uStrideU32 = ((rank + 63) >> 6) * 2;
        dUBits = RentBuffer((ulong)rows * (ulong)uStrideU32 * sizeof(uint));
        dVtBits = RentBuffer((ulong)cols * (ulong)uStrideU32 * sizeof(uint));
        dH = RentBuffer((ulong)rows * sizeof(float));
        dG = RentBuffer((ulong)cols * sizeof(float));
        dEll = RentBuffer((ulong)rank * sizeof(float));

        var dEllU = RentBuffer((ulong)rank * sizeof(float));
        var dEllV = RentBuffer((ulong)rank * sizeof(float));

        int maxM = Math.Max(rows, cols);
        var dTmpU = RentBuffer((ulong)maxM * sizeof(float));
        var dVNext = RentBuffer((ulong)rank * sizeof(float));
        int numRowTilesA = rows >= 1024 ? 16 : 1;
        int numRowTilesB = cols >= 1024 ? 16 : 1;
        int maxTiles = Math.Max(numRowTilesA, numRowTilesB);
        var dPartials = RentBuffer((ulong)maxTiles * (ulong)rank * sizeof(float));
        var dNormPartials = RentBuffer(256UL);
        var dStatus = RentBuffer(256UL);

        try
        {
            BeginBatch();
            DispatchPackSignBitsInBatch(dARot, dUBits, rows, rank, uStrideU32);
            DispatchPackSignBitsInBatch(dBtRot, dVtBits, cols, rank, uStrideU32);

            DispatchRankOneSvdInBatch(dARot, rows, rank, rank1Iterations, dH, dEllU, dTmpU, dVNext, dPartials, dNormPartials, dStatus, numRowTilesA);
            DispatchRankOneSvdInBatch(dBtRot, cols, rank, rank1Iterations, dG, dEllV, dTmpU, dVNext, dPartials, dNormPartials, dStatus, numRowTilesB);

            UseSrv(dEllU);
            UseSrv(dEllV);
            UseUav(dEll);
            var cmd = _device.CommandList;
            cmd.SetComputeRootSignature(_pipes.SigVecMul);
            cmd.SetPipelineState(_pipes.PsoVecMul);
            uint ur = (uint)rank;
            cmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)(&ur), 0);
            cmd.SetComputeRootShaderResourceView(1, dEllU.GpuAddress);
            cmd.SetComputeRootShaderResourceView(2, dEllV.GpuAddress);
            cmd.SetComputeRootUnorderedAccessView(3, dEll.GpuAddress);
            cmd.Dispatch((ur + 255u) / 256u, 1, 1);

            EndBatch(wait: true);
        }
        finally
        {
            ReturnBuffer(dEllU);
            ReturnBuffer(dEllV);
            ReturnBuffer(dTmpU);
            ReturnBuffer(dVNext);
            ReturnBuffer(dPartials);
            ReturnBuffer(dNormPartials);
            ReturnBuffer(dStatus);
        }
    }

    private void DispatchPackSignBitsInBatch(EncoderBuffer dMat, EncoderBuffer dBits, int rows, int cols, int strideU32)
    {
        UseSrv(dMat);
        UseUav(dBits);
        uint totalWords = (uint)(rows * strideU32);
        uint groups = Math.Max(1u, Math.Min((totalWords + 255u) / 256u, MaxGrid1DGroups));
        uint stride = groups * 256u;
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigPackSignBits);
        cmd.SetPipelineState(_pipes.PsoPackSignBits);
        uint* p = stackalloc uint[4];
        p[0] = (uint)rows;
        p[1] = (uint)cols;
        p[2] = (uint)strideU32;
        p[3] = stride;
        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, dMat.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(2, dBits.GpuAddress);
        cmd.Dispatch(groups, 1, 1);
    }

    private void DispatchRankOneSvdInBatch(
        EncoderBuffer dM,
        int m,
        int n,
        int maxIterations,
        EncoderBuffer dU,
        EncoderBuffer dV,
        EncoderBuffer dTmpU,
        EncoderBuffer dVNext,
        EncoderBuffer dPartials,
        EncoderBuffer dNormPartials,
        EncoderBuffer dStatus,
        int numRowTiles)
    {
        var cmd = _device.CommandList;
        uint um = (uint)m;
        uint un = (uint)n;

        ZeroU32InBatch(dStatus, 1);

        UseUav(dV);
        cmd.SetComputeRootSignature(_pipes.SigInitInvSqrt);
        cmd.SetPipelineState(_pipes.PsoInitInvSqrt);
        cmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)(&un), 0);
        cmd.SetComputeRootUnorderedAccessView(1, dV.GpuAddress);
        cmd.Dispatch((un + 255u) / 256u, 1, 1);

        EncoderBuffer curV = dV;
        EncoderBuffer nextV = dVNext;

        for (int iter = 0; iter < maxIterations; iter++)
        {
            DispatchAbsGemvNormalInBatch(dM, curV, dU, m, n);
            DispatchVecNormalizeInBatch(dU, dNormPartials, dStatus, m);

            if (numRowTiles > 1)
            {
                DispatchAbsGemvTransposeInBatch(dM, dU, dPartials, m, n, numRowTiles);
                DispatchReduceColsPartialsInBatch(dPartials, nextV, n, numRowTiles);
            }
            else
            {
                DispatchAbsGemvTransposeInBatch(dM, dU, nextV, m, n, 1);
            }

            DispatchVecNormalizeInBatch(nextV, dNormPartials, dStatus, n);
            (curV, nextV) = (nextV, curV);
        }

        if (!ReferenceEquals(curV, dV))
            CopyInBatch(dV, 0, curV, 0, (ulong)n * sizeof(float));

        DispatchAbsGemvNormalInBatch(dM, dV, dTmpU, m, n);

        UseSrv(dTmpU);
        UseUav(dU);
        UseUav(dV);
        cmd.SetComputeRootSignature(_pipes.SigDotAndScale);
        cmd.SetPipelineState(_pipes.PsoDotAndScale);
        uint* dp = stackalloc uint[2];
        dp[0] = um;
        dp[1] = un;
        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)dp, 0);
        cmd.SetComputeRootShaderResourceView(1, dTmpU.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(2, dU.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(3, dV.GpuAddress);
        cmd.Dispatch(1, 1, 1);
    }

    private void DispatchAbsGemvNormalInBatch(EncoderBuffer dM, EncoderBuffer dV, EncoderBuffer dU, int m, int n)
    {
        UseSrv(dM);
        UseSrv(dV);
        UseUav(dU);
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigAbsGemvNormal);
        cmd.SetPipelineState(_pipes.PsoAbsGemvNormal);
        uint* p = stackalloc uint[2];
        p[0] = (uint)m;
        p[1] = (uint)n;
        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, dM.GpuAddress);
        cmd.SetComputeRootShaderResourceView(2, dV.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(3, dU.GpuAddress);
        cmd.Dispatch(1, (uint)((m + 3) / 4), 1);
    }

    private void DispatchAbsGemvTransposeInBatch(EncoderBuffer dM, EncoderBuffer dU, EncoderBuffer dVOut, int m, int n, int numRowTiles)
    {
        UseSrv(dM);
        UseSrv(dU);
        UseUav(dVOut);
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigAbsGemvTrans);
        cmd.SetPipelineState(_pipes.PsoAbsGemvTrans);
        uint* p = stackalloc uint[3];
        p[0] = (uint)m;
        p[1] = (uint)n;
        p[2] = (uint)numRowTiles;
        cmd.SetComputeRoot32BitConstants(0, 3, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, dM.GpuAddress);
        cmd.SetComputeRootShaderResourceView(2, dU.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(3, dVOut.GpuAddress);
        cmd.Dispatch((uint)((n + 255) / 256), (uint)numRowTiles, 1);
    }

    private void DispatchReduceColsPartialsInBatch(EncoderBuffer dPartials, EncoderBuffer dVOut, int n, int numRowTiles)
    {
        UseSrv(dPartials);
        UseUav(dVOut);
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigReduceCols);
        cmd.SetPipelineState(_pipes.PsoReduceCols);
        uint* p = stackalloc uint[2];
        p[0] = (uint)n;
        p[1] = (uint)numRowTiles;
        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, dPartials.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(2, dVOut.GpuAddress);
        cmd.Dispatch((uint)((n + 255) / 256), 1, 1);
    }

    private void DispatchVecNormalizeInBatch(EncoderBuffer dVec, EncoderBuffer dNormPartials, EncoderBuffer dStatus, int len)
    {
        var cmd = _device.CommandList;
        if (len <= 2048)
        {
            UseUav(dVec);
            UseUav(dStatus);
            cmd.SetComputeRootSignature(_pipes.SigVecNormalize);
            cmd.SetPipelineState(_pipes.PsoVecNormalize);
            uint uLen = (uint)len;
            cmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)(&uLen), 0);
            cmd.SetComputeRootUnorderedAccessView(1, dVec.GpuAddress);
            cmd.SetComputeRootUnorderedAccessView(2, dStatus.GpuAddress);
            cmd.Dispatch(1, 1, 1);
            return;
        }

        uint uTotal = (uint)len;
        uint work = (uTotal & 3u) == 0u ? (uTotal >> 2) : uTotal;
        uint groups = Math.Clamp((work + 255u) / 256u, 1u, 64u);
        uint stride = groups * 256u;

        UseSrv(dVec);
        UseUav(dNormPartials);
        cmd.SetComputeRootSignature(_pipes.SigVecNormPartials);
        cmd.SetPipelineState(_pipes.PsoVecNormPartials);
        uint* p1 = stackalloc uint[2];
        p1[0] = uTotal;
        p1[1] = stride;
        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)p1, 0);
        cmd.SetComputeRootShaderResourceView(1, dVec.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(2, dNormPartials.GpuAddress);
        cmd.Dispatch(groups, 1, 1);

        UseUav(dNormPartials);
        UseUav(dStatus);
        cmd.SetComputeRootSignature(_pipes.SigVecNormFinalize);
        cmd.SetPipelineState(_pipes.PsoVecNormFinalize);
        cmd.SetComputeRoot32BitConstants(0, 1, (IntPtr)(&groups), 0);
        cmd.SetComputeRootUnorderedAccessView(1, dNormPartials.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(2, dStatus.GpuAddress);
        cmd.Dispatch(1, 1, 1);

        UseSrv(dNormPartials);
        UseUav(dVec);
        cmd.SetComputeRootSignature(_pipes.SigVecScaleByInvNorm);
        cmd.SetPipelineState(_pipes.PsoVecScaleByInvNorm);
        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)p1, 0);
        cmd.SetComputeRootShaderResourceView(1, dNormPartials.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(2, dVec.GpuAddress);
        cmd.Dispatch(groups, 1, 1);
    }

    /// <summary>
    /// Runs alternating binary + closed-form scale ADMM refinement in VRAM with strict monotonic error guard
    /// evaluated via cancellation-free <c>FusedFrobeniusErrorSq</c> on FP16-balanced scales.
    /// </summary>
    public void RefinePathAdmm(
        EncoderBuffer dW,
        int rows,
        int cols,
        int rank,
        int iterations,
        EncoderBuffer dUBits,
        EncoderBuffer dVtBits,
        EncoderBuffer dH,
        EncoderBuffer dG,
        EncoderBuffer dEll)
    {
        if (iterations <= 0) return;

        PrepareUnitEll(rank > 6144 ? Math.Max(rank, Math.Max(rows, cols)) : rank);

        int uStrideU32 = ((rank + 63) >> 6) * 2;
        ulong uBitsBytes = (ulong)rows * (ulong)uStrideU32 * sizeof(uint);
        ulong vtBitsBytes = (ulong)cols * (ulong)uStrideU32 * sizeof(uint);
        ulong hBytes = (ulong)rows * sizeof(float);
        ulong gBytes = (ulong)cols * sizeof(float);

        var dAltUBits = RentBuffer(uBitsBytes);
        var dAltVtBits = RentBuffer(vtBitsBytes);
        var dAltH = RentBuffer(hBytes);
        var dAltG = RentBuffer(gBytes);

        var dA = RentBuffer((ulong)rows * (ulong)rank * sizeof(float));
        var dBt = RentBuffer((ulong)cols * (ulong)rank * sizeof(float));
        var dTarget = RentBuffer((ulong)Math.Max(rows, cols) * (ulong)rank * sizeof(float));
        var dGram = RentBuffer((ulong)rank * (ulong)rank * sizeof(float));
        var dBalance = RentBuffer(256UL);
        var dHQ = RentBuffer(hBytes);
        var dGQ = RentBuffer(gBytes);
        var dEllQ = RentBuffer((ulong)rank * sizeof(float));

        int numGroupsX = (cols + 63) / 64;
        int numGroupsY = (rows + 63) / 64;
        int numErrGroups = checked(numGroupsX * numGroupsY);
        var dErrPartials = RentBuffer((ulong)numErrGroups * sizeof(float));
        float[] errPartialsHost = new float[numErrGroups];

        EncoderBuffer? dScratchProd = null;
        if (rank > 6144)
            dScratchProd = RentBuffer((ulong)Math.Max(rows, cols) * (ulong)rank * sizeof(float));

        EncoderBuffer bestUBits = dUBits;
        EncoderBuffer bestVtBits = dVtBits;
        EncoderBuffer bestH = dH;
        EncoderBuffer bestG = dG;

        EncoderBuffer candUBits = dAltUBits;
        EncoderBuffer candVtBits = dAltVtBits;
        EncoderBuffer candH = dAltH;
        EncoderBuffer candG = dAltG;

        try
        {
            BeginBatch();
            DispatchBuildQuantizedFactorsInBatch(bestUBits, bestVtBits, bestH, bestG, dEll, dBalance, dHQ, dGQ, dEllQ, dA, dBt, rows, cols, rank, uStrideU32);
            DispatchFusedFrobeniusErrorSqInBatch(dA, dBt, dW, dErrPartials, rows, cols, rank, numGroupsX, numGroupsY);
            EndBatch(wait: true);

            double bestErrSq = SumPartialsHost(dErrPartials, errPartialsHost);

            for (int iter = 0; iter < iterations; iter++)
            {
                if (rank <= 6144)
                {
                    BeginBatch();

                    // Copy current best state into candidate buffers inside the same batch before in-place ADMM updates.
                    CopyInBatch(candUBits, 0, bestUBits, 0, uBitsBytes);
                    CopyInBatch(candVtBits, 0, bestVtBits, 0, vtBitsBytes);
                    CopyInBatch(candH, 0, bestH, 0, hBytes);
                    CopyInBatch(candG, 0, bestG, 0, gBytes);

                    // 1. Build Bt and update (U_bits, H)
                    DispatchBuildScaledSignMatrixInBatch(candVtBits, candG, dEll, dBt, cols, rank, uStrideU32);
                    GemmStridedInBatch(dW, dBt, dTarget, rows, rank, cols);
                    GemmStridedInBatch(dBt, dBt, dGram, rank, rank, cols, transA: true);
                    DispatchAdmmCoordDescentInBatch(dGram, dTarget, candUBits, candH, rows, rank, uStrideU32);

                    // 2. Build A and update (Vt_bits, G)
                    DispatchBuildScaledSignMatrixInBatch(candUBits, candH, dEll, dA, rows, rank, uStrideU32);
                    GemmStridedInBatch(dW, dA, dTarget, cols, rank, rows, transA: true);
                    GemmStridedInBatch(dA, dA, dGram, rank, rank, rows, transA: true);
                    DispatchAdmmCoordDescentInBatch(dGram, dTarget, candVtBits, candG, cols, rank, uStrideU32);

                    // 3. Evaluate candidate FP16-balanced reconstruction error on GPU
                    DispatchBuildQuantizedFactorsInBatch(candUBits, candVtBits, candH, candG, dEll, dBalance, dHQ, dGQ, dEllQ, dA, dBt, rows, cols, rank, uStrideU32);
                    DispatchFusedFrobeniusErrorSqInBatch(dA, dBt, dW, dErrPartials, rows, cols, rank, numGroupsX, numGroupsY);

                    EndBatch(wait: true);
                }
                else
                {
                    BeginBatch();
                    CopyInBatch(candUBits, 0, bestUBits, 0, uBitsBytes);
                    CopyInBatch(candVtBits, 0, bestVtBits, 0, vtBitsBytes);
                    CopyInBatch(candH, 0, bestH, 0, hBytes);
                    CopyInBatch(candG, 0, bestG, 0, gBytes);
                    DispatchBuildScaledSignMatrixInBatch(candVtBits, candG, dEll, dBt, cols, rank, uStrideU32);
                    GemmStridedInBatch(dW, dBt, dTarget, rows, rank, cols);
                    GemmStridedInBatch(dBt, dBt, dGram, rank, rank, cols, transA: true);
                    EndBatch(wait: true);

                    RunAdmmGlobalTiled(dGram, dTarget, candUBits, candH, dA, dScratchProd!, rows, rank, uStrideU32);

                    BeginBatch();
                    DispatchBuildScaledSignMatrixInBatch(candUBits, candH, dEll, dA, rows, rank, uStrideU32);
                    GemmStridedInBatch(dW, dA, dTarget, cols, rank, rows, transA: true);
                    GemmStridedInBatch(dA, dA, dGram, rank, rank, rows, transA: true);
                    EndBatch(wait: true);

                    RunAdmmGlobalTiled(dGram, dTarget, candVtBits, candG, dBt, dScratchProd!, cols, rank, uStrideU32);

                    BeginBatch();
                    DispatchBuildQuantizedFactorsInBatch(candUBits, candVtBits, candH, candG, dEll, dBalance, dHQ, dGQ, dEllQ, dA, dBt, rows, cols, rank, uStrideU32);
                    DispatchFusedFrobeniusErrorSqInBatch(dA, dBt, dW, dErrPartials, rows, cols, rank, numGroupsX, numGroupsY);
                    EndBatch(wait: true);
                }

                double candErrSq = SumPartialsHost(dErrPartials, errPartialsHost);
                if (candErrSq < bestErrSq)
                {
                    bestErrSq = candErrSq;
                    (bestUBits, candUBits) = (candUBits, bestUBits);
                    (bestVtBits, candVtBits) = (candVtBits, bestVtBits);
                    (bestH, candH) = (candH, bestH);
                    (bestG, candG) = (candG, bestG);
                }
                else
                {
                    break;
                }
            }

            if (!ReferenceEquals(bestUBits, dUBits))
            {
                BeginBatch();
                CopyInBatch(dUBits, 0, bestUBits, 0, uBitsBytes);
                CopyInBatch(dVtBits, 0, bestVtBits, 0, vtBitsBytes);
                CopyInBatch(dH, 0, bestH, 0, hBytes);
                CopyInBatch(dG, 0, bestG, 0, gBytes);
                EndBatch(wait: true);
            }
        }
        finally
        {
            if (_batchOpen)
                AbortBatch();
            ReturnBuffer(dAltUBits);
            ReturnBuffer(dAltVtBits);
            ReturnBuffer(dAltH);
            ReturnBuffer(dAltG);
            ReturnBuffer(dA);
            ReturnBuffer(dBt);
            ReturnBuffer(dTarget);
            ReturnBuffer(dGram);
            ReturnBuffer(dBalance);
            ReturnBuffer(dHQ);
            ReturnBuffer(dGQ);
            ReturnBuffer(dEllQ);
            ReturnBuffer(dErrPartials);
            ReturnBuffer(dScratchProd);
        }
    }

    public double FusedFrobeniusErrorSq(
        EncoderBuffer dW,
        EncoderBuffer dA,
        EncoderBuffer dBt,
        int rows,
        int cols,
        int rank)
    {
        int numGroupsX = (cols + 63) / 64;
        int numGroupsY = (rows + 63) / 64;
        int numErrGroups = checked(numGroupsX * numGroupsY);
        var dErrPartials = RentBuffer((ulong)numErrGroups * sizeof(float));
        float[] errPartialsHost = new float[numErrGroups];
        try
        {
            BeginBatch();
            DispatchFusedFrobeniusErrorSqInBatch(dA, dBt, dW, dErrPartials, rows, cols, rank, numGroupsX, numGroupsY);
            EndBatch(wait: true);
            return SumPartialsHost(dErrPartials, errPartialsHost);
        }
        finally
        {
            ReturnBuffer(dErrPartials);
        }
    }

    public void BuildScaledFactorsFromBits(
        EncoderBuffer dUBits,
        EncoderBuffer dVtBits,
        EncoderBuffer dH,
        EncoderBuffer dG,
        EncoderBuffer dEll,
        EncoderBuffer dAOut,
        EncoderBuffer dBtOut,
        int rows,
        int cols,
        int rank)
    {
        PrepareUnitEll(rank > 6144 ? Math.Max(rank, Math.Max(rows, cols)) : rank);
        int uStrideU32 = ((rank + 63) >> 6) * 2;
        BeginBatch();
        DispatchBuildScaledSignMatrixInBatch(dUBits, dH, dEll, dAOut, rows, rank, uStrideU32);
        DispatchBuildScaledSignMatrixInBatch(dVtBits, dG, _unitEllBuf!, dBtOut, cols, rank, uStrideU32);
        EndBatch(wait: true);
    }

    public void TransposePackBits(EncoderBuffer dVtBits, EncoderBuffer dVBits, int cols, int rank, int uStrideU32, int vStrideU32)
    {
        BeginBatch();
        UseSrv(dVtBits);
        UseUav(dVBits);
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigTransposePackBits);
        cmd.SetPipelineState(_pipes.PsoTransposePackBits);
        uint* p = stackalloc uint[4];
        p[0] = (uint)cols;
        p[1] = (uint)rank;
        p[2] = (uint)uStrideU32;
        p[3] = (uint)vStrideU32;
        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, dVtBits.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(2, dVBits.GpuAddress);
        uint totalWords = (uint)(rank * vStrideU32);
        cmd.Dispatch(Math.Max(1u, (totalWords + 255u) / 256u), 1, 1);
        EndBatch(wait: true);
    }

    private double SumPartialsHost(EncoderBuffer dPartials, float[] host)
    {
        DownloadFloats(dPartials, host);
        double sum = 0.0;
        for (int i = 0; i < host.Length; i++)
            sum += host[i];
        return sum;
    }

    private void DispatchBuildScaledSignMatrixInBatch(
        EncoderBuffer dBits,
        EncoderBuffer dScaleN,
        EncoderBuffer dScaleRank,
        EncoderBuffer dOutMat,
        int n,
        int rank,
        int strideU32)
    {
        UseSrv(dBits);
        UseSrv(dScaleN);
        UseSrv(dScaleRank);
        UseUav(dOutMat);
        uint total = (uint)(n * rank);
        uint groups = Math.Max(1u, Math.Min((total + 255u) / 256u, MaxGrid1DGroups));
        uint stride = groups * 256u;
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigBuildScaledSign);
        cmd.SetPipelineState(_pipes.PsoBuildScaledSign);
        uint* p = stackalloc uint[4];
        p[0] = (uint)n;
        p[1] = (uint)rank;
        p[2] = (uint)strideU32;
        p[3] = stride;
        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, dBits.GpuAddress);
        cmd.SetComputeRootShaderResourceView(2, dScaleN.GpuAddress);
        cmd.SetComputeRootShaderResourceView(3, dScaleRank.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(4, dOutMat.GpuAddress);
        cmd.Dispatch(groups, 1, 1);
    }

    private void DispatchAdmmCoordDescentInBatch(
        EncoderBuffer dGram,
        EncoderBuffer dTarget,
        EncoderBuffer dBits,
        EncoderBuffer dScales,
        int n,
        int rank,
        int strideU32)
    {
        if (rank > 6144)
            throw new ArgumentOutOfRangeException(nameof(rank), rank, "DispatchAdmmCoordDescentInBatch supports rank <= 6144; use RunAdmmGlobalTiled for rank > 6144.");

        UseSrv(dGram);
        UseSrv(dTarget);
        UseUav(dBits);
        UseUav(dScales);
        var cmd = _device.CommandList;

        cmd.SetComputeRootSignature(_pipes.SigAdmmShared);
        cmd.SetPipelineState(rank <= 2048 ? _pipes.PsoAdmm2048 : _pipes.PsoAdmm6144);

        uint* p = stackalloc uint[3];
        p[0] = (uint)n;
        p[1] = (uint)rank;
        p[2] = (uint)strideU32;
        cmd.SetComputeRoot32BitConstants(0, 3, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, dGram.GpuAddress);
        cmd.SetComputeRootShaderResourceView(2, dTarget.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(3, dBits.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(4, dScales.GpuAddress);
        uint gridX = Math.Min((uint)n, 65535u);
        uint gridY = ((uint)n + 65534u) / 65535u;
        cmd.Dispatch(gridX, gridY, 1);
    }

    private void RunAdmmGlobalTiled(
        EncoderBuffer dGram,
        EncoderBuffer dTarget,
        EncoderBuffer dBits,
        EncoderBuffer dScales,
        EncoderBuffer dTempSigns,
        EncoderBuffer dScratchProd,
        int n,
        int rank,
        int strideU32)
    {
        if (_unitEllBuf == null || _unitEllCapacity < Math.Max(n, rank))
            throw new InvalidOperationException($"PrepareUnitEll({Math.Max(n, rank)}) must be called before RunAdmmGlobalTiled.");

        const int TileK = 4096;
        const int RowChunk = 512;
        const int ChunksPerBatch = 4;

        for (int kStart = 0; kStart < rank; kStart += TileK)
        {
            int kCount = Math.Min(TileK, rank - kStart);
            BeginBatch();
            DispatchBuildScaledSignMatrixInBatch(dBits, _unitEllBuf, _unitEllBuf, dTempSigns, n, rank, strideU32);
            GemmStridedInBatch(
                dTempSigns, dGram, dScratchProd,
                m: n, n: kCount, k: rank,
                lda: rank, ldb: rank, ldc: rank,
                offA: 0, offB: kStart, offC: kStart);
            EndBatch(wait: true);

            for (int rowBase = 0; rowBase < n; rowBase += RowChunk * ChunksPerBatch)
            {
                int batchEnd = Math.Min(n, rowBase + RowChunk * ChunksPerBatch);
                BeginBatch();
                for (int rowOffset = rowBase; rowOffset < batchEnd; rowOffset += RowChunk)
                {
                    int rowCount = Math.Min(RowChunk, n - rowOffset);
                    DispatchAdmmGlobalKernelInBatch(
                        dGram, dTarget, dBits, dScales, dScratchProd,
                        n, rank, strideU32, rowOffset, rowCount, kStart, kCount, mode: 0u);
                }
                EndBatch(wait: true);
            }
        }

        // Recompute exact S * Gram once more across updated bits, then update scales and sign flip.
        BeginBatch();
        DispatchBuildScaledSignMatrixInBatch(dBits, _unitEllBuf, _unitEllBuf, dTempSigns, n, rank, strideU32);
        GemmStridedInBatch(dTempSigns, dGram, dScratchProd, n, rank, rank);
        EndBatch(wait: true);

        for (int rowBase = 0; rowBase < n; rowBase += RowChunk * ChunksPerBatch)
        {
            int batchEnd = Math.Min(n, rowBase + RowChunk * ChunksPerBatch);
            BeginBatch();
            for (int rowOffset = rowBase; rowOffset < batchEnd; rowOffset += RowChunk)
            {
                int rowCount = Math.Min(RowChunk, n - rowOffset);
                DispatchAdmmGlobalKernelInBatch(
                    dGram, dTarget, dBits, dScales, dScratchProd,
                    n, rank, strideU32, rowOffset, rowCount, 0, rank, mode: 1u);
            }
            EndBatch(wait: true);
        }
    }

    private void DispatchAdmmGlobalKernelInBatch(
        EncoderBuffer dGram,
        EncoderBuffer dTarget,
        EncoderBuffer dBits,
        EncoderBuffer dScales,
        EncoderBuffer dScratchProd,
        int n,
        int rank,
        int strideU32,
        int rowOffset,
        int rowCount,
        int kStart,
        int kCount,
        uint mode)
    {
        UseSrv(dGram);
        UseSrv(dTarget);
        UseUav(dBits);
        UseUav(dScales);
        UseUav(dScratchProd);
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigAdmmGlobal);
        cmd.SetPipelineState(_pipes.PsoAdmmGlobal);

        uint* p = stackalloc uint[7];
        p[0] = (uint)n;
        p[1] = (uint)rank;
        p[2] = (uint)strideU32;
        p[3] = (uint)rowOffset;
        p[4] = (uint)kStart;
        p[5] = (uint)kCount;
        p[6] = mode;
        cmd.SetComputeRoot32BitConstants(0, 7, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, dGram.GpuAddress);
        cmd.SetComputeRootShaderResourceView(2, dTarget.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(3, dBits.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(4, dScales.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(5, dScratchProd.GpuAddress);
        uint gridX = Math.Min((uint)rowCount, 65535u);
        uint gridY = ((uint)rowCount + 65534u) / 65535u;
        cmd.Dispatch(gridX, gridY, 1);
    }

    private void DispatchBuildQuantizedFactorsInBatch(
        EncoderBuffer dUBits,
        EncoderBuffer dVtBits,
        EncoderBuffer dH,
        EncoderBuffer dG,
        EncoderBuffer dEll,
        EncoderBuffer dBalance,
        EncoderBuffer dHQ,
        EncoderBuffer dGQ,
        EncoderBuffer dEllQ,
        EncoderBuffer dAq,
        EncoderBuffer dBtq,
        int rows,
        int cols,
        int rank,
        int uStrideU32)
    {
        UseSrv(dH);
        UseSrv(dG);
        UseSrv(dEll);
        UseUav(dBalance);
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigComputeBalance);
        cmd.SetPipelineState(_pipes.PsoComputeBalance);
        uint* bp = stackalloc uint[3];
        bp[0] = (uint)rows;
        bp[1] = (uint)cols;
        bp[2] = (uint)rank;
        cmd.SetComputeRoot32BitConstants(0, 3, (IntPtr)bp, 0);
        cmd.SetComputeRootShaderResourceView(1, dH.GpuAddress);
        cmd.SetComputeRootShaderResourceView(2, dG.GpuAddress);
        cmd.SetComputeRootShaderResourceView(3, dEll.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(4, dBalance.GpuAddress);
        cmd.Dispatch(1, 1, 1);

        DispatchQuantizeScalesFp16InBatch(dH, dBalance, dHQ, rows, 0u);
        DispatchQuantizeScalesFp16InBatch(dG, dBalance, dGQ, cols, 1u);
        DispatchQuantizeScalesFp16InBatch(dEll, dBalance, dEllQ, rank, 2u);

        DispatchBuildScaledSignMatrixInBatch(dUBits, dHQ, dEllQ, dAq, rows, rank, uStrideU32);
        // Btq uses gQ directly (ell is folded into Aq, matching PackWithBalancedScales & Dequantize).
        // Create unit ell for Btq via dG scaled with unit latent scales? Wait:
        // No! Notice in LittleBit2Path: W_hat = diag(h) * U_sign * diag(ell) * V_sign^T * diag(g).
        // Therefore A_q [i, k] = hQ[i] * ellQ[k] * U_sign[i, k] and Bt_q [j, k] = gQ[j] * V_sign_T[j, k]!
        // We pass a unit scale or handle it directly: use dBalance? Wait: let's add a tiny unit buffer or pass dGQ with unitEll!
        DispatchBuildBtUnscaledInBatch(dVtBits, dGQ, dBtq, cols, rank, uStrideU32);
    }

    private void DispatchBuildBtUnscaledInBatch(
        EncoderBuffer dVtBits,
        EncoderBuffer dGQ,
        EncoderBuffer dBtq,
        int cols,
        int rank,
        int uStrideU32)
    {
        if (_unitEllBuf == null || _unitEllCapacity < rank)
            throw new InvalidOperationException($"PrepareUnitEll({rank}) must be called before BeginBatch().");
        DispatchBuildScaledSignMatrixInBatch(dVtBits, dGQ, _unitEllBuf, dBtq, cols, rank, uStrideU32);
    }

    private EncoderBuffer? _unitEllBuf;
    private int _unitEllCapacity;

    public void PrepareUnitEll(int rank)
    {
        if (_unitEllBuf != null && _unitEllCapacity >= rank) return;
        EnsureNoBatchOpen();
        ReturnBuffer(_unitEllBuf);
        int cap = Math.Max(rank, 256);
        float[] ones = new float[cap];
        Array.Fill(ones, 1.0f);
        _unitEllBuf = UploadFloats(ones);
        _unitEllCapacity = cap;
    }

    private void DispatchQuantizeScalesFp16InBatch(EncoderBuffer src, EncoderBuffer dBalance, EncoderBuffer dst, int len, uint balIdx)
    {
        UseSrv(src);
        UseSrv(dBalance);
        UseUav(dst);
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigQuantizeScales);
        cmd.SetPipelineState(_pipes.PsoQuantizeScales);
        uint* p = stackalloc uint[2];
        p[0] = (uint)len;
        p[1] = balIdx;
        cmd.SetComputeRoot32BitConstants(0, 2, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, src.GpuAddress);
        cmd.SetComputeRootShaderResourceView(2, dBalance.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(3, dst.GpuAddress);
        cmd.Dispatch((uint)((len + 255) / 256), 1, 1);
    }

    private void DispatchFusedFrobeniusErrorSqInBatch(
        EncoderBuffer dA,
        EncoderBuffer dBt,
        EncoderBuffer dW,
        EncoderBuffer dPartialSums,
        int rows,
        int cols,
        int rank,
        int numGroupsX,
        int numGroupsY)
    {
        UseSrv(dA);
        UseSrv(dBt);
        UseSrv(dW);
        UseUav(dPartialSums);
        var cmd = _device.CommandList;
        cmd.SetComputeRootSignature(_pipes.SigFusedFrobErr);
        cmd.SetPipelineState(_pipes.PsoFusedFrobErr);
        uint* p = stackalloc uint[4];
        p[0] = (uint)rows;
        p[1] = (uint)cols;
        p[2] = (uint)rank;
        p[3] = (uint)numGroupsX;
        cmd.SetComputeRoot32BitConstants(0, 4, (IntPtr)p, 0);
        cmd.SetComputeRootShaderResourceView(1, dA.GpuAddress);
        cmd.SetComputeRootShaderResourceView(2, dBt.GpuAddress);
        cmd.SetComputeRootShaderResourceView(3, dW.GpuAddress);
        cmd.SetComputeRootUnorderedAccessView(4, dPartialSums.GpuAddress);
        cmd.Dispatch((uint)numGroupsX, (uint)numGroupsY, 1);
    }

    internal sealed class EncoderBuffer : IDisposable
    {
        public ID3D12Resource Resource { get; }
        public ulong ByteLength { get; }
        public ulong GpuAddress => Resource.GPUVirtualAddress;
        internal ResourceStates CurrentState { get; set; } = ResourceStates.Common;
        internal bool NeedsUavBarrier { get; set; }

        public EncoderBuffer(ID3D12Resource resource, ulong byteLength)
        {
            Resource = resource;
            ByteLength = byteLength;
        }

        public void Dispose()
        {
            if (Resource.NativePointer != IntPtr.Zero)
                Resource.Dispose();
        }
    }

    private sealed class EncoderPipelines : IDisposable
    {
        private bool _disposed;
        public readonly ID3D12RootSignature SigZeroU32;
        public readonly ID3D12PipelineState PsoZeroU32;

        public readonly ID3D12RootSignature SigColScaleStrided;
        public readonly ID3D12PipelineState PsoColScaleStrided;

        public readonly ID3D12RootSignature SigGemmStrided;
        public readonly ID3D12PipelineState PsoGemmStrided64;
        public readonly ID3D12PipelineState PsoGemmStrided32;

        public readonly ID3D12RootSignature SigMaxDiag;
        public readonly ID3D12PipelineState PsoMaxDiag;

        public readonly ID3D12RootSignature SigApplyShift;
        public readonly ID3D12PipelineState PsoApplyShift;

        public readonly ID3D12RootSignature SigZeroLowerTri;
        public readonly ID3D12PipelineState PsoZeroLowerTri;

        public readonly ID3D12RootSignature SigCopySubmatrix;
        public readonly ID3D12PipelineState PsoCopySubmatrix;

        public readonly ID3D12RootSignature SigCholeskyBlock;
        public readonly ID3D12PipelineState PsoCholeskyBlock;

        public readonly ID3D12RootSignature SigMgs2Dots;
        public readonly ID3D12PipelineState PsoMgs2Dots;

        public readonly ID3D12RootSignature SigMgs2Axpy;
        public readonly ID3D12PipelineState PsoMgs2Axpy;

        public readonly ID3D12RootSignature SigMgs2Norm;
        public readonly ID3D12PipelineState PsoMgs2Norm;

        public readonly ID3D12RootSignature SigMgs2Inject;
        public readonly ID3D12PipelineState PsoMgs2Inject;

        public readonly ID3D12RootSignature SigItqSign;
        public readonly ID3D12PipelineState PsoItqSign;

        public readonly ID3D12RootSignature SigPolarReduce;
        public readonly ID3D12PipelineState PsoPolarReduce;

        public readonly ID3D12RootSignature SigPolarInvScale;
        public readonly ID3D12PipelineState PsoPolarInvScale;

        public readonly ID3D12RootSignature SigPolarTransposeScale;
        public readonly ID3D12PipelineState PsoPolarTransposeScale;

        public readonly ID3D12RootSignature SigNewtonSchulzPrepStrided;
        public readonly ID3D12PipelineState PsoNewtonSchulzPrepStrided;

        public readonly ID3D12RootSignature SigQdwhBuildAugmentedB;
        public readonly ID3D12PipelineState PsoQdwhBuildAugmentedB;

        public readonly ID3D12RootSignature SigScaleF32InPlace;
        public readonly ID3D12PipelineState PsoScaleF32InPlace;

        public readonly ID3D12RootSignature SigPolarCheckGram;
        public readonly ID3D12PipelineState PsoPolarCheckGram;

        public readonly ID3D12RootSignature SigPackSignBits;
        public readonly ID3D12PipelineState PsoPackSignBits;

        public readonly ID3D12RootSignature SigInitInvSqrt;
        public readonly ID3D12PipelineState PsoInitInvSqrt;

        public readonly ID3D12RootSignature SigAbsGemvNormal;
        public readonly ID3D12PipelineState PsoAbsGemvNormal;

        public readonly ID3D12RootSignature SigAbsGemvTrans;
        public readonly ID3D12PipelineState PsoAbsGemvTrans;

        public readonly ID3D12RootSignature SigReduceCols;
        public readonly ID3D12PipelineState PsoReduceCols;

        public readonly ID3D12RootSignature SigVecNormalize;
        public readonly ID3D12PipelineState PsoVecNormalize;

        public readonly ID3D12RootSignature SigVecNormPartials;
        public readonly ID3D12PipelineState PsoVecNormPartials;

        public readonly ID3D12RootSignature SigVecNormFinalize;
        public readonly ID3D12PipelineState PsoVecNormFinalize;

        public readonly ID3D12RootSignature SigVecScaleByInvNorm;
        public readonly ID3D12PipelineState PsoVecScaleByInvNorm;

        public readonly ID3D12RootSignature SigDotAndScale;
        public readonly ID3D12PipelineState PsoDotAndScale;

        public readonly ID3D12RootSignature SigVecMul;
        public readonly ID3D12PipelineState PsoVecMul;

        public readonly ID3D12RootSignature SigBuildScaledSign;
        public readonly ID3D12PipelineState PsoBuildScaledSign;

        public readonly ID3D12RootSignature SigAdmmShared;
        public readonly ID3D12PipelineState PsoAdmm2048;
        public readonly ID3D12PipelineState PsoAdmm6144;

        public readonly ID3D12RootSignature SigAdmmGlobal;
        public readonly ID3D12PipelineState PsoAdmmGlobal;

        public readonly ID3D12RootSignature SigComputeBalance;
        public readonly ID3D12PipelineState PsoComputeBalance;

        public readonly ID3D12RootSignature SigQuantizeScales;
        public readonly ID3D12PipelineState PsoQuantizeScales;

        public readonly ID3D12RootSignature SigTransposePackBits;
        public readonly ID3D12PipelineState PsoTransposePackBits;

        public readonly ID3D12RootSignature SigFusedFrobErr;
        public readonly ID3D12PipelineState PsoFusedFrobErr;

        public readonly ID3D12RootSignature SigSumSquares;
        public readonly ID3D12PipelineState PsoSumSquares;

        private readonly List<IDisposable> _owned = new();

        public EncoderPipelines(D3D12ComputeDevice dev)
        {
            (SigZeroU32, PsoZeroU32) = Create(dev, EncoderGpuShaders.ZeroU32, 2, 0, 1);
            (SigColScaleStrided, PsoColScaleStrided) = Create(dev, EncoderGpuShaders.ColScaleStridedF32, 3, 1, 1);

            SigGemmStrided = MakeSig(dev, 13, 2, 1);
            PsoGemmStrided64 = MakePso(dev, SigGemmStrided, EncoderGpuShaders.TiledGemmStrided64);
            PsoGemmStrided32 = MakePso(dev, SigGemmStrided, EncoderGpuShaders.TiledGemmStrided32);

            (SigMaxDiag, PsoMaxDiag) = Create(dev, EncoderGpuShaders.MaxDiagF32, 2, 1, 1);
            (SigApplyShift, PsoApplyShift) = Create(dev, EncoderGpuShaders.ApplyShiftDiagonal, 3, 0, 1);
            (SigZeroLowerTri, PsoZeroLowerTri) = Create(dev, EncoderGpuShaders.ZeroLowerTriangle, 3, 0, 1);
            (SigCopySubmatrix, PsoCopySubmatrix) = Create(dev, EncoderGpuShaders.CopySubmatrixF32, 7, 1, 1);
            (SigCholeskyBlock, PsoCholeskyBlock) = Create(dev, EncoderGpuShaders.CholeskyDiagBlock32, 5, 2, 3);
            (SigMgs2Dots, PsoMgs2Dots) = Create(dev, EncoderGpuShaders.Mgs2Dots, 3, 1, 1);
            (SigMgs2Axpy, PsoMgs2Axpy) = Create(dev, EncoderGpuShaders.Mgs2Axpy, 4, 1, 2);
            (SigMgs2Norm, PsoMgs2Norm) = Create(dev, EncoderGpuShaders.Mgs2NormAndScale, 4, 0, 3);
            (SigMgs2Inject, PsoMgs2Inject) = Create(dev, EncoderGpuShaders.Mgs2InjectCanonical, 4, 0, 1);

            (SigItqSign, PsoItqSign) = Create(dev, EncoderGpuShaders.ItqSignAndDiffCount, 3, 1, 2);
            (SigPolarReduce, PsoPolarReduce) = Create(dev, EncoderGpuShaders.PolarRowColAbsReduce, 1, 1, 4);
            (SigPolarInvScale, PsoPolarInvScale) = Create(dev, EncoderGpuShaders.PolarComputeInvScale, 1, 3, 2);
            (SigPolarTransposeScale, PsoPolarTransposeScale) = Create(dev, EncoderGpuShaders.PolarTransposeScale, 1, 2, 1);
            (SigNewtonSchulzPrepStrided, PsoNewtonSchulzPrepStrided) = Create(dev, EncoderGpuShaders.NewtonSchulzPrepStrided, 2, 0, 1);
            (SigQdwhBuildAugmentedB, PsoQdwhBuildAugmentedB) = Create(dev, EncoderGpuShaders.QdwhBuildAugmentedB, 3, 1, 1);
            (SigScaleF32InPlace, PsoScaleF32InPlace) = Create(dev, EncoderGpuShaders.ScaleF32InPlace, 3, 0, 1);
            (SigPolarCheckGram, PsoPolarCheckGram) = Create(dev, EncoderGpuShaders.PolarCheckGramError, 2, 1, 1);

            (SigPackSignBits, PsoPackSignBits) = Create(dev, EncoderGpuShaders.PackRowMajorSignBits, 4, 1, 1);
            (SigInitInvSqrt, PsoInitInvSqrt) = Create(dev, EncoderGpuShaders.InitInvSqrt, 1, 0, 1);
            (SigAbsGemvNormal, PsoAbsGemvNormal) = Create(dev, EncoderGpuShaders.AbsGemvNormal, 2, 2, 1);
            (SigAbsGemvTrans, PsoAbsGemvTrans) = Create(dev, EncoderGpuShaders.AbsGemvTranspose, 3, 2, 1);
            (SigReduceCols, PsoReduceCols) = Create(dev, EncoderGpuShaders.ReduceColsPartials, 2, 1, 1);
            (SigVecNormalize, PsoVecNormalize) = Create(dev, EncoderGpuShaders.VecNormalizeScale, 1, 0, 2);
            (SigVecNormPartials, PsoVecNormPartials) = Create(dev, EncoderGpuShaders.VecNormPartials, 2, 1, 1);
            (SigVecNormFinalize, PsoVecNormFinalize) = Create(dev, EncoderGpuShaders.VecNormFinalize, 1, 0, 2);
            (SigVecScaleByInvNorm, PsoVecScaleByInvNorm) = Create(dev, EncoderGpuShaders.VecScaleByInvNorm, 2, 1, 1);
            (SigDotAndScale, PsoDotAndScale) = Create(dev, EncoderGpuShaders.DotAndScaleDualSvid, 2, 1, 2);
            (SigVecMul, PsoVecMul) = Create(dev, EncoderGpuShaders.VecMulF32, 1, 2, 1);

            (SigBuildScaledSign, PsoBuildScaledSign) = Create(dev, EncoderGpuShaders.BuildScaledSignMatrix, 4, 3, 1);

            SigAdmmShared = MakeSig(dev, 3, 2, 2);
            PsoAdmm2048 = MakePso(dev, SigAdmmShared, EncoderGpuShaders.CreateAdmmCoordDescentShader(2048));
            PsoAdmm6144 = MakePso(dev, SigAdmmShared, EncoderGpuShaders.CreateAdmmCoordDescentShader(6144));
            (SigAdmmGlobal, PsoAdmmGlobal) = Create(dev, EncoderGpuShaders.AdmmCoordDescentGlobal, 7, 2, 3);

            (SigComputeBalance, PsoComputeBalance) = Create(dev, EncoderGpuShaders.ComputeScaleBalanceFactors, 3, 3, 1);
            (SigQuantizeScales, PsoQuantizeScales) = Create(dev, EncoderGpuShaders.QuantizeScalesFp16, 2, 2, 1);
            (SigTransposePackBits, PsoTransposePackBits) = Create(dev, EncoderGpuShaders.TransposePackBits, 4, 1, 1);
            (SigFusedFrobErr, PsoFusedFrobErr) = Create(dev, EncoderGpuShaders.FusedFrobeniusErrorSq, 4, 3, 1);
            (SigSumSquares, PsoSumSquares) = Create(dev, EncoderGpuShaders.SumSquaresF32, 2, 1, 1);
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            for (int i = 0; i < _owned.Count; i++)
            {
                try
                {
                    _owned[i].Dispose();
                }
                catch (Exception ex) when (ex is SharpGenException or COMException or ObjectDisposedException)
                {
                    Debug.WriteLine($"EncoderPipelines resource dispose ignored: {ex.Message}");
                }
            }
            _owned.Clear();
        }

        private (ID3D12RootSignature Sig, ID3D12PipelineState Pso) Create(
            D3D12ComputeDevice dev,
            string hlsl,
            int numConstants,
            int numSrvs,
            int numUavs)
        {
            var sig = MakeSig(dev, numConstants, numSrvs, numUavs);
            var pso = MakePso(dev, sig, hlsl);
            return (sig, pso);
        }

        private ID3D12RootSignature MakeSig(D3D12ComputeDevice dev, int numConstants, int numSrvs, int numUavs)
        {
            var list = new List<RootParameter>(1 + numSrvs + numUavs)
            {
                new(new RootConstants(0, 0, (uint)numConstants), ShaderVisibility.All)
            };
            for (uint t = 0; t < (uint)numSrvs; t++)
                list.Add(new RootParameter(RootParameterType.ShaderResourceView, new RootDescriptor(t, 0), ShaderVisibility.All));
            for (uint u = 0; u < (uint)numUavs; u++)
                list.Add(new RootParameter(RootParameterType.UnorderedAccessView, new RootDescriptor(u, 0), ShaderVisibility.All));

            var sig = dev.CreateRootSignature(new RootSignatureDescription(RootSignatureFlags.None, list.ToArray()));
            _owned.Add(sig);
            return sig;
        }

        private ID3D12PipelineState MakePso(D3D12ComputeDevice dev, ID3D12RootSignature sig, string hlsl)
        {
            var pso = dev.CreatePipelineState(sig, dev.CompileShader(hlsl, "main", "cs_5_0"));
            _owned.Add(pso);
            return pso;
        }
    }
}
