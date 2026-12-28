namespace Glacier.LittleBit.Gpu;

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using SharpGen.Runtime;
using Vortice.D3DCompiler;
using Vortice.Direct3D;
using Vortice.Direct3D12;
using Vortice.DXGI;

/// <summary>
/// Bare-metal Direct3D 12 Compute runtime for NVIDIA (RTX 4060/3060), AMD RDNA APUs (890M/680M), and Intel GPUs.
/// Uses standard <c>cs_5_0</c> compute shaders, double-buffered staging uploads, and default-heap residency.
/// </summary>
public sealed unsafe class D3D12ComputeDevice : IDisposable
{
    private const int StagingSlotCount = 2;
    private const ulong StagingSlotSize = 16UL * 1024 * 1024;

    private static readonly ConcurrentDictionary<string, ReadOnlyMemory<byte>> MemoryShaderCache = new();
    private static readonly string DiskShaderCacheDir = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "GlacierLittleBit",
        "ShaderCache");

    private readonly IDXGIFactory4 _factory;
    private readonly IDXGIAdapter1 _adapter;
    private readonly ID3D12Device _device;
    private readonly ID3D12CommandQueue _queue;
    private readonly ID3D12CommandAllocator _cmdAlloc;
    private readonly ID3D12GraphicsCommandList _cmdList;
    private readonly ID3D12Fence _fence;
    private readonly AutoResetEvent _fenceEvent;
    private ulong _fenceValue;

    private readonly ID3D12Resource _dummyBuffer;
    private readonly ID3D12Resource[] _stagingUploads = new ID3D12Resource[StagingSlotCount];
    private readonly ID3D12CommandAllocator[] _uploadAllocators = new ID3D12CommandAllocator[StagingSlotCount];
    private readonly ID3D12GraphicsCommandList[] _uploadCmdLists = new ID3D12GraphicsCommandList[StagingSlotCount];
    private readonly ulong[] _uploadSlotFences = new ulong[StagingSlotCount];
    private readonly List<IDisposable> _dependentDisposables = new();
    private readonly Lock _dependentLock = new();
    private ID3D12Resource? _readbackBuffer;
    private ulong _readbackCapacity;
    private bool _disposed;

    public GpuDeviceDescriptor Descriptor { get; }
    public ID3D12Device Device => _device;
    public ID3D12CommandQueue Queue => _queue;
    public ID3D12GraphicsCommandList CommandList => _cmdList;
    public ID3D12Resource DummyBuffer => _dummyBuffer;

    public D3D12ComputeDevice(string? deviceQuery = null)
    {
        if (!OperatingSystem.IsWindows())
            throw new PlatformNotSupportedException("Direct3D 12 Compute is supported on Windows.");

        _factory = DXGI.CreateDXGIFactory1<IDXGIFactory4>();
        try
        {
            var adapters = EnumerateAdaptersInternal(_factory);
            if (adapters.Count == 0)
                throw new InvalidOperationException("No hardware Direct3D 12 compute adapters found.");

            int chosenIdx = ResolveAdapterIndex(adapters, deviceQuery);
            (_, IDXGIAdapter1 chosenAdapter, GpuDeviceDescriptor desc) = adapters[chosenIdx];
            _adapter = chosenAdapter;
            Descriptor = desc;

            for (int i = 0; i < adapters.Count; i++)
            {
                if (i != chosenIdx)
                    adapters[i].Adapter.Dispose();
            }

            var hr = D3D12.D3D12CreateDevice(_adapter, FeatureLevel.Level_11_0, out _device!);
            if (!hr.Success || _device == null)
                throw new InvalidOperationException($"Failed to create D3D12 device on '{desc.Name}': {hr}");

            _queue = _device.CreateCommandQueue(new CommandQueueDescription(CommandListType.Compute));
            _cmdAlloc = _device.CreateCommandAllocator(CommandListType.Compute);
            _cmdList = _device.CreateCommandList<ID3D12GraphicsCommandList>(0, CommandListType.Compute, _cmdAlloc);
            _cmdList.Close();

            _fence = _device.CreateFence(0);
            _fenceEvent = new AutoResetEvent(false);

            _dummyBuffer = CreateDefaultBuffer(64 * 1024);
            for (int i = 0; i < StagingSlotCount; i++)
            {
                _stagingUploads[i] = CreateUploadBuffer(StagingSlotSize);
                _uploadAllocators[i] = _device.CreateCommandAllocator(CommandListType.Compute);
                _uploadCmdLists[i] = _device.CreateCommandList<ID3D12GraphicsCommandList>(0, CommandListType.Compute, _uploadAllocators[i]);
                _uploadCmdLists[i].Close();
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    internal void TrackDependentDisposable(IDisposable disposable)
    {
        ArgumentNullException.ThrowIfNull(disposable);
        bool disposeImmediately = false;
        lock (_dependentLock)
        {
            if (_disposed)
                disposeImmediately = true;
            else
                _dependentDisposables.Add(disposable);
        }

        if (disposeImmediately)
            disposable.Dispose();
    }

    public static List<GpuDeviceDescriptor> EnumerateDevices()
    {
        var result = new List<GpuDeviceDescriptor>();
        if (!OperatingSystem.IsWindows()) return result;

        using var factory = DXGI.CreateDXGIFactory1<IDXGIFactory4>();
        var raw = EnumerateAdaptersInternal(factory);
        foreach (var (_, adapter, desc) in raw)
        {
            result.Add(desc);
            adapter.Dispose();
        }
        return result;
    }

    public GpuDeviceDescriptor RefreshDescriptor()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var (budget, usage) = QueryLiveBudget(_adapter, Descriptor.DedicatedVideoMemory);
        return Descriptor with { LiveLocalBudget = budget, LiveLocalUsage = usage };
    }

    public ID3D12Resource CreateDefaultBuffer(ulong sizeInBytes, ResourceFlags flags = ResourceFlags.AllowUnorderedAccess)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ulong allocSize = Math.Max(256UL, (sizeInBytes + 255UL) & ~255UL);
        var desc = ResourceDescription.Buffer(allocSize, flags);
        return _device.CreateCommittedResource(new HeapProperties(HeapType.Default), HeapFlags.None, desc, ResourceStates.Common);
    }

    public ID3D12Resource CreateUploadBuffer(ulong sizeInBytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ulong allocSize = Math.Max(256UL, (sizeInBytes + 255UL) & ~255UL);
        var desc = ResourceDescription.Buffer(allocSize);
        return _device.CreateCommittedResource(new HeapProperties(HeapType.Upload), HeapFlags.None, desc, ResourceStates.GenericRead);
    }

    public ID3D12Resource CreateReadbackBuffer(ulong sizeInBytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ulong allocSize = Math.Max(256UL, (sizeInBytes + 255UL) & ~255UL);
        var desc = ResourceDescription.Buffer(allocSize);
        return _device.CreateCommittedResource(new HeapProperties(HeapType.Readback), HeapFlags.None, desc, ResourceStates.CopyDest);
    }

    public void UploadToDefault(ID3D12Resource defaultBuffer, ReadOnlySpan<byte> hostData, ulong dstOffsetBytes = 0)
    {
        if (hostData.IsEmpty) return;
        fixed (byte* pSrc = hostData)
        {
            UploadToDefault(defaultBuffer, (IntPtr)pSrc, (ulong)hostData.Length, dstOffsetBytes);
        }
    }

    public void UploadToDefault(ID3D12Resource defaultBuffer, IntPtr hostPtr, ulong sizeInBytes, ulong dstOffsetBytes = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (sizeInBytes == 0) return;

        ulong offset = 0;
        byte* src = (byte*)hostPtr;
        int chunkIdx = 0;
        int openCmdSlot = -1;
        ulong lastFence = 0;

        try
        {
            while (offset < sizeInBytes)
            {
                int slot = chunkIdx & 1;
                ulong slotFence = _uploadSlotFences[slot];
                if (slotFence != 0 && _fence.CompletedValue < slotFence)
                    WaitForFenceValue(slotFence);

                ulong chunk = Math.Min(StagingSlotSize, sizeInBytes - offset);

                void* pMapped = null;
                var hr = _stagingUploads[slot].Map(0, null, &pMapped);
                if (!hr.Success || pMapped == null)
                    throw new InvalidOperationException($"Upload buffer Map failed: {hr}");

                Buffer.MemoryCopy(src + offset, pMapped, StagingSlotSize, chunk);
                _stagingUploads[slot].Unmap(0);

                _uploadAllocators[slot].Reset();
                _uploadCmdLists[slot].Reset(_uploadAllocators[slot], null);
                openCmdSlot = slot;

                bool isFirst = chunkIdx == 0;
                bool isLast = offset + chunk >= sizeInBytes;

                if (isFirst)
                    _uploadCmdLists[slot].ResourceBarrierTransition(defaultBuffer, ResourceStates.Common, ResourceStates.CopyDest);

                _uploadCmdLists[slot].CopyBufferRegion(defaultBuffer, dstOffsetBytes + offset, _stagingUploads[slot], 0, chunk);

                if (isLast)
                    _uploadCmdLists[slot].ResourceBarrierTransition(defaultBuffer, ResourceStates.CopyDest, ResourceStates.Common);

                _uploadCmdLists[slot].Close();
                openCmdSlot = -1;
                _queue.ExecuteCommandList(_uploadCmdLists[slot]);

                lastFence = ++_fenceValue;
                _uploadSlotFences[slot] = lastFence;
                _queue.Signal(_fence, lastFence);

                offset += chunk;
                chunkIdx++;
            }

            if (lastFence != 0 && _fence.CompletedValue < lastFence)
                WaitForFenceValue(lastFence);
        }
        catch
        {
            if (openCmdSlot >= 0)
            {
                try { _uploadCmdLists[openCmdSlot].Close(); }
                catch (SharpGenException ex) { Debug.WriteLine($"Upload command list close on abort: {ex.Message}"); }
            }
            if (lastFence != 0 && _fence.CompletedValue < lastFence)
            {
                try { WaitForFenceValue(lastFence); }
                catch (Exception ex) when (ex is SharpGenException or TimeoutException) { Debug.WriteLine($"Upload fence drain on abort: {ex.Message}"); }
            }
            throw;
        }
    }

    public void DownloadFromDefault(ID3D12Resource defaultBuffer, Span<byte> hostDst, ulong srcOffsetBytes = 0)
    {
        if (hostDst.IsEmpty) return;
        fixed (byte* pDst = hostDst)
        {
            DownloadFromDefault(defaultBuffer, (IntPtr)pDst, (ulong)hostDst.Length, srcOffsetBytes);
        }
    }

    public void DownloadFromDefault(ID3D12Resource defaultBuffer, IntPtr hostPtr, ulong sizeInBytes, ulong srcOffsetBytes = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (sizeInBytes == 0) return;

        EnsureReadbackCapacity(sizeInBytes);

        BeginCommands();
        _cmdList.ResourceBarrierTransition(defaultBuffer, ResourceStates.Common, ResourceStates.CopySource);
        _cmdList.CopyBufferRegion(_readbackBuffer!, 0, defaultBuffer, srcOffsetBytes, sizeInBytes);
        _cmdList.ResourceBarrierTransition(defaultBuffer, ResourceStates.CopySource, ResourceStates.Common);
        EndCommandsAndExecute();
        Synchronize();

        void* pMapped = null;
        var hr = _readbackBuffer!.Map(0, null, &pMapped);
        if (!hr.Success || pMapped == null)
            throw new InvalidOperationException($"Readback buffer Map failed: {hr}, reason={_device.DeviceRemovedReason}");

        Buffer.MemoryCopy(pMapped, (void*)hostPtr, sizeInBytes, sizeInBytes);
        _readbackBuffer.Unmap(0);
    }

    public void CopyDefaultToDefault(
        ID3D12Resource dstBuffer,
        ulong dstOffset,
        ID3D12Resource srcBuffer,
        ulong srcOffset,
        ulong byteCount)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (byteCount == 0) return;

        BeginCommands();
        _cmdList.ResourceBarrierTransition(srcBuffer, ResourceStates.Common, ResourceStates.CopySource);
        _cmdList.ResourceBarrierTransition(dstBuffer, ResourceStates.Common, ResourceStates.CopyDest);
        _cmdList.CopyBufferRegion(dstBuffer, dstOffset, srcBuffer, srcOffset, byteCount);
        _cmdList.ResourceBarrierTransition(dstBuffer, ResourceStates.CopyDest, ResourceStates.Common);
        _cmdList.ResourceBarrierTransition(srcBuffer, ResourceStates.CopySource, ResourceStates.Common);
        EndCommandsAndExecute();
        Synchronize();
    }

    public void BeginCommands()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _cmdAlloc.Reset();
        _cmdList.Reset(_cmdAlloc, null);
    }

    public void UavBarrier()
    {
        _cmdList.ResourceBarrierUnorderedAccessView(null!);
    }

    public void EndCommandsAndExecute()
    {
        _cmdList.Close();
        _queue.ExecuteCommandList(_cmdList);
    }

    public void AbortCommands()
    {
        if (_disposed) return;
        try
        {
            _cmdList.Close();
        }
        catch (SharpGenException ex)
        {
            // Command list may already be closed when aborting after a mid-batch failure.
            Debug.WriteLine($"AbortCommands close ignored: {ex.Message}");
        }
    }

    public void Synchronize(int timeoutMs = 300_000)
    {
        if (_disposed) return;
        _fenceValue++;
        _queue.Signal(_fence, _fenceValue);
        WaitForFenceValue(_fenceValue, timeoutMs);
    }

    private void WaitForFenceValue(ulong targetValue, int timeoutMs = 300_000)
    {
        if (_fence.CompletedValue < targetValue)
        {
            _fence.SetEventOnCompletion(targetValue, _fenceEvent);
            if (!_fenceEvent.WaitOne(timeoutMs))
            {
                var reason = _device.DeviceRemovedReason;
                throw new TimeoutException($"D3D12 GPU fence timeout after {timeoutMs}ms on '{Descriptor.Name}'. DeviceRemovedReason={reason}");
            }
        }
    }

    public ReadOnlyMemory<byte> CompileShader(string hlsl, string entryPoint = "main", string profile = "cs_5_0")
    {
        string key = $"{profile}_{entryPoint}_{hlsl}";
        if (MemoryShaderCache.TryGetValue(key, out var cached))
            return cached;

        byte[] hashBytes = SHA256.HashData(Encoding.UTF8.GetBytes(key));
        string hashHex = Convert.ToHexString(hashBytes).ToLowerInvariant();
        string cacheFile = Path.Combine(DiskShaderCacheDir, $"{hashHex}.cso");

        try
        {
            if (File.Exists(cacheFile))
            {
                byte[] disk = File.ReadAllBytes(cacheFile);
                if (disk.Length > 0)
                {
                    MemoryShaderCache[key] = disk;
                    return disk;
                }
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Non-fatal cache miss on transient disk/permission issue; fall back to HLSL compilation.
            Debug.WriteLine($"Shader cache read failed for '{cacheFile}': {ex.Message}");
        }

        var bytecode = Compiler.Compile(hlsl, entryPoint, "littlebit.hlsl", profile);
        if (bytecode.IsEmpty)
            throw new InvalidOperationException($"HLSL compilation returned empty bytecode for entry '{entryPoint}'.");

        string tempFile = $"{cacheFile}.{Environment.ProcessId}.{Guid.NewGuid():N}.tmp";
        try
        {
            Directory.CreateDirectory(DiskShaderCacheDir);
            using (var fs = new FileStream(tempFile, FileMode.Create, FileAccess.Write, FileShare.None, 4096, FileOptions.None))
            {
                fs.Write(bytecode.Span);
                fs.Flush(flushToDisk: true);
            }
            File.Move(tempFile, cacheFile, overwrite: true);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Non-fatal disk cache failure; in-memory cache is still populated.
            Debug.WriteLine($"Shader cache write failed for '{cacheFile}': {ex.Message}");
            try
            {
                if (File.Exists(tempFile))
                    File.Delete(tempFile);
            }
            catch (Exception cleanupEx) when (cleanupEx is IOException or UnauthorizedAccessException)
            {
                Debug.WriteLine($"Shader cache temp cleanup failed for '{tempFile}': {cleanupEx.Message}");
            }
        }

        MemoryShaderCache[key] = bytecode;
        return bytecode;
    }

    public ID3D12RootSignature CreateRootSignature(RootSignatureDescription desc) =>
        _device.CreateRootSignature(desc, RootSignatureVersion.Version1);

    public ID3D12PipelineState CreatePipelineState(ID3D12RootSignature rootSig, ReadOnlyMemory<byte> bytecode) =>
        _device.CreateComputePipelineState(new ComputePipelineStateDescription
        {
            RootSignature = rootSig,
            ComputeShader = bytecode
        });

    private void EnsureReadbackCapacity(ulong neededBytes)
    {
        ulong aligned = Math.Max(256UL, (neededBytes + 255UL) & ~255UL);
        if (_readbackBuffer != null && _readbackCapacity >= aligned)
            return;

        _readbackBuffer?.Dispose();
        _readbackBuffer = CreateReadbackBuffer(aligned);
        _readbackCapacity = aligned;
    }

    private static List<(int Index, IDXGIAdapter1 Adapter, GpuDeviceDescriptor Desc)> EnumerateAdaptersInternal(IDXGIFactory4 factory)
    {
        var list = new List<(int, IDXGIAdapter1, GpuDeviceDescriptor)>();
        for (uint i = 0; factory.EnumAdapters1(i, out IDXGIAdapter1 adapter).Success; i++)
        {
            var d = adapter.Description1;
            if ((d.Flags & AdapterFlags.Software) != 0)
            {
                adapter.Dispose();
                continue;
            }

            ulong dedMem = (ulong)d.DedicatedVideoMemory;
            ulong sharedMem = (ulong)d.SharedSystemMemory;
            var (budget, usage) = QueryLiveBudget(adapter, dedMem);
            bool isApu = GpuDeviceDescriptor.DetectUnifiedMemoryApu(d.Description, d.VendorId, dedMem);

            var desc = new GpuDeviceDescriptor
            {
                AdapterIndex = (int)i,
                Name = d.Description.Trim(),
                VendorId = d.VendorId,
                DeviceId = d.DeviceId,
                DedicatedVideoMemory = dedMem,
                SharedSystemMemory = sharedMem,
                LiveLocalBudget = budget,
                LiveLocalUsage = usage,
                IsUnifiedMemoryApu = isApu
            };
            list.Add(((int)i, adapter, desc));
        }
        return list;
    }

    private static (ulong Budget, ulong Usage) QueryLiveBudget(IDXGIAdapter1 adapter, ulong fallbackBudget)
    {
        try
        {
            using var adapter3 = adapter.QueryInterfaceOrNull<IDXGIAdapter3>();
            if (adapter3 != null)
            {
                var info = adapter3.QueryVideoMemoryInfo(0u, MemorySegmentGroup.Local);
                ulong budget = info.Budget > 0 ? info.Budget : fallbackBudget;
                return (budget, info.CurrentUsage);
            }
        }
        catch (Exception ex) when (ex is SharpGenException or COMException or NotSupportedException)
        {
            // Older/virtualized adapters may not expose IDXGIAdapter3 budget telemetry; fall back to DedicatedVideoMemory.
            Debug.WriteLine($"QueryLiveBudget fallback: {ex.Message}");
        }
        return (fallbackBudget, 0UL);
    }

    private static int ResolveAdapterIndex(
        List<(int Index, IDXGIAdapter1 Adapter, GpuDeviceDescriptor Desc)> adapters,
        string? query)
    {
        if (string.IsNullOrWhiteSpace(query))
        {
            int best = 0;
            for (int i = 1; i < adapters.Count; i++)
            {
                if (adapters[i].Desc.DedicatedVideoMemory > adapters[best].Desc.DedicatedVideoMemory)
                    best = i;
            }
            return best;
        }

        string trimmed = query.Trim();
        if (int.TryParse(trimmed, out int idx))
        {
            for (int i = 0; i < adapters.Count; i++)
            {
                if (adapters[i].Desc.AdapterIndex == idx)
                    return i;
            }
        }

        for (int i = 0; i < adapters.Count; i++)
        {
            if (adapters[i].Desc.Name.Contains(trimmed, StringComparison.OrdinalIgnoreCase))
                return i;
        }

        throw new ArgumentException($"No hardware D3D12 adapter matching '{query}'.");
    }

    public void Dispose()
    {
        IDisposable[] dependentsToDispose;
        lock (_dependentLock)
        {
            if (_disposed) return;
            _disposed = true;
            dependentsToDispose = _dependentDisposables.ToArray();
            _dependentDisposables.Clear();
        }

        try
        {
            if (_queue != null && _fence != null && _fenceEvent != null)
            {
                _fenceValue++;
                _queue.Signal(_fence, _fenceValue);
                if (_fence.CompletedValue < _fenceValue)
                {
                    _fence.SetEventOnCompletion(_fenceValue, _fenceEvent);
                    _fenceEvent.WaitOne(5000);
                }
            }
        }
        catch (Exception ex) when (ex is SharpGenException or COMException or ObjectDisposedException)
        {
            // Device may already be removed during shutdown; continue releasing remaining COM resources.
            Debug.WriteLine($"D3D12ComputeDevice.Dispose fence drain ignored: {ex.Message}");
        }

        for (int i = dependentsToDispose.Length - 1; i >= 0; i--)
        {
            try
            {
                dependentsToDispose[i].Dispose();
            }
            catch (Exception ex) when (ex is SharpGenException or COMException or ObjectDisposedException)
            {
                Debug.WriteLine($"Dependent pipeline disposal ignored: {ex.Message}");
            }
        }

        _readbackBuffer?.Dispose();
        for (int i = 0; i < StagingSlotCount; i++)
        {
            _stagingUploads[i]?.Dispose();
            _uploadCmdLists[i]?.Dispose();
            _uploadAllocators[i]?.Dispose();
        }
        _dummyBuffer?.Dispose();
        _fenceEvent?.Dispose();
        _fence?.Dispose();
        _cmdList?.Dispose();
        _cmdAlloc?.Dispose();
        _queue?.Dispose();
        _device?.Dispose();
        _adapter?.Dispose();
        _factory?.Dispose();
    }
}
