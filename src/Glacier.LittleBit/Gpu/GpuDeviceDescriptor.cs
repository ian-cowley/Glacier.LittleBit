namespace Glacier.LittleBit.Gpu;

using System;

/// <summary>
/// Hardware adapter characteristics and live DXGI memory budget snapshot.
/// </summary>
public sealed record GpuDeviceDescriptor
{
    public int AdapterIndex { get; init; }
    public string Name { get; init; } = string.Empty;
    public uint VendorId { get; init; }
    public uint DeviceId { get; init; }
    public ulong DedicatedVideoMemory { get; init; }
    public ulong SharedSystemMemory { get; init; }
    public ulong LiveLocalBudget { get; init; }
    public ulong LiveLocalUsage { get; init; }
    public bool IsUnifiedMemoryApu { get; init; }

    /// <summary>
    /// Conservative usable GPU memory capacity in bytes.
    /// Discrete GPUs reserve 384 MiB for WDDM/display headroom to prevent PCIe spilling.
    /// Unified-memory APUs (AMD 890M/680M/780M) pool dedicated carveout + 75% of shared system RAM.
    /// </summary>
    public ulong UsableBudgetBytes
    {
        get
        {
            const ulong discreteReserve = 384UL * 1024 * 1024;
            if (IsUnifiedMemoryApu)
            {
                ulong umaTotal = DedicatedVideoMemory + (ulong)(SharedSystemMemory * 0.75);
                return umaTotal > LiveLocalUsage ? umaTotal - LiveLocalUsage : 0UL;
            }

            ulong rawBudget = LiveLocalBudget > 0 ? Math.Min(DedicatedVideoMemory, LiveLocalBudget) : DedicatedVideoMemory;
            ulong afterReserve = rawBudget > discreteReserve ? rawBudget - discreteReserve : 0UL;
            return afterReserve > LiveLocalUsage ? afterReserve - LiveLocalUsage : 0UL;
        }
    }

    public static bool DetectUnifiedMemoryApu(string name, uint vendorId, ulong dedicatedVideoMemory)
    {
        if (dedicatedVideoMemory < 4_000_000_000UL)
        {
            if (vendorId == 0x1002 || vendorId == 0x8086)
                return true;

            string lower = name.ToLowerInvariant();
            if (lower.Contains("890m") || lower.Contains("880m") ||
                lower.Contains("780m") || lower.Contains("760m") ||
                lower.Contains("680m") || lower.Contains("660m") ||
                lower.Contains("radeon") || lower.Contains("apu"))
            {
                return true;
            }
        }
        return false;
    }
}
