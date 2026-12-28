namespace Glacier.LittleBit.Encoder;

using System;
using System.Collections.Generic;
using Glacier.Quant.Calibration;

/// <summary>
/// Provides per-channel importance scaling vectors <c>s_j = clamp((c_j / mean)^alpha, min, max)</c>
/// from an external imatrix JSON file or weight-channel RMS outlier proxy.
/// Delegates core computation to <see cref="ActivationSalientSelector"/>.
/// </summary>
public sealed class ActivationCalibrator
{
    private readonly ActivationSalientSelector _selector;

    public ActivationCalibrator()
        : this(ActivationSalientSelector.FromDictionary(new Dictionary<string, float[]>(StringComparer.Ordinal)))
    {
    }

    private ActivationCalibrator(ActivationSalientSelector selector)
    {
        _selector = selector;
    }

    public int LoadedTensorCount => _selector.LoadedTensorCount;

    public static ActivationCalibrator Load(string? imatrixJsonPath)
        => new(ActivationSalientSelector.Load(imatrixJsonPath));

    /// <summary>
    /// Computes normalized column scaling multipliers <c>s[0..cols-1]</c> with mean 1.0, or returns <c>null</c>
    /// if <paramref name="alpha"/> is 0.
    /// </summary>
    public float[]? GetColumnScalingFactors(
        string tensorName,
        ReadOnlySpan<float> weightsRowMajor,
        int rows,
        int cols,
        float alpha)
        => GetColumnScalingFactors(tensorName, weightsRowMajor, rows, cols, alpha, ReadOnlySpan<uint>.Empty);

    /// <summary>
    /// Computes normalized column scaling multipliers <c>s[0..cols-1]</c> with mean 1.0 over non-salient columns,
    /// leaving <paramref name="salientCols"/> pinned at <c>1.0f</c> so zeroed salient columns do not skew normalization.
    /// </summary>
    public float[]? GetColumnScalingFactors(
        string tensorName,
        ReadOnlySpan<float> weightsRowMajor,
        int rows,
        int cols,
        float alpha,
        ReadOnlySpan<uint> salientCols)
    {
        if (alpha <= 0.0f)
            return null;
        return _selector.GetColumnScalingFactors(tensorName, weightsRowMajor, rows, cols, alpha, salientCols);
    }

    /// <summary>
    /// Deterministically selects the top-<c>k</c> salient input column indices sorted in strictly ascending order.
    /// </summary>
    public uint[] SelectSalientColumns(
        string tensorName,
        ReadOnlySpan<float> weightsRowMajor,
        int rows,
        int cols,
        double salientFraction,
        SalientSelectionMethod method = SalientSelectionMethod.Auto)
    {
        var quantMethod = (Glacier.Quant.Calibration.SalientSelectionMethod)(byte)method;
        return _selector.SelectSalientColumns(tensorName, weightsRowMajor, rows, cols, salientFraction, quantMethod);
    }
}
