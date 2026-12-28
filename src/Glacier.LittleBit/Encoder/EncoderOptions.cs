namespace Glacier.LittleBit.Encoder;

using Glacier.LittleBit.Format;
using Glacier.Quant.Kernels;

/// <summary>
/// Heuristic used to select high-precision salient input columns for <see cref="GltbTensorKind.LittleBit2Hybrid"/> encoding.
/// </summary>
public enum SalientSelectionMethod : byte
{
    Auto = 0,
    ActivationWeightedL2 = 1,
    WeightRms = 2,
    WeightMaxAbs = 3
}

/// <summary>
/// Configuration for sub-1-bit LittleBit-2 model encoding.
/// </summary>
public sealed record EncoderOptions
{
    /// <summary>Target bits per weight for linear transformer projections (e.g. 0.1 to 1.0).</summary>
    public double TargetBpw { get; init; } = 0.75;

    /// <summary>Optional explicit primary factorization rank overriding <see cref="TargetBpw"/>.</summary>
    public int? ExplicitRank { get; init; }

    /// <summary>Whether to fit a second Dual-SVID residual compensation path per linear matrix.</summary>
    public bool UseResidualCompensation { get; init; } = true;

    /// <summary>Latent geometry alignment rotation mode prior to Dual-SVID.</summary>
    public LittleBit2RotationMode RotationMode { get; init; } = LittleBit2RotationMode.JointItq;

    /// <summary>Number of Joint-ITQ alternating Procrustes iterations.</summary>
    public int JointItqIterations { get; init; } = 50;

    /// <summary>Number of alternating binary + scale ADMM refinement iterations per path (0 disables ADMM).</summary>
    public int AdmmIterations { get; init; } = 12;

    /// <summary>Randomized SVD oversampling dimension.</summary>
    public int SvdOversampling { get; init; } = 16;

    /// <summary>Randomized SVD power iterations.</summary>
    public int PowerIterations { get; init; } = 2;

    /// <summary>Rank-1 non-negative SVD iterations for Dual-SVID scale extraction.</summary>
    public int Rank1SvdIterations { get; init; } = 50;

    /// <summary>
    /// Exponent controlling channel importance weighting <c>c_j^alpha</c> (folded inversely into ColScales).
    /// Set to 0 to disable channel importance scaling.
    /// </summary>
    public float CalibrationAlpha { get; init; } = 0.5f;

    /// <summary>Optional path to JSON importance matrix file mapping canonical tensor names to column importance arrays.</summary>
    public string? ImatrixPath { get; init; }

    /// <summary>Quantization format for token embedding table.</summary>
    public GltbTensorKind EmbeddingQuantKind { get; init; } = GltbTensorKind.Q8_0Aligned;

    /// <summary>Quantization format for lm_head output projection (when untied).</summary>
    public GltbTensorKind LmHeadQuantKind { get; init; } = GltbTensorKind.Q8_0Aligned;

    /// <summary>Whether to accelerate Randomized SVD, Joint-ITQ, and ADMM on GPU.</summary>
    public bool UseGpu { get; init; } = true;

    /// <summary>Deterministic PRNG seed.</summary>
    public int Seed { get; init; } = 42;

    /// <summary>Fraction of input columns [0, 1) stored at higher precision as <see cref="GltbTensorKind.LittleBit2Hybrid"/>.</summary>
    public double SalientFraction { get; init; } = 0.0;

    /// <summary>Selection criterion for choosing salient columns.</summary>
    public SalientSelectionMethod SalientMethod { get; init; } = SalientSelectionMethod.Auto;

    /// <summary>Storage format for salient columns (<see cref="GltbTensorKind.F16"/> or <see cref="GltbTensorKind.Q8_0Aligned"/>).</summary>
    public GltbTensorKind SalientWeightKind { get; init; } = GltbTensorKind.F16;

    /// <summary>
    /// Optional training-free EoRA-Eig (arXiv:2410.21271) FP16 low-rank residual rank (0 disables sidecar generation).
    /// When &gt; 0, <see cref="ModelEncoder"/> calibrates a companion <c>.gltb.eora</c> sidecar using
    /// <see cref="EoRaCalibrationTokenSequences"/> without backpropagation.
    /// </summary>
    public int EoRaRank { get; init; }

    /// <summary>Diagonal Tikhonov damping added to empirical covariance <c>(1/T) X^T X + lambda * I</c> during EoRA-Eig calibration.</summary>
    public float EoRaDamping { get; init; } = 1e-5f;

    /// <summary>Optional explicit output path for the <c>.gltb.eora</c> sidecar (defaults to <c>outputGltbPath + ".eora"</c>).</summary>
    public string? EoRaSidecarPath { get; init; }

    /// <summary>Token sequences used to stream teacher activations for zero-backprop EoRA-Eig calibration when <see cref="EoRaRank"/> &gt; 0.</summary>
    public IReadOnlyList<int[]>? EoRaCalibrationTokenSequences { get; init; }

    /// <summary>Internal fast GPU polar-sqrt initialization path for QAT latent warm-starting (requires <see cref="SvdOversampling"/> == 0).</summary>
    internal bool UseFastGpuPolarSqrtInit { get; init; }
}

/// <summary>
/// Per-layer encoding diagnostics.
/// </summary>
public sealed record LayerEncodeReport(
    string TensorName,
    int Rows,
    int Cols,
    int PrimaryRank,
    int ResidualRank,
    double EffectiveBpw,
    double RelativeFrobeniusError,
    double ElapsedMs,
    int SalientCount = 0);
