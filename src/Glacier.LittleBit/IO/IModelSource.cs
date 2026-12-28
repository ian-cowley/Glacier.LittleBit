namespace Glacier.LittleBit.IO;

using System;
using System.IO;
using Glacier.LittleBit.Format;

/// <summary>
/// Canonical tensor names used across all encoders, containers, and GPU runners.
/// </summary>
public static class CanonicalNames
{
    public const string TokenEmbd = "token_embd";
    public const string OutputNorm = "output_norm";
    public const string Output = "output";

    public static string LayerAttnNorm(int layer) => $"blk.{layer}.attn_norm";
    public static string LayerAttnQ(int layer) => $"blk.{layer}.attn_q";
    public static string LayerAttnK(int layer) => $"blk.{layer}.attn_k";
    public static string LayerAttnV(int layer) => $"blk.{layer}.attn_v";
    public static string LayerAttnQBias(int layer) => $"blk.{layer}.attn_q_bias";
    public static string LayerAttnKBias(int layer) => $"blk.{layer}.attn_k_bias";
    public static string LayerAttnVBias(int layer) => $"blk.{layer}.attn_v_bias";
    public static string LayerAttnQNorm(int layer) => $"blk.{layer}.attn_q_norm";
    public static string LayerAttnKNorm(int layer) => $"blk.{layer}.attn_k_norm";
    public static string LayerAttnOutput(int layer) => $"blk.{layer}.attn_output";
    public static string LayerFfnNorm(int layer) => $"blk.{layer}.ffn_norm";
    public static string LayerFfnGate(int layer) => $"blk.{layer}.ffn_gate";
    public static string LayerFfnUp(int layer) => $"blk.{layer}.ffn_up";
    public static string LayerFfnDown(int layer) => $"blk.{layer}.ffn_down";
}

/// <summary>
/// Abstraction over model weight sources (HuggingFace Safetensors directory or GGUF file).
/// </summary>
public interface IModelSource : IDisposable
{
    GltbModelConfig Config { get; }
    GltbTokenizerData Tokenizer { get; }
    bool HasTensor(string canonicalName);
    (int Rows, int Cols) GetShape(string canonicalName);
    float[] ReadTensorF32(string canonicalName);
}

/// <summary>
/// Auto-detects model source type (GGUF file vs HuggingFace Safetensors directory).
/// </summary>
public static class ModelSourceFactory
{
    public static IModelSource Open(string path)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);

        if (Directory.Exists(path))
            return new SafetensorsModelSource(path);

        if (File.Exists(path))
        {
            if (path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) || StartsWithGgufMagic(path))
                return new GgufModelSource(path);

            if (path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
            {
                string dir = Path.GetDirectoryName(Path.GetFullPath(path))!;
                return new SafetensorsModelSource(dir, Path.GetFileName(path));
            }

            throw new NotSupportedException($"Unrecognized model file format: '{path}'. Expected a .gguf file or HuggingFace model directory.");
        }

        throw new FileNotFoundException($"Model path does not exist: '{path}'.", path);
    }

    private static bool StartsWithGgufMagic(string path)
    {
        Span<byte> magic = stackalloc byte[4];
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        if (fs.Read(magic) < 4) return false;
        return magic[0] == (byte)'G' && magic[1] == (byte)'G' && magic[2] == (byte)'U' && magic[3] == (byte)'F';
    }
}
