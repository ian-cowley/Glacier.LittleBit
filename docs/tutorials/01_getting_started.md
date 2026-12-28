# Getting Started with Glacier.LittleBit

This guide walks through building `glacier-lbit`, checking available Direct3D 12 compute adapters, encoding or converting a sub-1-bit `.gltb` model, and running inference from the CLI or C#.

## Prerequisites

- [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0) or newer
- Windows with a Direct3D 12 compute GPU or Unified Memory APU (`GltbGpuRunner`); encoding and 2-bit `TMac2BitCodec` CPU kernels also run via `dotnet test`

## Step 1: Build & Verify Tests

Clone the repository and build the CLI (`glacier-lbit`):

```bash
git clone https://github.com/ian-cowley/Glacier.LittleBit.git
cd Glacier.LittleBit
dotnet build src/Glacier.LittleBit.Cli/Glacier.LittleBit.Cli.csproj -c Release
dotnet test tests/Glacier.LittleBit.Tests/Glacier.LittleBit.Tests.csproj -c Release
```

## Step 2: Check Adapters & Prepare a `.gltb` Model

List detected Direct3D 12 devices and usable VRAM budgets:

```bash
dotnet run --project src/Glacier.LittleBit.Cli/Glacier.LittleBit.Cli.csproj -c Release -- devices
```

Convert a published LittleBit-2 Safetensors checkpoint into `.gltb`, or encode a GGUF/Safetensors model directly with salient channel protection:

```bash
# Option A: Lossless conversion of a published LittleBit-2 checkpoint
dotnet run --project src/Glacier.LittleBit.Cli/Glacier.LittleBit.Cli.csproj -c Release -- \
  convert --input path/to/littlebit_hf_dir --output model.gltb

# Option B: Hybrid salient encoding from GGUF
dotnet run --project src/Glacier.LittleBit.Cli/Glacier.LittleBit.Cli.csproj -c Release -- \
  encode source-model.gguf model.gltb --bpw 0.65 --residual --salient-ratio 0.05 --salient-kind f16
```

## Step 3: Run Inference from CLI or C#

Inspect VRAM fit, then run single-shot generation or start an OpenAI-compatible HTTP server:

```bash
dotnet run --project src/Glacier.LittleBit.Cli/Glacier.LittleBit.Cli.csproj -c Release -- \
  inspect model.gltb --ctx 4096 --kv q4

dotnet run --project src/Glacier.LittleBit.Cli/Glacier.LittleBit.Cli.csproj -c Release -- \
  run model.gltb --prompt "Explain Direct3D 12 root signatures concisely." --ctx 2048 --kv fp16 --max-tokens 128 --stats
```

To embed `GltbGpuRunner` and `GltbChatSession` directly inside a C# application:

```csharp
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.Runtime;

using var runner = GltbGpuRunner.Load("model.gltb", maxSeqLen: 2048, kvMode: KvCacheMode.Fp16);
var session = new GltbChatSession(runner, systemPrompt: "Be concise.");
ChatTurnResult reply = session.SendUserMessage(
    "Explain Direct3D 12 root signatures.",
    new ChatGenerationOptions { MaxTokens = 128, Temperature = 0.0f });

Console.WriteLine(reply.Text);
```

## Next Steps

- Read the [User Manual](../manual.md) for all `glacier-lbit` subcommands (`qat-train`, `eval`, `bench`, `chat`, `serve`) and environment variables (`GLACIER_API_KEY`, `GLACIER_CORS_ORIGIN`).
- Review [Architecture](../architecture.md) for the `.gltb` binary container format, LTB2 dual-sign bitplanes, and D3D12 token-only readback pipeline.
