![Glacier.LittleBit Banner](assets/banner.jpg)

# Glacier.LittleBit

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.LittleBit` is a standalone `.NET 10+` and Direct3D 12 sub-1-bit (`< 1` BPW) LLM encoder, Quantization-Aware Training (QAT) engine, and zero-PCIe VRAM inference runtime (`glacier-lbit`).

It implements LittleBit-2 dual-sign residual quantization (`+1/-1` bitplanes with row/column scales and salient channel preservation), an ADMM/ITQ encoder with pure C# knowledge-distillation QAT (`qat-train`), the 64-byte-aligned `.gltb` container format, 2-bit `TMac2BitCodec` (`Avx512Vbmi`) kernels, and `GltbGpuRunner` where all weights, RoPE tables, RMSNorm parameters, and KV caches stay in Direct3D 12 VRAM with token-ID-only readback.

![Glacier.LittleBit Overview](assets/overview.jpg)

## Quick Start

Build `glacier-lbit`, inspect Direct3D 12 adapters, and run `.gltb` inference:

```bash
git clone https://github.com/ian-cowley/Glacier.LittleBit.git
cd Glacier.LittleBit
dotnet build src/Glacier.LittleBit.Cli/Glacier.LittleBit.Cli.csproj -c Release

dotnet run --project src/Glacier.LittleBit.Cli/Glacier.LittleBit.Cli.csproj -c Release -- devices
dotnet run --project src/Glacier.LittleBit.Cli/Glacier.LittleBit.Cli.csproj -c Release -- \
  convert --input path/to/littlebit_hf_dir --output model.gltb
dotnet run --project src/Glacier.LittleBit.Cli/Glacier.LittleBit.Cli.csproj -c Release -- \
  run model.gltb --prompt "Explain Direct3D 12 root signatures concisely." --ctx 2048 --kv fp16 --max-tokens 128 --stats
```

Or run multi-turn sessions in C# via `GltbGpuRunner` and `GltbChatSession`:

```csharp
using Glacier.LittleBit.Gpu;
using Glacier.LittleBit.Runtime;

using var runner = GltbGpuRunner.Load("model.gltb", maxSeqLen: 2048, kvMode: KvCacheMode.Fp16);
var session = new GltbChatSession(runner, systemPrompt: "Be concise.");
ChatTurnResult reply = session.SendUserMessage("Explain Direct3D 12 root signatures.");
Console.WriteLine(reply.Text);
```

## Highlights

Measured in `Release` on Windows 11 with an AMD Ryzen AI 9 HX 370 (`AVX-512F=True`, `AVX-512 VBMI=True`):

| Workload / Mode | Shape / Scope | Measured Result / Guidance | Key Types / CLI |
| :--- | :--- | :--- | :--- |
| **`TMac2BitCodec.Gemv` (`Avx512Vbmi`)** | `2048 x 3072` (6.29M weights) | **0.048 ms** Par / **0.049 ms** 1T (**63.5x** vs `3.078 ms` scalar) | `TMac2BitCodec`, `TMac2BitMatrix` |
| **`TMac2BitCodec` + `FWHT-256` Rotation** | `256 x 768` w/ `±12.0` channel outliers | **3.81x** lower weight relErr (`23.74%`), **8.07x** lower GEMV RMSE | `TMac2BitCodec.Encode` |
| **Hybrid Salient + QAT (`qat-train` / `convert`)** | `< 1` BPW w/ `--salient-kind f16\|q8` | Recovers coherent outputs (pure zero-QAT PTQ `< 1` BPW collapses) | `QatDistillationTrainer`, `ModelEncoder` |
| **Zero-PCIe D3D12 Runtime & OpenAI Server** | `fp16` / `q4` KV cache + `VramBudgetGuard` | Token-only readback; `/health`, `/v1/models`, `/v1/chat/completions` | `GltbGpuRunner`, `GltbChatSession`, `glacier-lbit serve` |
| **Full `glacier-lbit` CLI Tooling** | `devices`, `convert`, `encode`, `qat-train`, `eval` | Also includes `inspect`, `bench`, `run`, `chat`, and `serve` | `Program`, `R2Commands` |

Verify the unit and integration test suite (`176` tests) locally:

```bash
dotnet test tests/Glacier.LittleBit.Tests/Glacier.LittleBit.Tests.csproj -c Release
```

## Go Deeper

- [Getting Started Tutorial](docs/tutorials/01_getting_started.md) — build `glacier-lbit`, convert or encode `.gltb`, and run CLI/C# generation
- [User Manual](docs/manual.md) — complete `glacier-lbit` CLI reference, `qat-train`, `eval`, OpenAI HTTP server, and VRAM budgeting
- [Architecture](docs/architecture.md) — LTB2 dual-sign bitplanes, `.gltb` binary container, QAT distillation loop, and D3D12 shader pipeline
- [Benchmarks](docs/benchmarks.md) — `TMac2BitCodec` AVX-512 VBMI / FWHT timings, PTQ vs QAT observations, and `glacier-lbit bench` commands

## Part of the Glacier Ecosystem

`Glacier.LittleBit` extends extreme sub-1-bit compression inside the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem):

| Repository | Integration |
| :--- | :--- |
| **[Glacier.Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem)** | Catalog, Rosetta Stone, architecture blueprint, and multi-package tutorials across all Glacier repos |
| **[Glacier.Quant](https://github.com/ian-cowley/Glacier.Quant)** | Supplies LittleBit-2 Dual-SVID/ITQ/ADMM kernels, `BlockQ8_0`/`BlockQ4_0`, and Hadamard rotations |
| **[Glacier.Inference](https://github.com/ian-cowley/Glacier.Inference)** | General-purpose multi-backend GGUF/Safetensors inference runtime (`CUDA`, `Vulkan`, `D3D12`, `HIP`, CPU) |
| **[Glacier.Engine](https://github.com/ian-cowley/Glacier.Engine)** | Bare-metal AMD Strix Point Vulkan/AVX-512 engine (`tmac_vbmi_gemv_2bit` layout parity) |

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · [MIT License](LICENSE)

Developed by Ian Cowley, Antigravity (Google DeepMind), and Claude.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
