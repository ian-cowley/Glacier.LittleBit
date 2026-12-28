# Glacier.LittleBit Architecture

`Glacier.LittleBit` packages quantization math, binary weight serialization, training, and Direct3D 12 compute dispatch into two projects: `Glacier.LittleBit` (core library) and `Glacier.LittleBit.Cli` (`glacier-lbit`).

## Project Structure

```text
Glacier.LittleBit
├── src/Glacier.LittleBit/
│   ├── Format/      .gltb binary reader/writer & LTB2 tensor descriptors (Q8_0Aligned, Q4_0Aligned, F32, Sign bitplanes)
│   ├── Quantization/ ADMM, ITQ, saliency selection & dual-sign residual encoder
│   ├── Training/    Pure C# QAT + Knowledge Distillation loop
│   ├── Gpu/         D3D12ComputeDevice, HLSL/D3DCompiler kernels, GltbGpuRunner, VramBudgetExceededException
│   └── Serving/     GltbChatSession & OpenAiServer
├── src/Glacier.LittleBit.Cli/
│   ├── Program.cs   CLI dispatcher (devices, convert, encode, bench, inspect, run, chat, serve)
│   └── R2Commands.cs QAT training, salience encoding, and evaluation harness (encode, qat-train, eval)
└── tests/Glacier.LittleBit.Tests/   176 unit and integration tests
```

## 1. Sub-1-Bit Representation & `.gltb` Binary Format

Each dense transformer linear layer is decomposed into packed 1-bit sign matrices (`+1/-1` stored in 32-bit unsigned bitwords), compact row/column scale factors, and optional dual-sign residual planes (`--residual`) plus a sparse salient channel mask kept in higher precision (`--salient-ratio` stored in `F16`/`Q8_0Aligned` via `Glacier.Quant` primitives).

The `.gltb` container stores header config, tokenizer metadata, embedding/head tensors (`Q8_0Aligned` or `Q4_0Aligned`), and per-layer LTB2 descriptors aligned for direct GPU buffer uploads.

## 2. Zero-PCIe Direct3D 12 Execution (`GltbGpuRunner`)

1. **Adapter Selection & VRAM Admission**: `D3D12ComputeDevice.EnumerateDevices()` inspects discrete and Unified Memory APU adapters. `GltbGpuRunner.Load` estimates model bitplane buffers, scratch tensors, and `Fp16` or `Q4_0` KV-cache memory, failing fast with `VramBudgetExceededException` (CLI exit code `2`) if usable adapter memory would be exceeded.
2. **Compiled Compute Shaders**: `Vortice.D3DCompiler` compiles HLSL compute kernels for two-stage LTB2 bitplane GEMV, RMSNorm, RoPE, softmax/attention, and SwiGLU/activation ops.
3. **Token-Only Readback**: All intermediate hidden states and KV cache updates stay inside D3D12 UAV buffers across prefill and decode steps; `GltbChatSession` reads back only the sampled token ID per decode step.

## 3. Session & Prefix Reuse (`OpenAiServer`)

`OpenAiServer` binds `GltbChatSession` onto an HTTP listener (`127.0.0.1:8080` by default) implementing `/health`, `/v1/models`, and `/v1/chat/completions`. Incoming chat histories share matching KV prefixes already resident in VRAM before executing incremental prefill on trailing tokens.
