# Glacier.LittleBit User Manual (`glacier-lbit`)

`glacier-lbit` is a Native-AOT-compatible CLI for encoding, fine-tuning (QAT + distillation), inspecting, benchmarking, and serving sub-1-bit `.gltb` language models over Direct3D 12.

## 1. Discovering Compute Adapters

```bash
glacier-lbit devices
```

Outputs adapter index, adapter type (`Discrete GPU` vs. `Unified Memory APU`), dedicated VRAM, shared system memory, live local budget, and usable budget for `-d` / `--device` selection.

If a requested model plus KV cache exceeds adapter memory, `GltbGpuRunner` throws `VramBudgetExceededException` and the CLI exits with status code `2`.

## 2. Converting or Encoding Models into `.gltb`

### Converting Published LittleBit-2 Checkpoints

```bash
glacier-lbit convert \
  --input path/to/littlebit_hf_dir \
  --output model.gltb \
  --embed-q4 \
  --head-q4
```

- `--embed-q4`: Stores token embeddings in `Q4_0Aligned` instead of `Q8_0Aligned`.
- `--head-q4`: Stores LM head projection in `Q4_0Aligned` instead of `Q8_0Aligned`.

### Encoding Standard GGUF or Safetensors Models (`encode`)

```bash
glacier-lbit encode source-model.gguf encoded.gltb \
  --bpw 0.65 \
  --residual \
  --admm 20 \
  --itq 10 \
  --salient-ratio 0.05 \
  --salient-method auto \
  --salient-kind f16 \
  --device auto
```

| Option | Purpose |
| :--- | :--- |
| `--bpw <float>` | Target average bits per weight. |
| `--residual` | Enable secondary sign-bitplane residual reconstruction (`Sign1`, `Sign2`). |
| `--admm <int>` / `--itq <int>` | Alternating Direction Method of Multipliers and Iterative Quantization refinement passes. |
| `--alpha <float>` | Scaling/compensation factor for quantized factorization. |
| `--imatrix <path>` | Calibration importance matrix file for activation weighting. |
| `--salient-ratio <float>` | Fraction of outlier channels kept in higher precision. |
| `--salient-method` | Outlier metric: `auto`, `act` (`ActivationWeightedL2`), `rms` (`WeightRms`), or `maxabs` (`WeightMaxAbs`). |
| `--salient-kind` | Outlier storage format: `f16` (`Q8_0Aligned` / `F16`) or `q8`. |
| `--device <query\|cpu>` | Offload encoding matrix factorization to a D3D12 adapter or keep on CPU. |

## 3. Pure C# QAT + Knowledge Distillation (`qat-train`)

```bash
glacier-lbit qat-train source-model.gguf ckpt-out \
  --steps 200 \
  --bpw 0.65 \
  --output-gltb trained.gltb
```

Runs a pure C# forward/backward QAT loop with knowledge distillation against the teacher logits and exports both a LittleBit-2 checkpoint directory and an optional `.gltb` binary.

## 4. Inspection, Evaluation & Microbenchmarks

- **Inspect `.gltb` layout & VRAM fit**:
  ```bash
  glacier-lbit inspect model.gltb --ctx 4096 --kv q4
  ```
- **Evaluate quality vs. source reference**:
  ```bash
  glacier-lbit eval model.gltb --source source-model.gguf --suite all --device 0
  ```
  Supported suites: `all`, `ppl`, `coding`, `instruct`.
- **Benchmark LTB2 2-stage GPU GEMV & CPU parity**:
  ```bash
  glacier-lbit bench --device 0 --rows 4096 --cols 14336 --bpw 0.65 --iters 200 --residual true
  ```
  Add `--encode --admm <n> --itq <n>` to benchmark GPU factorization throughput.

## 5. Inference, Interactive Chat & OpenAI HTTP Serving

### Single-Shot (`run`)

```bash
glacier-lbit run model.gltb \
  --prompt "Explain Direct3D 12 root signatures concisely." \
  --ctx 2048 --kv fp16 --max-tokens 128 --temp 0.0 --stats
```

Pass `--raw` to suppress chat templating.

### Multi-Turn REPL (`chat`)

```bash
glacier-lbit chat model.gltb --ctx 4096 --kv q4 --temp 0.0 --top-p 0.95 --top-k 40 --stats
```

Maintains the live in-VRAM KV cache across turns. Interactive slash commands:
- `/reset` or `/clear`: clears KV cache state.
- `/exit` or `/quit`: exits cleanly.

### OpenAI-Compatible Server (`serve`)

```bash
glacier-lbit serve model.gltb \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx 4096 \
  --kv fp16 \
  --max-tokens 512
```

- Exposed routes: `/health`, `/v1/models`, `/v1/chat/completions` (supports KV prefix reuse).
- Auth & CORS flags: `--api-key <token>` (fallback env: `GLACIER_API_KEY`) and `--cors-origin <origins|*>` (fallback env: `GLACIER_CORS_ORIGIN`).

## 6. Testing

```bash
dotnet test tests/Glacier.LittleBit.Tests/Glacier.LittleBit.Tests.csproj -c Release
```
