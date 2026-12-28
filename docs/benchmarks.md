# Glacier.LittleBit Benchmarks

All measurements below come from executed `Release` runs on Windows 11 with an AMD Ryzen AI 9 HX 370 (Zen 5, `AVX-512F=True`, `AVX-512 VBMI=True`).

---

## 1. CPU 2-Bit T-MAC LUT & FWHT Pre-Rotation (`TMac2BitCodec`)

Measured via the `Glacier.LittleBit.Tests` Release suite covering `TMac2BitCodec.Encode`, `TMac2BitCodec.Gemv`, and `TMac2BitCodec.GemvScalarReference` with `Avx512Vbmi.PermuteVar64x8`:

| Workload (`TMac2BitCodec`) | Shape / Config | Measured Result | Improvement |
| :--- | :--- | ---: | :--- |
| `GemvScalarReference` vs `Gemv` (`Avx512Vbmi`) | `2048 x 3072` (6.29M weights) | `3.078 ms` -> `0.049 ms` (`1T`) / `0.048 ms` (`Par`) | **63.4x** (`1T`) / **63.5x** (`Par`) |
| `Gemv` with `FWHT-256` Pre-Rotation | `2048 x 3072`, `hadamardBlockLen=256` | `0.050 ms` | Negligible rotation overhead |
| Outlier Weight Quantization (`Dequantize`) | `256 x 768` w/ channel outliers (`±12.0`) | `90.42%` -> `23.74%` relErr | **3.81x** lower weight error |
| Outlier GEMV RMSE (`Gemv` vs exact FP32) | `256 x 768` w/ channel outliers | `76.2271` -> `9.4477` | **8.07x** lower GEMV RMSE |

---

## 2. Empirical Sub-1-Bit PTQ vs. QAT Findings

| Mode | Empirical Observation | Practical Guidance |
| :--- | :--- | :--- |
| **Pure PTQ (`< 1` BPW, zero QAT)** | Collapses coherent output on general instruction models when every matrix is pushed below 1 bit/weight without recovery. | Use for experimental encoding research or combine with `--residual` and saliency preservation (`--salient-ratio`). |
| **Hybrid Salient Sub-1-Bit + QAT (`qat-train` / `convert`)** | Preserving high-magnitude outlier rows/activations (`--salient-kind f16|q8`) and running distillation recovers coherent token predictions at low average bits-per-weight. | Use `convert` for published LittleBit-2 checkpoints or `qat-train` with distillation to produce deployable `.gltb` models. |

---

## 3. Reproducing Locally

Run the Direct3D 12 2-stage LTB2 GEMV benchmark and CPU numerical parity check via `glacier-lbit`:

```bash
dotnet run --project src/Glacier.LittleBit.Cli/Glacier.LittleBit.Cli.csproj -c Release -- \
  bench --device 0 --rows 4096 --cols 14336 --bpw 0.65 --iters 200 --residual true
```

Add `--encode --admm <n> --itq <n>` to benchmark GPU factorization throughput, and run the Release unit and integration test suite (`176` tests) with:

```bash
dotnet test tests/Glacier.LittleBit.Tests/Glacier.LittleBit.Tests.csproj -c Release
```
