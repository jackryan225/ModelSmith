# ModelSmith Inkling: Inkling-2-Mini for Apple Silicon

Bare-metal **C++20 / ObjC++ / Metal 4.0 NAX + Metal 3.2 (`simdgroup_matrix`)** inference engine for vanilla [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) + [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) across **Apple M1 to M5 Silicon** (macOS 15.0+ universal build, automatic Metal 4 / Metal 3 dispatch).

**Zero Python. Zero PyTorch. Zero MLX. Zero llama.cpp.** Zero-copy `mmap` directly over the `18.2 GiB` NVFP4/MXFP8 safetensors checkpoint, measured on Apple M5 Max (`562.86 / 614 GB/s` = `91.7%` peak / `553.24 GB/s` sustained 2 GiB raw Metal DRAM read bandwidth).

![ModelSmith Inkling-2-Mini Apple M5 Max Benchmark Summary](benchmarks/results/charts/06_hero_summary.png)

## Verified M5 Max Benchmarks (Vanilla Weights, 120-Trial Suite)

All headline numbers below are measured on **Apple M5 Max (40-core GPU, 128 GiB unified memory, macOS 26.5)** with **vanilla `thinkingmachines/Inkling-2-Mini`** (`rev b85c3cfa`) and **`incoai/Inkling-2-Mini-DFlash2`** (`rev 4f9088ea`), single-stream (`batch_size = 1`), full KV + drafter reset between every trial, 5 distinct non-repetitive open-source prompts per length (`65/65` exact `o200k` token audit PASS), and fixed pure-neural CLI flags (`--draft-mode block8 --df2-quant mlp-q4 --q8-dense --no-suffix --leviathan --draft-temp-scale 0.70 --min-p 0.0 --top-k 0`).

See the full statistical report with Mean, Median, SD, Min, Max, CV, 95% Student's *t* CIs, ITL percentiles, variance audit, and exactness proofs in [`REPORT.md`](REPORT.md) ([`trials.csv`](benchmarks/results/trials.csv) | [`trials.json`](benchmarks/results/trials.json) | [`dashboard.html`](benchmarks/results/dashboard.html)).

### Prefill Throughput & TTFT (`2K` to `128K`, Coding Prompts, `n = 5` / length)

| Context | Wall Prefill Mean (tok/s) | 95% CI (tok/s) | Pure GPU Prefill (tok/s) | TTFT Mean (ms) | CV | Peak Metal (GiB) |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **2K** (`2,048`) | **2,499.0** | `[2,474.8, 2,523.3]` | 2,538.2 | 819.6 | 0.78% | 23.71 |
| **4K** (`4,096`) | **2,356.2** | `[2,264.7, 2,447.8]` | 2,393.8 | 1,739.7 | 3.13% | 23.77 |
| **8K** (`8,192`) | **2,263.6** | `[2,198.9, 2,328.3]` | 2,297.4 | 3,620.6 | 2.30% | 23.90 |
| **32K** (`32,768`) | **1,728.1** | `[1,698.2, 1,758.0]` | 1,749.5 | 18,964.6 | 1.39% | 24.65 |
| **64K** (`65,536`) | **1,417.0** | `[1,351.9, 1,482.2]` | 1,430.8 | 46,298.8 | 3.70% | 25.65 |
| **128K** (`131,072`) | **1,103.8** | `[1,062.7, 1,144.9]` | 1,112.1 | 118,830.8 | 3.00% | 27.65 |

### Sustained Single-Stream Decode (`1K` to `128K`, `1,024` Output Tokens, `--no-suffix`)

| Context | Coding Greedy (`T=0.0`, tok/s) | Coding 95% CI | Coding `tau` | Prose Stochastic (`T=0.7`, tok/s) | Prose 95% CI | Prose `tau` | M=1 Baseline (`off`, tok/s) |
| :--- | ---: | :--- | ---: | ---: | :--- | ---: | ---: |
| **1K** | **124.14** *(peak 153.67)* | `[90.69, 157.59]` | 3.71 | **85.78** *(peak 93.06)* | `[78.57, 92.98]` | 2.56 | N/A |
| **4K** | **93.13** *(peak 120.79)* | `[73.52, 112.75]` | 2.82 | **79.35** *(peak 83.08)* | `[75.10, 83.60]` | 2.44 | N/A |
| **8K** | **136.96** *(peak 147.75)* | `[129.13, 144.79]` | 4.37 | **77.51** *(peak 85.81)* | `[66.26, 88.75]` | 2.47 | 74.93 (Code) / 73.54 (Prose) |
| **32K** | **98.14** *(peak 131.14)* | `[65.23, 131.04]` | 3.44 | **71.53** *(peak 74.92)* | `[68.75, 74.32]` | 2.49 | 67.19 (Code) / 65.67 (Prose) |
| **64K** | **94.25** *(peak 113.43)* | `[75.94, 112.56]` | 3.60 | **68.14** *(peak 78.86)* | `[57.16, 79.12]` | 2.61 | N/A |
| **128K** | **85.86** *(peak 114.67)* | `[55.29, 116.42]` | 3.79 | **52.35** *(peak 59.25)* | `[44.26, 60.45]` | 2.36 | N/A |

**Hardware Microbenchmarks (`verify-bench` on Apple M5 Max):**
- **Metal 4.0 NAX:** `M=1` `12.18 ms` (`82.09 tok/s`), `M=8` verify `25.24 ms` (`24.50 ms` GPU), `M=16` verify `44.68 ms`, DFlash 2 Block-8 `2.020 ms` (`1.696 ms` GPU).
- **Metal 3.2 Fallback (`--force-metal3`):** `M=1` `12.19 ms` (`82.01 tok/s`, **99.9%** efficiency), `M=8` verify `31.05 ms` (**81.3%** efficiency), `M=16` verify `50.02 ms` (**89.3%** efficiency), DFlash 2 Block-8 `4.077 ms` (**49.5%** efficiency).
- **Raw Metal DRAM Bandwidth:** `562.86 / 614 GB/s` (**91.7%** peak) / `553.24 GB/s` sustained 2 GiB read ([`benchmarks/raw_dram_bw.json`](benchmarks/raw_dram_bw.json)).

## Cross-Mac Performance Matrix & Compatibility (M1 to M5)

ModelSmith builds a single macOS 15.0+ binary shipping both Metal 4.0 NAX (`inkling2.metallib`, `dflash2_kernels.metallib`) and Metal 3.2 `simdgroup_matrix` (`inkling2_m3.metallib`, `dflash2_kernels_m3.metallib`) shader libraries. At startup, `!supportsFamily(MTLGPUFamilyMetal4)` automatically selects the Metal 3.2 backend on M1 to M4 Macs (also testable on M5 via `--force-metal3`; `75/75` standalone kernel parity PASS with `cos_sim = 1.0000000` and `0.00e+00` bit-exact DFlash 2).

| Apple Silicon Mac | Spec DRAM BW | Backend | Status | 8K M=1 Baseline (tok/s) | 8K Coding Greedy (tok/s) | 8K Prose Stochastic (tok/s) | Basis |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| **M5 Max (40-core)** | 614 GB/s | Metal 4.0 NAX | **Measured** | **74.9** | **137.0** | **77.5** | Direct 5-trial mean (`trials.json`) |
| **M5 Max (`--force-metal3`)** | 614 GB/s | Metal 3.2 SG | **Measured** | **74.9** | **106.4** | **65.8** | Direct 5-trial `--force-metal3` (`84.9% to 88.0%` step HW eff.) |
| M5 Pro (20-core) | 307 GB/s | Metal 4.0 NAX | Projected | ~37.5 | ~68.5 | ~38.8 | BW-scaled (`307/614`) from M5 Max M4 |
| M5 Ultra (80-core) | 1,200 GB/s | Metal 4.0 NAX | Projected | ~146.4 | ~267.7 | ~151.5 | BW-scaled (`1200/614`) from M5 Max M4 |
| M4 Max (40-core) | 546 GB/s | Metal 3.2 SG | Projected | ~66.6 | ~94.6 | ~58.5 | BW-scaled (`546/614`) x measured M3/M4 ratio |
| M3 Max (40-core) | 400 GB/s | Metal 3.2 SG | Projected | ~48.8 | ~69.3 | ~42.9 | BW-scaled (`400/614`) x measured M3/M4 ratio |

> **Memory Requirements:** Any M1 to M5 Mac with `>= 24 GB` unified memory (macOS 15.0+ for Metal 3.2, macOS 26.0+ for Metal 4.0 NAX) can run up to ~8K context (`23.9 GiB` Peak Metal / `18.2 GiB` RSS); `>= 32 GB` is recommended for 32K to 128K contexts (`27.7 GiB` Peak Metal at 128K). Macs with 8 to 16 GB RAM cannot load the `18.2 GiB` checkpoint.

## Publication Charts & Reports

- Full Statistical Report: [`REPORT.md`](REPORT.md)
- Interactive Dashboard: [`benchmarks/results/dashboard.html`](benchmarks/results/dashboard.html)
- Raw Data: [`benchmarks/results/trials.csv`](benchmarks/results/trials.csv) | [`benchmarks/results/trials.json`](benchmarks/results/trials.json) | [`benchmarks/results/metal3_comparison.json`](benchmarks/results/metal3_comparison.json)
- Charts (HTML + 2x Retina PNG):
  1. [Prefill Throughput (2K to 128K)](benchmarks/results/charts/01_prefill_throughput.png)
  2. [Prefill Latency & TTFT (2K to 128K)](benchmarks/results/charts/02_prefill_latency_ttft.png)
  3. [Sustained Decode Throughput (1K to 128K)](benchmarks/results/charts/03_decode_throughput.png)
  4. [Speculative Acceptance Rate & `tau` (1K to 128K)](benchmarks/results/charts/04_specdec_efficiency.png)
  5. [Peak Memory Footprint (1K to 128K)](benchmarks/results/charts/05_peak_memory.png)
  6. [Headline Summary Card](benchmarks/results/charts/06_hero_summary.png)

## Methods & Quantization Disclosure

- **Target Weights:** Official NVFP4 (layers 0 to 19) & MXFP8 (layers 20 to 23) MoE weights mapped zero-copy via `mmap`, paired with opt-in load-time symmetric Q8G64 dense linears & unembed (`--q8-dense`; exact BF16 available via `--bf16-dense`). MoE routers and cross-pass controllers run in exact BF16/FP32.
- **Lossless Leviathan & SpecInfer Stochastic Verification:** Exact sequential without-replacement rejection sampling over DFlash 2's full `7x16x16` post-softcap selector lattice with temperature-calibrated proposals (`--draft-temp-scale 0.70`), verified by the built-in 250k-trial chi-squared self-test (`B=1` `chi2=8.32` PASS, `B=3` `chi2=10.07` PASS on both Metal 4 and Metal 3).
- **Hybrid-Q4 DFlash 2 Drafter + Kernel Fusion:** Load-time 5-step MSE-optimal Q4G64 MLP quantization (`--df2-quant mlp-q4`, `438 MiB` total GPU footprint) paired with zero-reduce In-TG Split-K GEMMs and fused SwiGLU-Q8 (`2.02 ms` wall / `1.70 ms` GPU on Metal 4).
- **Dual-Backend Metal 4.0 NAX + Metal 3.2 `simdgroup_matrix`:** All 36 Metal 4 NAX kernels (`28` target + `8` DFlash 2) have drop-in Metal 3.2 `simdgroup_matrix` equivalents with identical buffer layouts and dispatch grids (`metal3_port/INTEGRATION.md`).
- **Optional Zero-Cost CPU Suffix Cache (`--suffix` / `--no-suffix`):** Disabled (`--no-suffix`) across all published benchmarks; can be enabled with `--suffix --draft-mode adapt` for lossless acceleration on repetitive code editing and multi-pass rewriting.

## Build & Reproduce

```bash
# 1. Clone & build universal Metal 4.0 + Metal 3.2 binary (macOS 15.0+, zero external deps)
git clone https://github.com/jackryan225/ModelSmith.git
cd ModelSmith/inkling
make -j8

# 2. Verify lossless Leviathan & SpecInfer rejection sampling (CPU-only, <0.2s)
./build/inkling2-metal-turbo --self-test-leviathan
./build/inkling2-metal-turbo --force-metal3 --self-test-leviathan

# 3. Run GPU kernel unit test suite
make test

# 4. Download vanilla weights from Hugging Face (one-time)
hf download thinkingmachines/Inkling-2-Mini --local-dir ./models/Inkling-2-Mini
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./models/Inkling-2-Mini-DFlash2

# 5. Run hardware verify micro-benchmarks (Metal 4 or --force-metal3)
./build/inkling2-metal-turbo verify-bench \
  --model ./models/Inkling-2-Mini \
  --dflash2 ./models/Inkling-2-Mini-DFlash2

# 6. Single-command inference: Pure Neural (no suffix cache)
./build/inkling2-metal-turbo \
  --model ./models/Inkling-2-Mini \
  --dflash2 ./models/Inkling-2-Mini-DFlash2 \
  --draft-mode block8 --no-suffix --df2-quant mlp-q4 --q8-dense \
  --temperature 0.7 --top-p 1.0 --min-p 0.0 --top-k 0 \
  --leviathan --draft-temp-scale 0.70 --stream \
  --prompt "Explain Apple Silicon unified memory bandwidth and roofline bounds."

# 7. Reproduce full 120-trial benchmark suite & publication charts
python3 benchmarks/run_benchmark_suite.py
python3 benchmarks/run_metal3_comparison.py --n-trials 5
python3 benchmarks/generate_report_and_charts.py
```

Run `./build/inkling2-metal-turbo --help` for all CLI flags (`--force-metal3`, `--df2-quant`, `--draft-mode`, `--bf16-dense`, `--seed`, `bench`, `verify-bench`, etc.).

## Credits & License

MIT License. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for full upstream attribution to `thinkingmachines/Inkling-2-Mini`, `incoai/Inkling-2-Mini-DFlash2`, upstream `inkling2-metal`, Leviathan et al. (2023), SpecInfer (2024), and `basalt`.
