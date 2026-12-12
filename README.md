# ModelSmith

High-performance bare-metal inference engines for Apple Silicon and consumer GPUs. Built in standalone C++20, Objective-C++, and custom Metal / GPU kernels with zero framework overhead.

Built by [Jack Ryan](https://jackryan.ai) | MIT License

![ModelSmith Inkling: Metal Inference Engine](assets/01_modelsmith_inkling_hero.png)

## Engines in This Monorepo

ModelSmith is structured as a unified monorepo for standalone, model-specific bare-metal inference engines across Apple Silicon (Metal 4.0 NAX + Metal 3.2) and upcoming CUDA targets.

| Directory | Engine | Status | Hardware Targets | License | Highlights |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`inkling/`](inkling/) | **ModelSmith Inkling** | **Released (`v0.1.0`)** | Apple Silicon M1 to M5 (Metal 4.0 NAX + Metal 3.2 `simdgroup_matrix`) | MIT | Bare-metal C++20/Metal engine for vanilla `thinkingmachines/Inkling-2-Mini` + `incoai/Inkling-2-Mini-DFlash2`. Zero Python, zero MLX, zero llama.cpp. `137.0 tok/s` 8K coding decode, `2,499 tok/s` 2K prefill, up to `128K` context. |

*Additional Apple Silicon and CUDA engines will drop in as sibling directories alongside `inkling/`.*

## ModelSmith Inkling: Verified Apple M5 Max Benchmarks

All headline figures are measured on **Apple M5 Max (40-core GPU, 128 GiB unified memory, macOS 26.5)** running **vanilla Hugging Face weights** (`thinkingmachines/Inkling-2-Mini` rev `b85c3cfa` + `incoai/Inkling-2-Mini-DFlash2` rev `4f9088ea`), single-stream (`batch_size = 1`), full KV and drafter reset between every trial, 5 distinct non-repetitive open-source prompts per context length (`65/65` exact `o200k` token audit PASS), and pure-neural decoding (`--no-suffix`, lossless Leviathan / SpecInfer verification).

| Workload / Metric | Context | Mean Throughput | 95% Student's *t* CI (`n=5`) | Notes |
| :--- | :--- | ---: | :--- | :--- |
| **Coding Greedy Decode (`T=0.0`, DFlash 2 `block8`)** | 8K | **137.0 tok/s** | `[129.1, 144.8]` | `tau = 4.37` tok/pass (peak `153.7` @ 1K) |
| **Prose Stochastic Decode (`T=0.7`, DFlash 2 `block8`)** | 8K | **77.5 tok/s** | `[66.3, 88.8]` | `tau = 2.47` tok/pass, lossless Leviathan (`seeds 101..505`) |
| **Standard Metal Baseline (`M=1`, no drafter)** | 8K | **74.9 / 73.5 tok/s** | `[72.0, 77.9]` / `[70.3, 76.8]` | Coding (`T=0.0`) / Prose (`T=0.7`), `tau = 1.00` |
| **Coding Greedy Decode (`T=0.0`, DFlash 2 `block8`)** | 128K | **85.9 tok/s** | `[55.3, 116.4]` | `tau = 3.79` tok/pass, `27.68 GiB` Peak Metal |
| **Prose Stochastic Decode (`T=0.7`, DFlash 2 `block8`)** | 128K | **52.4 tok/s** | `[44.3, 60.5]` | `tau = 2.36` tok/pass, `27.68 GiB` Peak Metal |
| **Cold Prompt Prefill (Wall)** | 2K | **2,499.0 tok/s** | `[2,474.8, 2,523.3]` | `0.82 s` TTFT (`CV = 0.78%`), `23.71 GiB` Peak Metal |
| **Cold Prompt Prefill (Wall)** | 8K / 32K / 64K / 128K | **2,264 / 1,728 / 1,417 / 1,104 tok/s** | `CV = 1.39% to 3.70%` | Linear memory growth up to `27.65 GiB` @ 128K |
| **Raw Metal DRAM Read Bandwidth** | 2 GiB | **562.86 / 614 GB/s** | `91.7%` peak (`553.24 GB/s` sustained) | Verified standalone Metal memory bandwidth microbenchmark |

### Context Scaling & Apple Silicon M1 to M5 Compatibility

ModelSmith Inkling compiles a single macOS 15.0+ universal binary containing both **Metal 4.0 NAX** (M5 family) and **Metal 3.2 `simdgroup_matrix`** (M1 to M4 fallback, testable on M5 via `--force-metal3` with `75/75` kernel parity PASS at `cos_sim = 1.0000000`).

![Context Scaling and Cross-Mac Performance Matrix](assets/02_modelsmith_inkling_scaling_and_macs.png)

### Methodology & Lossless Quality Parity

Every benchmark trial runs cold and interleaved with full KV and drafter reset, AC power, `CPU_Speed_Limit = 100%`, and mathematically exact Leviathan / SpecInfer rejection sampling (`250k`-trial chi-squared self-test `PASS`, `max_abs_err = 0.00128`).

![Methodology and Lossless Verification](assets/03_modelsmith_inkling_methodology.png)

## Quickstart: Build & Run ModelSmith Inkling

Requires macOS 15.0+ with Xcode Command Line Tools (`clang++` and `xcrun metal`) and a Mac with `>= 24 GB` unified memory (`>= 32 GB` recommended for 32K to 128K context). Zero Python, PyTorch, MLX, or external C++ libraries required to build or run.

```bash
# 1. Clone the repository and build universal Metal 4.0 + Metal 3.2 binaries
git clone https://github.com/jackryan225/ModelSmith.git
cd ModelSmith/inkling
make -j8

# 2. Verify lossless Leviathan / SpecInfer rejection sampling (CPU-only, <0.2s)
./build/inkling2-metal-turbo --self-test-leviathan
./build/inkling2-metal-turbo --force-metal3 --self-test-leviathan

# 3. Download vanilla weights from Hugging Face (one-time)
hf download thinkingmachines/Inkling-2-Mini --local-dir ./models/Inkling-2-Mini
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./models/Inkling-2-Mini-DFlash2

# 4. Run single-command pure-neural inference
./build/inkling2-metal-turbo \
  --model ./models/Inkling-2-Mini \
  --dflash2 ./models/Inkling-2-Mini-DFlash2 \
  --draft-mode block8 --no-suffix --df2-quant mlp-q4 --q8-dense \
  --temperature 0.7 --top-p 1.0 --min-p 0.0 --top-k 0 \
  --leviathan --draft-temp-scale 0.70 --stream \
  --prompt "Explain Apple Silicon unified memory bandwidth and roofline bounds."
```

## Documentation & Reproducibility

- Engine README & CLI reference: [`inkling/README.md`](inkling/README.md)
- Full 120-trial Statistical Report (Mean, Median, SD, Min, Max, CV, 95% Student's *t* CIs, ITL percentiles, variance audit): [`inkling/REPORT.md`](inkling/REPORT.md)
- Complete Benchmark Suite, 65 audited prompts, raw CSV/JSON data, and interactive dashboard: [`inkling/benchmarks/`](inkling/benchmarks/) ([`dashboard.html`](inkling/benchmarks/results/dashboard.html) | [`trials.csv`](inkling/benchmarks/results/trials.csv) | [`trials.json`](inkling/benchmarks/results/trials.json))
- Metal 3.2 `simdgroup_matrix` Fallback Integration Guide: [`inkling/metal3_port/INTEGRATION.md`](inkling/metal3_port/INTEGRATION.md)

## License & Attribution

Released under the [MIT License](LICENSE). Model weights are not bundled and remain governed by their upstream licenses. See [`inkling/NOTICE`](inkling/NOTICE) for full upstream attribution.
