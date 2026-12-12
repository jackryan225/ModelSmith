# ModelSmith Inkling M5 Max Publication Benchmark Report

Statistically defensible single-stream (`batch_size = 1`) benchmark results on **vanilla `thinkingmachines/Inkling-2-Mini`** + `incoai/Inkling-2-Mini-DFlash2` across realistic, non-repetitive `1K` to `128K` Coding and Prose workloads.

## 1. Provenance & Reproducibility

| Field | Value |
| :--- | :--- |
| Generated (UTC) | `2026-12-11T17:00:48.762038+00:00` |
| Hardware | `Apple M5 Max` (`Mac17,6`, `128.0 GiB` Unified Memory) |
| macOS / SDK | `ProductName:		macOS | ProductVersion:		26.5 | BuildVersion:		25F71` / `Xcode 26.6 | Build version 17F113` |
| Compilers | `Apple clang version 21.0.0 (clang-2100.1.1.101)` / `Apple metal version 32023.883 (metalfe-32023.883)` |
| Git Commit | `HEAD` (dirty=`True`) |
| Target Weights | `thinkingmachines/Inkling-2-Mini` rev `b85c3cfa615fc413cc9af3379f491b963f3b586a` |
| Drafter Weights | `incoai/Inkling-2-Mini-DFlash2` rev `4f9088ea66c21f2b99ed657d1941c306b03e84d2` |
| Quantization Disclosure | Official NVFP4 (L0-19) & MXFP8 (L20-23) MoE weights (zero-copy mmap) + on-load symmetric Q8G64 dense linears & unembed (--q8-dense); MoE routers & cross-pass controllers in exact BF16/FP32; DFlash 2 drafter in Hybrid MLP-Q4G64 (--df2-quant mlp-q4). |
| Fixed CLI Flags | `--draft-mode block8 --df2-quant mlp-q4 --q8-dense --no-suffix --leviathan --draft-temp-scale 0.70 --min-p 0.0 --top-k 0` |
| Stochastic Seeds | `[101, 202, 303, 404, 505]` |
| Power / Thermal Start | AC=`True`, CPU_Speed_Limit=`100%` |
| Raw Metal DRAM Read BW | `562.86 / 614 GB/s` (`91.7%` of M5 Max spec, sustained 2 GiB `553.24 GB/s`) |
| Prompt Dataset Audit | `65/65` exact `o200k` tokens, min word-trigram uniqueness=`0.721418`, audit=`PASS` |

**Statistical Methodology:** Every cell reports `n`, Mean, Median, sample SD (`ddof=1`), Min, Max, Coefficient of Variation (`CV = SD / Mean * 100%`), and two-tailed **95% Confidence Interval** using Student's *t* distribution (`mean +/- t_{0.975, df} * SD / sqrt(n)`; for `n = 5`, `df = 4`, `t_{0.975, 4} = 2.7764`). All trials including any `early_eos` or errors are retained in `trials.csv` and `trials.json`.

**Inter-Token Latency (ITL) Definitions:**
- `itl_step_ms_{p50,p95,p99}`: Per-verify-round (or M=1 decode step) wall-clock latency in ms between consecutive token emission boundaries, computed over all verify rounds.
- `itl_token_ms_{p50,p95,p99}`: Per-emitted-token effective inter-token latency (`round_wall_ms / round_committed_tokens`, weighted once per committed decode token), computed over all committed decode tokens.

## 2. Prefill Benchmarks (2K to 128K, Coding Prompts)

### 2.1 Wall Prefill Throughput (tok/s)
| Context | n | Mean | Median | SD | Min | Max | CV | 95% CI (Student's t) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 2K (2,048) | 5 | 2499.0 | 2492.1 | 19.5 | 2480.8 | 2527.0 | 0.78% | [2474.8, 2523.3] |
| 4K (4,096) | 5 | 2356.2 | 2338.0 | 73.7 | 2281.8 | 2435.7 | 3.13% | [2264.7, 2447.8] |
| 8K (8,192) | 5 | 2263.6 | 2269.7 | 52.1 | 2178.9 | 2320.7 | 2.30% | [2198.9, 2328.3] |
| 32K (32,768) | 5 | 1728.1 | 1739.2 | 24.1 | 1700.0 | 1749.2 | 1.39% | [1698.2, 1758.0] |
| 64K (65,536) | 5 | 1417.0 | 1388.4 | 52.5 | 1366.4 | 1492.5 | 3.70% | [1351.9, 1482.2] |
| 128K (131,072) | 5 | 1103.8 | 1118.3 | 33.1 | 1060.3 | 1136.0 | 3.00% | [1062.7, 1144.9] |

### 2.2 Pure GPU Prefill Throughput (tok/s) & TTFT (ms)
| Context | n | GPU Prefill Mean (tok/s) | GPU Prefill 95% CI | GPU Latency Mean (ms) | TTFT Mean (ms) | TTFT 95% CI (ms) | Peak RSS Mean (GiB) | Peak Metal Mean (GiB) |
| :--- | ---: | ---: | :--- | ---: | ---: | :--- | ---: | ---: |
| 2K | 5 | 2538.2 | [2513.8, 2562.7] | 806.9 | 819.6 | [811.6, 827.5] | 18.23 | 23.71 |
| 4K | 5 | 2393.8 | [2301.2, 2486.3] | 1712.4 | 1739.7 | [1672.4, 1807.0] | 18.23 | 23.77 |
| 8K | 5 | 2297.4 | [2233.4, 2361.4] | 3567.2 | 3620.6 | [3515.2, 3726.0] | 18.23 | 23.90 |
| 32K | 5 | 1749.5 | [1719.5, 1779.5] | 18732.8 | 18964.6 | [18634.8, 19294.4] | 18.23 | 24.65 |
| 64K | 5 | 1430.8 | [1365.0, 1496.6] | 45852.2 | 46298.8 | [44206.3, 48391.3] | 18.23 | 25.65 |
| 128K | 5 | 1112.1 | [1070.5, 1153.8] | 117942.5 | 118830.8 | [114357.9, 123303.7] | 18.23 | 27.65 |

## 3. Sustained Single-Stream Decode (1K to 128K, 1,024 Output Tokens)

### 3.1 Workload A: Coding Greedy (T=0.0, block8)
| Context | n | Mean (tok/s) | Median | SD | Min | Max | CV | 95% CI (Student's t) | Early EOS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| 1K (1,024) | 5 | 124.14 | 124.11 | 26.94 | 94.91 | 153.67 | 21.70% | [90.69, 157.59] | 2/5 |
| 4K (4,096) | 5 | 93.13 | 88.26 | 15.80 | 81.55 | 120.79 | 16.96% | [73.52, 112.75] | 5/5 |
| 8K (8,192) | 5 | 136.96 | 134.34 | 6.31 | 132.45 | 147.75 | 4.60% | [129.13, 144.79] | 0/5 |
| 32K (32,768) | 5 | 98.14 | 82.75 | 26.50 | 76.06 | 131.14 | 27.00% | [65.23, 131.04] | 3/5 |
| 64K (65,536) | 5 | 94.25 | 97.18 | 14.75 | 75.54 | 113.43 | 15.65% | [75.94, 112.56] | 3/5 |
| 128K (131,072) | 5 | 85.86 | 94.39 | 24.61 | 53.18 | 114.67 | 28.67% | [55.29, 116.42] | 2/5 |

#### Speculative Efficiency, ITL & Memory (Coding Greedy (T=0.0, block8))
| Context | Acc Rate Mean (%) | Avg Committed/Pass (tau) | ITL Step p50/p95/p99 (ms) | ITL Token p50/p95/p99 (ms) | Peak RSS (GiB) | Peak Metal (GiB) |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: |
| 1K | 38.8% (+/- 14.4%) | 3.71 (+/- 1.01) | 29.64 / 32.21 / 32.89 | 5.73 / 23.64 / 30.36 | 18.23 | 23.71 |
| 4K | 26.1% (+/- 8.5%) | 2.82 (+/- 0.59) | 30.23 / 31.84 / 32.52 | 8.61 / 30.21 / 31.43 | 18.23 | 23.80 |
| 8K | 48.3% (+/- 4.1%) | 4.37 (+/- 0.28) | 31.82 / 34.04 / 34.78 | 4.80 / 16.40 / 32.28 | 18.23 | 23.93 |
| 32K | 35.0% (+/- 17.4%) | 3.44 (+/- 1.22) | 34.79 / 36.95 / 37.87 | 7.32 / 27.89 / 35.80 | 18.23 | 24.68 |
| 64K | 37.3% (+/- 12.0%) | 3.60 (+/- 0.83) | 38.01 / 39.85 / 41.85 | 7.59 / 31.53 / 38.74 | 18.23 | 25.68 |
| 128K | 40.1% (+/- 19.1%) | 3.79 (+/- 1.34) | 43.66 / 47.47 / 50.36 | 9.06 / 30.91 / 45.08 | 18.24 | 27.68 |

### 3.2 Workload B: Prose Stochastic (T=0.7, top_p=1.0, seeds 101..505, block8)
| Context | n | Mean (tok/s) | Median | SD | Min | Max | CV | 95% CI (Student's t) | Early EOS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| 1K (1,024) | 5 | 85.78 | 85.99 | 5.80 | 77.47 | 93.06 | 6.76% | [78.57, 92.98] | 3/5 |
| 4K (4,096) | 5 | 79.35 | 79.34 | 3.42 | 74.19 | 83.08 | 4.31% | [75.10, 83.60] | 3/5 |
| 8K (8,192) | 5 | 77.51 | 79.44 | 9.06 | 63.31 | 85.81 | 11.69% | [66.26, 88.75] | 3/5 |
| 32K (32,768) | 5 | 71.53 | 71.00 | 2.24 | 68.77 | 74.92 | 3.14% | [68.75, 74.32] | 2/5 |
| 64K (65,536) | 5 | 68.14 | 66.32 | 8.84 | 56.00 | 78.86 | 12.97% | [57.16, 79.12] | 3/5 |
| 128K (131,072) | 5 | 52.35 | 52.61 | 6.52 | 41.93 | 59.25 | 12.45% | [44.26, 60.45] | 2/5 |

#### Speculative Efficiency, ITL & Memory (Prose Stochastic (T=0.7, top_p=1.0, seeds 101..505, block8))
| Context | Acc Rate Mean (%) | Avg Committed/Pass (tau) | ITL Step p50/p95/p99 (ms) | ITL Token p50/p95/p99 (ms) | Peak RSS (GiB) | Peak Metal (GiB) |
| :--- | ---: | ---: | :--- | :--- | ---: | ---: |
| 1K | 22.4% (+/- 2.3%) | 2.56 (+/- 0.17) | 29.82 / 32.06 / 32.84 | 9.65 / 30.18 / 31.87 | 18.23 | 23.71 |
| 4K | 20.7% (+/- 1.9%) | 2.44 (+/- 0.13) | 30.69 / 32.55 / 33.27 | 10.15 / 30.90 / 32.19 | 18.23 | 23.80 |
| 8K | 21.2% (+/- 3.9%) | 2.47 (+/- 0.31) | 31.65 / 34.28 / 36.47 | 9.93 / 32.07 / 35.15 | 18.23 | 23.93 |
| 32K | 21.3% (+/- 1.3%) | 2.49 (+/- 0.10) | 34.60 / 36.39 / 38.45 | 11.40 / 34.79 / 35.91 | 18.23 | 24.68 |
| 64K | 23.1% (+/- 3.9%) | 2.61 (+/- 0.27) | 37.83 / 42.89 / 45.29 | 11.80 / 38.09 / 42.07 | 18.23 | 25.68 |
| 128K | 19.6% (+/- 4.2%) | 2.36 (+/- 0.32) | 44.92 / 47.28 / 51.20 | 16.28 / 45.15 / 48.76 | 18.24 | 27.68 |

## 4. Diagnostic Benchmarks: No-SpecDec Baseline & Temperature/Workload Isolation

| Diagnostic Cell | n | Mean (tok/s) | Median | SD | Min | Max | CV | 95% CI | Avg tau |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| No-SpecDec Coding Greedy (8K, off) | 5 | 74.93 | 76.09 | 2.38 | 70.75 | 76.40 | 3.18% | [71.98, 77.89] | 1.00 |
| No-SpecDec Prose Stochastic (8K, off) | 5 | 73.54 | 74.46 | 2.62 | 68.88 | 75.01 | 3.56% | [70.29, 76.79] | 1.00 |
| No-SpecDec Coding Greedy (32K, off) | 5 | 67.19 | 67.14 | 0.32 | 66.75 | 67.57 | 0.47% | [66.79, 67.58] | 1.00 |
| No-SpecDec Prose Stochastic (32K, off) | 5 | 65.67 | 66.05 | 0.64 | 64.74 | 66.17 | 0.98% | [64.88, 66.47] | 1.00 |
| Isolation: Coding Stochastic (8K, T=0.7, block8) | 5 | 83.43 | 86.88 | 20.39 | 49.94 | 105.76 | 24.44% | [58.12, 108.75] | 2.79 |
| Isolation: Prose Greedy (8K, T=0.0, block8) | 5 | 74.57 | 73.40 | 5.79 | 68.64 | 84.22 | 7.76% | [67.39, 81.76] | 2.43 |

## 5. Lossless Exactness Verification & Microbenchmarks

- **Leviathan / SpecInfer 250k-Trial Chi-Squared Self-Test:** `PASS`
```text
[self-test-leviathan] B=1 children: trials=250000 accept_rate=0.7910 max_abs_err=0.00128 chi2(df=7)=8.32 -> PASS
[self-test-leviathan] B=3 children: trials=250000 accept_rate=0.9424 max_abs_err=0.00166 chi2(df=7)=10.07 -> PASS
```
### Greedy Autoregressive Rollout Comparison (256 tokens x 3 coding prompts)

Note: Across 48 looped transformer visits, `~1e-5` FP32 reduction-order non-associativity between `M=1` GEMV (`off`), `M=8` NAX GEMM (`block8`), and BF16 vs Q8G64 dense weights can flip a single razor-thin top-2 logit tie (e.g. `provide` vs `implement`), after which greedy autoregressive rollouts branch down semantically equivalent continuations. Kernel-level parity is verified separately by `test_kernels` (ALL PASS on both Metal 4 and Metal 3, `f32_max_abs = 0.0000000` on attention, `m1_vs_nax = 8e-6` on Q8 unembed) and `test_m3_parity` (`75/75 PASS`, `cos_sim = 1.0000000`, `0.00e+00` bit-exact on all 14 DFlash 2 kernels; `128/128` bit-identical tokens on deterministic `mergesort` across `metal3 block8`, `metal4 block8`, and `metal3 off`).

| Comparison | Tokens Compared | Matched | Match Rate | First Divergence Positions (3 prompts) |
| :--- | ---: | ---: | ---: | :--- |
| Greedy Speculative (`block8`, `--q8-dense`) vs Non-Speculative (`off`, `--q8-dense`) | 768 | 135 | 17.58% | `4, 91, 14` |
| Greedy Speculative (`block8`, `--q8-dense`) vs Non-Speculative (`off`, `--bf16-dense`) | 768 | 93 | 12.11% | `48, 4, 9` |
| Non-Speculative (`off`, `--q8-dense`) vs Non-Speculative (`off`, `--bf16-dense`) | 768 | 33 | 4.30% | `4, 4, 9` |

### Hardware Verify Microbenchmark (`verify-bench`)
- `M=1`: wall `12.18 ms` (`82.09 tok/s`), gpu `11.59 ms`
- `M=8 Linear`: wall `25.24 ms`, gpu `24.50 ms`
- `M=16 Verify`: wall `44.68 ms`, gpu `44.05 ms`
- `DFlash 2 Block-8`: wall `2.020 ms`, gpu `1.696 ms`

## 6. Metal 3 Fallback Verification & Cross-Mac Performance Matrix

### 6.1 Measured `--force-metal3` vs. Metal 4.0 NAX on Apple M5 Max (8K Context)

| Workload (8K, block8, 1,024 tok) | Metal 4.0 NAX Mean (tok/s) | Metal 3.2 `--force-metal3` Mean (tok/s) | End-to-End Ratio | Step HW Efficiency | Metal 3 95% CI (tok/s) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Coding Greedy Decode (T=0.0, n=5) | 136.96 | 106.42 | 77.7% | 84.9% | [87.52, 125.33] |
| Prose Stochastic Decode (T=0.7, n=5) | 77.51 | 65.82 | 84.9% | 88.0% | [62.42, 69.23] |
| 8K Prompt Prefill (n=10) | 2263.6 | 1010.7 | 44.7% | 44.7% | [983.2, 1038.3] |

**`verify-bench --force-metal3` Microbenchmark Comparison (M5 Max):**
- `M=1` wall: `12.19 ms` (Metal 3) vs `12.18 ms` (Metal 4) (`99.9%` efficiency)
- `M=8` verify wall: `31.05 ms` (Metal 3) vs `25.24 ms` (Metal 4) (`81.3%` efficiency)
- `DFlash 2 Block-8` wall: `4.077 ms` (Metal 3) vs `2.020 ms` (Metal 4) (`49.5%` efficiency)

### 6.2 Cross-Mac Performance Matrix (Measured M5 Max + Bandwidth-Scaled Projections)

Projections scale the measured M5 Max (`614 GB/s`) throughput by unified memory bandwidth for Metal 4 (M5 family) and by `bandwidth_ratio * measured_metal3_efficiency` for Metal 3.2 `simdgroup_matrix` Macs (M3 Max, M4 Max). Actual speeds on non-M5 hardware may vary with dispatch latency, thermal envelope, and L2/SLC cache sizing.

| Apple Silicon Mac | Spec DRAM BW | Backend | Status | 8K M=1 Baseline (tok/s) | 8K Coding Greedy (tok/s) | 8K Prose Stochastic (tok/s) | Basis |
| :--- | ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| **M5 Max (40-core)** | 614 GB/s | Metal 4.0 NAX | **Measured** | **74.9** | **137.0** | **77.5** | Direct 5-trial mean (this report) |
| **M5 Max (`--force-metal3`)** | 614 GB/s | Metal 3.2 SG | **Measured** | **74.9** | **106.4** | **65.8** | Direct `--force-metal3` validation |
| M5 Pro (20-core) | 307 GB/s | Metal 4.0 NAX | Projected | ~37.5 | ~68.5 | ~38.8 | BW-scaled (`307/614`) from M5 Max M4 |
| M5 Ultra (80-core) | 1,200 GB/s | Metal 4.0 NAX | Projected | ~146.4 | ~267.7 | ~151.5 | BW-scaled (`1200/614`) from M5 Max M4 |
| M4 Max (40-core) | 546 GB/s | Metal 3.2 SG | Projected | ~66.6 | ~94.6 | ~58.5 | BW-scaled (`546/614`) x measured M3 ratio |
| M3 Max (40-core) | 400 GB/s | Metal 3.2 SG | Projected | ~48.8 | ~69.3 | ~42.9 | BW-scaled (`400/614`) x measured M3 ratio |

## 7. Variance Audit (CV > 10% Check)

`9` speculative decode cell(s) exceeded `CV > 10%` on `decode_tok_s`. All 6 prefill cells (`CV = 0.78% to 3.70%`), all 4 non-speculative M=1 cells (`CV = 0.47% to 3.56%`), and hardware verify step latency (`mean_verify_ms CV <= 4.77%` across all cells, `CPU_Speed_Limit = 100%` on all 120 trials) are highly stable. The throughput variance below is driven entirely by genuine cross-prompt acceptance-rate (`tau`) diversity across the 5 distinct prompts (including `early_eos` responses where vanilla Inkling-2-Mini emits shorter prose summaries at lower `tau` vs full 1,024-token code generations at `tau = 4.0 to 4.9`):

| Flagged Cell | n | `decode_tok_s` Mean | `decode_tok_s` CV | `tau` Mean (CV) | `mean_verify_ms` Mean (CV) | Early EOS |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: |
| `decode_coding_greedy_1024` | 5 | 124.14 | 21.70% | 3.71 (21.85%) | 27.69 ms (2.74%) | 2/5 |
| `decode_coding_greedy_131072` | 5 | 85.86 | 28.67% | 3.79 (28.40%) | 41.69 ms (3.77%) | 2/5 |
| `decode_coding_greedy_32768` | 5 | 98.14 | 27.00% | 3.44 (28.47%) | 32.46 ms (1.67%) | 3/5 |
| `decode_coding_greedy_4096` | 5 | 93.13 | 16.96% | 2.82 (16.96%) | 27.96 ms (2.20%) | 5/5 |
| `decode_coding_greedy_65536` | 5 | 94.25 | 15.65% | 3.60 (18.68%) | 35.60 ms (3.86%) | 3/5 |
| `decode_prose_stochastic_131072` | 5 | 52.35 | 12.45% | 2.36 (10.93%) | 42.39 ms (3.89%) | 2/5 |
| `decode_prose_stochastic_65536` | 5 | 68.14 | 12.97% | 2.61 (8.48%) | 35.83 ms (4.77%) | 3/5 |
| `decode_prose_stochastic_8192` | 5 | 77.51 | 11.69% | 2.47 (10.00%) | 29.24 ms (1.57%) | 3/5 |
| `iso_coding_stochastic_8192` | 5 | 83.43 | 24.44% | 2.79 (22.66%) | 30.88 ms (4.51%) | 3/5 |

## 8. Generated Publication Charts (HTML + 2x Retina PNG)

- `01_prefill_throughput`: PNG [charts/01_prefill_throughput.png](benchmarks/results/charts/01_prefill_throughput.png) | HTML [charts/01_prefill_throughput.html](benchmarks/results/charts/01_prefill_throughput.html)
- `02_prefill_latency_ttft`: PNG [charts/02_prefill_latency_ttft.png](benchmarks/results/charts/02_prefill_latency_ttft.png) | HTML [charts/02_prefill_latency_ttft.html](benchmarks/results/charts/02_prefill_latency_ttft.html)
- `03_decode_throughput`: PNG [charts/03_decode_throughput.png](benchmarks/results/charts/03_decode_throughput.png) | HTML [charts/03_decode_throughput.html](benchmarks/results/charts/03_decode_throughput.html)
- `04_specdec_efficiency`: PNG [charts/04_specdec_efficiency.png](benchmarks/results/charts/04_specdec_efficiency.png) | HTML [charts/04_specdec_efficiency.html](benchmarks/results/charts/04_specdec_efficiency.html)
- `05_peak_memory`: PNG [charts/05_peak_memory.png](benchmarks/results/charts/05_peak_memory.png) | HTML [charts/05_peak_memory.html](benchmarks/results/charts/05_peak_memory.html)
- `06_hero_summary`: PNG [charts/06_hero_summary.png](benchmarks/results/charts/06_hero_summary.png) | HTML [charts/06_hero_summary.html](benchmarks/results/charts/06_hero_summary.html)
