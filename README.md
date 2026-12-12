![ModelSmith](assets/modelsmith_banner.png)

High-performance bare-metal inference engines for Apple Silicon and consumer GPUs. Built in standalone C++20, Objective-C++, and custom Metal / GPU kernels with zero framework overhead.

Built by [Jack Ryan](https://jackryan.ai) | [MIT License](LICENSE) | [Latest Release (`v0.1.0-inkling`)](https://github.com/jackryan225/ModelSmith/releases/tag/v0.1.0-inkling)

## Engines in This Monorepo

ModelSmith is structured as a unified monorepo for standalone, model-specific bare-metal inference engines across Apple Silicon (Metal 4.0 NAX + Metal 3.2) and upcoming CUDA targets.

| Directory | Engine | Release | Hardware Targets | License | Highlights |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`inkling/`](inkling/) | **ModelSmith Inkling** | [`v0.1.0-inkling`](https://github.com/jackryan225/ModelSmith/releases/tag/v0.1.0-inkling) | Apple Silicon M1 to M5 (Metal 4.0 NAX + Metal 3.2 `simdgroup_matrix`) | MIT | Bare-metal C++20/Metal engine for vanilla `thinkingmachines/Inkling-2-Mini` + `incoai/Inkling-2-Mini-DFlash2`. Zero Python, zero MLX, zero llama.cpp. `137.0 tok/s` 8K coding decode (`T=0.0`), `77.5 tok/s` 8K prose decode (`T=0.7`), `2,499 tok/s` 2K prefill, up to `128K` context. |

*Full benchmark charts, 128K context scaling curves, cross-Mac performance matrix, and methodology cards are published in the [`v0.1.0-inkling` Release](https://github.com/jackryan225/ModelSmith/releases/tag/v0.1.0-inkling) and [`inkling/REPORT.md`](inkling/REPORT.md).*

## Quickstart: ModelSmith Inkling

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

- Release notes & benchmark cards: [`v0.1.0-inkling`](https://github.com/jackryan225/ModelSmith/releases/tag/v0.1.0-inkling)
- Engine README & CLI reference: [`inkling/README.md`](inkling/README.md)
- Full 120-trial Statistical Report: [`inkling/REPORT.md`](inkling/REPORT.md)
- Benchmark suite, 65 audited prompts, raw CSV/JSON data, and interactive dashboard: [`inkling/benchmarks/`](inkling/benchmarks/) ([`dashboard.html`](inkling/benchmarks/results/dashboard.html) | [`trials.csv`](inkling/benchmarks/results/trials.csv) | [`trials.json`](inkling/benchmarks/results/trials.json))
- Metal 3.2 `simdgroup_matrix` Fallback Integration Guide: [`inkling/metal3_port/INTEGRATION.md`](inkling/metal3_port/INTEGRATION.md)

## License & Attribution

Released under the [MIT License](LICENSE). Model weights are not bundled and remain governed by their upstream licenses. See [`inkling/NOTICE`](inkling/NOTICE) for full upstream attribution.
