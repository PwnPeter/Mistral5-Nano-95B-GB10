<h1 align="center">Mistral 5 Nano 95B on NVIDIA DGX Spark GB10 (<code>SM 12.1a</code>) — 100% Native Weights</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 · Mistral 5 Nano 95B · 100% Native DFlash-2 MTP Vision" width="760">
</p>

<p align="center">
  <code>SM 12.1a</code>-optimized C++17/CUDA inference engine for <strong><code>mistralai/NemoChonk-Nano-95B-A7B-Preview</code></strong> on a single <strong>NVIDIA DGX Spark GB10 (128 GiB UMA)</strong> — keeping <strong>100% native target weights</strong>, <strong>Pixtral BF16 vision active</strong>, and lossless <strong>MTP + full-262K DFlash-2</strong> (<code>4/4 EXACT_512</code>, <code>0.0% [THINK]</code> tax, <strong>7,020.6 tok/s</strong> cold prefill).
</p>

<p align="center">
  <a href="#real-silicon-benchmarks">Benchmarks</a> ·
  <a href="#whats-optimized">What's Optimized</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Mistral 5 Nano 95B on NVIDIA DGX Spark GB10 — Key Performance Highlights" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="Mistral 5 Nano 95B on 1x NVIDIA DGX Spark GB10: 100% Native Engine vs Community Stacks" width="100%">
</p>

---

## Hardware & Clock Cap Disclosure

> **Every benchmark below was measured well below stock GPU boost frequency** under a quiet thermal cap:
> - **GPU clock cap:** `0–2,000 MHz` (`nvidia-smi -lgc 0,2000`) vs `3,003 MHz` stock max boost (**`-33.4%`**). Uncapped GB10 systems will score even higher across prefill and compute-bound passes.
> - **Hardware & Fidelity:** `1×` NVIDIA DGX Spark GB10 (`SM 12.1a`, `48 SMs`, `128 GiB` unified LPDDR5X, `273 GB/s`), CUDA `13.0` (`0` PTX 9.1, **`0` local-memory spills** across `3,837/3,837` linked kernel entries), **100% native target weights** (checkpoint-native MXFP4 experts + MXFP8/BF16 dense, zero NVFP4/INT4 target conversion), **Pixtral BF16 vision active (`0.53–0.55 s`)**, **`4/4 0.00000` logprob oracle**, and **`4/4 EXACT_512 PASS`** (`0` diff over 512 greedy tokens across AR, MTP, DFlash-2 linear, and DFlash-2 tree).

---

## Real-Silicon Benchmarks

### Live GB10 Measurements (`2,000 MHz` cap, 100% Native Target + Pixtral BF16 Vision)

| Workload | Mode | Cold PP (tok/s) | Decode (tok/s) | Fidelity & Notes |
| :--- | :--- | ---: | ---: | :--- |
| **Short C1 (Prose / Code / Low)** | Server DFlash-2 | 7,013.6 *(25.6K)* | **65.3 / 67.1 / 69.8** | 4/4 0.00000 · EXACT_512 |
| **Short C1 (Prose / Code / Low)** | Server MTP | **7,020.6** *(51.2K)* | **63.5 / 66.6 / 68.1** | 6,572.8 @ 6.5K PP |
| **Concurrent C4 / C8 (Sum)** | Server MTP | — | **162.2 / 236.8** | 158.5 / 232.2 agg |
| **Concurrent C4 / C8 (Sum)** | Server DFlash-2 | — | **161.0 / 232.3** | 158.2 / 228.5 agg |
| **100K Context (C1 / C4)** | Server DFlash-2 | **6,629.3** | **66.1 / 155.4** | C1 & 4/4 C4 needles PASS |
| **100K Context (C1 / C4)** | Server MTP | **6,750.4** | **67.7 / 156.7** | C1 needle PASS · 6,701 C4 PP |
| **CLI [THINK] (MTP / DF2-Lin / Tree)** | Hybrid Arbiter | — | **67.5 / 67.5 / 67.6** | **0.0% [THINK] tax** |
| **CLI Code (MTP / DF2-Lin / Tree)** | Full 262K | — | **103.3 / 92.0 / 98.8** | 64.0% acc · 3.84 ms/prop |

*Pixtral BF16 vision: **0.53–0.55 s** per real image · Boot: 28 s (`fp8_mtp`) / 33 s (`fp8_dflash2`) · 6/6 CUDA parity & host suites PASS (0 skipped).*

### Community Stacks on `1× GB10` (`Native` vs `Quantized`, verified 2026-12-29)

| Stack | Precision | Cold PP (tok/s) | C1 Decode (tok/s) | C4 / C8 & Source |
| :--- | :--- | ---: | ---: | :--- |
| **This Engine (2 GHz cap)** | **Native** MXFP8/4+BF16 | **7,021** *(51.2K)* | **65.3–69.8** *(103.3 CLI)* | **162.2 / 236.8** · Vision |
| PlusTen-AI v1.1.7 / v1.2 | **Native** MXFP8/4+BF16 | 5,756 *(32K)* | 55.7–65.6 | 137.2 / 205.2 · [GitHub](https://github.com/PlusTen-AI/Mistral-5-Nano-TP1-2) |
| SmallTide v0.4.4 Strict | **Native** pico12 BF16 | 4,838 *(8K)* | 60.2–66.8 | 140.7 / 216.2 · [Release](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) |
| SparkChonk 0.8 Strict | **Native** BF16+MXFP4 | 4,527 *(32K)* | 59.3–60.4 | 132.2 / 206.9 · [GitHub](https://github.com/Enntity/sparkchonk) |
| Alzeo v1.73.12 | **Native** Original | — | 60.7 | FP8 KV · [Evidence](https://github.com/hasso5703/alzeo/blob/v1.70.0/docs/mistral-5-nano-evidence.md) |
| Stock Mistral vLLM | **Native** BF16+MXFP4 | 2,457 *(27K)* | 19.2–29.5 | 65.6 C4 · Baseline |
| andginja/spark.cu v11.0.3 | Quant NVFP4+EAGLE3 | 11,134 *(32K)* | 94.5–121.8 | 245.0 / 350.5 · [GitHub](https://github.com/andginja/spark.cu) |
| SparkChonk v0.8.3 Spark | Quant NVFP4+DF2 | 11,646 *(32K)* | 110.3–114.4 | 219.7 / 330.9 · [GitHub](https://github.com/Enntity/sparkchonk) |
| Sparkles v3.23.0 Auto | Quant WHT16 NVFP4 | 8,866 *(32K)* | 101.8–113.5 | 208.9 / 318.5 · [Release](https://github.com/devteapot/Sparkles/releases/tag/v3.23.0) |
| Nosia v10.3.0 | Quant INT4+FP4 | 7,648 *(32K)* | 93.5–93.9 | 160.7 / 218.5 · [GitHub](https://github.com/dilolabs/nosia-nano) |

*`SGLang`, `TensorRT-LLM`, `llama.cpp`, and `Strata` have no verified public `1× GB10` native Mistral 5 Nano benchmarks as of 2026-12-29.*

---

## What's Optimized

- **Zero-Redundant-Quant MXFP8 Prefill (`7,020.6 tok/s` @ `51.2K`):** Eliminates 88 standalone activation quantization passes per prefill chunk (`fc1`, `fc2`, `gdp_out`) with fused `tap_pack` on all 5 tap layers — beating every external native GB10 engine by **`+22%` to `+55%`** even at `2,000 MHz` cap.
- **Full-262K DFlash-2 Proposer (`3.84 ms/prop`, `98.8 tok/s` Tree Code):** Keeps full Tekken v15 `262,144`-token coverage (`70%` of ASCII code tokens live above `65,536`) accelerated by 4-way Split-K retiled NVFP4 `w.down` (`192` CTAs = `4/SM` on GB10), cached-panel `draft_screen`, and 2-pass `WarpMergeSort` `shortlist_2k`.
- **Zero-Tax `[THINK]` Hybrid `MTP <-> DFlash-2` Arbiter (`0.0%` tax):** Immediately switches to native 64K MTP on `[THINK]` and back to DFlash-2 on `[/THINK]`, buffering tap rows in a 64-row deferred-commit staging buffer to eliminate the `44.2 MB/cycle` KV commit tax during reasoning (`67.6` DF2 = `67.5` MTP).
- **Fused 8-Row Dense `Linear8` MQA & Server Adaptive `Tree8`:** Packs all 4 causal pairs (`B=8`) into a single split-K scratch pass (`1.67×` faster, `0-ULP` bytewise exact), eliminates double-read `Linear6` splits, and auto-enables `Tree8` at `B=1` in `sparkles_server`.
- **Concurrent Batching (`236.8 C8` / `162.2 C4`) & Exact Parity:** Single-read `T=5..8` BF16/MoE kernels, PDL-chained MoE reduce + RMSNorm fusion, 3-tier exact Q2 top-k selector, and strict `B=1` ordered accumulation deliver **`4/4 0.00000` logprobs** and **`4/4 EXACT_512 PASS`** ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).

---

## Quick Start

Requires NVIDIA DGX Spark GB10 (`sm_121a`, `128 GiB` UMA), CUDA `13.0+`, `g++` (C++17), `gcc` (C11), and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) safetensors (plus optional [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) drafter weights — neither included).

```bash
# 1. Build the SM 12.1a Mistral 5 Nano engine & server (0 PTX 9.1, 0 spills)
make -j$(nproc) CUDA_HOME=/usr/local/cuda-13.0 \
  ENABLE_QWEN4=0 ENABLE_INKLING2=0 ENABLE_GLIMMER=0 ENABLE_M5=1 all

# 2. Serve 100% native weights with Pixtral BF16 vision and MTP or DFlash-2
./build/sparkles serve --arch m5 --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --dense-mode fp8 --port 8080

# Optional: add lossless full-262K DFlash-2 + zero-tax [THINK] hybrid arbiter
./build/sparkles serve --arch m5 --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --dense-mode fp8 --dflash2 /path/to/NemoChonk-Nano-95B-A7B-DFlash2 --port 8080
```

Query via OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`) endpoints, or run `make test-m5` to verify the full 6-suite parity and PTX/spill audit.

---

## License & Attribution

- **Engine Upstream:** Built upon [**devteapot/Sparkles**](https://github.com/devteapot/Sparkles) (`Copyright (c) 2026 Sparkles Contributors`, MIT License).
- **Model & Drafter Weights (not included):** Official weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview); optional DFlash-2 drafter from [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Mandatory Attribution:** **MIT License** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting both **PwnPeter** and **Sparkles Contributors**.
