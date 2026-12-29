<h1 align="center">Mistral 5 Nano 95B on NVIDIA DGX Spark GB10 (<code>SM 12.1a</code>) — 100% Native Weights</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 · Mistral 5 Nano 95B · 100% Native DFlash-2 MTP Vision" width="760">
</p>

<p align="center">
  <code>SM 12.1a</code>-optimized C++17/CUDA inference engine for <strong><code>mistralai/NemoChonk-Nano-95B-A7B-Preview</code></strong> on a single <strong>NVIDIA DGX Spark GB10 (128 GiB UMA)</strong> — keeping <strong>100% native target weights</strong>, <strong>Pixtral BF16 vision active</strong>, and lossless <strong>MTP + full-262K DFlash-2</strong> (<code>4/4 EXACT_512</code>, <code>0.0% [THINK]</code> tax, <strong>74.1 med / 74.9 pk tok/s</strong> C1, <strong>7,009.1 tok/s</strong> cold prefill).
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
> - **Hardware & Fidelity:** `1×` NVIDIA DGX Spark GB10 (`SM 12.1a`, `48 SMs`, `128 GiB` unified LPDDR5X, `273 GB/s`), CUDA `13.0` (`0` PTX 9.1, **`0` local-memory spills** across `1,053/1,053` `ptxas` and `3,865/3,865` linked kernel entries), **100% native target weights** (checkpoint-native MXFP4 experts + MXFP8/BF16 dense, zero NVFP4/INT4 target conversion), **Pixtral BF16 vision active (`0.54 s`)**, **`4/4 0.00000` logprob oracle**, and **`4/4 EXACT_512 PASS`** (`0` diff over 512 greedy tokens across AR, MTP, DFlash-2 linear, and DFlash-2 tree).

---

## Real-Silicon Benchmarks

### Live GB10 Measurements (`2,000 MHz` cap, `tok/s`, 100% Native Target + Vision)

| Workload | Mode | Cold PP | Decode | Notes |
| :--- | :--- | ---: | ---: | :--- |
| **Cold Prefill** | MTP | **7,009.1** | — | 51.2K · 6,975 @ 25.6K |
| **Short C1** | DFlash-2 | 6,908.9 | **68.1 / 74.1** | 74.9 pk · 62.5 prose |
| **Concurrent C4** | DFlash-2 | — | **160.1 / 162.8** | 158.8 agg · 163.0 pk |
| **Concurrent C8** | MTP | — | **232.1 / 236.7** | agg / dec · 162.1 C4 sum |
| **100K C1 / C4** | DFlash-2 | **6,660.0** | **69.3 / 157.6** | C1 & 4/4 C4 needles PASS |
| **100K C1 / C4** | MTP | **6,734.1** | **69.2 / 162.6** | C1 & 4/4 C4 needles PASS |
| **CLI [THINK]** | Arbiter | — | **67.7 / 67.8** | 0.0% tax · 67.7 Tree |
| **CLI Raw Code** | MTP / DF2 | — | **104.5 / 98.8** | 70.8% MTP · 3.84 ms/prop |

*Additional live metrics: `6,560.4` Cold PP @ `6.5K` · `156.6 agg / 158.4 dec / 162.1 sum` C4 MTP · `91.8` CLI code DF2-lin (`64.0%` Tree acc) · `3.36 tok/cyc` MTP · Pixtral BF16 vision **0.54 s** · Cold boot `24 s` (`fp8_mtp`) / `29 s` (`fp8_dflash2`) · `4/4 0.00000` logprobs · `4/4 EXACT_512 PASS` · All parity suites PASS (0 skipped).*

### Community Stacks on `1× GB10` (`tok/s`, Native vs Quantized, verified 2026-12-29)

| Stack | Weights | Cold PP | C1 Decode | C4 / C8 & Link |
| :--- | :--- | ---: | ---: | :--- |
| **This Engine (2 GHz)** | **Native** MXFP8/4 | **7,009** (51K) | **62.5–74.1** (104.5) | **162.8 / 236.7** · Vis |
| PlusTen-AI v1.1.7 | **Native** MXFP8/4 | 5,756 (32K) | 55.7–65.6 | 137.2 / 205.2 · [Repo](https://github.com/PlusTen-AI/Mistral-5-Nano-TP1-2) |
| SmallTide v0.4.4 | **Native** pico12 | 4,838 (8K) | 60.2–66.8 | 140.7 / 216.2 · [Rel](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) |
| SparkChonk 0.8 Strict | **Native** BF16 | 4,527 (32K) | 59.3–60.4 | 132.2 / 206.9 · [Repo](https://github.com/Enntity/sparkchonk) |
| Alzeo v1.73.12 | **Native** Orig | — | 60.7 | FP8 KV · [Docs](https://github.com/hasso5703/alzeo/blob/v1.70.0/docs/mistral-5-nano-evidence.md) |
| Stock Mistral vLLM | **Native** BF16 | 2,457 (27K) | 19.2–29.5 | 65.6 C4 · Baseline |
| spark.cu v11.0.3 | Quant NVFP4 | 11,134 (32K) | 94.5–121.8 | 245.0 / 350.5 · [Repo](https://github.com/andginja/spark.cu) |
| SparkChonk 0.8.3 | Quant NVFP4 | 11,646 (32K) | 110.3–114.4 | 219.7 / 330.9 · [Repo](https://github.com/Enntity/sparkchonk) |
| Sparkles v3.23.0 | Quant NVFP4 | 8,866 (32K) | 101.8–113.5 | 208.9 / 318.5 · [Rel](https://github.com/devteapot/Sparkles/releases/tag/v3.23.0) |
| Nosia v10.3.0 | Quant INT4 | 7,648 (32K) | 93.5–93.9 | 160.7 / 218.5 · [Repo](https://github.com/dilolabs/nosia-nano) |

*Parenthesized C1 (`104.5`) is CLI MTP raw code (`98.8` DFlash-2 Tree); PlusTen-AI `v1.2` C1 is `55.7–61.5` (`v1.1.7` SMB `65.6`). `SGLang`, `TensorRT-LLM`, `llama.cpp`, and `Strata` have no verified public `1× GB10` native Mistral 5 Nano benchmarks as of 2026-12-29.*

---

## What's Optimized

- **Paired 6-Row MTP Verification Tiles (`74.1 med / 74.9 pk` C1, `162.8` C4, `69.3` @ `100K`):** Pairs adjacent `NT=3` CTAs onto L2-shared weight tiles in `k_linear_mxfp8_tm_smem<6>` and `k_idx_wk_w_bf16_tm<3,2,true>`, plus a single paired MoE router GEMV + finalize for `T=5..8` — cutting depth-5 verification to **one MXFP8 weight traversal** with `0` spills and bitwise `T=1` parity.
- **Zero-Redundant-Quant MXFP8 Prefill (`7,009.1 tok/s` @ `51.2K`):** Eliminates 88 standalone activation quantization passes per prefill chunk (`fc1`, `fc2`, `gdp_out`) with fused `tap_pack` on all 5 tap layers — beating every external native GB10 engine by **`+22%` to `+55%`** even at `2,000 MHz` cap.
- **Full-262K DFlash-2 Proposer (`3.835 ms/prop`, `98.8` Tree / `104.5` MTP Code):** Keeps full Tekken v15 `262,144`-token coverage (`70%` of ASCII code tokens live above `65,536`) accelerated by 4-way Split-K retiled NVFP4 `w.down` (`192` CTAs = `4/SM` on GB10), cached-panel `draft_screen`, and 2-pass `WarpMergeSort` `shortlist_2k`.
- **Zero-Tax `[THINK]` Hybrid `MTP <-> DFlash-2` Arbiter (`0.0%` tax):** Immediately switches to native 64K MTP on `[THINK]` and back to DFlash-2 on `[/THINK]`, buffering tap rows in a 64-row deferred-commit staging buffer to eliminate the `44.2 MB/cycle` KV commit tax during reasoning (`67.8` DF2-lin / `67.7` Tree = `67.7` MTP).
- **Fused 8-Row Dense `Linear8` MQA & Server Adaptive `Tree8`:** Packs all 4 causal pairs (`B=8`) into a single split-K scratch pass (`1.67×` faster, `0-ULP` bytewise exact) and auto-enables `Tree8` at `B=1` in `sparkles_server`.
- **Concurrent Batching (`236.7 C8` / `162.8 C4` / `162.6` @ `100K C4`) & Exact Parity:** Single-read `T=5..8` BF16/MoE kernels, PDL-chained MoE reduce + RMSNorm fusion, 3-tier exact Q2 top-k selector, and strict `B=1` ordered accumulation deliver **`4/4 0.00000` logprobs** and **`4/4 EXACT_512 PASS`** ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).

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

Query via OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`) endpoints, or run `make test-m5` to verify the full parity and PTX/spill audit.

---

## License & Attribution

- **Engine Upstream:** Built upon [**devteapot/Sparkles**](https://github.com/devteapot/Sparkles) (`Copyright (c) 2026 Sparkles Contributors`, MIT License).
- **Model & Drafter Weights (not included):** Official weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview); optional DFlash-2 drafter from [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Mandatory Attribution:** **MIT License** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting both **PwnPeter** and **Sparkles Contributors**.
