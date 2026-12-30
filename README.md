<h1 align="center">Mistral 5 Nano 95B on NVIDIA DGX Spark GB10 (<code>SM 12.1a</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 · Mistral 5 Nano 95B · 100% Native · Vision">
</p>

<p align="center">
  <code>SM 12.1a</code> C++17/CUDA engine for <strong>Mistral 5 Nano 95B A7B</strong> on 1× <strong>NVIDIA DGX Spark GB10 (128 GiB)</strong> — <strong>100% native weights</strong> (both official <code>MXFP8</code> dense and strict unquantized <code>BF16</code> dense), <strong>Pixtral BF16 vision (0.54 s)</strong>, lossless <strong>MTP + unified 262K DFlash-2 (DMTP)</strong> — <strong>7,009 / 6,668 tok/s</strong> cold prompt, <strong>74.1 prose / 104.5 code</strong> 1-user, <strong>240.5 tok/s</strong> 8-user, <strong>11.3 s</strong> boot at <strong>2.0 GHz cap</strong>.
</p>

<p align="center">
  <a href="#hardware-clock-cap--precision-disclosure">Precision Modes</a> ·
  <a href="#same-clock-head-to-head-vs-smalltide-v044-1989-mhz">Same-Clock Duel</a> ·
  <a href="#same-gpu-community-stacks-1-nvidia-dgx-spark-gb10--273-gbs">Community Stacks</a> ·
  <a href="#key-optimizations">Optimizations</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#license--attribution">License</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Mistral 5 Nano 95B on NVIDIA DGX Spark GB10 — Key Performance Highlights" width="100%">
</p>

<p align="center">
  <img src="assets/same_clock_duel.svg" alt="Same-Clock 2.0 GHz Head-to-Head vs SmallTide v0.4.4" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="Single-User Decode on 1x NVIDIA DGX Spark GB10 (273 GB/s UMA)" width="100%">
</p>

---

## Hardware, Clock Cap & Precision Disclosure

> **Measured below stock boost** under a quiet thermal cap with transparent dual-precision modes:
> - **Clock cap:** **1,989 MHz** actual cap (`0–2,000 MHz` via `nvidia-smi -lgc 0,2000`) vs 3,003 MHz stock (**-33.4%**). Uncapped GB10 units score higher on prefill and compute-bound passes.
> - **Official Mistral Config (`--dense-mode fp8`, default):** `MXFP8` dense projections matching Mistral's official HuggingFace `params.json` + native `MXFP4` experts. Zero destructive NVFP4/INT4 quantization.
> - **Strict BF16 Mode (`--dense-mode bf16`):** Unquantized `BF16` dense projections kept completely untouched + native `MXFP4` experts.
> - **Hardware & fidelity:** 1× NVIDIA DGX Spark GB10 (`SM 12.1a`, 48 SMs, 128 GiB UMA, **273 GB/s**), CUDA 13.0 (0 raw PTX 9.1, 0 spills across 4,005 linked `sm_121a` functions), **Pixtral BF16 vision active by default**, **6/6 real 0-draft AR (`--no-mtp`) exact 512-token parity** in both modes, and 0 skipped tests.

---

## Benchmarks

### Same-Clock Head-to-Head vs SmallTide v0.4.4 (1,989 MHz)

Live measured on the exact same `1× GB10` node (`1,989 MHz` cap) and identical model weights against [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (MIT, commit `75dfced`).

#### Official Mistral Config — FP8 Dense + MXFP4 Experts (`--dense-mode fp8`)

| Task | This Engine (FP8) | SmallTide v0.4.4 (FP8) | Delta |
| :--- | ---: | ---: | ---: |
| Prompt 51K (cold) | **7,009 tok/s** | 3,302 tok/s | **2.12×** |
| Prompt 100K (cold) | **6,668 tok/s** | 3,171 tok/s | **2.10×** |
| Decode Prose (1 user) | **74.1 tok/s** | 63.1 tok/s | **+17.4%** |
| Decode Code (1 user) | **104.5 tok/s** | 65.1–69.0 tok/s | **1.51×–1.61×** |
| Decode (4 users) | **164.1 tok/s** | 145.3 tok/s | **+12.9%** |
| Decode (8 users) | **240.5 tok/s** | 213.1 tok/s | **+12.9%** |
| 100K Context (1 user) | **69.3 tok/s** | 68.8 tok/s | **+0.7%** |
| 100K Context (4 users) | **158.5 tok/s (4/4)** | 135.6 tok/s (2/4) | **+16.9%** |
| Vision (Pixtral BF16) | **0.54 s** | 1.27 s | **2.35× faster** |
| Cold Boot | **11.3 s** | +33 s / 46.3 GiB pack | **Direct load** |
| Exact 512-Token Parity | **6/6 PASS** | 1/2 (`--use_fast_math`) | **Bit-exact** |

<sub>*This Engine (`MTP` + `DFlash-2` hybrid, 236.4 tok/s wall on 8 users) vs SmallTide v0.4.4 (`SMALLTIDE_NEMOCHONK_DENSE=fp8`, no DFlash-2, requires 46.3 GiB `.stide` repack).*</sub>

#### Strict BF16 — Unquantized BF16 Dense + MXFP4 Experts (`--dense-mode bf16`)

| Task | This Engine (BF16) | SmallTide v0.4.4 (BF16) | Delta |
| :--- | ---: | ---: | ---: |
| Prompt 51K (cold) | **5,556 tok/s** | 2,958 tok/s | **1.88×** |
| Prompt 100K (cold) | **5,359 tok/s** | 2,848 tok/s | **1.88×** |
| Decode Prose (1 user) | 48.0 tok/s | **51.9 tok/s** | -7.5% |
| Decode Code (1 user) | **54.5 / 78.5 tok/s** | 52.7 tok/s | **+3.4% / 1.49×** |
| Decode (4 users) | 119.3 tok/s | **129.8 tok/s** | -8.1% |
| Decode (8 users) | **187.9 tok/s** | 180.2 tok/s | **+4.3%** |
| 100K Context (1 user) | 51.8 tok/s (PASS) | 55.3 tok/s (FAIL) | **Needle PASS** |
| 100K Context (4 users) | **122.3 tok/s (4/4)** | 113.8 tok/s (3/4) | **+7.5%** |
| Vision (Pixtral BF16) | **0.62 s** | 1.36 s | **2.19× faster** |
| Cold Boot | **16.2 s** | +33 s / 46.3 GiB pack | **Direct load** |
| Exact 512-Token Parity | **6/6 PASS** | 0/2 (`--use_fast_math`) | **Bit-exact** |

<sub>*Strict BF16 measured 2026-12-30 at 1,989 MHz: 5,367 tok/s 4-user 100K prompt (1.88×–1.94× faster than SmallTide BF16), 48.0 prose (`DF2 auto`), 54.5 server low-effort / 78.5 offline DF2 code, 118.4 wall (4 users) / 185.1 wall (8 users), 120.1–122.3 tok/s 4-user 100K (4/4 needles in DF2). SmallTide BF16 failed the 100K 1-user length check (`FAIL len`).*</sub>

### Same-GPU Community Stacks (1× NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Precision & Clock | Prompt | Decode (1 user) | Decode (8 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine v1.3.1 (FP8)** | **Official FP8 · 2.0 GHz** | **7,009 tok/s** | **74.1 tok/s** | **240.5 tok/s** |
| **This Engine v1.3.1 (BF16)** | **Strict BF16 · 2.0 GHz** | **5,556 tok/s** | 48.0 tok/s | **187.9 tok/s** |
| [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (FP8) | Official FP8 · 2.0 GHz | 3,302 tok/s | 63.1 tok/s | 213.1 tok/s |
| [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (BF16) | Strict BF16 · 2.0 GHz | 2,958 tok/s | 51.9 tok/s | 180.2 tok/s |
| [Alzeo v1.76.0](https://github.com/hasso5703/alzeo/blob/v1.76.0/docs/mistral-5-nano-evidence.md) | Native · 2.0 GHz | — | 60.7 tok/s | — |
| [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (FP8) | Official FP8 · 3.0 GHz | 6,051 tok/s | 73.2 tok/s | 250.4 tok/s |
| [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (BF16) | Strict BF16 · 3.0 GHz | 4,838 tok/s | 66.8 tok/s | 216.2 tok/s |
| [MiaAI-Lab NemoChonk](https://github.com/MiaAI-Lab/NemoChonk-Engine) | Official FP8 · 3.0 GHz | 4,272 tok/s | 73.3 tok/s | 223.9 tok/s |
| [PlusTen-AI v1.1.7](https://github.com/PlusTen-AI/Mistral-5-Nano-TP1-2) | Native · 3.0 GHz | 5,756 tok/s | 64.6 tok/s | 205.2 tok/s |
| [SparkChonk 0.8 Strict](https://github.com/Enntity/sparkchonk) | Strict BF16 · 3.0 GHz | 4,527 tok/s | 60.4 tok/s | 206.9 tok/s |
| Stock Mistral vLLM | Native · 3.0 GHz | 2,457 tok/s | 29.5 tok/s | — |
| [Sparkles v3.23.0](https://github.com/devteapot/Sparkles/releases/tag/v3.23.0) | Quant NVFP4 · 3.0 GHz | 8,866 tok/s | 113.5 tok/s | 318.5 tok/s |
| [Nosia v10.3.0](https://github.com/dilolabs/nosia-nano/releases/tag/v10.3.0) | Quant INT4 · 3.0 GHz | 7,648 tok/s | 93.9 tok/s | 218.5 tok/s |
| [spark.cu v12.0.1](https://github.com/andginja/spark.cu/releases/tag/v12.0.1) | Quant NVFP4 · 3.0 GHz | 11,067 tok/s | 92.6 tok/s | 353.8 tok/s |
| [SparkChonk 0.8.3](https://github.com/Enntity/sparkchonk/releases/tag/v0.8.3) | Quant NVFP4 · 3.0 GHz | 11,620 tok/s | 89.1 tok/s | 324.2 tok/s |

<sub>*Verified 2026-12-30 on 1× GB10 (273 GB/s). Rows tagged `2.0 GHz` were live-measured under the same 1,989 MHz cap (Alzeo from its published 2 GHz evidence); rows tagged `3.0 GHz` are published stock-clock community results via [SparkModelBench](https://github.com/Enntity/sparkmodelbench) and official release notes (MiaAI-Lab prefill from repo 64K Track B). Even at 2.0 GHz cap, this engine's Official FP8 mode leads uncapped 3.0 GHz native stacks on prompt (7,009 vs 6,051) and single-user prose (74.1 vs 73.3), and beats uncapped MXFP8 MiaAI-Lab and INT4 Nosia on 8-user decode (240.5). No verified 1× GB10 native benchmarks exist for llama.cpp, SGLang, TensorRT-LLM, or Strata.*</sub>

---

## Key Optimizations

- **Guarded Early MXFP8 Verification & Batched HMMA:** Issues bounds-guarded 256-bit MXFP8 weights before `ACQBULK` across 1- and 2-row warps without `FULL=true` specialization, expands `fc1`/`fc2` latent paths via batched HMMA, and adds sparse page lookahead + grouped V-prefetch.
- **Unified Joint DMTP & Counterfactual Gate:** Shares a body-only native MTP-1 graph directly into DFlash-2's full-262K Q2 sweep (zero extra vocab scan), tracks counterfactual root gain with live ms-cost gating, and guards 100K sparse decode.
- **Any-Slot Solo Speculation & Concurrency (240.5 C8 / 164.1 C4):** Lets surviving requests on any batch slot keep speculating instead of falling back to plain AR, paired with calibrated multi-user MTP priors and pre-warmed verify widths 2–8 (0 lazy captures).
- **Prepacked TMA Prefill (7,009 / 6,668 tok/s) & 11.3 s Direct-I/O Load:** Chains prepacked TMA projections with `NO_TAPS` graphed variants, inline BF16 tap readout, and 12-reader aligned direct-I/O staging directly from official safetensors (zero `.stide` repack step).
- **Dual-Precision Native Fidelity & Pixtral Vision:** Supports both official Mistral `MXFP8` dense (`--dense-mode fp8`) and strict unquantized `BF16` dense (`--dense-mode bf16`) with Pixtral BF16 vision (**0.54 s / 0.62 s**), 0 spills across 4,005 SM 12.1a functions, and 6/6 real-AR exact 512-token parity ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).

---

## Quick Start

Requires 1× DGX Spark GB10 (`sm_121a`, 128 GiB), CUDA 13.0+, `g++` (C++17), `gcc` (C11), and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) weights (plus optional [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) drafter — neither included).

```bash
# Build SM 12.1a engine & server (0 PTX 9.1, 0 spills)
make -j$(nproc) CUDA_HOME=/usr/local/cuda-13.0 \
  ENABLE_QWEN4=0 ENABLE_INKLING2=0 ENABLE_GLIMMER=0 ENABLE_M5=1 all

# Official Mistral Config (MXFP8 dense per params.json + MXFP4 experts, Pixtral vision active)
./build/sparkles serve --arch m5 --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --dense-mode fp8 --dflash2 /path/to/NemoChonk-Nano-95B-A7B-DFlash2 --port 8080

# Strict BF16 Mode (unquantized BF16 dense untouched + MXFP4 experts, Pixtral vision active)
./build/sparkles serve --arch m5 --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --dense-mode bf16 --dflash2 /path/to/NemoChonk-Nano-95B-A7B-DFlash2 --port 8080
```

Omit `--dflash2` to run standalone native MTP (11.3 s cold boot). Query via OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`), or run `make test-m5` for full parity and PTX/spill checks.

---

## License & Attribution

- **Upstream:** Built on [**devteapot/Sparkles**](https://github.com/devteapot/Sparkles) (`Copyright (c) 2026 Sparkles Contributors`, MIT License).
- **Weights (not included):** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and optional [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Attribution:** **MIT License** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — any reuse, fork, or redistribution must keep `LICENSE` and `NOTICE` crediting both **PwnPeter** and **Sparkles Contributors**.
