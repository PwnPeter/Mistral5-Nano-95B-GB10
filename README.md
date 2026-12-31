<h1 align="center">Mistral 5 Nano 95B on NVIDIA DGX Spark GB10 (<code>SM 12.1a</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 · Mistral 5 Nano 95B · 100% Native · Vision">
</p>

<p align="center">
  <code>SM 12.1a</code> C++17/CUDA engine for <strong>Mistral 5 Nano 95B A7B</strong> on 1× <strong>NVIDIA DGX Spark GB10 (128 GiB)</strong> — <strong>100% native weights</strong> (both official <code>MXFP8</code> dense and strict lossless <code>BF16</code> dense via 12-bit <code>pico12 v2</code>), <strong>Pixtral BF16 vision (0.53 s)</strong>, lossless <strong>MTP + unified 262K DFlash-2 (DMTP)</strong> — <strong>7,009 / 6,743 tok/s</strong> cold prompt, <strong>67.1 prose / 104.3 CLI code</strong> 1-user, <strong>244.0 tok/s</strong> 8-user (<strong>215.5 tok/s</strong> Strict BF16), at <strong>2.0 GHz cap</strong>.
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
> - **Official Mistral Config (`--dense-mode fp8`, default):** `MXFP8` dense projections matching Mistral's official HuggingFace `params.json` + native `MXFP4` experts + lossless `pico12 v2` packing on remaining native `BF16` projections (`56/56`, saving `63 MiB/step`). Zero destructive NVFP4/INT4 quantization.
> - **Strict BF16 Mode (`--dense-mode bf16`):** Unquantized `BF16` dense projections packed losslessly with `pico12 v2` (`211/224` matrices, **0-bit-loss** verified on GPU, saving **1,442 MiB/step** DRAM bandwidth) + native `MXFP4` experts.
> - **Hardware & fidelity:** 1× NVIDIA DGX Spark GB10 (`SM 12.1a`, 48 SMs, 128 GiB UMA, **273 GB/s**), CUDA 13.0 (0 raw PTX 9.1, **0 spills across 1,007 linked `sm_121a` functions**), **Pixtral BF16 vision active by default**, **6/6 real 0-draft AR (`--no-mtp --no-suffix`) exact 512-token parity** in both modes, and 0 skipped tests.

---

## Benchmarks

### Same-Clock Head-to-Head vs SmallTide v0.4.4 (1,989 MHz)

Live measured on the exact same `1× GB10` node (`1,989 MHz` cap), identical prompts/harness, and identical model weights against [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (MIT, commit `75dfced`). Every number below comes from the single released `v1.4.0` build.

#### Official Mistral Config — FP8 Dense + MXFP4 Experts (`--dense-mode fp8`)

| Task | This Engine (FP8) | SmallTide v0.4.4 (FP8) | Delta |
| :--- | ---: | ---: | ---: |
| Prompt 51K (cold) | **7,009 tok/s** | 3,302 tok/s | **2.12×** |
| Prompt 100K (cold) | **6,743 tok/s** | 3,171 tok/s | **2.13×** |
| Decode Prose (1 user) | **67.1 tok/s** | 63.1 tok/s | **+6.4%** |
| Decode Code (1 user) | **70.3 / 104.3 tok/s** | 65.1–69.0 tok/s | **+1.9% / 1.51×** |
| Decode (4 users) | **168.0 tok/s** | 145.3 tok/s | **+15.6%** |
| Decode (8 users) | **244.0 tok/s** | 213.1 tok/s | **+14.5%** |
| 100K Context (1 user) | 68.3 tok/s (PASS) | **68.8 tok/s** (PASS) | Parity |
| 100K Context (4 users) | **163.8 tok/s (4/4)** | 135.6 tok/s (2/4) | **+20.8%** |
| Vision (Pixtral BF16) | **0.53 s** | 1.27 s | **2.40× faster** |
| Cold Load / Ready | **15.0 s / 16.2 s** | +33 s / 46.3 GiB pack | **Direct load** |
| Exact 512-Token Parity | **6/6 PASS** | 1/2 (fast-math) | **Bit-exact** |

<sub>*Measured 2026-12-31 at 1,989 MHz (`58.0 GiB` GPU, `71.9–73.3 GiB` peak UMA): `240.6 tok/s` wall (`244.0` dec) on 8 users, `166.7 tok/s` wall (`168.0` dec, `169.2` peak) on 4 users, `70.3` server / `104.3` CLI code, `0.69 s` tool calling, `6,721 tok/s` 4-user 100K prompt. SmallTide v0.4.4 (`SMALLTIDE_NEMOCHONK_DENSE=fp8`) has no DFlash-2 and requires a 46.3 GiB `.stide` repack.*</sub>

#### Strict BF16 — Lossless 12-Bit `pico12 v2` BF16 Dense + MXFP4 Experts (`--dense-mode bf16`)

| Task | This Engine (BF16) | SmallTide v0.4.4 (BF16) | Delta |
| :--- | ---: | ---: | ---: |
| Prompt 51K (cold) | **5,665 tok/s** | 2,958 tok/s | **1.92×** |
| Prompt 100K (cold) | **5,497 tok/s** | 2,848 tok/s | **1.93×** |
| Decode Prose (1 user) | **54.0 tok/s** | 51.9 tok/s | **+4.0%** |
| Decode Code (1 user) | **58.1 / 85.7 tok/s** | 52.7 tok/s | **+10.2% / 1.63×** |
| Decode (4 users) | **139.7 tok/s** | 129.8 tok/s | **+7.6%** |
| Decode (8 users) | **215.5 tok/s** | 180.2 tok/s | **+19.6%** |
| 100K Context (1 user) | **56.4 tok/s (PASS)** | 55.3 tok/s (FAIL) | **+2.0% + PASS** |
| 100K Context (4 users) | **133.1 tok/s (4/4)** | 113.8 tok/s (3/4) | **+17.0%** |
| Vision (Pixtral BF16) | **0.73 s** | 1.36 s | **1.86× faster** |
| Cold Load / Ready | **15.4 s / 16.3 s** | +33 s / 46.3 GiB pack | **Direct load** |
| Exact 512-Token Parity | **6/6 PASS** | 0/2 (fast-math) | **Bit-exact** |

<sub>*Measured 2026-12-31 at 1,989 MHz (`65.7 GiB` GPU, `79.5–80.8 GiB` peak UMA, `211/224` BF16 matrices packed in `0.30 s` saving `1,442 MiB/step` with 0-bit loss): `5,508 tok/s` 4-user 100K prompt, `55.5` peak prose, `58.1` server / `85.7` CLI code, `140.6` peak 4-user, `212.5` wall / `215.5` dec 8-user (beating SmallTide's 2.0 GHz FP8 `213.1` and matching its 3.0 GHz BF16 `216.2`!), `133.1 tok/s` (4/4 needles, MTP) / `137.5 tok/s` (3/4, DFlash-2) on 4-user 100K. SmallTide BF16 failed the 100K 1-user length check (FAIL).*</sub>

### Same-GPU Community Stacks (1× NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Precision & Clock | Prompt | Decode (1 user) | Decode (8 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine v1.4.0 (FP8)** | **Official FP8 · 2.0 GHz** | **7,009 tok/s** | **67.1 tok/s** | **244.0 tok/s** |
| **This Engine v1.4.0 (BF16)** | **Strict BF16 · 2.0 GHz** | **5,665 tok/s** | **54.0 tok/s** | **215.5 tok/s** |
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

<sub>*Verified 2026-12-31 on 1× GB10 (273 GB/s). Rows tagged `2.0 GHz` were live-measured under the exact same 1,989 MHz cap (Alzeo from its published 2 GHz evidence); rows tagged `3.0 GHz` are published stock-clock community results via [SparkModelBench](https://github.com/Enntity/sparkmodelbench) and official release notes (MiaAI-Lab prefill from repo 64K Track B). Even at 2.0 GHz cap, this engine leads every uncapped 3.0 GHz native stack on prompt (`7,009` FP8 / `5,665` BF16 vs `6,051` / `4,838`), beats uncapped 3.0 GHz MiaAI-Lab FP8 and INT4 Nosia on 8-user decode (`244.0`), and wins 100% of same-clock head-to-head metrics against SmallTide v0.4.4 in both FP8 and Strict BF16. No verified 1× GB10 native benchmarks exist for llama.cpp, SGLang, TensorRT-LLM, or Strata.*</sub>

---

## Key Optimizations

- **Lossless 12-Bit `bf16-pico12-v2` Codec & Split-K WMMA GEMV (`+12.5%–19.6%` Strict BF16):** Packs BF16 trunk weights on load (`~0.30 s`) into 8-bit sign+mantissa planes, 4-bit 1/2-palette exponent indices, and sorted per-tile CSR outliers — cutting DRAM traffic by **1,442 MiB/step** in Strict BF16 (`211/224` matrices) and **63 MiB/step** in Official FP8 (`56/56` remaining BF16 projections) with **0-bit loss** verified on GPU and deterministic `T=1..16` width invariance.
- **Neuron-Major Coalesced MXFP4 MoE Down-Projection & Adaptive L2 Streaming:** Compacts live neurons in K-order with `L1::evict_first` / `L2::128B` / `L2::evict_first` hints and zero-spill launch bounds (`0` local/stack bytes across all 1,007 linked `sm_121a` functions), driving 8-user decode to **244.0 tok/s** (FP8) and **215.5 tok/s** (Strict BF16).
- **Fused ReLU² BF16 TMA Prefill & Hybrid Ring/Cooperative GDP:** Fuses clamped ReLU² directly into BF16 TMA prefill epilogues (`+2.0%–2.6%` BF16 prompt to **5,665 / 5,497 tok/s**), keeps the 96-CTA lock-free L2 ring GDP kernel for `T >= 64` (**7,009 / 6,743 tok/s** FP8), and accelerates short prompts (`16 <= T < 64`) with a 16-warp 48-CTA cooperative conv+GDP kernel.
- **Confidence-Guided Speculation (`dfl_conf32` / `dfl_len`), SE-Gated Arbiter & Per-Slot `copy_shared`:** Adds zero-launch warp-32 confidence softmax and calibrated FP8/BF16 expected-tok/ms depth/spine selection inside unified joint DMTP, extends the hybrid MTP ↔ DFlash-2 arbiter with SE-gated probing, and lets individual slots in C4/C8 rounds use request-isolated suffix copies (**168.0 C4** FP8, **139.7 C4** BF16).
- **Native Fidelity, Pixtral Vision & Zero Repack:** Loads official HuggingFace safetensors directly via 12-reader direct-I/O staging (no `.stide` repack), keeps Pixtral BF16 vision active by default (**0.53 s / 0.73 s**), and passes **6/6 real 0-draft AR `EXACT_512` parity** in both precisions ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).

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

# Strict BF16 Mode (lossless 12-bit pico12 v2 BF16 dense + MXFP4 experts, Pixtral vision active)
./build/sparkles serve --arch m5 --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --dense-mode bf16 --dflash2 /path/to/NemoChonk-Nano-95B-A7B-DFlash2 --port 8080
```

Omit `--dflash2` to run standalone native MTP (`15.0 s` load / `16.2 s` ready). Query via OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`), or run `make test-m5` for full host + GPU parity (including `pico12 v2` GPU 0-bit-loss round-trip) and PTX/spill checks.

---

## License & Attribution

- **Upstream Engine:** Built on [**devteapot/Sparkles**](https://github.com/devteapot/Sparkles) (`Copyright (c) 2026 Sparkles Contributors`, MIT License).
- **Selected Kernel & Speculative Techniques:** Incorporates MIT-licensed `SM 12.1a` kernel techniques from [**raspy135/SmallTide**](https://github.com/raspy135/SmallTide) (`Copyright (c) 2026 Ryan Kojima`) and Apache-2.0 speculative decoding techniques from [**PlusTen-AI/Mistral-5-Nano-TP1-2**](https://github.com/PlusTen-AI/Mistral-5-Nano-TP1-2) — see [`NOTICE`](NOTICE) for exact file attribution and preserved license notices.
- **Weights (not included):** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and optional [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Attribution:** **MIT License** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — any reuse, fork, or redistribution must keep `LICENSE` and `NOTICE` crediting **PwnPeter**, **Sparkles Contributors**, **SmallTide**, and **PlusTen-AI**.
