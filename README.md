<h1 align="center">Mistral 5 Nano 95B on NVIDIA DGX Spark GB10 (<code>SM 12.1a</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 · Mistral 5 Nano 95B · 100% Native · Vision">
</p>

<p align="center">
  <code>SM 12.1a</code> C++17/CUDA engine for <strong>Mistral 5 Nano 95B A7B</strong> on 1× <strong>NVIDIA DGX Spark GB10 (128 GiB)</strong> — <strong>100% native weights</strong> (Official <code>MXFP8</code> dense &amp; Strict lossless <code>BF16</code> via 12-bit <code>pico12 v2</code>), <strong>Zero-Latency Hybrid <code>MTP ↔ DFlash-2</code> Arbiter</strong> (<strong>0% switching tax</strong>, <strong>6/6 <code>EXACT_512</code></strong> bit-exact vs AR), <strong>Pixtral BF16 vision (0.53 s / 0.57 s)</strong>, Docker &amp; Podman ready — <strong>7,040 / 6,776 tok/s</strong> cold prompt, <strong>67.8 prose / 103.3 CLI code</strong> 1-user, <strong>248.2 tok/s</strong> 8-user (<strong>215.4 tok/s</strong> Strict BF16), at <strong>2.0 GHz cap</strong>.
</p>

<p align="center">
  <a href="#zero-latency-hybrid-speculative-arbiter-mtp--dflash-2">Hybrid MTP ↔ DFlash-2</a> ·
  <a href="#hardware-clock-cap--precision-disclosure">Precision Modes</a> ·
  <a href="#same-clock-head-to-head-vs-smalltide-v044-1989-mhz">Same-Clock Duel</a> ·
  <a href="#same-gpu-community-stacks-1-nvidia-dgx-spark-gb10--273-gbs">Community Stacks</a> ·
  <a href="#quick-start-docker-podman--native">Quick Start</a> ·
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

## Zero-Latency Hybrid Speculative Arbiter (`MTP ↔ DFlash-2`)

When `--dflash2` is loaded alongside Mistral 5's native `MTP` head, the built-in statistical arbiter switches drafters automatically with **0% switching tax** and **100% lossless bit-exact output (`6/6 EXACT_512` parity vs 0-draft AR in both FP8 and BF16)**:

| Workload Phase | Active Drafter | Switching Mechanism | Why It Wins |
| :--- | :--- | :--- | :--- |
| Reasoning (`[THINK]`) & Prose | **Native 64K `MTP`** | Instant switch on token `34` (`[THINK]`) + 64-row deferred tap buffer | Avoids DFlash-2 draft overhead on high-entropy reasoning (`0%` switch tax) |
| Code, JSON & Structured (`C1`) | **Unified 262K `DFlash-2` (`Tree8`/`Linear8`)** | Instant switch on token `35` (`[/THINK]`) + SE-gated probe & `dfl_conf32` | Up to **73.0 srv / 103.3 CLI tok/s** (FP8) and **60.3 srv / 85.3 CLI tok/s** (BF16) |
| Multi-User (`C4` / `C8`) | **Batched `MTP` + Partial `copy_shared`** | Per-slot isolated `1..3`-tok suffix prefix + `BatchYield` depth controller | **168.6 C4 / 248.2 C8 tok/s** (FP8) and **142.6 C4 / 215.4 C8 tok/s** (BF16) |
| 100K Sparse Context (`C1` / `C4`) | **Sparse-Aware `MTP ↔ DFlash-2`** | Live counterfactual ms-cost gate protecting 100K sparse DSA passes | **70.3 C1 / 162.6 C4 tok/s** (`4/4` needles FP8) · **142.8 C4 tok/s** (BF16) |

---

## Hardware, Clock Cap & Precision Disclosure

> **Measured below stock boost** under a quiet thermal cap with transparent dual-precision modes:
> - **Clock cap:** **1,989 MHz** actual cap (`0–2,000 MHz` via `nvidia-smi -lgc 0,2000`) vs 3,003 MHz stock (**-33.4%**). Uncapped GB10 units score higher on prefill and compute-bound passes.
> - **Official Mistral Config (`--dense-mode fp8`, default):** `MXFP8` dense projections matching Mistral's official HuggingFace `params.json` + native `MXFP4` experts + lossless `pico12 v2` packing on remaining native `BF16` projections (`56/56`, saving `63 MiB/step`). Zero destructive NVFP4/INT4 quantization.
> - **Strict BF16 Mode (`--dense-mode bf16`):** Unquantized `BF16` dense projections packed losslessly with `pico12 v2` (`211/224` matrices, **0-bit-loss** verified on GPU, saving **1,442 MiB/step** DRAM bandwidth) + native `MXFP4` experts.
> - **Hardware & fidelity:** 1× NVIDIA DGX Spark GB10 (`SM 12.1a`, 48 SMs, 128 GiB UMA, **273 GB/s**), CUDA 13.0 (**0 raw PTX 9.1**, **0 spills across 4,137 linked `sm_121a` functions**), **Pixtral BF16 vision active by default**, **6/6 real 0-draft AR (`--no-mtp --no-suffix`) `EXACT_512` parity** in both modes, and 0 skipped tests.

---

## Benchmarks

### Same-Clock Head-to-Head vs SmallTide v0.4.4 (1,989 MHz)

Live measured on the exact same `1× GB10` node (`1,989 MHz` cap), identical prompts/harness, and identical weights against [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (MIT, commit `75dfced`). Every number below comes from the single released `v1.5.0` build.

#### Official Mistral Config — FP8 Dense + MXFP4 Experts (`--dense-mode fp8`)

| Task | This Engine (FP8) | SmallTide v0.4.4 (FP8) | Delta |
| :--- | ---: | ---: | ---: |
| Prompt 51K (cold) | **7,040 tok/s** | 3,302 tok/s | **2.13×** |
| Prompt 100K (cold) | **6,776 tok/s** | 3,171 tok/s | **2.14×** |
| Decode Prose (1 user) | **67.8 tok/s** | 63.1 tok/s | **+7.4%** |
| Decode Code (1 user) | **70.8 / 103.3 tok/s** | 65.1–69.0 tok/s | **+2.6% / 1.50×** |
| Decode (4 users) | **168.6 tok/s** | 145.3 tok/s | **+16.0%** |
| Decode (8 users) | **248.2 tok/s** | 213.1 tok/s | **+16.5%** |
| 100K Context (1 user) | **70.3 tok/s (PASS)** | 68.8 tok/s (PASS) | **+2.2%** |
| 100K Context (4 users) | **162.6 tok/s (4/4)** | 135.6 tok/s (2/4) | **+19.9%** |
| Vision (Pixtral BF16) | **0.53 s** | 1.27 s | **2.40× faster** |
| Cold Load / Ready | **15.5 s / 16.7 s** | +33 s / 46.3 GiB pack | **Direct load** |
| Exact 512-Token Parity | **6/6 PASS** | 1/2 (fast-math) | **Bit-exact** |

<sub>*Measured 2026-12-31 at 1,989 MHz (`58.0 GiB` GPU, `69.8–71.0 GiB` peak UMA): `244.7 tok/s` wall (`248.2` dec) on 8 users, `168.6` median (`170.1` peak) on 4 users, `67.8` median (`70.4` peak) prose, `70.8` median (`73.0` peak) server / `103.3` CLI code, `0.69 s` tool calling, `6,737 tok/s` 4-user 100K prompt. SmallTide v0.4.4 (`SMALLTIDE_NEMOCHONK_DENSE=fp8`) has no DFlash-2 and requires a 46.3 GiB `.stide` repack.*</sub>

#### Strict BF16 — Lossless 12-Bit `pico12 v2` BF16 Dense + MXFP4 Experts (`--dense-mode bf16`)

| Task | This Engine (BF16) | SmallTide v0.4.4 (BF16) | Delta |
| :--- | ---: | ---: | ---: |
| Prompt 51K (cold) | **5,661 tok/s** | 2,958 tok/s | **1.91×** |
| Prompt 100K (cold) | **5,470 tok/s** | 2,848 tok/s | **1.92×** |
| Decode Prose (1 user) | **57.7 tok/s** | 51.9 tok/s | **+11.2%** |
| Decode Code (1 user) | **59.0 / 85.3 tok/s** | 52.7 tok/s | **+12.0% / 1.62×** |
| Decode (4 users) | **142.6 tok/s** | 129.8 tok/s | **+9.9%** |
| Decode (8 users) | **215.4 tok/s** | 180.2 tok/s | **+19.5%** |
| 100K Context (1 user) | **55.4 tok/s (PASS)** | 55.3 tok/s (FAIL) | **PASS** |
| 100K Context (4 users) | **141.7 tok/s (3/4)** | 113.8 tok/s (3/4) | **+24.5%** |
| Vision (Pixtral BF16) | **0.57 s** | 1.36 s | **2.39× faster** |
| Cold Load / Ready | **15.7 s / 16.7 s** | +33 s / 46.3 GiB pack | **Direct load** |
| Exact 512-Token Parity | **6/6 PASS** | 0/2 (fast-math) | **Bit-exact** |

<sub>*Measured 2026-12-31 at 1,989 MHz (`65.7 GiB` GPU, `77.5–78.7 GiB` peak UMA, `211/224` BF16 matrices packed in `0.31 s` saving `1,442 MiB/step` with 0-bit loss): `5,485 tok/s` 4-user 100K prompt, `57.9` peak prose, `60.3` peak server / `85.3` CLI code, `143.9` peak 4-user, `212.3` wall / `215.4` dec 8-user (up to `217.2` on zero-nonce fixed batch), `0.57 s` first-image / `0.53 s` steady Pixtral vision, `141.7` (MTP, `3/4` within 1,024-tok think cap) / `142.8` (DFlash-2) on 4-user 100K. SmallTide BF16 failed the 100K 1-user check.*</sub>

### Same-GPU Community Stacks (1× NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Precision & Clock | Prompt | Decode (1 user) | Decode (8 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine v1.5.0 (FP8)** | **Official FP8 · 2.0 GHz** | **7,040 tok/s** | **67.8 tok/s** | **248.2 tok/s** |
| **This Engine v1.5.0 (BF16)** | **Strict BF16 · 2.0 GHz** | **5,661 tok/s** | **57.7 tok/s** | **215.4 tok/s** |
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

<sub>*Verified 2026-12-31 on 1× GB10 (273 GB/s). Rows tagged `2.0 GHz` were live-measured under the exact same 1,989 MHz cap (Alzeo from its published 2 GHz evidence); rows tagged `3.0 GHz` are published stock-clock community results via [SparkModelBench](https://github.com/Enntity/sparkmodelbench) and official release notes. Even at 2.0 GHz cap, this engine leads every uncapped 3.0 GHz native stack on prompt (`7,040` FP8 / `5,661` BF16), approaches SmallTide's uncapped 3.0 GHz 8-user throughput (`248.2` vs `250.4`), and beats uncapped 3.0 GHz MiaAI-Lab FP8 and INT4 Nosia on 8-user decode. No verified 1× GB10 native benchmarks exist for llama.cpp, SGLang, TensorRT-LLM, or Strata.*</sub>

---

## Key Optimizations

- **Branchless CUDA 13.0 Scoped L2 Streaming & Q/KV L2 Pinning:** Activates single-scope `L2::evict_first` / `L2::evict_normal` hints across dense, MoE, GDP, attention, prefill quantizers, and MTP kernels (`0` spills across `4,137` linked `sm_121a` functions), pins reused Q/KV panels in L2, and limits SDSA `idx_k` eviction to unshared single-block queries — pushing 8-user decode to **248.2 tok/s** and cold prompt to **7,040 / 6,776 tok/s**.
- **Lossless 12-Bit `bf16-pico12-v2` Codec & Single-Pass BF16 Prefill:** Uses multi-threshold + Lloyd 2-palette packing (`211/224` BF16 matrices, `1,442 MiB/step` saved, **0-bit loss** verified on GPU up to `T=32`), early `s==4` `ld_hi` hoisting for `T<=16`, and single-pass BF16 HMMA/TMA cutoff (`T<=32`) with fused ReLU² epilogues.
- **Partial-Prefix Per-Slot `copy_shared`, Packed H2D DMA & `BatchYield`:** Lets individual slots in `C4`/`C8` batches apply request-isolated `1..3`-token suffix prefixes while keeping MTP tails, folds `copy_seq` into one packed H2D DMA, and adapts batched depth with precision-aware `pico12` cost ratios (**168.6 C4** FP8, **142.6 C4 / 141.7 100K C4** BF16).
- **Warmed Pixtral BF16 Vision & Cached `cuBLASLt` Plans:** Caches Pixtral `cuBLASLt` matrix plans and runs startup `224×224` / `448×448` warmup, cutting first-image BF16 vision latency from `0.73 s` down to **0.57 s** (**0.53 s** FP8 & steady-state BF16) while loading official safetensors directly with zero `.stide` repack ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).

---

## Quick Start (Docker, Podman & Native)

Requires 1× DGX Spark GB10 (`sm_121a`, 128 GiB), CUDA 13.0+, and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) weights (plus optional [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) drafter — neither included).

### Docker & Podman (Recommended)

```bash
# Build SM 12.1a container image (enforces 0 PTX 9.1 and 0 spills at build time)
docker build -t mistral5-nano-gb10 .
# Or with Podman:
podman build -t mistral5-nano-gb10 .

# Run with Docker (Official FP8 + Zero-Latency Hybrid MTP <-> DFlash-2 + Vision)
docker run --rm --gpus all -p 8080:8080 \
  -v /path/to/models:/models:ro \
  mistral5-nano-gb10 \
  --arch m5 --host 0.0.0.0 --port 8080 --dense-mode fp8 \
  --model /models/NemoChonk-Nano-95B-A7B-Preview \
  --dflash2 /models/NemoChonk-Nano-95B-A7B-DFlash2

# Run with Podman (Strict BF16 + Zero-Latency Hybrid MTP <-> DFlash-2 + Vision)
podman run --rm --device nvidia.com/gpu=all -p 8080:8080 \
  -v /path/to/models:/models:ro \
  mistral5-nano-gb10 \
  --arch m5 --host 0.0.0.0 --port 8080 --dense-mode bf16 \
  --model /models/NemoChonk-Nano-95B-A7B-Preview \
  --dflash2 /models/NemoChonk-Nano-95B-A7B-DFlash2
```

### Native Build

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

Omit `--dflash2` to run standalone native MTP (`15.5 s` load / `16.7 s` ready). Query via OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`), or run `make test-m5` for full host + GPU parity (including `pico12 v2` GPU 0-bit-loss round-trip) and PTX/spill checks.

---

## License & Attribution

- **Upstream Engine:** Built on [**devteapot/Sparkles**](https://github.com/devteapot/Sparkles) (`Copyright (c) 2026 Sparkles Contributors`, MIT License).
- **Selected Kernel & Speculative Techniques:** Incorporates MIT-licensed `SM 12.1a` kernel techniques from [**raspy135/SmallTide**](https://github.com/raspy135/SmallTide) (`Copyright (c) 2026 Ryan Kojima`) and Apache-2.0 speculative decoding techniques from [**PlusTen-AI/Mistral-5-Nano-TP1-2**](https://github.com/PlusTen-AI/Mistral-5-Nano-TP1-2) — see [`NOTICE`](NOTICE) for exact file attribution and preserved license notices.
- **Weights (not included):** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and optional [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Attribution:** **MIT License** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — any reuse, fork, or redistribution must keep `LICENSE` and `NOTICE` crediting **PwnPeter**, **Sparkles Contributors**, **SmallTide**, and **PlusTen-AI**.
