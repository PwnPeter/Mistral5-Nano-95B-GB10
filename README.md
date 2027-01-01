<h1 align="center">Mistral 5 Nano 95B on NVIDIA DGX Spark GB10 (<code>SM 12.1a</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 · Mistral 5 Nano 95B · 100% Native · Vision">
</p>

<p align="center">
  <code>SM 12.1a</code> C++17/CUDA engine for <strong>Mistral 5 Nano 95B A7B</strong> on 1× <strong>NVIDIA DGX Spark GB10 (128 GiB)</strong> — <strong>100% native weights</strong> (Official <code>MXFP8</code> dense &amp; Strict lossless <code>BF16</code> via 12-bit <code>pico12 v2</code>), <strong>Zero-Latency Hybrid <code>MTP ↔ DFlash-2 / CopySuffix &amp; PromptViews</code> Arbiter</strong> (<strong>0% switching tax</strong>, <strong>12/12 <code>EXACT_512</code></strong> bit-exact vs AR), <strong>Pixtral BF16 vision (0.55 s / 0.56 s)</strong>, Docker &amp; Podman ready — <strong>7,072 / 6,818 tok/s</strong> cold prompt, <strong>68.8 prose / 108.9 CLI code / 181.9 edit</strong> 1-user, <strong>259.0 tok/s</strong> 8-user (<strong>219.0 tok/s</strong> Strict BF16), at <strong>2.0 GHz cap</strong>.
</p>

<p align="center">
  <a href="#zero-latency-hybrid-speculative-arbiter-mtp--dflash-2--copysuffix">Hybrid Arbiter</a> ·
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

## Zero-Latency Hybrid Speculative Arbiter (`MTP ↔ DFlash-2 / CopySuffix`)

When `--dflash2` is loaded alongside Mistral 5's native `MTP` head, the built-in arbiter switches drafters automatically with **0% switching tax** and **100% lossless bit-exact output (`12/12 EXACT_512` parity vs 0-draft AR across FP8 and BF16)**:

| Workload Phase | Active Drafter | Switching Mechanism | Why It Wins |
| :--- | :--- | :--- | :--- |
| Reasoning (`[THINK]`) & Prose | **Native 64K `MTP`** | Instant switch on token `34` (`[THINK]`) + miss-backoff tail gate | Eliminates mid-cycle sync stalls (**68.8 srv / 80.9 CLI tok/s** FP8, **57.5** BF16) |
| Code, JSON & Structured (`C1`) | **Unified 262K `DFlash-2` (`Tree8`/`Linear8`)** | Instant switch on token `35` (`[/THINK]`) + SE-gated probe & `dfl_conf32` | Up to **74.4 srv / 108.9 CLI tok/s** (FP8) and **59.2 srv / 88.9 CLI tok/s** (BF16) |
| Code Edits & Numbered Listings | **CPU `CopySuffix` 128-Probe + `PromptViews`** | Per-request isolated suffix + line-stripped/JSON-escaped copy views | **130.8 verbatim / 181.9 numbered edit** FP8 · **149.1 / 156.3** BF16 (`+73–78%`) |
| Multi-User (`C4` / `C8`) | **Batched `MTP` + Partial `copy_shared`** | Per-slot isolated `1..3`-tok suffix prefix + `BatchYield` depth controller | **174.4 C4 / 259.0 C8 tok/s** (FP8) and **149.1 C4 / 219.0 C8 tok/s** (BF16) |
| 100K Sparse Context (`C1` / `C4`) | **Sparse-Aware `MTP ↔ DFlash-2`** | Sparse-linear DFlash-2 (`24→12` scans) + sparse-calibrated cost gate | **69.8 C1 / 169.0 C4 (4/4)** FP8 · **56.8 C1 / 143.3 C4 (4/4)** BF16 |

---

## Hardware, Clock Cap & Precision Disclosure

> **Measured below stock boost** under a quiet thermal cap with transparent dual-precision modes:
> - **Clock cap:** **1,989 MHz** actual cap (`0–2,000 MHz` via `nvidia-smi -lgc 0,2000`) vs 3,003 MHz stock (**-33.4%**). Uncapped GB10 units score higher on prefill and compute-bound passes.
> - **Official Mistral Config (`--dense-mode fp8`, default):** `MXFP8` dense projections matching Mistral's official HuggingFace `params.json` + native `MXFP4` experts + lossless `pico12 v2` packing on remaining native `BF16` projections (`56/56` in `46–53 ms`, saving `63 MiB/step`). Zero destructive NVFP4/INT4 quantization.
> - **Strict BF16 Mode (`--dense-mode bf16`):** Unquantized `BF16` dense projections packed losslessly with `pico12 v2` (`211/224` matrices in `298 ms`, **0-bit-loss** verified on GPU, saving **1,442 MiB/step** DRAM bandwidth) + native `MXFP4` experts.
> - **Hardware & fidelity:** 1× NVIDIA DGX Spark GB10 (`SM 12.1a`, 48 SMs, 128 GiB UMA, **273 GB/s**), CUDA 13.0 (**0 raw PTX 9.1**, **0 spills across 1,027 linked `sm_121a` functions per binary**), **Pixtral BF16 vision active by default**, **12/12 real 0-draft AR (`--no-mtp --no-suffix`) `EXACT_512` parity** (`6/6` FP8 + `6/6` BF16), `0` lazy greedy graph captures, and 100% host + GPU tests passing (`0` skipped).

---

## Benchmarks

### Same-Clock Head-to-Head vs SmallTide v0.4.4 (1,989 MHz)

Live measured on the exact same `1× GB10` node (`1,989 MHz` cap), identical deterministic prompts (zero random nonces), and identical weights against [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (MIT, commit `75dfced`). Every number below comes from the single released `v1.7.0` build.

#### Official Mistral Config — FP8 Dense + MXFP4 Experts (`--dense-mode fp8`)

| Task | This Engine (FP8) | SmallTide v0.4.4 (FP8) | Delta |
| :--- | ---: | ---: | ---: |
| Prompt 25K / 51K (cold) | **7,072 / 7,041 tok/s** | 3,302 tok/s | **2.14×** |
| Prompt 100K (cold) | **6,818 tok/s** | 3,171 tok/s | **2.15×** |
| Decode Prose (1 user) | **68.8 tok/s** | 63.1 tok/s | **+9.0%** |
| Decode Code (1 user) | **74.4 / 108.9 tok/s** | 65.1–69.0 tok/s | **+7.8% / 1.58×** |
| Code Edit (`CopySuffix` / `PromptViews`) | **130.8 / 181.9 tok/s** | — | **2.71× / 3.77× AR** |
| Decode (4 users) | **174.4 tok/s** | 145.3 tok/s | **+20.0%** |
| Decode (8 users) | **259.0 tok/s** | 213.1 tok/s | **+21.5%** |
| 100K Context (1 user) | **69.8 tok/s (PASS)** | 68.8 tok/s (PASS) | **+1.5%** |
| 100K Context (4 users) | **169.0 tok/s (4/4)** | 135.6 tok/s (2/4) | **+24.6% · 4/4** |
| Vision (Pixtral BF16) | **0.55 s** | 1.27 s | **2.31× faster** |
| Cold Load / Ready | **15.4 s / 16.2 s** | +33 s / 46.3 GiB pack | **Direct load** |
| Exact 512-Token Parity | **6/6 PASS** | 1/2 (fast-math) | **Bit-exact** |

<sub>*Measured 2027-01-01 at 1,989 MHz (`58.0–59.1 GiB` GPU, `69.4–73.5 GiB` UMA): `68.8` ABBA prose (`80.9` CLI THINK), `74.4` server / `108.9` CLI code, `130.8` verbatim `CopySuffix` / `181.9` numbered-listing `PromptViews` edit (bit-exact SHA), `174.4` ABBA (`176.3` peak) 4-user, `259.0` DF2 ABBA / `254.8` MTP 8-user, `0.67 s` tools, `0.12 s` visible TTFT with `thinking=false`, `tools` + `response_format` coexistence PASS, `69.8` PASS 100K 1-user (`6,770` PP), `169.0` (`4/4` needles PASS, `6,818` PP agg) 100K 4-user.*</sub>

#### Strict BF16 — Lossless 12-Bit `pico12 v2` BF16 Dense + MXFP4 Experts (`--dense-mode bf16`)

| Task | This Engine (BF16) | SmallTide v0.4.4 (BF16) | Delta |
| :--- | ---: | ---: | ---: |
| Prompt 25K / 51K (cold) | **5,614 / 5,605 tok/s** | 2,958 tok/s | **1.90×** |
| Prompt 100K (cold) | **5,461 tok/s** | 2,848 tok/s | **1.92×** |
| Decode Prose (1 user) | **57.5 tok/s** | 51.9 tok/s | **+10.8%** |
| Decode Code (1 user) | **59.2 / 88.9 tok/s** | 52.7 tok/s | **+12.3% / 1.69×** |
| Code Edit (`CopySuffix` / `PromptViews`) | **149.1 / 156.3 tok/s** | — | **4.04× / 4.23× AR** |
| Decode (4 users) | **149.1 tok/s** | 129.8 tok/s | **+14.9%** |
| Decode (8 users) | **219.0 tok/s** | 180.2 tok/s | **+21.5%** |
| 100K Context (1 user) | **56.8 tok/s (PASS)** | 55.3 tok/s (FAIL) | **+2.7% · PASS** |
| 100K Context (4 users) | **143.3 tok/s (4/4)** | 113.8 tok/s (3/4) | **+25.9% · 4/4** |
| Vision (Pixtral BF16) | **0.56 s** | 1.36 s | **2.43× faster** |
| Cold Load / Ready | **15.7 s / 16.7 s** | +33 s / 46.3 GiB pack | **Direct load** |
| Exact 512-Token Parity | **6/6 PASS** | 0/2 (fast-math) | **Bit-exact** |

<sub>*Measured 2027-01-01 at 1,989 MHz (`65.7–66.8 GiB` GPU, `77.1–81.1 GiB` UMA, `211/224` BF16 matrices packed in `298 ms` saving `1,442 MiB/step` with 0-bit loss): `5,461` 4-user 100K prompt, `57.5` prose (`+6.3%` A/B vs v1.6.0), `59.2` server / `88.9` CLI code, `149.1` verbatim `CopySuffix` / `156.3` numbered-listing `PromptViews` edit (`+77.9%`, bit-exact SHA), `149.1` MTP / `143.6` DF2 4-user, `219.0` MTP / `218.6` DF2 8-user, `0.096 s` visible TTFT with `thinking=false`, `tools` + `response_format` coexistence PASS, `56.8` PASS 100K 1-user, `143.3` (`4/4` needles PASS) 100K 4-user.*</sub>

### Same-GPU Community Stacks (1× NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Precision & Clock | Prompt | Decode (1 user) | Decode (8 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine v1.7.0 (FP8)** | **Official FP8 · 2.0 GHz** | **7,072 tok/s** | **68.8 tok/s** | **259.0 tok/s** |
| **This Engine v1.7.0 (BF16)** | **Strict BF16 · 2.0 GHz** | **5,614 tok/s** | **57.5 tok/s** | **219.0 tok/s** |
| [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (FP8) | Official FP8 · 2.0 GHz | 3,302 tok/s | 63.1 tok/s | 213.1 tok/s |
| [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (BF16) | Strict BF16 · 2.0 GHz | 2,958 tok/s | 51.9 tok/s | 180.2 tok/s |
| [Alzeo v1.76.0](https://github.com/hasso5703/alzeo/blob/v1.76.0/docs/mistral-5-nano-evidence.md) | Native · 2.0 GHz | — | 60.7 tok/s | — |
| [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (FP8) | Official FP8 · 3.0 GHz | 6,051 tok/s | 73.2 tok/s | 250.4 tok/s |
| [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (BF16) | Strict BF16 · 3.0 GHz | 4,838 tok/s | 66.8 tok/s | 216.2 tok/s |
| [MiaAI-Lab NemoChonk](https://github.com/MiaAI-Lab/NemoChonk-Engine) | Official FP8 · 3.0 GHz | 4,272 tok/s | 73.3 tok/s | 223.9 tok/s |
| [PlusTen-AI v1.1.7](https://github.com/PlusTen-AI/Mistral-5-Nano-TP1-2) | Native · 3.0 GHz | 5,756 tok/s | 64.6 tok/s | 205.2 tok/s |
| [SparkChonk 0.8 Strict](https://github.com/Enntity/sparkchonk) | Strict BF16 · 3.0 GHz | 4,527 tok/s | 60.4 tok/s | 206.9 tok/s |
| Stock Mistral vLLM | Native · 3.0 GHz | 2,457 tok/s | 29.5 tok/s | — |
| [Upstream Sparkles v3.23.0](https://github.com/devteapot/Sparkles/releases/tag/v3.23.0) | Quant NVFP4 · 3.0 GHz | 8,866 tok/s | 113.5 tok/s | 318.5 tok/s |
| [spark.cu v12.2.0 Crown](https://github.com/andginja/spark.cu/releases/tag/v12.2.0) | Quant NVFP4 · 3.0 GHz | 11,067 tok/s | 102.8 tok/s | 363.4 tok/s |
| [Nosia v10.3.0](https://github.com/dilolabs/nosia-nano/releases/tag/v10.3.0) | Quant INT4 · 3.0 GHz | 7,648 tok/s | 93.9 tok/s | 218.5 tok/s |
| [SparkChonk 0.8.3](https://github.com/Enntity/sparkchonk/releases/tag/v0.8.3) | Quant NVFP4 · 3.0 GHz | 11,620 tok/s | 89.1 tok/s | 324.2 tok/s |

<sub>*Verified 2027-01-01 on 1× GB10 (273 GB/s). Rows tagged `2.0 GHz` were live-measured under the exact same 1,989 MHz cap (Alzeo from its published 2 GHz evidence); rows tagged `3.0 GHz` are published stock-clock community results via [SparkModelBench](https://github.com/Enntity/sparkmodelbench) and official release notes. Even at 2.0 GHz cap, this engine leads every uncapped 3.0 GHz native stack on prompt (`7,072` FP8 / `5,614` BF16) AND on 8-user decode in both Official FP8 (**259.0** vs SmallTide 3.0 GHz `250.4`, MiaAI-Lab `223.9`, INT4 Nosia `218.5`) and Strict BF16 (**219.0** vs SmallTide 3.0 GHz `216.2`). No verified 1× GB10 native benchmarks exist for llama.cpp, SGLang, TensorRT-LLM, or Strata.*</sub>

---

## Key Optimizations

- **Zero-Spill 1-Pass 256-Bit Wide-Residual Short-Decode & Warp-Lane Gates:** Evaluates R=3 write, retention, and read sigmoid gates in parallel across warp lanes 0..6 and unifies `T < 64` decode/verify onto the zero-SMEM 256-bit 1-pass kernel (`-76` barriers/step, **0 spills across 1,027 linked `sm_121a` functions**), lifting C1 prose (`+5.3%` FP8 / `+6.3%` BF16), CLI code (`108.9` / `88.9`), C4 (`174.4` / `149.1`), and C8 (`259.0` / `219.0`).
- **Mid-Cycle MTP Sync-Stall Elimination & Sparse-Linear 100K DFlash-2:** Gates Tier-1 MTP-3 suffix tail probes against sparse contexts with exponential miss-backoff (`8→64`) to remove wasted mid-cycle `cudaStreamSynchronize` stalls, and adds default-ON `>= 16K` sparse-linear DFlash-2 (`24→12` 100K indexer scans/step) with `4/4` needle recall at `4×100K`.
- **`CopySuffix` 128-Probe, `K=64` BigJump Fix & Per-Request `PromptViews`:** Widens bounded suffix scans to 128 probes (`MAX_COMPARISONS=4096`), calibrates `K=64` BigJump thresholds (`130.8` FP8 / `149.1` BF16 verbatim edits), and introduces strictly per-request isolated line-stripped & JSON-escaped `PromptViews` delivering **181.9 tok/s FP8 (+73.1%)** and **156.3 tok/s BF16 (+77.9%)** bit-exact numbered code edits.
- **Async `cudaMemPool_t` Prefix Snapshots & Pinned Hot-Path I/O:** Pools GPU prefix checkpoints and step-1 replay buffers in a 2 GiB release-threshold `cudaMemPool_t` allocator, routes replay/stochastic scalar transfers through pinned staging buffers, and guards `pico12` L2 hints on CUDA `>= 12.9`.
- **Full Agentic Serving (`tools` + `response_format` Coexistence & `thinking=false`):** Extends `ConstrainedDecodeSession` with `Phase::TOOL_CALL` so requests combining `tools` (`tool_choice=auto`) and `response_format` emit `[TOOL_CALLS]` or schema-valid JSON cleanly across `/v1/chat/completions` and `/v1/responses`, alongside `chat_template_kwargs.thinking=false` (`0.12 s` / `0.096 s` TTFT) and optional `M5GraphLru` eviction ([`ARCHITECTURE.md`](ARCHITECTURE.md)).

---

## Quick Start (Docker, Podman & Native)

Requires 1× DGX Spark GB10 (`sm_121a`, 128 GiB), CUDA 13.0+, and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) weights (plus optional [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) drafter — neither included).

### Docker & Podman (Recommended)

```bash
# Build SM 12.1a container image (enforces 0 PTX 9.1 and 0 spills at build time)
docker build -t mistral5-nano-gb10 .
# Or with Podman:
podman build -t mistral5-nano-gb10 .

# Run with Docker (Official FP8 + Zero-Latency Hybrid MTP <-> DFlash-2 / CopySuffix + Vision)
docker run --rm --gpus all -p 8080:8080 \
  -v /path/to/models:/models:ro \
  mistral5-nano-gb10 \
  --arch m5 --host 0.0.0.0 --port 8080 --dense-mode fp8 \
  --model /models/NemoChonk-Nano-95B-A7B-Preview \
  --dflash2 /models/NemoChonk-Nano-95B-A7B-DFlash2

# Run with Podman (Strict BF16 + Zero-Latency Hybrid MTP <-> DFlash-2 / CopySuffix + Vision)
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

Omit `--dflash2` to run standalone native MTP (`15.4 s` load / `16.2 s` ready). Query via OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`), or run `make test-m5` for full host + GPU parity and PTX/spill checks.

---

## License & Attribution

- **Upstream Engine:** Built on [**devteapot/Sparkles**](https://github.com/devteapot/Sparkles) (`Copyright (c) 2026 Sparkles Contributors`, MIT License).
- **Selected Kernel, Speculative & Serving Techniques:** Incorporates MIT-licensed techniques from [**raspy135/SmallTide**](https://github.com/raspy135/SmallTide) (`Copyright (c) 2026 Ryan Kojima`), [**andginja/spark.cu**](https://github.com/andginja/spark.cu), [**jesdga95/basalt**](https://github.com/jesdga95/basalt), and [**gufo-org/gufo**](https://github.com/gufo-org/gufo), plus Apache-2.0 techniques from [**PlusTen-AI/Mistral-5-Nano-TP1-2**](https://github.com/PlusTen-AI/Mistral-5-Nano-TP1-2), [**eugene-kamenev/Infernix-dgx-spark-gb10**](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10), and [**MiaAI-Lab/NemoChonk-Engine**](https://github.com/MiaAI-Lab/NemoChonk-Engine) — see [`NOTICE`](NOTICE) for exact file attribution and preserved license notices.
- **Weights (not included):** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and optional [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Attribution:** **MIT License** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — any reuse, fork, or redistribution must keep `LICENSE` and `NOTICE` crediting **PwnPeter**, **Sparkles Contributors**, **SmallTide**, **PlusTen-AI**, **spark.cu**, **basalt**, **gufo**, **Infernix**, and **MiaAI-Lab**.
