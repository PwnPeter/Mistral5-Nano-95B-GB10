<h1 align="center">Mistral 5 Nano 95B on NVIDIA DGX Spark GB10 (<code>SM 12.1a</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 · Mistral 5 Nano 95B · 100% Native · Vision">
</p>

<p align="center">
  <code>SM 12.1a</code> C++17/CUDA engine for <strong>Mistral 5 Nano 95B A7B</strong> on 1× <strong>NVIDIA DGX Spark GB10 (128 GiB)</strong> — <strong>100% native weights</strong> (Official <code>MXFP8</code> dense &amp; Strict lossless <code>BF16</code> via 12-bit <code>pico12 v2</code>), <strong>Zero-Latency Hybrid <code>MTP ↔ DFlash-2 / CopySuffix</code> Arbiter</strong> (<strong>0% switching tax</strong>, <strong>12/12 <code>EXACT_512</code></strong> bit-exact vs AR), <strong>Pixtral BF16 vision (0.52 s / 0.56 s)</strong>, Docker &amp; Podman ready — <strong>7,060 / 6,785 tok/s</strong> cold prompt, <strong>67.6 prose / 102.2 CLI code / 126.9 edit</strong> 1-user, <strong>254.4 tok/s</strong> 8-user (<strong>217.6 tok/s</strong> Strict BF16), at <strong>2.0 GHz cap</strong>.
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
| Reasoning (`[THINK]`) & Prose | **Native 64K `MTP`** | Instant switch on token `34` (`[THINK]`) + 64-row deferred tap buffer | Avoids DFlash-2 draft overhead on high-entropy reasoning (`0%` switch tax) |
| Code, JSON & Structured (`C1`) | **Unified 262K `DFlash-2` (`Tree8`/`Linear8`)** | Instant switch on token `35` (`[/THINK]`) + SE-gated probe & `dfl_conf32` | Up to **74.2 srv / 102.2 CLI tok/s** (FP8) and **59.9 srv / 85.2 CLI tok/s** (BF16) |
| Code Edits & Verbatim Copies | **CPU `< 1 µs` `CopySuffix` Pre-Drafter** | Per-request isolated suffix match with 0-sync stale guard | **126.9 tok/s** FP8 (`+12.5%` vs MTP, `2.71×` AR) · **144.4 tok/s** BF16 (`+12.8%`, `3.98×` AR) |
| Multi-User (`C4` / `C8`) | **Batched `MTP` + Partial `copy_shared`** | Per-slot isolated `1..3`-tok suffix prefix + `BatchYield` depth controller | **173.3 C4 / 254.4 C8 tok/s** (FP8) and **146.0 C4 / 217.6 C8 tok/s** (BF16) |
| 100K Sparse Context (`C1` / `C4`) | **Sparse-Aware `MTP ↔ DFlash-2`** | Live counterfactual ms-cost gate protecting 100K sparse DSA passes | **69.8 C1 / 171.3 C4 tok/s** (FP8) · **60.1 C1 / 141.0 C4 tok/s (4/4)** (BF16) |

---

## Hardware, Clock Cap & Precision Disclosure

> **Measured below stock boost** under a quiet thermal cap with transparent dual-precision modes:
> - **Clock cap:** **1,989 MHz** actual cap (`0–2,000 MHz` via `nvidia-smi -lgc 0,2000`) vs 3,003 MHz stock (**-33.4%**). Uncapped GB10 units score higher on prefill and compute-bound passes.
> - **Official Mistral Config (`--dense-mode fp8`, default):** `MXFP8` dense projections matching Mistral's official HuggingFace `params.json` + native `MXFP4` experts + lossless `pico12 v2` packing on remaining native `BF16` projections (`56/56` in `47 ms`, saving `63 MiB/step`). Zero destructive NVFP4/INT4 quantization.
> - **Strict BF16 Mode (`--dense-mode bf16`):** Unquantized `BF16` dense projections packed losslessly with `pico12 v2` (`211/224` matrices in `286 ms`, **0-bit-loss** verified on GPU, saving **1,442 MiB/step** DRAM bandwidth) + native `MXFP4` experts.
> - **Hardware & fidelity:** 1× NVIDIA DGX Spark GB10 (`SM 12.1a`, 48 SMs, 128 GiB UMA, **273 GB/s**), CUDA 13.0 (**0 raw PTX 9.1**, **0 spills across 1,013 linked `sm_121a` functions per binary**), **Pixtral BF16 vision active by default**, **12/12 real 0-draft AR (`--no-mtp --no-suffix`) `EXACT_512` parity** (`6/6` FP8 + `6/6` BF16), `0` lazy greedy graph captures, and `44/44` test suites passing (`0` skipped).

---

## Benchmarks

### Same-Clock Head-to-Head vs SmallTide v0.4.4 (1,989 MHz)

Live measured on the exact same `1× GB10` node (`1,989 MHz` cap), identical prompts/harness, and identical weights against [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (MIT, commit `75dfced`). Every number below comes from the single released `v1.6.0` build.

#### Official Mistral Config — FP8 Dense + MXFP4 Experts (`--dense-mode fp8`)

| Task | This Engine (FP8) | SmallTide v0.4.4 (FP8) | Delta |
| :--- | ---: | ---: | ---: |
| Prompt 51K (cold) | **7,060 tok/s** | 3,302 tok/s | **2.14×** |
| Prompt 100K (cold) | **6,785 tok/s** | 3,171 tok/s | **2.14×** |
| Decode Prose (1 user) | **67.6 tok/s** | 63.1 tok/s | **+7.1%** |
| Decode Code (1 user) | **74.2 / 102.2 tok/s** | 65.1–69.0 tok/s | **+7.5% / 1.48×** |
| Code Edit (`CopySuffix`) | **126.9 tok/s** | — | **2.71× vs AR** |
| Decode (4 users) | **173.3 tok/s** | 145.3 tok/s | **+19.3%** |
| Decode (8 users) | **254.4 tok/s** | 213.1 tok/s | **+19.4%** |
| 100K Context (1 user) | **69.8 tok/s (PASS)** | 68.8 tok/s (PASS) | **+1.5%** |
| 100K Context (4 users) | **171.3 tok/s (4/4)** | 135.6 tok/s (2/4) | **+26.3%** |
| Vision (Pixtral BF16) | **0.52 s** | 1.27 s | **2.44× faster** |
| Cold Load / Ready | **15.2 s / 16.1 s** | +33 s / 46.3 GiB pack | **Direct load** |
| Exact 512-Token Parity | **6/6 PASS** | 1/2 (fast-math) | **Bit-exact** |

<sub>*Measured 2027-01-01 at 1,989 MHz (`58.0–59.1 GiB` GPU, `69.5–70.8 GiB` UMA): `250.8` wall / `254.4` dec on 8 users (`256.6` fixed batch), `171.9` wall / `173.3` dec on 4 users, `67.6` median (`69.9` peak / `73.3` fixed) prose, `74.2` peak server / `102.2` CLI code, `0.68 s` tools, `0.13 s` visible TTFT with `chat_template_kwargs.thinking=false` (`4.1×` vs `0.52 s`), `69.8` MTP / `65.6` PASS DF2 / `73.5` PASS fixed 100K 1-user, `171.3` DF2 / `163.6` (`4/4` needles) MTP 100K 4-user. SmallTide v0.4.4 has no DFlash-2 and requires a 46.3 GiB `.stide` repack.*</sub>

#### Strict BF16 — Lossless 12-Bit `pico12 v2` BF16 Dense + MXFP4 Experts (`--dense-mode bf16`)

| Task | This Engine (BF16) | SmallTide v0.4.4 (BF16) | Delta |
| :--- | ---: | ---: | ---: |
| Prompt 51K (cold) | **5,642 tok/s** | 2,958 tok/s | **1.91×** |
| Prompt 100K (cold) | **5,480 tok/s** | 2,848 tok/s | **1.92×** |
| Decode Prose (1 user) | **56.8 tok/s** | 51.9 tok/s | **+9.4%** |
| Decode Code (1 user) | **59.9 / 85.2 tok/s** | 52.7 tok/s | **+13.7% / 1.62×** |
| Code Edit (`CopySuffix`) | **144.4 tok/s** | — | **3.98× vs AR** |
| Decode (4 users) | **146.0 tok/s** | 129.8 tok/s | **+12.5%** |
| Decode (8 users) | **217.6 tok/s** | 180.2 tok/s | **+20.8%** |
| 100K Context (1 user) | **60.1 tok/s (PASS)** | 55.3 tok/s (FAIL) | **+8.7% · PASS** |
| 100K Context (4 users) | **141.0 tok/s (4/4)** | 113.8 tok/s (3/4) | **+23.9% · 4/4** |
| Vision (Pixtral BF16) | **0.56 s** | 1.36 s | **2.43× faster** |
| Cold Load / Ready | **15.3 s / 16.1 s** | +33 s / 46.3 GiB pack | **Direct load** |
| Exact 512-Token Parity | **6/6 PASS** | 0/2 (fast-math) | **Bit-exact** |

<sub>*Measured 2027-01-01 at 1,989 MHz (`65.7–66.8 GiB` GPU, `77.2–78.4 GiB` UMA, `211/224` BF16 matrices packed in `286 ms` saving `1,442 MiB/step` with 0-bit loss): `5,480` 4-user 100K prompt, `56.8` prose, `59.9` server / `85.2` CLI code, `144.9` wall / `146.0` dec 4-user, `213.9` wall / `217.6` dec 8-user (`218.6` fixed batch), `0.10 s` visible TTFT with `chat_template_kwargs.thinking=false` (`6.1×` vs `0.60 s`), `60.1` PASS 100K 1-user, `141.0` (`4/4` needles PASS within 1,024 tokens) 100K 4-user. SmallTide BF16 failed the 100K 1-user check.*</sub>

### Same-GPU Community Stacks (1× NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Precision & Clock | Prompt | Decode (1 user) | Decode (8 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine v1.6.0 (FP8)** | **Official FP8 · 2.0 GHz** | **7,060 tok/s** | **67.6 tok/s** | **254.4 tok/s** |
| **This Engine v1.6.0 (BF16)** | **Strict BF16 · 2.0 GHz** | **5,642 tok/s** | **56.8 tok/s** | **217.6 tok/s** |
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
| [spark.cu v12.1.1](https://github.com/andginja/spark.cu/releases/tag/v12.1.1) | Quant NVFP4 · 3.0 GHz | 11,067 tok/s | 102.8 tok/s | 363.4 tok/s |
| [Nosia v10.3.0](https://github.com/dilolabs/nosia-nano/releases/tag/v10.3.0) | Quant INT4 · 3.0 GHz | 7,648 tok/s | 93.9 tok/s | 218.5 tok/s |
| [SparkChonk 0.8.3](https://github.com/Enntity/sparkchonk/releases/tag/v0.8.3) | Quant NVFP4 · 3.0 GHz | 11,620 tok/s | 89.1 tok/s | 324.2 tok/s |

<sub>*Verified 2027-01-01 on 1× GB10 (273 GB/s). Rows tagged `2.0 GHz` were live-measured under the exact same 1,989 MHz cap (Alzeo from its published 2 GHz evidence); rows tagged `3.0 GHz` are published stock-clock community results via [SparkModelBench](https://github.com/Enntity/sparkmodelbench) and official release notes. Even at 2.0 GHz cap, this engine leads every uncapped 3.0 GHz native stack on prompt (`7,060` FP8 / `5,642` BF16) AND on 8-user decode in both Official FP8 (**254.4** vs SmallTide 3.0 GHz `250.4`, MiaAI-Lab `223.9`, INT4 Nosia `218.5`) and Strict BF16 (**217.6** vs SmallTide 3.0 GHz `216.2`). No verified 1× GB10 native benchmarks exist for llama.cpp, SGLang, TensorRT-LLM, or Strata.*</sub>

---

## Key Optimizations

- **Zero-Spill SM 12.1a `L2::evict_first` Streaming & Q/KV L2 Pinning:** Activates single-scope `L2::evict_first` / `L2::evict_normal` hints across dense, MoE, Q2 head, DFlash-2 linear, GDP, attention, prefill quantizers, and MTP kernels (`0` spills across `1,013` linked `sm_121a` functions per binary) — pushing 8-user decode to **254.4 tok/s** (FP8) / **217.6 tok/s** (BF16) and cold prompt to **7,060 / 6,785 tok/s**.
- **Zero-Cost CPU `CopySuffix` Pre-Drafter & Partial `copy_shared`:** Adds a `< 1 µs` per-request isolated `CopySuffix` pre-drafter (`K<=6..8`, 0-sync stale guard) delivering **126.9 tok/s** (FP8, `+12.5%` vs MTP) and **144.4 tok/s** (BF16, `+12.8%` vs MTP) bit-exact code edits while preserving `DFlash-2 Tree8` and per-slot `C4`/`C8` partial copies.
- **`ScreenBound` Certified Sampled Acceleration (`0.000000 KL`):** Adds 1-pass candidate-bound `top_p`/`top_k` nucleus certification in `kernels_core.cu` (`M5_SAMPLER_MAX_CAND=2048`) alongside exact AffQ4 `min_p` screening (`+7.0%` FP8 / `+17.4%` BF16 AR sampled throughput with bit-exact parity).
- **Batched 1-Slab `bf16-pico12-v2` & Warmed Pixtral Vision:** Packs eligible BF16 projections (`211/224` in BF16, `56/56` in FP8, **0-bit loss**) into one contiguous GPU slab (`47 ms` FP8 / `286 ms` BF16) and warms Pixtral `448×448` / `224×224` `cuBLASLt` plans in one pass — trimming cold boot to **15.2 s / 16.1 s** while cutting Pixtral vision to **0.52 s** (FP8) / **0.56 s** (BF16).
- **Serving Readiness (`chat_template_kwargs.thinking` & `M5GraphLru`):** Parses boolean `chat_template_kwargs.thinking` with conflict validation (`HTTP 400`) for **4.1×–6.1× faster visible TTFT** (`0.13 s` FP8 / `0.10 s` BF16 when disabled) and adds optional LRU CUDA graph eviction (`SPARKLES_M5_GRAPH_CACHE_MAX`, default `0` unlimited, `/health` `graph_evictions`) for unbounded multi-agent runs ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).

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

Omit `--dflash2` to run standalone native MTP (`15.2 s` load / `16.1 s` ready). Query via OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`), or run `make test-m5` for full host + GPU parity (including `pico12 v2` GPU 0-bit-loss round-trip) and PTX/spill checks.

---

## License & Attribution

- **Upstream Engine:** Built on [**devteapot/Sparkles**](https://github.com/devteapot/Sparkles) (`Copyright (c) 2026 Sparkles Contributors`, MIT License).
- **Selected Kernel, Speculative & Serving Techniques:** Incorporates MIT-licensed techniques from [**raspy135/SmallTide**](https://github.com/raspy135/SmallTide) (`Copyright (c) 2026 Ryan Kojima`) and [**andginja/spark.cu**](https://github.com/andginja/spark.cu), plus Apache-2.0 techniques from [**PlusTen-AI/Mistral-5-Nano-TP1-2**](https://github.com/PlusTen-AI/Mistral-5-Nano-TP1-2) and [**MiaAI-Lab/NemoChonk-Engine**](https://github.com/MiaAI-Lab/NemoChonk-Engine) — see [`NOTICE`](NOTICE) for exact file attribution and preserved license notices.
- **Weights (not included):** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and optional [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Attribution:** **MIT License** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — any reuse, fork, or redistribution must keep `LICENSE` and `NOTICE` crediting **PwnPeter**, **Sparkles Contributors**, **SmallTide**, **PlusTen-AI**, **spark.cu**, and **MiaAI-Lab**.
