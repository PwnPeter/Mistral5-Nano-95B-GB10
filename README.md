<h1 align="center">Mistral 5 Nano 95B on NVIDIA DGX Spark GB10 (<code>SM 12.1a</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 · Mistral 5 Nano 95B · 100% Native · Vision">
</p>

<p align="center">
  <code>SM 12.1a</code> C++17/CUDA engine for <strong>Mistral 5 Nano 95B A7B</strong> on 1× <strong>NVIDIA DGX Spark GB10 (128 GiB)</strong> — <strong>100% native weights</strong> (Official <code>MXFP8</code> dense &amp; Strict lossless <code>BF16</code> via 12-bit <code>pico12 v2</code>), <strong>Zero-Latency Hybrid <code>MTP ↔ DFlash-2 / Rename-Aware CopySuffix &amp; PromptViews</code> Arbiter</strong> (<strong>0% switching tax</strong>, <strong>12/12 <code>EXACT_512</code></strong> bit-exact vs AR), <strong>Pixtral BF16 vision (0.56 s / 0.57 s)</strong>, Docker &amp; Podman ready — <strong>7,022 / 6,811 tok/s</strong> cold prompt (<strong>0.13 s</strong> Turn-2 100K replay), <strong>66.2 prose / 106.7 CLI code / 174.8 edit</strong> 1-user, <strong>254.2 tok/s</strong> 8-user (<strong>216.4 tok/s</strong> Strict BF16), at <strong>2.0 GHz cap</strong>.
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
| Reasoning (`[THINK]`) & Prose | **Native 64K `MTP`** | Instant switch on token `34` (`[THINK]`) + miss-backoff tail gate | Eliminates mid-cycle sync stalls (**66.2 srv / 78.9 CLI tok/s** FP8, **56.4** BF16) |
| Code, JSON & Structured (`C1`) | **Unified 262K `DFlash-2` (`Tree8`/`Linear8`)** | Instant switch on token `35` (`[/THINK]`) + SE-gated probe & `dfl_conf32` | Up to **73.0 srv / 106.7 CLI tok/s** (FP8) and **60.2 srv / 87.9 CLI tok/s** (BF16) |
| Edits, Renames & Numbered Listings | **CPU `Rename-Aware CopySuffix` + `PromptViews`** | Per-slot identifier rename learner + line-stripped/JSON-escaped copy views | **121.9 rename (+9.9%) / 130.5 verbatim / 174.8 numbered** FP8 · **132.5 / 149.1 / 153.3** BF16 |
| Multi-User (`C4` / `C8`) | **Batched `MTP` + Partial `copy_shared`** | Per-slot isolated `1..3`-tok suffix prefix + `BatchYield` depth controller | **172.6 C4 / 254.2 C8 tok/s** (FP8) and **144.0 C4 / 216.4 C8 tok/s** (BF16) |
| 100K Sparse Context & Turn-2 Replay | **Sparse-Aware `MTP ↔ DFlash-2` + Pre-`[THINK]` Cache** | Sparse-linear DFlash-2 (`24→12` scans) + budget-capped & pre-`[THINK]` snapshots | **71.3 C1 / 171.2 C4 (4/4)** FP8 · **58.4 / 140.5 (4/4)** BF16 · **0.13 s / 0.10 s** Turn-2 TTFT |

---

## Hardware, Clock Cap & Precision Disclosure

> **Measured below stock boost** under a quiet thermal cap with transparent dual-precision modes:
> - **Clock cap:** **1,989 MHz** actual cap (`0–2,000 MHz` via `nvidia-smi -lgc 0,2000`) vs 3,003 MHz stock (**-33.4%**). Uncapped GB10 units score higher on prefill and compute-bound passes.
> - **Official Mistral Config (`--dense-mode fp8`, default):** `MXFP8` dense projections matching Mistral's official HuggingFace `params.json` + native `MXFP4` experts + lossless `pico12 v2` packing on remaining native `BF16` projections (`56/56` in `50.8 ms`, saving `63 MiB/step`). Zero destructive NVFP4/INT4 quantization.
> - **Strict BF16 Mode (`--dense-mode bf16`):** Unquantized `BF16` dense projections packed losslessly with `pico12 v2` (`211/224` matrices in `289.7 ms`, **0-bit-loss** verified on GPU, saving **1,442 MiB/step** DRAM bandwidth) + native `MXFP4` experts.
> - **Hardware & fidelity:** 1× NVIDIA DGX Spark GB10 (`SM 12.1a`, 48 SMs, 128 GiB UMA, **273 GB/s**), CUDA 13.0 (**0 raw PTX 9.1**, **0 spills across 1,027 linked `sm_121a` functions per binary**), **Pixtral BF16 vision active by default**, **12/12 real 0-draft AR (`--no-mtp --no-suffix`) `EXACT_512` parity** (`6/6` FP8 + `6/6` BF16), `0` lazy greedy graph captures, and 100% host + GPU tests passing (`0` skipped).

---

## Benchmarks

### Same-Clock Head-to-Head vs SmallTide v0.4.4 (1,989 MHz)

Live measured on the exact same `1× GB10` node (`1,989 MHz` cap), identical deterministic prompts (zero random nonces), and identical weights against [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (MIT, commit `75dfced`). Every number below comes from the single released `v1.8.0` build.

#### Official Mistral Config — FP8 Dense + MXFP4 Experts (`--dense-mode fp8`)

| Task | This Engine (FP8) | SmallTide v0.4.4 (FP8) | Delta |
| :--- | ---: | ---: | ---: |
| Prompt 25K / 51K (cold) | **7,022 / 7,020 tok/s** | 3,302 tok/s | **2.13×** |
| Prompt 100K (cold) | **6,811 tok/s** | 3,171 tok/s | **2.15×** |
| Turn-2 100K Replay TTFT (`thinking=false`) | **0.13 s** (15.00 s cold) | — | **117.7×** |
| Decode Prose (1 user) | **66.2 tok/s** | 63.1 tok/s | **+4.9%** |
| Decode Code (1 user) | **73.0 / 106.7 tok/s** | 65.1–69.0 tok/s | **+5.8% / 1.55×** |
| Edit (`Rename` / `Verbatim` / `PromptViews`) | **121.9 / 130.5 / 174.8 tok/s** | — | **2.54×–3.64× AR** |
| Decode (4 users) | **172.6 tok/s** | 145.3 tok/s | **+18.8%** |
| Decode (8 users) | **254.2 tok/s** | 213.1 tok/s | **+19.3%** |
| 100K Context (1 user) | **71.3 tok/s (PASS)** | 68.8 tok/s (PASS) | **+3.6%** |
| 100K Context (4 users) | **171.2 tok/s (4/4)** | 135.6 tok/s (2/4) | **+26.3% · 4/4** |
| Vision (Pixtral BF16) | **0.56 s** | 1.27 s | **2.27× faster** |
| Cold Load / Ready | **15.4 s / 20.2 s** | +33 s / 46.3 GiB pack | **Direct load** |
| Exact 512-Token Parity | **6/6 PASS** | 1/2 (fast-math) | **Bit-exact** |

<sub>*Measured 2027-01-02 at 1,989 MHz (`59.11 GiB` GPU, `70.88 GiB` UMA): `66.2` deterministic prose (`78.9` CLI THINK), `73.0` server / `106.7` CLI code, `121.9` rename-aware refactor (`+9.9%` same-node A/B vs v1.7.0, bit-exact SHA) / `130.5` verbatim `CopySuffix` / `174.8` numbered `PromptViews` edit, `15.00 s → 0.13 s` (`117.7×`) Turn-2 `100.6K` replay TTFT, `172.6` 4-user, `254.2` 8-user, `0.12 s` visible TTFT with `thinking=false`, declared `[TOOL_CALLS]` guard + `tools`/`response_format` coexistence + `reasoning_replay_turns` (`-223` tokens) PASS, `71.3` PASS 100K 1-user (`76.5` @ `109.9K`), `171.2` (`4/4` needles PASS, `6,782` PP agg) 100K 4-user.*</sub>

#### Strict BF16 — Lossless 12-Bit `pico12 v2` BF16 Dense + MXFP4 Experts (`--dense-mode bf16`)

| Task | This Engine (BF16) | SmallTide v0.4.4 (BF16) | Delta |
| :--- | ---: | ---: | ---: |
| Prompt 25K / 51K (cold) | **5,599 / 5,606 tok/s** | 2,958 tok/s | **1.90×** |
| Prompt 100K (cold) | **5,508 tok/s** | 2,848 tok/s | **1.93×** |
| Turn-2 100K Replay TTFT (`thinking=false`) | **0.10 s** (18.68 s cold) | — | **182.6×** |
| Decode Prose (1 user) | **56.4 tok/s** | 51.9 tok/s | **+8.7%** |
| Decode Code (1 user) | **60.2 / 87.9 tok/s** | 52.7 tok/s | **+14.2% / 1.67×** |
| Edit (`Rename` / `Verbatim` / `PromptViews`) | **132.5 / 149.1 / 153.3 tok/s** | — | **3.62×–4.19× AR** |
| Decode (4 users) | **144.0 tok/s** | 129.8 tok/s | **+10.9%** |
| Decode (8 users) | **216.4 tok/s** | 180.2 tok/s | **+20.1%** |
| 100K Context (1 user) | **58.4 tok/s (PASS)** | 55.3 tok/s (FAIL) | **+5.6% · PASS** |
| 100K Context (4 users) | **140.5 tok/s (4/4)** | 113.8 tok/s (3/4) | **+23.5% · 4/4** |
| Vision (Pixtral BF16) | **0.57 s** | 1.36 s | **2.39× faster** |
| Cold Load / Ready | **15.6 s / 19.5 s** | +33 s / 46.3 GiB pack | **Direct load** |
| Exact 512-Token Parity | **6/6 PASS** | 0/2 (fast-math) | **Bit-exact** |

<sub>*Measured 2027-01-02 at 1,989 MHz (`66.78 GiB` GPU, `78.53 GiB` UMA, `211/224` BF16 matrices packed in `289.7 ms` saving `1,442 MiB/step` with 0-bit loss): `5,508` 100K prompt (`5,461` 4-user agg), `56.4` prose, `60.2` server / `87.9` CLI code, `132.5` rename-aware refactor (`+4.0%` same-node A/B vs v1.7.0, bit-exact SHA) / `149.1` verbatim `CopySuffix` / `153.3` numbered `PromptViews` edit, `18.68 s → 0.10 s` (`182.6×`) Turn-2 `100.6K` replay TTFT, `144.0` 4-user, `216.4` 8-user, `0.098 s` visible TTFT with `thinking=false`, declared `[TOOL_CALLS]` guard + `tools`/`response_format` coexistence + `reasoning_replay_turns` PASS, `58.4` PASS 100K 1-user (`60.5` @ `109.9K`), `140.5` (`4/4` needles PASS) 100K 4-user.*</sub>

### Same-GPU Community Stacks (1× NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Precision & Clock | Prompt | Decode (1 user) | Decode (8 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine v1.8.0 (FP8)** | **Official FP8 · 2.0 GHz** | **7,022 tok/s** | **66.2 tok/s** | **254.2 tok/s** |
| **This Engine v1.8.0 (BF16)** | **Strict BF16 · 2.0 GHz** | **5,606 tok/s** | **56.4 tok/s** | **216.4 tok/s** |
| [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (FP8) | Official FP8 · 2.0 GHz | 3,302 tok/s | 63.1 tok/s | 213.1 tok/s |
| [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (BF16) | Strict BF16 · 2.0 GHz | 2,958 tok/s | 51.9 tok/s | 180.2 tok/s |
| [Alzeo v1.79.0](https://github.com/hasso5703/alzeo/blob/v1.79.0/docs/mistral-5-nano-evidence.md) | Native · 2.0 GHz | — | 60.7 tok/s | — |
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

<sub>*Verified 2027-01-02 on 1× GB10 (273 GB/s). Rows tagged `2.0 GHz` were live-measured under the exact same 1,989 MHz cap (Alzeo from its published 2 GHz evidence); rows tagged `3.0 GHz` are published stock-clock community results via [SparkModelBench](https://github.com/Enntity/sparkmodelbench) and official release notes. Even at 2.0 GHz cap, this engine leads every uncapped 3.0 GHz native stack on prompt (`7,022` FP8 / `5,606` BF16) AND on 8-user decode in both Official FP8 (**254.2** vs SmallTide 3.0 GHz `250.4`, MiaAI-Lab `223.9`, INT4 Nosia `218.5`) and Strict BF16 (**216.4** vs SmallTide 3.0 GHz `216.2`). No verified 1× GB10 native benchmarks exist for llama.cpp, SGLang, TensorRT-LLM, or Strata.*</sub>

---

## Key Optimizations

- **Rename-Aware `CopySuffix` & Per-Request `PromptViews`:** Extends bounded 128-probe CPU suffix drafting with a strictly per-slot identifier rename cursor & learner — lifting symbol-renaming refactors to **121.9 tok/s FP8 (+9.9%)** and **132.5 tok/s BF16 (+4.0%)** alongside **130.5 / 149.1** verbatim edits and **174.8 / 153.3** numbered `PromptViews` edits with 100% bit-exact SHA parity.
- **Pre-`[THINK][/THINK]` Snapshots, Budget-Capped Checkpoints & Parked KV Reclamation:** Saves reusable prefix snapshots strictly before closed thinking-OFF tails (`15.00 s → 0.13 s` FP8 / `18.68 s → 0.10 s` BF16 Turn-2 `100.6K` replay), caps oversized snapshots cleanly at `kv_pool_pages / 4` (`SPARKLES_SNAPSHOT_BUDGET_PAGES` override) with multimodal grid-span safety, reclaims parked KV loans under pressure, and hardens `KvDiskStore` CRC/key corruption fallback.
- **Declared `[TOOL_CALLS]` Name Guard, `reasoning_replay_turns` & Clean Forced-Tool Termination:** Constrains speculative and sampled `[TOOL_CALLS]` names strictly to declared tools via per-slot transactional stop tokens (`SPARKLES_TOOL_NAME_GUARD`), prunes older assistant reasoning turns (`reasoning_replay_turns`, saving `-223` prompt tokens in multi-turn tests), cleanly terminates forced tool calls at `[THINK]`, and preserves `tools` + `response_format` coexistence.
- **Zero-Spill 1-Pass 256-Bit Wide-Residual Short-Decode & Warp-Lane Gates:** Evaluates R=3 write, retention, and read sigmoid gates in parallel across warp lanes 0..6 and unifies `T < 64` decode/verify onto zero-SMEM 256-bit kernels (**0 spills across 1,027 linked `sm_121a` functions**, **0 raw PTX 9.1**).
- **Mid-Cycle MTP Sync-Stall Elimination & Sparse-Linear 100K DFlash-2:** Gates Tier-1 MTP-3 suffix tail probes with exponential miss-backoff (`8→64`) and enables default-ON `>= 16K` sparse-linear DFlash-2 (`24→12` 100K indexer scans/step) delivering **71.3 C1 / 171.2 C4 (4/4)** FP8 and **58.4 C1 / 140.5 C4 (4/4)** BF16 ([`ARCHITECTURE.md`](ARCHITECTURE.md)).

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

Omit `--dflash2` to run standalone native MTP (`15.4 s` load). Query via OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`), or run `make test-m5` for full host + GPU parity and PTX/spill checks.

---

## License & Attribution

- **Upstream Engine:** Built on [**devteapot/Sparkles**](https://github.com/devteapot/Sparkles) (`Copyright (c) 2026 Sparkles Contributors`, MIT License).
- **Selected Kernel, Speculative & Serving Techniques:** Incorporates MIT-licensed techniques from [**raspy135/SmallTide**](https://github.com/raspy135/SmallTide) (`Copyright (c) 2026 Ryan Kojima`), [**andginja/spark.cu**](https://github.com/andginja/spark.cu), [**jesdga95/basalt**](https://github.com/jesdga95/basalt), and [**gufo-org/gufo**](https://github.com/gufo-org/gufo), plus Apache-2.0 techniques from [**PlusTen-AI/Mistral-5-Nano-TP1-2**](https://github.com/PlusTen-AI/Mistral-5-Nano-TP1-2), [**eugene-kamenev/Infernix-dgx-spark-gb10**](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10), and [**MiaAI-Lab/NemoChonk-Engine**](https://github.com/MiaAI-Lab/NemoChonk-Engine) — see [`NOTICE`](NOTICE) for exact file attribution and preserved license notices.
- **Weights (not included):** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and optional [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Attribution:** **MIT License** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — any reuse, fork, or redistribution must keep `LICENSE` and `NOTICE` crediting **PwnPeter**, **Sparkles Contributors**, **SmallTide**, **PlusTen-AI**, **spark.cu**, **basalt**, **gufo**, **Infernix**, and **MiaAI-Lab**.
