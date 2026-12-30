<h1 align="center">Mistral 5 Nano 95B on NVIDIA DGX Spark GB10 (<code>SM 12.1a</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 · Mistral 5 Nano 95B · 100% Native · Vision">
</p>

<p align="center">
  <code>SM 12.1a</code> C++17/CUDA engine for <strong>Mistral 5 Nano 95B A7B</strong> on 1× <strong>NVIDIA DGX Spark GB10 (128 GiB)</strong> — <strong>100% native target weights</strong>, <strong>Pixtral BF16 vision (0.54 s)</strong>, lossless <strong>MTP + unified 262K DFlash-2 (DMTP)</strong> (<strong>240.5 tok/s</strong> 8-user, <strong>164.1 tok/s</strong> 4-user, <strong>6,945 tok/s</strong> prompt, <strong>11.3 s</strong> load / <strong>13 s</strong> ready).
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#key-optimizations">Key Optimizations</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#license--attribution">License &amp; Attribution</a>
</p>

<p align="center">
  <img src="assets/kpi_cards.svg" alt="Mistral 5 Nano 95B on NVIDIA DGX Spark GB10 — Key Performance Highlights" width="100%">
</p>

<p align="center">
  <img src="assets/vs_stacks.svg" alt="Single-User Decode on 1x NVIDIA DGX Spark GB10 (273 GB/s UMA)" width="100%">
</p>

---

## Hardware & Clock Cap Disclosure

> **Measured below stock boost** under a quiet thermal cap:
> - **Clock cap:** **0–2,000 MHz** (`nvidia-smi -lgc 0,2000`) vs 3,003 MHz stock (**-33.4%**). Uncapped GB10 units score higher on prefill and compute-bound passes.
> - **Hardware & fidelity:** 1× NVIDIA DGX Spark GB10 (`SM 12.1a`, 48 SMs, 128 GiB UMA, **273 GB/s**), CUDA 13.0 (0 raw PTX 9.1, 0 spills across 4,005 linked SM 12.1a functions, 0 forbidden `FULL=true` kernels), **100% native target weights** (MXFP4 experts + MXFP8/BF16 dense; `--dense-mode bf16` keeps dense BF16 untouched; 70.9–72.4 GiB peak UMA, 49–51 GiB free), **Pixtral BF16 vision (0.54 s)**, 4/4 logprobs (`0.00000` KL), **6/6 real 0-draft AR (`--no-mtp`) exact 512-token parity**, and 0 skipped tests / 0 lazy captures.

---

## Benchmarks

### Live GB10 Measurements — MTP vs DFlash-2 Hybrid (2,000 MHz Cap · 100% Native + Vision)

| Task | MTP (Default) | DFlash-2 Hybrid | Notes |
| :--- | ---: | ---: | :--- |
| Prompt 51K (cold) | 6,934 tok/s | **6,945 tok/s** | 6,915 tok/s at 25.6K |
| Prompt 100K (1 user) | **6,668 tok/s** | 6,639 tok/s | 100K needle PASS both |
| Prompt 100K (4 users) | 6,653 tok/s | **6,660 tok/s** | 4/4 needles PASS both |
| Decode Prose (1 user) | 65.1 tok/s | **65.9 tok/s** | Server 2,048-tok prose |
| Decode `[THINK]` (1 user) | 67.2 tok/s | **67.3 tok/s** | 0% reasoning switch tax |
| Decode Code (1 user) | **75.6 tok/s** | 69.2 tok/s | Server low-effort |
| Decode Code CLI (1 user) | **103.9 tok/s** | 98.5 tok/s | Linear 98.5 / Tree 95.8 |
| Decode (4 users) | 162.5 tok/s | **164.1 tok/s** | 162.7 end-to-end (record) |
| Decode (8 users) | 238.3 tok/s | **240.5 tok/s** | 236.4 end-to-end (record) |
| 100K Context (1 user) | **69.3 tok/s** | 65.0 tok/s | 100K needle PASS both |
| 100K Context (4 users) | 157.7 tok/s | **158.5 tok/s** | 4/4 needles PASS both |
| Vision (Pixtral BF16) | **0.54 s** | **0.54 s** | Active by default |
| Cold Boot (Ready) | **13 s** | 18 s | 11.3 s / 16.5 s load |

<sub>*Same-node v1.3.0 qualification on 1× GB10 at 2,000 MHz cap. Exact 4/4 logprobs (0.00000 KL) and 6/6 real-AR (`--no-mtp`) exact 512-token parity across MTP, DFlash-2 linear, and DFlash-2 tree on both `[THINK]` chat and raw Python code.*</sub>

### Choosing MTP vs Unified DFlash-2 Hybrid (DMTP)

- **Default (`MTP`):** Fastest for single-user code (**75.6** server / **103.9** CLI), 1-user 100K (**69.3**), 1-user 100K prompt (**6,668**), and cold boot (**11.3 s** load / **13 s** ready).
- **Unified Hybrid (`--dflash2`, full 262K vocab + joint DMTP):** Leads single-user prose (**65.9**), `[THINK]` (**67.3**, 0% tax), 4-user decode (**164.1**), 8-user decode (**240.5**), 51K prompt (**6,945**), and 4-user 100K (**158.5**, 4/4 needles). Combines a body-only native MTP-1 seed shared into DFlash-2's single 262K Q2 sweep, a live counterfactual DMTP gate, sparse-100K protection, and any-slot solo speculation (`--drafter-mode auto|dmtp|dmtp-seed|dmtp-inject|dflash2|mtp`).

### Same-GPU Community Stacks (1× NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Weights | Prompt | Decode (1 user) | Decode (8 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine v1.3.0 (2 GHz cap)** | **100% Native** | **6,945 tok/s** | **65.9 tok/s** | **240.5 tok/s** |
| [SmallTide v0.4.4 Strict](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) | 100% Native | 4,838 tok/s | 66.8 tok/s | 216.2 tok/s |
| [PlusTen-AI v1.1.7](https://github.com/PlusTen-AI/Mistral-5-Nano-TP1-2) | 100% Native | 5,756 tok/s | 64.6 tok/s | 205.2 tok/s |
| [Alzeo v1.76.0](https://github.com/hasso5703/alzeo/blob/v1.76.0/docs/mistral-5-nano-evidence.md) | 100% Native | — | 60.7 tok/s | — |
| [SparkChonk 0.8 Strict](https://github.com/Enntity/sparkchonk) | 100% Native | 4,527 tok/s | 60.4 tok/s | 206.9 tok/s |
| Stock Mistral vLLM | 100% Native | 2,457 tok/s | 29.5 tok/s | — |
| [MiaAI-Lab NemoChonk](https://github.com/MiaAI-Lab/NemoChonk-Engine) | MXFP8 Dense | 4,272 tok/s | 73.3 tok/s | 223.9 tok/s |
| [Sparkles v3.23.0](https://github.com/devteapot/Sparkles/releases/tag/v3.23.0) | Quant NVFP4 | 8,866 tok/s | 113.5 tok/s | 318.5 tok/s |
| [Nosia v10.3.0](https://github.com/dilolabs/nosia-nano/releases/tag/v10.3.0) | Quant INT4 | 7,648 tok/s | 93.9 tok/s | 218.5 tok/s |
| [spark.cu v12.0.1](https://github.com/andginja/spark.cu/releases/tag/v12.0.1) | Quant NVFP4 | 11,067 tok/s | 92.6 tok/s | 353.8 tok/s |
| [SparkChonk 0.8.3](https://github.com/Enntity/sparkchonk/releases/tag/v0.8.3) | Quant NVFP4 | 11,620 tok/s | 89.1 tok/s | 324.2 tok/s |

<sub>*Verified 2026-12-30 on 1× GB10 (273 GB/s) via [SparkModelBench](https://github.com/Enntity/sparkmodelbench) prose decode (MiaAI-Lab prefill from repo 64K Track B; Alzeo 2 GHz cap; all others uncapped). At 2 GHz cap, this native engine leads every native stack on prompt (+21% to +54%), code (103.9), and 8-user decode (240.5 — beating uncapped MXFP8 MiaAI-Lab and INT4 Nosia). No verified 1× GB10 native benchmarks exist for SGLang, TensorRT-LLM, llama.cpp, or Strata.*</sub>

---

## Key Optimizations

- **Guarded Early MXFP8 Verification & Batched HMMA:** Issues guarded 256-bit MXFP8 weights before `ACQBULK` across 1- and 2-row warps without `FULL=true` specialization, expands `fc1`/`fc2` latent paths via batched HMMA, and adds sparse page lookahead + grouped V-prefetch.
- **Unified Joint DMTP & Counterfactual Gate:** Shares a body-only native MTP-1 graph directly into DFlash-2's full-262K Q2 sweep (zero extra vocab scan), tracks counterfactual root gain with live ms-cost gating, and guards 100K sparse decode.
- **Any-Slot Solo Speculation & Concurrency (240.5 C8 / 164.1 C4):** Lets surviving requests on any batch slot keep speculating instead of falling back to plain AR, paired with calibrated multi-user MTP priors and pre-warmed verify widths 2–8 (0 lazy captures).
- **Prepacked TMA Prefill (6,945 tok/s) & 11.3 s Direct-I/O Load:** Chains prepacked TMA projections with `NO_TAPS` graphed variants, inline BF16 tap readout, and 12-reader aligned direct-I/O staging (ready in **13 s** MTP / **18 s** DFlash-2).
- **Zero-Tax `[THINK]` Arbiter & Strict Fidelity:** Switches seamlessly between DFlash-2 and MTP with deferred KV commits, Pixtral BF16 vision (**0.54 s**), 0 spills across 4,005 SM 12.1a functions, and 6/6 real-AR exact 512-token parity ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).

---

## Quick Start

Requires 1× DGX Spark GB10 (`sm_121a`, 128 GiB), CUDA 13.0+, `g++` (C++17), `gcc` (C11), and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) weights (plus optional [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) drafter — neither included).

```bash
# Build SM 12.1a engine & server (0 PTX 9.1, 0 spills)
make -j$(nproc) CUDA_HOME=/usr/local/cuda-13.0 \
  ENABLE_QWEN4=0 ENABLE_INKLING2=0 ENABLE_GLIMMER=0 ENABLE_M5=1 all

# Serve 100% native weights + Pixtral BF16 vision (default MTP)
./build/sparkles serve --arch m5 --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --dense-mode fp8 --port 8080

# Optional: lossless full-262K DFlash-2 + unified joint DMTP & [THINK] hybrid arbiter
./build/sparkles serve --arch m5 --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --dense-mode fp8 --dflash2 /path/to/NemoChonk-Nano-95B-A7B-DFlash2 --port 8080
```

Query via OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`), or run `make test-m5` for full parity and PTX/spill checks.

---

## License & Attribution

- **Upstream:** Built on [**devteapot/Sparkles**](https://github.com/devteapot/Sparkles) (`Copyright (c) 2026 Sparkles Contributors`, MIT License).
- **Weights (not included):** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and optional [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Attribution:** **MIT License** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — any reuse, fork, or redistribution must keep `LICENSE` and `NOTICE` crediting both **PwnPeter** and **Sparkles Contributors**.
