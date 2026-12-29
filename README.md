<h1 align="center">Mistral 5 Nano 95B on NVIDIA DGX Spark GB10 (<code>SM 12.1a</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 · Mistral 5 Nano 95B · 100% Native · Vision">
</p>

<p align="center">
  <code>SM 12.1a</code>-optimized C++17/CUDA inference engine for <strong>Mistral 5 Nano 95B A7B</strong> on a single <strong>NVIDIA DGX Spark GB10 (128 GiB UMA)</strong> — keeping <strong>100% native target weights</strong>, <strong>Pixtral BF16 vision active (0.54 s)</strong>, and lossless <strong>MTP + 262K DFlash-2</strong> (4/4 exact 512-token parity, 0% reasoning switch tax, <strong>74.1 tok/s</strong> single-user decode, <strong>7,009 tok/s</strong> prompt speed).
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

> **Every benchmark below was measured well below stock GPU boost frequency** under a quiet thermal cap:
> - **GPU clock cap:** **0–2,000 MHz** (`nvidia-smi -lgc 0,2000`) vs 3,003 MHz stock boost (**-33.4%**). Uncapped GB10 systems will score even higher across prefill and compute-bound passes.
> - **Hardware & fidelity:** 1× NVIDIA DGX Spark GB10 (`SM 12.1a`, 48 SMs, 128 GiB LPDDR5X UMA, **273 GB/s**), CUDA 13.0 (0 PTX 9.1, zero local-memory spills across 1,053 `ptxas` / 3,865 linked kernels), **100% native target weights** (MXFP4 experts + MXFP8/BF16 dense), **Pixtral BF16 vision active (0.54 s)**, 4/4 exact logprobs (`0.00000`), and 4/4 exact 512-token parity across AR, MTP, and DFlash-2.

---

## Benchmarks

### Live GB10 Measurements — MTP vs DFlash-2 Hybrid (2,000 MHz Cap · 100% Native + Vision)

| Task | MTP (Default) | DFlash-2 Hybrid | Winner / Notes |
| :--- | ---: | ---: | :--- |
| Prompt 51K | **7,009 tok/s** | — | MTP (6,975 tok/s at 25K) |
| Prompt 100K (1 user) | **6,734 tok/s** | 6,660 tok/s | MTP (zero tap capture) |
| Prompt 100K (4 users) | **6,698 tok/s** | 6,651 tok/s | MTP (4/4 needles both) |
| Decode (1 user, server) | — | **74.1 tok/s** | DFlash-2 (74.9 peak · 62.5 prose) |
| Decode Code (1 user) | **104.5 tok/s** | 98.8 tok/s | MTP (+5.8% · Tree 98.8 / Lin 91.8) |
| 100K Context (1 user) | 69.2 tok/s | **69.3 tok/s** | Tie (100K needle PASS both) |
| Decode (4 users, short) | 162.1 tok/s | **162.8 tok/s** | Tie (163.0 peak) |
| 100K Context (4 users) | **162.6 tok/s** | 157.6 tok/s | MTP (+3.2% · 4/4 needles) |
| Decode (8 users) | **236.7 tok/s** | — | MTP (232.1 tok/s end-to-end) |
| Reasoning `[THINK]` | 67.7 tok/s | **67.8 tok/s** | Hybrid (0.0% switch tax) |
| Vision (Pixtral BF16) | **0.54 s** | **0.54 s** | Active by default in both modes |
| Cold Boot | **24 s** | 29 s | MTP (no extra drafter file) |

<sub>*6.5K prompt: 6,560 tok/s. All 100K 1-user and 4-user needle checks PASS in both modes. Exact 4/4 `0.00000` logprobs and 4/4 exact 512-token parity across AR, MTP, DFlash-2 linear, and DFlash-2 tree (0 tests skipped).*</sub>

### When to Use MTP vs DFlash-2 Hybrid (In-Flight Dynamic Switching)

Both speculative modes are included, lossless, and produce **bit-exact identical tokens**:

- **Default (`MTP`, no extra weights):** Fastest choice for **multi-user serving (`100K` 4-user `162.6`, 8-user `236.7`)**, **predictable code (`104.5` vs `98.8`)**, **long prompt prefill**, and **cold boot (`24 s`)** because Mistral 5 Nano's built-in MTP head adds near-zero per-stream compute overhead.
- **Hybrid (`--dflash2`, full 262K Tekken vocab):** Leads **single-user mixed/prose serving (`74.1` / `74.9` peak)** and short 4-user decode (`162.8`). Rather than running both drafters on the same token, `--dflash2` runs a **zero-tax dynamic arbiter inside a single generation**: it uses DFlash-2 on standard output, switches instantaneously to native MTP upon entering `[THINK]`, and switches right back to DFlash-2 on `[/THINK]`. Buffered tap rows (`pending_taps`) eliminate the `44.2 MB/cycle` KV re-commit tax (**0.0% switching overhead**), while keeping **4/4 exact 512-token parity** with autoregressive decoding.
- **Next optimization track:** Extending this zero-tax in-flight arbiter beyond `[THINK]` to switch automatically based on **active concurrency (`C >= 4`)** and **live code/acceptance regime**, alongside `dmtp` (MTP token-0 + DFlash-2 block) chaining and sub-3 ms DFlash-2 drafting.

### Same-GPU Community Stacks (1× NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Weights | Prompt | Decode (1 user) | Decode (8 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine (2 GHz cap)** | **100% Native** | **7,009 tok/s** | **74.1 tok/s** | **236.7 tok/s** |
| [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) | 100% Native | 4,838 tok/s | 66.8 tok/s | 216.2 tok/s |
| [PlusTen-AI v1.1.7](https://github.com/PlusTen-AI/Mistral-5-Nano-TP1-2) | 100% Native | 5,756 tok/s | 65.6 tok/s | 205.2 tok/s |
| [Alzeo v1.73.12](https://github.com/hasso5703/alzeo/blob/v1.70.0/docs/mistral-5-nano-evidence.md) | 100% Native | — | 60.7 tok/s | — |
| [SparkChonk 0.8 Strict](https://github.com/Enntity/sparkchonk) | 100% Native | 4,527 tok/s | 60.4 tok/s | 206.9 tok/s |
| Stock Mistral vLLM | 100% Native | 2,457 tok/s | 29.5 tok/s | — |
| [spark.cu v11.0.3](https://github.com/andginja/spark.cu) | Quant NVFP4 | 11,134 tok/s | 121.8 tok/s | 350.5 tok/s |
| [SparkChonk 0.8.3](https://github.com/Enntity/sparkchonk) | Quant NVFP4 | 11,646 tok/s | 114.4 tok/s | 330.9 tok/s |
| [Sparkles v3.23.0](https://github.com/devteapot/Sparkles/releases/tag/v3.23.0) | Quant NVFP4 | 8,866 tok/s | 113.5 tok/s | 318.5 tok/s |
| [Nosia v10.3.0](https://github.com/dilolabs/nosia-nano) | Quant INT4 | 7,648 tok/s | 93.9 tok/s | 218.5 tok/s |

<sub>*Verified 2026-12-29 on 1× NVIDIA DGX Spark GB10 (273 GB/s UMA). Even at 2,000 MHz cap, this 100%-native engine leads every external native GB10 engine on prompt (+22% to +55%), 1-user decode (74.1 / 104.5 code), and 8-user decode (236.7 — beating even quantized INT4 Nosia at 218.5). `SGLang`, `TensorRT-LLM`, `llama.cpp`, and `Strata` have no verified public 1× GB10 native benchmarks.*</sub>

---

## Key Optimizations

- **Paired 6-Row MTP Verification Tiles:** Pairs adjacent `NT=3` CTAs onto L2-shared weight tiles with a single paired MoE router GEMV, cutting depth-5 verification to one MXFP8 weight pass (**74.1 tok/s** C1, **69.3 tok/s** at 100K, zero spills).
- **Zero-Redundant-Quant MXFP8 Prefill (7,009 tok/s):** Eliminates 88 standalone activation quantization passes per chunk with fused `tap_pack` across all 5 tap layers.
- **Full-262K DFlash-2 Proposer (3.84 ms/proposal):** Retains full Tekken v15 262,144-token coverage (critical for code) accelerated by 4-way Split-K NVFP4 `w.down` and 2-pass `WarpMergeSort` shortlisting.
- **Zero-Tax `[THINK]` Hybrid Arbiter:** Switches instantly to native MTP inside `[THINK]` and back to DFlash-2 on `[/THINK]`, buffering tap rows to eliminate the 44.2 MB/cycle KV commit tax (0% overhead).
- **Fused 8-Row Dense `Linear8` MQA & Exact Batching:** Packs 4 causal pairs into a single split-K pass (1.67× faster, 0-ULP exact) and scales cleanly to **162.8 tok/s** (4 users) and **236.7 tok/s** (8 users) with 4/4 exact 512-token parity ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).

---

## Quick Start

Requires NVIDIA DGX Spark GB10 (`sm_121a`, 128 GiB UMA), CUDA 13.0+, `g++` (C++17), `gcc` (C11), and official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) safetensors (plus optional [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) drafter weights — neither included).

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

Query via OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`) endpoints, or run `make test-m5` to verify full parity and PTX/spill checks.

---

## License & Attribution

- **Engine Upstream:** Built upon [**devteapot/Sparkles**](https://github.com/devteapot/Sparkles) (`Copyright (c) 2026 Sparkles Contributors`, MIT License).
- **Model & Drafter Weights (not included):** Official weights from [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview); optional DFlash-2 drafter from [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Mandatory Attribution:** **MIT License** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — **attribution required**: anyone using, modifying, or redistributing this work must retain `LICENSE` and `NOTICE` crediting both **PwnPeter** and **Sparkles Contributors**.
