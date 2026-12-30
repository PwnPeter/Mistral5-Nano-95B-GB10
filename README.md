<h1 align="center">Mistral 5 Nano 95B on NVIDIA DGX Spark GB10 (<code>SM 12.1a</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 · Mistral 5 Nano 95B · 100% Native · Vision">
</p>

<p align="center">
  <code>SM 12.1a</code> C++17/CUDA engine for <strong>Mistral 5 Nano 95B A7B</strong> on 1× <strong>NVIDIA DGX Spark GB10 (128 GiB)</strong> — <strong>100% native weights</strong>, <strong>Pixtral BF16 vision (0.54 s)</strong>, lossless <strong>MTP + 262K DFlash-2</strong> (<strong>239.8 tok/s</strong> 8-user, <strong>164.6 tok/s</strong> 4-user 100K, <strong>6,967 tok/s</strong> prompt, <strong>13 s</strong> boot).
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
> - **Hardware & fidelity:** 1× NVIDIA DGX Spark GB10 (`SM 12.1a`, 48 SMs, 128 GiB UMA, **273 GB/s**), CUDA 13.0 (0 raw PTX 9.1, 0 spills across 1,121 `ptxas` / 4,026 linked entries), **100% native weights** (MXFP4 experts + MXFP8/BF16 dense), **Pixtral BF16 vision (0.54 s)**, 4/4 logprobs (`0.00000` KL), and 4/4 exact 512-token parity (0 skipped tests).

---

## Benchmarks

### Live GB10 Measurements — MTP vs DFlash-2 Hybrid (2,000 MHz Cap · 100% Native + Vision)

| Task | MTP (Default) | DFlash-2 Hybrid | Notes |
| :--- | ---: | ---: | :--- |
| Prompt 51K (cold) | **6,967 tok/s** | 6,876 tok/s | 6,939 tok/s at 25.6K |
| Prompt 100K (1 user) | 6,556 tok/s | **6,620 tok/s** | +3.5% vs v1.1.2 |
| Prompt 100K (4 users) | 6,563 tok/s | **6,597 tok/s** | 4/4 needles PASS both |
| Decode Prose (1 user) | **66.0 tok/s** | 65.2 tok/s | +3.1% vs v1.1.2 |
| Decode Low-Effort (1 user) | **68.6 tok/s** | 68.3 tok/s | Server single-stream |
| Decode Code (1 user) | **103.2 tok/s** | 97.4 tok/s | Tree 97.4 / Linear 91.4 |
| Decode (4 users) | **159.7 tok/s** | 158.8 tok/s | 158.4 / 157.5 end-to-end |
| Decode (8 users) | 235.1 tok/s | **239.8 tok/s** | +5.0% vs v1.1.2 (235.7 end-to-end) |
| 100K Context (1 user) | **69.2 tok/s** | 67.7 tok/s | 100K needle PASS both |
| 100K Context (4 users) | 159.8 tok/s | **164.6 tok/s** | +3.3% vs v1.1.2 (4/4 needles) |
| Vision (Pixtral BF16) | **0.54 s** | 0.55 s | Active by default |
| Cold Boot | **13 s** | 20 s | Down from 24 s / 29 s |

<sub>*Same-node v1.2.0 qualification on 1× GB10 at 2,000 MHz cap. Exact 4/4 logprobs (0.00000 KL) and 4/4 exact 512-token parity across AR, MTP, DFlash-2 linear, and DFlash-2 tree.*</sub>

### When to Use MTP vs DFlash-2 Hybrid

- **Default (`MTP`):** Fastest for single-user prose (**66.0**), code (**103.2**), 1-user 100K (**69.2**), 51K prompt (**6,967**), and cold boot (**13 s**).
- **Hybrid (`--dflash2`, full 262K vocab):** Leads 8-user decode (**239.8 tok/s**, +5.0%), 4-user 100K (**164.6 tok/s**, +3.3%, 4/4 needles), and 100K prompt (**6,620 tok/s**, +3.5%). Switches to MTP on `[THINK]` and back on `[/THINK]` via buffered tap commits (0% switch tax, bit-exact parity).

### Same-GPU Community Stacks (1× NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Weights | Prompt | Decode (1 user) | Decode (8 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine v1.2.0 (2 GHz cap)** | **100% Native** | **6,967 tok/s** | **66.0 tok/s** | **239.8 tok/s** |
| [SmallTide v0.4.4 Strict](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) | 100% Native | 4,838 tok/s | 66.8 tok/s | 216.2 tok/s |
| [PlusTen-AI v1.1.7](https://github.com/PlusTen-AI/Mistral-5-Nano-TP1-2) | 100% Native | 5,756 tok/s | 64.6 tok/s | 205.2 tok/s |
| [Alzeo v1.75.0](https://github.com/hasso5703/alzeo/blob/v1.75.0/docs/mistral-5-nano-evidence.md) | 100% Native | — | 60.7 tok/s | — |
| [SparkChonk 0.8 Strict](https://github.com/Enntity/sparkchonk) | 100% Native | 4,527 tok/s | 60.4 tok/s | 206.9 tok/s |
| Stock Mistral vLLM | 100% Native | 2,457 tok/s | 29.5 tok/s | — |
| [Sparkles v3.23.0](https://github.com/devteapot/Sparkles/releases/tag/v3.23.0) | Quant NVFP4 | 8,866 tok/s | 113.5 tok/s | 318.5 tok/s |
| [Nosia v10.3.0](https://github.com/dilolabs/nosia-nano) | Quant INT4 | 7,648 tok/s | 93.9 tok/s | 218.5 tok/s |
| [spark.cu v12.0.1](https://github.com/andginja/spark.cu/releases/tag/v12.0.1) | Quant NVFP4 | 11,067 tok/s | 92.6 tok/s | 353.8 tok/s |
| [SparkChonk 0.8.3](https://github.com/Enntity/sparkchonk/releases/tag/v0.8.3) | Quant NVFP4 | 11,620 tok/s | 89.1 tok/s | 324.2 tok/s |

<sub>*Verified 2026-12-30 on 1× GB10 (273 GB/s) via [SparkModelBench](https://github.com/Enntity/sparkmodelbench) prose decode (PlusTen-AI v1.1.7 P4 / v1.2.13 repo; Alzeo 2 GHz cap; all others uncapped). At 2 GHz cap, this native engine leads every native stack on prompt (+21% to +54%), code (103.2), and 8-user decode (239.8 — beating INT4 Nosia). No verified 1× GB10 native benchmarks exist for SGLang, TensorRT-LLM, llama.cpp, or Strata.*</sub>

---

## Key Optimizations

- **Pipelined Native Verification & Ordered MoE:** Pairs 6- and 8-row L2-shared tiles, groups QKV launches, compacts MXFP4 routes via parallel scan, and merges 8-row sparse attention.
- **Fused Split-K DFlash-2 & 262K Q2 Screening:** Folds 15 projection reductions into conv/QKV consumers, reuses one scratch arena, and enables bounded-group 262K Q2 top-32 screening by default (**239.8** C8, **164.6** C4 100K).
- **Prepacked TMA Prefill (6,967 tok/s):** Cuts 88 MXFP8 quant passes/chunk, chains TMA projections, and writes BF16 taps inline with input packing.
- **Direct-I/O Cold Staging (13 s Boot):** Stages cold shards across up to 12 readers with aligned direct-I/O and buffered fallback (24 s → **13 s** MTP, 29 s → **20 s** DFlash-2).
- **Zero-Tax `[THINK]` Arbiter & Fidelity:** Switches seamlessly between DFlash-2 and MTP with deferred KV commits, Pixtral BF16 vision (**0.54 s**), 0 spills, and 4/4 exact 512-token parity ([`ARCHITECTURE.md`](ARCHITECTURE.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).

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

# Optional: lossless full-262K DFlash-2 + zero-tax [THINK] hybrid arbiter
./build/sparkles serve --arch m5 --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --dense-mode fp8 --dflash2 /path/to/NemoChonk-Nano-95B-A7B-DFlash2 --port 8080
```

Query via OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`), or run `make test-m5` for full parity and PTX/spill checks.

---

## License & Attribution

- **Upstream:** Built on [**devteapot/Sparkles**](https://github.com/devteapot/Sparkles) (`Copyright (c) 2026 Sparkles Contributors`, MIT License).
- **Weights (not included):** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and optional [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Attribution:** **MIT License** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — any reuse, fork, or redistribution must keep `LICENSE` and `NOTICE` crediting both **PwnPeter** and **Sparkles Contributors**.
