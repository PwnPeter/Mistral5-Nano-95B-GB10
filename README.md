<h1 align="center">Mistral 5 Nano 95B on NVIDIA DGX Spark GB10 (<code>SM 12.1a</code>) — 100% Native</h1>

<p align="center">
  <img src="assets/brand_badges.svg" alt="NVIDIA DGX Spark GB10 · Mistral 5 Nano 95B · 100% Native · Vision">
</p>

<p align="center">
  <code>SM 12.1a</code> C++17/CUDA engine for <strong>Mistral 5 Nano 95B A7B</strong> on 1× <strong>NVIDIA DGX Spark GB10 (128 GiB)</strong> — <strong>100% native weights</strong> (Official <code>MXFP8</code> dense &amp; Strict lossless <code>BF16</code> via 12-bit <code>pico12 v2</code>), <strong>Zero-Latency Hybrid <code>MTP ↔ DFlash-2 / CopySuffix &amp; 0-ULP JSON Spec</code> Arbiter</strong> (<strong>0% switching tax</strong>, <strong>12/12 <code>EXACT_512</code></strong> bit-exact vs AR), <strong>Pixtral BF16 vision (0.56 s / 0.57 s)</strong>, Docker &amp; Podman ready — <strong>7,143 / 6,788 tok/s</strong> cold prompt (<strong>0.10 s</strong> Turn-2 100K replay, <strong>-49%</strong> concurrent short TTFT), <strong>66.5 prose / 95.5 JSON (2.45×) / 203.1 edit</strong> 1-user, <strong>251.4 tok/s</strong> 8-user (<strong>217.4 tok/s</strong> Strict BF16), at <strong>2.0 GHz cap</strong>.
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

When `--dflash2` is loaded alongside Mistral 5's native `MTP` head, the built-in arbiter switches drafters automatically with **0% switching tax**, **deferred batched MTP KV priming**, and **100% lossless bit-exact output (`12/12 EXACT_512` parity vs 0-draft AR across FP8 and BF16)**:

| Workload Phase | Active Drafter | Switching Mechanism | Why It Wins |
| :--- | :--- | :--- | :--- |
| Reasoning (`[THINK]`) & Prose | **Native 64K `MTP`** | Instant switch on token `34` (`[THINK]`) + deferred batched MTP KV priming | Eliminates mid-cycle sync stalls (**66.5 srv / 80.9 CLI tok/s** FP8, **54.6 / 57.1** BF16) |
| Structured JSON Schema (`C1` / `C4`) | **Multi-Slot `0-ULP` JSON Spec Decode** | Verify-then-validate with exact masked fallback on grammar boundaries | **95.5 solo (2.45×) / 218.0 C4** FP8 · **79.3 solo (2.88×) / 195.5 C4** BF16 (bit-exact solo vs AR) |
| Code & Free Generation (`C1`) | **Unified 262K `DFlash-2` (`Tree8`/`Linear8`)** | Instant switch on token `35` (`[/THINK]`) + SE-gated probe & `dfl_conf32` | Up to **70.1 srv / 108.9 CLI tok/s** (FP8) and **60.3 srv / 89.8 CLI tok/s** (BF16) |
| Edits, Renames & Numbered Listings | **CPU `Rename-Aware CopySuffix` + `PromptViews`** | Per-slot identifier rename learner + line-stripped/JSON-escaped copy views | **113.7 rename / 135.6 verbatim / 203.1 numbered** FP8 · **135.8 / 179.7 / 171.9** BF16 |
| Multi-User (`C4` / `C8`) & Mixed `B=4` | **Batched `MTP` + Partial `copy_shared` + JSON Spec** | Per-slot isolated `1..3`-tok suffix prefix + `BatchYield` depth controller | **166.6 C4 / 251.4 C8 / 216.9 mixed** FP8 · **143.7 C4 / 217.4 C8 / 180.1 mixed** BF16 |
| 100K Sparse Context & Turn-2 Replay | **Sparse-Aware `MTP ↔ DFlash-2` + Pre-`[THINK]` Cache** | Sparse-linear DFlash-2 (`24→12` scans) + budget-capped & pre-`[THINK]` snapshots | **77.7 C1 / 166.2 C4 (4/4)** FP8 · **59.4 / 147.5 (4/4)** BF16 · **0.10 s / 0.07 s** Turn-2 TTFT |

---

## Hardware, Clock Cap & Precision Disclosure

> **Measured below stock boost** under a quiet thermal cap with transparent dual-precision modes:
> - **Clock cap:** **1,989 MHz** actual cap (`0–2,000 MHz` via `nvidia-smi -lgc 0,2000`) vs 3,003 MHz stock (**-33.4%**). Uncapped GB10 units score higher on prefill and compute-bound passes.
> - **Official Mistral Config (`--dense-mode fp8`, default):** `MXFP8` dense projections matching Mistral's official HuggingFace `params.json` + native `MXFP4` experts + lossless `pico12 v2` packing on remaining native `BF16` projections (`56/56` in `40.9 ms`, saving `63 MiB/step`). Zero destructive NVFP4/INT4 quantization.
> - **Strict BF16 Mode (`--dense-mode bf16`):** Unquantized `BF16` dense projections packed losslessly with `pico12 v2` (`211/224` matrices in `289.1 ms`, **0-bit-loss** verified on GPU, saving **1,442 MiB/step** DRAM bandwidth) + native `MXFP4` experts.
> - **Hardware & fidelity:** 1× NVIDIA DGX Spark GB10 (`SM 12.1a`, 48 SMs, 128 GiB UMA, **273 GB/s**), CUDA 13.0 (**0 raw PTX 9.1**, **0 spills across 1,028 linked `sm_121a` functions per binary**, **12/12 PDL kernel families live SASS validated with coherent `ld.global.ca`**), **Pixtral BF16 vision active by default**, **12/12 real 0-draft AR (`--no-mtp --no-suffix`) `EXACT_512` parity** (`6/6` FP8 + `6/6` BF16), `0` lazy graph captures, and 100% host + GPU tests passing (`0` skipped).

---

## Benchmarks

### Same-Clock Head-to-Head vs SmallTide v0.4.4 (1,989 MHz)

Live measured on the exact same `1× GB10` node (`1,989 MHz` cap), identical deterministic prompts (zero random nonces), and identical weights against [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (MIT, commit `75dfced`). Every number below comes from the single released `v1.9.0` build.

#### Official Mistral Config — FP8 Dense + MXFP4 Experts (`--dense-mode fp8`)

| Task | This Engine (FP8) | SmallTide v0.4.4 (FP8) | Delta |
| :--- | ---: | ---: | ---: |
| Prompt 25K / 51K (cold) | **7,143 / 7,025 tok/s** | 3,302 tok/s | **2.16×** |
| Prompt 100K (cold) | **6,788 tok/s** | 3,171 tok/s | **2.14×** |
| Turn-2 100K Replay TTFT (`thinking=false`) | **0.10 s** (14.01 s cold) | — | **137.9×** |
| Concurrent Mixed Prefill Short TTFT | **1.12 s** (2.21 s prior) | — | **-49.2%** |
| Decode Prose (1 user) | **66.5 tok/s** | 63.1 tok/s | **+5.4%** |
| Decode JSON Schema (`C1` / `C4` / Mixed) | **95.5 / 218.0 / 216.9 tok/s** | — | **2.45× vs AR** |
| Decode Code (1 user) | **70.1 / 108.9 tok/s** | 65.1–69.0 tok/s | **+7.7% / 1.58×** |
| Edit (`Rename` / `Verbatim` / `PromptViews`) | **113.7 / 135.6 / 203.1 tok/s** | — | **2.32×–4.15× AR** |
| Decode (4 users) | **166.6 tok/s** | 145.3 tok/s | **+14.7%** |
| Decode (8 users) | **251.4 tok/s** | 213.1 tok/s | **+18.0%** |
| 100K Context (1 user) | **77.7 tok/s (PASS)** | 68.8 tok/s (PASS) | **+12.9%** |
| 100K Context (4 users) | **166.2 tok/s (4/4)** | 135.6 tok/s (2/4) | **+22.6% · 4/4** |
| Vision (Pixtral BF16) | **0.56 s** | 1.27 s | **2.28× faster** |
| Exact 512-Token Parity | **6/6 PASS** | 1/2 (fast-math) | **Bit-exact** |

<sub>*Measured 2027-01-02 at 1,989 MHz (`59.11 GiB` GPU, `50.4 GiB` page-kind sorted VMM across `229` slabs, `15.6%–28.9%` LPDDR5X spread, `21.9 s` load / `22.8 s` ready): `66.5` deterministic prose (`80.9` CLI MTP / `80.3` DF2 Auto), `95.5` solo JSON Schema (`2.45×` AR, `0-ULP` bit-exact SHA vs AR) / `218.0` C4 JSON / `216.9` mixed B=4, `70.1` server / `108.9` CLI code, `113.7` rename / `135.6` verbatim / `203.1` numbered `PromptViews`, `14.01 s → 0.10 s` (`137.9×`) Turn-2 `100.6K` replay, `1.12 s` concurrent short TTFT (`-49.2%` vs v1.8.0), `166.6` 4-user (`172.1` sum), `251.4` 8-user (`263.1` sum), `8/8` live Docker smoke (`health`, `math`, `tools`, `vision 0.56 s`, `tools+rf`, declared `[TOOL_CALLS]` guard, `reasoning_replay_turns -242 tok`, whole-float tool replay), `77.7` PASS 100K 1-user, `166.2` (`4/4` needles PASS, `6,796` PP agg) 100K 4-user.*</sub>

#### Strict BF16 — Lossless 12-Bit `pico12 v2` BF16 Dense + MXFP4 Experts (`--dense-mode bf16`)

| Task | This Engine (BF16) | SmallTide v0.4.4 (BF16) | Delta |
| :--- | ---: | ---: | ---: |
| Prompt 25K / 51K (cold) | **5,664 / 5,601 tok/s** | 2,958 tok/s | **1.91×** |
| Prompt 100K (cold) | **5,449 tok/s** | 2,848 tok/s | **1.91×** |
| Turn-2 100K Replay TTFT (`thinking=false`) | **0.07 s** (17.39 s cold) | — | **255.8×** |
| Concurrent Mixed Prefill Short TTFT | **1.43 s** (2.80 s prior) | — | **-48.8%** |
| Decode Prose (1 user) | **54.6 tok/s** | 51.9 tok/s | **+5.2%** |
| Decode JSON Schema (`C1` / `C4` / Mixed) | **79.3 / 195.5 / 180.1 tok/s** | — | **2.88× vs AR** |
| Decode Code (1 user) | **60.3 / 89.8 tok/s** | 52.7 tok/s | **+14.4% / 1.70×** |
| Edit (`Rename` / `Verbatim` / `PromptViews`) | **135.8 / 179.7 / 171.9 tok/s** | — | **3.67×–4.85× AR** |
| Decode (4 users) | **143.7 tok/s** | 129.8 tok/s | **+10.7%** |
| Decode (8 users) | **217.4 tok/s** | 180.2 tok/s | **+20.6%** |
| 100K Context (1 user) | **59.4 tok/s (PASS)** | 55.3 tok/s (FAIL) | **+7.4% · PASS** |
| 100K Context (4 users) | **147.5 tok/s (4/4)** | 113.8 tok/s (3/4) | **+29.6% · 4/4** |
| Vision (Pixtral BF16) | **0.57 s** | 1.36 s | **2.37× faster** |
| Exact 512-Token Parity | **6/6 PASS** | 0/2 (fast-math) | **Bit-exact** |

<sub>*Measured 2027-01-02 at 1,989 MHz (`66.78 GiB` GPU, `52.7 GiB` page-kind sorted VMM across `258` slabs, `15.2%–27.7%` LPDDR5X spread, `211/224` BF16 matrices packed in `289.1 ms` saving `1,442 MiB/step` with 0-bit loss, `22.6 s` load / `23.4 s` ready): `5,664` 25K / `5,449` 100K prompt, `54.6` prose (`57.1` CLI MTP), `79.3` solo JSON Schema (`2.88×` AR, `0-ULP` bit-exact SHA vs AR) / `195.5` C4 JSON (`202.1` dec) / `180.1` mixed B=4, `60.3` server / `89.8` CLI code, `135.8` rename (`+1.9%` vs v1.8.0) / `179.7` verbatim (`+7.6%`) / `171.9` `PromptViews`, `41.6` sampled `top_p=0.95` (`+3.0%`), `17.39 s → 0.07 s` (`255.8×`) Turn-2 `100.6K` replay, `1.43 s` concurrent short TTFT (`-48.8%` vs v1.8.0), `143.7` 4-user (`150.9` sum), `217.4` 8-user (`224.7` sum), `8/8` smoke PASS (`vision 0.57 s`, `-242` tok replay pruning), `59.4` PASS 100K 1-user, `147.5` (`4/4` needles PASS, `152.6` sum) 100K 4-user.*</sub>

### Same-GPU Community Stacks (1× NVIDIA DGX Spark GB10 · 273 GB/s)

| Stack | Precision & Clock | Prompt | Decode (1 user) | Decode (8 users) |
| :--- | :--- | ---: | ---: | ---: |
| **This Engine v1.9.0 (FP8)** | **Official FP8 · 2.0 GHz** | **7,143 tok/s** | **66.5 tok/s** | **251.4 tok/s** |
| **This Engine v1.9.0 (BF16)** | **Strict BF16 · 2.0 GHz** | **5,664 tok/s** | **54.6 tok/s** | **217.4 tok/s** |
| [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (FP8) | Official FP8 · 2.0 GHz | 3,302 tok/s | 63.1 tok/s | 213.1 tok/s |
| [SmallTide v0.4.4](https://github.com/raspy135/SmallTide/releases/tag/v0.4.4) (BF16) | Strict BF16 · 2.0 GHz | 2,958 tok/s | 51.9 tok/s | 180.2 tok/s |
| [Alzeo v1.79.0](https://github.com/hasso5703/alzeo/blob/v1.79.0/docs/mistral-5-nano-evidence.md) | Native · 2.0 GHz | — | 60.7 tok/s | — |
| [SmallTide v0.4.5](https://github.com/raspy135/SmallTide/releases/tag/v0.4.5) (FP8) | Official FP8 · 3.0 GHz | 8,058 tok/s | 68.3 tok/s | 236.5 tok/s |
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

<sub>*Verified 2027-01-02 on 1× GB10 (273 GB/s). Rows tagged `2.0 GHz` were live-measured under the exact same 1,989 MHz cap (Alzeo from its published 2 GHz evidence); rows tagged `3.0 GHz` are published stock-clock community results via [SparkModelBench](https://github.com/Enntity/sparkmodelbench) and official release notes (including SmallTide v0.4.5 Protocol 6, 2027-01-02). Even at 2.0 GHz cap, this engine leads every uncapped 3.0 GHz native stack on 8-user decode in both Official FP8 (**251.4** vs SmallTide v0.4.4 `250.4` / v0.4.5 `236.5`, MiaAI-Lab `223.9`, INT4 Nosia `218.5`) and Strict BF16 (**217.4** vs SmallTide `216.2`). No verified 1× GB10 native benchmarks exist for llama.cpp, SGLang, TensorRT-LLM, or Strata.*</sub>

---

## Key Optimizations

- **Coherent `ld.global.ca` PDL Hardening & Live SASS Gate:** Eliminates non-coherent read-only cache (`ld.global.nc` / `LDG.CONSTANT`) hazards across all 12 SM 12.1a Programmatic Dependent Launch consumer families (`49` kernel variants verified directly in live `cuobjdump --dump-sass`, **0 spills across 1,028 linked `sm_121a` functions per binary**, **0 raw PTX 9.1**).
- **Multi-Slot `0-ULP` JSON/Grammar Speculative Decoding:** Runs speculative verification (`Tree8`, `Linear6/8`, and mixed `B=2..8` batches) directly under strict JSON Schema constraints (`SPARKLES_JSON_SPEC=1`, default ON) — boosting constrained JSON to **95.5 solo (2.45×) / 218.0 C4** (FP8) and **79.3 solo (2.88×) / 195.5 C4** (Strict BF16) with bit-exact solo parity against 0-draft AR.
- **Completion-Aligned Prefill Scheduling & `18,432`-Token Quantum:** Yields mixed prefill waves on request completion boundaries and flushes post-snapshot tails cleanly, cutting concurrent short-prompt TTFT by **-49.2% FP8** (`2.21 s → 1.12 s`) and **-48.8% BF16** (`2.80 s → 1.43 s`).
- **GB10 `2 MiB` LPDDR5X Physical Page-Kind Sorted VMM Allocator:** Probes `2 MiB` physical chunks at startup (`14.8%–28.9%` GB10 LPDDR5X spread, fail-closed `< 4%`) and maps large weight slabs (`50.4 GiB` FP8 / `52.7 GiB` BF16) onto homogeneous physical page buckets with `0 MiB` steady-state overhead.
- **Zero-Stall Deferred Batched MTP KV Priming & Stage-1 MSE Block-64 AffQ4 Screening:** Batches MTP KV priming inside DFlash-2 and CopySuffix verification (`SPARKLES_M5_MTP_DEFER_PRIME=1`, default ON) and cuts AffQ4 screening quantization MSE by `-10.5%` (`0 B` extra VRAM, sound Higham FP16-FMA bounds, `+3.0%` BF16 `top_p=0.95` sampled speed), paired with whole-float tool-replay canonicalization and `pico12` `NR=4` restoration up to `T <= 32` ([`ARCHITECTURE.md`](ARCHITECTURE.md)).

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

Omit `--dflash2` to run standalone native MTP. Query via OpenAI (`/v1/chat/completions`, `/v1/responses`) or Anthropic (`/v1/messages`), or run `make test-m5` for full host + GPU parity and PTX/PDL/spill checks.

---

## License & Attribution

- **Upstream Engine:** Built on [**devteapot/Sparkles**](https://github.com/devteapot/Sparkles) (`Copyright (c) 2026 Sparkles Contributors`, MIT License).
- **Selected Kernel, Speculative & Serving Techniques:** Incorporates MIT-licensed techniques from [**raspy135/SmallTide**](https://github.com/raspy135/SmallTide) (`Copyright (c) 2026 Ryan Kojima`), [**andginja/spark.cu**](https://github.com/andginja/spark.cu), [**jesdga95/basalt**](https://github.com/jesdga95/basalt), and [**gufo-org/gufo**](https://github.com/gufo-org/gufo), plus Apache-2.0 techniques from [**PlusTen-AI/Mistral-5-Nano-TP1-2**](https://github.com/PlusTen-AI/Mistral-5-Nano-TP1-2), [**eugene-kamenev/Infernix-dgx-spark-gb10**](https://github.com/eugene-kamenev/Infernix-dgx-spark-gb10), and [**MiaAI-Lab/NemoChonk-Engine**](https://github.com/MiaAI-Lab/NemoChonk-Engine) — see [`NOTICE`](NOTICE) for exact file attribution and preserved license notices.
- **Weights (not included):** [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and optional [`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2).
- **License & Attribution:** **MIT License** ([`LICENSE`](LICENSE) · [`NOTICE`](NOTICE)) — any reuse, fork, or redistribution must keep `LICENSE` and `NOTICE` crediting **PwnPeter** (`Copyright (c) 2026-2027 PwnPeter`), **Sparkles Contributors**, **SmallTide**, **PlusTen-AI**, **spark.cu**, **basalt**, **gufo**, **Infernix**, and **MiaAI-Lab**.
