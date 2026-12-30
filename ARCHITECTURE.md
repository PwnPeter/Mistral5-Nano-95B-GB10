# Mistral 5 Nano 95B (`SM 12.1a` / GB10) — Engine Architecture

This document summarizes the `sm_121a`-specific native-weight architecture and speculative decoding optimizations implemented for `mistralai/NemoChonk-Nano-95B-A7B-Preview` on a single NVIDIA DGX Spark GB10 (`48 SMs`, `128 GiB` unified LPDDR5X, `273 GB/s`). For the complete upstream Sparkles serving shell, CLI, VMM KV slab, and multi-model file maps, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## 1. 100% Native Target Weight Pipeline, Prefill & Fast Cold Boot

- **Native checkpoint fidelity:** Keeps official `MXFP4` routed experts, native block-32 `MXFP8` dense projections (`--dense-mode fp8`, converting unscaled dense BF16 GDP and output weights on load), and `BF16` attention/norms/vision intact (with `--dense-mode bf16` preserved to keep dense BF16 untouched). Zero lossy NVFP4/INT4/EXL3 conversion is applied to target weights (`72` sublayers in `44` merged blocks: `32` GDP mixers, `8` sparse attention mixers, `4` dense MLPs, `28` routed MoE blocks).
- **Prepacked TMA Prefill & `NO_TAPS` Graphed Variants (`src/models/m5/m5_engine.cu`, `kernels_prefill.cu`):** Eliminates 88 standalone MXFP8 activation quantization passes per prefill chunk (`28` `fc1_latent_proj`, `28` `fc2_latent_proj`, `32` `gdp_out_proj`), chains prepacked TMA projections under Programmatic Dependent Launch (`SPARKLES_M5_PDL=1`, default ON), writes eligible single-item `next_post` BF16 readout taps inline while packing MXFP8 (`SPARKLES_M5_FUSED_DF2_TAPS=1`, default ON), and selects lean `NO_TAPS` graphed prefill segments when DFlash-2 tap capture is inactive.
- **Direct-I/O Cold Shard Staging (`src/models/m5/m5_safetensors.h`, `m5_loader.cu`):** Uses a bounded queue of up to `12` parallel readers and `16` aligned `16 MiB` staging slots (`SPARKLES_M5_DIRECT_IO=1`, default ON) with inode/size verification and automatic buffered fallback for warm pages or unaligned tails, reaching `11.3 s` model load (`13 s` server ready) for MTP and `16.5 s` load (`18 s` server ready) for DFlash-2.
- **Pixtral BF16 Vision (`src/models/m5/m5_vision.cu`):** Full 30-layer Pixtral vision encoder stays active by default (`0.54 s` per real image on GB10 in both MTP and DFlash-2 modes).

## 2. Guarded Early MXFP8 Verification, Batched HMMA & Attention Lookahead

At `B = 1`, speculative verification widths pair adjacent CTAs onto L2-shared weight tiles so `T = 6` and `T = 8` complete in a single MXFP8 weight traversal (all verify widths `2..8` pre-warmed at startup with `0` lazy captures):

- **Guarded Early 256-Bit MXFP8 Issue (`kernels_core.cu`):** Issues bounds-guarded 256-bit MXFP8 weight loads before `ACQBULK` for both `ROWS_PER_W = 2` (`WIDTH ∈ {4, 6, 8}`) and `ROWS_PER_W = 1` (`WIDTH >= 3`: `gdp_out`, `fc1_latent`, `fc2_latent`), delaying `W_scale` loads to hold `<= 64` registers and `0` spills without forbidden `FULL=true` template specializations.
- **Batched HMMA Latent Expansion (`kernels_core.cu`):** Expands `fc1_latent` (`48` CTAs) and `fc2_latent` (`k128` 256-bit) through batched HMMA MXFP8 paths, alongside grouped QKV launches (`SPARKLES_M5_GROUP_QKV=1`, default ON) and paired indexer `wk`/`w` projections.
- **CUB-Ordered MXFP4 Expert Routes (`kernels_moe.cu`, `m5_route_layout.h`):** Launches one paired causal MoE router GEMV (`grid.y = 2`) and compacts ordered expert routes via a CUB block scan (`SPARKLES_M5_CUB_ROUTE=1`, default ON).
- **Sparse Page Lookahead & Shared-Buffer MQA (`kernels_attn.cu`, `m5_mqa_layout.h`):** Adds paged single-query sparse page lookahead and grouped `B >= 2` V-prefetch on top of shared-buffer 8-row sparse attention, fused 8-row dense `Linear8` MQA, and coherent 100K Sparse DSA `L2::evict_first` + 1-stage prefetch.

## 3. Unified Joint DMTP, Counterfactual Gate & Full-262K DFlash-2 (`m5_dflash2.{h,cu}`, `m5_df_*.cuh`, `m5_mtp.cu`)

- **Aligned Readout Taps (`Tap::NextPost`):** Captures the 5 normalized post-`attention_norm` taps feeding subsequent Nano blocks (`l = 2, 13, 22, 32`) plus the final post-norm hidden state (`block 39`), matching `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` `fc.weight [3072, 15360]`.
- **Joint DMTP Head & Zero Extra Q2 Scan:** Runs a body-only native MTP-1 graph (`draft_graphs[gm][0]`) and feeds its hidden state directly into DFlash-2's full-262,144-token Q2 sweep + top-32 exact native rescore (`0` extra vocab scan), reusing a 5-row 2-bank shared-memory graph for both dual-root `Tree8` (`{T1_mtp, T1_df2}`) and `kd == 5` linear steps.
- **Live Counterfactual DMTP Gate & Sparse-100K Protection:** Exports DFlash-2's alternate root inside `Tree8` to measure counterfactual `dmtp_root_gain` against live per-step ms cost, recalibrates on `[/THINK]` and new prompts, skips unnecessary DMTP work on probe/non-greedy/sparse-100K cycles, and supports `--drafter-mode auto|dmtp|dmtp-seed|dmtp-inject|dflash2|mtp`.
- **Striped Split-K Projections & 15 Folded Reductions (`m5_df_linear.cuh`, `m5_df_kernels.cuh`, `m5_df_attention.cuh`):** Stripes NVFP4 scales across 16 neighboring rows per 256-element K tile with integer CTAs per 48 SMs, reuses a single `960 KiB` scratch arena, and folds FP32 split-K reductions directly into convolution and QKV consumers.
- **Pre-`ACQBULK` 2-Stage Q2 Draft Argmax Prefetch (`m5_mtp.cu`):** Overlaps draft argmax screening with quantized head loads, paired with device-only tree KV refresh, device `inv_z` scaling, and real DFlash-2 `kd == 1` proposals.

## 4. Any-Slot Solo Speculation & Zero-Tax `[THINK]` Arbiter

- **Any-Slot Solo Speculation (`sparkles_backend.h`, `m5_backend.cpp`, `sparkles_scheduler.cpp`):** Exposes `has_any_slot_spec` / `spec_step_slot_ex` plus a `B == 1` scheduler drain active-slot hint so batch survivors finishing on `slot != 0` continue speculating at full speed instead of degrading to single-token autoregressive decode.
- **Zero-Tax Reasoning (`SPARKLES_M5_DF2_DEFER_COMMIT=1`, default ON):** Switches immediately to native 64K MTP on `[THINK]` (token `34`) and back to DFlash-2 (`Tree8` / `Linear8`) on `[/THINK]` (token `35`), buffering hidden taps in a 64-row (`1.92 MiB`) staging buffer so reasoning pays `0%` switch tax.
- **Calibrated Multi-User Concurrency:** Uses GB10-calibrated batched MTP cost ratios (`0.80` clamp floor) and gang/SRPT scheduling, reaching `164.1 tok/s` at 4 users (`162.7` end-to-end) and `240.5 tok/s` at 8 users (`236.4` end-to-end) under the `2,000 MHz` cap.

## 5. Verification Invariants & Compiler Hygiene

- **Strict Exactness & Parity:** `4/4` `0.00000` KL logprob oracle (`1.000` Top-5 overlap) and **`6/6` real 0-draft AR (`--no-mtp`) `EXACT_512` bit-identical parity** across MTP, DFlash-2 linear, and DFlash-2 tree on both `[THINK]` chat and raw Python code, plus `4/4` 100K needles PASS in both MTP and DFlash-2 Hybrid.
- **Offline & Device Test Coverage (`tests/test_m5_*`, `test_scheduler_gang`):** `100%` pass with `0` skipped tests and `0` lazy captures across host checks, scheduler gang/drain invariants, guarded early-weight MXFP8 0-ULP parity, HMMA latent parity, joint DMTP/DFlash-2 body & checkpoint suites, and CUDA device parity (`test_m5_df_q2`, `test_m5_dflash2_attn`, `test_m5_tree_gdp`, `test_m5_parity`).
- **Compiler Hygiene (`CUDA 13.0` `sm_121a`):** `0` raw PTX 9.1 sites across all `242` C/C++ and CUDA files, `270/270` exact finite E4M3/E2M1 widenings, `0` embedded PTX entries, `0` forbidden `FULL=true` kernels, and **`0` local-memory spills / `0` stack frames** across all `4,005` linked `sm_121a` function instances (`tests/check_m5_ptx.py --check-pdl`).
