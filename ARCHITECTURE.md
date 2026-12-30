# Mistral 5 Nano 95B (`SM 12.1a` / GB10) — Engine Architecture

This document summarizes the `sm_121a`-specific native-weight architecture and speculative decoding optimizations implemented for `mistralai/NemoChonk-Nano-95B-A7B-Preview` on a single NVIDIA DGX Spark GB10 (`48 SMs`, `128 GiB` unified LPDDR5X, `273 GB/s`). For the complete upstream Sparkles serving shell, CLI, VMM KV slab, and multi-model file maps, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## 1. 100% Native Target Weight Pipeline, Prefill & Fast Cold Boot

- **Native checkpoint fidelity:** Keeps official `MXFP4` routed experts, native block-32 `MXFP8` dense projections (`--dense-mode fp8`), and `BF16` attention/norms/vision intact (with `--dense-mode bf16` preserved as the exact oracle reference). Zero lossy NVFP4/INT4/EXL3 conversion is applied to target weights (`72` sublayers in `44` merged blocks: `32` GDP mixers, `8` sparse attention mixers, `4` dense MLPs, `28` routed MoE blocks).
- **Prepacked TMA Prefill & Direct Tap Readout (`src/models/m5/m5_engine.cu`, `kernels_prefill.cu`):** Eliminates 88 standalone MXFP8 activation quantization passes per prefill chunk (`28` `fc1_latent_proj`, `28` `fc2_latent_proj`, `32` `gdp_out_proj`), chains prepacked TMA projections under Programmatic Dependent Launch (`SPARKLES_M5_PDL=1`, default ON), and writes eligible single-item `next_post` BF16 readout taps directly while packing MXFP8 (`SPARKLES_M5_FUSED_DF2_TAPS=1`, default ON).
- **Direct-I/O Cold Shard Staging (`src/models/m5/m5_safetensors.h`, `m5_loader.cu`):** Uses a bounded queue of up to `12` parallel readers and `16` aligned `16 MiB` staging slots (`SPARKLES_M5_DIRECT_IO=1`, default ON) with inode/size verification and automatic buffered fallback for warm pages or unaligned tails, cutting cold boot on GB10 from `24 s` to `13 s` (MTP) and `29 s` to `20 s` (DFlash-2).
- **Pixtral BF16 Vision (`src/models/m5/m5_vision.cu`):** Full 30-layer Pixtral vision encoder stays active by default (`0.54 s` MTP / `0.55 s` DFlash-2 per real image on GB10).

## 2. Pipelined Native Verification, Grouped QKV & Ordered MoE Routing

At `B = 1`, speculative verification widths pair adjacent CTAs onto L2-shared weight tiles so `T = 6` and `T = 8` complete in a single MXFP8 weight traversal (enabled by default; `SPARKLES_M5_TREE_PAIR_TILES=0` / `SPARKLES_M5_FULL_TM_TILES=0` restore fallback dispatch):

- **Paired 6-Row & 8-Row MXFP8 Projections & Grouped QKV (`kernels_core.cu`):** Launches `dim3(2, tiles)` where neighboring CTAs share L2 weight tiles across complete token triples (`NT = 3`) or quads (`NT = 4`), groups eligible Q/K/V projections (`SPARKLES_M5_GROUP_QKV=1`, default ON), and pairs indexer `wk`/`w` projections (`0` spills, bitwise `T = 1` AR parity).
- **CUB-Ordered MXFP4 Expert Routes (`kernels_moe.cu`, `m5_route_layout.h`):** Launches one paired causal MoE router GEMV (`grid.y = 2`) and uses a CUB block scan to allocate ordered expert route layouts cleanly across concurrent and multi-row verification steps.
- **Shared-Buffer 8-Row Sparse Attention (`kernels_attn.cu`, `m5_mqa_layout.h`):** Shares the existing split buffer across independent sparse rows so an eligible 8-row sparse verification call issues a single producer grid and single merge grid while keeping tree branches isolated.

## 3. Fused Striped Split-K DFlash-2 & Full-262K Q2 Screening (`m5_dflash2.{h,cu}`, `m5_df_*.cuh`)

- **Aligned Readout Taps (`Tap::NextPost`):** Captures the 5 normalized post-`attention_norm` taps feeding subsequent Nano blocks (`l = 2, 13, 22, 32`) plus the final post-norm hidden state (`block 39`), matching `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` `fc.weight [3072, 15360]`.
- **Striped Split-K Projections & 15 Folded Reductions (`m5_df_linear.cuh`, `m5_df_kernels.cuh`, `m5_df_attention.cuh`):** Stripes NVFP4 scales across 16 neighboring rows per 256-element K tile with integer CTAs per 48 SMs, reuses the attention scratch arena (`960 KiB` peak, zero new per-slot allocation), and folds FP32 split-K reductions directly into the convolution and QKV consumers — eliminating 15 standalone reduction launches across the 5 proposer layers while keeping all 16 K/V rows visible on the short final attention layer.
- **Bounded-Group Full-`262,144` Q2 Top-32 Selector (`SPARKLES_M5_DF2_FUSED_Q2_TOP32=1`, default ON):** Covers 100% of Tekken v15 (`262,144` IDs) with group-bounded prefetches, corrected upper-byte extraction, dual score banks (`widths 1–4`) / retirement barrier (`widths 5–7`), and exact target verification (`0` accuracy loss).
- **Fused 8-Row Dense `Linear8` MQA (`kernels_attn.cu`):** Packs all 4 dense causal pairs (`B = 8`) into a single split-K pass (`0-ULP` bytewise exact) and aligns verify graphs to `Linear4`, `Linear6`, `Linear8`, and `Tree8` (`4 + 3`).

## 4. Immediate `[THINK]` Hybrid `MTP <-> DFlash-2` Arbiter & Deferred KV Commits

- **Zero-Tax Reasoning (`SPARKLES_M5_DF2_DEFER_COMMIT=1`, default ON):** Switches immediately to native 64K MTP on `[THINK]` (token `34`) and back to DFlash-2 (`depth=7` / `Tree8`) on `[/THINK]` (token `35`).
- **Batched Deferred `m5_df_commit`:** Buffers hidden tap rows in a shared 64-row (`1.92 MiB`) `pending_taps` staging buffer during consecutive MTP steps, eliminating the `44.2 MB/cycle` DFlash-2 KV commit tax during reasoning and flushing in one batched pass before the next `m5_df_draft` or slot switch.
- **Server Adaptive `Tree8` (`src/models/m5/m5_backend.cpp`):** Automatically enables `Tree8` (`4 + 3` branching verify with burst upgrade to `Linear8`) at `B = 1` in `sparkles_server` when `--dflash2` is active (`--no-dflash2-tree` or `SPARKLES_M5_DF2_SERVER_TREE=0` opts out).

## 5. Verification Invariants & Compiler Hygiene

- **Strict Exactness & Parity:** `4/4` `0.00000` KL logprob oracle and `4/4` `EXACT_512` `0`-diff parity across AR, MTP, DFlash-2 linear, and DFlash-2 tree, plus `4/4` 100K needles PASS in both MTP and DFlash-2 Hybrid.
- **Offline & Device Test Coverage (`tests/test_m5_*`):** `23/23` CPU host checks (including 2,048 ordered route configurations, 262,144-ID deferred Q2 ranking vs exact FP32, sparse MQA split-buffer bounds, and direct/buffered EOF safetensors staging), plus CUDA device suites (`test_m5_df_q2`, `test_m5_dflash2_attn`, `test_m5_tree_gdp`, `test_m5_parity`, `0` skipped tests).
- **Compiler Hygiene (`CUDA 13.0` `sm_121a`):** `0` raw PTX 9.1 sites across all C/C++ and CUDA sources, `270/270` exact finite E4M3/E2M1 widenings, `0` embedded PTX entries, and **`0` local-memory spills / `0` stack frames** across all `1,121/1,121` `ptxas` entries and `4,026/4,026` linked `cuobjdump` function instances.
