# Mistral 5 Nano 95B (`SM 12.1a` / GB10) — Engine Architecture

This document summarizes the `sm_121a`-specific native-weight architecture and speculative decoding optimizations implemented for `mistralai/NemoChonk-Nano-95B-A7B-Preview` on a single NVIDIA DGX Spark GB10 (`48 SMs`, `128 GiB` unified LPDDR5X, `273 GB/s`). For the complete upstream Sparkles serving shell, CLI, VMM KV slab, and multi-model file maps, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## 1. 100% Native Target Weight Pipeline & Zero-Redundant-Quant Prefill

- **Native checkpoint fidelity:** Keeps official `MXFP4` routed experts, native block-32 `MXFP8` dense projections (`--dense-mode fp8`), and `BF16` attention/norms/vision intact (with `--dense-mode bf16` preserved as the exact oracle reference). Zero lossy NVFP4/INT4/EXL3 conversion is applied to target weights.
- **Zero-redundant-quant prefill (`src/models/m5/m5_engine.cu`):** Eliminates 88 standalone MXFP8 activation quantization passes per prefill chunk (`28` `fc1_latent_proj`, `28` `fc2_latent_proj`, `32` `gdp_out_proj`) with 0-ULP bit-exact output across eager, CUDA-graphed, and ragged superbatch prefill, keeping fused `tap_pack` active on all 5 `next_post` tap layers.
- **Pixtral BF16 Vision (`src/models/m5/m5_vision.cu`):** Full 30-layer Pixtral vision encoder stays active by default (`~0.53–0.55 s` per real image on GB10).

## 2. Full-262K DFlash-2 Speculative Decoding (`src/models/m5/m5_dflash2.{h,cu}`, `m5_df_*.cuh`)

- **Aligned Readout Taps (`Tap::NextPost`):** Captures the 5 normalized post-`attention_norm` taps feeding subsequent Nano blocks (`l = 2, 13, 22, 32`) plus the final post-norm hidden state (`block 39`), matching `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` `fc.weight [3072, 15360]`.
- **Full `262,144`-Vocab Q2 Screening:** Tekken v15 places `85,540 / 122,456` (`70%`) of English and code ASCII tokens in IDs `[65536..262143]`. `DFlash2Config::screen_vocab` defaults to the full `262,144` rows using cached-panel `draft_screen` + 2-pass `WarpMergeSort` `shortlist_2k` feeding exact BF16 `CandidateSelector` logits (`0` accuracy loss).
- **4-Way Split-K Retiled NVFP4 Proposer Body (`m5_df_linear.cuh`):** Retiles `w.down` (`3072×12288`) to `192` CTAs (`4 CTAs/SM` on 48-SM GB10) via `project_splitk<Rows, 4>` + `reduce_splitk<4>` with `0` extra VRAM, plus tuned per-shape warp configs (`Warps=8` for `w.gate_up`, `Warps=4` for `w.qkv`/`w.out`, `Warps=2` for `conv.projection`).
- **Fused 8-Row Dense `Linear8` MQA (`kernels_attn.cu`):** Packs all 4 dense causal pairs (`B=8`) into a single split-K scratch pass instead of `4+4` sequential launches (`0-ULP` bytewise exact) and keeps verify graphs cleanly aligned to `Linear4` (`M=4`) and `Linear8` (`M=8`) / `Tree8` (`4+3`) without double-read splits.

## 3. Immediate `[THINK]` Hybrid `MTP <-> DFlash-2` Arbiter & Deferred KV Commits

- **Zero-Tax Reasoning (`SPARKLES_M5_DF2_DEFER_COMMIT=1`, default ON):** Switches immediately to native 64K MTP on `[THINK]` (token `34`) and back to DFlash-2 (`depth=7` / `Tree8`) on `[/THINK]` (token `35`).
- **Batched Deferred `m5_df_commit`:** Buffers hidden tap rows in a shared 64-row (`1.92 MiB`) `pending_taps` staging buffer during consecutive MTP steps, eliminating the `44.2 MB/cycle` DFlash-2 KV commit tax during reasoning and flushing in one batched pass before the next `m5_df_draft` or slot switch.
- **Server Adaptive `Tree8` (`src/models/m5/m5_backend.cpp`):** Automatically enables `Tree8` (`4+3` branching verify with burst upgrade to `Linear8`) at `B=1` in `sparkles_server` when `--dflash2` is active (`--no-dflash2-tree` or `SPARKLES_M5_DF2_SERVER_TREE=0` opts out).

## 4. Decode Batching & Verification Invariants

- **Strict `B==1` Exactness vs `B>=2` Throughput:** Single-sequence decode and speculative verification enforce exact ordered accumulation and causal MQA (`4/4` `0.00000` logprob oracle and `4/4` `EXACT_512` `0`-diff parity across AR, MTP, DFlash-2 linear, and DFlash-2 tree). Concurrent batches (`C4 / C8 / 100K C4`) pair single-read `T=5..8` BF16/MoE kernels, PDL-chained `k_m5_moe_acc_f32_to_bf16_rmsnorm_768`, 3-tier exact `mtp_q2_topk_select_kernel`, and recalibrated `K=3` batch-spec priors.
- **Compiler Hygiene (`CUDA 13.0` `sm_121a`):** `0` raw PTX 9.1 sites, `0` embedded PTX entries, and **`0` local-memory spills / `0` stack frames** across all `1,046/1,046` `ptxas` entries and `3,837/3,837` linked `cuobjdump` entries across all 5 GPU binaries.
