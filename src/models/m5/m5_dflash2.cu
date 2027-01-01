// TensorFold Nano DFlash-2. Only committed target readouts enter this cache.
// The target verifier owns sampling, GDP checkpoints, rollback and emission.
#include "m5_engine_internal.h"
#include "m5_df_linear.cuh"
#include "m5_df_kernels.cuh"

#include <atomic>
#include <cstdio>
#include <memory>

namespace {
using namespace m5_df;
using namespace sparkles::m5;
using bf = __nv_bfloat16;
using m5_df::detail::DraftParams;

constexpr unsigned Pair = 2 * KV * D, QKV = H + Pair;

struct Conv {
    const bf* base;
    PackedLinear projection;
};
struct Layer {
    const bf *in_norm, *post_norm, *q_norm, *k_norm;
    PackedLinear qkv, kv, out, gate_up, down;
    Conv attention, mlp;
};
} // namespace

struct M5DFlash2 {
    std::array<unsigned, L> readouts{};
    std::array<Layer, L> layer{};
    bool fused_body = true;
    bool adaptive_fork = true;
    bool hybrid_mtp = true;
    bool defer_commit = true;
    bool code_mtp = true;
    unsigned probe_int = Arbiter::ProbeInit;
    M5DmtpMode dmtp_mode = M5_DMTP_TREE;
    bool dmtp_explicit = false;
    bool gated_dmtp = true;
    DmtpGate dmtp_gate;
    unsigned screen_rows = V, q2_blocks = 0;
    std::atomic<uint64_t> hybrid_mtp_cycles{0}, hybrid_mtp_emitted{0}, hybrid_switches{0};
    std::atomic<uint64_t> df_cycle_ns{0}, hybrid_mtp_ns{0};
    std::atomic<uint64_t> deferred_commits{0}, deferred_flushes{0};
    std::atomic<uint64_t> dmtp_cycles{0}, dmtp_t1_agree{0}, dmtp_t1_mtp_wins{0}, dmtp_t1_df2_wins{0};
    std::atomic<uint64_t> arbiter_code_mtp_cycles{0}, arbiter_low_yield_mtp_cycles{0}, arbiter_probe_cycles{0};
    std::atomic<uint64_t> prefill_c4_bypass_chunks{0};
    bf* pending_taps = nullptr;
    unsigned pending_cap = 0, pending_slot = UINT32_MAX, pending_pos = 0, pending_count = 0;
    std::atomic<uint64_t> root_outside_screen{0};
    PackedLinear fc, head; // No packed head is needed with a resident Q2 screen.
    Tap tap = Tap::NextPost;
    const bf *context_norm, *final_norm, *projection, *pred, *succ;
    bf *taps, *x, *normed, *prepared, *delta, *qkv, *attended, *gate_up, *product, *output, *selector;
    float *scratch, *scores[2];
    float *qp = nullptr;
    float *h_qp = nullptr;
    bool   qp_valid = false;
    int32_t *ids[2];
    std::vector<History> ranges;
    sparkles::VmmSlab cache;
    size_t stride;
    DraftParams* params;
    DraftParams* host_params = nullptr;
    bool joint_head = false;
    cudaGraphExec_t graphs[3][std::size(HeadSpecs)]{};
    unsigned captured_graphs = 0u;
    cudaEvent_t proposal_start = nullptr, proposal_end = nullptr;
    std::atomic<uint64_t> timed_proposals{0}, proposal_gpu_ns{0};
    std::atomic<uint64_t> cycles{0}, graph_replays{0};
    std::atomic<uint64_t> tree_cycles{0}, tree_alternate{0};
    std::atomic<uint64_t> proposed_at[MaxDepth]{}, accepted_at[MaxDepth]{};

    ~M5DFlash2() {
        if (proposal_start) cudaEventDestroy(proposal_start);
        if (proposal_end) cudaEventDestroy(proposal_end);
        if (host_params) cudaFreeHost(host_params);
        if (h_qp) cudaFreeHost(h_qp);
        for (auto& pair : graphs)
            for (auto exec : pair) if (exec) cudaGraphExecDestroy(exec);
    }
};

namespace {
// Fixed addresses across all slots. Only the small DraftParams record, copied
// on the engine stream before replay, contains request-dependent values.
bool enqueue(const M5Engine* eng, M5DFlash2& df, unsigned head_rows, unsigned splits,
             cudaStream_t st, bool skip_row0 = false) {
    // All branches use the same seven shallow predictions through the selector
    // projection. A tree visits four distinct rows, even with seven candidates.
    // When skip_row0 is active (dmtp-seed/inject), row 0 is already supplied by
    // native MTP-1 so we only screen head_rows in {3, 6, 14} starting at block row 2.
    const unsigned total_pred = head_rows + (skip_row0 ? 1u : 0u);
    const unsigned predicts = std::max(total_pred, 7u);
    using namespace m5_df::detail;
    const bool fused = df.fused_body;
    static_assert(H % (8 * 128) == 0 && I % (8 * 128) == 0);
    if (fused)
        body_norm<NormSource::Embedding><<<Block,256,0,st>>>(eng->embed_tokens, &df.params->anchor,
            nullptr, nullptr, df.x, df.layer[0].in_norm, df.normed, df.params);
    else
        embeddings<<<Block,256,0,st>>>(eng->embed_tokens, &df.params->anchor, df.x, df.params);
    auto prepare = [&](const bf* norm, const Conv& conv, unsigned rows) {
        if (!fused) launch_rmsnorm_bf16(df.x, norm, df.normed, rows, H, 1.e-6f, st);
        if (fused && conv.projection.project_partials<4, 2>(df.normed, rows, st, df.scratch)) {
            conv_pre8_split4<<<dim3(H / (8 * 128), rows),128,0,st>>>(
                df.normed, df.scratch, df.delta, conv.base, df.prepared);
            return;
        }
        conv.projection.run(df.normed, df.delta, rows, st, df.scratch);
        if (fused)
            conv_pre8<<<dim3(H / (8 * 128), rows),128,0,st>>>(df.normed, df.delta, conv.base, df.prepared);
        else
            grouped_conv<false><<<dim3(H / 256, rows),256,0,st>>>(df.normed, df.delta, conv.base, df.prepared);
    };
    auto finish = [&](const Conv& conv, const bf* next_norm, unsigned rows) {
        if (!fused)
            grouped_conv<true><<<dim3(H / 256, rows),256,0,st>>>(df.output, df.delta, conv.base, df.x);
        else if (next_norm)
            body_norm<NormSource::Post><<<rows,256,0,st>>>(df.output, nullptr, df.delta, conv.base,
                                                          df.x, next_norm, df.normed);
        else if (skip_row0)
            body_norm<NormSource::FinalSkip1><<<head_rows,256,0,st>>>(df.output, nullptr, df.delta, conv.base,
                                                                      df.x, df.final_norm, df.normed);
        else
            body_norm<NormSource::Final><<<predicts,256,0,st>>>(df.output, nullptr, df.delta, conv.base,
                                                               df.x, df.final_norm, df.normed, df.params);
    };
    for (unsigned l = 0; l < L; ++l) {
        const auto& w = df.layer[l];
        prepare(w.in_norm, w.attention, Block);
        const bool split_qkv = fused && w.qkv.project_partials<3, 4>(df.prepared, Block, st, df.scratch);
        if (!split_qkv) w.qkv.run(df.prepared, df.qkv, Block, st, df.scratch);
        // Keep all 16 noise keys. Only rows [0, predicts] can reach the
        // final output projection and the causal post-convolution.
        const unsigned rows = fused && l + 1 == L ? predicts + 1 : Block;
        attention(static_cast<const uint8_t*>(df.cache.data()), df.qkv, w.q_norm, w.k_norm,
                  df.attended, &df.params->ctx, l, splits, df.scratch, st, rows == 8, split_qkv);
        w.out.run(df.attended, df.output, rows, st, df.scratch);
        finish(w.attention, w.post_norm, rows);
        prepare(w.post_norm, w.mlp, rows);
        if (w.gate_up.has_fused_gate()) {
            if (!w.gate_up.run_fused_gate(df.prepared, df.product, rows, st)) return false;
        } else {
            w.gate_up.run(df.prepared, df.gate_up, rows, st);
            if (fused)
                swiglu8<<<dim3(I / (8 * 128), rows),128,0,st>>>(df.gate_up, df.product);
            else
                swiglu<<<dim3(I / 256, rows),256,0,st>>>(df.gate_up, df.product);
        }
        w.down.run(df.product, df.output, rows, st, df.scratch);
        finish(w.mlp, l + 1 == L ? nullptr : df.layer[l + 1].in_norm, rows);
    }
    const unsigned sel_rows = skip_row0 ? head_rows : predicts;
    const unsigned sel_off  = skip_row0 ? 1u : 0u;
    if (!fused)
        launch_rmsnorm_bf16(df.x + (1u + sel_off) * H, df.final_norm, df.normed, sel_rows, H, 1.e-6f, st);
    M5LinearWeight view{};
    view.data = df.projection;
    view.rows = Rank;
    view.cols = H;
    // Stay on the scratch-free BF16 kernel during capture.
    for (unsigned i = 0; i < sel_rows; i += 7)
        launch_linear_bf16(df.normed + i * H, view, df.selector + (i + sel_off) * Rank,
                           std::min(sel_rows - i, 7u), false, st);
    // By the head projection, the last merge has consumed all split-K
    // partials. Reuse that arena for the NVFP4 path, including k=15.
    static_assert(AttnScratchFloats >= MaxDepth * V);
    auto* scores = df.scores[0];
    auto* ids = df.ids[0];
    bool fused_q2_done = false;
    if (!df.head.valid() && use_fused_q2_top32() && head_rows <= 7u && (df.screen_rows % 128u) == 0u) {
        const uint32_t* q2_codes = nullptr;
        const void* q2_meta = nullptr;
        const void* q2_x_fp16 = nullptr;
        const float* q2_x_scale = nullptr;
        uint32_t q2_V = 0u;
        if (m5_engine_draft_q2_prep_x(eng, df.normed, head_rows, st,
                                      &q2_codes, &q2_meta, &q2_x_fp16, &q2_x_scale, &q2_V) &&
            df.screen_rows <= q2_V) {
            fused_q2_done = launch_fused_q2_top32(
                q2_codes, q2_meta, q2_x_fp16, q2_x_scale, head_rows, df.screen_rows, scores, ids, st, df.q2_blocks);
        }
    }
    if (!fused_q2_done) {
        float* logits = nullptr;
        if (df.head.valid()) {
            logits = df.scratch;
            df.head.logits(df.normed, logits, head_rows, st);
        } else {
            logits = m5_engine_draft_q2_logits(eng, df.normed, head_rows, st, df.screen_rows);
        }
        if (!logits) return false;
        top32(logits, head_rows, scores, ids, df.scores[1], df.ids[1], st, use_filtered_top32(), df.screen_rows);
    }
    const auto& head = eng->lm_head;
    const dim3 rescore(Top / 8, head_rows);
    if (head.format == M5_WEIGHT_MXFP8)
        sparkles::m5::m5_launch_pdl(refine<true>, rescore, dim3(256), 0, st,
                                    df.normed, head.data, head.scale, ids, scores);
    else
        sparkles::m5::m5_launch_pdl(refine<false>, rescore, dim3(256), 0, st,
                                    df.normed, head.data, static_cast<const uint8_t*>(nullptr), ids, scores);
    select_path<<<1,Rank,0,st>>>(ids, scores, df.selector, df.pred, df.succ, df.params);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool capture_graphs(M5Engine* eng, M5DFlash2& df) {
    cudaStream_t st{};
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return false;
    bool ok = true;
    df.captured_graphs = 0u;
    const unsigned fixed_d = eng->opts.dflash2_draft_len;
    const bool has_dmtp = (df.dmtp_mode != M5_DMTP_OFF);
    for (unsigned i = 0; ok && i < 3; ++i) {
        const unsigned splits = fp8_attn_splits(i == 0 ? 0 : i == 1 ? 4096 : 8193);
        for (unsigned head = 0; ok && head < std::size(HeadSpecs); ++head) {
            if (HeadSpecs[head].skip_first && !has_dmtp) continue;
            // Adaptive history with MTP tops out at seven. Standalone and fixed-depth callers can request fifteen.
            if (eng->mtp && !fixed_d && HeadSpecs[head].rows > 7u) continue;
            if (fixed_d) {
                const unsigned base = head_index(fixed_d, false, false, false);
                const unsigned sep  = head_index(fixed_d, false, true, false);
                if (head != base && !(has_dmtp && fixed_d >= 2u && head == sep)) continue;
            }
            if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                ok = false;
                break;
            }
            const bool queued = enqueue(eng, df, HeadSpecs[head].rows, splits, st,
                                        HeadSpecs[head].skip_first);
            cudaGraph_t graph{};
            ok = cudaStreamEndCapture(st, &graph) == cudaSuccess && queued && graph &&
                 cudaGraphInstantiate(&df.graphs[i][head], graph, 0) == cudaSuccess &&
                 cudaGraphUpload(df.graphs[i][head], st) == cudaSuccess;
            if (graph) cudaGraphDestroy(graph);
            if (ok) ++df.captured_graphs;
        }
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) ok = false;
    cudaStreamDestroy(st);
    return ok;
}

void capture_tap(M5Engine* eng, const float* logit, unsigned tap, unsigned row, unsigned rows, cudaStream_t st) {
    auto* out = eng->df->taps + (size_t(row) * L + tap) * H;
    const auto mode = eng->df->tap;
    const bool last = tap + 1 == L;
    if (mode == Tap::NextPost || (last && mode == Tap::FinalPost)) {
        const auto* src = last ? eng->d_final_hidden : eng->d_x_norm;
        m5_df::detail::store_tap<<<rows,128,0,st>>>(src + size_t(row) * H, out);
        return;
    }
    if (mode == Tap::FinalPost) {
        // Non-final captures always start at row zero. Use private scratch,
        // never the next mixer's live d_x_norm or the target's final hidden.
        launch_wide_read_rmsnorm(eng->d_streams, eng->residual_readout_logit, eng->final_norm_w,
                                 eng->df->x, rows, 3, H, eng->cfg.rms_norm_eps, eng->cfg.residual_in_fp32, st);
        m5_df::detail::store_tap<<<rows,128,0,st>>>(eng->df->x, out);
        return;
    }
    if (mode == Tap::FinalPre) logit = eng->residual_readout_logit;
    const auto offset = size_t(row) * 3 * H;
    const dim3 grid(rows, H / 256);
    if (eng->cfg.residual_in_fp32)
        m5_df::detail::readout<<<grid,256,0,st>>>(static_cast<const float*>(eng->d_streams) + offset, logit, out);
    else
        m5_df::detail::readout<<<grid,256,0,st>>>(static_cast<const bf*>(eng->d_streams) + offset, logit, out);
}
} // namespace

m5_df::BodyConfig m5_df::body_config() {
    const char* body = std::getenv("SPARKLES_M5_DF2_FUSED_BODY");
    const char* gate = std::getenv("SPARKLES_M5_DF2_FUSED_GATE");
    return {!body || std::strcmp(body, "0") != 0, !gate || std::strcmp(gate, "0") != 0};
}

const __nv_bfloat16* m5_df::proposal_rows(const M5Engine* eng) {
    return eng && eng->df ? eng->df->normed : nullptr;
}

bool m5_df_load(M5Engine* eng, std::string& err) {
    return m5_df::load_proposer(eng, err, m5_df::body_config());
}

bool m5_df::load_proposer(M5Engine* eng, std::string& err, BodyConfig body) {
    auto df = std::make_unique<M5DFlash2>();
    df->fused_body = body.fused;
    eng->df_max_active = df2_max_batch_env();
    const char* fork_env = std::getenv("SPARKLES_M5_DF2_ADAPTIVE_FORK");
    df->adaptive_fork = !fork_env || !*fork_env ||
        (std::strcmp(fork_env, "0") != 0 && std::strcmp(fork_env, "false") != 0 &&
         std::strcmp(fork_env, "FALSE") != 0 && std::strcmp(fork_env, "off") != 0);
    const char* hybrid_env = std::getenv("SPARKLES_M5_DF2_HYBRID_MTP");
    if (!hybrid_mode(hybrid_env, eng->opts.dflash2_draft_len, df->hybrid_mtp)) {
        err = "SPARKLES_M5_DF2_HYBRID_MTP expects 0 or 1";
        return false;
    }
    const char* defer_env = std::getenv("SPARKLES_M5_DF2_DEFER_COMMIT");
    df->defer_commit = !defer_env || !*defer_env ||
        (std::strcmp(defer_env, "0") != 0 && std::strcmp(defer_env, "false") != 0 &&
         std::strcmp(defer_env, "FALSE") != 0 && std::strcmp(defer_env, "off") != 0);
    df->code_mtp  = code_mtp_env_enabled();
    df->probe_int = probe_interval_env();
    df->dmtp_mode = eng->opts.dmtp_mode;
    // Diagnostic: 0 pays for the MTP root on every cycle, as in W11.
    const char* dmtp_gate_env = std::getenv("SPARKLES_M5_DMTP_GATE");
    df->gated_dmtp = !dmtp_gate_env || std::strcmp(dmtp_gate_env, "0") != 0;
    const char* dmtp_env = std::getenv("SPARKLES_M5_DMTP");
    const char* dmtp_inj_env = std::getenv("SPARKLES_M5_DMTP_INJECT");
    if (!eng->opts.dmtp_mode_explicit) {
        // Allow SPARKLES_M5_DMTP / SPARKLES_M5_DMTP_INJECT to work even when engine is created
        // directly through m5_engine_create() (e.g. unit tests / C API), without clobbering
        // an explicit CLI --drafter-mode selection.
        M5RuntimeOptions tmp_opts = eng->opts;
        std::string dmtp_err;
        if (apply_dmtp_override(tmp_opts, false, dmtp_err)) {
            if (dmtp_env || dmtp_inj_env) {
                df->dmtp_mode = tmp_opts.dmtp_mode;
                const bool explicit_env = (dmtp_env && *dmtp_env && std::strcmp(dmtp_env, "auto") != 0) ||
                                          (dmtp_inj_env && *dmtp_inj_env);
                eng->opts.dmtp_mode_explicit = explicit_env;
            }
        } else {
            err = dmtp_err;
            return false;
        }
    }
    df->dmtp_explicit = eng->opts.dmtp_mode_explicit;
    const char* mode = std::getenv("SPARKLES_M5_DF2_TAP");
    if (!parse_tap(mode ? mode : "", df->tap)) {
        err = "SPARKLES_M5_DF2_TAP expects next_pre, next_post, final_pre or final_post";
        return false;
    }
    const char* requested = std::getenv("SPARKLES_M5_DF2_HEAD");
    const std::string choice = requested ? requested : "";
    M5Q2LmHeadView q2;
    const bool resident = m5_engine_get_q2_lm_head_view(eng, &q2) && q2.V == V && q2.H == H;
    if (eng->opts.dflash2_tree && !resident) {
        err = "--dflash2-tree requires a resident full-vocabulary Q2 verifier";
        return false;
    }
    if ((!choice.empty() && choice != "q2" && choice != "nvfp4") ||
        (choice == "q2" && !resident) || eng->lm_head.rows != V || eng->lm_head.cols != H ||
        !(eng->lm_head.format == M5_WEIGHT_BF16 ||
          (eng->lm_head.format == M5_WEIGHT_MXFP8 && eng->lm_head.scale))) {
        err = "expected a full Nano head and SPARKLES_M5_DF2_HEAD=q2 (resident) or nvfp4";
        return false;
    }
    const bool use_q2 = resident && choice != "nvfp4";
    if (use_q2) {
        df->q2_blocks = detail::fused_q2_blocks();
        if (!df->q2_blocks) {
            err = "could not query the CUDA SM count for DFlash-2";
            return false;
        }
        const char* value = std::getenv("SPARKLES_M5_DF2_Q2_VOCAB");
        const std::string width = value ? value : "";
        if (width.empty() || width == "262144") df->screen_rows = 262144;
        else if (width == "131072") df->screen_rows = 131072;
        else if (width == "65536") df->screen_rows = 65536;
        else {
            err = "SPARKLES_M5_DF2_Q2_VOCAB expects 65536, 131072 or 262144";
            return false;
        }
    }
    // A shared head needs the full Q2 table and both normalized readouts.
    const char* mtp_q2 = std::getenv("SPARKLES_M5_MTP_Q2_DRAFT");
    df->joint_head = use_q2 && body.fused && df->screen_rows == V && detail::use_fused_q2_top32() &&
                     df->dmtp_mode != M5_DMTP_OFF && df->dmtp_mode != M5_DMTP_INJECT &&
                     !std::getenv("SPARKLES_M5_MTP_Q2_DRAFT_D0_VOCAB") &&
                     !std::getenv("SPARKLES_M5_MTP_Q2_DRAFT_RESCORE") &&
                     !std::getenv("SPARKLES_M5_MTP_Q2_DRAFT_RESCORE_D0") &&
                     (!mtp_q2 || std::strcmp(mtp_q2, "0") != 0);
    const auto& dir = eng->opts.dflash2_dir;
    std::ifstream config(dir + "/config.json");
    if (!config || !readout_layers(eng->cfg, df->readouts)) {
        err = "unreadable config.json or incompatible target layout";
        return false;
    }
    const std::string json{std::istreambuf_iterator<char>(config), {}};
    M5SafetensorsReader reader;
    if (!validate_config(json, err) || !reader.open(dir, err) || !validate_weights(reader, err)) return false;
    reader.advise_willneed();

    // Validate all descriptors before allocating. Concatenation is byte-for-byte,
    // with contiguous K,V rows also used by the context-only projection.
    bool ok = true;
    auto alloc = [&](size_t n) -> bf* {
        bf* p = ok ? eng->alloc_gpu<bf>(n) : nullptr;
        if (!p) ok = false;
        return p;
    };
    auto upload = [&](std::initializer_list<std::string> names) -> const bf* {
        size_t n = 0;
        for (const auto& k : names) n += reader.find_exact(k)->numel();
        bf* p = alloc(n);
        size_t offset = 0;
        for (const auto& k : names) {
            const auto* t = reader.find_exact(k);
            if (!p || cudaMemcpyAsync(p + offset, reader.data_ptr(t), t->nbytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
                if (ok || err.empty()) err = "cannot upload " + k;
                ok = false;
                return nullptr;
            }
            offset += t->numel();
        }
        return p;
    };
    // A single temporary buffer covers the largest source (gate + up).
    // pack() synchronizes the upload before this storage is reused.
    bf* staging = nullptr;
    if (cudaMalloc(&staging, size_t(2) * I * H * sizeof(bf)) != cudaSuccess) {
        err = "DFlash-2 upload buffer allocation failed";
        return false;
    }
    const bool fused_gate = body.gate;
    auto pack = [&](PackedLinear& dst, unsigned n, unsigned k, std::initializer_list<std::string> names,
                    bool gate_layout = false, bool retile_linear = false) {
        if (!ok) return;
        size_t offset = 0;
        for (const auto& name : names) {
            const auto* t = reader.find_exact(name);
            if (offset + t->numel() > size_t(2) * I * H ||
                cudaMemcpyAsync(staging + offset, reader.data_ptr(t), t->nbytes, cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
                err = "cannot stage " + name;
                ok = false;
                return;
            }
            offset += t->numel();
        }
        if (offset != size_t(n) * k || !dst.pack(eng, staging, n, k, gate_layout, retile_linear)) {
            err = "cannot pack " + *names.begin();
            ok = false;
        }
    };
    pack(df->fc, H, L*H, {"fc.weight"});
    df->context_norm = upload({"hidden_norm.weight"});
    df->final_norm = upload({"norm.weight"});
    df->projection = upload({"candidate_selector.hidden_projection.weight"});
    df->pred = upload({"candidate_selector.predecessor_codebook"});
    df->succ = upload({"candidate_selector.successor_codebook"});
    for (unsigned l = 0; l < L; ++l) {
        const auto p = "layers." + std::to_string(l) + ".";
        const auto a = p + "self_attn.", f = p + "mlp.";
        Layer& w = df->layer[l];
        w.in_norm = upload({p+"input_layernorm.weight"});
        w.post_norm = upload({p+"post_attention_layernorm.weight"});
        w.q_norm = upload({a+"q_norm.weight"});
        w.k_norm = upload({a+"k_norm.weight"});
        pack(w.qkv, QKV, H, {a+"q_proj.weight", a+"k_proj.weight", a+"v_proj.weight"}, false, fused_gate);
        pack(w.kv, Pair, H, {a+"k_proj.weight", a+"v_proj.weight"});
        pack(w.out, H, H, {a+"o_proj.weight"}, false, fused_gate);
        pack(w.gate_up, 2*I, H, {f+"gate_proj.weight", f+"up_proj.weight"}, fused_gate);
        pack(w.down, H, I, {f+"down_proj.weight"}, false, fused_gate);
        w.attention.base = upload({p+"attention_conv.base_kernel"});
        pack(w.attention.projection, Delta, H, {p+"attention_conv.kernel_projection.weight"}, false, fused_gate);
        w.mlp.base = upload({p+"mlp_conv.base_kernel"});
        pack(w.mlp.projection, Delta, H, {p+"mlp_conv.kernel_projection.weight"}, false, fused_gate);
    }
    if (cudaFree(staging) != cudaSuccess || !ok || (!use_q2 && !df->head.pack_head(eng, V))) {
        if (err.empty()) err = "DFlash-2 head or layer upload failed";
        return false;
    }
    const size_t noise = Block, rows = std::max<size_t>(eng->max_work_tokens, noise);
    df->taps = alloc(size_t(eng->max_work_tokens) * L * H);
    df->pending_cap = std::min<unsigned>(64u, unsigned(rows));
    df->pending_taps = alloc(size_t(df->pending_cap) * L * H);
    df->x = alloc(rows * H);
    df->normed = alloc(rows * H);
    df->prepared = alloc(noise * H);
    df->delta = alloc(noise * Delta);
    df->qkv = alloc(std::max(rows * Pair, noise * QKV));
    df->attended = alloc(noise * H);
    df->gate_up = fused_gate ? nullptr : alloc(noise * 2 * I);
    df->product = alloc(noise * I);
    df->output = alloc(noise * H);
    df->selector = alloc(MaxDepth * Rank);
    for (unsigned i = 0; i < 2; ++i) {
        const size_t n = MaxDepth * (i ? m5_df::detail::SecondPass : m5_df::detail::FirstPass);
        df->scores[i] = eng->alloc_gpu<float>(n);
        df->ids[i] = eng->alloc_gpu<int32_t>(n);
        ok = ok && df->scores[i] && df->ids[i];
    }
    if (cudaMallocHost(&df->host_params, sizeof(DraftParams)) != cudaSuccess) {
        err = "DFlash-2 pinned parameters allocation failed";
        return false;
    }
    if (cudaMallocHost(&df->h_qp, Block * sizeof(float)) != cudaSuccess) {
        err = "DFlash-2 pinned confidence buffer allocation failed";
        return false;
    }
    std::fill_n(df->h_qp, Block, 0.0f);
    df->qp = eng->alloc_gpu<float>(Block);
    df->params = eng->alloc_gpu<DraftParams>(1);
    df->scratch = eng->alloc_gpu<float>(AttnScratchFloats);
    ok = ok && df->qp && df->params && df->scratch;
    df->ranges.resize(eng->opts.max_batch);
    for (auto& h : df->ranges) h.arbiter.configure(df->code_mtp, df->probe_int);
    df->stride = (L - 1) * Window + size_t(eng->opts.max_ctx);
    if (!ok || !df->cache.reserve(df->stride * eng->opts.max_batch * KvRowBytes, 2u << 20)) {
        err = "cannot allocate DFlash-2 workspace or KV cache";
        return false;
    }
    if (eng->opts.dflash2_profile && (cudaEventCreate(&df->proposal_start) != cudaSuccess ||
                                     cudaEventCreate(&df->proposal_end) != cudaSuccess)) {
        err = "DFlash-2 timing event allocation failed";
        return false;
    }
    if (eng->opts.use_cuda_graph && !capture_graphs(eng, *df)) {
        err = std::string("DFlash-2 graph capture failed: ") + cudaGetErrorString(cudaPeekAtLastError());
        return false;
    }
    eng->df = df.release();
    const unsigned n_graphs = eng->opts.use_cuda_graph ? eng->df->captured_graphs : 0u;
    std::fprintf(stderr, "[m5] DFlash-2 NVFP4 proposer, FP8 KV, %s %u-row screen, top-32 native rescore, "
                         "tap %s, dmtp %s, joint head %s, depth %u (0 adaptive), graphs %u\n",
                 use_q2 ? "Q2" : "NVFP4", eng->df->screen_rows, tap_name(eng->df->tap),
                 dmtp_mode_name(eng->df->dmtp_mode), eng->df->joint_head ? "on" : "off",
                 eng->opts.dflash2_draft_len, n_graphs);
    return true;
}

void m5_df_free(M5Engine* eng) {
    delete eng->df; // GPU buffers except the slab belong to eng->gpu_allocs.
    eng->df = nullptr;
}

void m5_df_reset(M5Engine* eng, unsigned slot) {
    if (!eng->df) return;
    if (eng->df->pending_slot == slot) {
        eng->df->pending_slot = UINT32_MAX;
        eng->df->pending_count = 0u;
    }
    if (slot < eng->df->ranges.size()) {
        eng->df->ranges[slot] = {};
        eng->df->ranges[slot].arbiter.configure(eng->df->code_mtp, eng->df->probe_int);
    }
}

size_t m5_df_mapped(const M5Engine* eng) {
    return eng->df ? eng->df->cache.mapped() : 0;
}

unsigned m5_df_depth(const M5Engine* eng, unsigned slot, unsigned pos) {
    if (!eng->df || slot >= eng->df->ranges.size()) return 0;
    if (eng->active_serving_slots_hinted && eng->active_serving_slots > eng->df_max_active) return 0;
    const auto& r = eng->df->ranges[slot];
    if (!r.ready(pos)) return 0;
    return eng->opts.dflash2_draft_len ? eng->opts.dflash2_draft_len : r.depth;
}

bool m5_df_prefer_tree(const M5Engine* eng, unsigned slot) {
    if (!eng || !eng->df || slot >= eng->df->ranges.size()) return false;
    return eng->df->ranges[slot].prefer_tree();
}

bool m5_engine_dflash2_slot_valid(const M5Engine* eng, unsigned slot) {
    return eng && m5_df_depth(eng, slot, m5_engine_session_pos(eng, slot)) != 0;
}

void m5_df_observe(M5Engine* eng, unsigned slot, unsigned proposed, unsigned accepted,
                   bool tree, bool alternate, int32_t first_emitted, bool sparse_linear) {
    auto& df = *eng->df;
    // Count first-token misses no prefix screen of this width can recover.
    // The host has the committed result, so this needs no GPU synchronization.
    if (first_emitted >= 0 && unsigned(first_emitted) >= df.screen_rows)
        df.root_outside_screen.fetch_add(1, std::memory_order_relaxed);
    // The host has already resolved target acceptance on this stream. No
    // extra device synchronization is required to read the proposal events.
    if (df.proposal_end) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, df.proposal_start, df.proposal_end) == cudaSuccess) {
            df.proposal_gpu_ns.fetch_add(uint64_t(ms * 1.e6 + .5), std::memory_order_relaxed);
            df.timed_proposals.fetch_add(1, std::memory_order_relaxed);
        }
    }
    const float* qp_obs = (df.qp_valid && df.h_qp) ? df.h_qp : nullptr;
    df.qp_valid = false;
    const bool bf16_mode = (eng->opts.dense_mode == M5_DENSE_BF16);
    if (tree) {
        df.tree_cycles.fetch_add(1, std::memory_order_relaxed);
        if (alternate) df.tree_alternate.fetch_add(1, std::memory_order_relaxed);
        df.ranges[slot].observe_tree(accepted, alternate, qp_obs);
    } else if (!eng->opts.dflash2_draft_len) {
        if (eng->opts.dflash2_tree && !sparse_linear) df.ranges[slot].observe_tree_burst_linear(accepted);
        else df.ranges[slot].observe(proposed, accepted, qp_obs, bf16_mode, sparse_linear);
    }
    df.cycles.fetch_add(1, std::memory_order_relaxed);
    for (unsigned i = 0; i < proposed; ++i) {
        df.proposed_at[i].fetch_add(1, std::memory_order_relaxed);
        if (i < accepted) df.accepted_at[i].fetch_add(1, std::memory_order_relaxed);
    }
}

m5_df::Arbiter* m5_df_arbiter(M5Engine* eng, uint32_t slot) {
    auto* df = eng ? eng->df : nullptr;
    return df && df->hybrid_mtp && slot < df->ranges.size() ? &df->ranges[slot].arbiter : nullptr;
}

// Only trees verify both roots side by side, so only they can price the MTP pass.
m5_df::DmtpGate* m5_df_dmtp_gate(M5Engine* eng) {
    auto* df = eng ? eng->df : nullptr;
    return df && df->gated_dmtp && !df->dmtp_explicit &&
           eng->opts.dflash2_tree && !eng->opts.dflash2_draft_len
        ? &df->dmtp_gate : nullptr;
}

void m5_df_prompt(M5Engine* eng, uint32_t slot, const int32_t* tokens, uint32_t count) {
    if (!eng || !eng->df || eng->cfg.vocab_size != V) return;
    eng->df->dmtp_gate.new_context();
    if (auto* a = m5_df_arbiter(eng, slot)) a->prompt(tokens, count);
}

void m5_df_account_cycle(M5Engine* eng, uint32_t slot, bool used_df, uint32_t emitted, uint64_t ns) {
    if (!eng || !eng->df || slot >= eng->df->ranges.size()) return;
    auto& df = *eng->df;
    auto& last = df.ranges[slot].last_proposer;
    const auto current = used_df ? m5_df::Proposer::DFlash : m5_df::Proposer::Mtp;
    if (last != m5_df::Proposer::None && last != current)
        df.hybrid_switches.fetch_add(1, std::memory_order_relaxed);
    last = current;
    if (used_df) {
        df.df_cycle_ns.fetch_add(ns, std::memory_order_relaxed);
    } else {
        df.hybrid_mtp_cycles.fetch_add(1, std::memory_order_relaxed);
        df.hybrid_mtp_emitted.fetch_add(emitted, std::memory_order_relaxed);
        df.hybrid_mtp_ns.fetch_add(ns, std::memory_order_relaxed);
    }
}

bool m5_engine_last_dflash2_cycle(const M5Engine* eng, uint32_t slot) {
    return eng && eng->df && slot < eng->df->ranges.size() &&
           eng->df->ranges[slot].last_proposer == m5_df::Proposer::DFlash;
}

bool m5_df_hybrid_mtp_enabled(const M5Engine* eng) {
    return eng && eng->df && eng->df->hybrid_mtp;
}

bool m5_df_should_use_mtp(M5Engine* eng, uint32_t slot) {
    if (!eng || !eng->df || !eng->df->hybrid_mtp || slot >= eng->df->ranges.size()) return false;
    return eng->df->ranges[slot].should_use_mtp();
}

void m5_df_observe_mtp(M5Engine* eng, uint32_t slot, uint32_t /*proposed*/, uint32_t accepted) {
    if (!eng || !eng->df || slot >= eng->df->ranges.size()) return;
    eng->df->ranges[slot].observe_mtp_cycle(accepted);
    eng->df->hybrid_mtp_cycles.fetch_add(1, std::memory_order_relaxed);
}

void m5_df_observe_tokens(M5Engine* eng, uint32_t slot, const int32_t* tokens, uint32_t count) {
    if (!eng || !eng->df || !tokens || !count || slot >= eng->df->ranges.size()) return;
    if (eng->cfg.vocab_size != V) return;
    eng->df->ranges[slot].observe_tokens(tokens, count);
}

M5DmtpMode m5_df_dmtp_mode(const M5Engine* eng) {
    return eng && eng->df ? eng->df->dmtp_mode : M5_DMTP_OFF;
}

bool m5_df_joint_head(const M5Engine* eng) {
    return eng && eng->df && eng->df->joint_head;
}

bool m5_df_dmtp_explicit(const M5Engine* eng) {
    return eng && eng->df && eng->df->dmtp_explicit;
}

void m5_df_note_dmtp_cycle(M5Engine* eng, bool agree, bool mtp_won, bool df2_won) {
    if (!eng || !eng->df) return;
    eng->df->dmtp_cycles.fetch_add(1, std::memory_order_relaxed);
    if (agree) eng->df->dmtp_t1_agree.fetch_add(1, std::memory_order_relaxed);
    if (mtp_won) eng->df->dmtp_t1_mtp_wins.fetch_add(1, std::memory_order_relaxed);
    if (df2_won) eng->df->dmtp_t1_df2_wins.fetch_add(1, std::memory_order_relaxed);
}

void m5_df_note_arbiter_regime(M5Engine* eng, m5_df::Regime regime) {
    if (!eng || !eng->df) return;
    if (regime == m5_df::Regime::MtpHighPredict)
        eng->df->arbiter_code_mtp_cycles.fetch_add(1, std::memory_order_relaxed);
    else if (regime == m5_df::Regime::MtpLowYield)
        eng->df->arbiter_low_yield_mtp_cycles.fetch_add(1, std::memory_order_relaxed);
    else if (regime == m5_df::Regime::ProbeDFlash)
        eng->df->arbiter_probe_cycles.fetch_add(1, std::memory_order_relaxed);
}

void m5_df_note_prefill_bypass(M5Engine* eng) {
    if (!eng || !eng->df) return;
    eng->df->prefill_c4_bypass_chunks.fetch_add(1, std::memory_order_relaxed);
}

M5DFlash2Stats m5_engine_dflash2_stats(const M5Engine* eng) {
    M5DFlash2Stats stats;
    if (!eng || !eng->df) return stats;
    const auto& df = *eng->df;
    stats.head = df.head.valid() ? "nvfp4" : "q2";
    stats.tap = tap_name(df.tap);
    stats.dmtp_mode = dmtp_mode_name(df.dmtp_mode);
    stats.screen_rows = df.screen_rows;
    stats.root_outside_screen = df.root_outside_screen.load(std::memory_order_relaxed);
    stats.tree_cycles = df.tree_cycles.load(std::memory_order_relaxed);
    stats.tree_alternate = df.tree_alternate.load(std::memory_order_relaxed);
    stats.hybrid_mtp_enabled = df.hybrid_mtp;
    stats.hybrid_mtp_cycles = df.hybrid_mtp_cycles.load(std::memory_order_relaxed);
    stats.hybrid_mtp_emitted = df.hybrid_mtp_emitted.load(std::memory_order_relaxed);
    stats.hybrid_switches = df.hybrid_switches.load(std::memory_order_relaxed);
    stats.df_cycle_ns = df.df_cycle_ns.load(std::memory_order_relaxed);
    stats.hybrid_mtp_ns = df.hybrid_mtp_ns.load(std::memory_order_relaxed);
    stats.deferred_commits = df.deferred_commits.load(std::memory_order_relaxed);
    stats.deferred_flushes = df.deferred_flushes.load(std::memory_order_relaxed);
    stats.dmtp_cycles = df.dmtp_cycles.load(std::memory_order_relaxed);
    stats.dmtp_t1_agree = df.dmtp_t1_agree.load(std::memory_order_relaxed);
    stats.dmtp_t1_mtp_wins = df.dmtp_t1_mtp_wins.load(std::memory_order_relaxed);
    stats.dmtp_t1_df2_wins = df.dmtp_t1_df2_wins.load(std::memory_order_relaxed);
    stats.arbiter_code_mtp_cycles = df.arbiter_code_mtp_cycles.load(std::memory_order_relaxed);
    stats.arbiter_low_yield_mtp_cycles = df.arbiter_low_yield_mtp_cycles.load(std::memory_order_relaxed);
    stats.arbiter_probe_cycles = df.arbiter_probe_cycles.load(std::memory_order_relaxed);
    stats.prefill_c4_bypass_chunks = df.prefill_c4_bypass_chunks.load(std::memory_order_relaxed);
    stats.cycles = df.cycles.load(std::memory_order_relaxed);
    stats.timed_proposals = df.timed_proposals.load(std::memory_order_relaxed);
    stats.proposal_gpu_ns = df.proposal_gpu_ns.load(std::memory_order_relaxed);
    stats.graph_replays = df.graph_replays.load(std::memory_order_relaxed);
    for (unsigned i = 0; i < MaxDepth; ++i) {
        stats.proposed_at[i] = df.proposed_at[i].load(std::memory_order_relaxed);
        stats.accepted_at[i] = df.accepted_at[i].load(std::memory_order_relaxed);
        stats.drafted += stats.proposed_at[i];
        stats.accepted += stats.accepted_at[i];
    }
    return stats;
}

// Every intermediate NextPost column has a unique producer. The last
// column is the final hidden state and follows the normal commit path.
__nv_bfloat16* m5_df_next_post_tap(const M5Engine* eng, uint32_t layer) {
    if (!eng->df || eng->df->tap != Tap::NextPost) return nullptr;
    for (unsigned i = 0; i + 1 < L; ++i)
        if (layer == eng->df->readouts[i]) return eng->df->taps + size_t(i) * H;
    return nullptr;
}

void m5_df_capture(M5Engine* eng, unsigned layer, unsigned rows, cudaStream_t stream) {
    for (unsigned i = 0; i + 1 < L; ++i) {
        if (layer == eng->df->readouts[i])
            capture_tap(eng, eng->layers[layer].read_logit, i, 0, rows, stream);
    }
}

static bool project_taps_to_cache(M5Engine* eng, M5DFlash2& df, unsigned slot,
                                  unsigned pos, const bf* tap_rows, unsigned rows, cudaStream_t st) {
    df.fc.run(tap_rows, df.x, rows, st);
    launch_rmsnorm_bf16(df.x, df.context_norm, df.normed, rows, H, 1.e-6f, st);
    for (unsigned l = 0; l < L; ++l) {
        const bool sliding = l + 1 < L;
        const auto seg = install_segment(pos, rows, sliding);
        const size_t base = slot * df.stride + l * Window;
        if (!df.cache.ensure_range_mapped((base + seg.offset) * KvRowBytes, seg.leading * KvRowBytes, st) ||
            (seg.count > seg.leading && !df.cache.ensure_range_mapped(
                base * KvRowBytes, (seg.count - seg.leading) * KvRowBytes, st))) return false;
        const auto& w = df.layer[l];
        w.kv.run(df.normed + size_t(rows - seg.count) * H, df.qkv, seg.count, st);
        install_kv(df.qkv, w.k_norm, static_cast<uint8_t*>(df.cache.data()), base,
                   seg.first, seg.count, sliding, st);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool m5_df_flush_pending(M5Engine* eng, uint32_t slot) {
    if (!eng || !eng->df) return true;
    auto& df = *eng->df;
    if (df.pending_count == 0u) return true;
    if (slot != UINT32_MAX && df.pending_slot != slot) return true;
    const unsigned p_slot = df.pending_slot;
    const unsigned p_pos  = df.pending_pos;
    const unsigned p_cnt  = df.pending_count;
    df.pending_slot  = UINT32_MAX;
    df.pending_count = 0u;
    if (!project_taps_to_cache(eng, df, p_slot, p_pos, df.pending_taps, p_cnt, eng->stream)) return false;
    df.deferred_flushes.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool m5_df_commit(M5Engine* eng, unsigned slot, unsigned pos, unsigned row, unsigned rows,
                  bool prepend_root, bool defer) {
    if (!rows || !eng->df) return true;
    if (slot >= eng->opts.max_batch || rows > eng->max_work_tokens || row > eng->max_work_tokens - rows ||
        rows > eng->opts.max_ctx || pos > eng->opts.max_ctx - rows) return false;
    auto& df = *eng->df;
    const auto st = eng->stream;
    if (prepend_root) {
        // The rejected sibling's final row is dead. Put the root there to
        // project the entire primary path in one FC and five KV projections.
        if (row != 3 || rows < 2 || rows > 5) return false;
        capture_tap(eng, eng->residual_readout_logit, L - 1, 0, 1, st);
        capture_tap(eng, eng->residual_readout_logit, L - 1, row + 1, rows - 1, st);
        if (cudaMemcpyAsync(df.taps + row * L * H, df.taps, L * H * sizeof(bf),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) return false;
    } else {
        capture_tap(eng, eng->residual_readout_logit, L - 1, row, rows, st);
    }

    // Wave 8 Deferred Batched Commit: during MTP cycles, buffer tap rows (30 KiB/tok) in a
    // 64-row (1.92 MiB) staging buffer and amortize the 44.2 MB fc + 5x kv projection across
    // up to 64 tokens (or flush automatically right before m5_df_draft).
    if (defer && df.defer_commit && !prepend_root && df.pending_taps && rows <= df.pending_cap) {
        if (df.pending_count > 0u) {
            if (df.pending_slot == slot && pos != df.pending_pos + df.pending_count) {
                df.pending_slot  = UINT32_MAX;
                df.pending_count = 0u;
            } else if (df.pending_slot != slot || df.pending_count + rows > df.pending_cap) {
                if (!m5_df_flush_pending(eng)) return false;
            }
        }
        if (df.pending_count == 0u) {
            df.pending_slot = slot;
            df.pending_pos  = pos;
        }
        if (cudaMemcpyAsync(df.pending_taps + size_t(df.pending_count) * L * H,
                            df.taps + size_t(row) * L * H,
                            size_t(rows) * L * H * sizeof(bf),
                            cudaMemcpyDeviceToDevice, st) != cudaSuccess) return false;
        df.pending_count += rows;
        df.ranges[slot].commit(pos, rows);
        df.deferred_commits.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    if (df.pending_count > 0u && df.pending_slot == slot) {
        if (pos == df.pending_pos + df.pending_count) {
            if (!m5_df_flush_pending(eng, slot)) return false;
        } else {
            df.pending_slot  = UINT32_MAX;
            df.pending_count = 0u;
        }
    }
    if (!project_taps_to_cache(eng, df, slot, pos, df.taps + size_t(row) * L * H, rows, st)) return false;
    df.ranges[slot].commit(pos, rows);
    return true;
}

bool m5_df_draft_dmtp(M5Engine* eng, unsigned slot, unsigned pos, int32_t anchor, unsigned kd,
                      int32_t* seq, float temperature, const float* uniforms,
                      float* q, float* inv_z, int32_t* argmax, bool tree,
                      const int32_t* d_t1_mtp, M5DmtpMode dmtp_mode, const bf* mtp_hidden) {
    if (mtp_hidden && (!m5_df_joint_head(eng) || q || d_t1_mtp || kd < 2 || kd > 7 ||
                       dmtp_mode == M5_DMTP_OFF || dmtp_mode == M5_DMTP_INJECT)) return false;
    if (tree && (q || kd != 7)) return false;
    if (!kd || kd > MaxDepth || !seq || unsigned(anchor) >= V || !m5_df_depth(eng, slot, pos) ||
        (q && (kd > 7 || !inv_z || !argmax || !uniforms))) return false;
    if (!m5_df_flush_pending(eng, slot)) return false;
    auto& df = *eng->df;
    const auto st = eng->stream;
    const bool seeded = (d_t1_mtp || mtp_hidden) && dmtp_mode != M5_DMTP_OFF;
    const bool use_dmtp_seed   = seeded && !tree && kd >= 2u;
    const bool use_dmtp_tree   = seeded && tree;
    const bool use_dmtp_inject = (use_dmtp_seed && dmtp_mode == M5_DMTP_INJECT);
    // A solo transaction always resolves its verifier before another draft.
    // The pinned parameter record cannot be overwritten by a concurrent slot.
    DraftParams& p = *df.host_params;
    p = {};
    p.ctx = {df.ranges[slot].begin, pos, slot * df.stride};
    p.anchor = anchor;
    p.kd = kd;
    p.tree = tree;
    p.adaptive_fork = tree && df.adaptive_fork;
    p.seq = seq;
    p.q = q;
    p.qp = (!q && df.qp && df.h_qp) ? df.qp : nullptr;
    p.t1_mtp_dev = (use_dmtp_seed || use_dmtp_tree) ? d_t1_mtp : nullptr;
    p.mtp_hidden = mtp_hidden;
    p.dmtp_seed = use_dmtp_seed;
    p.dmtp_tree = use_dmtp_tree;
    p.dmtp_inject = use_dmtp_inject;
    p.dmtp_skip_row0 = use_dmtp_seed && !mtp_hidden;
    if (q) {
        p.temperature = temperature;
        p.inv_z = inv_z;
        p.argmax = argmax;
        std::copy_n(uniforms, kd, p.u);
        // When dmtp_seed is active, row 0 of q was already populated by native MTP-1;
        // preserve q[0..V-1] and zero only rows 1..kd-1!
        const size_t q_start = use_dmtp_seed ? size_t(V) : 0u;
        const size_t q_rows  = use_dmtp_seed ? size_t(kd - 1u) : size_t(kd);
        if (q_rows > 0u &&
            cudaMemsetAsync(q + q_start, 0, q_rows * V * sizeof(float), st) != cudaSuccess) return false;
    }
    if (cudaMemcpyAsync(df.params, &p, sizeof(p), cudaMemcpyHostToDevice, st) != cudaSuccess) return false;
    const unsigned splits = fp8_attn_splits(pos - p.ctx.begin);
    const unsigned head = head_index(kd, tree, use_dmtp_seed, mtp_hidden != nullptr);
    const auto graph = df.graphs[splits == 8 ? 0 : splits == 32 ? 1 : 2][head];
    if (df.proposal_start && cudaEventRecord(df.proposal_start, st) != cudaSuccess) return false;
    if (graph) {
        if (cudaGraphLaunch(graph, st) != cudaSuccess) return false;
        df.graph_replays.fetch_add(1, std::memory_order_relaxed);
    } else if (!enqueue(eng, df, HeadSpecs[head].rows, splits, st, HeadSpecs[head].skip_first)) return false;
    if (df.proposal_end && cudaEventRecord(df.proposal_end, st) != cudaSuccess) return false;
    df.qp_valid = false;
    if (p.qp && df.h_qp) {
        const unsigned n_qp = tree ? 4u : std::min(kd, unsigned(MaxDepth));
        if (cudaMemcpyAsync(df.h_qp, df.qp, size_t(n_qp) * sizeof(float),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
        df.qp_valid = true;
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

bool m5_df_draft(M5Engine* eng, unsigned slot, unsigned pos, int32_t anchor, unsigned kd,
                 int32_t* seq, float temperature, const float* uniforms,
                 float* q, float* inv_z, int32_t* argmax, bool tree) {
    return m5_df_draft_dmtp(eng, slot, pos, anchor, kd, seq, temperature, uniforms,
                            q, inv_z, argmax, tree, nullptr, M5_DMTP_OFF);
}
