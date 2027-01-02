#pragma once

#include "m5_config.h"
#include "m5_safetensors.h"
#include "sparkles_json.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

namespace m5_df {
constexpr unsigned H = 3072, I = 12288, D = 128, Q = 24, KV = 8, V = 262144;
constexpr unsigned L = M5NanoSpec::DF2_TAPS, Block = 16, Window = 4096, Rank = 256, Top = 32;
constexpr unsigned Mask = 999, Groups = H / 16, Delta = 2 * 4 * Groups;
constexpr unsigned Taps[L] = {0, 10, 19, 29, 39};

// Screening works on contiguous blocks of 128 complete vocabulary rows.
// The lane unpacker reads bits [0,7] and [16,23] of each packed word.
struct Q2ScreenLayout {
#ifdef __CUDACC__
    __host__ __device__
#endif
    static constexpr unsigned boundary(unsigned part, unsigned groups, unsigned producers) {
        return part * groups / producers;
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    static constexpr uint32_t upper_bytes(uint32_t word) { return word >> 8; }
#ifdef __CUDACC__
    __host__ __device__
#endif
    static constexpr unsigned column(unsigned row, unsigned token) {
        return token ^ ((row / 2) * 8);
    }
    // Input is the bit representation of a finite, zero-canonicalized
    // score. Larger keys win, with smaller vocabulary IDs winning ties.
#ifdef __CUDACC__
    __host__ __device__
#endif
    static constexpr uint64_t key(uint32_t bits, uint32_t id) {
        const uint32_t order = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
        return (uint64_t(order) << 32) | uint32_t(~id);
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    static constexpr bool drain(unsigned pending, bool last_group) {
        return pending == Top || (last_group && pending != 0);
    }
};

// Retain the BF16 split-K reference plan for the standalone attention parity suite.
constexpr unsigned AttnChunk = 256, AttnMaxSplit = 32;

// First visible context position of a block row at absolute position p. Sliding layers keep
// the last Window positions; the full-attention layer sees the whole committed range.
#ifdef __CUDACC__
__host__ __device__
#endif
inline unsigned attn_first(bool sliding, unsigned begin, unsigned p) {
    if (!sliding || p + 1 <= Window) return begin;
    const unsigned w = p + 1 - Window;
    return begin > w ? begin : w;
}

// Number of key splits for a CTA range of `keys` keys (context + 16 noise keys).
inline unsigned attn_splits(unsigned keys) {
    const unsigned s = (keys + AttnChunk - 1) / AttnChunk;
    return s < 1 ? 1 : (s > AttnMaxSplit ? AttnMaxSplit : s);
}

constexpr unsigned MaxDepth = Block - 1, DraftVocab = V;

enum class Tap { NextPre, NextPost, FinalPre, FinalPost };

inline bool parse_tap(const std::string& value, Tap& tap) {
    // Wave 6: default to exact trained block_readout contract (next_post: layers.{2,13,22,32} d_x_norm + d_final_hidden).
    // Preserve the two Wave 2 spellings and final_post for diagnostics.
    if (value.empty() || value == "next_post" || value == "post") tap = Tap::NextPost;
    else if (value == "next_pre" || value == "pre") tap = Tap::NextPre;
    else if (value == "final_pre") tap = Tap::FinalPre;
    else if (value == "final_post") tap = Tap::FinalPost;
    else return false;
    return true;
}

inline const char* tap_name(Tap tap) {
    switch (tap) {
        case Tap::NextPre: return "next_pre";
        case Tap::NextPost: return "next_post";
        case Tap::FinalPre: return "final_pre";
        case Tap::FinalPost: return "final_post";
    }
    return "invalid";
}

inline bool parse_depth(const std::string& value, unsigned& result) {
    if (value.empty() || value.size() > 2 || value.find_first_not_of("0123456789") != std::string::npos)
        return false;
    unsigned depth = 0;
    for (char c : value) depth = depth * 10 + unsigned(c - '0');
    if (depth > MaxDepth) return false;
    result = depth;
    return true;
}

inline const char* dmtp_mode_name(M5DmtpMode mode) {
    switch (mode) {
        case M5_DMTP_OFF:    return "off";
        case M5_DMTP_SEED:   return "seed";
        case M5_DMTP_TREE:   return "tree";
        case M5_DMTP_INJECT: return "inject";
    }
    return "off";
}

inline bool parse_dmtp_mode(const std::string& value, M5DmtpMode& mode) {
    if (value.empty() || value == "1" || value == "true" || value == "TRUE" || value == "on" ||
        value == "tree" || value == "auto") {
        mode = M5_DMTP_TREE;
    } else if (value == "0" || value == "false" || value == "FALSE" || value == "off") {
        mode = M5_DMTP_OFF;
    } else if (value == "seed") {
        mode = M5_DMTP_SEED;
    } else if (value == "inject") {
        mode = M5_DMTP_INJECT;
    } else {
        return false;
    }
    return true;
}

// Resolve DMTP mode from env unless explicitly set on CLI.
// Default ON (M5_DMTP_TREE -> dual-root Tree8 when tree active, dmtp-seed when linear).
inline bool apply_dmtp_override(M5RuntimeOptions& opts, bool explicit_mode, std::string& err) {
    if (opts.dflash2_dir.empty()) return true;
    if (!explicit_mode) {
        const char* dmtp_env = std::getenv("SPARKLES_M5_DMTP");
        const char* inj_env  = std::getenv("SPARKLES_M5_DMTP_INJECT");
        if (dmtp_env && *dmtp_env) {
            if (!parse_dmtp_mode(dmtp_env, opts.dmtp_mode)) {
                err = "SPARKLES_M5_DMTP expects off|0|seed|tree|inject";
                return false;
            }
        } else if (inj_env && *inj_env &&
                   std::strcmp(inj_env, "0") != 0 && std::strcmp(inj_env, "false") != 0 &&
                   std::strcmp(inj_env, "FALSE") != 0 && std::strcmp(inj_env, "off") != 0) {
            opts.dmtp_mode = M5_DMTP_INJECT;
        }
    }
    return true;
}

// Maximum concurrent active serving slots that install DFlash-2 prefill taps (default 1: C1 only).
// At C>=2 (e.g. 100K C4 / C8), server decode runs batched MTP so skipping unused prefill tap
// commits eliminates 4x100K fc+5xKV projections & VmmSlab pages.
inline unsigned df2_max_batch_env() {
    const char* v = std::getenv("SPARKLES_M5_DF2_MAX_BATCH");
    if (!v || !*v) return 1u;
    char* endp = nullptr;
    const unsigned long parsed = std::strtoul(v, &endp, 10);
    if (!endp || endp == v) return 1u;
    return parsed > 64ul ? 64u : unsigned(parsed);
}

inline bool code_mtp_env_enabled() {
    const char* v = std::getenv("SPARKLES_M5_DF2_CODE_MTP");
    if (!v || !*v) return true;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0;
}

inline unsigned probe_interval_env() {
    const char* v = std::getenv("SPARKLES_M5_DF2_PROBE_INT");
    if (!v || !*v) return 32u;
    char* endp = nullptr;
    const unsigned long parsed = std::strtoul(v, &endp, 10);
    if (!endp || endp == v || parsed < 8ul) return 32u;
    return parsed > 128ul ? 128u : unsigned(parsed);
}

// Default-ON deep-context linear DFlash-2 preference (>= 16K sparse ctx):
// Tree8 at 100K sparse executes two 4-row 100K SDSA indexer scans (24 scans/step) and
// caps emission at 4 tokens; Linear6/Linear8 shares one 100K indexer scan (12 scans/step)
// and unlocks d in {3, 5, 7} (100% EXACT_512 bit-exact, zero impact below 16K).
inline constexpr unsigned SparseLinearMinPos = 16384u;

inline bool sparse_linear_env_enabled() {
    const char* v = std::getenv("SPARKLES_M5_DF2_SPARSE_LINEAR");
    if (!v || !*v) return true;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0;
}

inline bool prefer_sparse_linear_df2(bool sparse_ctx, uint32_t pre_pos,
                                     bool env_enabled = sparse_linear_env_enabled()) noexcept {
    return sparse_ctx && pre_pos >= SparseLinearMinPos && env_enabled;
}

// B==1 MTP deep-probe round cost ratio T_round(kd)/T_round(3):
// Dense preserves exact Wave 14B+15D ratios; sparse reflects sequential 100K MTP SDSA passes
// and the K=4 (M_TILES=1) -> K=6/8 (M_TILES=2) grouped-indexer cliff.
inline float mtp_b1_deep_cost_ratio(bool is_nvfp4, bool sparse_ctx, uint32_t kd) noexcept {
    if (kd <= 5u) {
        if (sparse_ctx) return is_nvfp4 ? 1.42f : 1.36f;
        return is_nvfp4 ? 1.263f : 1.212f;
    }
    if (sparse_ctx) return is_nvfp4 ? 1.68f : 1.58f;
    return is_nvfp4 ? 1.459f : 1.347f;
}

// Tier-1 MTP-3 + Suffix tail-extension mid-cycle sync gate & miss backoff:
// Prevents unconditional per-step cudaStreamSynchronize() stalls on prose and 100K sparse
// streams where suffix tails almost never qualify.
inline bool tier1_ext_probe_eligible(bool sparse_ctx, uint32_t spec_rounds, float pb_cur,
                                     uint32_t cooldown, bool has_repeat, size_t suffix_size) noexcept {
    return !sparse_ctx && spec_rounds >= 4u && pb_cur >= 0.72f &&
           cooldown == 0u && has_repeat && suffix_size >= 16u;
}

inline void tier1_ext_record_miss(uint32_t& cooldown, uint32_t& backoff) noexcept {
    const uint32_t cur = std::max(8u, backoff);
    cooldown = cur;
    backoff  = std::min(64u, cur * 2u);
}

// Auto DMTP skips sparse long contexts (where 100K Sparse DSA MTP-1 competes with
// O(window) DFlash-2), arbiter probes (avoid distorting ProbeDFlash), and non-greedy
// auto cycles (stochastic cannot use the zero-scan joint head). Explicit DMTP modes
// bypass the auto filter while still avoiding probes.
inline bool seed_cycle(bool auto_mode, bool sparse_ctx, bool probing, bool greedy) {
    if (probing) return false;
    return !auto_mode || (greedy && !sparse_ctx);
}

// The linear seed replaces the first prediction. A fork needs both roots,
// so the MTP readout occupies the first row after the four DF2 predictions.
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr unsigned seed_row(bool tree) { return tree ? 4u : 0u; }

struct HeadSpec {
    unsigned rows;
    bool skip_first;
};
constexpr HeadSpec HeadSpecs[] = {
    {4, false}, {7, false}, {MaxDepth, false},
    {3, true},  {6, true},  {MaxDepth - 1, true},
    {5, false}
};
constexpr unsigned head_index(unsigned depth, bool tree, bool seed, bool joint) {
    if (tree) return joint ? 6u : 0u;
    if (seed && !joint) {
        return (depth <= 4u ? 0u : depth <= 7u ? 1u : 2u) + 3u;
    }
    return depth <= 4u ? 0u : depth == 5u ? 6u : depth <= 7u ? 1u : 2u;
}

// Host+device model of DMTP-Tree8 root/fork layout resolution (mirrors select_path on GPU).
// Returns whether dual-root mode was taken (T1_mtp != T1_df2) and fills fork_out in {0,1,2}.
struct DmtpTreePlan {
    bool dual_root = false;
    unsigned fork = 0u;

#ifdef __CUDACC__
    __host__ __device__
#endif
    static DmtpTreePlan resolve(int32_t t1_mtp, int32_t t1_df2, bool adaptive_fork,
                                float g0, float g1, float g2) {
        const bool valid_mtp = (t1_mtp >= 0 && unsigned(t1_mtp) < V);
        if (valid_mtp && t1_mtp != t1_df2) {
            return {true, 0u};
        }
        if (!adaptive_fork) return {false, 0u};
        // Both MTP-1 and DFlash-2 agreed on T1 (or fallback): when agreed, forbid wasted j=0
        // fork and allocate the alternate branch to deeper position j in {1, 2}.
        if (valid_mtp) {
            return {false, g2 > g1 ? 2u : 1u};
        }
        return {false, g2 > (g0 > g1 ? g0 : g1) ? 2u : (g1 > g0 ? 1u : 0u)};
    }
};

// Pure host+device math verifier for hybrid Leviathan rejection sampling where depth 0 comes
// from native MTP-1 (support [0, V_mtp), unnormalized q0 * inv_zq0) and depths 1..kd-1 come
// from DFlash-2 conditional selector (support [0, V), normalized top-32 q_d with inv_zq = 1).
#ifdef __CUDACC__
__host__ __device__
#endif
inline float hybrid_leviathan_accept_prob(float p_x, float q_x) {
    if (q_x <= 0.0f) return p_x > 0.0f ? 1.0f : 0.0f;
    const float r = p_x / q_x;
    return r < 1.0f ? r : 1.0f;
}

// A fixed CLI value, including 0, takes precedence over the environment.
inline bool apply_depth_override(M5RuntimeOptions& opts, bool explicit_depth, std::string& err) {
    const char* value = std::getenv("SPARKLES_M5_DF2_DEPTH");
    if (explicit_depth || opts.dflash2_dir.empty() || !value || !*value) return true;
    if (parse_depth(value, opts.dflash2_draft_len)) return true;
    err = "SPARKLES_M5_DF2_DEPTH must be in [0..15]";
    return false;
}

inline bool nano_options(M5RuntimeOptions& opts, bool has_vision) {
    if (opts.dense_mode == M5_DENSE_AUTO) opts.dense_mode = M5_DENSE_FP8;
    return (opts.dense_mode == M5_DENSE_FP8 || opts.dense_mode == M5_DENSE_BF16) &&
           !opts.quantize_experts_nvfp4 && opts.enable_vision && has_vision && !opts.vision_fp8;
}

// Validate user choices before the server temporarily defers its MTP and
// Q2 allocations for KV pool sizing. The loader also checks actual formats.
inline bool validate_options(const M5RuntimeOptions& opts, std::string& err) {
    const bool draft = !opts.dflash2_dir.empty();
    const bool native = opts.dense_mode == M5_DENSE_FP8 || opts.dense_mode == M5_DENSE_BF16;
    if (!draft && (opts.dflash2_draft_len || opts.dflash2_profile || opts.dflash2_tree))
        err = "DFlash-2 options require --dflash2";
    else if (opts.dflash2_tree && (opts.dflash2_draft_len || !opts.use_lm_head_q2))
        err = "--dflash2-tree requires Q2 greedy verification and adaptive depth";
    else if (draft && (!opts.use_mtp || !opts.mtp_depth))
        err = "DFlash-2 requires the speculative verifier (--mtp-depth 1..7)";
    else if (draft && opts.dense_mode == M5_DENSE_NVFP4)
        err = "DFlash-2 requires a native fp8 or bf16 target";
    else if ((native || draft) && opts.quantize_experts_nvfp4)
        err = "native targets reject --experts-nvfp4";
    else if (opts.dflash2_draft_len > MaxDepth)
        err = "--dflash2-draft-len must be in [0..15]";
    else
        err.clear();
    return err.empty();
}

// The verifier checkpoints every other input for K=16. Always reserve room
// for the entire graph, even if an explicit depth uses only its first rows.
inline unsigned bounded_depth(unsigned requested, unsigned max_emit, unsigned available, bool q2_greedy) {
    if (max_emit < 2) return 0;
    const unsigned cap = q2_greedy && available >= MaxDepth ? MaxDepth : 7u;
    return std::min({requested, max_emit - 1, available, cap});
}

// Snap adaptive non-tree DFlash-2 depth to the pre-warmed B=1 verify graph set
// so page/max_emit tails never trigger lazy K=5 or K=7 captures.
inline unsigned snap_adaptive_df2_depth(unsigned kd) {
    if (kd == 4u) return 3u;
    if (kd == 6u) return 5u;
    return kd;
}

inline unsigned verify_width(unsigned proposed) {
    return proposed > 7 ? Block : proposed + 1;
}

// Keep the bonus in the final stage. Five rows split as 3+2 so
// a context/page boundary never requires a one-row verification graph.
inline unsigned stage_width(unsigned left) { return left == 5 ? 3 : std::min(left, 4u); }

struct TreePath {
    bool alternate;
    unsigned depth() const { return alternate ? 3u : 4u; }
    unsigned physical(unsigned logical) const { return logical && !alternate ? logical + 3u : logical; }

    // Compare siblings only at the first divergence (supports adaptive fork j in {0,1,2}).
    // An earlier miss invalidates both continuations. Never use a post-miss prediction.
    // Compact host IDs only. GPU taps and GDP checkpoints stay in physical order.
    static TreePath select(int32_t* proposal, int32_t* target) {
        TreePath path{false};
        for (unsigned i = 0; i < 3; ++i) {
            const int32_t next = target[path.physical(i)];
            if (next != proposal[4 + i]) {
                path.alternate = (next == proposal[1 + i]);
                break;
            }
            if (next != proposal[1 + i]) break;
        }
        if (!path.alternate) {
            for (unsigned i = 1; i <= 4; ++i) {
                proposal[i] = proposal[i + 3];
                target[i] = target[i + 3];
            }
        }
        return path;
    }
};

// Env switch for lossless per-cycle MTP <-> DFlash-2 arbiter (default ON).
// Set SPARKLES_M5_DF2_HYBRID_MTP=0/false/off to force pure DFlash-2 for diagnostics.
inline bool hybrid_mtp_env_enabled() {
    const char* v = std::getenv("SPARKLES_M5_DF2_HYBRID_MTP");
    if (!v || !*v) return true;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0;
}

inline bool hybrid_mode(const char* setting, unsigned fixed_depth, bool& enabled) {
    if (setting && *setting &&
        std::strcmp(setting, "0") != 0 && std::strcmp(setting, "1") != 0 &&
        std::strcmp(setting, "false") != 0 && std::strcmp(setting, "FALSE") != 0 &&
        std::strcmp(setting, "off") != 0 && std::strcmp(setting, "true") != 0 &&
        std::strcmp(setting, "TRUE") != 0 && std::strcmp(setting, "on") != 0) return false;
    const bool env_on = !setting || !*setting ||
        (std::strcmp(setting, "0") != 0 && std::strcmp(setting, "false") != 0 &&
         std::strcmp(setting, "FALSE") != 0 && std::strcmp(setting, "off") != 0);
    enabled = !fixed_depth && env_on;
    return true;
}

enum class Proposer : uint8_t { None, DFlash, Mtp };

enum class Regime : uint8_t {
    DFlash         = 0u, /* Normal DFlash-2 / dmtp operation */
    MtpThink       = 1u, /* Inside [THINK] (34) ... [/THINK] (35) */
    MtpLowYield    = 2u, /* Low DFlash yield (< 2.25 tok/cyc after >= 8 samples) */
    MtpHighPredict = 3u, /* High-predictability code/JSON where MTP-3/5/7 + Suffix wins */
    ProbeDFlash    = 4u  /* Periodic 2-cycle DFlash/dmtp probe */
};

// Wave 11+13 ArbiterV2 + PlusTen-AI P3341 Statistical SE Evidence Gate:
//   1. Reasoning gate: instant switch to MTP on [THINK] (34), instant return to DFlash/dmtp on [/THINK] (35) (0% tax).
//   2. High-predictability / Code gate: enters MtpHighPredict on suffix_hot or sustained high acceptance
//      (df_acc >= 0.86 & full_streak >= 3 after >= 6 samples), and NEVER evicts MTP during hot bursts!
//   3. Low-yield & Live tok/ms Hysteresis + P3341 Heavy-Tail Standard-Error Gate (Apache-2.0, PlusTen-AI):
//      - Escapes DFlash to MtpLowYield if yield < 2.25 after >= 8 samples.
//      - Fast entropy escape: 2 consecutive low-yield MTP cycles (emitted <= 2) return to DFlash/dmtp.
//      - Periodic probe every probe_int (32 -> 64 -> 128 exponential backoff) runs at least ProbeCycles (2)
//        rounds; aborts immediately at 2 rounds if behind MTP, switches immediately if ahead by
//        Hysteresis (3%) + z_to_df * SE, and adaptively extends up to ProbeMaxCycles (6) ONLY while
//        the probed DFlash looks ahead on noisy/heavy-tailed samples without yet clearing SE.
struct Arbiter {
    static constexpr int32_t  Open           = 34;
    static constexpr int32_t  Close          = 35;
    static constexpr unsigned MinDwell       = 8u;
    static constexpr unsigned ProbeCycles    = 2u;
    static constexpr unsigned ProbeMaxCycles = 6u;
    static constexpr unsigned ProbeInit      = 32u;
    static constexpr unsigned ProbeMax       = 128u;
    static constexpr float    Hysteresis     = 1.03f;
    static constexpr float    TpsAlpha       = 0.20f;
    static constexpr float    StatDecay      = 31.0f / 32.0f;
    static constexpr float    StatPriorK0    = 2.0f;
    static constexpr float    StatSigma0Rel  = 0.04f;
    static constexpr float    StatZToDf      = 1.5f;
    static constexpr float    LowYieldTh     = 2.25f;
    static constexpr float    HighAccTh      = 0.86f;

    Regime   regime         = Regime::DFlash;
    Regime   probe_origin   = Regime::MtpHighPredict;
    bool     thinking       = false;
    bool     code_mtp_en    = true;
    unsigned samples        = 0u;
    unsigned dwell          = 0u;
    unsigned probe_rem      = 0u;
    unsigned probe_done     = 0u;
    unsigned probe_base     = ProbeInit;
    unsigned probe_int      = ProbeInit;
    unsigned full_streak    = 0u;
    unsigned low_mtp_streak = 0u;
    float    yield          = 2.75f;
    float    df_acc         = 0.65f;
    float    ema_df_tps     = 0.0f;
    float    ema_mtp_tps    = 0.0f;
    float    probe_tps_sum  = 0.0f;
    float    probe_tps2_sum = 0.0f;
    unsigned probe_obs      = 0u;
    // P3341 decayed second-moment accumulators for SE-gated switching
    float    mtp_wn         = 0.0f;
    float    mtp_wt         = 0.0f;
    float    mtp_wq         = 0.0f;

    void configure(bool enable_code_mtp, unsigned base_probe_int) {
        code_mtp_en = enable_code_mtp;
        probe_base  = std::min(ProbeMax, std::max(MinDwell, base_probe_int));
        probe_int   = probe_base;
    }

    void reset_for_dflash(bool keep_tps = false) {
        const bool keep_code  = code_mtp_en;
        const unsigned pbase  = probe_base;
        const float prev_df   = ema_df_tps;
        const float prev_mtp  = ema_mtp_tps;
        const float prev_wn   = mtp_wn;
        const float prev_wt   = mtp_wt;
        const float prev_wq   = mtp_wq;
        *this                 = {};
        code_mtp_en           = keep_code;
        probe_base            = pbase;
        probe_int             = pbase;
        if (keep_tps) {
            ema_df_tps  = prev_df;
            ema_mtp_tps = prev_mtp;
            mtp_wn      = prev_wn;
            mtp_wt      = prev_wt;
            mtp_wq      = prev_wq;
        }
    }

    void marker(int32_t token) {
        if (token != Open && token != Close) return;
        reset_for_dflash(false);
        if (token == Open) {
            thinking = true;
            regime   = Regime::MtpThink;
        }
    }

    void prompt(const int32_t* tokens, unsigned count) {
        if (!tokens) return;
        while (count) {
            const int32_t token = tokens[--count];
            if (token == Open || token == Close) {
                marker(token);
                break;
            }
        }
    }

    bool use_mtp() const {
        return thinking || regime == Regime::MtpThink ||
               regime == Regime::MtpLowYield || regime == Regime::MtpHighPredict;
    }

    bool is_probing() const { return !thinking && regime == Regime::ProbeDFlash; }

    void observe_timed(bool used_df, unsigned proposed, unsigned accepted, unsigned emitted,
                       float dt_ms, bool complete, bool suffix_hot = false,
                       bool sparse_ctx = false) {
        if (!complete || thinking || regime == Regime::MtpThink) return;
        const float tps = (dt_ms > 1.e-4f) ? (float(emitted) / dt_ms) : 0.0f;
        auto update_ema = [](float& ema, float v) {
            if (v > 0.0f) ema = (ema <= 0.0f) ? v : (ema + TpsAlpha * (v - ema));
        };
        auto update_mtp_stats = [&](float v) {
            if (v > 0.0f) {
                mtp_wn = mtp_wn * StatDecay + 1.0f;
                mtp_wt = mtp_wt * StatDecay + v;
                mtp_wq = mtp_wq * StatDecay + v * v;
            }
        };

        if (regime == Regime::DFlash) {
            if (!used_df) {
                update_ema(ema_mtp_tps, tps);
                update_mtp_stats(tps);
                if (code_mtp_en && suffix_hot) {
                    regime         = Regime::MtpHighPredict;
                    dwell          = 0u;
                    low_mtp_streak = 0u;
                    full_streak    = 0u;
                    probe_int      = probe_base;
                }
                return;
            }
            yield += (float(emitted) - yield) * 0.125f;
            const float acc_rate = (proposed > 0u) ? (float(accepted) / float(proposed)) : 0.0f;
            if (proposed > 0u) df_acc += (acc_rate - df_acc) * 0.20f;
            update_ema(ema_df_tps, tps);
            const bool hot_df = (proposed >= 3u) &&
                                (accepted >= proposed || (proposed >= 4u && acc_rate >= HighAccTh));
            full_streak = hot_df ? (full_streak + 1u) : 0u;
            ++samples;
            // Wave 12: On sparse long contexts (> index_topk), O(window) DFlash-2 at high
            // acceptance beats 5-7 sequential 100K MTP Sparse DSA passes; do not speculatively
            // enter MtpHighPredict unless suffix_hot or measured MTP tok/ms clearly beats DF2.
            const bool allow_high_pred = !sparse_ctx || suffix_hot ||
                (ema_mtp_tps > 0.0f && ema_df_tps > 0.0f && ema_mtp_tps > ema_df_tps * Hysteresis);
            if (samples >= 8u && yield < LowYieldTh) {
                regime         = Regime::MtpLowYield;
                dwell          = 0u;
                low_mtp_streak = 0u;
                full_streak    = 0u;
                probe_int      = probe_base;
            } else if (code_mtp_en && allow_high_pred &&
                       (suffix_hot || (samples >= 6u && df_acc >= HighAccTh && full_streak >= 3u))) {
                // If we already have fresh measurements showing DFlash beating MTP by >3%,
                // require suffix_hot or an extended hot streak before switching back.
                const bool df_clearly_faster =
                    (ema_df_tps > 0.0f && ema_mtp_tps > 0.0f && ema_df_tps > ema_mtp_tps * Hysteresis);
                if (!df_clearly_faster || suffix_hot || full_streak >= 6u) {
                    regime         = Regime::MtpHighPredict;
                    dwell          = 0u;
                    low_mtp_streak = 0u;
                    full_streak    = 0u;
                    probe_int      = probe_base;
                }
            }
            return;
        }

        if (regime == Regime::MtpHighPredict || regime == Regime::MtpLowYield) {
            if (used_df) return;
            update_ema(ema_mtp_tps, tps);
            update_mtp_stats(tps);
            ++dwell;
            // NEVER evict MTP during hot bursts (emitted >= 4).
            // Fast entropy escape: 2 consecutive low-yield MTP cycles (emitted <= 2).
            low_mtp_streak = (emitted <= 2u) ? (low_mtp_streak + 1u) : 0u;
            if (regime == Regime::MtpHighPredict && low_mtp_streak >= 2u) {
                reset_for_dflash(/*keep_tps=*/true);
                return;
            }
            if (regime == Regime::MtpLowYield && low_mtp_streak >= 2u && dwell >= MinDwell) {
                probe_origin   = regime;
                regime         = Regime::ProbeDFlash;
                probe_rem      = ProbeCycles;
                probe_done     = 0u;
                probe_tps_sum  = 0.0f;
                probe_tps2_sum = 0.0f;
                probe_obs      = 0u;
                low_mtp_streak = 0u;
                return;
            }
            if (dwell >= std::max(MinDwell, probe_int)) {
                probe_origin   = regime;
                regime         = Regime::ProbeDFlash;
                probe_rem      = ProbeCycles;
                probe_done     = 0u;
                probe_tps_sum  = 0.0f;
                probe_tps2_sum = 0.0f;
                probe_obs      = 0u;
            }
            return;
        }

        if (regime == Regime::ProbeDFlash) {
            if (!used_df) return;
            yield += (float(emitted) - yield) * 0.125f;
            const float acc_rate = (proposed > 0u) ? (float(accepted) / float(proposed)) : 0.0f;
            if (proposed > 0u) df_acc += (acc_rate - df_acc) * 0.20f;
            update_ema(ema_df_tps, tps);
            ++probe_done;
            if (tps > 0.0f) {
                probe_tps_sum  += tps;
                probe_tps2_sum += tps * tps;
                ++probe_obs;
            }
            if (probe_rem > 0u) --probe_rem;
            if (probe_rem == 0u) {
                const float probe_df_tps = (probe_obs > 0u) ? (probe_tps_sum / float(probe_obs)) : ema_df_tps;
                bool keep_dflash = false;
                if (probe_df_tps > 0.0f && ema_mtp_tps > 0.0f) {
                    const float gap = probe_df_tps - ema_mtp_tps * Hysteresis;
                    // PlusTen-AI P3341 SE gate: compute combined SE of probe_df_tps and ema_mtp_tps.
                    const float n_df   = float(probe_obs > 0u ? probe_obs : 1u);
                    const float var0   = (StatSigma0Rel * ema_mtp_tps) * (StatSigma0Rel * ema_mtp_tps);
                    const float vs_df  = (probe_obs >= 2u)
                        ? std::max(0.0f, probe_tps2_sum / n_df - probe_df_tps * probe_df_tps)
                        : 0.0f;
                    const float var_df = (n_df * vs_df + StatPriorK0 * var0) / (n_df + StatPriorK0) / n_df;
                    float var_mtp = var0 * 0.25f;
                    if (mtp_wn >= 1.0f) {
                        const float m_mtp  = mtp_wt / mtp_wn;
                        const float vs_mtp = std::max(0.0f, mtp_wq / mtp_wn - m_mtp * m_mtp);
                        var_mtp = (mtp_wn * vs_mtp + StatPriorK0 * var0) / (mtp_wn + StatPriorK0) / mtp_wn;
                    }
                    const float sd = std::sqrt(var_df + var_mtp);
                    if (gap > StatZToDf * sd) {
                        keep_dflash = true;
                    } else if (gap > 0.0f && probe_done < ProbeMaxCycles) {
                        // Probed DFlash looks ahead but noisy/heavy-tailed: extend 1 round (up to ProbeMaxCycles).
                        probe_rem = 1u;
                        return;
                    } else {
                        keep_dflash = false;
                    }
                } else {
                    keep_dflash = (yield >= LowYieldTh) &&
                                  !(probe_origin == Regime::MtpHighPredict && df_acc >= HighAccTh);
                }
                if (keep_dflash) {
                    regime         = Regime::DFlash;
                    samples        = probe_done;
                    dwell          = 0u;
                    full_streak    = 0u;
                    low_mtp_streak = 0u;
                    probe_int      = probe_base;
                } else {
                    regime         = probe_origin;
                    dwell          = 0u;
                    low_mtp_streak = 0u;
                    probe_int      = std::min(ProbeMax, probe_int * 2u);
                }
            }
        }
    }

    // Legacy untimed helper (preserves source compatibility with existing callers/tests).
    void observe(bool df, unsigned emitted, bool complete) {
        const unsigned acc = emitted > 0u ? (emitted - 1u) : 0u;
        observe_timed(df, 0u, acc, emitted, 0.0f, complete, false);
    }
};

// Tokens the MTP root added to one verified Tree8, against the tree DFlash-2 would have
// built alone. Takes the raw physical rows, before TreePath::select compacts them.
// `runner` is DFlash-2's own second root, or -1 when it would have forked deeper.
inline float dmtp_root_gain(const int32_t* seq, const int32_t* target, int32_t runner) {
    // Rows that were never verified are priced with History's survival prior.
    constexpr float FourthRow = .8f, SecondRoot = 2.3f;
    int32_t s[8], t[8];
    std::copy_n(seq, 8, s);
    std::copy_n(target, 8, t);
    const unsigned depth = TreePath::select(s, t).depth();
    unsigned accepted = 0;
    while (accepted < depth && t[accepted] == s[accepted + 1]) ++accepted;

    const int32_t want = target[0], df = seq[1], mtp = seq[4];
    if (!accepted) return want == runner ? -SecondRoot : 0.f;
    if (mtp != df) {
        if (want == mtp) return float(accepted - (runner == mtp ? std::min(accepted, 3u) : 0u));
        return accepted == 3 ? -FourthRow : 0.f;
    }
    if (runner < 0) return 0.f;
    unsigned fork = 1; // agreement never forks at the root
    while (fork < 2 && seq[1 + fork] == seq[4 + fork]) ++fork;
    return depth == 3 && accepted > fork ? float(accepted - fork) : 0.f;
}

// Runs the MTP-1 pass ahead of DFlash-2 only while it pays for itself.
// The gain is a counterfactual on the same Tree8 cycle (against DF2's own second root),
// and the cost is the live time difference between neighbouring cycles with and without
// the pass (automatically pricing Astra's cheaper joint head vs full pass!).
struct DmtpGate {
    static constexpr unsigned Trial = 8, Hold = 32, RestMin = 32, RestMax = 256;
    float gain = .25f, cost = 1.2f;     // tokens and ms per joint MTP pass: optimistic priors
    float tokens = 2.7f, ms = 40.f;     // recent stream averages
    float last_ms = 0.f;
    unsigned seen = 8, left = 2 * Trial - 1, rest = RestMin;
    bool on = true, trial = true, last_ran = false;

    // Trials alternate. A paying pass still skips one cycle per Hold to keep its cost fresh.
    bool want() const { return on && (trial ? left % 2 : left) != 0; }

    void observe(bool ran, float added, float emitted, float dt_ms) {
        if (last_ms > 0.f && ran != last_ran) {
            const float delta = ran ? dt_ms - last_ms : last_ms - dt_ms;
            cost += (std::min(std::max(delta, -2.f), 8.f) - cost) / 8.f;
        }
        last_ms = dt_ms;
        last_ran = ran;
        tokens += (emitted - tokens) / 16.f;
        ms += (dt_ms - ms) / 16.f;
        if (ran) {
            seen = std::min(seen + 1u, 128u);
            gain += (added - gain) / float(seen);
        }
        if (left) { --left; return; }
        if (!on) { start_trial(Trial); return; }
        trial = false;
        on = gain * ms >= cost * tokens;
        left = on ? Hold - 1 : rest;
        rest = on ? RestMin : std::min(2 * rest, RestMax);
    }

    // New prompt or [/THINK] exit: discount what the previous segment taught and test again at once.
    // A trial already running continues, or short replies would never reach a verdict.
    void new_context() {
        seen = std::min(seen, 16u);
        rest = RestMin;
        if (!trial) start_trial(2 * Trial);
    }

private:
    void start_trial(unsigned cycles) {
        on = trial = true;
        left = cycles - 1;
    }
};

// PlusTen-AI Apache-2.0 P3342 (dfl_conf32) + dfl_len.h expected-tokens/ms depth selector
// and P813 tree.cc marginal side-value guard (kSideScale = 0.37f, kTreeFixMs = 0.75f).
struct DflLenCost {
    static constexpr float kSideScale = 0.37f;
    static constexpr float kTreeFixMs = 0.75f;
    // Calibrated GB10 full-round ms for d in {3, 5, 7} (FP8 default vs Strict BF16,
    // dense vs deep sparse where the single 100K SDSA scan amortizes across K=4/6/8).
    float ms3 = 29.2f;
    float ms5 = 32.0f;
    float ms7 = 34.4f;

    static constexpr DflLenCost for_mode(bool bf16_mode, bool sparse_ctx = false) noexcept {
        if (sparse_ctx) {
            return bf16_mode ? DflLenCost{41.0f, 43.2f, 45.6f} : DflLenCost{33.5f, 35.2f, 37.2f};
        }
        return bf16_mode ? DflLenCost{36.5f, 39.2f, 42.0f} : DflLenCost{29.2f, 32.0f, 34.4f};
    }

    // Choose optimal snapped depth d in {3, 5, 7} from calibrated conditional survival/conf product.
    unsigned pick_depth(const float* survival, const float* conf_ema, bool have_conf) const noexcept {
        float reach = 1.0f;
        float e[8]{};
        e[0] = 1.0f;
        for (unsigned j = 0u; j < 7u; ++j) {
            const float sj = std::min(1.0f, std::max(0.0f, survival[j]));
            // Blend realized survival with dfl_conf32 (capped by conditional acceptance rate)
            // so sudden confidence drops pull depth down quickly while preserving empirical calibration.
            float eff_j = sj;
            if (have_conf && conf_ema) {
                const float cj = std::min(1.0f, std::max(0.0f, conf_ema[j]));
                eff_j = 0.75f * sj + 0.25f * std::min(cj, std::max(sj, 0.35f));
            }
            reach *= eff_j;
            e[j + 1u] = e[j] + reach;
        }
        const float r3 = e[3] / ms3;
        const float r5 = e[5] / ms5;
        const float r7 = e[7] / ms7;
        unsigned best = 3u;
        float best_r = r3;
        if (r5 > best_r) { best = 5u; best_r = r5; }
        if (r7 >= best_r) { best = 7u; }
        return best;
    }

    // PlusTen-AI tree.cc marginal check: returns true if a high-confidence 4-token spine
    // (from dfl_conf32 p0..p3) favors switching immediately from Tree8 (max 4 toks) to Linear8 (max 7 toks).
    static bool spine_conf_favors_linear(const float* qp4) noexcept {
        if (!qp4) return false;
        float prod = 1.0f;
        for (unsigned i = 0u; i < 4u; ++i) {
            const float p = qp4[i];
            if (!(p > 0.0f && p <= 1.0f)) return false;
            prod *= p;
        }
        // When cumulative 4-step spine confidence >= 0.45, expected extra tokens on rows 5..7
        // strictly outweigh the side-branch recovery mass (kSideScale * (1 - p0)).
        return prod >= 0.45f;
    }
};

// Host reference of PlusTen-AI P3342 dfl_conf32: single-warp 32-candidate softmax at T=1 at argmax.
inline float dfl_conf32_host(const float* scores, unsigned n = Top) noexcept {
    if (!scores || n == 0u) return 0.0f;
    float mx = -INFINITY;
    for (unsigned i = 0u; i < n; ++i) {
        if (std::isfinite(scores[i]) && scores[i] > mx) mx = scores[i];
    }
    if (!std::isfinite(mx)) return 0.0f;
    float denom = 0.0f;
    for (unsigned i = 0u; i < n; ++i) {
        if (std::isfinite(scores[i])) denom += std::exp(scores[i] - mx);
    }
    return denom > 0.0f ? (1.0f / denom) : 0.0f;
}

// Each packed row holds the approved length followed by at most three tokens.
inline unsigned copy_shared_length(int count, unsigned need, int match_len, int n_ties) noexcept {
    if (count <= 0 || (match_len < 6 && n_ties < 2)) return 0u;
    return std::min({unsigned(count), need, 3u});
}

// Back-compatible full-depth predicate for callers/gates checking complete per-slot suffix coverage.
inline bool copy_shared_slot_eligible(int count, int need, int match_len, int n_ties) noexcept {
    return need > 0 && copy_shared_length(count, unsigned(need), match_len, n_ties) >= unsigned(need);
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline int32_t batch_verify_token(const int32_t* row, unsigned k, int32_t draft) noexcept {
    return k && k <= unsigned(row[0]) ? row[k] : draft;
}

inline float mtp_batch_cost_ratio_prior(uint32_t sp, uint32_t B, uint32_t k, bool bf16) {
    /* Measured GB10 Mistral-5-Nano T(sp, B, k) / T(sp, B, 1) hardware tile-cliff ratios
     * at T = B*(1+k) in {4, 8, 16, 24/32} (immune to GPU clock/thermal drift!).
     * Restored W8/v1.2.0 (1603642 / c0233d4) calibration for grouped K=3 attention. */
    static constexpr float kDenseRatio[9][4] = {
        {0.0f, 1.00f, 1.00f, 1.00f},
        {0.0f, 1.00f, 1.00f, 1.00f},
        {0.0f, 1.00f, 1.26f, 1.54f}, /* B=2: T=4 -> T=6 (grouped K=3 MQA) -> T=8 */
        {0.0f, 1.00f, 1.22f, 1.43f}, /* B=3: T=6 -> T=9 -> T=12 */
        {0.0f, 1.00f, 1.19f, 1.37f}, /* B=4: T=8 -> T=12 (grouped K=3 MQA) -> T=16 */
        {0.0f, 1.00f, 1.20f, 1.41f}, /* B=5 */
        {0.0f, 1.00f, 1.23f, 1.48f}, /* B=6 */
        {0.0f, 1.00f, 1.27f, 1.52f}, /* B=7 */
        {0.0f, 1.00f, 1.30f, 1.57f}, /* B=8: T=16 -> T=24 (grouped K=3 MQA) -> T=32 */
    };
    static constexpr float kSparseRatio[9][4] = {
        {0.0f, 1.00f, 1.00f, 1.00f},
        {0.0f, 1.00f, 1.00f, 1.00f},
        {0.0f, 1.00f, 1.23f, 1.51f}, /* B=2 sparse (grouped K=3 MQA) */
        {0.0f, 1.00f, 1.24f, 1.47f}, /* B=3 sparse */
        {0.0f, 1.00f, 1.16f, 1.42f}, /* B=4 sparse (2.0x faster K=3 MQA) */
        {0.0f, 1.00f, 1.19f, 1.45f}, /* B=5 sparse */
        {0.0f, 1.00f, 1.22f, 1.48f}, /* B=6 sparse */
        {0.0f, 1.00f, 1.25f, 1.52f}, /* B=7 sparse */
        {0.0f, 1.00f, 1.26f, 1.56f}, /* B=8 sparse (2.7x faster K=3 MQA) */
    };
    if (B > 8u || k == 0u || k > 3u) return 1.0f;
    const float ratio = sp ? kSparseRatio[B][k] : kDenseRatio[B][k];
    // Estimate marginal row cost relative to pico12 baseline for B <= 4 (T <= 16 stays inside pico12).
    // For B > 4 in BF16, kd >= 2 crosses the T=16 pico12 cliff into raw 16-bit BF16 HMMA -> keep full cliff prior!
    const float scale = B <= 4u ? (sp ? 133.1f / 163.8f : 139.7f / 168.f) : 1.0f;
    return bf16 ? 1.f + (ratio - 1.f) * scale : ratio;
}

inline float batch_cost_ratio(float prior, const float* ms, const uint32_t* n, unsigned k) {
    if (k == 1 || n[1] < 4 || n[k] < 4 || !(ms[1] > 0.f)) return prior;
    return std::clamp(ms[k] / ms[1], std::max(1.f, prior * .80f), prior * 1.15f);
}

struct BatchYield {
    float s1_sum = 0.f, c2_sum = 0.f;
    float tokens[4]{};

    void add(float s1, float c2, float c3, unsigned copy_len, unsigned limit) {
        // Only the copied prefix gets a confidence floor. Leave the slot's MTP EMAs intact.
        if (copy_len >= 1) s1 = std::max(s1, .97f);
        if (copy_len >= 2) c2 = std::max(c2, .97f);
        if (copy_len >= 3) c3 = std::max(c3, .97f);
        if (limit < 1) s1 = 0.f;
        if (limit < 2) c2 = 0.f;
        if (limit < 3) c3 = 0.f;
        s1_sum += s1;
        c2_sum += c2;
        float expected = 1.f + s1;
        tokens[1] += expected;
        expected += s1 * c2;
        tokens[2] += expected;
        tokens[3] += expected + s1 * c2 * c3;
    }

    unsigned best_depth(unsigned cap, const float* ratios) const {
        unsigned best = 1;
        for (unsigned k = 2; k <= cap; ++k)
            if (tokens[k] / ratios[k] > 1.03f * tokens[best] / ratios[best]) best = k;
        return best;
    }
};

struct History {
    static constexpr int32_t TekkenBeginThink = 34;
    static constexpr int32_t TekkenEndThink   = 35;

    Arbiter  arbiter;
    Proposer last_proposer = Proposer::None;
    unsigned begin = 0, end = 0;
    unsigned depth = 7, streak = 0;
    unsigned tree_full_streak = 0;
    bool     tree_burst_linear = false;
    bool     have_conf = false;

    float survival[7] = {.68f, .50f, .39f, .31f, .24f, .18f, .13f};
    float conf_ema[7] = {.72f, .60f, .50f, .42f, .35f, .28f, .22f};
    bool ready(unsigned pos) const { return begin < end && end == pos; }
    void commit(unsigned pos, unsigned count) {
        if (pos != end) {
            const bool keep_think = (pos > 0u) && arbiter.thinking;
            const bool keep_code  = arbiter.code_mtp_en;
            const unsigned pbase  = arbiter.probe_base;
            *this = {};
            begin = pos;
            arbiter.configure(keep_code, pbase);
            if (keep_think) {
                arbiter.thinking = true;
                arbiter.regime   = Regime::MtpThink;
            }
        }
        end = pos + count;
    }
    void observe_tokens(const int32_t* tokens, unsigned count) {
        arbiter.prompt(tokens, count);
        if (!arbiter.thinking) {
            if (depth < 7u) depth = 7u;
        }
    }
    bool should_use_mtp() const { return arbiter.use_mtp(); }
    void observe_mtp_cycle(unsigned accepted) {
        arbiter.observe(false, 1u + accepted, true);
    }
    bool prefer_tree() const { return !tree_burst_linear; }
    void observe_tree(unsigned accepted, bool alternate, const float* qp = nullptr) {
        if (!alternate && accepted >= 4u) {
            if (++tree_full_streak >= 2u || DflLenCost::spine_conf_favors_linear(qp)) {
                tree_burst_linear = true;
                tree_full_streak = 0u;
            }
        } else {
            tree_full_streak = 0u;
        }
    }
    void observe_tree_burst_linear(unsigned accepted) {
        if (accepted < 4u) {
            tree_burst_linear = false;
            tree_full_streak = 0u;
        }
    }
    void observe(unsigned proposed, unsigned accepted, const float* qp = nullptr,
                 bool bf16_mode = false, bool sparse_ctx = false) {
        if (proposed != depth || accepted > proposed) return; // EOS/page/budget tail
        for (unsigned j = 0; j < (accepted < proposed ? 7u : proposed); ++j)
            survival[j] += .125f * (float(j < accepted) - survival[j]);
        if (qp) {
            const unsigned n_c = std::min(proposed, 7u);
            for (unsigned j = 0u; j < n_c; ++j) {
                const float qj = qp[j];
                if (qj > 0.0f && qj <= 1.0f) {
                    conf_ema[j] += 0.20f * (qj - conf_ema[j]);
                    have_conf = true;
                }
            }
        }

        // 3-tier adaptive depth d in {3, 5, 7} using dfl_conf32 + dfl_len expected-tokens/ms
        // over calibrated FP8/BF16 GB10 round costs, with streak>=2 jump to d=7.
        const DflLenCost cost = DflLenCost::for_mode(bf16_mode, sparse_ctx);
        const float y3 = 1.f + survival[0] + survival[1] + survival[2];
        const float y5 = y3 + survival[3] + survival[4];
        const float y7 = y5 + survival[5] + survival[6];
        const float r3 = y3 / cost.ms3;
        const float r5 = y5 / cost.ms5;
        const float r7 = y7 / cost.ms7;
        unsigned best = have_conf ? cost.pick_depth(survival, conf_ema, true) : 3u;
        if (!have_conf) {
            float best_rate = r3;
            if (r5 > best_rate) { best = 5u; best_rate = r5; }
            if (r7 >= best_rate) { best = 7u; best_rate = r7; }
        }
        const float best_rate    = (best <= 3u) ? r3 : (best <= 5u ? r5 : r7);
        const float current_rate = (depth <= 3u) ? r3 : (depth <= 5u ? r5 : r7);
        streak = (accepted == proposed) ? (streak + 1u) : 0u;
        if (streak >= 2u && depth < 7u) {
            depth = 7u;
            streak = 0u;
        } else if (best != depth && (best > depth || accepted < proposed) &&
                   (have_conf || best_rate > current_rate * 1.015f)) {
            depth = best;
            streak = 0u;
        }
    }
};

struct Segment {
    unsigned first, count, offset, leading;
};
inline Segment install_segment(unsigned pos, unsigned rows, bool sliding) {
    const unsigned count = sliding ? std::min(rows, Window) : rows;
    const unsigned first = pos + rows - count;
    const unsigned offset = sliding ? first % Window : first;
    return {first, count, offset, sliding ? std::min(count, Window - offset) : count};
}

// Keep the distribution used to draw a token identical to the one published
// to the rejection sampler. A greedy proposal is a point mass.
#ifdef __CUDACC__
__host__ __device__
#endif
inline unsigned sample_conditional(float* score, float temperature, float draw, unsigned& best) {
    best = 0;
    for (unsigned j = 1; j < Top; ++j) {
        if (score[j] > score[best]) best = j;
    }
    const float high = score[best];
    float sum = 0;
    for (unsigned j = 0; j < Top; ++j) {
#if defined(__CUDA_ARCH__)
        // This is the proposal only. The CDF and the q table are built
        // from the same rounded probabilities, including underflowed tails.
        score[j] = temperature > 0 ? (score[j] == high ? 1.f :
            __expf(__fdividef(score[j] - high, temperature))) : float(j == best);
#else
        score[j] = temperature > 0 ? expf((score[j] - high) / temperature) : float(j == best);
#endif
        sum += score[j];
    }
    float cdf = 0;
    unsigned pick = Top, last = best;
    for (unsigned j = 0; j < Top; ++j) {
#if defined(__CUDA_ARCH__)
        score[j] = __fdividef(score[j], sum);
#else
        score[j] /= sum;
#endif
        if (score[j] > 0) last = j;
        cdf += score[j];
        if (pick == Top && draw < cdf) pick = j;
    }
    return pick == Top ? last : pick;
}

// A logical block can end in a separate dense MLP. Its block_readout is the
// following mixer input by default. The last tap uses residual_readout_logit.
inline bool readout_layers(const M5ModelConfig& cfg, std::array<unsigned, L>& layers) {
    std::vector<M5LayerType> nano;
    std::string err;
    if (cfg.variant != M5_VARIANT_NANO || cfg.wide_streams != 3 || cfg.hidden_size != H || cfg.vocab_size != V ||
        cfg.num_hidden_layers != M5NanoSpec::NUM_LAYERS ||
        !m5_parse_hybrid_pattern(M5NanoSpec::HYBRID_PATTERN, nano, err) ||
        cfg.layer_types != nano) return false;
    unsigned tap = 0, block = 0;
    for (unsigned l = 0; l < nano.size(); ++l) {
        if (nano[l] == M5_LAYER_MLP) continue;
        if (tap < L && block == Taps[tap] + 1) layers[tap++] = l;
        ++block;
    }
    layers[L - 1] = nano.size();
    return block == Taps[L - 1] + 1 && tap == L - 1;
}

inline bool validate_config(const std::string& json, std::string& err) {
    using sparkles::JsonValue;
    JsonValue root;
    if (!sparkles::JsonParser::parse(json, root, &err)) return false;
    const auto* df = root.get("dflash_config");
    const auto* types = root.get("layer_types");
    const auto* arch = root.get("architectures");
    const auto* rope = root.get("no_rope_layers");
    const auto* ids = df ? df->get("target_layer_ids") : nullptr;
    auto number = [](const JsonValue& o, const char* k, double n) {
        const auto* v = o.get(k);
        return v && v->is_number() && v->nval == n;
    };
    auto str = [](const JsonValue& o, const char* k, const char* s) {
        const auto* v = o.get(k);
        return v && v->is_string() && v->sval == s;
    };
    auto flag = [](const JsonValue& o, const char* k, bool b) {
        const auto* v = o.get(k);
        return v && v->is_bool() && v->bval == b;
    };
    err = "incompatible Nano DFlash-2 config.json";
    if (!df || !types || types->arr.size() != L || !ids || ids->arr.size() != L ||
        !arch || arch->arr.size() != 1 || arch->arr[0].sval != "DFlash2DraftModel" ||
        !rope || rope->arr.size() != 1 || !rope->arr[0].is_number() || rope->arr[0].nval != 4 ||
        !str(root,"dtype","bfloat16") || !str(root,"model_type","qwen3") ||
        !str(root,"hidden_act","silu") || !flag(root,"is_causal",false) ||
        !flag(root,"attention_bias",false) || !flag(root,"use_sliding_window",true) ||
        !number(root,"hidden_size",H) || !number(root,"head_dim",D) ||
        !number(root,"num_attention_heads",Q) || !number(root,"num_key_value_heads",KV) ||
        !number(root,"num_hidden_layers",L) || !number(root,"num_target_layers",40) ||
        !number(root,"intermediate_size",I) || !number(root,"sliding_window",Window) ||
        !number(root,"vocab_size",V) || !number(root,"draft_vocab_size",V) ||
        !number(root,"rms_norm_eps",1e-6) || !number(root,"rope_theta",10000) ||
        !number(*df,"mask_token_id",Mask) || !number(*df,"block_size",Block) ||
        !number(*df,"conv_kernel_size",4) || !number(*df,"conv_group_size",16) ||
        !number(*df,"selector_rank",Rank) || !number(*df,"selector_top_k",Top) ||
        !str(*df,"tap_mode","block_readout")) return false;
    if (const auto* p = root.get("rope_parameters")) {
        if (!number(*p,"rope_theta",10000) || !str(*p,"rope_type","default")) return false;
    }
    for (unsigned i = 0; i < L; ++i) {
        if (!ids->arr[i].is_number() || ids->arr[i].nval != Taps[i] ||
            types->arr[i].sval != (i == L - 1 ? "full_attention" : "sliding_attention")) return false;
    }
    err.clear();
    return true;
}

inline bool validate_weights(const sparkles::m5::M5SafetensorsReader& r, std::string& err) {
    using namespace sparkles::m5;
    if (r.num_tensors() != 81) {
        err = "expected exactly 81 BF16 DFlash-2 tensors";
        return false;
    }
    auto check = [&](const std::string& name, std::vector<int64_t> shape) {
        const auto* t = r.find_exact(name);
        if (t && t->shape == shape && t->dtype == StDtype::BF16 &&
            t->nbytes == t->numel() * 2 && r.data_ptr(t)) return true;
        err = "missing or incompatible BF16 tensor " + name;
        return false;
    };
    if (!check("fc.weight",{H,L*H}) || !check("hidden_norm.weight",{H}) ||
        !check("norm.weight",{H}) || !check("candidate_selector.hidden_projection.weight",{Rank,H}) ||
        !check("candidate_selector.predecessor_codebook",{V,Rank}) ||
        !check("candidate_selector.successor_codebook",{V,Rank})) return false;
    for (unsigned i = 0; i < L; ++i) {
        std::string p = "layers." + std::to_string(i) + ".";
        if (!check(p+"input_layernorm.weight",{H}) || !check(p+"post_attention_layernorm.weight",{H}) ||
            !check(p+"self_attn.q_norm.weight",{D}) || !check(p+"self_attn.k_norm.weight",{D}) ||
            !check(p+"self_attn.q_proj.weight",{H,H}) || !check(p+"self_attn.o_proj.weight",{H,H}) ||
            !check(p+"self_attn.k_proj.weight",{KV*D,H}) || !check(p+"self_attn.v_proj.weight",{KV*D,H}) ||
            !check(p+"mlp.gate_proj.weight",{I,H}) || !check(p+"mlp.up_proj.weight",{I,H}) ||
            !check(p+"mlp.down_proj.weight",{H,I})) return false;
        for (auto part : {"attention_conv.", "mlp_conv."}) {
            if (!check(p+part+"base_kernel",{2,4,H}) ||
                !check(p+part+"kernel_projection.weight",{Delta,H})) return false;
        }
    }
    err.clear();
    return true;
}

/* Clean-room B3: Zero-Stall Deferred Batched MTP KV Priming State Machine (MIT).
 * Buffers accepted (token, prev_hidden) pairs emitted by verify_df2 into a 64-row (384 KiB)
 * GPU staging buffer instead of streaming 21-41 MB of MTP eh_proj + kv_proj weights on every
 * consecutive DFlash-2 cycle. Flushes in a single batched Tensor Core GEMM right before any
 * MTP/DMTP/C>=2-batch draft or KV snapshot, keeping mtp_slot_pos and contiguous (token, hidden)
 * pairing 100% synchronized across C=1 DF2 <-> MTP and C=1 DF2 -> C>=2 transitions.
 * Target output remains strictly 0-ULP bit-exact vs AR (MTP KV is draft-only, verified
 * losslessly by the target trunk under M5CausalScope); like prefill (T=512+) vs AR (T=1)
 * MTP ingestion, batched flushing (M<=64) intentionally uses higher-T GEMM tiles for DRAM
 * efficiency. Set SPARKLES_M5_MTP_DEFER_PRIME=0 to force per-cycle eager priming. */
enum class MtpPrimeAction : uint8_t {
    NOOP = 0,
    APPEND,
    FLUSH_THEN_APPEND,
    DROP_AND_APPEND,
    EAGER_DIRECT
};

inline bool mtp_defer_prime_enabled() noexcept {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("SPARKLES_M5_MTP_DEFER_PRIME");
        if (!env || env[0] == '\0') return true;
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

struct M5MtpPrimeState {
    static constexpr uint32_t kDefaultCap = 64u;

    uint32_t slot     = UINT32_MAX;
    uint32_t lane     = 0u;
    uint32_t base_rel = 0u;
    uint32_t count    = 0u;
    uint32_t cap      = kDefaultCap;
    uint64_t deferred_enqueues = 0ull;
    uint64_t deferred_flushes  = 0ull;
    uint64_t deferred_rows     = 0ull;

    void clear() noexcept {
        slot     = UINT32_MAX;
        lane     = 0u;
        base_rel = 0u;
        count    = 0u;
    }

    void on_invalidate(uint32_t target_slot = UINT32_MAX) noexcept {
        if (count == 0u) return;
        if (target_slot == UINT32_MAX || slot == target_slot) {
            clear();
        }
    }

    void on_truncate(uint32_t target_slot, uint32_t new_rel_end) noexcept {
        if (count == 0u || slot != target_slot) return;
        if (new_rel_end <= base_rel) {
            clear();
        } else if (new_rel_end < base_rel + count) {
            count = new_rel_end - base_rel;
        }
    }

    /* Decide how to stage m_cnt rows at (target_slot, target_lane, rel0).
     * Never mutates state; caller executes any returned flush/drop, then calls commit_append(). */
    MtpPrimeAction plan_append(uint32_t target_slot, uint32_t target_lane,
                               uint32_t rel0, uint32_t m_cnt) const noexcept {
        if (m_cnt == 0u) return MtpPrimeAction::NOOP;
        if (cap == 0u || m_cnt > cap) return MtpPrimeAction::EAGER_DIRECT;
        if (count == 0u) return MtpPrimeAction::APPEND;
        if (slot != target_slot) return MtpPrimeAction::FLUSH_THEN_APPEND;
        if (lane != target_lane) return MtpPrimeAction::DROP_AND_APPEND;
        if (rel0 == base_rel + count) {
            return (count + m_cnt <= cap) ? MtpPrimeAction::APPEND : MtpPrimeAction::FLUSH_THEN_APPEND;
        }
        if (rel0 >= base_rel && rel0 < base_rel + count) {
            const uint32_t kept = rel0 - base_rel;
            return (kept + m_cnt <= cap) ? MtpPrimeAction::APPEND : MtpPrimeAction::FLUSH_THEN_APPEND;
        }
        return MtpPrimeAction::DROP_AND_APPEND;
    }

    /* Update metadata after caller copied m_cnt rows into staging at returned offset. */
    uint32_t prepare_append_offset(uint32_t target_slot, uint32_t target_lane,
                                   uint32_t rel0) noexcept {
        if (count > 0u && slot == target_slot && lane == target_lane &&
            rel0 >= base_rel && rel0 < base_rel + count) {
            count = rel0 - base_rel;
        }
        if (count == 0u) {
            slot     = target_slot;
            lane     = target_lane;
            base_rel = rel0;
        }
        return count;
    }

    void commit_append(uint32_t m_cnt) noexcept {
        count += m_cnt;
        ++deferred_enqueues;
        deferred_rows += m_cnt;
    }
};

} // namespace m5_df
