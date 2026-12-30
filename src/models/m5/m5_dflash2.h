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

// Wave 8 lossless per-cycle MTP <-> DFlash-2 arbiter:
//   - Immediate switch to native MTP on Tekken v15 [THINK] (34) (zero wasted slow DFlash probes).
//   - Immediate switch back to DFlash-2 at full depth=7 on [/THINK] (35).
//   - Outside [THINK]: 8-cycle probation; if DFlash yield drops below 2.25 tok/cyc, hand off to
//     MTP for 24 cycles (with early return after 3 consecutive full MTP-3 bursts).
struct Arbiter {
    static constexpr int32_t Open = 34, Close = 35;
    bool thinking = false;
    unsigned samples = 0, cooldown = 0, strong = 0;
    float yield = 2.75f;

    void marker(int32_t token) {
        if (token != Open && token != Close) return;
        *this = {};
        thinking = (token == Open);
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
    bool use_mtp() const { return thinking || cooldown > 0u; }
    void observe(bool df, unsigned emitted, bool complete) {
        if (!complete || thinking) return;
        if (df) {
            yield += (float(emitted) - yield) * .125f;
            if (++samples >= 8u && yield < 2.25f) {
                cooldown = 24u;
                strong = 0u;
            }
        } else if (cooldown) {
            strong = (emitted >= 4u) ? (strong + 1u) : 0u;
            if (!--cooldown || strong >= 3u) *this = {};
        }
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

    float survival[7] = {.68f, .50f, .39f, .31f, .24f, .18f, .13f};
    bool ready(unsigned pos) const { return begin < end && end == pos; }
    void commit(unsigned pos, unsigned count) {
        if (pos != end) {
            const bool keep_think = (pos > 0u) && arbiter.thinking;
            *this = {};
            begin = pos;
            arbiter.thinking = keep_think;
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
    void observe_tree(unsigned accepted, bool alternate) {
        if (!alternate && accepted >= 4u) {
            if (++tree_full_streak >= 2u) {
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
    void observe(unsigned proposed, unsigned accepted) {
        if (proposed != depth || accepted > proposed) return; // EOS/page/budget tail
        for (unsigned j = 0; j < (accepted < proposed ? 7u : proposed); ++j)
            survival[j] += .125f * (float(j < accepted) - survival[j]);

        // Preserve the measured k=3 and k=7 adaptive operating points.
        // Fixed depths and budget tails may still select the paired 3+3 path.
        const float y3 = 1.f + survival[0] + survival[1] + survival[2];
        const float y7 = y3 + survival[3] + survival[4] + survival[5] + survival[6];
        const float r3 = y3 / 29.5f;
        const float r7 = y7 / 34.8f;
        const unsigned best = (r7 >= r3) ? 7u : 3u;
        const float best_rate = (best == 7u) ? r7 : r3;
        const float current_rate = (depth == 3u) ? r3 : r7;
        streak = (accepted == proposed) ? (streak + 1u) : 0u;
        if (streak >= 2u && depth < 7u) {
            depth = 7u;
            streak = 0u;
        } else if (best != depth && best_rate > current_rate * 1.015f) {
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
} // namespace m5_df
