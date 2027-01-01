#pragma once
/*
 * CPU < 20 us O(1) CopySuffix Pre-Drafter (K <= 6..8, Per-Request Isolated, 0-Sync Stale Guard)
 * Clean-room MIT implementation for Mistral 5 Nano 95B on NVIDIA Blackwell GB10 (SM121).
 *
 * Proposes exact verbatim / structural suffix continuations on code, JSON, and refactoring
 * BEFORE falling back to the MTP <-> DFlash-2 speculative drafters:
 *   - Per-request isolation: each serving slot maintains independent EMA, cooldown, and
 *     bound_epoch; recycling a slot automatically wipes prior-request state via epoch binding.
 *   - 0-sync stale guard: every proposal stamps (request_epoch, expected_pos, anchor_tok)
 *     against M5ConsensusSuffix::epoch()/next_pos()/last_tok() and re-checks before use,
 *     guaranteeing zero stale proposals across slot reuse or rollbacks with 0 GPU syncs.
 *   - Control-token barrier: never proposes special/control tokens (< min_normal_tok).
 *   - Bounded verify width K <= 8 (kd in {3, 5, 7} -> K in {4, 6, 8}) matching pre-warmed
 *     Q2-greedy verify CUDA Graphs with zero lazy graph captures.
 */

#include "m5_engine_internal.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace m5_df {

/* Default-ON env override for CopySuffix pre-drafter (set SPARKLES_M5_COPY_SUFFIX=0 to disable). */
inline bool copy_suffix_env_enabled() noexcept {
    const char* v = std::getenv("SPARKLES_M5_COPY_SUFFIX");
    if (!v || !*v) return true;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0;
}

struct CopySuffixProposal {
    static constexpr uint32_t MaxDraft = 7u; /* Verify width K = 1 + kd <= 8 */

    bool     active           = false;
    bool     strong_consensus = false; /* match_len >= 12 || n_ties >= 2 with count >= 5 */
    bool     from_view        = false; /* proposed from per-slot isolated PromptViews copy source */
    uint32_t kd               = 0u;    /* snapped into {3, 5, 7} -> K in {4, 6, 8} */
    int32_t  tokens[MaxDraft]{};
    uint64_t request_epoch    = 0ull;  /* 0-sync stale guard: M5ConsensusSuffix::epoch() */
    uint32_t expected_pos     = 0u;    /* 0-sync stale guard: pre_pos at proposal time */
    uint32_t view_start       = 0u;    /* start index inside M5PromptViewIndex when from_view */
    int32_t  anchor_tok       = -1;    /* 0-sync stale guard: cur_tok at proposal time */
    int      match_len        = 0;
    int      n_ties           = 0;

    inline bool is_fresh(uint64_t cur_epoch, uint32_t cur_pos, int32_t cur_tok) const noexcept {
        return active && kd > 0u && kd <= MaxDraft &&
               request_epoch != 0ull &&
               request_epoch == cur_epoch &&
               expected_pos == cur_pos &&
               anchor_tok == cur_tok;
    }
};

struct CopySuffixSlotState {
    uint64_t bound_epoch       = 0ull;
    float    ema_num           = 0.80f * 1.20f;
    float    ema_den           = 1.20f;
    uint32_t cooldown          = 0u;
    uint32_t backoff           = 4u;
    bool     view_resume_valid = false;
    uint32_t view_resume_pos   = 0u;
    uint64_t proposals         = 0ull;
    uint64_t view_proposals    = 0ull;
    uint64_t drafted           = 0ull;
    uint64_t accepted          = 0ull;
    uint64_t stale_rejects     = 0ull;

    inline void reset(uint64_t epoch = 0ull) noexcept {
        bound_epoch       = epoch;
        ema_num           = 0.80f * 1.20f;
        ema_den           = 1.20f;
        cooldown          = 0u;
        backoff           = 4u;
        view_resume_valid = false;
        view_resume_pos   = 0u;
    }

    inline float ema() const noexcept {
        return (ema_den > 1e-4f) ? (ema_num / ema_den) : 0.80f;
    }
};

/* Calibrated Big-Jump K in {16, 32, 64} cooldown acceptance floors & strong reset thresholds. */
inline void bigjump_cooldown_thresholds(uint32_t K, uint32_t& min_win, uint32_t& strong_win) noexcept {
    if (K == 64u) {
        min_win    = 28u;
        strong_win = 44u;
    } else if (K == 32u) {
        min_win    = 14u;
        strong_win = 22u;
    } else {
        min_win    = 8u;
        strong_win = 12u;
    }
}

/* Renewal-reward EMA-gated Big-Jump selector shared by CopySuffix & Tier-0 suffix paths.
 * Prevents blindly overshooting short edit hunks into non-forked K=64 verify when p_bj is cold. */
inline uint32_t select_copy_bigjump_kd(const M5ConsensusSuffixMatch& bj_m,
                                       uint32_t avail_bj_kd,
                                       bool in_bj_cool,
                                       float p_bj,
                                       bool is_nvfp4,
                                       uint32_t fallback_kd = 7u) noexcept {
    if (avail_bj_kd < 15u || bj_m.count < 15) return 0u;
    const bool allow_bj64 =
        (avail_bj_kd >= 63u) && (bj_m.match_len >= 20) && (bj_m.count >= 56) && (bj_m.raw_count >= 63) &&
        (!in_bj_cool || (bj_m.match_len >= 32 && bj_m.count >= 63));
    const bool allow_bj32 =
        (avail_bj_kd >= 31u) && (bj_m.match_len >= 14) && (bj_m.count >= 24) && (bj_m.raw_count >= 31) &&
        (!in_bj_cool || (bj_m.match_len >= 24 && bj_m.count >= 31));
    const bool allow_bj16 =
        (bj_m.count >= 15) &&
        ((bj_m.match_len >= 12) || (bj_m.match_len >= 10 && bj_m.n_ties >= 3)) &&
        (!in_bj_cool || (bj_m.match_len >= 20 && bj_m.count >= 15));
    if (!allow_bj64 && !allow_bj32 && !allow_bj16) return 0u;

    auto geom_emit = [](float p, uint32_t depth) noexcept -> float {
        float acc = 1.0f, pw = 1.0f;
        for (uint32_t d = 0u; d < depth; ++d) {
            pw *= p;
            acc += pw;
        }
        return acc;
    };
    const float t_suf7 = is_nvfp4 ? 1.256f : 1.181f;
    const float t_bj16 = is_nvfp4 ? 1.98f  : 1.85f;
    const float t_bj32 = is_nvfp4 ? 3.00f  : 2.75f;
    const float t_bj64 = is_nvfp4 ? 4.25f  : 3.90f;

    float p_eff = p_bj;
    if (bj_m.match_len >= 24 && bj_m.count >= 24) {
        p_eff = std::max(p_eff, 0.985f);
    } else if (bj_m.match_len >= 16 || (bj_m.match_len >= 10 && bj_m.n_ties >= 3)) {
        p_eff = std::max(p_eff, 0.965f);
    } else if (bj_m.match_len >= 14) {
        p_eff = std::max(p_eff, 0.950f);
    } else if (bj_m.match_len >= 12) {
        p_eff = std::max(p_eff, 0.935f);
    }

    const float r_ref7 = geom_emit(p_eff, std::min(fallback_kd, 7u)) / t_suf7;
    const float r_16   = allow_bj16 ? (geom_emit(p_eff, 15u) / t_bj16) : 0.0f;
    float r_32 = 0.0f;
    if (allow_bj32) {
        const uint32_t eff_c32 = static_cast<uint32_t>(std::min(bj_m.count, 31));
        float p_pow = 1.0f;
        for (uint32_t i = 0u; i < eff_c32; ++i) p_pow *= p_eff;
        const float e_32 = (eff_c32 >= 31u)
            ? geom_emit(p_eff, 31u)
            : (geom_emit(p_eff, eff_c32) + p_pow * (geom_emit(0.75f, 31u - eff_c32) - 1.0f));
        r_32 = e_32 / t_bj32;
    }
    float r_64 = 0.0f;
    if (allow_bj64) {
        const uint32_t eff_c64 = static_cast<uint32_t>(std::min(bj_m.count, 63));
        float p_pow = 1.0f;
        for (uint32_t i = 0u; i < eff_c64; ++i) p_pow *= p_eff;
        const float e_64 = (eff_c64 >= 63u)
            ? geom_emit(p_eff, 63u)
            : (geom_emit(p_eff, eff_c64) + p_pow * (geom_emit(0.75f, 63u - eff_c64) - 1.0f));
        r_64 = e_64 / t_bj64;
    }

    if (allow_bj64 && r_64 > r_32 * 1.03f && r_64 > r_ref7 * 1.06f) return 63u;
    if (allow_bj32 && r_32 > r_16 * 1.02f && r_32 > r_ref7 * 1.04f) return 31u;
    if (allow_bj16 && r_16 > r_ref7 * 1.03f) return 15u;
    return 0u;
}

class CopySuffixController {
public:
    static constexpr uint32_t MinDraft          = 3u;  /* K = 4 */
    static constexpr uint32_t ProbeDraft        = 5u;  /* K = 6 */
    static constexpr uint32_t MaxDraft          = 7u;  /* K = 8 */
    static constexpr int      MinVerbatimMatch  = 6;   /* code/JSON verbatim copy floor */
    static constexpr int      StrongMatchLen    = 8;   /* unlocks kd=7 (K=8) immediately */
    static constexpr int      CooldownBypassLen = 14;  /* overrides active cooldown */

    static constexpr uint32_t snap_copy_kd(uint32_t avail) noexcept {
        if (avail >= 7u) return 7u;
        if (avail >= 5u) return 5u;
        if (avail >= 3u) return 3u;
        return 0u;
    }

    void init(uint32_t max_batch) {
        slots_.assign(max_batch, CopySuffixSlotState{});
    }

    void reset_slot(uint32_t sess, uint64_t new_epoch = 0ull) noexcept {
        if (sess < slots_.size()) slots_[sess].reset(new_epoch);
    }

    const CopySuffixSlotState* slot_state(uint32_t sess) const noexcept {
        return (sess < slots_.size()) ? &slots_[sess] : nullptr;
    }

    /* O(1) < 20 us per-request isolated CopySuffix proposal with 0-sync stale guard.
     * Caller must have observed cur_tok at pre_pos into cs before calling propose(). */
    CopySuffixProposal propose(uint32_t sess,
                               const M5ConsensusSuffix& cs,
                               uint32_t pre_pos,
                               int32_t cur_tok,
                               uint32_t max_avail_kd,
                               bool in_think,
                               int32_t min_normal_tok = 0,
                               const M5VocabNumTable* num_tbl = nullptr) noexcept {
        CopySuffixProposal out{};
        if (sess >= slots_.size() || max_avail_kd < MinDraft) return out;

        CopySuffixSlotState& st = slots_[sess];
        const uint64_t cur_epoch = cs.epoch();
        if (st.bound_epoch != cur_epoch) {
            st.reset(cur_epoch);
        }

        /* 0-sync stale guard: refuse to propose if history cursor or anchor disagrees. */
        if (cur_epoch == 0ull || cs.next_pos() != pre_pos + 1u || cs.last_tok() != cur_tok) {
            ++st.stale_rejects;
            return out;
        }

        /* < 50 ns fast-out when the slot has neither a repeated bigram nor per-request PromptViews. */
        if (!cs.has_repeat() && !cs.has_copy_views()) return out;

        const uint32_t query_cap = std::min(max_avail_kd, MaxDraft);
        M5ConsensusSuffixMatch m{};
        if (cs.has_repeat()) {
            m = cs.lookup_with_extra(
                nullptr, 0, static_cast<int>(query_cap), /*allow_2gram=*/true, min_normal_tok, num_tbl);
        }

        /* Per-request isolated PromptViews lookup (numbered-line-stripped & JSON-escaped tool views):
         * Zero cost when the request had no numbered listings or tool results; strictly preferred
         * only when the virtual view finds a strictly longer exact match than raw history! */
        if (cs.has_copy_views()) {
            const sparkles::m5::M5PromptViewMatch vm = cs.lookup_copy_views(
                nullptr, 0, static_cast<int>(query_cap), min_normal_tok,
                st.view_resume_valid, st.view_resume_pos);
            const int min_view_ml = vm.resumed ? sparkles::m5::M5PromptViewIndex::RESUME_MIN_MATCH
                                               : MinVerbatimMatch;
            if (vm.count >= static_cast<int>(MinDraft) &&
                vm.match_len >= min_view_ml &&
                vm.match_len > m.match_len) {
                const uint32_t valid_n = std::min<uint32_t>(static_cast<uint32_t>(vm.count), query_cap);
                const bool strong_view =
                    (valid_n >= 5u) && (vm.match_len >= 12 || (vm.resumed && vm.match_len >= 6));
                const bool allow_view = strong_view || (!in_think && (vm.resumed || valid_n >= ProbeDraft));
                if (allow_view) {
                    bool cool_ok = (st.cooldown == 0u) ||
                                   (vm.match_len >= CooldownBypassLen && valid_n >= ProbeDraft) ||
                                   (vm.resumed && vm.match_len >= 8);
                    if (cool_ok) {
                        uint32_t depth_cap = query_cap;
                        if (!strong_view && !vm.resumed && vm.match_len < StrongMatchLen && st.ema() < 0.85f) {
                            depth_cap = std::min(depth_cap, ProbeDraft);
                        }
                        const uint32_t kd = snap_copy_kd(std::min(depth_cap, valid_n));
                        if (kd >= MinDraft) {
                            out.active           = true;
                            out.strong_consensus = strong_view;
                            out.from_view        = true;
                            out.kd               = kd;
                            for (uint32_t i = 0u; i < kd; ++i) out.tokens[i] = vm.tokens[i];
                            out.request_epoch    = cur_epoch;
                            out.expected_pos     = pre_pos;
                            out.view_start       = vm.start_pos;
                            out.anchor_tok       = cur_tok;
                            out.match_len        = vm.match_len;
                            out.n_ties           = vm.resumed ? 2 : 1;
                            ++st.proposals;
                            ++st.view_proposals;
                            return out;
                        }
                    }
                }
            }
        }

        if (m.raw_count < static_cast<int>(MinDraft) || m.match_len < 2) return out;

        /* Control-token barrier: stop strictly before any special/control token (< min_normal_tok). */
        uint32_t valid_n = 0u;
        const uint32_t raw_lim = std::min<uint32_t>(static_cast<uint32_t>(m.raw_count), query_cap);
        while (valid_n < raw_lim && m.tokens[valid_n] >= min_normal_tok) {
            ++valid_n;
        }
        if (valid_n < MinDraft) return out;

        const uint32_t consensus_n = std::min<uint32_t>(
            (m.count > 0) ? static_cast<uint32_t>(m.count) : 0u, valid_n);
        const bool strong_consensus =
            (consensus_n >= 5u) && (m.match_len >= 12 || m.n_ties >= 2);
        const bool multi_tie_copy =
            (!in_think) && (m.n_ties >= 2) && (consensus_n >= MinDraft);
        const bool verbatim_copy =
            (!in_think) && (m.match_len >= MinVerbatimMatch) && (valid_n >= ProbeDraft);

        if (!strong_consensus && !multi_tie_copy && !verbatim_copy) {
            return out;
        }

        /* Respect per-slot cooldown unless an ultra-strong verbatim match overrides it. */
        if (st.cooldown > 0u) {
            const bool bypass = (m.match_len >= CooldownBypassLen && valid_n >= ProbeDraft) ||
                                (m.n_ties >= 4 && consensus_n >= MinDraft);
            if (!bypass) return out;
        }

        /* Determine K <= 6..8 cap (kd <= 5..7):
         *   - Single-occurrence match_len in [6..7]: probe conservatively at K <= 6 (kd <= 5)
         *     until slot EMA proves sustained copy accuracy (>= 0.85).
         *   - Strong consensus, match_len >= 8, multi-tie, or proven EMA: allow K <= 8 (kd <= 7). */
        uint32_t depth_cap = query_cap;
        if (!strong_consensus && m.n_ties < 2 && m.match_len < StrongMatchLen && st.ema() < 0.85f) {
            depth_cap = std::min(depth_cap, ProbeDraft);
        }

        const uint32_t usable = (strong_consensus || verbatim_copy) ? valid_n : consensus_n;
        const uint32_t kd = snap_copy_kd(std::min(depth_cap, usable));
        if (kd < MinDraft) return out;

        out.active           = true;
        out.strong_consensus = strong_consensus;
        out.kd               = kd;
        for (uint32_t i = 0u; i < kd; ++i) out.tokens[i] = m.tokens[i];
        out.request_epoch    = cur_epoch;
        out.expected_pos     = pre_pos;
        out.anchor_tok       = cur_tok;
        out.match_len        = m.match_len;
        out.n_ties           = m.n_ties;
        ++st.proposals;
        return out;
    }

    void observe(uint32_t sess, uint64_t proposal_epoch,
                 uint32_t proposed_kd, uint32_t accepted, bool eos_truncated,
                 bool from_view = false, uint32_t view_start = 0u) noexcept {
        if (sess >= slots_.size() || proposed_kd == 0u) return;
        CopySuffixSlotState& st = slots_[sess];
        /* 0-sync stale guard: ignore feedback if slot moved to a newer request epoch. */
        if (st.bound_epoch != proposal_epoch) {
            ++st.stale_rejects;
            return;
        }
        st.drafted  += proposed_kd;
        st.accepted += accepted;
        if (from_view && 2u * accepted >= proposed_kd) {
            st.view_resume_valid = true;
            st.view_resume_pos   = view_start + accepted;
        } else if (!from_view || accepted == 0u) {
            st.view_resume_valid = false;
        }
        const float tr = eos_truncated
            ? static_cast<float>(proposed_kd)
            : static_cast<float>(std::min(accepted + 1u, proposed_kd));
        st.ema_num = 0.70f * st.ema_num + 0.30f * static_cast<float>(accepted);
        st.ema_den = 0.70f * st.ema_den + 0.30f * tr;
        if (st.ema_den > 2.5f) {
            const float sc = 2.5f / st.ema_den;
            st.ema_num *= sc;
            st.ema_den  = 2.5f;
        }
        if (!eos_truncated && accepted <= 1u) {
            st.cooldown = st.backoff;
            st.backoff  = std::min<uint32_t>(32u, st.backoff * 2u);
        } else if (accepted >= 3u) {
            st.cooldown = 0u;
            st.backoff  = 4u;
        }
    }

    void tick_non_copy_round(uint32_t sess, uint64_t cur_epoch) noexcept {
        if (sess >= slots_.size()) return;
        CopySuffixSlotState& st = slots_[sess];
        if (st.bound_epoch != cur_epoch) {
            st.reset(cur_epoch);
            return;
        }
        if (st.cooldown > 0u) {
            st.cooldown -= 1u;
            if (st.cooldown == 0u) {
                st.ema_num = 0.80f * 1.20f;
                st.ema_den = 1.20f;
            }
        }
    }

private:
    std::vector<CopySuffixSlotState> slots_;
};

} /* namespace m5_df */
