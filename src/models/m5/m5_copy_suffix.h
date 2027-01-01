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
    uint32_t kd               = 0u;    /* snapped into {3, 5, 7} -> K in {4, 6, 8} */
    int32_t  tokens[MaxDraft]{};
    uint64_t request_epoch    = 0ull;  /* 0-sync stale guard: M5ConsensusSuffix::epoch() */
    uint32_t expected_pos     = 0u;    /* 0-sync stale guard: pre_pos at proposal time */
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
    uint64_t bound_epoch   = 0ull;
    float    ema_num       = 0.80f * 1.20f;
    float    ema_den       = 1.20f;
    uint32_t cooldown      = 0u;
    uint32_t backoff       = 4u;
    uint64_t proposals     = 0ull;
    uint64_t drafted       = 0ull;
    uint64_t accepted      = 0ull;
    uint64_t stale_rejects = 0ull;

    inline void reset(uint64_t epoch = 0ull) noexcept {
        bound_epoch = epoch;
        ema_num     = 0.80f * 1.20f;
        ema_den     = 1.20f;
        cooldown    = 0u;
        backoff     = 4u;
    }

    inline float ema() const noexcept {
        return (ema_den > 1e-4f) ? (ema_num / ema_den) : 0.80f;
    }
};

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

        /* < 50 ns fast-out when the slot has no repeated bigram yet. */
        if (!cs.has_repeat()) return out;

        const uint32_t query_cap = std::min(max_avail_kd, MaxDraft);
        const M5ConsensusSuffixMatch m = cs.lookup_with_extra(
            nullptr, 0, static_cast<int>(query_cap), /*allow_2gram=*/true, min_normal_tok, num_tbl);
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
                 uint32_t proposed_kd, uint32_t accepted, bool eos_truncated) noexcept {
        if (sess >= slots_.size() || proposed_kd == 0u) return;
        CopySuffixSlotState& st = slots_[sess];
        /* 0-sync stale guard: ignore feedback if slot moved to a newer request epoch. */
        if (st.bound_epoch != proposal_epoch) {
            ++st.stale_rejects;
            return;
        }
        st.drafted  += proposed_kd;
        st.accepted += accepted;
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
