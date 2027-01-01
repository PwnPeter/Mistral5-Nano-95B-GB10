#pragma once
/*
 * CPU < 20 us O(1) CopySuffix Pre-Drafter (K <= 6..8, Per-Request Isolated, 0-Sync Stale Guard)
 * Clean-room MIT implementation for Mistral 5 Nano 95B on NVIDIA Blackwell GB10 (SM121).
 *
 * Proposes exact verbatim, PromptViews, and Rename-Aware suffix continuations on code, JSON,
 * and refactoring BEFORE falling back to the MTP <-> DFlash-2 speculative drafters:
 *   - Per-request isolation: each serving slot maintains independent EMA, cooldown, rename
 *     tracker, and bound_epoch; recycling a slot or rewinding history automatically wipes
 *     prior-request state via (request_epoch, hist_rev, origin_pos) binding.
 *   - 0-sync stale guard: every proposal stamps (request_epoch, expected_pos, anchor_tok)
 *     against M5ConsensusSuffix::epoch()/next_pos()/last_tok() and re-checks before use,
 *     guaranteeing zero stale proposals across slot reuse or rollbacks with 0 GPU syncs.
 *   - Rename-Aware tracking (adapted from jesdga95/basalt MIT commits b964be0f90..450076d75e):
 *     learns up to 8 request-local identifier renames (<= 8 tokens per side, 3-token resync,
 *     whole-in-prompt bound, longest-prefix rule, lookahead copy rollback, control-token barrier).
 *   - Control-token barrier: never proposes or learns special/control tokens (< min_normal_tok).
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

/* Default-ON env override for Rename-Aware CopySuffix (set SPARKLES_M5_COPY_SUFFIX_RENAME=0 to disable). */
inline bool copy_suffix_rename_env_enabled() noexcept {
    const char* v = std::getenv("SPARKLES_M5_COPY_SUFFIX_RENAME");
    if (!v || !*v) return true;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0;
}

enum class CopySuffixSource : uint8_t {
    None       = 0u,
    Raw        = 1u,
    PromptView = 2u,
    Rename     = 3u
};

/*
 * Per-request Rename-Aware Suffix Cursor & Table (MIT, adapted from jesdga95/basalt
 * commits b964be0f90, 2ab6e5bc96, 52dfadf5a2, d0d2ae3d9e, and 450076d75e).
 *
 * Tracks a prompt-side cursor and up to kRenames (8) learned old->new token spans
 * (<= kRenameLen = 8 tokens per side) delimited by kResync = 3 matching prompt tokens:
 *   - Whole-in-prompt bound: an old name must lie strictly inside [0, prompt_end)
 *     (never learned or matched past prompt_end into the model's own reply).
 *   - Longest-prefix rule: when multiple old names match at cursor.next, the longest wins.
 *   - Safe rollback: lookahead (propose_after) advances strictly on a local state copy;
 *     committed rejection where the reply keeps the old name forgets the broken rename
 *     and continues copying seamlessly.
 *   - Control-token barrier: neither learned renames nor emitted continuations cross
 *     special/control tokens (< min_normal_tok).
 */
struct RenameSuffixTracker {
    static constexpr int      kRenames      = 8;
    static constexpr int      kRenameLen    = 8;
    static constexpr int      kResync       = 3;
    static constexpr uint32_t kMaxCatchup   = 256u; /* Strict O(1) latency ceiling */

    struct Cursor {
        bool   active  = false;
        size_t next    = 0u; /* Index in hist_ of next expected source token */
        int    match   = 0;  /* Tokens reproduced up to here (including renames) */
        int    rename  = -1; /* Active rename slot index, or -1 */
        int    written = 0;  /* Number of replacement tokens already observed */
    };

    struct Rename {
        int32_t from[kRenameLen] = {};
        int32_t to[kRenameLen]   = {};
        int     n_from           = 0;
        int     n_to             = 0;
    };

    struct Renames {
        Rename kept[kRenames]{};
        int    evict     = 0;
        size_t prompt    = 0u; /* Exclusive end of prompt inside hist_ */
        bool   has_break = false;
        size_t source    = 0u; /* Prompt index where cursor broke (valid iff has_break) */
        size_t reply     = 0u; /* History index where reply diverged (valid iff has_break) */
    };

    Cursor   cursor{};
    Renames  renames{};
    uint64_t synced_rev     = 0ull;
    int      synced_origin  = 0;
    uint32_t synced_abs_pos = 0u;
    bool     initialized    = false;

    inline void reset() noexcept {
        cursor         = Cursor{};
        renames        = Renames{};
        synced_rev     = 0ull;
        synced_origin  = 0;
        synced_abs_pos = 0u;
        initialized    = false;
    }

    inline bool has_any_rename() const noexcept {
        for (int i = 0; i < kRenames; ++i) {
            if (renames.kept[i].n_from > 0) return true;
        }
        return false;
    }

    inline bool active() const noexcept {
        return cursor.active || renames.has_break || has_any_rename();
    }

    inline int active_rename_count() const noexcept {
        int cnt = 0;
        for (int i = 0; i < kRenames; ++i) {
            if (renames.kept[i].n_from > 0) ++cnt;
        }
        return cnt;
    }

    /* Expected next token at cursor c; enters longest matching prompt-side rename if applicable. */
    template <class At>
    static inline int32_t expect(Cursor& c, const Renames& r, const At& at, size_t end) noexcept {
        const size_t stop  = std::min(end, r.prompt); /* Old name must stand whole in the prompt */
        const bool   enter = (c.rename < 0 && c.next < stop);
        for (int i = 0, longest = 0; enter && i < kRenames; ++i) {
            const Rename& x = r.kept[i];
            if (x.n_from <= longest) continue; /* Longest-prefix rule (450076d75e) */
            if (c.next + static_cast<size_t>(x.n_from) > stop) continue;
            int k = 0;
            while (k < x.n_from && at(c.next + static_cast<size_t>(k)) == x.from[k]) ++k;
            if (k == x.n_from) {
                c.rename = i;
                longest  = k;
            }
        }
        return (c.rename < 0) ? at(c.next) : r.kept[c.rename].to[c.written];
    }

    /* Advance cursor by one observed token; returns false if token diverges. */
    template <class At>
    static inline bool follow(Cursor& c, const Renames& r, int32_t token,
                              const At& at, size_t end) noexcept {
        if (!c.active || c.next >= end || expect(c, r, at, end) != token) return false;
        ++c.match;
        if (c.rename < 0) {
            ++c.next;
        } else {
            const Rename& x = r.kept[c.rename];
            if (++c.written == x.n_to) {
                c.next   += static_cast<size_t>(x.n_from);
                c.rename  = -1;
                c.written = 0;
            }
        }
        return true;
    }

    /* Read up to max_k predicted continuation tokens from cursor copy without mutating state.
     * Stops strictly before control tokens (< min_normal_tok) or end of history. */
    template <class At>
    static inline int read(Cursor c, const Renames& r, const At& at, size_t end,
                           int max_k, int32_t* out, int32_t min_normal_tok,
                           bool* out_used_rename = nullptr) noexcept {
        if (out_used_rename) *out_used_rename = false;
        if (!c.active || max_k <= 0) return 0;
        int k = 0;
        while (k < max_k && c.next < end) {
            const int32_t tok = expect(c, r, at, end);
            if (tok < min_normal_tok) break;
            if (c.rename >= 0 && out_used_rename) *out_used_rename = true;
            out[k] = tok;
            if (!follow(c, r, tok, at, end)) break;
            ++k;
        }
        return k;
    }

    /* After a break inside the prompt, wait for kResync (3) matching prompt tokens to learn a rename. */
    template <class At>
    static inline void learn_rename(Cursor& c, Renames& r, const At& at, size_t end,
                                    int32_t min_normal_tok) noexcept {
        if (!r.has_break || end < r.reply) return;
        const int64_t diff_to = static_cast<int64_t>(end - r.reply) - kResync;
        if (diff_to < 0) return;
        const int n_to = static_cast<int>(diff_to);

        /* Whole-in-prompt bound with signed overflow-safe subtraction (d0d2ae3d9e). */
        if (r.prompt <= r.source || r.prompt - r.source < static_cast<size_t>(kResync)) {
            r.has_break = false;
            return;
        }
        const int64_t rem_prompt = static_cast<int64_t>(r.prompt - r.source) - kResync;
        const int     max_from   = static_cast<int>(std::min<int64_t>(kRenameLen, rem_prompt));

        auto resyncs = [&](int n_from) noexcept -> bool {
            for (int k = 0; k < kResync; ++k) {
                const size_t ri = r.reply + static_cast<size_t>(n_to + k);
                const size_t si = r.source + static_cast<size_t>(n_from + k);
                if (ri >= end || si >= r.prompt) return false;
                if (at(ri) != at(si)) return false;
            }
            return true;
        };

        int n_from = 0;
        while (n_from <= max_from && !resyncs(n_from)) ++n_from;
        if (n_from > max_from && n_to < kRenameLen) return; /* Wait for more reply tokens */

        const size_t source = r.source;
        r.has_break = false;
        if (n_from <= 0 || n_from > max_from || n_to <= 0 || n_to > kRenameLen) return;

        Rename found{};
        for (int i = 0; i < n_from; ++i) {
            const int32_t t = at(source + static_cast<size_t>(i));
            if (t < min_normal_tok) return; /* Control-token barrier on old name */
            found.from[i] = t;
        }
        for (int i = 0; i < n_to; ++i) {
            const int32_t t = at(r.reply + static_cast<size_t>(i));
            if (t < min_normal_tok) return; /* Control-token barrier on new name */
            found.to[i] = t;
        }
        found.n_from = n_from;
        found.n_to   = n_to;

        /* Never learn an identity rename (from == to). */
        if (n_from == n_to && std::equal(found.from, found.from + n_from, found.to)) return;

        /* Update existing matching old-name entry, else take first free slot, else round-robin evict. */
        int slot_idx = -1;
        for (int i = 0; i < kRenames; ++i) {
            if (r.kept[i].n_from == n_from &&
                std::equal(r.kept[i].from, r.kept[i].from + n_from, found.from)) {
                slot_idx = i;
                break;
            }
        }
        if (slot_idx < 0) {
            for (int i = 0; i < kRenames; ++i) {
                if (r.kept[i].n_from == 0) {
                    slot_idx = i;
                    break;
                }
            }
        }
        if (slot_idx < 0) {
            slot_idx = r.evict;
            r.evict  = (r.evict + 1) % kRenames;
        }
        if (c.active && c.rename == slot_idx) c = Cursor{};
        r.kept[slot_idx] = found;
    }

    /* Advance state by the committed token at hist_[end] (unified append/lookahead rule). */
    template <class At>
    static inline void advance(Cursor& c, Renames& r, const At& at, size_t end,
                               int32_t min_normal_tok) noexcept {
        while (c.active && !follow(c, r, at(end), at, end)) {
            if (c.rename >= 0) {
                r.kept[c.rename].n_from = 0;
                r.kept[c.rename].n_to   = 0;
                c.rename = -1; /* Clear before checking written == 0 (52dfadf5a2) */
                if (c.written == 0) continue; /* Reply kept the old name: retry without rename */
            }
            if (c.next < r.prompt) {
                r.has_break = true;
                r.source    = c.next;
                r.reply     = end - static_cast<size_t>(c.written);
            } else {
                r.has_break = false;
            }
            c = Cursor{};
        }
        if (r.has_break) {
            learn_rename(c, r, at, end + 1u, min_normal_tok);
        }
    }

    /* Synchronize tracker with newly committed reply tokens in cs (strictly bounded O(1)). */
    inline void sync(const M5ConsensusSuffix& cs, int32_t min_normal_tok) noexcept {
        const uint64_t rev    = cs.hist_rev();
        const int      origin = cs.origin_pos();
        const uint32_t npos   = cs.next_pos();
        const size_t   hlen   = cs.size();

        if (!cs.prompt_locked() || cs.prompt_end_rel() == 0u || hlen == 0u) {
            reset();
            synced_rev     = rev;
            synced_origin  = origin;
            synced_abs_pos = npos;
            return;
        }

        const size_t   prompt_rel = std::min(cs.prompt_end_rel(), hlen);
        const uint32_t prompt_abs = static_cast<uint32_t>(origin) + static_cast<uint32_t>(prompt_rel);

        if (!initialized || synced_rev != rev || synced_origin != origin ||
            npos < synced_abs_pos || renames.prompt != prompt_rel) {
            reset();
            renames.prompt = prompt_rel;
            synced_rev     = rev;
            synced_origin  = origin;
            synced_abs_pos = std::max(prompt_abs, (npos > kMaxCatchup) ? (npos - kMaxCatchup) : prompt_abs);
            initialized    = true;
        }

        if (npos <= synced_abs_pos) return;
        const uint32_t delta = npos - synced_abs_pos;
        if (delta > kMaxCatchup) {
            /* Bounded catch-up ceiling: discard stale cursor/break rather than stalling propose(). */
            cursor            = Cursor{};
            renames.has_break = false;
            synced_abs_pos    = npos;
            return;
        }

        const int32_t* hdata = cs.hist_data();
        auto at = [hdata](size_t q) noexcept -> int32_t { return hdata[q]; };
        for (uint32_t abs_p = synced_abs_pos; abs_p < npos; ++abs_p) {
            const int64_t rel_i = static_cast<int64_t>(abs_p) - static_cast<int64_t>(origin);
            if (rel_i < static_cast<int64_t>(prompt_rel) || rel_i >= static_cast<int64_t>(hlen)) continue;
            advance(cursor, renames, at, static_cast<size_t>(rel_i), min_normal_tok);
        }
        synced_abs_pos = npos;
    }

    /* Non-mutating lookahead proposal after hypothetical extra[0..n_extra-1] (2ab6e5bc96). */
    inline int propose_after(const M5ConsensusSuffix& cs,
                             const int32_t* extra, size_t n_extra,
                             int max_k, int32_t* out,
                             int32_t min_normal_tok,
                             int* match_out = nullptr,
                             bool* used_rename_out = nullptr) const noexcept {
        if (match_out) *match_out = 0;
        if (used_rename_out) *used_rename_out = false;
        if (!initialized || max_k <= 0 || cs.size() == 0u) return 0;

        const size_t   base_n = cs.size();
        const int32_t* hdata  = cs.hist_data();
        auto at = [hdata, base_n, extra](size_t q) noexcept -> int32_t {
            return (q < base_n) ? hdata[q] : extra[q - base_n];
        };

        Cursor  look   = cursor;
        Renames r_copy = renames;
        for (size_t i = 0u; i < n_extra; ++i) {
            advance(look, r_copy, at, base_n + i, min_normal_tok);
        }
        const size_t tot = base_n + n_extra;
        if (look.active && look.next < tot) {
            if (match_out) *match_out = std::min(look.match, M5ConsensusSuffix::MAX_MATCH);
            return read(look, r_copy, at, tot, max_k, out, min_normal_tok, used_rename_out);
        }
        /* After a break during lookahead, re-anchor via raw lookup on the virtual tail. */
        const M5ConsensusSuffixMatch m = cs.lookup_with_extra(
            extra, static_cast<int>(n_extra), max_k, /*allow_2gram=*/false, min_normal_tok, nullptr);
        if (m.best_end >= 0 && !m.from_cycle &&
            static_cast<size_t>(m.best_end) < r_copy.prompt && m.raw_match_len >= 3) {
            look        = Cursor{};
            look.active = true;
            look.next   = static_cast<size_t>(m.best_end) + 1u;
            look.match  = m.raw_match_len;
            if (match_out) *match_out = std::min(look.match, M5ConsensusSuffix::MAX_MATCH);
            return read(look, r_copy, at, tot, max_k, out, min_normal_tok, used_rename_out);
        }
        return 0;
    }
};

struct CopySuffixProposal {
    static constexpr uint32_t MaxDraft = 7u; /* Verify width K = 1 + kd <= 8 */

    bool             active           = false;
    bool             strong_consensus = false; /* match_len >= 12 || n_ties >= 2 with count >= 5 */
    bool             from_view        = false; /* proposed from per-slot isolated PromptViews copy source */
    bool             from_rename      = false; /* proposed from per-slot RenameSuffixTracker */
    CopySuffixSource source           = CopySuffixSource::None;
    uint32_t         kd               = 0u;    /* snapped into {3, 5, 7} -> K in {4, 6, 8} */
    int32_t          tokens[MaxDraft]{};
    uint64_t         request_epoch    = 0ull;  /* 0-sync stale guard: M5ConsensusSuffix::epoch() */
    uint32_t         expected_pos     = 0u;    /* 0-sync stale guard: pre_pos at proposal time */
    uint32_t         view_start       = 0u;    /* start index inside M5PromptViewIndex when from_view */
    int32_t          anchor_tok       = -1;    /* 0-sync stale guard: cur_tok at proposal time */
    int              match_len        = 0;
    int              n_ties           = 0;

    inline bool is_fresh(uint64_t cur_epoch, uint32_t cur_pos, int32_t cur_tok) const noexcept {
        return active && kd > 0u && kd <= MaxDraft &&
               request_epoch != 0ull &&
               request_epoch == cur_epoch &&
               expected_pos == cur_pos &&
               anchor_tok == cur_tok;
    }
};

struct CopySuffixSlotState {
    uint64_t            bound_epoch       = 0ull;
    float               ema_num           = 0.80f * 1.20f;
    float               ema_den           = 1.20f;
    uint32_t            cooldown          = 0u;
    uint32_t            backoff           = 4u;
    bool                view_resume_valid = false;
    uint32_t            view_resume_pos   = 0u;
    RenameSuffixTracker rename{};
    uint64_t            proposals         = 0ull;
    uint64_t            view_proposals    = 0ull;
    uint64_t            rename_proposals  = 0ull;
    uint64_t            drafted           = 0ull;
    uint64_t            accepted          = 0ull;
    uint64_t            stale_rejects     = 0ull;

    inline void reset(uint64_t epoch = 0ull) noexcept {
        bound_epoch       = epoch;
        ema_num           = 0.80f * 1.20f;
        ema_den           = 1.20f;
        cooldown          = 0u;
        backoff           = 4u;
        view_resume_valid = false;
        view_resume_pos   = 0u;
        rename.reset();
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
    static constexpr int      MinRenameSeedLen  = 3;   /* prompt-side match floor to seed rename cursor */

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

    /* Non-mutating lookahead over the slot's rename tracker for tests and launch-skip checks. */
    int propose_rename_after(uint32_t sess,
                             const M5ConsensusSuffix& cs,
                             const int32_t* extra, size_t n_extra,
                             int max_k, int32_t* out,
                             int32_t min_normal_tok = 0,
                             int* match_out = nullptr,
                             bool* used_rename_out = nullptr) const noexcept {
        if (sess >= slots_.size()) return 0;
        const CopySuffixSlotState& st = slots_[sess];
        if (st.bound_epoch != cs.epoch() || st.rename.synced_rev != cs.hist_rev()) return 0;
        return st.rename.propose_after(cs, extra, n_extra, max_k, out, min_normal_tok,
                                       match_out, used_rename_out);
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

        /* Invalidate view resume state whenever underlying history was truncated/rewritten. */
        if (st.rename.initialized && st.rename.synced_rev != cs.hist_rev()) {
            st.view_resume_valid = false;
            st.view_resume_pos   = 0u;
        }

        const bool rename_enabled = copy_suffix_rename_env_enabled() &&
                                    cs.prompt_locked() && cs.prompt_end_rel() > 0u;
        if (rename_enabled) {
            st.rename.sync(cs, min_normal_tok);
        }

        /* < 50 ns fast-out when the slot has neither a repeated bigram, PromptViews, nor live rename state. */
        if (!cs.has_repeat() && !cs.has_copy_views() && !(rename_enabled && st.rename.active())) {
            return out;
        }

        const uint32_t query_cap = std::min(max_avail_kd, MaxDraft);
        M5ConsensusSuffixMatch m{};
        if (cs.has_repeat()) {
            m = cs.lookup_with_extra(
                nullptr, 0, static_cast<int>(query_cap), /*allow_2gram=*/true, min_normal_tok, num_tbl);
        }

        /* 1. Compute exact W16 baseline winner (PromptViews vs Raw) FIRST (preserves W16 100%). */
        CopySuffixProposal w16_prop{};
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
                    const bool cool_ok = (st.cooldown == 0u) ||
                                         (vm.match_len >= CooldownBypassLen && valid_n >= ProbeDraft) ||
                                         (vm.resumed && vm.match_len >= 8);
                    if (cool_ok) {
                        uint32_t depth_cap = query_cap;
                        if (!strong_view && !vm.resumed && vm.match_len < StrongMatchLen && st.ema() < 0.85f) {
                            depth_cap = std::min(depth_cap, ProbeDraft);
                        }
                        const uint32_t kd = snap_copy_kd(std::min(depth_cap, valid_n));
                        if (kd >= MinDraft) {
                            w16_prop.active           = true;
                            w16_prop.strong_consensus = strong_view;
                            w16_prop.from_view        = true;
                            w16_prop.source           = CopySuffixSource::PromptView;
                            w16_prop.kd               = kd;
                            for (uint32_t i = 0u; i < kd; ++i) w16_prop.tokens[i] = vm.tokens[i];
                            w16_prop.request_epoch    = cur_epoch;
                            w16_prop.expected_pos     = pre_pos;
                            w16_prop.view_start       = vm.start_pos;
                            w16_prop.anchor_tok       = cur_tok;
                            w16_prop.match_len        = vm.match_len;
                            w16_prop.n_ties           = vm.resumed ? 2 : 1;
                        }
                    }
                }
            }
        }

        if (!w16_prop.active && m.raw_count >= static_cast<int>(MinDraft) && m.match_len >= 2) {
            uint32_t valid_n = 0u;
            const uint32_t raw_lim = std::min<uint32_t>(static_cast<uint32_t>(m.raw_count), query_cap);
            while (valid_n < raw_lim && m.tokens[valid_n] >= min_normal_tok) {
                ++valid_n;
            }
            if (valid_n >= MinDraft) {
                const uint32_t consensus_n = std::min<uint32_t>(
                    (m.count > 0) ? static_cast<uint32_t>(m.count) : 0u, valid_n);
                const bool strong_consensus =
                    (consensus_n >= 5u) && (m.match_len >= 12 || m.n_ties >= 2);
                const bool multi_tie_copy =
                    (!in_think) && (m.n_ties >= 2) && (consensus_n >= MinDraft);
                const bool verbatim_copy =
                    (!in_think) && (m.match_len >= MinVerbatimMatch) && (valid_n >= ProbeDraft);
                if (strong_consensus || multi_tie_copy || verbatim_copy) {
                    const bool cool_ok = (st.cooldown == 0u) ||
                                         (m.match_len >= CooldownBypassLen && valid_n >= ProbeDraft) ||
                                         (m.n_ties >= 4 && consensus_n >= MinDraft);
                    if (cool_ok) {
                        uint32_t depth_cap = query_cap;
                        if (!strong_consensus && m.n_ties < 2 && m.match_len < StrongMatchLen && st.ema() < 0.85f) {
                            depth_cap = std::min(depth_cap, ProbeDraft);
                        }
                        const uint32_t usable = (strong_consensus || verbatim_copy) ? valid_n : consensus_n;
                        const uint32_t kd = snap_copy_kd(std::min(depth_cap, usable));
                        if (kd >= MinDraft) {
                            w16_prop.active           = true;
                            w16_prop.strong_consensus = strong_consensus;
                            w16_prop.source           = CopySuffixSource::Raw;
                            w16_prop.kd               = kd;
                            for (uint32_t i = 0u; i < kd; ++i) w16_prop.tokens[i] = m.tokens[i];
                            w16_prop.request_epoch    = cur_epoch;
                            w16_prop.expected_pos     = pre_pos;
                            w16_prop.anchor_tok       = cur_tok;
                            w16_prop.match_len        = m.match_len;
                            w16_prop.n_ties           = m.n_ties;
                        }
                    }
                }
            }
        }

        /* 2. Rename-Aware cursor update & deterministic proposal evaluation. */
        CopySuffixProposal rename_prop{};
        bool rename_applied = false;
        if (rename_enabled) {
            const size_t hlen = cs.size();
            const size_t prompt_rel = st.rename.renames.prompt;
            const int32_t* hdata = cs.hist_data();
            auto at = [hdata](size_t q) noexcept -> int32_t { return hdata[q]; };

            /* If cursor is not locked yet, seed it from a verified compatible prompt-side match
             * (never from synthetic numeric cycle prediction or reply-side self-echoes). */
            if (!st.rename.cursor.active && !m.from_cycle &&
                m.best_end >= 0 && m.raw_match_len >= MinRenameSeedLen &&
                static_cast<size_t>(m.best_end) < prompt_rel &&
                static_cast<size_t>(m.best_end) + 1u < hlen) {
                st.rename.cursor.active  = true;
                st.rename.cursor.next    = static_cast<size_t>(m.best_end) + 1u;
                st.rename.cursor.match   = m.raw_match_len;
                st.rename.cursor.rename  = -1;
                st.rename.cursor.written = 0;
            }

            if (st.rename.cursor.active && st.rename.cursor.next < hlen) {
                int32_t rbuf[MaxDraft]{};
                bool used_ren = false;
                const int r_n = RenameSuffixTracker::read(
                    st.rename.cursor, st.rename.renames, at, hlen,
                    static_cast<int>(query_cap), rbuf, min_normal_tok, &used_ren);
                const int r_ml = std::min(st.rename.cursor.match, M5ConsensusSuffix::MAX_MATCH);
                const uint32_t valid_n = (r_n > 0) ? static_cast<uint32_t>(r_n) : 0u;

                /* Only emit a Rename proposal when a learned rename actually applies OR when the
                 * cursor has already crossed a rename (r_ml > m.raw_match_len with active renames),
                 * leaving non-rename verbatim/PromptViews paths 100% identical to W16. */
                const bool rename_relevant =
                    used_ren || (st.rename.has_any_rename() && r_ml > m.raw_match_len && r_ml >= MinVerbatimMatch);
                if (rename_relevant && valid_n >= MinDraft) {
                    const int min_r_ml = used_ren ? MinRenameSeedLen : MinVerbatimMatch;
                    if (r_ml >= min_r_ml) {
                        const bool strong_rename = (valid_n >= 5u) && (r_ml >= 12);
                        const bool allow_rename  = strong_rename || (!in_think && (used_ren || valid_n >= ProbeDraft));
                        if (allow_rename) {
                            const bool cool_ok = (st.cooldown == 0u) ||
                                                 (r_ml >= CooldownBypassLen && valid_n >= ProbeDraft);
                            if (cool_ok) {
                                uint32_t depth_cap = query_cap;
                                if (!strong_rename && r_ml < StrongMatchLen && st.ema() < 0.85f) {
                                    depth_cap = std::min(depth_cap, ProbeDraft);
                                }
                                const uint32_t kd = snap_copy_kd(std::min(depth_cap, valid_n));
                                if (kd >= MinDraft) {
                                    rename_applied               = used_ren;
                                    rename_prop.active           = true;
                                    rename_prop.strong_consensus = strong_rename;
                                    rename_prop.from_rename      = true;
                                    rename_prop.source           = CopySuffixSource::Rename;
                                    rename_prop.kd               = kd;
                                    for (uint32_t i = 0u; i < kd; ++i) rename_prop.tokens[i] = rbuf[i];
                                    rename_prop.request_epoch    = cur_epoch;
                                    rename_prop.expected_pos     = pre_pos;
                                    rename_prop.anchor_tok       = cur_tok;
                                    rename_prop.match_len        = r_ml;
                                    rename_prop.n_ties           = 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        /* 3. Deterministic arbitration: W16 winner stands unless an eligible rename substitution
         *    actually applies (and beats any active PromptViews match length) or W16 had no proposal. */
        bool pick_rename = false;
        if (rename_prop.active) {
            if (!w16_prop.active) {
                pick_rename = true;
            } else if (w16_prop.source == CopySuffixSource::PromptView) {
                pick_rename = rename_applied && (rename_prop.match_len >= w16_prop.match_len);
            } else {
                /* Raw verbatim match: rename substitution beats unrenamed raw continuation when
                 * the rename cursor actually substitutes a learned name or holds a strictly longer match. */
                pick_rename = rename_applied || (rename_prop.match_len > w16_prop.match_len);
            }
        }

        if (pick_rename) {
            ++st.proposals;
            ++st.rename_proposals;
            return rename_prop;
        }
        if (w16_prop.active) {
            ++st.proposals;
            if (w16_prop.from_view) ++st.view_proposals;
            return w16_prop;
        }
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
