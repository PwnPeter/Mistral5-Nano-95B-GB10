#pragma once
/* Long-prompt gang prefill (equal-finish-time co-scheduling of similar-length long prompts).
 *
 * Why: the SRPT + equal-length FIFO band ordering hands the WHOLE prefill-wave budget to the
 * oldest of N concurrent, near-equal long prompts (e.g. 4 x 100K tokens). Prefills then finish
 * strictly one after another (TTFT 16 / 33 / 52 / 67 s on GB10). Every early finisher decodes
 * at a dribble (one speculative decode tick per multi-second prefill wave), and those interleaved
 * B=1 decode ticks halve the remaining prefill quantum (concurrent quantum 4096 vs solo 8192).
 *
 * How: when >= 2 non-starved PREFILLING candidates are "long" (total prompt >= min_prompt_tokens)
 * and have similar remaining work (rem_i <= min_rem * (100 + slack_pct) / 100), the wave budget
 * left after any shorter/starved candidates is split across that gang PROPORTIONALLY to each
 * member's remaining tokens. The ratios rem_i / sum(rem) are invariant under proportional
 * progress, so every member reaches its final wave together and the whole gang enters decode as
 * one batch (one weight stream per decode step for all members instead of per-stream dribbles).
 * Shorter prompts keep strict SRPT priority; starved prompts keep their anti-starvation slice.
 *
 * Knobs (read once per scheduler instance):
 *   SPARKLES_LONG_PREFILL_GANG=0|1                 (default 1; 0 restores pure SRPT + FIFO band)
 *   SPARKLES_LONG_PREFILL_GANG_MIN_TOKENS=<n>      (default 32768; total prompt tokens)
 *   SPARKLES_LONG_PREFILL_GANG_SLACK_PCT=<p>       (default 25; remaining-length similarity)
 *
 * Pure header, no model or CUDA dependency: unit-tested by tests/test_prefill_gang.cpp. */

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace sparkles {

struct PrefillGangConfig {
    bool     enabled           = true;
    uint32_t min_prompt_tokens = 32768u;
    uint32_t slack_pct         = 25u;
    /* Smallest per-member share worth ganging for (keeps tiny mixed quanta on plain SRPT). */
    uint32_t min_member_share  = 256u;
};

inline uint32_t prefill_gang_parse_env_u32(const char* name, uint32_t def_val, uint32_t lo, uint32_t hi) {
    const char* v = std::getenv(name);
    if (!v || !*v) return def_val;
    while (*v == ' ' || *v == '\t') ++v;
    if (*v == '\0' || *v == '-') return def_val;
    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(v, &end, 10);
    if (end == v || errno == ERANGE) return def_val;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0') return def_val;
    if (parsed < (unsigned long long)lo) return lo;
    if (parsed > (unsigned long long)hi) return hi;
    return (uint32_t)parsed;
}

inline PrefillGangConfig prefill_gang_config_from_env() {
    PrefillGangConfig g{};
    g.enabled           = prefill_gang_parse_env_u32("SPARKLES_LONG_PREFILL_GANG", 1u, 0u, 1u) != 0u;
    g.min_prompt_tokens = prefill_gang_parse_env_u32("SPARKLES_LONG_PREFILL_GANG_MIN_TOKENS",
                                                     g.min_prompt_tokens, 64u,
                                                     std::numeric_limits<uint32_t>::max());
    g.slack_pct         = prefill_gang_parse_env_u32("SPARKLES_LONG_PREFILL_GANG_SLACK_PCT",
                                                     g.slack_pct, 0u, 1000u);
    return g;
}

/* Marks gang members in in_gang[0..K) and returns the member count. Returns 0 (and clears the
 * mask) when gang prefill is disabled or fewer than 2 candidates qualify, so callers keep the
 * plain SRPT allocation. A candidate qualifies when it is not starved, its total prompt length is
 * >= cfg.min_prompt_tokens, and either its remaining length is within slack of the shortest such
 * candidate or it was already a gang member (sticky[i] != 0, may be nullptr). Stickiness matters:
 * a checkpoint snap or a leftover top-up can push one member just outside the slack window, and
 * without hysteresis plain SRPT would then hand that member the whole budget and re-serialize the
 * gang; proportional shares re-converge the members' finish wave instead. */
inline uint32_t select_prefill_gang(const PrefillGangConfig& cfg, size_t K,
                                    const uint32_t* rem, const uint32_t* total_len,
                                    const uint8_t* starved, const uint8_t* sticky,
                                    uint8_t* in_gang) {
    for (size_t i = 0u; i < K; ++i) in_gang[i] = 0u;
    if (!cfg.enabled || K < 2u) return 0u;

    uint32_t min_rem = std::numeric_limits<uint32_t>::max();
    uint32_t n_long  = 0u;
    for (size_t i = 0u; i < K; ++i) {
        if (starved[i] || rem[i] == 0u || total_len[i] < cfg.min_prompt_tokens) continue;
        ++n_long;
        if (rem[i] < min_rem) min_rem = rem[i];
    }
    if (n_long < 2u) return 0u;

    const uint64_t limit = ((uint64_t)min_rem * (100ull + (uint64_t)cfg.slack_pct)) / 100ull;
    uint32_t n = 0u;
    for (size_t i = 0u; i < K; ++i) {
        if (starved[i] || rem[i] == 0u || total_len[i] < cfg.min_prompt_tokens) continue;
        if ((uint64_t)rem[i] <= limit || (sticky && sticky[i])) {
            in_gang[i] = 1u;
            ++n;
        }
    }
    if (n < 2u) {
        for (size_t i = 0u; i < K; ++i) in_gang[i] = 0u;
        return 0u;
    }
    return n;
}

/* Splits `budget` tokens across gang members proportionally to their remaining tokens.
 *  - sum(rem over gang) <= budget: every member gets its full remainder (all finish this wave).
 *  - otherwise: share_i = floor(rem_i * budget / sum) rounded down to a multiple of 32, then the
 *    leftover is handed out in 32-token units to the members with the most work left (a member
 *    whose leftover work is <= 32 tokens is completed exactly). sum(share) <= budget always, and
 *    a share never exceeds its member's remainder.
 * share[] entries of non-members are set to 0. Returns sum(share). */
inline uint32_t split_prefill_gang_budget(size_t K, const uint32_t* rem, const uint8_t* in_gang,
                                          uint32_t budget, uint32_t* share) {
    uint64_t total = 0ull;
    for (size_t i = 0u; i < K; ++i) {
        share[i] = 0u;
        if (in_gang[i]) total += rem[i];
    }
    if (total == 0ull || budget == 0u) return 0u;
    if (total <= (uint64_t)budget) {
        for (size_t i = 0u; i < K; ++i) {
            if (in_gang[i]) share[i] = rem[i];
        }
        return (uint32_t)total;
    }

    uint64_t used = 0ull;
    for (size_t i = 0u; i < K; ++i) {
        if (!in_gang[i]) continue;
        uint64_t s = ((uint64_t)rem[i] * (uint64_t)budget) / total; /* < rem[i] since budget < total */
        s &= ~31ull;
        share[i] = (uint32_t)s;
        used += s;
    }
    uint64_t leftover = (uint64_t)budget - used;
    while (leftover > 0ull) {
        size_t   best      = K;
        uint32_t best_left = 0u;
        for (size_t i = 0u; i < K; ++i) {
            if (!in_gang[i]) continue;
            const uint32_t left = rem[i] - share[i];
            if (left > best_left) {
                best_left = left;
                best      = i;
            }
        }
        if (best == K) break;                       /* every member already completes this wave */
        uint64_t add = 0ull;
        if (best_left <= 32u && (uint64_t)best_left <= leftover) {
            add = best_left;                        /* exact completion, no alignment needed */
        } else if (leftover >= 32ull) {
            add = 32ull;
        } else {
            break;                                  /* < 32 tokens left over: keep shares aligned */
        }
        share[best] += (uint32_t)add;
        leftover    -= add;
    }
    return (uint32_t)((uint64_t)budget - leftover);
}

/* Completion-aligned packed prefill wave yield (W18 B2 / P1-08):
 * Once at least one non-gang prompt in the wave has completed its full remaining prefill
 * (`finished_non_gang == true`) AND `budget >= 1024` AND the wave has already accumulated
 * meaningful Tensor-Core work (`wave_tokens >= min(budget / 2, 1024)`, strictly >= 512),
 * stop packing partial slices of longer prompts (`next_rem > rem_budget`) so the completing
 * prompt flushes its first token immediately without extra TTFT latency or <=512 cliff waves. */
inline bool completion_aligned_prefill_from_env() {
    return prefill_gang_parse_env_u32("SPARKLES_COMPLETION_ALIGNED_PREFILL", 1u, 0u, 1u) != 0u;
}

inline bool should_yield_completion_aligned_wave(bool enabled,
                                                 bool finished_non_gang,
                                                 uint32_t next_rem,
                                                 uint32_t rem_budget,
                                                 uint32_t wave_tokens,
                                                 uint32_t budget) {
    if (!enabled || !finished_non_gang || next_rem <= rem_budget || budget < 1024u) return false;
    const uint32_t half_b = budget / 2u;
    const uint32_t min_tc_work = (half_b < 1024u) ? half_b : 1024u;
    return wave_tokens >= min_tc_work;
}

/* Post-snapshot tiny-tail flush predicate (W18 B2):
 * When no active decoders are competing (`active_decodes == 0`) and a prompt just landed on a
 * prompt-end / pre-[THINK][/THINK] snapshot (`save_ckpt_type == 3`) leaving a tiny tail
 * (`1 <= rem_tail <= 256` tokens), flush that tiny tail immediately in the same scheduler tick
 * so its first token emits immediately instead of waiting behind another long prompt's chunk. */
inline constexpr uint32_t kPostSnapshotTailFlushMaxTokens = 256u;

inline bool should_flush_post_snapshot_tail(bool enabled,
                                            uint32_t active_decodes,
                                            uint32_t save_ckpt_type,
                                            uint32_t rem_tail) {
    return enabled && active_decodes == 0u && save_ckpt_type == 3u &&
           rem_tail > 0u && rem_tail <= kPostSnapshotTailFlushMaxTokens;
}

} // namespace sparkles
