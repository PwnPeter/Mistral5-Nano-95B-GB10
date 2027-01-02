/* Host unit tests for the long-prompt gang prefill allocator (src/sparkles_prefill_gang.h).
 * Pure C++17, no CUDA: built and run by `make test-cpu`. */
#include "sparkles_prefill_gang.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace sparkles;

static int g_checks = 0;
#define CHECK(cond)                                                                 \
    do {                                                                            \
        ++g_checks;                                                                 \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

/* Invariants of one split: sum <= budget, share <= rem, non-members get 0, shares are multiples of
 * 32 unless they complete the member, and the full budget is used up to < 32 tokens when the gang
 * cannot finish in this wave. */
static void check_split_invariants(const std::vector<uint32_t>& rem, const std::vector<uint8_t>& in_gang,
                                   uint32_t budget, const std::vector<uint32_t>& share, uint32_t ret) {
    uint64_t sum = 0ull, total = 0ull;
    for (size_t i = 0u; i < rem.size(); ++i) {
        if (!in_gang[i]) {
            CHECK(share[i] == 0u);
            continue;
        }
        total += rem[i];
        CHECK(share[i] <= rem[i]);
        if (share[i] != rem[i]) CHECK((share[i] & 31u) == 0u);
        sum += share[i];
    }
    CHECK(sum == ret);
    CHECK(sum <= budget);
    if (total <= budget) {
        CHECK(sum == total);
    } else {
        CHECK((uint64_t)budget - sum < 32ull);
    }
}

/* Runs waves of `budget` until every member finishes; returns the wave index at which each
 * member completed (no checkpoint snapping: a pure model of the allocator). */
static std::vector<uint32_t> simulate_finish_waves(std::vector<uint32_t> rem, uint32_t budget) {
    const size_t K = rem.size();
    std::vector<uint8_t>  in_gang(K, 1u);
    std::vector<uint32_t> share(K, 0u);
    std::vector<uint32_t> done_at(K, 0u);
    for (uint32_t wave = 1u; wave < 100000u; ++wave) {
        bool any = false;
        for (size_t i = 0u; i < K; ++i) {
            in_gang[i] = rem[i] > 0u ? 1u : 0u;
            any = any || rem[i] > 0u;
        }
        if (!any) break;
        const uint32_t ret = split_prefill_gang_budget(K, rem.data(), in_gang.data(), budget, share.data());
        check_split_invariants(rem, in_gang, budget, share, ret);
        CHECK(ret > 0u);
        for (size_t i = 0u; i < K; ++i) {
            if (!in_gang[i]) continue;
            rem[i] -= share[i];
            if (rem[i] == 0u) done_at[i] = wave;
        }
    }
    return done_at;
}

static void test_selection() {
    PrefillGangConfig cfg{};
    cfg.enabled = true;
    cfg.min_prompt_tokens = 32768u;
    cfg.slack_pct = 25u;

    /* 4 x ~100K with an 8K head start for the first stream: all four qualify. */
    {
        const uint32_t rem[4]   = {92000u, 100100u, 99800u, 100000u};
        const uint32_t tot[4]   = {100200u, 100100u, 99800u, 100000u};
        const uint8_t  stv[4]   = {0u, 0u, 0u, 0u};
        uint8_t        mask[4]  = {9u, 9u, 9u, 9u};
        CHECK(select_prefill_gang(cfg, 4u, rem, tot, stv, nullptr, mask) == 4u);
        for (int i = 0; i < 4; ++i) CHECK(mask[i] == 1u);
    }
    /* Short prompts never join; dissimilar long prompts stay on SRPT. */
    {
        const uint32_t rem[4] = {2000u, 100000u, 50000u, 104000u};
        const uint32_t tot[4] = {2000u, 100000u, 50000u, 104000u};
        const uint8_t  stv[4] = {0u, 0u, 0u, 0u};
        uint8_t        mask[4];
        /* min long rem = 50000 -> limit 62500: only the 50K prompt qualifies -> no gang. */
        CHECK(select_prefill_gang(cfg, 4u, rem, tot, stv, nullptr, mask) == 0u);
        for (int i = 0; i < 4; ++i) CHECK(mask[i] == 0u);
    }
    {
        const uint32_t rem[3] = {2000u, 100000u, 104000u};
        const uint32_t tot[3] = {2000u, 100000u, 104000u};
        const uint8_t  stv[3] = {0u, 0u, 0u};
        uint8_t        mask[3];
        CHECK(select_prefill_gang(cfg, 3u, rem, tot, stv, nullptr, mask) == 2u);
        CHECK(mask[0] == 0u && mask[1] == 1u && mask[2] == 1u);
    }
    /* Starved candidates keep their anti-starvation slice instead of joining. */
    {
        const uint32_t rem[3] = {100000u, 100000u, 100000u};
        const uint32_t tot[3] = {100000u, 100000u, 100000u};
        const uint8_t  stv[3] = {0u, 1u, 0u};
        uint8_t        mask[3];
        CHECK(select_prefill_gang(cfg, 3u, rem, tot, stv, nullptr, mask) == 2u);
        CHECK(mask[0] == 1u && mask[1] == 0u && mask[2] == 1u);
    }
    /* Members keep qualifying near the end of their prompts (total length, not remaining, gates). */
    {
        const uint32_t rem[2] = {300u, 310u};
        const uint32_t tot[2] = {100000u, 100010u};
        const uint8_t  stv[2] = {0u, 0u};
        uint8_t        mask[2];
        CHECK(select_prefill_gang(cfg, 2u, rem, tot, stv, nullptr, mask) == 2u);
    }
    /* Sticky members stay in the gang after drifting outside the slack window. */
    {
        const uint32_t rem[4]    = {15520u, 19616u, 19616u, 19616u}; /* 26% apart after a snap */
        const uint32_t tot[4]    = {36000u, 36000u, 36000u, 36000u};
        const uint8_t  stv[4]    = {0u, 0u, 0u, 0u};
        const uint8_t  sticky[4] = {1u, 1u, 1u, 1u};
        uint8_t        mask[4];
        CHECK(select_prefill_gang(cfg, 4u, rem, tot, stv, nullptr, mask) == 0u);
        CHECK(select_prefill_gang(cfg, 4u, rem, tot, stv, sticky, mask) == 4u);
        const uint8_t stv2[4] = {0u, 1u, 0u, 0u};               /* starvation still wins */
        CHECK(select_prefill_gang(cfg, 4u, rem, tot, stv2, sticky, mask) == 3u);
        CHECK(mask[1] == 0u);
    }
    /* Prompts below the long threshold (e.g. the 15.5K staggered-C4 suite) never gang. */
    {
        const uint32_t rem[4] = {15500u, 15700u, 16100u, 15200u};
        const uint8_t  stv[4] = {0u, 0u, 0u, 0u};
        uint8_t        mask[4];
        CHECK(select_prefill_gang(cfg, 4u, rem, rem, stv, nullptr, mask) == 0u);
    }
    /* Kill switch. */
    {
        PrefillGangConfig off = cfg;
        off.enabled = false;
        const uint32_t rem[2] = {100000u, 100000u};
        const uint8_t  stv[2] = {0u, 0u};
        uint8_t        mask[2];
        CHECK(select_prefill_gang(off, 2u, rem, rem, stv, nullptr, mask) == 0u);
    }
}

static void test_split_and_equal_finish() {
    /* Proportional split of an 8192-token wave over 4 near-equal 100K prompts. */
    {
        const std::vector<uint32_t> rem = {92000u, 100100u, 99800u, 100000u};
        const std::vector<uint8_t>  g   = {1u, 1u, 1u, 1u};
        std::vector<uint32_t> share(4u, 0u);
        const uint32_t ret = split_prefill_gang_budget(4u, rem.data(), g.data(), 8192u, share.data());
        check_split_invariants(rem, g, 8192u, share, ret);
        CHECK(ret == 8192u);
        for (int i = 0; i < 4; ++i) CHECK(share[i] >= 1888u && share[i] <= 2176u);
        CHECK(share[0] < share[1]); /* the head-start stream gets proportionally less */
    }
    /* All members finish in the SAME wave under repeated proportional waves. */
    {
        const std::vector<uint32_t> waves = simulate_finish_waves({92000u, 100100u, 99800u, 100000u}, 8192u);
        for (int i = 1; i < 4; ++i) CHECK(waves[i] == waves[0]);
        CHECK(waves[0] >= 48u && waves[0] <= 49u); /* ceil(391900 / 8192) = 48, < 32 tok/wave slack */
    }
    {
        const std::vector<uint32_t> waves = simulate_finish_waves({100000u, 100000u, 100000u, 100000u}, 4096u);
        for (int i = 1; i < 4; ++i) CHECK(waves[i] == waves[0]);
    }
    /* Whole gang fits: everyone gets the exact remainder. */
    {
        const std::vector<uint32_t> rem = {1u, 1u, 1u, 1u};
        const std::vector<uint8_t>  g   = {1u, 1u, 1u, 1u};
        std::vector<uint32_t> share(4u, 0u);
        CHECK(split_prefill_gang_budget(4u, rem.data(), g.data(), 8192u, share.data()) == 4u);
        for (int i = 0; i < 4; ++i) CHECK(share[i] == 1u);
    }
    /* Non-members untouched, zero budget is a no-op. */
    {
        const std::vector<uint32_t> rem = {5000u, 40000u, 41000u};
        const std::vector<uint8_t>  g   = {0u, 1u, 1u};
        std::vector<uint32_t> share(3u, 7u);
        CHECK(split_prefill_gang_budget(3u, rem.data(), g.data(), 0u, share.data()) == 0u);
        for (int i = 0; i < 3; ++i) CHECK(share[i] == 0u);
        const uint32_t ret = split_prefill_gang_budget(3u, rem.data(), g.data(), 4096u, share.data());
        check_split_invariants(rem, g, 4096u, share, ret);
        CHECK(share[0] == 0u);
    }
    /* Randomized invariants + equal-finish property over similar-length gangs. */
    std::mt19937 rng(0x51ab1e5u);
    for (int it = 0; it < 3000; ++it) {
        const size_t K = 2u + (size_t)(rng() % 15u);
        const uint32_t base = 33000u + (uint32_t)(rng() % 200000u);
        std::vector<uint32_t> rem(K);
        std::vector<uint8_t>  g(K);
        for (size_t i = 0u; i < K; ++i) {
            rem[i] = base + (uint32_t)(rng() % (base / 4u + 1u));
            g[i]   = (uint8_t)((rng() % 5u) != 0u);
        }
        const uint32_t budgets[4] = {256u, 4096u, 8192u, 16384u};
        const uint32_t budget = budgets[rng() % 4u];
        std::vector<uint32_t> share(K, 0u);
        const uint32_t ret = split_prefill_gang_budget(K, rem.data(), g.data(), budget, share.data());
        check_split_invariants(rem, g, budget, share, ret);
        if (it % 10 == 0 && budget >= 4096u) {
            const std::vector<uint32_t> waves = simulate_finish_waves(rem, budget);
            uint32_t lo = waves[0], hi = waves[0];
            for (uint32_t w : waves) { lo = std::min(lo, w); hi = std::max(hi, w); }
            /* 32-token alignment may defer a few-token tail by one wave at most. */
            CHECK(hi - lo <= 1u);
        }
    }
}

static void test_env_parsing() {
    unsetenv("SPARKLES_LONG_PREFILL_GANG");
    unsetenv("SPARKLES_LONG_PREFILL_GANG_MIN_TOKENS");
    unsetenv("SPARKLES_LONG_PREFILL_GANG_SLACK_PCT");
    PrefillGangConfig d = prefill_gang_config_from_env();
    CHECK(d.enabled && d.min_prompt_tokens == 32768u && d.slack_pct == 25u);

    setenv("SPARKLES_LONG_PREFILL_GANG", "0", 1);
    setenv("SPARKLES_LONG_PREFILL_GANG_MIN_TOKENS", "65536", 1);
    setenv("SPARKLES_LONG_PREFILL_GANG_SLACK_PCT", "10", 1);
    PrefillGangConfig e = prefill_gang_config_from_env();
    CHECK(!e.enabled && e.min_prompt_tokens == 65536u && e.slack_pct == 10u);

    setenv("SPARKLES_LONG_PREFILL_GANG", "yes", 1);           /* garbage -> default (on) */
    setenv("SPARKLES_LONG_PREFILL_GANG_MIN_TOKENS", "-5", 1);  /* negative -> default */
    setenv("SPARKLES_LONG_PREFILL_GANG_SLACK_PCT", "99999", 1);/* clamped */
    PrefillGangConfig f = prefill_gang_config_from_env();
    CHECK(f.enabled && f.min_prompt_tokens == 32768u && f.slack_pct == 1000u);

    setenv("SPARKLES_LONG_PREFILL_GANG_MIN_TOKENS", "8", 1);   /* clamped to 64 */
    CHECK(prefill_gang_config_from_env().min_prompt_tokens == 64u);

    unsetenv("SPARKLES_LONG_PREFILL_GANG");
    unsetenv("SPARKLES_LONG_PREFILL_GANG_MIN_TOKENS");
    unsetenv("SPARKLES_LONG_PREFILL_GANG_SLACK_PCT");
}

static void test_w18_b2_completion_aligned_helpers() {
    CHECK(!should_yield_completion_aligned_wave(false, true, 16000u, 4096u, 4096u, 8192u));
    CHECK(!should_yield_completion_aligned_wave(true, false, 16000u, 4096u, 4096u, 8192u));
    CHECK(!should_yield_completion_aligned_wave(true, true, 2000u, 4096u, 4096u, 8192u));
    CHECK(!should_yield_completion_aligned_wave(true, true, 16000u, 4095u, 1u, 4096u));
    CHECK(!should_yield_completion_aligned_wave(true, true, 16000u, 3584u, 512u, 4096u));
    CHECK(!should_yield_completion_aligned_wave(true, true, 16000u, 3073u, 1023u, 4096u));
    CHECK(should_yield_completion_aligned_wave(true, true, 16000u, 3072u, 1024u, 4096u));
    CHECK(should_yield_completion_aligned_wave(true, true, 16000u, 5692u, 2500u, 8192u));
    /* P1-08: small budgets (< 1024) never yield below the 512-token TC floor; budget=1024 yields at >= 512. */
    CHECK(!should_yield_completion_aligned_wave(true, true, 16000u, 128u, 128u, 256u));
    CHECK(!should_yield_completion_aligned_wave(true, true, 16000u, 256u, 256u, 512u));
    CHECK(!should_yield_completion_aligned_wave(true, true, 16000u, 513u, 511u, 1024u));
    CHECK(should_yield_completion_aligned_wave(true, true, 16000u, 512u, 512u, 1024u));

    CHECK(should_flush_post_snapshot_tail(true, 0u, 3u, 1u));
    CHECK(should_flush_post_snapshot_tail(true, 0u, 3u, 2u));
    CHECK(should_flush_post_snapshot_tail(true, 0u, 3u, 256u));
    CHECK(!should_flush_post_snapshot_tail(false, 0u, 3u, 1u));
    CHECK(!should_flush_post_snapshot_tail(true, 1u, 3u, 1u));
    CHECK(!should_flush_post_snapshot_tail(true, 0u, 2u, 1u));
    CHECK(!should_flush_post_snapshot_tail(true, 0u, 3u, 0u));
    CHECK(!should_flush_post_snapshot_tail(true, 0u, 3u, 257u));

    unsetenv("SPARKLES_COMPLETION_ALIGNED_PREFILL");
    CHECK(completion_aligned_prefill_from_env());
    setenv("SPARKLES_COMPLETION_ALIGNED_PREFILL", "0", 1);
    CHECK(!completion_aligned_prefill_from_env());
    setenv("SPARKLES_COMPLETION_ALIGNED_PREFILL", "1", 1);
    CHECK(completion_aligned_prefill_from_env());
    unsetenv("SPARKLES_COMPLETION_ALIGNED_PREFILL");
}

int main() {
    test_selection();
    test_split_and_equal_finish();
    test_env_parsing();
    test_w18_b2_completion_aligned_helpers();
    std::printf("test_prefill_gang: all %d checks passed\n", g_checks);
    return 0;
}
