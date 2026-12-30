/* Scheduler integration tests for long-prompt gang prefill (Wave 1 Track E) on a pure-C++ mock
 * backend (copy of MockC4SpecBackend from tests/test_serving_engine.cu, parameterized max_ctx).
 * Also replays the staggered-C4 SRPT / FIFO-band invariants of test_serving_engine Tests 30A/32D,
 * which must be untouched by the shared allocation refactor (their prompts are below the gang
 * threshold). No CUDA: built and run by `make test-cpu`. */
#include "sparkles_scheduler.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace sparkles;

#define REQUIRE(cond)                                                                  \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "REQUIRE failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

namespace {

class MockGangBackend final : public SparklesBackend {
public:
    static constexpr int32_t MOCK_EOS = 1023;

    struct SnapObj {
        uint32_t pos = 0u;
        uint64_t hash = 0ull;
        bool     has_mtp = true;
    };

    explicit MockGangBackend(uint32_t max_ctx = 40960u, uint32_t pool_pages = 16384u, uint32_t chunk_cap = 4096u,
                             bool any_slot_spec = false) {
        caps_.model_arch           = "mock_c4_spec";
        caps_.default_model_name   = "Mock-C4-Spec";
        caps_.max_batch            = 4u;
        caps_.max_ctx              = max_ctx;
        caps_.vocab_size           = 1024u;
        caps_.prefill_chunk_cap    = chunk_cap;
        caps_.paged_kv             = true;
        caps_.kv_page_tokens       = 16u;
        caps_.kv_pool_pages        = pool_pages;
        caps_.max_pages_per_seq    = (max_ctx + 15u) / 16u;
        caps_.uses_state_snapshots = true;
        caps_.eos_token_ids        = {MOCK_EOS};
        caps_.has_speculation      = true;
        caps_.has_any_slot_spec    = any_slot_spec;
        caps_.has_mtp              = true;
        caps_.has_batch_mtp        = true;
        caps_.batch_mtp_cap        = 4u;
        caps_.batch_mtp_depth      = 3u;
        caps_.mtp_adaptive         = false;
        pos_.assign(caps_.max_batch, 0u);
        hash_.assign(caps_.max_batch, 14695981039346656037ull);
        pages_.resize(caps_.max_batch);
    }

    const BackendCapabilities& caps() const override { return caps_; }
    double gpu_allocated_gb() const override { return 0.0; }
    void sync_stream() override {}
    void track_df_slots() { caps_.mtp_uses_dflash2 = true; }
    void set_active_slots(uint32_t n) override { if (caps_.mtp_uses_dflash2) hints.push_back(n); }
    std::vector<uint32_t> hints;

    void reset_session(uint32_t sess) override {
        pos_[sess]  = 0u;
        hash_[sess] = 14695981039346656037ull;
        pages_[sess].clear();
    }

    uint32_t session_pos(uint32_t sess) const override { return pos_[sess]; }
    uint32_t mtp_slot_pos(uint32_t sess) const override { return (pos_[sess] > 0u) ? (pos_[sess] - 1u) : 0u; }

    bool set_session_pages(uint32_t sess, const int32_t* pages, uint32_t num_pages) override {
        pages_[sess].assign(pages, pages + num_pages);
        return true;
    }

    bool copy_kv_page(int32_t, int32_t) override {
        ++copy_page_calls;
        return true;
    }

    BackendSnapshot alloc_snapshot() override { return new SnapObj{}; }
    void free_snapshot(BackendSnapshot snap) override { delete static_cast<SnapObj*>(snap); }
    size_t snapshot_bytes() const override { return sizeof(SnapObj); }

    bool save_snapshot(uint32_t sess, BackendSnapshot snap) override {
        auto* s = static_cast<SnapObj*>(snap);
        s->pos     = pos_[sess];
        s->hash    = hash_[sess];
        s->has_mtp = true;
        saved_snapshot_positions.push_back(pos_[sess]);
        sim_time_sec += 0.012;
        return true;
    }

    bool restore_snapshot(uint32_t sess, BackendSnapshot snap, uint32_t restored_pos) override {
        const auto* s = static_cast<const SnapObj*>(snap);
        assert(s && s->pos == restored_pos);
        pos_[sess]  = s->pos;
        hash_[sess] = s->hash;
        ++restore_calls;
        sim_time_sec += 0.010;
        return true;
    }

    bool snapshot_has_mtp(BackendSnapshot snap) const override {
        return snap != nullptr && static_cast<const SnapObj*>(snap)->has_mtp;
    }

    bool prefill_chunk(uint32_t sess, const int32_t* tokens, uint32_t T,
                       bool compute_next_token, const SamplingParams*,
                       int32_t* next_token_out, bool) override {
        for (uint32_t i = 0u; i < T; ++i) advance_token(sess, tokens[i]);
        sim_time_sec += 0.015 + 0.000125 * (double)T;
        prefill_wave_sizes.push_back(T);
        event_log.push_back('P');
        if (compute_next_token && next_token_out) {
            *next_token_out = predict_next(sess);
        }
        return true;
    }

    bool prefill_ragged_chunks(uint32_t n_items, const RaggedChunkItem* items,
                               int32_t* next_tokens_out) override {
        uint32_t tot = 0u;
        bool has_dec_row = false;
        for (uint32_t i = 0u; i < n_items; ++i) {
            const RaggedChunkItem& it = items[i];
            if (it.tok_len == 1u && it.compute_next_token) has_dec_row = true;
            for (uint32_t t = 0u; t < it.tok_len; ++t) advance_token(it.sess, it.tokens[t]);
            tot += it.tok_len;
            if (it.compute_next_token && next_tokens_out) {
                next_tokens_out[i] = predict_next(it.sess);
            }
        }
        sim_time_sec += 0.015 + 0.000125 * (double)tot;
        prefill_wave_sizes.push_back(tot);
        event_log.push_back(has_dec_row ? 'M' : 'P');
        return true;
    }

    bool decode_batch(uint32_t B, const uint32_t* slot_ids, const int32_t* input_tokens,
                      const SamplingParams*, int32_t* next_tokens_out) override {
        ++decode_batch_calls;
        for (uint32_t i = 0u; i < B; ++i) {
            advance_token(slot_ids[i], input_tokens[i]);
            next_tokens_out[i] = predict_next(slot_ids[i]);
        }
        sim_time_sec += 0.018;
        event_log.push_back('D');
        return true;
    }

    bool spec_step_slot0_ex(int32_t cur_tok, uint32_t max_emit, bool allow_mtp, bool allow_block,
                            std::vector<int32_t>& emitted_out,
                            uint64_t* out_drafted, uint64_t* out_accepted,
                            const SamplingParams* sampling, bool ignore_eos) override {
        return spec_step_slot_ex(0u, cur_tok, max_emit, allow_mtp, allow_block, emitted_out,
                                 out_drafted, out_accepted, sampling, ignore_eos);
    }

    bool spec_step_slot_ex(uint32_t sess, int32_t cur_tok, uint32_t max_emit, bool, bool,
                           std::vector<int32_t>& emitted_out,
                           uint64_t* out_drafted, uint64_t* out_accepted,
                           const SamplingParams*, bool) override {
        ++spec_slot0_calls;
        const uint32_t emit_n = std::min<uint32_t>(max_emit, 4u);
        emitted_out.clear();
        int32_t tok = cur_tok;
        for (uint32_t k = 0u; k < emit_n; ++k) {
            advance_token(sess, tok);
            const int32_t nt = predict_next(sess);
            emitted_out.push_back(nt);
            tok = nt;
        }
        if (out_drafted)  *out_drafted  = 3ull;
        if (out_accepted) *out_accepted = (emit_n > 0u) ? (uint64_t)(emit_n - 1u) : 0ull;
        sim_time_sec += 0.045;
        event_log.push_back('S');
        return true;
    }

    bool spec_step_batch_ex(BatchSpecMode mode, uint32_t B, const uint32_t* slot_ids,
                            const int32_t* input_tokens, const uint32_t*,
                            bool, BatchSpecResult& result,
                            const SamplingParams*, const uint8_t*) override {
        assert(mode == BatchSpecMode::MTP1);
        ++spec_batch_calls;
        uint64_t drafted = 0ull, accepted = 0ull;
        for (uint32_t i = 0u; i < B; ++i) {
            const uint32_t s = slot_ids[i];
            int32_t tok = input_tokens[i];
            const uint32_t emit_n = 3u;
            result.out_counts[i] = emit_n;
            for (uint32_t k = 0u; k < emit_n; ++k) {
                advance_token(s, tok);
                const int32_t nt = predict_next(s);
                result.out_tokens_stride8[(size_t)i * BatchSpecResult::MAX_EMIT_PER_SLOT + k] = nt;
                tok = nt;
            }
            drafted  += 3ull;
            accepted += 2ull;
        }
        result.drafted  = drafted;
        result.accepted = accepted;
        result.used_kd  = 3u;
        sim_time_sec += 0.050;
        event_log.push_back('B');
        return true;
    }

    static std::vector<int32_t> reference_generate(const std::vector<int32_t>& prompt, uint32_t max_tokens) {
        uint64_t h = 14695981039346656037ull;
        uint32_t p = 0u;
        auto adv = [&](int32_t tok) {
            h ^= (uint64_t)(uint32_t)tok + 0x9e3779b97f4a7c15ull + (uint64_t)p * 1315423911ull;
            h *= 1099511628211ull;
            ++p;
        };
        for (int32_t t : prompt) adv(t);
        std::vector<int32_t> out;
        out.reserve(max_tokens);
        for (uint32_t g = 0u; g < max_tokens; ++g) {
            const int32_t nt = (int32_t)((h >> 16) % 1000ull) + 1;
            out.push_back(nt);
            if (g + 1u < max_tokens) adv(nt);
        }
        return out;
    }

    double                sim_time_sec       = 0.0;
    uint32_t              copy_page_calls    = 0u;
    uint32_t              restore_calls      = 0u;
    uint32_t              decode_batch_calls = 0u;
    uint32_t              spec_slot0_calls   = 0u;
    uint32_t              spec_batch_calls   = 0u;
    std::vector<uint32_t> saved_snapshot_positions;
    std::vector<uint32_t> prefill_wave_sizes;
    std::vector<char>     event_log;

private:
    void advance_token(uint32_t sess, int32_t tok) {
        hash_[sess] ^= (uint64_t)(uint32_t)tok + 0x9e3779b97f4a7c15ull + (uint64_t)pos_[sess] * 1315423911ull;
        hash_[sess] *= 1099511628211ull;
        pos_[sess]  += 1u;
    }

    int32_t predict_next(uint32_t sess) const {
        return (int32_t)((hash_[sess] >> 16) % 1000ull) + 1;
    }

    BackendCapabilities               caps_{};
    std::vector<uint32_t>             pos_;
    std::vector<uint64_t>             hash_;
    std::vector<std::vector<int32_t>> pages_;
};

struct ScopedEnv {
    const char* name;
    bool        had_prev = false;
    std::string prev;
    explicit ScopedEnv(const char* n) : name(n) {
        if (const char* v = getenv(name)) { had_prev = true; prev = v; }
    }
    void set(const char* v) const { setenv(name, v, 1); }
    void unset() const { unsetenv(name); }
    ~ScopedEnv() {
        if (had_prev) setenv(name, prev.c_str(), 1);
        else          unsetenv(name);
    }
};

struct StreamTrace {
    std::shared_ptr<RequestHandle> h;
    std::vector<int32_t>           got;
    double                         first_ts   = -1.0;
    double                         last_ts    = -1.0;
    uint32_t                       first_step = 0u;
    uint32_t                       prompt_len = 0u;
};

static std::vector<int32_t> make_prompt(uint32_t seed, uint32_t len) {
    std::vector<int32_t> p(len);
    for (uint32_t j = 0u; j < len; ++j) p[j] = (int32_t)((seed * 211u + j * 17u + 3u) % 900u) + 1;
    return p;
}

static void drain(std::vector<StreamTrace>& tr, const MockGangBackend& mock, uint32_t step) {
    for (StreamTrace& t : tr) {
        if (!t.h) continue;
        TokenEvent ev{};
        bool to = false;
        while (t.h->pop_event_for(ev, 0u, to)) {
            if (ev.is_token) {
                if (t.first_ts < 0.0) { t.first_ts = mock.sim_time_sec; t.first_step = step; }
                t.last_ts = mock.sim_time_sec;
                t.got.push_back(ev.token_id);
            }
            if (ev.finished) break;
        }
    }
}

struct C4Result {
    std::vector<StreamTrace> tr;
    double   wall_s       = 0.0;
    double   max_ttft_s   = 0.0;
    double   pp_agg       = 0.0; /* longctx_100k_bench.py: total_pt / max_ttft */
    double   tg_c4        = 0.0; /* longctx_100k_bench.py: total_ct / max(gen_s) */
    uint64_t gang_waves   = 0u;
};

/* Concurrent long-context C4 (same aggregation as ~/nano-strix-wave1/longctx_100k_bench.py) with
 * optional staggered arrivals and an optional short request arriving at short_arrival_s. */
static C4Result run_c4(const std::vector<uint32_t>& lens, const std::vector<double>& arrival_s,
                       uint32_t out_len, uint32_t max_ctx, uint32_t pool_pages,
                       uint32_t short_len = 0u, double short_arrival_s = 0.0,
                       StreamTrace* short_out = nullptr, uint32_t chunk_cap = 4096u) {
    MockGangBackend mock(max_ctx, pool_pages, chunk_cap);
    SchedulerConfig scfg{};
    if (chunk_cap > 4096u) scfg.solo_prefill_quantum = chunk_cap; /* m5: 8192 solo, 4096 concurrent */
    SparklesScheduler sched(&mock, scfg);

    const size_t N = lens.size();
    C4Result r{};
    r.tr.resize(N);
    std::vector<std::vector<int32_t>> prompts(N), refs(N);
    for (size_t i = 0u; i < N; ++i) {
        prompts[i] = make_prompt(100u + (uint32_t)i, lens[i]);
        refs[i]    = MockGangBackend::reference_generate(prompts[i], out_len);
        r.tr[i].prompt_len = lens[i];
    }
    std::vector<StreamTrace> short_tr(1);
    std::vector<int32_t> short_prompt, short_ref;
    bool short_submitted = (short_len == 0u);
    if (short_len > 0u) {
        short_prompt = make_prompt(999u, short_len);
        short_ref    = MockGangBackend::reference_generate(short_prompt, 16u);
    }

    size_t next = 0u;
    auto submit_ready = [&]() {
        while (next < N && mock.sim_time_sec >= arrival_s[next]) {
            RequestSpec rs{};
            rs.prompt_tokens = prompts[next];
            rs.max_tokens    = out_len;
            rs.ignore_eos    = true;
            r.tr[next].h = sched.submit(std::move(rs));
            ++next;
        }
        if (!short_submitted && mock.sim_time_sec >= short_arrival_s) {
            RequestSpec rs{};
            rs.prompt_tokens = short_prompt;
            rs.max_tokens    = 16u;
            rs.ignore_eos    = true;
            short_tr[0].h = sched.submit(std::move(rs));
            short_submitted = true;
        }
    };

    uint32_t step = 0u;
    submit_ready();
    while (next < N || !short_submitted || sched.has_pending_work()) {
        ++step;
        if (!sched.step_once()) mock.sim_time_sec += 0.001; /* idle until the next arrival */
        drain(r.tr, mock, step);
        drain(short_tr, mock, step);
        submit_ready();
        REQUIRE(step < 2000000u);
    }
    drain(r.tr, mock, step);
    drain(short_tr, mock, step);

    uint64_t tot_pt = 0u, tot_ct = 0u;
    double max_gen = 1e-9;
    for (size_t i = 0u; i < N; ++i) {
        REQUIRE(r.tr[i].got == refs[i]); /* exact token stream under every schedule */
        REQUIRE(r.tr[i].first_ts > 0.0);
        tot_pt += lens[i];
        tot_ct += r.tr[i].got.size();
        r.max_ttft_s = std::max(r.max_ttft_s, r.tr[i].first_ts - arrival_s[i]);
        max_gen = std::max(max_gen, r.tr[i].last_ts - r.tr[i].first_ts);
    }
    if (short_len > 0u) {
        REQUIRE(short_tr[0].got == short_ref);
        if (short_out) *short_out = short_tr[0];
    }
    r.wall_s     = mock.sim_time_sec;
    r.pp_agg     = (double)tot_pt / std::max(r.max_ttft_s, 1e-9);
    r.tg_c4      = (double)tot_ct / max_gen;
    r.gang_waves = sched.stats(false).prefill_gang_waves;
    return r;
}

static void test_gang_c4_equal_finish_vs_srpt() {
    std::printf("[gang 1] 4 x ~36K concurrent: gang prefill finishes together vs SRPT serialization\n");
    ScopedEnv gang_env("SPARKLES_LONG_PREFILL_GANG");
    const std::vector<uint32_t> lens = {36000u, 36100u, 35900u, 36050u};
    const std::vector<double>   arr  = {0.0, 0.0, 0.0, 0.0};
    constexpr uint32_t OUT = 256u;

    gang_env.unset();
    const C4Result g = run_c4(lens, arr, OUT, 40960u, 16384u);
    gang_env.set("0");
    const C4Result s = run_c4(lens, arr, OUT, 40960u, 16384u);

    for (int k = 0; k < 2; ++k) {
        const C4Result& r = k == 0 ? g : s;
        std::printf("  %-5s ttft=[%.2f %.2f %.2f %.2f]s wall=%.2fs PP_agg=%.0f TG_C4=%.1f gang_waves=%llu\n",
                    k == 0 ? "gang" : "srpt", r.tr[0].first_ts, r.tr[1].first_ts, r.tr[2].first_ts,
                    r.tr[3].first_ts, r.wall_s, r.pp_agg, r.tg_c4, (unsigned long long)r.gang_waves);
    }
    /* Gang: every member reaches its first token in the same scheduler step (+1 for a checkpoint
     * snap tail) and the gang path is actually used. */
    uint32_t lo = g.tr[0].first_step, hi = g.tr[0].first_step;
    for (const StreamTrace& t : g.tr) { lo = std::min(lo, t.first_step); hi = std::max(hi, t.first_step); }
    REQUIRE(hi - lo <= 1u);
    REQUIRE(g.gang_waves >= 30u);
    /* Kill switch restores strict FIFO serialization (oldest first) and never gangs. */
    REQUIRE(s.gang_waves == 0u);
    REQUIRE(s.tr[0].first_ts < s.tr[1].first_ts);
    REQUIRE(s.tr[1].first_ts < s.tr[2].first_ts);
    REQUIRE(s.tr[2].first_ts < s.tr[3].first_ts);
    /* Benchmark-shaped metrics: no prefill wave is wasted on dribbled B=1 decode ticks, so the
     * aggregate prefill rate cannot regress, the decode window collapses and the wall shrinks. */
    REQUIRE(g.pp_agg >= s.pp_agg * 0.99);
    REQUIRE(g.tg_c4 > s.tg_c4 * 2.0);
    REQUIRE(g.wall_s < s.wall_s);
}

static void test_gang_forms_after_head_start() {
    std::printf("[gang 1b] stream 0 starts alone, 3 more arrive during its first wave -> gang still forms\n");
    ScopedEnv gang_env("SPARKLES_LONG_PREFILL_GANG");
    gang_env.unset();
    const std::vector<uint32_t> lens = {36000u, 36000u, 36000u, 36000u};
    const std::vector<double>   arr  = {0.0, 0.30, 0.35, 0.40};
    const C4Result g = run_c4(lens, arr, 128u, 40960u, 16384u);
    std::printf("  ttft=[%.2f %.2f %.2f %.2f]s TG_C4=%.1f gang_waves=%llu\n", g.tr[0].first_ts, g.tr[1].first_ts,
                g.tr[2].first_ts, g.tr[3].first_ts, g.tg_c4, (unsigned long long)g.gang_waves);
    uint32_t lo = g.tr[0].first_step, hi = g.tr[0].first_step;
    for (const StreamTrace& t : g.tr) { lo = std::min(lo, t.first_step); hi = std::max(hi, t.first_step); }
    REQUIRE(hi - lo <= 1u);
    REQUIRE(g.gang_waves >= 30u);
}

static void test_gang_m5_shaped_100k_c4() {
    std::printf("[gang 1c] m5-shaped 4 x ~100K (solo quantum 8192, concurrent 4096, head start)\n");
    ScopedEnv gang_env("SPARKLES_LONG_PREFILL_GANG");
    const std::vector<uint32_t> lens = {100310u, 99870u, 100050u, 100420u};
    const std::vector<double>   arr  = {0.0, 0.05, 0.10, 0.15};
    gang_env.unset();
    const C4Result g = run_c4(lens, arr, 512u, 131072u, 32768u, 0u, 0.0, nullptr, 8192u);
    gang_env.set("0");
    const C4Result s = run_c4(lens, arr, 512u, 131072u, 32768u, 0u, 0.0, nullptr, 8192u);
    for (int k = 0; k < 2; ++k) {
        const C4Result& r = k == 0 ? g : s;
        std::printf("  %-5s ttft=[%.1f %.1f %.1f %.1f]s wall=%.1fs PP_agg=%.0f TG_C4=%.1f gang_waves=%llu\n",
                    k == 0 ? "gang" : "srpt", r.tr[0].first_ts, r.tr[1].first_ts, r.tr[2].first_ts,
                    r.tr[3].first_ts, r.wall_s, r.pp_agg, r.tg_c4, (unsigned long long)r.gang_waves);
    }
    uint32_t lo = g.tr[0].first_step, hi = g.tr[0].first_step;
    for (const StreamTrace& t : g.tr) { lo = std::min(lo, t.first_step); hi = std::max(hi, t.first_step); }
    REQUIRE(hi - lo <= 1u);
    REQUIRE(s.gang_waves == 0u);
    REQUIRE(g.pp_agg >= s.pp_agg * 0.99);
    REQUIRE(g.tg_c4 > s.tg_c4 * 2.0);
    REQUIRE(g.wall_s < s.wall_s);
}

static void test_gang_keeps_srpt_for_short_prompts() {
    std::printf("[gang 2] a short prompt arriving mid-gang still preempts (SRPT)\n");
    ScopedEnv gang_env("SPARKLES_LONG_PREFILL_GANG");
    gang_env.unset();
    /* 3 long + 1 short so the short request has a free slot (mock max_batch = 4). */
    const std::vector<uint32_t> lens = {36000u, 36000u, 36000u};
    const std::vector<double>   arr  = {0.0, 0.0, 0.0};
    StreamTrace sh{};
    const C4Result g = run_c4(lens, arr, 64u, 40960u, 16384u, /*short_len=*/2000u, /*arrival=*/2.0, &sh);
    std::printf("  short ttft=%.2fs (arrived 2.00s), gang first tokens at %.2fs\n", sh.first_ts, g.tr[0].first_ts);
    REQUIRE(sh.first_ts > 2.0);
    for (const StreamTrace& t : g.tr) REQUIRE(sh.first_ts < t.first_ts);
    REQUIRE(sh.first_ts < 2.0 + 1.5); /* served within a couple of waves of arrival */
    REQUIRE(g.gang_waves >= 20u);
}

static void test_gang_dissimilar_lengths_stay_srpt() {
    std::printf("[gang 3] dissimilar long prompts (36K vs 24K remaining) stay on SRPT\n");
    ScopedEnv gang_env("SPARKLES_LONG_PREFILL_GANG");
    ScopedEnv min_env("SPARKLES_LONG_PREFILL_GANG_MIN_TOKENS");
    gang_env.unset();
    min_env.set("16384");
    const std::vector<uint32_t> lens = {36000u, 24000u};
    const std::vector<double>   arr  = {0.0, 0.0};
    const C4Result g = run_c4(lens, arr, 32u, 40960u, 16384u);
    REQUIRE(g.gang_waves == 0u);
    REQUIRE(g.tr[1].first_ts < g.tr[0].first_ts); /* shorter first */
}

/* Replica of test_serving_engine Test 30A (staggered C4, 4 x 15.5K at t=0,1,2,3 s): every SRPT /
 * decoupled-spec invariant must hold bit-for-bit after the shared allocation refactor. */
static void test_staggered_c4_srpt_invariants_unchanged() {
    std::printf("[srpt 4] staggered C4 4 x 15.5K: Test 30A invariants (gang never triggers)\n");
    ScopedEnv gang_env("SPARKLES_LONG_PREFILL_GANG");
    gang_env.unset();
    MockGangBackend mock;
    SchedulerConfig scfg{};
    REQUIRE(scfg.periodic_checkpoint_stride == 8192u);
    SparklesScheduler sched(&mock, scfg);

    constexpr uint32_t PROMPT_LEN = 15500u;
    constexpr uint32_t OUT_LEN    = 400u;
    std::vector<std::vector<int32_t>> prompts(4), refs(4);
    for (int i = 0; i < 4; ++i) {
        prompts[i].resize(PROMPT_LEN);
        for (uint32_t j = 0u; j < PROMPT_LEN; ++j) {
            prompts[i][j] = (int32_t)(((uint32_t)i * 211u + j * 17u) % 900u) + 1;
        }
        refs[i] = MockGangBackend::reference_generate(prompts[i], OUT_LEN);
    }
    std::vector<std::shared_ptr<RequestHandle>> handles(4);
    std::vector<std::vector<int32_t>> got(4);
    std::vector<double> last_tok_ts(4, -1.0), first_tok_ts(4, -1.0), max_gap(4, 0.0);
    const double arrival_ts[4] = {0.0, 1.0, 2.0, 3.0};
    uint32_t next_submit = 0u;
    auto submit_ready = [&]() {
        while (next_submit < 4u && mock.sim_time_sec >= arrival_ts[next_submit]) {
            RequestSpec r{};
            r.prompt_tokens = prompts[next_submit];
            r.max_tokens    = OUT_LEN;
            r.ignore_eos    = true;
            handles[next_submit] = sched.submit(std::move(r));
            ++next_submit;
        }
    };
    auto drain_events = [&]() {
        for (uint32_t i = 0u; i < next_submit; ++i) {
            if (!handles[i]) continue;
            TokenEvent ev{};
            bool to = false;
            while (handles[i]->pop_event_for(ev, 0u, to)) {
                if (ev.is_token) {
                    if (first_tok_ts[i] < 0.0) first_tok_ts[i] = mock.sim_time_sec;
                    if (last_tok_ts[i] >= 0.0) {
                        const double gap = mock.sim_time_sec - last_tok_ts[i];
                        if (gap > max_gap[i]) max_gap[i] = gap;
                    }
                    last_tok_ts[i] = mock.sim_time_sec;
                    got[i].push_back(ev.token_id);
                }
                if (ev.finished) break;
            }
        }
    };
    uint32_t decoupled_spec_during_prefill = 0u, consec = 0u, max_consec = 0u, tiny_cliff_waves = 0u;
    submit_ready();
    while (next_submit < 4u || sched.has_pending_work()) {
        const SchedulerStats st_pre = sched.stats(true);
        const size_t ev_before = mock.event_log.size();
        const size_t pw_before = mock.prefill_wave_sizes.size();
        uint64_t rem_before = 0ull;
        for (const auto& sl : st_pre.slots) {
            if (sl.state == 1 && sl.prompt_tokens > sl.prefill_done) rem_before += (uint64_t)(sl.prompt_tokens - sl.prefill_done);
        }
        sched.step_once();
        drain_events();
        submit_ready();
        if (st_pre.decoding_slots > 0u && st_pre.prefilling_slots > 0u && rem_before >= 2048ull) {
            for (size_t k = ev_before; k < mock.event_log.size(); ++k) {
                const char c = mock.event_log[k];
                if (c == 'S' || c == 'B') { ++decoupled_spec_during_prefill; consec = 0u; }
                else if (c == 'P') { ++consec; max_consec = std::max(max_consec, consec); }
            }
            for (size_t k = pw_before; k < mock.prefill_wave_sizes.size(); ++k) {
                if (mock.prefill_wave_sizes[k] <= 512u) ++tiny_cliff_waves;
            }
        }
    }
    drain_events();
    for (int i = 0; i < 4; ++i) { REQUIRE(got[i] == refs[i]); REQUIRE(first_tok_ts[i] > 0.0); }
    REQUIRE(first_tok_ts[0] < first_tok_ts[1] && first_tok_ts[1] < first_tok_ts[2] && first_tok_ts[2] < first_tok_ts[3]);
    REQUIRE(tiny_cliff_waves == 0u);
    REQUIRE(decoupled_spec_during_prefill >= 8u);
    REQUIRE(mock.spec_slot0_calls > 0u && mock.spec_batch_calls > 0u);
    REQUIRE(max_consec == 1u);
    double worst_gap = 0.0;
    for (int i = 0; i < 4; ++i) worst_gap = std::max(worst_gap, max_gap[i]);
    REQUIRE(worst_gap < 0.70);
    REQUIRE(mock.sim_time_sec < 18.0);
    bool saw_8192 = false, saw_4096 = false, saw_12288 = false, saw_nm1 = false;
    for (uint32_t p : mock.saved_snapshot_positions) {
        if (p == 8192u) saw_8192 = true;
        if (p == 4096u) saw_4096 = true;
        if (p == 12288u) saw_12288 = true;
        if (p == PROMPT_LEN - 1u) saw_nm1 = true;
    }
    REQUIRE(saw_8192 && !saw_4096 && !saw_12288 && saw_nm1);
    REQUIRE(sched.stats(false).prefill_gang_waves == 0u);
    std::printf("  wall=%.2fs worst_gap=%.3fs decoupled_spec=%u\n", mock.sim_time_sec, worst_gap, decoupled_spec_during_prefill);
}

/* Replica of test_serving_engine Test 32D: non-transitive SRPT/FIFO-band chain order. */
static void test_srpt_band_chain_unchanged() {
    std::printf("[srpt 5] SRPT FIFO-band chain (12000, 8000, 4500): R1, R2, then R0\n");
    ScopedEnv gang_env("SPARKLES_LONG_PREFILL_GANG");
    gang_env.unset();
    const uint32_t lens[3] = {12000u, 8000u, 4500u};
    std::vector<std::vector<int32_t>> ps(3), refs(3), got(3);
    for (int i = 0; i < 3; ++i) {
        ps[i]   = make_prompt(30u + (uint32_t)i, lens[i]);
        refs[i] = MockGangBackend::reference_generate(ps[i], 8u);
    }
    MockGangBackend mock;
    SchedulerConfig scfg{};
    scfg.max_prefix_checkpoints = 0u;
    SparklesScheduler sched(&mock, scfg);
    std::vector<std::shared_ptr<RequestHandle>> hs(3);
    for (int i = 0; i < 3; ++i) {
        RequestSpec r{}; r.prompt_tokens = ps[i]; r.max_tokens = 8u; r.ignore_eos = true;
        hs[i] = sched.submit(std::move(r));
    }
    uint32_t first_step[3] = {0u, 0u, 0u};
    uint32_t step = 0u;
    while (sched.has_pending_work()) {
        ++step;
        sched.step_once();
        for (int i = 0; i < 3; ++i) {
            TokenEvent ev{};
            bool to = false;
            while (hs[i]->pop_event_for(ev, 0u, to)) {
                if (ev.is_token) {
                    if (first_step[i] == 0u) first_step[i] = step;
                    got[i].push_back(ev.token_id);
                }
            }
        }
    }
    REQUIRE(first_step[1] > 0u && first_step[1] < first_step[2] && first_step[2] < first_step[0]);
    for (int i = 0; i < 3; ++i) REQUIRE(got[i] == refs[i]);
}

static void test_df_drain_hint() {
    MockGangBackend mock;
    mock.track_df_slots();
    SparklesScheduler sched(&mock, SchedulerConfig{});
    std::vector<std::shared_ptr<RequestHandle>> handles;
    for (unsigned i = 0; i < 4; ++i) {
        RequestSpec rs{};
        rs.prompt_tokens = make_prompt(800+i, 512);
        rs.max_tokens = i ? 8u : 48u;
        rs.ignore_eos = true;
        handles.push_back(sched.submit(std::move(rs)));
    }
    for (unsigned step = 0; sched.has_pending_work(); ++step) {
        REQUIRE(step < 256);
        sched.step_once();
    }
    REQUIRE(std::find(mock.hints.begin(), mock.hints.end(), 4u) != mock.hints.end());
    REQUIRE(mock.hints.back() == 1u);
}

/* A C4 batch that drains to one request must keep speculating whatever slot the survivor holds, and so
 * must a lone decoder on slot != 0 while a long prompt prefills. The mock keys its state by slot, so a
 * step run on the wrong slot breaks the token stream. */
static void test_lone_decoder_speculates_on_any_slot() {
    std::printf("[drain 6] a lone decoder on slot != 0 keeps speculating (C4 drain, long prefill beside it)\n");
    ScopedEnv gang_env("SPARKLES_LONG_PREFILL_GANG");
    gang_env.unset();
    struct Req { uint32_t prompt_len, max_tokens; };
    const std::vector<Req> scenarios[2] = {
        {{600u, 12u}, {610u, 12u}, {620u, 12u}, {630u, 120u}}, /* slots 0..2 finish first: slot 3 survives */
        {{36000u, 8u}, {600u, 24u}},                          /* slot 0 prefills 36K while slot 1 decodes */
    };
    for (const std::vector<Req>& reqs : scenarios) {
        MockGangBackend mock(40960u, 16384u, 4096u, /*any_slot_spec=*/true);
        SparklesScheduler sched(&mock, SchedulerConfig{});
        std::vector<StreamTrace> tr(reqs.size());
        std::vector<std::vector<int32_t>> refs;
        for (size_t i = 0u; i < reqs.size(); ++i) {
            RequestSpec r{};
            r.prompt_tokens = make_prompt(60u + (uint32_t)i, reqs[i].prompt_len);
            r.max_tokens    = reqs[i].max_tokens;
            r.ignore_eos    = true;
            refs.push_back(MockGangBackend::reference_generate(r.prompt_tokens, r.max_tokens));
            tr[i].h = sched.submit(std::move(r));
        }
        uint32_t step = 0u;
        while (sched.has_pending_work()) {
            sched.step_once();
            drain(tr, mock, ++step);
            REQUIRE(step < 10000u);
        }
        for (size_t i = 0u; i < reqs.size(); ++i) REQUIRE(tr[i].got == refs[i]);
        const auto piggyback = std::count(mock.event_log.begin(), mock.event_log.end(), 'M');
        std::printf("  solo_spec=%u batch_spec=%u plain_decode=%u piggyback=%lld\n", mock.spec_slot0_calls,
                    mock.spec_batch_calls, mock.decode_batch_calls, (long long)piggyback);
        REQUIRE(mock.decode_batch_calls == 0u);
        REQUIRE(piggyback == 0);
    }
}

} /* anonymous namespace */

int main() {
    test_gang_c4_equal_finish_vs_srpt();
    test_gang_forms_after_head_start();
    test_gang_m5_shaped_100k_c4();
    test_gang_keeps_srpt_for_short_prompts();
    test_gang_dissimilar_lengths_stay_srpt();
    test_staggered_c4_srpt_invariants_unchanged();
    test_srpt_band_chain_unchanged();
    test_df_drain_hint();
    test_lone_decoder_speculates_on_any_slot();
    std::printf("test_scheduler_gang: all scheduler gang/SRPT tests passed\n");
    return 0;
}
