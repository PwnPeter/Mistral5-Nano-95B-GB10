/* Scheduler integration tests for long-prompt gang prefill (Wave 1 Track E) on a pure-C++ mock
 * backend (copy of MockC4SpecBackend from tests/test_serving_engine.cu, parameterized max_ctx).
 * Also replays the staggered-C4 SRPT / FIFO-band invariants of test_serving_engine Tests 30A/32D,
 * which must be untouched by the shared allocation refactor (their prompts are below the gang
 * threshold). No CUDA: built and run by `make test-cpu`. */
#include "sparkles_scheduler.h"
#include "core/json_schema_grammar.h"
#include "core/kv_disk_store.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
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
        hist_.resize(caps_.max_batch);
        pages_.resize(caps_.max_batch);
        vocab_masks_.resize(caps_.max_batch);
        spec_stop_toks_.assign(caps_.max_batch, -1);
        grammar_verifiers_.assign(caps_.max_batch, SlotGrammarVerifier{});
    }

    BackendCapabilities& mutable_caps() { return caps_; }
    const BackendCapabilities& caps() const override { return caps_; }
    double gpu_allocated_gb() const override { return 0.0; }
    void sync_stream() override {}
    void track_df_slots() { caps_.mtp_uses_dflash2 = true; }
    void set_active_slots(uint32_t n) override { if (caps_.mtp_uses_dflash2) hints.push_back(n); }
    std::vector<uint32_t> hints;

    void reset_session(uint32_t sess) override {
        pos_[sess]  = 0u;
        hash_[sess] = 14695981039346656037ull;
        hist_[sess].clear();
        pages_[sess].clear();
        vocab_masks_[sess].clear();
        if (sess < spec_stop_toks_.size()) spec_stop_toks_[sess] = -1;
        if (sess < grammar_verifiers_.size()) grammar_verifiers_[sess] = SlotGrammarVerifier{};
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

    bool set_slot_vocab_mask(uint32_t sess, const uint32_t* mask_words, uint32_t num_words) override {
        if (sess >= vocab_masks_.size()) return false;
        if (!mask_words || num_words == 0u) {
            vocab_masks_[sess].clear();
            ++vocab_mask_clears;
            return true;
        }
        vocab_masks_[sess].assign(mask_words, mask_words + num_words);
        ++vocab_mask_sets;
        return true;
    }

    bool rewind_slot_to_pos(uint32_t sess, uint32_t target_pos) override {
        if (disable_rewind) return false;
        if (sess >= pos_.size() || target_pos > hist_[sess].size()) return false;
        hist_[sess].resize(target_pos);
        pos_[sess] = 0u;
        hash_[sess] = 14695981039346656037ull;
        const std::vector<int32_t> replay = hist_[sess];
        hist_[sess].clear();
        for (int32_t t : replay) advance_token(sess, t);
        ++rewind_calls;
        return true;
    }

    void suffix_mark_prompt_end_slot(uint32_t, uint32_t prompt_len) override {
        prompt_end_marks.push_back(prompt_len);
    }
    void set_slot_spec_stop_token(uint32_t sess, int32_t stop_tok) override {
        if (sess < spec_stop_toks_.size()) {
            spec_stop_toks_[sess] = stop_tok;
            if (stop_tok >= 0) ++spec_stop_sets;
        }
    }

    bool supports_in_step_grammar_verify() const override { return enable_in_step_grammar_verify; }

    void set_slot_grammar_verifier(uint32_t sess, const SlotGrammarVerifier* verifier) override {
        if (sess < grammar_verifiers_.size()) {
            grammar_verifiers_[sess] = verifier ? *verifier : SlotGrammarVerifier{};
        }
    }

    uint64_t snapshot_fingerprint() const override { return 0x5717CAFEBABE0001ull; }

    bool serialize_checkpoint(BackendSnapshot snap, const int32_t*, uint32_t num_pages,
                              uint32_t token_len, std::vector<uint8_t>& out_bytes) override {
        const auto* s = static_cast<const SnapObj*>(snap);
        if (!s || s->pos != token_len) return false;
        out_bytes.resize(24u);
        const uint32_t magic = 0x57171234u;
        std::memcpy(out_bytes.data() + 0u,  &magic,     4u);
        std::memcpy(out_bytes.data() + 4u,  &s->pos,    4u);
        std::memcpy(out_bytes.data() + 8u,  &num_pages, 4u);
        const uint32_t flags = s->has_mtp ? 1u : 0u;
        std::memcpy(out_bytes.data() + 12u, &flags,     4u);
        std::memcpy(out_bytes.data() + 16u, &s->hash,   8u);
        return true;
    }

    bool deserialize_checkpoint(const uint8_t* bytes, size_t nbytes, BackendSnapshot dst_snap,
                                const int32_t*, uint32_t num_pages, uint32_t expected_token_len) override {
        if (fail_next_deserialize) {
            fail_next_deserialize = false;
            return false;
        }
        auto* s = static_cast<SnapObj*>(dst_snap);
        if (!s || !bytes || nbytes != 24u) return false;
        uint32_t magic = 0u, pos = 0u, np = 0u, flags = 0u;
        uint64_t h = 0ull;
        std::memcpy(&magic, bytes + 0u,  4u);
        std::memcpy(&pos,   bytes + 4u,  4u);
        std::memcpy(&np,    bytes + 8u,  4u);
        std::memcpy(&flags, bytes + 12u, 4u);
        std::memcpy(&h,     bytes + 16u, 8u);
        if (magic != 0x57171234u || pos != expected_token_len || np != num_pages) return false;
        s->pos     = pos;
        s->hash    = h;
        s->has_mtp = (flags & 1u) != 0u;
        return true;
    }

    BackendSnapshot alloc_snapshot() override { return new SnapObj{}; }
    void free_snapshot(BackendSnapshot snap) override { delete static_cast<SnapObj*>(snap); }
    size_t snapshot_bytes() const override { return sizeof(SnapObj); }

    bool save_snapshot(uint32_t sess, BackendSnapshot snap) override {
        if (fail_save_snapshot_count > 0) {
            --fail_save_snapshot_count;
            return false;
        }
        auto* s = static_cast<SnapObj*>(snap);
        s->pos     = pos_[sess];
        s->hash    = hash_[sess];
        s->has_mtp = true;
        saved_snapshot_positions.push_back(pos_[sess]);
        sim_time_sec += 0.012;
        return true;
    }

    bool restore_snapshot(uint32_t sess, BackendSnapshot snap, uint32_t restored_pos) override {
        if (fail_next_restore_snapshot) {
            fail_next_restore_snapshot = false;
            return false;
        }
        const auto* s = static_cast<const SnapObj*>(snap);
        assert(s && s->pos == restored_pos);
        pos_[sess]  = s->pos;
        hash_[sess] = s->hash;
        hist_[sess].assign(s->pos, 0);
        ++restore_calls;
        sim_time_sec += 0.010;
        return true;
    }

    bool snapshot_has_mtp(BackendSnapshot snap) const override {
        return snap != nullptr && static_cast<const SnapObj*>(snap)->has_mtp;
    }

    bool prefill_chunk_multimodal(uint32_t sess, const int32_t* tokens, uint32_t T,
                                  const ImageSpanPayload*, uint32_t, uint32_t,
                                  bool compute_next_token, const SamplingParams* sp,
                                  int32_t* next_token_out, bool init_spec) override {
        return prefill_chunk(sess, tokens, T, compute_next_token, sp, next_token_out, init_spec);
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
                           const SamplingParams* sp, bool ignore_eos) override {
        ++spec_slot0_calls;
        const uint32_t emit_n = std::min<uint32_t>(max_emit, 4u);
        const int32_t stop_tok = (sess < spec_stop_toks_.size()) ? spec_stop_toks_[sess] : -1;
        const uint32_t pre_pos = pos_[sess];
        const size_t   pre_script_cur = scripted_cursor;
        std::vector<uint64_t> step_hash;
        std::vector<int32_t>  step_unmasked;
        emitted_out.clear();
        int32_t tok = cur_tok;
        for (uint32_t k = 0u; k < emit_n; ++k) {
            advance_token(sess, tok);
            step_hash.push_back(hash_[sess]);
            const int32_t nt = predict_next(sess);
            step_unmasked.push_back(nt);
            emitted_out.push_back(nt);
            tok = nt;
            if ((!ignore_eos && caps_.is_eos_token(nt)) || (stop_tok >= 0 && nt == stop_tok)) break;
        }
        const bool is_greedy_no_pres =
            (!sp || ((sp->temperature <= 0.0f || sp->top_k == 1u) && sp->presence_penalty == 0.0f));
        if (is_greedy_no_pres && sess < grammar_verifiers_.size() &&
            grammar_verifiers_[sess].validate_and_fill_mask != nullptr && !emitted_out.empty()) {
            const uint32_t nwords = (caps_.vocab_size + 31u) / 32u;
            std::vector<uint32_t> mask(nwords, 0u);
            const auto& gv = grammar_verifiers_[sess];
            const uint32_t valid_k = gv.validate_and_fill_mask(
                gv.ctx, emitted_out.data(), (uint32_t)emitted_out.size(), mask.data(), nwords);
            if (valid_k < emitted_out.size()) {
                /* Mirror M5 transactional rollback to ckpt_idx = valid_k + masked row valid_k! */
                const uint32_t target_pos = pre_pos + 1u + valid_k;
                hist_[sess].resize(target_pos);
                pos_[sess]  = target_pos;
                hash_[sess] = step_hash[valid_k];
                if (!scripted_outputs.empty()) {
                    scripted_cursor = std::min(scripted_outputs.size(), pre_script_cur + valid_k + 1u);
                }
                vocab_masks_[sess] = mask;
                ++vocab_mask_sets;
                const int32_t masked_tok = apply_mask_to_candidate(sess, step_unmasked[valid_k]);
                vocab_masks_[sess].clear();
                emitted_out.resize(valid_k + 1u);
                emitted_out[valid_k] = masked_tok;
                ++grammar_spec_overrides;
            }
        }
        const uint32_t final_n = (uint32_t)emitted_out.size();
        if (out_drafted)  *out_drafted  = 3ull;
        if (out_accepted) *out_accepted = (final_n > 0u) ? (uint64_t)(final_n - 1u) : 0ull;
        sim_time_sec += 0.045;
        event_log.push_back('S');
        return true;
    }

    bool spec_step_batch_ex(BatchSpecMode mode, uint32_t B, const uint32_t* slot_ids,
                            const int32_t* input_tokens, const uint32_t*,
                            bool, BatchSpecResult& result,
                            const SamplingParams* sp_arr, const uint8_t* ignore_eos_mask) override {
        assert(mode == BatchSpecMode::MTP1);
        ++spec_batch_calls;
        uint64_t drafted = 0ull, accepted = 0ull;
        for (uint32_t i = 0u; i < B; ++i) {
            const uint32_t s = slot_ids[i];
            const uint32_t pre_pos = pos_[s];
            const int32_t stop_tok = (s < spec_stop_toks_.size()) ? spec_stop_toks_[s] : -1;
            const bool ig_eos = (ignore_eos_mask != nullptr && ignore_eos_mask[i] != 0u);
            int32_t tok = input_tokens[i];
            const uint32_t emit_n = 3u;
            int32_t* row = result.out_tokens_stride8 + (size_t)i * BatchSpecResult::MAX_EMIT_PER_SLOT;
            std::vector<uint64_t> step_hash;
            std::vector<int32_t>  step_unmasked;
            uint32_t cnt = 0u;
            for (uint32_t k = 0u; k < emit_n; ++k) {
                advance_token(s, tok);
                step_hash.push_back(hash_[s]);
                const int32_t nt = predict_next(s);
                step_unmasked.push_back(nt);
                row[cnt++] = nt;
                tok = nt;
                if ((!ig_eos && caps_.is_eos_token(nt)) || (stop_tok >= 0 && nt == stop_tok)) break;
            }
            const bool is_greedy_no_pres =
                (!sp_arr || ((sp_arr[i].temperature <= 0.0f || sp_arr[i].top_k == 1u) &&
                             sp_arr[i].presence_penalty == 0.0f));
            if (is_greedy_no_pres && s < grammar_verifiers_.size() &&
                grammar_verifiers_[s].validate_and_fill_mask != nullptr && cnt > 0u) {
                const uint32_t nwords = (caps_.vocab_size + 31u) / 32u;
                std::vector<uint32_t> mask(nwords, 0u);
                const auto& gv = grammar_verifiers_[s];
                const uint32_t valid_k = gv.validate_and_fill_mask(gv.ctx, row, cnt, mask.data(), nwords);
                if (valid_k < cnt) {
                    const uint32_t target_pos = pre_pos + 1u + valid_k;
                    hist_[s].resize(target_pos);
                    pos_[s]  = target_pos;
                    hash_[s] = step_hash[valid_k];
                    vocab_masks_[s] = mask;
                    ++vocab_mask_sets;
                    row[valid_k] = apply_mask_to_candidate(s, step_unmasked[valid_k]);
                    vocab_masks_[s].clear();
                    cnt = valid_k + 1u;
                    ++grammar_spec_overrides;
                }
            }
            result.out_counts[i] = cnt;
            drafted  += 3ull;
            accepted += (cnt > 0u) ? (uint64_t)(cnt - 1u) : 0ull;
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
    uint32_t              vocab_mask_sets    = 0u;
    uint32_t              vocab_mask_clears  = 0u;
    uint32_t              spec_stop_sets     = 0u;
    uint32_t              grammar_spec_overrides = 0u;
    uint32_t              rewind_calls       = 0u;
    bool                  disable_rewind     = false;
    bool                  enable_in_step_grammar_verify = false;
    int                   fail_save_snapshot_count   = 0;
    bool                  fail_next_restore_snapshot = false;
    bool                  fail_next_deserialize      = false;
    std::vector<int32_t>  scripted_outputs; /* Optional deterministic token override per predict_next */
    size_t                scripted_cursor    = 0u;
    std::vector<uint32_t> saved_snapshot_positions;
    std::vector<uint32_t> prefill_wave_sizes;
    std::vector<uint32_t> prompt_end_marks;
    std::vector<char>     event_log;

private:
    void advance_token(uint32_t sess, int32_t tok) {
        hash_[sess] ^= (uint64_t)(uint32_t)tok + 0x9e3779b97f4a7c15ull + (uint64_t)pos_[sess] * 1315423911ull;
        hash_[sess] *= 1099511628211ull;
        hist_[sess].push_back(tok);
        pos_[sess]  += 1u;
    }

    bool is_token_allowed(uint32_t sess, int32_t tok) const {
        if (sess >= vocab_masks_.size() || vocab_masks_[sess].empty()) return true;
        if (tok < 0) return false;
        const uint32_t w = (uint32_t)tok >> 5;
        if (w >= vocab_masks_[sess].size()) return false;
        return ((vocab_masks_[sess][w] >> ((uint32_t)tok & 31u)) & 1u) != 0u;
    }

    int32_t apply_mask_to_candidate(uint32_t sess, int32_t cand) const {
        if (is_token_allowed(sess, cand)) return cand;
        const auto& m = vocab_masks_[sess];
        for (size_t w = 0u; w < m.size(); ++w) {
            if (m[w] != 0u) {
                for (uint32_t b = 0u; b < 32u; ++b) {
                    if ((m[w] >> b) & 1u) return (int32_t)(w * 32u + b);
                }
            }
        }
        return cand;
    }

    int32_t predict_next(uint32_t sess) {
        int32_t cand = 0;
        if (scripted_cursor < scripted_outputs.size()) {
            cand = scripted_outputs[scripted_cursor++];
        } else {
            cand = (int32_t)((hash_[sess] >> 16) % 1000ull) + 1;
        }
        return apply_mask_to_candidate(sess, cand);
    }

    BackendCapabilities               caps_{};
    std::vector<uint32_t>             pos_;
    std::vector<uint64_t>             hash_;
    std::vector<std::vector<int32_t>> hist_;
    std::vector<std::vector<int32_t>> pages_;
    std::vector<std::vector<uint32_t>> vocab_masks_;
    std::vector<int32_t>               spec_stop_toks_;
    std::vector<SlotGrammarVerifier>   grammar_verifiers_;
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

static std::vector<int32_t> run_single_req(SparklesScheduler& sched, RequestSpec spec,
                                           uint32_t* out_cached = nullptr,
                                           bool* out_err = nullptr) {
    auto h = sched.submit(std::move(spec));
    std::vector<int32_t> got;
    uint32_t cached = 0u;
    bool had_err = false;
    uint32_t steps = 0u;
    while (sched.has_pending_work()) {
        sched.step_once();
        TokenEvent ev{};
        bool to = false;
        while (h->pop_event_for(ev, 0u, to)) {
            if (ev.is_token) {
                got.push_back(ev.token_id);
                cached = ev.cached_tokens;
            }
            if (ev.finished) {
                cached = ev.cached_tokens;
                had_err = ev.error;
            }
        }
        REQUIRE(++steps < 20000u);
    }
    TokenEvent ev{};
    bool to = false;
    while (h->pop_event_for(ev, 0u, to)) {
        if (ev.is_token) got.push_back(ev.token_id);
        if (ev.finished) { cached = ev.cached_tokens; had_err = ev.error; }
    }
    if (out_cached) *out_cached = cached;
    if (out_err) *out_err = had_err;
    return got;
}

/* W17 Harvest #2A (spark.cu #86): Budget-capped chunked prefill checkpoints + multimodal span snapping. */
static void test_w17_budget_capped_checkpoints() {
    std::printf("[w17 1] spark.cu #86 budget-capped chunked prefill checkpoints & multimodal grid_h*(grid_w+1) snapping\n");
    /* Pure planner unit checks */
    REQUIRE(plan_budget_checkpoint_cut(0u, 512u, 1000u, 256u, 16u) == 256u);
    REQUIRE(plan_budget_checkpoint_cut(0u, 512u, 1000u, 260u, 16u) == 256u);
    REQUIRE(plan_budget_checkpoint_cut(0u, 512u, 256u,  256u, 16u) == 0u);   /* fits budget */
    REQUIRE(plan_budget_checkpoint_cut(0u, 512u, 1000u, 0u,   16u) == 0u);   /* unlimited */
    REQUIRE(plan_budget_checkpoint_cut(256u, 512u, 1000u, 256u, 16u) == 0u); /* already past budget */
    REQUIRE(plan_budget_checkpoint_cut(0u, 128u, 1000u, 256u, 16u) == 0u);   /* beyond chunk window */
    REQUIRE(plan_budget_checkpoint_cut(0u, 512u, 1000u, 10u,  16u) == 0u);   /* < 1 page */

    /* End-to-end oversized prompt (600t) under 16-page (256t) budget: saves at 256, never >256,
     * and Turn 2 sharing 320t hits 256t with bit-identical output vs cold prefill. */
    {
        MockGangBackend mock(4096u, 512u, 512u);
        SchedulerConfig scfg{};
        scfg.max_prefix_checkpoints = 4u;
        scfg.snapshot_budget_pages  = 16; /* 16 * 16 = 256 tokens */
        scfg.solo_prefill_quantum   = 512u;
        SparklesScheduler sched(&mock, scfg);

        const auto p1 = make_prompt(41u, 600u);
        const auto ref1 = MockGangBackend::reference_generate(p1, 16u);
        RequestSpec r1{};
        r1.prompt_tokens = p1;
        r1.max_tokens    = 16u;
        r1.ignore_eos    = true;
        uint32_t c1 = 0u;
        const auto g1 = run_single_req(sched, std::move(r1), &c1);
        REQUIRE(g1 == ref1 && c1 == 0u);
        REQUIRE(!mock.saved_snapshot_positions.empty());
        bool saw_256 = false;
        for (uint32_t sp : mock.saved_snapshot_positions) {
            REQUIRE(sp <= 256u);
            if (sp == 256u) saw_256 = true;
        }
        REQUIRE(saw_256);

        /* Turn 2 shares first 320 tokens with Turn 1 -> must reuse 256t budget checkpoint cleanly */
        auto p2 = std::vector<int32_t>(p1.begin(), p1.begin() + 320);
        auto tail2 = make_prompt(99u, 80u);
        p2.insert(p2.end(), tail2.begin(), tail2.end());
        const auto ref2 = MockGangBackend::reference_generate(p2, 16u);
        RequestSpec r2{};
        r2.prompt_tokens = p2;
        r2.max_tokens    = 16u;
        r2.ignore_eos    = true;
        uint32_t c2 = 0u;
        const auto g2 = run_single_req(sched, std::move(r2), &c2);
        REQUIRE(g2 == ref2);
        REQUIRE(c2 == 256u);
        REQUIRE(mock.restore_calls >= 1u);
    }

    /* Multimodal grid_h*(grid_w+1) serialized span: image at offset 248, grid 2x8 -> tok_len=16,
     * serialized_span = 2*9 = 18 [248..266) straddling budget=256. Must snap backward to 240,
     * AND a second request with identical tokens & grid but different content_hash MUST NOT hit! */
    {
        MockGangBackend mock(4096u, 512u, 512u);
        SchedulerConfig scfg{};
        scfg.max_prefix_checkpoints = 4u;
        scfg.snapshot_budget_pages  = 16; /* 256 tokens */
        scfg.solo_prefill_quantum   = 512u;
        SparklesScheduler sched(&mock, scfg);

        auto p_img = make_prompt(77u, 400u);
        ImageSpanPayload img_a{};
        img_a.meta.tok_offset   = 248u;
        img_a.meta.tok_len      = 16u; /* 2*8 embeddings */
        img_a.meta.grid_t       = 1u;
        img_a.meta.grid_h       = 2u;
        img_a.meta.grid_w       = 8u;  /* 2*(8+1) = 18 serialized tokens [248..266) */
        img_a.meta.content_hash = 0xAAAABBBBCCCC1111ull;

        RequestSpec r_img1{};
        r_img1.prompt_tokens = p_img;
        r_img1.images.push_back(img_a);
        r_img1.max_tokens = 8u;
        r_img1.ignore_eos = true;
        run_single_req(sched, std::move(r_img1));
        bool saw_240 = false;
        for (uint32_t sp : mock.saved_snapshot_positions) {
            REQUIRE(!(sp > 248u && sp < 266u)); /* NEVER cuts inside serialized span [248..266)! */
            if (sp == 240u) saw_240 = true;
        }
        REQUIRE(saw_240);

        /* Put an image at offset 16 (before 240) with DIFFERENT content_hash -> must NOT reuse! */
        sched.clear_caches();
        mock.saved_snapshot_positions.clear();
        ImageSpanPayload img_early_a = img_a;
        img_early_a.meta.tok_offset = 16u;
        ImageSpanPayload img_early_b = img_early_a;
        img_early_b.meta.content_hash = 0xDDDDEEEEFFFF2222ull;

        RequestSpec r_ea{};
        r_ea.prompt_tokens  = p_img;
        r_ea.rendered_bytes = "R_PREFIX_SAME";
        r_ea.rendered_boundaries = {{13u, 240u}};
        r_ea.images.push_back(img_early_a);
        r_ea.max_tokens = 8u;
        r_ea.ignore_eos = true;
        run_single_req(sched, std::move(r_ea));

        RequestSpec r_eb{};
        r_eb.prompt_tokens  = p_img;
        r_eb.prompt_tokens.push_back(555);
        r_eb.rendered_bytes = "R_PREFIX_SAME_MORE";
        r_eb.rendered_boundaries = {{13u, 240u}};
        r_eb.images.push_back(img_early_b);
        r_eb.max_tokens = 8u;
        r_eb.ignore_eos = true;
        uint32_t c_eb = 999u;
        run_single_req(sched, std::move(r_eb), &c_eb);
        REQUIRE(c_eb == 0u);
    }

    /* Short leading turn anchor (< page_tokens) must NOT suppress valid later turn anchors (Astra P2-01)! */
    {
        MockGangBackend mock(4096u, 512u, 512u);
        SchedulerConfig scfg{};
        scfg.max_prefix_checkpoints = 4u;
        scfg.solo_prefill_quantum   = 512u;
        SparklesScheduler sched(&mock, scfg);

        RequestSpec r{};
        r.prompt_tokens    = make_prompt(79u, 300u);
        r.turn_checkpoints = {8u, 128u, 256u};
        r.max_tokens       = 4u;
        r.ignore_eos       = true;
        run_single_req(sched, std::move(r));
        bool saw_128 = false, saw_256 = false;
        for (uint32_t sp : mock.saved_snapshot_positions) {
            if (sp == 128u) saw_128 = true;
            if (sp == 256u) saw_256 = true;
        }
        REQUIRE(saw_128 && saw_256);
    }
}

/* W17 Night Scout (spark.cu #89): Pre-[THINK][/THINK] snapshot for thinking-OFF prompts gives
 * exact Turn-2 prefix cache hit instead of missing on the closed empty think tail. */
static void test_w17_pre_think_tail_snapshot() {
    std::printf("[w17 2] spark.cu #89 pre-[THINK][/THINK] thinking-OFF snapshot -> Turn-2 exact prefix hit\n");
    MockGangBackend mock(4096u, 512u, 512u);
    SchedulerConfig scfg{};
    scfg.max_prefix_checkpoints = 4u;
    scfg.think_open_id          = 34;
    scfg.think_close_id         = 35;
    SparklesScheduler sched(&mock, scfg);

    /* Turn 1 (thinking=OFF): 128-tok prompt body + [THINK](34) + [/THINK](35) = 130 tokens. */
    auto body1 = make_prompt(55u, 128u);
    auto p1 = body1;
    p1.push_back(34);
    p1.push_back(35);
    const auto ref1 = MockGangBackend::reference_generate(p1, 12u);
    RequestSpec r1{};
    r1.prompt_tokens  = p1;
    r1.rendered_bytes = "TURN1_RENDERED_WITH_THINK";
    r1.visible_bytes  = "TURN1_VISIBLE_BODY";
    r1.max_tokens     = 12u;
    r1.ignore_eos     = true;
    const auto g1 = run_single_req(sched, std::move(r1));
    REQUIRE(g1 == ref1);

    bool saw_128 = false;
    for (uint32_t sp : mock.saved_snapshot_positions) {
        if (sp == 128u) saw_128 = true;
    }
    REQUIRE(saw_128);

    /* Turn 2: same 128-tok body + Turn-1 answer + Turn-2 question (NO [THINK][/THINK] at pos 128!) */
    auto p2 = body1;
    auto t2_tail = make_prompt(88u, 32u);
    p2.insert(p2.end(), t2_tail.begin(), t2_tail.end());
    const auto ref2 = MockGangBackend::reference_generate(p2, 12u);
    RequestSpec r2{};
    r2.prompt_tokens  = p2;
    r2.rendered_bytes = "TURN2_RENDERED";
    r2.visible_bytes  = "TURN2_VISIBLE";
    r2.max_tokens     = 12u;
    r2.ignore_eos     = true;
    uint32_t c2 = 0u;
    const auto g2 = run_single_req(sched, std::move(r2), &c2);
    REQUIRE(g2 == ref2);
    REQUIRE(c2 == 128u);
    REQUIRE(mock.restore_calls >= 1u);
}

/* W17 Harvest #2B (spark.cu #85): Decode-time ToolNameGuard vocab masking + [THINK] ignore + no-tools parity. */
static void test_w17_decode_tool_name_guard() {
    std::printf("[w17 3] spark.cu #85 decode-time ToolNameGuard (vocab mask, [THINK] ignore, no-tools parity)\n");
    /* Tiny synthetic vocabulary for VocabTrieIndex:
     *   9 = [TOOL_CALLS] (special), 32 = [ARGS] (special), 34 = [THINK] (special), 35 = [/THINK] (special)
     *   100 = "get_", 101 = "weather", 102 = "evil_fn", 103 = "{}" */
    auto vt = VocabTrieIndex::build(
        1024u,
        [](int32_t id) -> std::string {
            if (id == 100) return "get_";
            if (id == 101) return "weather";
            if (id == 102) return "evil_fn";
            if (id == 103) return "{}";
            return "x";
        },
        [](int32_t id) -> bool {
            return id == 9 || id == 32 || id == 34 || id == 35 || id == MockGangBackend::MOCK_EOS;
        });
    REQUIRE(vt != nullptr);

    /* Case A: Guarded single-tool request redirects hallucinated 102 ("evil_fn") -> 100 ("get_") -> 101 ("weather") -> 32 ([ARGS]),
     * then clears mask so 103 ("{}") flows freely! */
    {
        MockGangBackend mock(4096u, 512u, 512u);
        mock.mutable_caps().has_vocab_mask = true;
        mock.mutable_caps().has_speculation = false; /* isolate step-by-step masked decode */
        /* Scripted model tries: [TOOL_CALLS](9), evil_fn(102), evil_fn(102), evil_fn(102), {}(103) */
        mock.scripted_outputs = {9, 102, 102, 102, 103};

        SchedulerConfig scfg{};
        scfg.tool_call_open_id = 9;
        scfg.tool_args_id      = 32;
        scfg.think_open_id     = 34;
        scfg.think_close_id    = 35;
        SparklesScheduler sched(&mock, scfg);

        RequestSpec r{};
        r.prompt_tokens       = make_prompt(11u, 32u);
        r.max_tokens          = 5u;
        r.ignore_eos          = true;
        r.vocab_trie          = vt;
        r.declared_tool_names = {"get_weather"};
        const auto got = run_single_req(sched, std::move(r));
        const std::vector<int32_t> expected = {9, 100, 101, 32, 103};
        REQUIRE(got == expected);
        REQUIRE(mock.vocab_mask_sets >= 3u);
        REQUIRE(mock.vocab_mask_clears >= 1u);
    }

    /* Case B: Literal [TOOL_CALLS] inside [THINK]...[/THINK] NEVER activates vocab mask! */
    {
        MockGangBackend mock(4096u, 512u, 512u);
        mock.mutable_caps().has_vocab_mask = true;
        mock.mutable_caps().has_speculation = false;
        mock.scripted_outputs = {34, 9, 102, 35, 103};

        SchedulerConfig scfg{};
        scfg.tool_call_open_id = 9;
        scfg.tool_args_id      = 32;
        scfg.think_open_id     = 34;
        scfg.think_close_id    = 35;
        SparklesScheduler sched(&mock, scfg);

        RequestSpec r{};
        r.prompt_tokens       = make_prompt(12u, 32u);
        r.max_tokens          = 5u;
        r.ignore_eos          = true;
        r.vocab_trie          = vt;
        r.declared_tool_names = {"get_weather"};
        const auto got = run_single_req(sched, std::move(r));
        const std::vector<int32_t> expected = {34, 9, 102, 35, 103};
        REQUIRE(got == expected);
        REQUIRE(mock.vocab_mask_sets == 0u);
    }

    /* Case C: No-tools request (empty declared_tool_names) installs ZERO masks & stays byte-identical. */
    {
        MockGangBackend mock(4096u, 512u, 512u);
        mock.mutable_caps().has_vocab_mask = true;
        mock.mutable_caps().has_speculation = false;
        mock.scripted_outputs = {9, 102, 32, 103};

        SchedulerConfig scfg{};
        scfg.tool_call_open_id = 9;
        scfg.tool_args_id      = 32;
        SparklesScheduler sched(&mock, scfg);

        RequestSpec r{};
        r.prompt_tokens = make_prompt(13u, 32u);
        r.max_tokens    = 4u;
        r.ignore_eos    = true;
        const auto got = run_single_req(sched, std::move(r));
        const std::vector<int32_t> expected = {9, 102, 32, 103};
        REQUIRE(got == expected);
        REQUIRE(mock.vocab_mask_sets == 0u);
    }

    /* Case D (P1-01): Speculative mode ON with M5-style rewind_slot_to_pos()==false:
     * set_slot_spec_stop_token(slot, 9) truncates the speculative burst right at [TOOL_CALLS](9),
     * then the very next decode step runs unspeculated with the vocab bitmask forcing "get_weather"! */
    {
        MockGangBackend mock(4096u, 512u, 512u);
        mock.mutable_caps().has_vocab_mask = true;
        mock.mutable_caps().has_speculation = true;
        mock.disable_rewind = true; /* matches real M5Backend inheriting rewind_slot_to_pos() == false */
        /* First token 103 ("{}"), then spec burst sees 103, [TOOL_CALLS](9) -> stops!
         * Next unspeculated masked steps try evil_fn(102) x3 -> redirected to 100("get_"), 101("weather"), 32([ARGS]), then 103! */
        mock.scripted_outputs = {103, 103, 9, 102, 102, 102, 103};

        SchedulerConfig scfg{};
        scfg.tool_call_open_id = 9;
        scfg.tool_args_id      = 32;
        scfg.think_open_id     = 34;
        scfg.think_close_id    = 35;
        SparklesScheduler sched(&mock, scfg);

        RequestSpec r{};
        r.prompt_tokens       = make_prompt(14u, 32u);
        r.max_tokens          = 7u;
        r.ignore_eos          = true;
        r.vocab_trie          = vt;
        r.declared_tool_names = {"get_weather"};
        const auto got = run_single_req(sched, std::move(r));
        const std::vector<int32_t> expected = {103, 103, 9, 100, 101, 32, 103};
        REQUIRE(got == expected);
        REQUIRE(mock.spec_slot0_calls >= 1u);
        REQUIRE(mock.spec_stop_sets >= 1u);
        REQUIRE(mock.vocab_mask_sets >= 3u);
        REQUIRE(mock.rewind_calls == 0u);
    }

    /* Case D2 (Astra final P1): Speculative burst starting INSIDE [THINK] that emits
     * `[/THINK] -> [TOOL_CALLS] -> evil_fn` in one burst with rewind disabled MUST truncate
     * at [TOOL_CALLS] and mask the very next step into "get_weather"! */
    {
        MockGangBackend mock(4096u, 512u, 512u);
        mock.mutable_caps().has_vocab_mask = true;
        mock.mutable_caps().has_speculation = true;
        mock.disable_rewind = true;
        /* Prefill emits [THINK](34); next spec burst emits [/THINK](35), [TOOL_CALLS](9) -> stops!
         * Unspeculated masked steps redirect evil_fn(102) x3 -> 100("get_"), 101("weather"), 32([ARGS]), 103! */
        mock.scripted_outputs = {34, 35, 9, 102, 102, 102, 103};

        SchedulerConfig scfg{};
        scfg.tool_call_open_id = 9;
        scfg.tool_args_id      = 32;
        scfg.think_open_id     = 34;
        scfg.think_close_id    = 35;
        SparklesScheduler sched(&mock, scfg);

        RequestSpec r{};
        r.prompt_tokens       = make_prompt(16u, 32u);
        r.max_tokens          = 7u;
        r.ignore_eos          = true;
        r.vocab_trie          = vt;
        r.declared_tool_names = {"get_weather"};
        const auto got = run_single_req(sched, std::move(r));
        const std::vector<int32_t> expected = {34, 35, 9, 100, 101, 32, 103};
        REQUIRE(got == expected);
        REQUIRE(mock.spec_slot0_calls >= 1u);
        REQUIRE(mock.vocab_mask_sets >= 3u);
        REQUIRE(mock.rewind_calls == 0u);
    }

    /* Case E (P1-02): Qwen4-style XML tool tokenizer (tool_call_open_id >= 0, tool_args_id == -1):
     * ToolNameGuard MUST NOT activate or mask logits (preserves <tool_call>\n<function=...> syntax)! */
    {
        MockGangBackend mock(4096u, 512u, 512u);
        mock.mutable_caps().has_vocab_mask = true;
        mock.mutable_caps().has_speculation = false;
        mock.scripted_outputs = {9, 102, 103};

        SchedulerConfig scfg{};
        scfg.tool_call_open_id = 9;
        scfg.tool_args_id      = -1; /* Qwen4 has no [ARGS] token */
        SparklesScheduler sched(&mock, scfg);

        RequestSpec r{};
        r.prompt_tokens       = make_prompt(15u, 32u);
        r.max_tokens          = 3u;
        r.ignore_eos          = true;
        r.vocab_trie          = vt;
        r.declared_tool_names = {"get_weather"};
        const auto got = run_single_req(sched, std::move(r));
        const std::vector<int32_t> expected = {9, 102, 103};
        REQUIRE(got == expected);
        REQUIRE(mock.vocab_mask_sets == 0u);
        REQUIRE(mock.spec_stop_sets == 0u);
    }
}

/* W17 Harvest #3 (basalt #5512 / 8fce883bc6): Transactional parked KV loan reclamation & TURN_ANCHOR protection. */
static void test_w17_parked_kv_loan_reclamation() {
    std::printf("[w17 4] basalt #5512 parked KV loan reclamation (alternating convs, TURN_ANCHOR & rollback safety)\n");
    /* 1. Two alternating conversations in a 2-checkpoint pool (max_batch=1):
     *    Conv A Turn 2 reclaims A1 WITHOUT evicting B1, so Conv B Turn 2 hits B1 in RAM! */
    auto make_req = [](const std::vector<int32_t>& toks, uint32_t max_toks = 8u) {
        RequestSpec r{};
        r.prompt_tokens = toks;
        r.max_tokens    = max_toks;
        r.ignore_eos    = true;
        return r;
    };
    {
        MockGangBackend mock(4096u, 512u, 512u);
        mock.mutable_caps().max_batch = 1u;
        SchedulerConfig scfg{};
        scfg.max_prefix_checkpoints = 2u;
        SparklesScheduler sched(&mock, scfg);

        const auto a1 = make_prompt(101u, 64u);
        const auto b1 = make_prompt(202u, 64u);
        const auto ga1 = run_single_req(sched, make_req(a1, 8u));
        const auto gb1 = run_single_req(sched, make_req(b1, 8u));
        REQUIRE(ga1.size() == 8u && gb1.size() == 8u);
        REQUIRE(sched.stats(false).prefix_checkpoints == 2u);

        /* Conv A Turn 2 extends a1 + ga1[0..6] (the 7 evaluated tokens) + new user suffix -> restores A1 & reclaims A1! */
        auto a2 = a1;
        a2.insert(a2.end(), ga1.begin(), ga1.begin() + 7);
        auto a2_u = make_prompt(103u, 24u);
        a2.insert(a2.end(), a2_u.begin(), a2_u.end());
        uint32_t ca2 = 0u;
        const auto ga2 = run_single_req(sched, make_req(a2, 8u), &ca2);
        REQUIRE(ga2 == MockGangBackend::reference_generate(a2, 8u));
        REQUIRE(ca2 == 71u); /* 64 prompt + 7 evaluated tokens from A1 */
        const auto st_after_a2 = sched.stats(false);
        const auto st_after_a2_full = sched.stats(true);
        REQUIRE(st_after_a2.parked_loan_reclaims >= 1ull);
        REQUIRE(st_after_a2.parked_loan_reclaims == st_after_a2_full.parked_loan_reclaims);
        REQUIRE(st_after_a2.prefix_checkpoints == 2u);

        /* Conv B Turn 2 MUST STILL hit B1 in RAM (was NOT evicted by Conv A Turn 2)! */
        auto b2 = b1;
        b2.insert(b2.end(), gb1.begin(), gb1.begin() + 7);
        auto b2_u = make_prompt(204u, 24u);
        b2.insert(b2.end(), b2_u.begin(), b2_u.end());
        uint32_t cb2 = 0u;
        const auto gb2 = run_single_req(sched, make_req(b2, 8u), &cb2);
        REQUIRE(gb2 == MockGangBackend::reference_generate(b2, 8u));
        REQUIRE(cb2 == 71u);
        REQUIRE(sched.stats(false).parked_loan_reclaims >= 2ull);
    }

    /* 2. Transactional safety: if save_snapshot fails on Turn 2 finish, parent loan A1 survives 100% intact! */
    {
        MockGangBackend mock(4096u, 512u, 512u);
        mock.mutable_caps().max_batch = 1u;
        SchedulerConfig scfg{};
        scfg.max_prefix_checkpoints = 2u;
        SparklesScheduler sched(&mock, scfg);

        const auto a1 = make_prompt(301u, 64u);
        const auto b1 = make_prompt(401u, 64u);
        const auto ga1 = run_single_req(sched, make_req(a1, 8u));
        run_single_req(sched, make_req(b1, 8u));

        /* Fail BOTH finish-time save_snapshot AND departing-IDLE-slot archive when B1 evicts slot 0:
         * parent loan A1 MUST survive 100% intact when save_snapshot fails! */
        auto a2 = a1;
        a2.insert(a2.end(), ga1.begin(), ga1.begin() + 7);
        auto a2_u = make_prompt(302u, 24u);
        a2.insert(a2.end(), a2_u.begin(), a2_u.end());
        mock.fail_save_snapshot_count = 2;
        uint32_t ca2 = 0u;
        run_single_req(sched, make_req(a2, 8u), &ca2);
        REQUIRE(ca2 == 71u);
        REQUIRE(sched.stats(false).parked_loan_reclaims == 0ull); /* failed save must NOT reclaim parent! */

        /* Flush slot 0 with B1 (departing archive also fails), then submit A3 starting from A1 -> A1 MUST STILL BE IN RAM! */
        run_single_req(sched, make_req(b1, 8u));
        REQUIRE(sched.stats(false).parked_loan_reclaims == 0ull);
        auto a3 = a1;
        a3.insert(a3.end(), ga1.begin(), ga1.begin() + 7);
        a3.push_back(777);
        uint32_t ca3 = 0u;
        const auto ga3 = run_single_req(sched, make_req(a3, 8u), &ca3);
        REQUIRE(ga3 == MockGangBackend::reference_generate(a3, 8u));
        REQUIRE(ca3 == 71u);
    }

    /* 2b. Multi-borrower fork safety: two concurrent slots restored from the same CONVERSATION_END
     * checkpoint must NEVER steal the shared parent from each other! */
    {
        MockGangBackend mock(4096u, 512u, 512u);
        mock.mutable_caps().max_batch = 2u;
        SchedulerConfig scfg{};
        scfg.max_prefix_checkpoints = 4u;
        SparklesScheduler sched(&mock, scfg);

        const auto parent = make_prompt(350u, 64u);
        const auto gp = run_single_req(sched, make_req(parent, 8u));
        /* Evict slot 0 with an unrelated prompt so parent (71t) is parked ONLY in checkpoints */
        run_single_req(sched, make_req(make_prompt(351u, 64u), 8u));

        /* Submit two concurrent forks extending parent[0..70] on slots 0 and 1 simultaneously */
        auto f1 = parent; f1.insert(f1.end(), gp.begin(), gp.begin() + 7);
        auto t1 = make_prompt(352u, 20u); f1.insert(f1.end(), t1.begin(), t1.end());
        auto f2 = parent; f2.insert(f2.end(), gp.begin(), gp.begin() + 7);
        auto t2 = make_prompt(353u, 20u); f2.insert(f2.end(), t2.begin(), t2.end());
        auto hf1 = sched.submit(make_req(f1, 8u));
        auto hf2 = sched.submit(make_req(f2, 8u));
        while (sched.has_pending_work()) sched.step_once();
        REQUIRE(hf1->cached_tokens == 71u && hf2->cached_tokens == 71u);
        /* Multi-borrower checkpoint (hit_count == 2) must NOT be reclaimed! */
        REQUIRE(sched.stats(false).parked_loan_reclaims == 0ull);
    }

    /* 3. Protected TURN_ANCHOR is NEVER reclaimed as a loan! */
    {
        MockGangBackend mock(4096u, 512u, 512u);
        mock.mutable_caps().max_batch = 1u;
        SchedulerConfig scfg{};
        scfg.max_prefix_checkpoints = 3u;
        SparklesScheduler sched(&mock, scfg);

        auto sys = make_prompt(501u, 32u);
        auto q1 = sys;
        auto q1_u = make_prompt(502u, 32u);
        q1.insert(q1.end(), q1_u.begin(), q1_u.end());
        RequestSpec rq1{};
        rq1.prompt_tokens    = q1;
        rq1.turn_checkpoints = {32u};
        rq1.max_tokens       = 8u;
        rq1.ignore_eos       = true;
        run_single_req(sched, std::move(rq1));

        /* Different user sharing ONLY the 32-token system TURN_ANCHOR */
        auto q2 = sys;
        auto q2_u = make_prompt(503u, 32u);
        q2.insert(q2.end(), q2_u.begin(), q2_u.end());
        uint32_t cq2 = 0u;
        RequestSpec rq2{};
        rq2.prompt_tokens = q2;
        rq2.max_tokens    = 8u;
        rq2.ignore_eos    = true;
        run_single_req(sched, std::move(rq2), &cq2);
        REQUIRE(cq2 == 32u);
        REQUIRE(sched.stats(false).parked_loan_reclaims == 0ull);

        /* Third user STILL hits the preserved 32-token TURN_ANCHOR! */
        auto q3 = sys;
        auto q3_u = make_prompt(504u, 32u);
        q3.insert(q3.end(), q3_u.begin(), q3_u.end());
        uint32_t cq3 = 0u;
        RequestSpec rq3{};
        rq3.prompt_tokens = q3;
        rq3.max_tokens    = 8u;
        rq3.ignore_eos    = true;
        run_single_req(sched, std::move(rq3), &cq3);
        REQUIRE(cq3 == 32u);
    }
}

/* W17 Harvest #3 (KvDiskStore hardening): Corrupt disk files / key mismatch / deserialize failure
 * cleanly unlink and fall back to bit-exact cold prefill; dead-PID orphan tmp files cleaned on open. */
static void test_w17_disk_corruption_and_fallback() {
    std::printf("[w17 5] KvDiskStore hardening (CRC/key/deserialize corruption -> cold fallback, orphan tmp cleanup)\n");
    std::string tmpl = (std::filesystem::temp_directory_path() / "sparkles_w17_skv_XXXXXX").string();
    char* td = ::mkdtemp(tmpl.data());
    REQUIRE(td != nullptr);
    const std::string disk_dir(td);

    auto cleanup_dir = [&]() {
        std::error_code ec;
        std::filesystem::remove_all(disk_dir, ec);
    };

    const auto p_base = make_prompt(601u, 96u);
    const auto p_follow = [&]() {
        auto v = p_base;
        auto t = make_prompt(602u, 16u);
        v.insert(v.end(), t.begin(), t.end());
        return v;
    }();
    const auto ref_follow = MockGangBackend::reference_generate(p_follow, 12u);

    auto spill_fresh_checkpoint = [&]() -> std::string {
        MockGangBackend mock(4096u, 512u, 512u);
        mock.mutable_caps().max_batch = 1u;
        SchedulerConfig scfg{};
        scfg.max_prefix_checkpoints = 1u;
        scfg.kv_disk_dir            = disk_dir;
        scfg.kv_disk_max_bytes      = 64ull * 1024ull * 1024ull;
        scfg.kv_disk_min_tokens     = 64u;
        SparklesScheduler sched(&mock, scfg);

        /* Run p_base -> saved in RAM (1/1), then run unrelated prompt to evict & spill p_base to disk! */
        RequestSpec r1{}; r1.prompt_tokens = p_base; r1.max_tokens = 1u; r1.ignore_eos = true;
        run_single_req(sched, std::move(r1));
        RequestSpec r2{}; r2.prompt_tokens = make_prompt(700u, 80u); r2.max_tokens = 1u; r2.ignore_eos = true;
        run_single_req(sched, std::move(r2));
        sched.flush_disk_cache();

        for (const auto& ent : std::filesystem::directory_iterator(disk_dir)) {
            const std::string fn = ent.path().filename().string();
            if (fn.size() == 36u && fn.substr(32u) == ".skv") {
                return ent.path().string();
            }
        }
        return {};
    };

    /* 1. Valid disk restore succeeds with kv_disk_hits == 1 & bit-exact output */
    const std::string skv_path = spill_fresh_checkpoint();
    REQUIRE(!skv_path.empty());
    {
        MockGangBackend mock(4096u, 512u, 512u);
        SchedulerConfig scfg{};
        scfg.max_prefix_checkpoints = 2u;
        scfg.kv_disk_dir            = disk_dir;
        scfg.kv_disk_max_bytes      = 64ull * 1024ull * 1024ull;
        scfg.kv_disk_min_tokens     = 64u;
        SparklesScheduler sched(&mock, scfg);

        uint32_t cached = 0u;
        RequestSpec rf{}; rf.prompt_tokens = p_follow; rf.max_tokens = 12u; rf.ignore_eos = true;
        const auto got = run_single_req(sched, std::move(rf), &cached);
        REQUIRE(got == ref_follow);
        REQUIRE(cached == 96u);
        REQUIRE(sched.stats(false).kv_disk_hits == 1ull);
    }

    /* 2. Corrupt payload byte (CRC32 mismatch) -> unlinked, falls back to bit-exact cold prefill! */
    {
        std::fstream fs(skv_path, std::ios::in | std::ios::out | std::ios::binary);
        REQUIRE(fs.good());
        fs.seekg(0, std::ios::end);
        const std::streamoff fsz = fs.tellg();
        REQUIRE(fsz > 128);
        fs.seekg(fsz - 1);
        char b = 0;
        fs.read(&b, 1);
        b ^= 0x5A;
        fs.seekp(fsz - 1);
        fs.write(&b, 1);
        fs.close();

        MockGangBackend mock(4096u, 512u, 512u);
        SchedulerConfig scfg{};
        scfg.max_prefix_checkpoints = 2u;
        scfg.kv_disk_dir            = disk_dir;
        scfg.kv_disk_max_bytes      = 64ull * 1024ull * 1024ull;
        scfg.kv_disk_min_tokens     = 64u;
        SparklesScheduler sched(&mock, scfg);

        uint32_t cached = 999u;
        RequestSpec rf{}; rf.prompt_tokens = p_follow; rf.max_tokens = 12u; rf.ignore_eos = true;
        const auto got = run_single_req(sched, std::move(rf), &cached);
        REQUIRE(got == ref_follow);
        REQUIRE(cached == 0u);
        REQUIRE(sched.stats(false).kv_disk_hits == 0ull);
        REQUIRE(!std::filesystem::exists(skv_path)); /* corrupt file unlinked! */
    }

    /* 3. Backend deserialize_checkpoint failure -> purged, hit NOT incremented, bit-exact cold fallback! */
    {
        for (const auto& ent : std::filesystem::directory_iterator(disk_dir)) {
            std::filesystem::remove(ent.path());
        }
        const std::string skv2 = spill_fresh_checkpoint();
        REQUIRE(!skv2.empty());

        MockGangBackend mock(4096u, 512u, 512u);
        mock.fail_next_deserialize = true;
        SchedulerConfig scfg{};
        scfg.max_prefix_checkpoints = 2u;
        scfg.kv_disk_dir            = disk_dir;
        scfg.kv_disk_max_bytes      = 64ull * 1024ull * 1024ull;
        scfg.kv_disk_min_tokens     = 64u;
        SparklesScheduler sched(&mock, scfg);

        uint32_t cached = 999u;
        RequestSpec rf{}; rf.prompt_tokens = p_follow; rf.max_tokens = 12u; rf.ignore_eos = true;
        const auto got = run_single_req(sched, std::move(rf), &cached);
        REQUIRE(got == ref_follow);
        REQUIRE(cached == 0u);
        REQUIRE(sched.stats(false).kv_disk_hits == 0ull);
        REQUIRE(!std::filesystem::exists(skv2));
    }

    /* 4. Filename key mismatch + short truncated .skv + dead-PID orphan tmp cleanup vs live-PID tmp preservation */
    {
        for (const auto& ent : std::filesystem::directory_iterator(disk_dir)) {
            std::filesystem::remove(ent.path());
        }
        const std::string skv3 = spill_fresh_checkpoint();
        REQUIRE(!skv3.empty());
        const std::string swapped = disk_dir + "/deadbeefdeadbeefdeadbeefdeadbeef.skv";
        std::filesystem::rename(skv3, swapped);

        const std::string trunc_file = disk_dir + "/11111111111111111111111111111111.skv";
        { std::ofstream f(trunc_file, std::ios::binary); f << "short"; }

        const std::string dead_tmp = disk_dir + "/22222222222222222222222222222222.skv.tmp.99999999.1";
        { std::ofstream f(dead_tmp, std::ios::binary); f << "orphan"; }

        const std::string live_tmp = disk_dir + "/33333333333333333333333333333333.skv.tmp." +
                                     std::to_string((long)::getpid()) + ".1";
        { std::ofstream f(live_tmp, std::ios::binary); f << "in_flight"; }

        KvDiskStore store;
        REQUIRE(store.open(disk_dir, 64ull * 1024ull * 1024ull, 0x5717CAFEBABE0001ull));
        REQUIRE(!std::filesystem::exists(swapped));    /* key-mismatched file unlinked! */
        REQUIRE(!std::filesystem::exists(trunc_file)); /* short-header truncated .skv unlinked! */
        REQUIRE(!std::filesystem::exists(dead_tmp));   /* dead-PID orphan tmp unlinked! */
        REQUIRE(std::filesystem::exists(live_tmp));    /* live-PID in-flight tmp preserved! */
        store.flush_and_stop();
    }

    cleanup_dir();
}

/* W18 Part B A1: Multi-slot 0-ULP JSON/grammar speculative decode boost.
 * Proves exact token-for-token parity between A1 speculative verify-then-validate and
 * always-masked AR decode across B=1 solo, B=4 mixed (2x JSON + 2x chat, 0 batch split!),
 * stochastic IN_THINK -> [/THINK] -> JSON_BODY handoff, and SPARKLES_JSON_SPEC=0 kill switch. */
static void test_w18_a1_json_spec_parity() {
    std::printf("[w18 A1] Multi-slot 0-ULP JSON/grammar speculative decode (B=1, B=4 mixed, IN_THINK, kill switch)\n");
    ScopedEnv jspec_env("SPARKLES_JSON_SPEC");
    jspec_env.unset();

    /* Synthetic 1024-token vocabulary:
     *   34 = [THINK] (special), 35 = [/THINK] (special), 1023 = EOS (special)
     *   10 = "{\"ok\":", 11 = "true", 12 = "}", 13 = "false", 14 = "INVALID_PROSE"
     *   100..227 = single ASCII chars (100 + ch) so spaces come AFTER structural tokens
     *   and lowest-bit masked fallback naturally completes {"ok":true} within 4 tokens! */
    constexpr int32_t TOK_OPEN_OK = 10;
    constexpr int32_t TOK_TRUE    = 11;
    constexpr int32_t TOK_RBRACE  = 12;
    constexpr int32_t TOK_PROSE   = 14;
    auto vt = VocabTrieIndex::build(
        1024u,
        [](int32_t id) -> std::string {
            if (id == 10) return "{\"ok\":";
            if (id == 11) return "true";
            if (id == 12) return "}";
            if (id == 13) return "false";
            if (id == 14) return "INVALID_PROSE";
            if (id >= 100 && id < 228) {
                char c = (char)(id - 100);
                if (c >= 0x20 && c < 0x7f) return std::string(1, c);
            }
            return "z";
        },
        [](int32_t id) -> bool {
            return id == 34 || id == 35 || id == MockGangBackend::MOCK_EOS;
        });
    REQUIRE(vt != nullptr);

    JsonValue schema{};
    std::string jerr;
    REQUIRE(JsonParser::parse(
        R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})",
        schema, &jerr));
    auto grammar = JsonSchemaGrammar::compile(schema, jerr);
    REQUIRE(grammar != nullptr);

    /* 1. B=1 Greedy JSON spec with scripted valid + invalid burst vs always-masked AR witness */
    {
        /* Scripted unmasked outputs:
         * Prefill emits 300 ("{\"ok\":") -> valid!
         * Spec burst tries: 301 ("true", valid), 303 ("INVALID_PROSE" -> invalid at k=1 -> masked to 225? or 132 ' ' -> wait: lowest allowed after true is space 132 or '}'!)
         * To make deterministic parity 100% independent of scripted_cursor, use hash-driven deterministic outputs! */
        const auto prompt = make_prompt(701u, 32u);

        /* Always-masked AR witness (has_speculation = false) */
        MockGangBackend mock_ar(4096u, 512u, 512u);
        mock_ar.mutable_caps().has_vocab_mask  = true;
        mock_ar.mutable_caps().has_speculation = false;
        SchedulerConfig scfg{};
        scfg.think_open_id  = 34;
        scfg.think_close_id = 35;
        SparklesScheduler sched_ar(&mock_ar, scfg);

        RequestSpec r_ar{};
        r_ar.prompt_tokens              = prompt;
        r_ar.max_tokens                 = 32u;
        r_ar.allow_think_before_grammar = false;
        r_ar.grammar                    = grammar;
        r_ar.vocab_trie                 = vt;
        const auto got_ar = run_single_req(sched_ar, std::move(r_ar));
        REQUIRE(!got_ar.empty());

        /* Reconstruct emitted JSON and verify RFC 8259 validity! */
        std::string json_ar;
        for (int32_t t : got_ar) json_ar += std::string(vt->token_bytes(t));
        JsonValue parsed_ar{};
        REQUIRE(JsonParser::parse(json_ar, parsed_ar, &jerr));
        REQUIRE(parsed_ar.is_object() && parsed_ar.get("ok") && parsed_ar.get("ok")->is_bool());

        /* A1 Speculative run (has_speculation = true, in_step_grammar_verify = true, NO rewind!) */
        MockGangBackend mock_spec(4096u, 512u, 512u);
        mock_spec.mutable_caps().has_vocab_mask        = true;
        mock_spec.mutable_caps().has_speculation       = true;
        mock_spec.disable_rewind                       = true;
        mock_spec.enable_in_step_grammar_verify        = true;
        SparklesScheduler sched_spec(&mock_spec, scfg);

        RequestSpec r_sp{};
        r_sp.prompt_tokens              = prompt;
        r_sp.max_tokens                 = 32u;
        r_sp.allow_think_before_grammar = false;
        r_sp.grammar                    = grammar;
        r_sp.vocab_trie                 = vt;
        const auto got_sp = run_single_req(sched_spec, std::move(r_sp));
        REQUIRE(got_sp == got_ar); /* 0-ULP bit-exact token-for-token parity! */
        REQUIRE(mock_spec.spec_slot0_calls >= 1u);
        REQUIRE(mock_spec.decode_batch_calls == 0u);
    }

    /* 1b. B=1 scripted valid multi-token JSON burst -> 0 mask overrides on valid JSON burst! */
    {
        MockGangBackend mock_sp(4096u, 512u, 512u);
        mock_sp.mutable_caps().has_vocab_mask         = true;
        mock_sp.mutable_caps().has_speculation        = true;
        mock_sp.disable_rewind                        = true;
        mock_sp.enable_in_step_grammar_verify         = true;
        mock_sp.scripted_outputs = {TOK_OPEN_OK, TOK_TRUE, TOK_RBRACE, MockGangBackend::MOCK_EOS};

        SchedulerConfig scfg{};
        scfg.think_open_id  = 34;
        scfg.think_close_id = 35;
        SparklesScheduler sched_sp(&mock_sp, scfg);

        RequestSpec r{};
        r.prompt_tokens              = make_prompt(702u, 32u);
        r.max_tokens                 = 16u;
        r.allow_think_before_grammar = false;
        r.grammar                    = grammar;
        r.vocab_trie                 = vt;
        const auto got = run_single_req(sched_sp, std::move(r));
        const std::vector<int32_t> expected = {TOK_OPEN_OK, TOK_TRUE, TOK_RBRACE}; /* EOS stops without emitting token event */
        REQUIRE(got == expected);
        REQUIRE(mock_sp.spec_slot0_calls == 1u);       /* ENTIRE JSON body + EOS verified in 1 spec burst! */
        REQUIRE(mock_sp.grammar_spec_overrides == 0u); /* ZERO mask overrides needed! */
        REQUIRE(mock_sp.decode_batch_calls == 0u);
    }

    /* 2. B=4 True Mixed-Temperature Wave (2x Greedy JSON-Schema T=0 + 2x Stochastic Chat T=0.7) ->
     *    ZERO batch splits + 0-ULP parity on BOTH JSON and stochastic slots! */
    {
        const std::vector<std::vector<int32_t>> prompts = {
            make_prompt(710u, 32u),
            make_prompt(711u, 32u),
            make_prompt(712u, 32u),
            make_prompt(713u, 32u),
        };
        const bool is_json[4] = {true, false, true, false};

        /* Compute exact C=1 always-masked AR witnesses for each of the 4 requests */
        std::vector<std::vector<int32_t>> witnesses(4);
        for (int i = 0; i < 4; ++i) {
            MockGangBackend m_ref(4096u, 512u, 512u);
            m_ref.mutable_caps().has_vocab_mask  = true;
            m_ref.mutable_caps().has_speculation = false;
            SchedulerConfig scfg{};
            scfg.think_open_id  = 34;
            scfg.think_close_id = 35;
            SparklesScheduler s_ref(&m_ref, scfg);
            RequestSpec r{};
            r.prompt_tokens              = prompts[i];
            r.max_tokens                 = 24u;
            r.ignore_eos                 = !is_json[i];
            r.allow_think_before_grammar = false;
            r.sampling.temperature       = is_json[i] ? 0.0f : 0.7f;
            r.sampling.top_k             = is_json[i] ? 0u : 40u;
            if (is_json[i]) { r.grammar = grammar; r.vocab_trie = vt; }
            witnesses[i] = run_single_req(s_ref, std::move(r));
            REQUIRE(!witnesses[i].empty());
        }

        /* Now run ALL 4 concurrently in ONE A1 mixed-temperature batched speculative scheduler! */
        MockGangBackend m_mix(4096u, 2048u, 512u, /*any_slot_spec=*/true);
        m_mix.mutable_caps().has_vocab_mask        = true;
        m_mix.mutable_caps().has_speculation       = true;
        m_mix.disable_rewind                       = true;
        m_mix.enable_in_step_grammar_verify        = true;
        SchedulerConfig scfg{};
        scfg.think_open_id  = 34;
        scfg.think_close_id = 35;
        SparklesScheduler s_mix(&m_mix, scfg);

        std::vector<StreamTrace> tr(4);
        for (int i = 0; i < 4; ++i) {
            RequestSpec r{};
            r.prompt_tokens              = prompts[i];
            r.max_tokens                 = 24u;
            r.ignore_eos                 = !is_json[i];
            r.allow_think_before_grammar = false;
            r.sampling.temperature       = is_json[i] ? 0.0f : 0.7f;
            r.sampling.top_k             = is_json[i] ? 0u : 40u;
            if (is_json[i]) { r.grammar = grammar; r.vocab_trie = vt; }
            tr[i].h = s_mix.submit(std::move(r));
        }
        uint32_t step = 0u;
        while (s_mix.has_pending_work()) {
            s_mix.step_once();
            drain(tr, m_mix, ++step);
            REQUIRE(step < 10000u);
        }
        for (int i = 0; i < 4; ++i) {
            REQUIRE(tr[i].got == witnesses[i]); /* 0-ULP bit-exact on BOTH JSON AND stochastic chat slots! */
        }
        REQUIRE(m_mix.spec_batch_calls >= 1u);
        REQUIRE(m_mix.decode_batch_calls == 0u); /* ZERO batch splits! */
    }

    /* 3. Stochastic (T = 0.7) JSON-schema request in IN_THINK: speculates through [THINK]...[/THINK],
     *    stops transactionally at [/THINK], then switches cleanly to masked AR decode for JSON_BODY! */
    {
        MockGangBackend m_st(4096u, 512u, 512u);
        m_st.mutable_caps().has_vocab_mask        = true;
        m_st.mutable_caps().has_speculation       = true;
        m_st.disable_rewind                       = true;
        m_st.enable_in_step_grammar_verify        = true;
        /* Prefill emits TOK_PROSE (thinking prose); spec burst emits TOK_PROSE, 35 ([/THINK] -> stops!);
         * JSON_BODY runs masked AR: TOK_OPEN_OK, TOK_TRUE, TOK_RBRACE, EOS! */
        m_st.scripted_outputs = {TOK_PROSE, TOK_PROSE, 35, TOK_OPEN_OK, TOK_TRUE, TOK_RBRACE, MockGangBackend::MOCK_EOS};

        SchedulerConfig scfg{};
        scfg.think_open_id  = 34;
        scfg.think_close_id = 35;
        SparklesScheduler s_st(&m_st, scfg);

        RequestSpec r{};
        r.prompt_tokens              = make_prompt(720u, 32u);
        r.max_tokens                 = 16u;
        r.start_in_think             = true;
        r.sampling.temperature       = 0.7f;
        r.sampling.top_k             = 0u;
        r.grammar                    = grammar;
        r.vocab_trie                 = vt;
        const auto got = run_single_req(s_st, std::move(r));
        const std::vector<int32_t> expected = {TOK_PROSE, TOK_PROSE, 35, TOK_OPEN_OK, TOK_TRUE, TOK_RBRACE};
        REQUIRE(got == expected);
        REQUIRE(m_st.spec_slot0_calls == 1u);   /* IN_THINK accelerated by speculation! */
        REQUIRE(m_st.decode_batch_calls >= 3u); /* Stochastic JSON_BODY safely masked AR! */
        REQUIRE(m_st.vocab_mask_sets >= 3u);
    }

    /* 4. SPARKLES_JSON_SPEC=0 kill switch cleanly restores pure unspeculated masked decode */
    {
        jspec_env.set("0");
        MockGangBackend m_off(4096u, 512u, 512u);
        m_off.mutable_caps().has_vocab_mask        = true;
        m_off.mutable_caps().has_speculation       = true;
        m_off.enable_in_step_grammar_verify        = true;
        m_off.scripted_outputs = {TOK_OPEN_OK, TOK_TRUE, TOK_RBRACE, MockGangBackend::MOCK_EOS};

        SchedulerConfig scfg{};
        scfg.think_open_id  = 34;
        scfg.think_close_id = 35;
        SparklesScheduler s_off(&m_off, scfg);

        RequestSpec r{};
        r.prompt_tokens              = make_prompt(721u, 32u);
        r.max_tokens                 = 16u;
        r.allow_think_before_grammar = false;
        r.grammar                    = grammar;
        r.vocab_trie                 = vt;
        const auto got = run_single_req(s_off, std::move(r));
        const std::vector<int32_t> expected = {TOK_OPEN_OK, TOK_TRUE, TOK_RBRACE};
        REQUIRE(got == expected);
        REQUIRE(m_off.spec_slot0_calls == 0u);
        REQUIRE(m_off.decode_batch_calls >= 3u);
        jspec_env.unset();
    }

    /* 5. P0-03 Positive-temperature top_k=1 greedy JSON-schema request (temperature=0.7, top_k=1):
     *    Must match always-masked AR witness 0-ULP when unmasked prediction violates grammar! */
    {
        const auto prompt = make_prompt(722u, 32u);
        MockGangBackend m_ref(4096u, 512u, 512u);
        m_ref.mutable_caps().has_vocab_mask  = true;
        m_ref.mutable_caps().has_speculation = false;
        SchedulerConfig scfg{};
        scfg.think_open_id  = 34;
        scfg.think_close_id = 35;
        SparklesScheduler s_ref(&m_ref, scfg);
        RequestSpec r_ref{};
        r_ref.prompt_tokens              = prompt;
        r_ref.max_tokens                 = 16u;
        r_ref.allow_think_before_grammar = false;
        r_ref.sampling.temperature       = 0.7f;
        r_ref.sampling.top_k             = 1u;
        r_ref.grammar                    = grammar;
        r_ref.vocab_trie                 = vt;
        const auto ref_toks = run_single_req(s_ref, std::move(r_ref));
        REQUIRE(!ref_toks.empty());

        MockGangBackend m_sp(4096u, 512u, 512u);
        m_sp.mutable_caps().has_vocab_mask        = true;
        m_sp.mutable_caps().has_speculation       = true;
        m_sp.disable_rewind                       = true;
        m_sp.enable_in_step_grammar_verify        = true;
        SparklesScheduler s_sp(&m_sp, scfg);
        RequestSpec r_sp{};
        r_sp.prompt_tokens              = prompt;
        r_sp.max_tokens                 = 16u;
        r_sp.allow_think_before_grammar = false;
        r_sp.sampling.temperature       = 0.7f;
        r_sp.sampling.top_k             = 1u;
        r_sp.grammar                    = grammar;
        r_sp.vocab_trie                 = vt;
        const auto sp_toks = run_single_req(s_sp, std::move(r_sp));
        REQUIRE(sp_toks == ref_toks);
        REQUIRE(m_sp.spec_slot0_calls >= 1u);
        REQUIRE(m_sp.grammar_spec_overrides >= 1u);
    }
}

/* W18 Part B B2: Completion-aligned prefill wave yield, same-tick post-snapshot tail flush,
 * and configurable 18432 concurrent prefill quantum. */
static void test_w18_b2_completion_aligned_prefill() {
    std::printf("[w18 B2] Completion-aligned prefill wave yield, post-snapshot tail flush & 18432 quantum\n");
    ScopedEnv ca_env("SPARKLES_COMPLETION_ALIGNED_PREFILL");
    ScopedEnv cq_env("SPARKLES_CONCURRENT_PREFILL_QUANTUM");

    /* 1. Completion-aligned wave yield: 2500t prompt + 16000t prompt under 8192 solo budget
     *    yields immediately after 2500t instead of tacking on 5664t of the 16K prompt! */
    auto run_pair = [&](bool enable_ca, bool enable_ckpt, uint32_t short_len, double& short_ttft,
                        uint32_t& first_wave_toks, bool& saw_nm1_ckpt) {
        if (enable_ca) ca_env.set("1"); else ca_env.set("0");
        MockGangBackend mock(40960u, 16384u, 8192u);
        SchedulerConfig scfg{};
        scfg.solo_prefill_quantum   = 8192u;
        scfg.max_prefix_checkpoints = enable_ckpt ? 4u : 0u;
        SparklesScheduler sched(&mock, scfg);

        const auto p0 = make_prompt(801u, short_len);
        const auto p1 = make_prompt(802u, 16000u);
        const auto r0 = MockGangBackend::reference_generate(p0, 8u);
        const auto r1 = MockGangBackend::reference_generate(p1, 8u);

        std::vector<StreamTrace> tr(2);
        { RequestSpec s{}; s.prompt_tokens = p0; s.max_tokens = 8u; s.ignore_eos = true; tr[0].h = sched.submit(std::move(s)); }
        { RequestSpec s{}; s.prompt_tokens = p1; s.max_tokens = 8u; s.ignore_eos = true; tr[1].h = sched.submit(std::move(s)); }
        uint32_t step = 0u;
        while (sched.has_pending_work()) {
            sched.step_once();
            drain(tr, mock, ++step);
            REQUIRE(step < 5000u);
        }
        REQUIRE(tr[0].got == r0 && tr[1].got == r1);
        short_ttft      = tr[0].first_ts;
        first_wave_toks = mock.prefill_wave_sizes.empty() ? 0u : mock.prefill_wave_sizes[0];
        saw_nm1_ckpt    = std::find(mock.saved_snapshot_positions.begin(),
                                    mock.saved_snapshot_positions.end(),
                                    short_len - 1u) != mock.saved_snapshot_positions.end();
    };

    double ttft_on = 0.0, ttft_off = 0.0;
    uint32_t w0_on = 0u, w0_off = 0u;
    bool ck_on = false, ck_off = false;
    run_pair(true,  false, 2500u, ttft_on,  w0_on,  ck_on);
    run_pair(false, false, 2500u, ttft_off, w0_off, ck_off);
    std::printf("  yield: on_ttft=%.3fs (w0=%u) vs off_ttft=%.3fs (w0=%u)\n", ttft_on, w0_on, ttft_off, w0_off);
    REQUIRE(w0_on == 2500u);
    REQUIRE(w0_off > 7000u);
    REQUIRE(ttft_on < ttft_off - 0.50);

    /* 2. Same-tick post-snapshot N-1 tail flush (active_decodes == 0) */
    double ft_on = 0.0, ft_off = 0.0;
    uint32_t fw_on = 0u, fw_off = 0u;
    bool fck_on = false, fck_off = false;
    run_pair(true,  true, 3000u, ft_on,  fw_on,  fck_on);
    run_pair(false, true, 3000u, ft_off, fw_off, fck_off);
    std::printf("  tail-flush: on_ttft=%.3fs vs off_ttft=%.3fs (ckpt=%d)\n", ft_on, ft_off, (int)fck_on);
    REQUIRE(fck_on);
    REQUIRE(ft_on < ft_off - 0.30);

    /* 3. Configurable 18432 concurrent prefill quantum via SPARKLES_CONCURRENT_PREFILL_QUANTUM */
    {
        ca_env.unset();
        cq_env.set("18432");
        MockGangBackend mock(40960u, 16384u, 18432u);
        SchedulerConfig scfg{};
        scfg.solo_prefill_quantum   = 18432u;
        scfg.max_prefix_checkpoints = 0u;
        SparklesScheduler sched(&mock, scfg);

        const auto p_dec  = make_prompt(810u, 256u);
        const auto p_long = make_prompt(811u, 24000u);
        const auto ref_d  = MockGangBackend::reference_generate(p_dec, 16u);
        const auto ref_l  = MockGangBackend::reference_generate(p_long, 8u);
        std::vector<StreamTrace> tr(2);
        { RequestSpec s{}; s.prompt_tokens = p_dec; s.max_tokens = 16u; s.ignore_eos = true; tr[0].h = sched.submit(std::move(s)); }
        sched.step_once(); /* p_dec finishes prefill -> enters DECODING! */
        drain(tr, mock, 1u);
        { RequestSpec s{}; s.prompt_tokens = p_long; s.max_tokens = 8u; s.ignore_eos = true; tr[1].h = sched.submit(std::move(s)); }
        uint32_t step = 1u;
        while (sched.has_pending_work()) {
            sched.step_once();
            drain(tr, mock, ++step);
            REQUIRE(step < 5000u);
        }
        REQUIRE(tr[0].got == ref_d && tr[1].got == ref_l);
        uint32_t max_wave = 0u;
        for (uint32_t w : mock.prefill_wave_sizes) max_wave = std::max(max_wave, w);
        REQUIRE(max_wave == 18432u);
    }
    ca_env.unset();
    cq_env.unset();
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
    test_w17_budget_capped_checkpoints();
    test_w17_pre_think_tail_snapshot();
    test_w17_decode_tool_name_guard();
    test_w17_parked_kv_loan_reclamation();
    test_w17_disk_corruption_and_fallback();
    test_w18_a1_json_spec_parity();
    test_w18_b2_completion_aligned_prefill();
    std::printf("test_scheduler_gang: all scheduler gang/SRPT/W17/W18 tests passed\n");
    return 0;
}
