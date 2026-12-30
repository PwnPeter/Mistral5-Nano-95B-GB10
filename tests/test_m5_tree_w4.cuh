#pragma once
#include "m5_engine_internal.h"
#include "m5_dflash2.h"

static_assert(m5_verify_graph_layout(M5VerifyLayout::Linear6, M5NanoSpec::H) == M5VerifyLayout::Standard);
static_assert(m5_verify_graph_layout(M5VerifyLayout::Linear8, M5NanoSpec::H) == M5VerifyLayout::Standard);
static_assert(m5_verify_graph_layout(M5VerifyLayout::Tree8, M5NanoSpec::H) == M5VerifyLayout::Tree8);
static_assert(m5_verify_graph_layout(M5VerifyLayout::Linear6, 128u) == M5VerifyLayout::Linear6);

// The same synthetic checkpoint as the Q2 verifier tests, including Pixtral.
// No proposal model is needed to force every match length on both branches.
static int test_m5_tree_verifier(const std::string& dir, bool graph, bool fp8) {
    M5RuntimeOptions opts{};
    opts.max_batch = 2;
    opts.max_ctx = 768;
    opts.prefill_chunk = 64;
    opts.paged_kv = false;
    opts.kv_fp8 = fp8;
    opts.use_cuda_graph = graph;
    opts.mtp_depth = 7;
    opts.use_suffix = false;
    opts.dense_mode = M5_DENSE_BF16;
    std::unique_ptr<M5Engine, decltype(&m5_engine_free)> owner(m5_engine_create(dir.c_str(), &opts, nullptr), m5_engine_free);
    auto* e = owner.get();
    CHECK(e && m5_engine_has_mtp(e) && m5_engine_has_lm_head_q2(e) && m5_engine_has_vision(e),
          "forked verifier needs its native target, Q2, checkpoints and Pixtral");
    CHECK(e->kv_fp8 == fp8 && e->cfg.index_topk == 16 && e->num_gdp_layers && e->num_attn_layers,
          "expected FP8/BF16 KV and dense/sparse attention");
    M5SamplingParams greedy{};
    greedy.temperature = 0.f;
    struct Result {
        int32_t ids[8]{};
        uint16_t hidden[8][128]{};
        bool same(unsigned i, const Result& other, unsigned j) const {
            return ids[i] == other.ids[j] && !std::memcmp(hidden[i], other.hidden[j], sizeof(hidden[i]));
        }
    };
    // Reverse the other slot's page order. Branch restoration crosses a
    // noncontiguous physical boundary when the logical position reaches 32.
    std::vector<int32_t> pages(e->max_pages_per_seq);
    CHECK(e->kv_pool_pages >= 2 * pages.size(), "two complete page tables required");
    for (unsigned p = 0; p < pages.size(); ++p) pages[p] = int32_t(e->kv_pool_pages - 1 - p);
    CHECK(m5_engine_set_session_pages(e, 1, pages.data(), pages.size()), "permuted slot pages");
    unsigned continuations = 0;
    for (unsigned pos : {8u, 10u, 12u, 15u, 29u, 62u}) {
        const uint32_t slot = pos == 29 || pos == 15 ? 1 : 0;
        int32_t prefix[64];
        for (unsigned j = 0; j < pos; ++j) prefix[j] = int32_t(100 + (j*37 + pos) % 800);
        auto reset = [&]() {
            m5_engine_reset_session(e, slot);
            int32_t first;
            return m5_engine_prefill_chunk(e, slot, prefix, pos, true, &greedy, &first, true);
        };
        auto run = [&](const int32_t* tokens, unsigned k, Result& y, unsigned start = 0u,
                       M5VerifyLayout layout = M5VerifyLayout::Standard) {
            if (!m5_engine_forward_verify_batch_q2(e, 1, &slot, tokens, k, y.ids+start, nullptr, nullptr, layout))
                return false;
            return cudaMemcpy(y.hidden[start], e->d_final_hidden, k*sizeof(y.hidden[0]), cudaMemcpyDeviceToHost) == cudaSuccess;
        };
        int32_t rows[] = {101, 991, 375, 418, 282, 293, 247, 985};
        const int32_t main[] = {rows[0], rows[4], rows[5], rows[6], rows[7], 132};
        Result alt, primary, linear, six, tiled, tree;
        CHECK(reset() && run(rows, 4, alt), "alternate linear reference");
        CHECK(reset() && run(main, 4, primary) && run(main+4, 2, primary, 4), "primary linear reference");
        CHECK(reset() && run(rows, 4, linear) && run(rows+4, 4, linear, 4), "linear width-four reference");
        CHECK(reset() && run(rows, 6, six, 0, M5VerifyLayout::Linear6), "paired six-row graph");
        CHECK(reset() && run(rows, 8, tiled, 0, M5VerifyLayout::Linear8), "padded eight-row graph");
        CHECK(reset() && run(rows, 8, tree, 0, M5VerifyLayout::Tree8), "forked eight-row graph");
        for (unsigned r = 0; r < 8; ++r) {
            CHECK(r >= 6 || six.same(r, linear, r), "linear six-row hidden state or token differs from reference");
            CHECK(tiled.same(r, linear, r), "linear eight-row hidden state or token differs from two four-row calls");
            CHECK(tree.same(r, r < 4 ? alt : primary, r < 4 ? r : r-3),
                  "forked hidden state or token differs from independent ancestry");
        }
        // Verify all rollback checkpoints, including zero matches and full
        // main-path acceptance. The following two inputs are deliberately
        // unrelated to either sibling to expose stale cache or state.
        const int32_t probe[2] = {852, 719};
        for (bool alternate : {true, false}) {
            const m5_df::TreePath path{alternate};
            for (unsigned n = 0; n <= path.depth(); ++n) {
                Result discarded, ref, after;
                CHECK(reset() && run(rows, 8, discarded, 0, M5VerifyLayout::Tree8), "tree replay");
                CHECK(m5_mtp_commit_df_state(e, slot, pos, 8, n, true, alternate) &&
                      m5_engine_session_pos(e, slot) == pos + n + 1, "logical tree position");
                CHECK(run(probe, 2, after), "continue after rollback");
                CHECK(reset(), "reset rollback reference");
                const int32_t* seq = alternate ? rows : main;
                if (n == 0) {
                    int32_t next;
                    CHECK(m5_engine_decode_slots(e, 1, &slot, seq, &greedy, &next), "AR root");
                } else if (n == 4) {
                    CHECK(run(seq, 3, discarded) && run(seq+3, 2, discarded), "full primary branch");
                } else {
                    CHECK(run(seq, n+1, discarded), "selected branch prefix");
                }
                CHECK(run(probe, 2, ref), "linear continuation");
                CHECK(ref.same(0, after, 0) && ref.same(1, after, 1), "tree rollback changed future hidden states");
                ++continuations;
            }
        }
        if (graph) {
            CHECK(e->decode_graphs.verify_df[pos + 6 > e->cfg.index_topk][2].exec &&
                  e->decode_graphs.verify_df[pos + 8 > e->cfg.index_topk][0].exec &&
                  e->decode_graphs.verify_df[pos + 5 > e->cfg.index_topk][1].exec,
                  "all three custom-shape CUDA graphs must be captured");
        }
    }
    if (graph && fp8) {
        // Establish a real speculative MTP trace from this synthetic target.
        // Inject known candidate paths so every rejection position is exercised
        // independently of the quality of an external proposer checkpoint.
        constexpr unsigned budget = 512;
        const int32_t prompt[] = {1, 17, 42, 99, 55, 88, 123, 77};
        auto start = [&](int32_t& cur) {
            m5_engine_reset_session(e, 0);
            return m5_engine_prefill_chunk(e, 0, prompt, 8, true, &greedy, &cur, true);
        };
        int32_t token;
        CHECK(start(token), "synthetic MTP comparison prefill");
        std::vector<int32_t> reference{token};
        while (reference.size() < budget + 8) {
            int32_t out[8]{};
            uint32_t count = 0;
            uint64_t drafted = 0, accepted = 0;
            CHECK(m5_engine_spec_step_slot0_ex(e, token, 4, true, out, &count, &drafted, &accepted,
                                               &greedy, true, false) && count && count <= 4 && drafted,
                  "synthetic MTP reference step");
            reference.insert(reference.end(), out, out + count);
            token = reference.back();
        }
        CHECK(start(token) && token == reference.front(), "synthetic AR prefill");
        const uint32_t ar_slot = 0;
        for (unsigned i = 1; i < budget; ++i) {
            int32_t next;
            CHECK(m5_engine_decode_slots(e, 1, &ar_slot, &token, &greedy, &next) &&
                  next == reference[i], "512-token AR vs MTP identity");
            token = next;
        }
        std::puts("[PASS] 512 synthetic AR and MTP token IDs agree");
        // Retain the eight-row padded depth-five control alongside the six-row path.
        for (auto [depth, width] : {std::pair{1u, 2u}, {3u, 4u}, {4u, 6u}, {5u, 6u},
                                   {5u, 8u}, {7u, 8u}, {0u, 8u}}) {
            const bool tree = depth == 0;
            const auto layout = tree ? M5VerifyLayout::Tree8 :
                width == 8 ? M5VerifyLayout::Linear8 :
                width == 6 ? M5VerifyLayout::Linear6 : M5VerifyLayout::Standard;
            unsigned n = 0, rounds = 0, lengths = 0;
            CHECK(start(token) && token == reference.front(), "synthetic candidate prefill");
            const uint32_t slot = 0;
            while (n < budget) {
                const bool alt = tree && (rounds & 1);
                const m5_df::TreePath desired{alt};
                const unsigned k = tree ? desired.depth() : depth;
                const unsigned keep = (tree ? rounds / 2 : rounds) % (k + 1);
                int32_t seq[8] = {token}, verified[8]{};
                // No token equals the reference by construction until selected.
                for (unsigned r = 1; r < width; ++r)
                    seq[r] = (reference[n+1] + int(r)) % int(e->cfg.vocab_size);
                for (unsigned j = 1; j <= k; ++j) {
                    const unsigned r = tree ? desired.physical(j) : j;
                    seq[r] = (reference[n+j] + int(j > keep)) % int(e->cfg.vocab_size);
                }
                CHECK(m5_engine_forward_verify_batch_q2(e, 1, &slot, seq, width, verified, nullptr, nullptr, layout),
                      "synthetic greedy target verification");
                m5_df::TreePath chosen{};
                if (tree) {
                    chosen = m5_df::TreePath::select(seq, verified);
                    CHECK(!keep || chosen.alternate == alt, "incorrect tree branch");
                }
                const unsigned logical = tree ? chosen.depth() : k;
                unsigned matched = 0;
                while (matched < logical && verified[matched] == seq[matched+1]) ++matched;
                CHECK(matched == keep, "synthetic proposal matched an unexpected prefix");
                for (unsigned j = 0; j <= matched; ++j)
                    CHECK(verified[j] == reference[n+j+1], "synthetic 512-token verifier identity");
                CHECK(m5_mtp_commit_df_state(e, 0, 8+n, width, matched, tree, chosen.alternate),
                      "synthetic verifier state commit");
                token = verified[matched];
                n += matched + 1;
                lengths |= 1u << matched;
                ++rounds;
            }
            CHECK(lengths == (1u << ((tree ? 4u : depth) + 1)) - 1, "all rejection lengths required");
            std::printf("[PASS] Synthetic MTP, 512 consecutive verified IDs, %s=%u, forced proposal prefixes\n",
                        tree ? "tree rows" : "depth", tree ? 8u : depth);
        }
    }
    std::printf("[PASS] DF8 linear and forked target hidden states, %u continuations, graph=%d kv_fp8=%d\n",
                continuations, int(graph), int(fp8));
    return 0;
}
