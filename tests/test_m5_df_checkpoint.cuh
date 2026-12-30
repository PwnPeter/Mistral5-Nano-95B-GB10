#pragma once

#include "m5_df_linear.cuh"
#include <cstdlib>

// Optional component test for machines that cannot hold the full target.
// Load the published embedding, projection, readout parameters and the whole
// drafter. Synthetic residuals exercise the cache, never target acceptance.
static int run_dflash2_proposer(const char* target, const char* draft, M5DenseQuantMode mode,
                                bool graph, std::vector<int32_t>& trace,
                                std::vector<uint16_t>& hidden, m5_df::BodyConfig body) {
    using namespace m5_df;
    using namespace sparkles::m5;
    constexpr unsigned chunk = 2048;
    constexpr unsigned end = 100000;
    std::unique_ptr<M5Engine, decltype(&m5_engine_free)> owner(new M5Engine{}, m5_engine_free);
    auto* eng = owner.get();
    eng->model_dir = target;
    eng->opts.dflash2_dir = draft;
    eng->opts.dflash2_profile = true;
    eng->opts.use_cuda_graph = graph;
    eng->opts.dense_mode = mode;
    const char* head = std::getenv("SPARKLES_M5_DF2_HEAD");
    eng->opts.use_lm_head_q2 = !head || std::strcmp(head, "nvfp4") != 0;
    eng->opts.dflash2_tree = eng->opts.use_lm_head_q2;
    eng->opts.max_batch = 2;
    eng->opts.max_ctx = end + 32;
    eng->max_work_tokens = chunk;
    std::string err;
    M5SafetensorsReader reader;
    CHECK(m5_load_config_json(target, eng->cfg, err) && reader.open(target, err), err.c_str());
    std::array<unsigned, L> taps{};
    CHECK(readout_layers(eng->cfg, taps), "expected Nano readouts");
    CHECK(cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking) == cudaSuccess, "component stream");
    const auto st = eng->stream;
    CHECK(load_checkpoint_pixtral(eng, target, !graph) == 0, "checkpoint Pixtral");
    CHECK(eng->upload_bf16(reader, reader.find_lm("embed_tokens.weight"), eng->embed_tokens) &&
          eng->upload_bf16(reader, reader.find_lm("norm.weight"), eng->final_norm_w) &&
          eng->upload_f32(reader, reader.find_lm("residual_readout.logit"), eng->residual_readout_logit) &&
          eng->load_linear(reader, "lm_head", V, H, false, eng->lm_head), "load native readout and head");
    CHECK(eng->lm_head.format == (mode == M5_DENSE_FP8 ? M5_WEIGHT_MXFP8 : M5_WEIGHT_BF16),
          "native head precision");
    eng->layers.resize(eng->cfg.num_hidden_layers);
    for (unsigned i = 0; i + 1 < L; ++i) {
        const auto l = taps[i];
        const auto id = eng->cfg.layer_ckpt_ids.empty() ? l : eng->cfg.layer_ckpt_ids.at(l);
        const auto key = "layers." + std::to_string(id) + ".attention_connection.reader.read_logit";
        CHECK(eng->upload_f32(reader, reader.find_lm(key), eng->layers[l].read_logit), key.c_str());
    }
    eng->d_x_norm = eng->alloc_gpu<__nv_bfloat16>(size_t(chunk) * H);
    eng->d_final_hidden = eng->alloc_gpu<__nv_bfloat16>(size_t(chunk) * H);
    const size_t stream_n = size_t(chunk) * 3 * H;
    const bool fp32 = eng->cfg.residual_in_fp32;
    eng->d_streams = eng->alloc_gpu<uint8_t>(stream_n * (fp32 ? 4 : 2));
    auto* seq = eng->alloc_gpu<int32_t>(Block);
    CHECK(eng->d_x_norm && eng->d_final_hidden && eng->d_streams && seq, "synthetic inputs");
    std::vector<__nv_bfloat16> data(stream_n);
    for (size_t j = 0; j < stream_n; ++j) data[j] = float(int((j * 65537u + 12345u) % 691u) - 345) / 256.f;
    if (fp32) {
        const std::vector<float> f(data.begin(), data.end());
        CHECK(cudaMemcpy(eng->d_streams, f.data(), stream_n * 4, cudaMemcpyHostToDevice) == cudaSuccess,
              "FP32 residuals");
    } else {
        CHECK(cudaMemcpy(eng->d_streams, data.data(), stream_n * 2, cudaMemcpyHostToDevice) == cudaSuccess,
              "BF16 residuals");
    }
    CHECK(cudaMemcpy(eng->d_x_norm, data.data(), chunk * H * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(eng->d_final_hidden, data.data() + chunk * H, chunk * H * 2, cudaMemcpyHostToDevice) == cudaSuccess,
          "normalized rows");
    CHECK(m5_engine_init_lm_head_q2(eng) && m5_engine_has_lm_head_q2(eng) == eng->opts.use_lm_head_q2,
          "checkpoint screen selection");
    CHECK(load_proposer(eng, err, body), err.c_str());
    for (unsigned i = 0; i + 1 < L; ++i) m5_df_capture(eng, taps[i], chunk, st);
    auto propose = [&](unsigned slot, unsigned pos, unsigned k, int32_t* out, bool record = true, bool tree = false) {
        if (!m5_df_draft(eng, slot, pos, 214875, k, seq, 0.f, nullptr, nullptr, nullptr, nullptr, tree)) return false;
        if (record) {
            // Compare every prediction row that entered the head. Token IDs
            // alone would miss differences that did not cross a top-1 margin.
            const size_t count = (k > 7 ? MaxDepth : 7u) * H;
            const size_t offset = hidden.size();
            hidden.resize(offset + count);
            if (cudaMemcpyAsync(hidden.data() + offset, proposal_rows(eng), count * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, st) != cudaSuccess) return false;
        }
        if (cudaMemcpyAsync(out, seq, Block * sizeof(*seq), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess || out[0] != 214875) return false;
        for (unsigned i = 1; i < Block; ++i)
            if (unsigned(out[i]) >= V || (i > k && out[i] != int32_t(Mask))) return false;
        m5_df_observe(eng, slot, tree ? 4u : k, 0, tree, false); // No target, only account for timing.
        if (record) trace.insert(trace.end(), out + 1, out + 1 + k);
        return true;
    };
    CHECK(!m5_df_depth(eng, 0, 0) && !m5_df_commit(eng, 0, end, 0, 33), "empty and out-of-range history");
    CHECK(m5_df_commit(eng, 1, 0, 9, 17), "nonzero work-row offset in slot 1");
    int32_t a[Block]{}, b[Block]{};
    CHECK(propose(1, 17, 7, a), "second-slot proposal");
    unsigned pos = 0;
    for (unsigned limit : {257u, 4609u, end}) {
        while (pos < limit) {
            unsigned n = std::min(limit - pos, chunk);
            CHECK(m5_df_commit(eng, 0, pos, 0, n), "commit contiguous context");
            pos += n;
        }
        CHECK(m5_df_depth(eng, 0, pos) && !m5_df_depth(eng, 0, pos + 1), "position boundary");
        int32_t ref[Block]{};
        CHECK(propose(0, pos, 7, ref), "seven-row graph");
        CHECK(propose(0, pos, 7, b, true, true) && b[1] != b[4] && std::equal(b+4, b+8, ref+1),
              "tree must branch and retain the four primary predictions");
        for (unsigned k : {1u, 3u, 4u, 5u, 6u, 7u}) {
            CHECK(propose(0, pos, k, b) && std::equal(b, b + k + 1, ref), "stable prefix across depths");
        }
        CHECK(propose(0, pos, 15, ref) && propose(0, pos, 15, b) && std::equal(b, b + Block, ref),
              "repeat full width");
    }
    CHECK(propose(1, 17, 7, b) && std::equal(a, a + Block, b), "slot isolation after ring wraps");
    m5_df_reset(eng, 0);
    CHECK(!m5_df_depth(eng, 0, end) && m5_df_depth(eng, 1, 17), "slot reset");
    const auto s = m5_engine_dflash2_stats(eng);
    CHECK(s.cycles == 32 && s.tree_cycles == 3 && s.timed_proposals == s.cycles && s.proposal_gpu_ns > 0 &&
          s.graph_replays == (graph ? s.cycles : 0u), "proposal accounting");
    const size_t mapped = m5_df_mapped(eng);
    CHECK(mapped >= size_t(end + 4 * Window) * KvRowBytes &&
          mapped <= size_t(end + 8 * Window) * KvRowBytes + (16u << 20), "bounded FP8 KV mapping");
    std::printf("[PASS] DFlash-2 component, synthetic readouts, rows=%u replay=%llu mapped=%zu\n",
                end, (unsigned long long)s.graph_replays, mapped);
    // Replay the same root through the independent pre-scored seed path.
    // The rank-256 DF2 selector must produce identical conditional descendants.
    if (m5_df_joint_head(eng)) {
        auto* token = eng->alloc_gpu<int32_t>(1);
        CHECK(token, "seed replay buffer");
        for (unsigned k : {3u, 5u, 7u}) for (bool tree : {false, true}) {
            if (tree && k != 7) continue;
            const auto draft_mode = tree ? M5_DMTP_TREE : M5_DMTP_SEED;
            CHECK(m5_df_draft_dmtp(eng, 1, 17, 214875, k, seq, 0.f, nullptr, nullptr, nullptr, nullptr,
                                   tree, nullptr, draft_mode, eng->d_final_hidden) &&
                  cudaMemcpyAsync(a, seq, sizeof(a), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                  cudaStreamSynchronize(st) == cudaSuccess, "joint draft");
            const int32_t seed = a[tree ? 4 : 1];
            CHECK(unsigned(seed) < V && cudaMemcpyAsync(token, &seed, sizeof(seed), cudaMemcpyHostToDevice, st) == cudaSuccess &&
                  m5_df_draft_dmtp(eng, 1, 17, 214875, k, seq, 0.f, nullptr, nullptr, nullptr, nullptr,
                                   tree, token, draft_mode) &&
                  cudaMemcpyAsync(b, seq, sizeof(b), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                  cudaStreamSynchronize(st) == cudaSuccess && std::equal(a, a+Block, b),
                  "joint and pre-scored proposal paths differ");
        }
        CHECK(m5_engine_dflash2_stats(eng).graph_replays == s.graph_replays + (graph ? 8u : 0u),
              "joint and separate graph coverage");
    }
    // Keep the 32-cycle accounting gate above independent of profiling.
    // Rebuild each history from the reset slot, then replay fixed inputs.
    // The engine events fence only the proposal, excluding history commits,
    // host readback, graph capture and validation.
    const char* repeat_arg = std::getenv("SPARKLES_M5_DF2_BENCH_REPS");
    if (graph && repeat_arg && *repeat_arg) {
        char* tail = nullptr;
        const auto reps = std::strtoul(repeat_arg, &tail, 10);
        CHECK(!*tail && reps <= 100000u, "expected SPARKLES_M5_DF2_BENCH_REPS=0..100000");
        pos = 0;
        for (unsigned limit : {257u, 4609u, end}) {
            if (!reps) break;
            while (pos < limit) {
                const unsigned n = std::min(limit - pos, chunk);
                CHECK(m5_df_commit(eng, 0, pos, 0, n), "timing context commit");
                pos += n;
            }
            for (unsigned variant : {3u, 7u, 15u, 0u}) {
                const bool tree = variant == 0;
                const unsigned k = tree ? 7u : variant;
                int32_t ref[Block]{};
                CHECK(propose(0, pos, k, ref, false, tree), "timing reference");
                for (unsigned warm = 0; warm < 4; ++warm)
                    CHECK(propose(0, pos, k, b, false, tree) && std::equal(b, b + Block, ref), "proposal warm-up");
                std::vector<uint64_t> ns;
                ns.reserve(reps);
                auto prev = m5_engine_dflash2_stats(eng);
                const uint64_t start = prev.proposal_gpu_ns;
                for (unsigned i = 0; i < reps; ++i) {
                    CHECK(propose(0, pos, k, b, false, tree) && std::equal(b, b + Block, ref), "timed proposal");
                    const auto now = m5_engine_dflash2_stats(eng);
                    CHECK(now.graph_replays == prev.graph_replays + 1 &&
                          now.timed_proposals == prev.timed_proposals + 1 &&
                          now.proposal_gpu_ns > prev.proposal_gpu_ns, "missing proposal event interval");
                    ns.push_back(now.proposal_gpu_ns - prev.proposal_gpu_ns);
                    prev = now;
                }
                std::sort(ns.begin(), ns.end());
                const double median = (ns[(reps - 1) / 2] + ns[reps / 2]) * 0.5e-6;
                const double p95 = ns[(95 * reps - 1) / 100] * 1.e-6;
                const double mean = (prev.proposal_gpu_ns - start) * 1.e-6 / reps;
                std::printf("[DF2 graph] synthetic readouts head=%s tap=%s body=%u gate=%u context=%u "
                            "depth=%u tree=%u n=%lu median_ms=%.5f p95_ms=%.5f mean_ms=%.5f\n",
                            s.head, s.tap, unsigned(body.fused), unsigned(body.gate), pos,
                            k, unsigned(tree), reps, median, p95, mean);
            }
        }
    }
    // Compare the actual winning-branch commit with a separately gathered
    // contiguous input. A stale sibling in any tap can change the next block.
    m5_df_reset(eng, 0);
    m5_df_reset(eng, 1);
    CHECK(m5_df_commit(eng, 0, 0, 3, 5, true), "commit root and all four primary predictions");
    auto gather = [&](void* base, size_t stride) {
        auto* data = static_cast<uint8_t*>(base);
        for (unsigned row = 1; row <= 4; ++row)
            if (cudaMemcpyAsync(data + row * stride, data + (row + 3) * stride,
                                stride, cudaMemcpyDeviceToDevice, st) != cudaSuccess) return false;
        return true;
    };
    CHECK(gather(eng->d_streams, 3 * H * (fp32 ? 4 : 2)) && gather(eng->d_x_norm, 2 * H) &&
          gather(eng->d_final_hidden, 2 * H), "gather physical rows 0,4,5,6,7 independently");
    for (unsigned i = 0; i + 1 < L; ++i) m5_df_capture(eng, taps[i], 5, st);
    CHECK(m5_df_commit(eng, 1, 0, 0, 5), "commit contiguous reference");
    std::vector<uint16_t> first(7 * H), second(7 * H);
    CHECK(propose(0, 5, 7, a, false) &&
          cudaMemcpy(first.data(), proposal_rows(eng), 2 * first.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
          propose(1, 5, 7, b, false) &&
          cudaMemcpy(second.data(), proposal_rows(eng), 2 * second.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
          first == second && std::equal(a, a + Block, b), "primary readouts changed the next proposal");
    std::puts("[PASS] Primary branch commit and independently gathered readouts agree");
    return 0;
}

static int test_dflash2_checkpoint(const char* target, const char* draft, M5DenseQuantMode mode) {
    std::vector<int32_t> eager, captured;
    const auto body = m5_df::body_config();
    std::vector<uint16_t> reference, actual;
    CHECK(run_dflash2_proposer(target, draft, mode, false, eager, reference, body) == 0,
          "eager checkpoint proposer");
    CHECK(run_dflash2_proposer(target, draft, mode, true, captured, actual, body) == 0,
          "captured checkpoint proposer");
    CHECK(reference == actual, "eager and graph normalized BF16 predictions differ");
    CHECK(eager == captured, "checkpoint eager and graph outputs differ");
    std::puts("[PASS] DFlash-2 eager and all nine graphs agree on synthetic contexts");
    const char* compare = std::getenv("SPARKLES_M5_DF2_COMPARE_BODY");
    if (compare && std::strcmp(compare, "1") == 0) {
        const m5_df::BodyConfig variants[] = {{false, false}, {true, false}, {true, true}};
        for (auto v : variants) {
            if (v.fused == body.fused && v.gate == body.gate) continue;
            actual.clear();
            captured.clear();
            CHECK(run_dflash2_proposer(target, draft, mode, true, captured, actual, v) == 0,
                  "alternate proposal body");
            CHECK(captured == eager, "proposal body changed draft tokens");
            CHECK(actual == reference, "proposal body changed normalized BF16 predictions");
        }
        std::printf("[PASS] DFlash-2 reference, fused body, fused gate agree on %zu BF16 values and %zu tokens\n",
                    reference.size(), eager.size());
    }
    return 0;
}
