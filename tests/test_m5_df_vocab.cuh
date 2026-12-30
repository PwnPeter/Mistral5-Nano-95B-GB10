#pragma once

// Exercise the real 262144 x 3072 head layouts. A one-hot probe in each
// hidden row selects one known vocabulary row. Each probe must survive
// projection, three stable radix passes, native rescore and path selection.
#include "m5_df_kernels.cuh"
#include "m5_df_linear.cuh"

static int test_m5_df_vocab() {
    using namespace m5_df;
    using namespace m5_df::detail;
    constexpr int32_t tokens[] = {72549, 150469, 214875, 262143, 65535, 65536, 0};
    constexpr unsigned N = sizeof(tokens) / sizeof(*tokens);
    constexpr unsigned T = MaxDepth;
    std::unique_ptr<M5Engine, decltype(&m5_engine_free)> owner(new M5Engine{}, m5_engine_free);
    auto* eng = owner.get();
    eng->opts.use_lm_head_q2 = true;
    eng->opts.dflash2_dir = "synthetic";
    eng->opts.max_batch = 1;
    eng->max_work_tokens = Block;
    eng->cfg.hidden_size = H;
    eng->cfg.vocab_size = V;
    CHECK(cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking) == cudaSuccess, "vocabulary stream");
    const auto st = eng->stream;
    auto* bytes = eng->alloc_gpu<uint8_t>(size_t(V) * H);
    auto* scales = eng->alloc_gpu<uint8_t>(size_t(V) * H / 32);
    auto* hidden = eng->alloc_gpu<bf>(T * H);
    CHECK(bytes && scales && hidden, "full-vocabulary test buffers");
    CHECK(cudaMemsetAsync(bytes, 0, size_t(V) * H, st) == cudaSuccess &&
          cudaMemsetAsync(scales, 127, size_t(V) * H / 32, st) == cudaSuccess, "synthetic MXFP8 head");
    std::vector<bf> x(T * H, bf(0));
    for (unsigned i = 0; i < T; ++i) {
        const unsigned col = (137 + 419 * (i % N)) % H;
        x[i * H + col] = bf(1);
        CHECK(cudaMemsetAsync(bytes + size_t(tokens[i % N]) * H + col, 0x4c, 1, st) == cudaSuccess,
              "place nonzero E4M3 coefficient");
    }
    CHECK(cudaMemcpyAsync(hidden, x.data(), sizeof(bf) * x.size(), cudaMemcpyHostToDevice, st) == cudaSuccess,
          "probe input");
    auto& head = eng->lm_head;
    head.data = bytes; head.scale = scales; head.format = M5_WEIGHT_MXFP8; head.rows = V; head.cols = H;
    CHECK(m5_engine_init_lm_head_q2(eng) && m5_engine_has_lm_head_q2(eng), "resident Q2 table");
    PackedLinear packed;
    CHECK(packed.pack_head(eng, V), "full NVFP4 pack");
    auto* logits = eng->alloc_gpu<float>(size_t(T) * V);
    auto* scores = eng->alloc_gpu<float>(T * FirstPass);
    auto* ids = eng->alloc_gpu<int32_t>(T * FirstPass);
    auto* tmp = eng->alloc_gpu<float>(T * SecondPass);
    auto* tmp_ids = eng->alloc_gpu<int32_t>(T * SecondPass);
    auto* codebook = eng->alloc_gpu<bf>(size_t(V) * Rank);
    auto* proj = eng->alloc_gpu<bf>(T * Rank);
    auto* params = eng->alloc_gpu<DraftParams>(1);
    auto* seq = eng->alloc_gpu<int32_t>(Block);
    auto* prob = eng->alloc_gpu<float>(size_t(N) * V);
    auto* maxima = eng->alloc_gpu<int32_t>(N);
    auto* inv_z = eng->alloc_gpu<float>(N);
    CHECK(logits && scores && ids && tmp && tmp_ids && codebook && proj && params && seq &&
          prob && maxima && inv_z, "full head and selector buffers");
    CHECK(cudaMemsetAsync(codebook, 0, size_t(V) * Rank * sizeof(bf), st) == cudaSuccess &&
          cudaMemsetAsync(proj, 0, T * Rank * sizeof(bf), st) == cudaSuccess &&
          cudaStreamSynchronize(st) == cudaSuccess, "zero pair contribution");
    // Cross both draft boundaries at nonzero row offsets. A stale full-V
    // stride can silently pick a candidate from another prediction.
    for (unsigned width : {65536u, 131072u}) for (bool filtered : {false, true}) {
        auto* projected = m5_engine_draft_q2_logits(eng, hidden, T, st, width);
        CHECK(projected, "prefix Q2 logits");
        top32(projected, T, scores, ids, tmp, tmp_ids, st, filtered, width);
        int32_t top[T * Top]{};
        CHECK(cudaMemcpyAsync(top, ids, sizeof(top), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
              cudaStreamSynchronize(st) == cudaSuccess, "read prefix candidates");
        for (unsigned i = 0; i < T; ++i) {
            for (unsigned j = 0; j < Top; ++j)
                CHECK((unsigned)top[i * Top + j] < width, "proposal outside prefix");
            if ((unsigned)tokens[i % N] < width)
                CHECK(top[i * Top] == tokens[i % N], "in-prefix winner");
        }
    }
    CHECK(!m5_engine_draft_q2_logits(eng, hidden, T, st, 65535u), "reject partial tile");
    // Thousands of tied scores test the secondary ID order and all seven
    // panel widths. Use the actual 48-SM launch geometry on any test GPU.
    constexpr unsigned producers = 96;
    const uint32_t* codes = nullptr;
    const void *meta = nullptr, *panel = nullptr;
    const float* scale = nullptr;
    unsigned vocab = 0;
    CHECK(m5_engine_draft_q2_prep_x(eng, hidden, N, st, &codes, &meta, &panel, &scale, &vocab) &&
          vocab == V, "full Q2 panel");
    auto* all = m5_engine_draft_q2_logits(eng, hidden, N, st);
    CHECK(all, "full Q2 reference screen");
    top32(all, N, scores, ids, tmp, tmp_ids, st);
    std::array<int32_t, N * Top> expected_ids, actual_ids;
    std::array<float, N * Top> expected_scores, actual_scores;
    CHECK(cudaMemcpyAsync(expected_ids.data(), ids, sizeof(expected_ids), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
          cudaMemcpyAsync(expected_scores.data(), scores, sizeof(expected_scores), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
          cudaStreamSynchronize(st) == cudaSuccess, "read two-pass Q2 reference");
    for (unsigned n = 1; n <= N; ++n) {
        CHECK(launch_fused_q2_top32(codes, meta, panel, scale, n, V, scores, ids, st, producers),
              "fused full-vocabulary selection");
        CHECK(cudaMemcpyAsync(actual_ids.data(), ids, n * Top * sizeof(int32_t), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
              cudaMemcpyAsync(actual_scores.data(), scores, n * Top * sizeof(float), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
              cudaStreamSynchronize(st) == cudaSuccess, "read fused Q2 selection");
        CHECK(std::memcmp(expected_ids.data(), actual_ids.data(), n * Top * sizeof(int32_t)) == 0 &&
              std::memcmp(expected_scores.data(), actual_scores.data(), n * Top * sizeof(float)) == 0,
              "96-list fused Q2 scores, IDs and ties");
    }
    std::puts("[PASS] 262144-row Q2 fused selection matches two-pass scores and IDs for widths 1..7");
    for (bool q2 : {true, false}) {
        for (unsigned n : {4u, N, T}) {
            DraftParams p{};
            p.kd = n; p.anchor = tokens[3]; p.seq = seq;
            if (n == N) {
                p.q = prob; p.argmax = maxima; p.inv_z = inv_z; p.temperature = .5f;
                std::fill_n(p.u, n, .5f);
                CHECK(cudaMemsetAsync(prob, 0, size_t(n) * V * sizeof(float), st) == cudaSuccess, "clear proposal");
            }
            CHECK(cudaMemcpyAsync(params, &p, sizeof(p), cudaMemcpyHostToDevice, st) == cudaSuccess &&
                  cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "head graph start");
            float* projected = logits;
            if (q2) projected = m5_engine_draft_q2_logits(eng, hidden, n, st);
            else packed.logits(hidden, logits, n, st);
            CHECK(projected, "full logits");
            top32(projected, n, scores, ids, tmp, tmp_ids, st);
            refine<true><<<dim3(Top/8, n),256,0,st>>>(hidden, bytes, scales, ids, scores);
            select_path<<<1,Rank,0,st>>>(ids, scores, proj, codebook, codebook, params);
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess &&
                  cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess &&
                  cudaGraphLaunch(exec, st) == cudaSuccess &&
                  cudaStreamSynchronize(st) == cudaSuccess, "head graph replay");
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            int32_t result[Block]{}, top[T * Top]{};
            float rescored[T * Top]{};
            CHECK(cudaMemcpy(result, seq, sizeof(result), cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(top, ids, n * Top * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(rescored, scores, n * Top * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
                  "read back selection");
            CHECK(result[0] == p.anchor, "high-ID anchor");
            for (unsigned i = 0; i < n; ++i) {
                const auto expected = tokens[i % N];
                CHECK(top[i * Top] == expected && rescored[i * Top] == 6.f, "high-ID top-32 native rescore");
                CHECK(result[i + 1] == expected, "full-vocabulary proposal");
                if (p.q) {
                    float mass = 0;
                    CHECK(cudaMemcpy(&mass, prob + size_t(i) * V + expected, sizeof(mass),
                                     cudaMemcpyDeviceToHost) == cudaSuccess && mass > .999f && mass < 1.f,
                          "sampled proposal has mass at the actual high ID");
                }
            }
        }
    }
    CHECK(m5_engine_q2_calls(eng) == 0 && m5_engine_q2_fallbacks(eng) == 0,
          "proposal screening is separate from target counters");
    std::puts("[PASS] 262144-row Q2 and NVFP4 graphs, top-32 and selector include 72549, 150469, 214875, 262143");
    return 0;
}

// A histogram that saturates at max-7.75 cannot distinguish the runner-up
// from hundreds of zeros. The final row must still enter native rescoring.
static int test_m5_mtp_q2_cutoff() {
    using bf = __nv_bfloat16;
    constexpr uint32_t H = 256, V = m5_df::V, B = 8, parts = 576;
    std::unique_ptr<M5Engine, decltype(&m5_engine_free)> owner(new M5Engine{}, m5_engine_free);
    auto* e = owner.get();
    CHECK(cudaStreamCreateWithFlags(&e->stream, cudaStreamNonBlocking) == cudaSuccess, "MTP cutoff stream");
    auto st = e->stream;
    auto* codes = e->alloc_gpu<uint32_t>(V * H / 16);
    auto* meta = e->alloc_gpu<__half2>(V * H / 32);
    auto* weights = e->alloc_gpu<bf>(V * H);
    auto* input = e->alloc_gpu<bf>(B * H);
    auto* values = e->alloc_gpu<float>(B * parts);
    auto* ids = e->alloc_gpu<int32_t>(B * parts);
    auto* out = e->alloc_gpu<int32_t>(B);
    CHECK(codes && meta && weights && input && values && ids && out, "MTP cutoff buffers");
    const __half2 high = __floats2half2_rn(0.f, 16.f), runner = __floats2half2_rn(0.f, 7.f);
    const bf one(1.f);
    std::vector<bf> x(B * H, bf(0.f));
    for (unsigned i = 0; i < B; ++i) x[i * H] = one;
    constexpr size_t last = (V / 16 - 1) * (H / 2) + 7 * 16 + 2;
    CHECK(cudaMemsetAsync(codes, 0, V * H / 4, st) == cudaSuccess &&
          cudaMemsetAsync(meta, 0, V * H / 8, st) == cudaSuccess &&
          cudaMemsetAsync(weights, 0, V * H * sizeof(bf), st) == cudaSuccess &&
          cudaMemcpyAsync(meta, &high, sizeof(high), cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(meta + last, &runner, sizeof(runner), cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(weights + (V - 1) * H, &one, sizeof(one), cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(input, x.data(), B * H * sizeof(bf), cudaMemcpyHostToDevice, st) == cudaSuccess,
          "MTP cutoff probe");
    auto& w = e->lm_head;
    w.format = M5_WEIGHT_BF16; w.data = weights; w.rows = V; w.cols = H;
    for (unsigned b : {1u, 4u, 8u}) {
        for (int repeat = 0; repeat < 5; ++repeat) {
            int32_t result[B]{};
            m5_mtp_launch_q2_draft_argmax(input, codes, meta, V, H, values, ids, parts, out, b,
                                          repeat ? &w : nullptr, st);
            CHECK(cudaMemcpyAsync(result, out, b * sizeof(int32_t), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                  cudaStreamSynchronize(st) == cudaSuccess, "MTP cutoff readback");
            for (unsigned i = 0; i < b; ++i)
                CHECK(result[i] == (repeat ? int32_t(V - 1) : 0), "MTP full-vocabulary cutoff rescore");
        }
    }
    std::puts("[PASS] Stable Q2 shortlist retains row 262143 through a saturated cutoff at B=1/4/8");
    return 0;
}

// Exercise the actual GPU acceptance and residual kernels with all nonzero
// probabilities beyond 65535. A rejected token and a shared high-ID token
// must both disappear from max(0, p-q). Check EOS history independently.
static int test_m5_df_rejection() {
    using m5_df::V;
    constexpr int first = 150469, second = 214875, shared = 72549, bonus = V - 1;
    constexpr unsigned K = 3, blocks = 32;
    m5_df_test::Buffers mem;
    auto* seq = mem.make<int32_t>(K);
    auto* p = mem.make<float>(K * V);
    auto* q = mem.make<float>((K - 1) * V);
    auto* max = mem.make<float>(K * blocks);
    auto* indices = mem.make<int32_t>(K * blocks);
    auto* sum = mem.make<float>(K * blocks);
    auto* qinv = mem.make<float>(K - 1);
    auto* qarg = mem.make<int32_t>(K - 1);
    auto* sp = mem.make<M5SamplingParams>(1);
    auto* pinv = mem.make<float>(K);
    auto* parg = mem.make<int32_t>(K);
    auto* residual = mem.make<float>(V);
    auto* residual_sum = mem.make<float>(blocks);
    auto* result = mem.make<int32_t>(K + 1);
    auto* seen = mem.make<uint32_t>(V / 32);
    CHECK(seq && p && q && max && indices && sum && qinv && qarg && sp && pinv && parg &&
          residual && residual_sum && result && seen, "full-support rejection buffers");
    seq[1] = first; seq[2] = second;
    qinv[0] = qinv[1] = 1.f;
    qarg[0] = first; qarg[1] = second;
    q[first] = 1.f;
    sp->seed = 2026;
    auto marked = [&](int id) { return (seen[id / 32] >> (id % 32)) & 1u; };
    for (int stop : {-1, first}) {
        for (bool reject : {true, false}) {
            std::fill_n(seen, V / 32, 0u);
            std::fill_n(p, K * V, 0.f);
            std::fill_n(sum, K * blocks, 0.f);
            std::fill_n(max, K * blocks, -FLT_MAX);
            auto add = [&](unsigned row, int id, float weight) {
                unsigned b = row * blocks + unsigned(id) / (V / blocks);
                p[row * V + id] = weight;
                max[b] = sum[b] = weight;
                indices[b] = id;
            };
            add(0, first, 1.f);
            add(2, bonus, 1.f);
            if (reject) { add(1, shared, .5f); add(1, bonus, .5f); }
            else add(1, second, 1.f);
            q[V + second] = reject ? .5f : 1.f;
            q[V + shared] = reject ? .5f : 0.f;
            m5_mtp_launch_leviathan_b1_test(K - 1, V, V, seq, p, q, max, indices, sum, qinv, qarg,
                                             sp, nullptr, pinv, parg, residual, residual_sum, result,
                                             nullptr, seen, stop);
            CHECK(cudaDeviceSynchronize() == cudaSuccess, "GPU rejection");
            CHECK(result[0] == (reject ? 1 : 2) && result[1] == first && result[result[0] + 1] == bonus,
                  "accepted prefix and corrected or bonus token");
            if (reject)
                CHECK(residual[second] == 0.f && residual[shared] == 0.f && residual[bonus] == .5f,
                      "full-vocabulary positive residual");
            CHECK(marked(first) && !marked(shared) && marked(second) == (!reject && stop < 0) &&
                  marked(bonus) == (stop < 0), "presence history stops at honored EOS");
        }
    }
    std::puts("[PASS] Full-support GPU acceptance, residual correction, bonus and EOS history");
    return 0;
}
