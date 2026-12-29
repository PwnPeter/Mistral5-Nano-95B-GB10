#pragma once

// Include after sparse_fc2_test_helper in test_m5_parity.cu.
static int test_m5_routed_w4() {
    using namespace sparkles::m5;
    using namespace sparse_fc2_test_helper;
    constexpr unsigned D = 768, I = 4096, E = 9, T = 24;
    constexpr size_t elements = size_t(E) * D * I;
    // Counts at T=10 are 4,3,2,1. The first expert also crosses all four
    // reuse cases when replaying the shorter prefixes.
    // Repeat the occupancy pattern at T=24 to exercise D256 persistent tiles.
    constexpr int32_t ids[T] = {0,0,0,0, 1,1,1, 2,2, 3, 4,4,4,4, 5,5,5, 6,6, 7, 8,8,8,8};
    constexpr unsigned cols[10] = {0,9,258,767,63,256,257,392,601,753};
    constexpr unsigned lengths[] = {0,1,2,3,4,5,7,8,10,16,24,31,32};
    constexpr float fp4[16] = {0,.5,1,1.5,2,3,4,6, -0.f,-.5,-1,-1.5,-2,-3,-4,-6};
    std::vector<uint8_t> up(elements/2, 0), down(elements/2), scales(elements/32);
    std::vector<uint16_t> x(T*D, 0), expected(T*D), got(T*D);
    std::vector<float> route(T, .5f);
    uint64_t seed = 0x5618ca77db76bcadULL;
    for (auto& v : down) v = uint8_t(xorshift64(seed));
    for (auto& v : scales) v = uint8_t(126 + (xorshift64(seed) & 1));

    // One-hot activations establish known post-ReLU² neuron masks without
    // reading device intermediates. Each weight is a multiple of 1/2.
    // Including scales and route weight, all down sums are multiples of
    // 1/32 and bounded by 4096*108, so every FP32 partial is exact.
    for (unsigned t = 0; t < T; ++t) {
        const unsigned e = unsigned(ids[t]);
        x[t*D + cols[t % 10]] = f32_to_bf16_bits(1.f);
        std::vector<float> sum(D, 0.f);
        for (unsigned h = 0; h < I; ++h) {
            const unsigned h32 = h >> 5;
            const unsigned n = lengths[h32 % (sizeof(lengths) / sizeof(*lengths))];
            const bool live = ((h + t * 7) & 31) < n;
            const unsigned code = live ? 1 + ((t + h) % 7) : 8 + ((t + h) % 8);
            up[(size_t(e)*I + h) * (D/2) + (cols[t % 10] >> 1)] |= uint8_t(code << (4 * (cols[t % 10] & 1)));
            if (!live) continue;
            const float act = fp4[code] * fp4[code] * route[t];
            for (unsigned d = 0; d < D; ++d) {
                const uint8_t pair = down[(size_t(e)*I + h) * (D/2) + (d >> 1)];
                const float w = fp4[(pair >> (4 * (d & 1))) & 15];
                const float scale = scales[(e*(I/32) + h32)*D + d] == 126 ? .5f : 1.f;
                sum[d] += act * w * scale;
            }
        }
        for (unsigned d = 0; d < D; ++d) expected[t*D+d] = f32_to_bf16_bits(sum[d]);
    }

    cudaStream_t st;
    __nv_bfloat16 *in, *out, *mid;
    uint8_t *w1, *s1, *w2, *s2;
    float *acc, *rw;
    int32_t* experts;
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
          cudaMalloc(&in, 2*T*D) == cudaSuccess && cudaMalloc(&out, 2*T*D) == cudaSuccess &&
          cudaMalloc(&mid, 2*T*I) == cudaSuccess && cudaMalloc(&acc, sizeof(float)*T*D) == cudaSuccess &&
          cudaMalloc(&experts, sizeof(ids)) == cudaSuccess && cudaMalloc(&rw, sizeof(float)*T) == cudaSuccess &&
          cudaMalloc(&w1, up.size()) == cudaSuccess && cudaMalloc(&s1, scales.size()) == cudaSuccess &&
          cudaMalloc(&w2, down.size()) == cudaSuccess && cudaMalloc(&s2, scales.size()) == cudaSuccess,
          "routed expert allocation");
    CHECK(cudaMemcpy(in, x.data(), 2*T*D, cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(experts, ids, sizeof(ids), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(rw, route.data(), sizeof(float)*T, cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(w1, up.data(), up.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemset(s1, 127, scales.size()) == cudaSuccess &&
          cudaMemcpy(w2, down.data(), down.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(s2, scales.data(), scales.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaDeviceSynchronize() == cudaSuccess, "routed expert upload");
    M5ExpertWeights ex{};
    ex.format = M5_WEIGHT_MXFP4;
    ex.n_experts = E; ex.latent_dim = D; ex.inter_dim = I;
    ex.up_data = w1; ex.up_scale = s1; ex.down_data = w2; ex.down_scale = s2; ex.down_col_major = true;
    for (unsigned t : {1u,2u,3u,4u,6u,8u,10u,16u,T}) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "routed graph capture");
        launch_m5_routed_experts(in, ex, experts, rw, out, mid, acc, t, 1, 0.f, st);
        CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess &&
              cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "routed graph creation");
        for (unsigned i = 0; i < 2; ++i) {
            CHECK(cudaMemsetAsync(out, 0xff, 2*t*D, st) == cudaSuccess &&
                  cudaGraphLaunch(exec, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess &&
                  cudaMemcpy(got.data(), out, 2*t*D, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "routed graph replay");
            CHECK(std::equal(got.begin(), got.begin() + t*D, expected.begin()), "routed MXFP4 BF16 bits differ");
        }
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }
    // Duplicate IDs are outside normal router output, but can occur in
    // synthetic fixtures. A three-assignment expert at T=2 leaves one tile
    // with a single route. Expert 1 has zero weight in token 1's column.
    constexpr int32_t duplicate_ids[4] = {0,0,0,1};
    CHECK(cudaMemcpy(experts, duplicate_ids, sizeof(duplicate_ids), cudaMemcpyHostToDevice) == cudaSuccess,
          "duplicate routes upload");
    launch_m5_routed_experts(in, ex, experts, rw, out, mid, acc, 2, 2, 0.f, st);
    CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
          cudaMemcpy(got.data(), out, 4*D, cudaMemcpyDeviceToHost) == cudaSuccess,
          "duplicate routes execution");
    for (unsigned d = 0; d < D; ++d) {
        CHECK(got[d] == f32_to_bf16_bits(2.f * bf16_bits_to_f32(expected[d])) &&
              got[D+d] == expected[D+d], "duplicate route contribution mismatch");
    }
    cudaFree(in); cudaFree(out); cudaFree(mid); cudaFree(acc); cudaFree(experts); cudaFree(rw);
    cudaFree(w1); cudaFree(s1); cudaFree(w2); cudaFree(s2);
    cudaStreamDestroy(st);
    std::printf("[PASS] Native MXFP4 route reuse, one to four assignments, 13 mask lengths, nine graph widths, duplicate IDs\n");
    return 0;
}
