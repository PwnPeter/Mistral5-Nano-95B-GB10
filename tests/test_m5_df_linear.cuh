#pragma once

#include "m5_df_linear.cuh"

#include <memory>
#include <vector>

// The one-hot probes index the original BF16 coefficients directly. All
// nonzero coefficients have an exact block-16 representation, with varying
// scales to catch a KV slice that offsets only the packed data.
static int test_m5_df_linear() {
    using bf = __nv_bfloat16;
    using m5_df::PackedLinear;
    std::unique_ptr<M5Engine, decltype(&m5_engine_free)> owner(new M5Engine{}, m5_engine_free);
    auto* eng = owner.get();
    CHECK(cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking) == cudaSuccess, "DF linear stream");
    const auto st = eng->stream;
    constexpr unsigned N = 5120, K = 256, V = N + 128, H = 3072, T = 16;
    std::vector<uint8_t> mx(V * K), scales(V * K / 32);
    std::vector<bf> w(V * K);
    for (unsigned r = 0; r < V; ++r) {
        for (unsigned c = 0; c < K; ++c) {
            const unsigned i = r * K + c, exponent = (r / H + r + c / 32) % 3;
            const int sign = (13 * r + 17 * c) % 5 < 2 ? -1 : 1;
            const bool zero = (r + 3 * c) % 13 == 0;
            mx[i] = zero ? 0 : (sign == 1 ? 0x4c : 0xcc); // E4M3 +/-6
            scales[i / 32] = 127 - exponent;
            w[i] = bf(zero ? 0.f : sign * 6.f / (1u << exponent));
        }
    }
    auto* dw = eng->alloc_gpu<bf>(w.size());
    auto* dm = eng->alloc_gpu<uint8_t>(mx.size());
    auto* ds = eng->alloc_gpu<uint8_t>(scales.size());
    auto* x = eng->alloc_gpu<bf>(T * K);
    auto* y = eng->alloc_gpu<bf>(T * N);
    auto* z = eng->alloc_gpu<bf>(T * (N - H));
    auto* scores = eng->alloc_gpu<float>(T * N);
    CHECK(dw && dm && ds && x && y && z && scores, "DF linear buffers");
    CHECK(cudaMemcpyAsync(dw, w.data(), w.size() * sizeof(bf), cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(dm, mx.data(), mx.size(), cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(ds, scales.data(), scales.size(), cudaMemcpyHostToDevice, st) == cudaSuccess,
          "DF linear upload");

    auto& head = eng->lm_head;
    head.data = dw;
    head.rows = V;
    head.cols = K;
    PackedLinear packed, shortlist;
    CHECK(!packed.pack_head(eng, V + 1) && !packed.pack(eng, dw, N, K - 1), "DF invalid shape");
    CHECK(packed.pack_head(eng, N), "DF BF16 head");
    CHECK(head.data == dw && head.rows == V && head.format == M5_WEIGHT_BF16, "DF BF16 descriptor mutated");
    const auto kv = packed.slice(H, N - H);
    CHECK(kv.valid() && !packed.slice(H, N - H + 1).valid() && !packed.slice(~0u, 2).valid(),
          "DF packed KV bounds");
    head.data = dm;
    head.scale = ds;
    head.format = M5_WEIGHT_MXFP8;
    CHECK(shortlist.pack_head(eng, N), "DF MXFP8 head");
    CHECK(head.data == dm && head.scale == ds && head.rows == V && head.format == M5_WEIGHT_MXFP8,
          "DF MXFP8 descriptor mutated");

    // Exercise two graph replays with different inputs, including the final
    // partial token tile in the 15-row FP32 shortlist projection.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "DF linear capture");
    packed.run(x, y, T, st);
    kv.run(x, z, T, st);
    shortlist.logits(x, scores, T - 1, st);
    CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess && graph, "DF linear end capture");
    CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess, "DF linear instantiate");
    CHECK(cudaGraphDestroy(graph) == cudaSuccess, "DF linear graph release");
    for (unsigned rep = 0; rep < 2; ++rep) {
        auto col = [rep](unsigned t) { return (41 * t + 127 * rep) % K; };
        std::vector<bf> hx(T * K, bf(0.f)), hy(T * N), hz(T * (N - H));
        std::vector<float> logits((T - 1) * N);
        for (unsigned t = 0; t < T; ++t) hx[t * K + col(t)] = bf(1.f);
        CHECK(cudaMemcpyAsync(x, hx.data(), hx.size() * sizeof(bf), cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaGraphLaunch(exec, st) == cudaSuccess, "DF linear replay");
        CHECK(cudaMemcpyAsync(hy.data(), y, hy.size() * sizeof(bf), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
              cudaMemcpyAsync(hz.data(), z, hz.size() * sizeof(bf), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
              cudaMemcpyAsync(logits.data(), scores, logits.size() * sizeof(float), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
              cudaStreamSynchronize(st) == cudaSuccess, "DF linear outputs");
        for (unsigned t = 0; t < T; ++t) {
            for (unsigned r = 0; r < N; ++r) {
                const float expected = float(w[r * K + col(t)]);
                CHECK(float(hy[t * N + r]) == expected, "DF packed QKV mismatch");
                if (r >= H) CHECK(float(hz[t * (N - H) + r - H]) == expected, "DF KV slice mismatch");
                if (t + 1 < T) CHECK(std::fabs(logits[t * N + r] - expected) < 1.e-4f,
                                     "DF short head mismatch");
            }
        }
    }
    CHECK(cudaGraphExecDestroy(exec) == cudaSuccess, "DF linear release");
    std::vector<bf> after(w.size());
    std::vector<uint8_t> after_mx(mx.size()), after_sc(scales.size());
    CHECK(cudaMemcpy(after.data(), dw, w.size() * sizeof(bf), cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(after_mx.data(), dm, mx.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(after_sc.data(), ds, scales.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
          "DF source readback");
    CHECK(std::memcmp(after.data(), w.data(), w.size() * sizeof(bf)) == 0 && after_mx == mx && after_sc == scales,
          "DF linear changed native target weights");
    // FC spans five taps. Its 960 scale groups exceed the prefill
    // quantizer's 768-thread specialization. Probe all five positions
    // and a partial prefill tile as well as short, accepted-prefix commits.
    constexpr unsigned FK = 5 * H, FN = 128, FT = 65;
    auto readout = [](unsigned r, unsigned k) {
        const float sign = ((k + r) % 5 < 3) ? -1.f : 1.f;
        return sign * 6.f / (1u << ((k / H + r) % 3));
    };
    auto column = [](unsigned t) { return (t % 5) * H + (13 * t + 7) % H; };
    std::vector<bf> taps(FT * FK, bf(0.f)), fc(FN * FK), result(FT * FN);
    for (unsigned t = 0; t < FT; ++t) taps[t * FK + column(t)] = bf(1.f);
    for (unsigned r = 0; r < FN; ++r)
        for (unsigned k = 0; k < FK; ++k) fc[r * FK + k] = bf(readout(r, k));
    auto* dtaps = eng->alloc_gpu<bf>(taps.size());
    auto* dfc = eng->alloc_gpu<bf>(fc.size());
    CHECK(dtaps && dfc, "DF FC buffers");
    CHECK(cudaMemcpyAsync(dtaps, taps.data(), taps.size() * sizeof(bf), cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(dfc, fc.data(), fc.size() * sizeof(bf), cudaMemcpyHostToDevice, st) == cudaSuccess,
          "DF FC upload");
    PackedLinear fusion;
    CHECK(fusion.pack(eng, dfc, FN, FK), "DF FC packing");
    static_assert(FT * FN <= T * N);
    for (unsigned rows : {1u, 2u, 3u, 7u, FT}) {
        fusion.run(dtaps, y, rows, st);
        CHECK(cudaMemcpyAsync(result.data(), y, rows * FN * sizeof(bf), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
              cudaStreamSynchronize(st) == cudaSuccess, "DF FC readback");
        for (unsigned t = 0; t < rows; ++t)
            for (unsigned r = 0; r < FN; ++r)
                CHECK(float(result[t * FN + r]) == readout(r, column(t)), "DF FC projection mismatch");
    }
    std::printf("[DFlash-2] Packed FC/QKV, KV slice, BF16/MXFP8 head isolation and graph replay passed\n");
    return 0;
}
