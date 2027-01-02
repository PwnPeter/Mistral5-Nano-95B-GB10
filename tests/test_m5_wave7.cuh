#pragma once

// Wave 7 0-ULP parity tests & RTX microbenchmarks:
//   1. Single-read T=5..8 BF16 & MXFP8 dense projections (0-ULP bit-exact vs T=1 causal ref)
//   2. Single-read cnt=5..8 routed MoE MXFP4 (T=6, T=8; 0-ULP bit-exact vs T=1 causal ref)
//   3. Fused zero-intermediate-DRAM 262K Q2 screen + top-32 (exact rank/ID match vs k_q2_screen_tc + top32)
//   4. Hybrid MTP <-> DFlash-2 arbiter (History) & adaptive fork (TreePath) invariants

#include "m5_engine_internal.h"
#include "m5_df_kernels.cuh"
#include "core/lm_head_q2.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace wave7_test_helper {
using namespace sparkles::m5;
using bf = __nv_bfloat16;

static inline uint64_t w7_rng(uint64_t& s) {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return s * 2685821657736338717ULL;
}

static inline uint16_t w7_f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static inline float w7_randf(uint64_t& s, float scale) {
    return (static_cast<float>(w7_rng(s) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

// Compare unpaired 4+tail against paired L2-normal T=6/T=8 tiles (FULL=true intentionally excluded).
// Each graph must match independent T=1 calls before entering the timing loop.
static int check_wave9_mxfp8_tiles(cudaStream_t st, const M5LinearWeight& w, const bf* x,
                                   bf* y, const std::vector<uint16_t>& ref,
                                   unsigned copies, bool bench) {
    struct Dispatch {
        bool tree = m5_tree_verify;
        bool pair;
        explicit Dispatch(bool paired)
            : pair(m5_set_tree_pair_tiles(paired)) { m5_tree_verify = true; }
        ~Dispatch() {
            m5_tree_verify = tree;
            m5_set_tree_pair_tiles(pair);
        }
    };
    const size_t bytes = size_t(w.rows) * w.cols;
    const size_t span = size_t(8) * w.rows;
    std::vector<uint16_t> out(span * copies);
    for (unsigned t : {4u, 6u, 8u}) {
        cudaGraphExec_t exec[2]{};
        for (int mode = 0; mode < 2; ++mode) {
            Dispatch dispatch(mode != 0);
            cudaGraph_t graph{};
            CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
                  "begin MXFP8 tile capture");
            for (unsigned i = 0; i < copies; ++i) {
                M5LinearWeight item = w;
                item.data = static_cast<const uint8_t*>(w.data) + i * bytes;
                item.scale = w.scale + i * (bytes / 32u);
                launch_linear_bf16(x, item, y + i * span, t, false, st);
            }
            CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess &&
                  cudaGraphInstantiate(&exec[mode], graph, 0) == cudaSuccess &&
                  cudaGraphDestroy(graph) == cudaSuccess, "capture MXFP8 tile graph");
            CHECK(cudaMemsetAsync(y, 0xff, out.size() * 2, st) == cudaSuccess &&
                  cudaGraphLaunch(exec[mode], st) == cudaSuccess &&
                  cudaMemcpyAsync(out.data(), y, out.size() * 2, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                  cudaStreamSynchronize(st) == cudaSuccess, "replay MXFP8 tile graph");
            for (unsigned i = 0; i < copies; ++i) {
                const auto dst = out.begin() + i * span;
                const size_t count = size_t(t) * w.rows;
                CHECK(std::equal(ref.begin(), ref.begin() + count, dst), "MXFP8 graph differs from T=1");
                CHECK(std::all_of(dst + count, dst + span, [](uint16_t v) { return v == 0xffffu; }),
                      "MXFP8 graph wrote beyond live output");
            }
        }

        // Exercise all three output paths separately. Accumulation starts
        // from the same nonzero BF16 values in the two runs.
        for (int kind = 0; kind < 3; ++kind) {
            const size_t words = size_t(t) * w.rows * (kind == 2 ? 2 : 1);
            std::vector<uint16_t> result[2];
            for (int mode = 0; mode < 2; ++mode) {
                Dispatch dispatch(mode != 0);
                result[mode].resize(words);
                if (kind == 0) {
                    CHECK(cudaMemcpyAsync(y, ref.data(), span * 2, cudaMemcpyHostToDevice, st) == cudaSuccess,
                          "MXFP8 accumulation seed");
                    launch_linear_bf16(x, w, y, t, true, st);
                } else {
                    CHECK(cudaMemsetAsync(y, mode ? 0x7f : 0xff, words * 2, st) == cudaSuccess,
                          "MXFP8 overwrite canary");
                }
                if (kind == 1) launch_linear_bf16_relu2(x, w, y, t, 10.f, st);
                if (kind == 2) {
                    CHECK(try_launch_linear_fp32_out(x, w, reinterpret_cast<float*>(y), t, st),
                          "MXFP8 FP32 output dispatch");
                }
                CHECK(cudaMemcpyAsync(result[mode].data(), y, words * 2, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                      cudaStreamSynchronize(st) == cudaSuccess, "MXFP8 epilogue output");
            }
            CHECK(result[0] == result[1], "MXFP8 epilogue differs from control");
        }
        if (bench) {
            cudaEvent_t a{}, b{};
            CHECK(cudaEventCreate(&a) == cudaSuccess && cudaEventCreate(&b) == cudaSuccess, "tile events");
            std::vector<float> times[2];
            for (int i = 0; i < 16; ++i) for (int j = 0; j < 2; ++j) {
                const int mode = j ^ (i & 1);
                float ms = 0.f;
                CHECK(cudaEventRecord(a, st) == cudaSuccess && cudaGraphLaunch(exec[mode], st) == cudaSuccess &&
                      cudaEventRecord(b, st) == cudaSuccess && cudaEventSynchronize(b) == cudaSuccess &&
                      cudaEventElapsedTime(&ms, a, b) == cudaSuccess, "time MXFP8 tile graph");
                if (i >= 5) times[mode].push_back(ms * 1000.f / copies);
            }
            for (auto& arm : times) std::sort(arm.begin(), arm.end());
            std::printf("[BENCH-W9] MXFP8 %ux%u T=%u copies=%u control=%.3f paired=%.3f us\n",
                        w.rows, w.cols, t, copies, times[0][5], times[1][5]);
            cudaEventDestroy(a); cudaEventDestroy(b);
        }
        for (auto graph : exec) cudaGraphExecDestroy(graph);
    }
    return 0;
}

static int check_single_read_dense_t58(bool bench, bool legacy_timings = true) {
    M5CausalScope causal(true);
    struct TileGuard {
        bool prev = m5_tree_verify;
        explicit TileGuard(bool v) { m5_tree_verify = v; }
        ~TileGuard() { m5_tree_verify = prev; }
    };
    cudaStream_t st{};
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "w7 dense stream");
    uint64_t seed = 0x9e3779b97f4a7c15ULL;

    // 1A. BF16 projections: fc1_latent [768, 3072] and fc2_latent [3072, 768] (plain & relu2)
    struct Shape { uint32_t rows, cols; bool relu2; const char* tag; };
    const Shape bf_shapes[] = {
        {768u, 3072u, false, "fc1_bf16_768x3072"},
        {3072u, 768u, false, "fc2_bf16_3072x768"},
        {3072u, 768u, true,  "fc2_bf16_relu2_3072x768"},
    };
    for (const auto& sh : bf_shapes) {
        const uint32_t maxT = 8u;
        std::vector<uint16_t> h_x(maxT * sh.cols), h_w(sh.rows * sh.cols);
        for (auto& v : h_x) v = w7_f2bf(w7_randf(seed, 1.5f));
        for (auto& v : h_w) v = w7_f2bf(w7_randf(seed, 0.25f));
        bf *d_x = nullptr, *d_w = nullptr, *d_ref = nullptr, *d_out = nullptr;
        CHECK(cudaMalloc(&d_x, h_x.size() * 2) == cudaSuccess &&
              cudaMalloc(&d_w, h_w.size() * 2) == cudaSuccess &&
              cudaMalloc(&d_ref, maxT * sh.rows * 2) == cudaSuccess &&
              cudaMalloc(&d_out, maxT * sh.rows * 2) == cudaSuccess, "w7 bf16 alloc");
        CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess, "w7 bf16 h2d");
        M5LinearWeight lw{};
        lw.data = d_w; lw.rows = sh.rows; lw.cols = sh.cols; lw.format = M5_WEIGHT_BF16;

        // Reference: per-row T=1 causal decode
        for (uint32_t t = 0u; t < maxT; ++t) {
            TileGuard tg(false);
            if (sh.relu2) launch_linear_bf16_relu2(d_x + t * sh.cols, lw, d_ref + t * sh.rows, 1u, 10.f, st);
            else          launch_linear_bf16(d_x + t * sh.cols, lw, d_ref + t * sh.rows, 1u, false, st);
        }
        std::vector<uint16_t> ref_host(maxT * sh.rows), out_host(maxT * sh.rows);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
              cudaMemcpy(ref_host.data(), d_ref, ref_host.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "w7 bf16 ref");

        for (uint32_t T : {5u, 6u, 7u, 8u}) {
            CHECK(cudaMemsetAsync(d_out, 0, T * sh.rows * 2, st) == cudaSuccess, "w7 bf16 zero");
            {
                TileGuard tg(true);
                if (sh.relu2) launch_linear_bf16_relu2(d_x, lw, d_out, T, 10.f, st);
                else          launch_linear_bf16(d_x, lw, d_out, T, false, st);
            }
            CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                  cudaMemcpy(out_host.data(), d_out, T * sh.rows * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "w7 bf16 out");
            if (std::memcmp(ref_host.data(), out_host.data(), T * sh.rows * 2) != 0) {
                for (size_t i = 0; i < T * sh.rows; ++i) {
                    if (ref_host[i] != out_host[i]) {
                        std::printf("DIFF %s T=%u idx=%zu (t=%zu r=%zu) ref=0x%04x out=0x%04x\n",
                                    sh.tag, T, i, i / sh.rows, i % sh.rows, ref_host[i], out_host[i]);
                        break;
                    }
                }
            }
            CHECK(std::memcmp(ref_host.data(), out_host.data(), T * sh.rows * 2) == 0,
                  "Wave 7 BF16 single-read T=5..8 diverged from T=1 reference!");
        }

        if (sh.rows == 768u && sh.cols == 3072u) {
            M5LinearWeight wk = lw, ww = lw;
            wk.rows = 128u;
            ww.rows = 4u;
            ww.data = d_w + wk.rows * sh.cols;
            std::vector<uint16_t> pair[2];
            for (int mode = 0; mode < 2; ++mode) {
                TileGuard tg(mode != 0);
                pair[mode].resize(6 * (wk.rows + ww.rows));
                launch_idx_wk_w_bf16(d_x, wk, ww, d_out, d_out + 6 * wk.rows, 6u, st);
                CHECK(cudaMemcpyAsync(pair[mode].data(), d_out, pair[mode].size() * 2,
                                      cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                      cudaStreamSynchronize(st) == cudaSuccess, "six-row indexer output");
            }
            CHECK(pair[0] == pair[1], "paired indexer triples differ from 4+2");
        }

        if (bench && legacy_timings && !sh.relu2) {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            const int reps = 300;
            for (int mode : {0, 1, 1, 0}) {
                // Warmup
                for (int w = 0; w < 20; ++w) {
                    if (mode == 1) { TileGuard tg(true); launch_linear_bf16(d_x, lw, d_out, 8u, false, st); }
                    else { TileGuard tg(false); launch_linear_bf16(d_x, lw, d_out, 4u, false, st); launch_linear_bf16(d_x + 4u * sh.cols, lw, d_out + 4u * sh.rows, 4u, false, st); }
                }
                cudaEventRecord(e0, st);
                for (int r = 0; r < reps; ++r) {
                    if (mode == 1) { TileGuard tg(true); launch_linear_bf16(d_x, lw, d_out, 8u, false, st); }
                    else { TileGuard tg(false); launch_linear_bf16(d_x, lw, d_out, 4u, false, st); launch_linear_bf16(d_x + 4u * sh.cols, lw, d_out + 4u * sh.rows, 4u, false, st); }
                }
                cudaEventRecord(e1, st); cudaEventSynchronize(e1);
                float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
                std::printf("[BENCH-W7] %s T=8 %s: %.2f us\n", sh.tag, mode ? "single-read" : "2x-tile4", ms * 1000.f / reps);
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        cudaFree(d_x); cudaFree(d_w); cudaFree(d_ref); cudaFree(d_out);
    }

    // 1B. Native MXFP8 output, MLP up, GDP input and MLP down projections.
    const Shape fp8_shapes[] = {
        {3072u, 3072u, false, "mxfp8_3072x3072"},
        {12288u, 3072u, false, "mxfp8_12288x3072"},
        {18528u, 3072u, false, "mxfp8_18528x3072"},
        {3072u, 12288u, false, "mxfp8_3072x12288"},
        {770u, 1056u, false, "mxfp8_row_and_k_tail"},
    };
    for (const auto& sh : fp8_shapes) {
        const uint32_t maxT = 8u;
        const size_t n_blk = size_t(sh.rows) * (sh.cols / 32u);
        std::vector<uint16_t> h_x(maxT * sh.cols);
        std::vector<uint8_t> h_w(size_t(sh.rows) * sh.cols), h_sc(n_blk);
        for (auto& v : h_x) v = w7_f2bf(w7_randf(seed, 1.5f));
        for (auto& b : h_w) b = static_cast<uint8_t>(w7_rng(seed) & 0xf7u);
        for (auto& sc : h_sc) sc = static_cast<uint8_t>(122u + (w7_rng(seed) % 8u));
        // Avoid measuring the L2-resident case. Every graph traverses at
        // least 56 MiB of physically distinct weights in benchmark mode.
        const bool time_tiles = bench && sh.rows >= 3072u;
        const unsigned copies = time_tiles ? unsigned((56u * 1024u * 1024u + h_w.size() - 1) / h_w.size()) : 1u;
        bf *d_x = nullptr, *d_ref = nullptr, *d_out = nullptr;
        uint8_t *d_w = nullptr, *d_sc = nullptr;
        CHECK(cudaMalloc(&d_x, h_x.size() * 2) == cudaSuccess &&
              cudaMalloc(&d_w, copies * h_w.size()) == cudaSuccess &&
              cudaMalloc(&d_sc, copies * h_sc.size()) == cudaSuccess &&
              cudaMalloc(&d_ref, maxT * sh.rows * 2) == cudaSuccess &&
              cudaMalloc(&d_out, std::max(copies, 2u) * maxT * sh.rows * 2) == cudaSuccess, "w7 mxfp8 alloc");
        CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice, st) == cudaSuccess, "w7 mxfp8 h2d");
        for (unsigned i = 1u; i < copies; ++i) {
            CHECK(cudaMemcpyAsync(d_w + i * h_w.size(), d_w, h_w.size(), cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
                  cudaMemcpyAsync(d_sc + i * h_sc.size(), d_sc, h_sc.size(), cudaMemcpyDeviceToDevice, st) == cudaSuccess,
                  "MXFP8 streaming weight set");
        }
        M5LinearWeight lw{};
        lw.data = d_w; lw.scale = d_sc; lw.rows = sh.rows; lw.cols = sh.cols; lw.format = M5_WEIGHT_MXFP8;

        for (uint32_t t = 0u; t < maxT; ++t) {
            TileGuard tg(false);
            launch_linear_bf16(d_x + t * sh.cols, lw, d_ref + t * sh.rows, 1u, false, st);
        }
        std::vector<uint16_t> ref_host(maxT * sh.rows), out_host(maxT * sh.rows);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
              cudaMemcpy(ref_host.data(), d_ref, ref_host.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "w7 mxfp8 ref");

        for (uint32_t T : {5u, 6u, 7u, 8u}) {
            CHECK(cudaMemsetAsync(d_out, 0, T * sh.rows * 2, st) == cudaSuccess, "w7 mxfp8 zero");
            {
                TileGuard tg(true);
                launch_linear_bf16(d_x, lw, d_out, T, false, st);
            }
            CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                  cudaMemcpy(out_host.data(), d_out, T * sh.rows * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "w7 mxfp8 out");
            CHECK(std::memcmp(ref_host.data(), out_host.data(), T * sh.rows * 2) == 0,
                  "Wave 7 MXFP8 single-read T=5..8 diverged from T=1 reference!");
        }

        CHECK(check_wave9_mxfp8_tiles(st, lw, d_x, d_out, ref_host, copies, time_tiles) == 0,
              "native MXFP8 verification tiles");

        if (bench && legacy_timings && sh.cols == 3072u && sh.rows <= 12288u) {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            const int reps = 200;
            for (int mode : {0, 1, 1, 0}) {
                for (int w = 0; w < 20; ++w) {
                    if (mode == 1) { TileGuard tg(true); launch_linear_bf16(d_x, lw, d_out, 8u, false, st); }
                    else { TileGuard tg(false); launch_linear_bf16(d_x, lw, d_out, 4u, false, st); launch_linear_bf16(d_x + 4u * sh.cols, lw, d_out + 4u * sh.rows, 4u, false, st); }
                }
                cudaEventRecord(e0, st);
                for (int r = 0; r < reps; ++r) {
                    if (mode == 1) { TileGuard tg(true); launch_linear_bf16(d_x, lw, d_out, 8u, false, st); }
                    else { TileGuard tg(false); launch_linear_bf16(d_x, lw, d_out, 4u, false, st); launch_linear_bf16(d_x + 4u * sh.cols, lw, d_out + 4u * sh.rows, 4u, false, st); }
                }
                cudaEventRecord(e1, st); cudaEventSynchronize(e1);
                float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
                std::printf("[BENCH-W7] %s T=8 %s: %.2f us\n", sh.tag, mode ? "single-read" : "2x-tile4", ms * 1000.f / reps);
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        cudaFree(d_x); cudaFree(d_w); cudaFree(d_sc); cudaFree(d_ref); cudaFree(d_out);
    }

    cudaStreamDestroy(st);
    std::puts("[PASS] Wave 9 MXFP8 T=4/6/8 graphs, output tails, epilogues and paired indexer");
    std::puts("[PASS] Wave 7 single-read T=5..8 BF16 (fc1/fc2/relu2) & MXFP8 (3072/12288) 0-ULP bit-exact");
    return 0;
}

static int check_single_read_moe_t58(bool bench) {
    M5CausalScope causal(true);
    struct TileGuard {
        bool prev = m5_tree_verify;
        explicit TileGuard(bool v) { m5_tree_verify = v; }
        ~TileGuard() { m5_tree_verify = prev; }
    };
    cudaStream_t st{};
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "w7 moe stream");

    constexpr uint32_t E = 20u, TOPK = 4u, H = M5NanoSpec::LATENT_DIM, D = M5NanoSpec::MOE_I, maxT = 8u;
    constexpr uint32_t w1_row_bytes = H / 2u;
    constexpr uint32_t w1_sc_cols   = H / 32u;
    constexpr uint32_t w2_row_bytes = D / 2u;
    constexpr uint32_t w2_sc_cols   = D / 32u;
    uint64_t seed = 0xbb67ae8584caa73bULL;

    std::vector<uint16_t> h_x(maxT * H);
    std::vector<uint8_t> h_w1(size_t(E) * D * w1_row_bytes);
    std::vector<uint8_t> h_w1s(size_t(E) * D * w1_sc_cols);
    std::vector<uint8_t> h_w2(size_t(E) * H * w2_row_bytes);
    std::vector<uint8_t> h_w2s(size_t(E) * H * w2_sc_cols);
    for (auto& v : h_x)   v = w7_f2bf(w7_randf(seed, 1.5f));
    for (auto& b : h_w1)  b = static_cast<uint8_t>(w7_rng(seed) & 0x77u);
    for (auto& b : h_w1s) b = static_cast<uint8_t>(124u + (w7_rng(seed) % 5u));
    for (auto& b : h_w2)  b = static_cast<uint8_t>(w7_rng(seed) & 0x77u);
    for (auto& b : h_w2s) b = static_cast<uint8_t>(124u + (w7_rng(seed) % 5u));

    std::vector<int32_t> h_ids(maxT * TOPK);
    std::vector<float> h_wts(maxT * TOPK);
    for (uint32_t t = 0u; t < maxT; ++t) {
        h_ids[t * TOPK + 0] = 0;
        h_ids[t * TOPK + 1] = 1;
        h_ids[t * TOPK + 2] = (t < 6u) ? 2 : (int32_t)(10u + t);
        h_ids[t * TOPK + 3] = (int32_t)(4u + (t % 3u));
        for (uint32_t k = 0u; k < TOPK; ++k) h_wts[t * TOPK + k] = 0.25f + 0.05f * float((t + k) % 3u);
    }

    bf *d_x = nullptr, *d_mid = nullptr, *d_ref = nullptr, *d_out = nullptr;
    uint8_t *d_w1 = nullptr, *d_w1s = nullptr, *d_w2 = nullptr, *d_w2s = nullptr, *d_w2c = nullptr, *d_w2cs = nullptr;
    int32_t *d_ids = nullptr; float *d_wts = nullptr, *d_acc = nullptr;
    CHECK(cudaMalloc(&d_x, h_x.size() * 2) == cudaSuccess &&
          cudaMalloc(&d_acc, maxT * H * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_mid, maxT * TOPK * D * 2) == cudaSuccess &&
          cudaMalloc(&d_ref, maxT * H * 2) == cudaSuccess &&
          cudaMalloc(&d_out, maxT * H * 2) == cudaSuccess &&
          cudaMalloc(&d_w1, h_w1.size()) == cudaSuccess &&
          cudaMalloc(&d_w1s, h_w1s.size()) == cudaSuccess &&
          cudaMalloc(&d_w2, h_w2.size()) == cudaSuccess &&
          cudaMalloc(&d_w2s, h_w2s.size()) == cudaSuccess &&
          cudaMalloc(&d_w2c, h_w2.size()) == cudaSuccess &&
          cudaMalloc(&d_w2cs, h_w2s.size()) == cudaSuccess &&
          cudaMalloc(&d_ids, h_ids.size() * 4) == cudaSuccess &&
          cudaMalloc(&d_wts, h_wts.size() * 4) == cudaSuccess, "w7 moe alloc");
    CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(d_w1s, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(d_w2s, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess, "w7 moe h2d");

    launch_m5_transpose_mxfp4_down_to_col(d_w2, d_w2s, d_w2c, d_w2cs, E, H, D, st);
    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "w7 moe transpose");

    M5ExpertWeights ew{};
    ew.format         = M5_WEIGHT_MXFP4;
    ew.n_experts      = E;
    ew.latent_dim     = H;
    ew.inter_dim      = D;
    ew.up_data        = d_w1;
    ew.up_scale       = d_w1s;
    ew.down_data      = d_w2c;
    ew.down_scale     = d_w2cs;
    ew.down_col_major = true;

    for (uint32_t t = 0u; t < maxT; ++t) {
        TileGuard tg(false);
        launch_m5_routed_experts(d_x + t * H, ew, d_ids + t * TOPK, d_wts + t * TOPK,
                                 d_ref + t * H, d_mid, d_acc, 1u, TOPK, 0.f, st);
    }
    std::vector<uint16_t> ref_host(maxT * H), out_host(maxT * H);
    CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
          cudaMemcpy(ref_host.data(), d_ref, ref_host.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "w7 moe ref");

    for (uint32_t T : {5u, 6u, 7u, 8u}) {
        CHECK(cudaMemsetAsync(d_out, 0, T * H * 2, st) == cudaSuccess, "w7 moe zero");
        {
            TileGuard tg(true);
            launch_m5_routed_experts(d_x, ew, d_ids, d_wts, d_out, d_mid, d_acc, T, TOPK, 0.f, st);
        }
        CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
              cudaMemcpy(out_host.data(), d_out, T * H * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "w7 moe out");
        CHECK(std::memcmp(ref_host.data(), out_host.data(), T * H * 2) == 0,
              "Wave 7 routed MoE single-read cnt=5..8 diverged from T=1 reference!");
    }

    if (bench) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int reps = 300;
        for (int mode : {0, 1, 1, 0}) {
            for (int w = 0; w < 20; ++w) {
                if (mode == 1) { TileGuard tg(true); launch_m5_routed_experts(d_x, ew, d_ids, d_wts, d_out, d_mid, d_acc, 8u, TOPK, 0.f, st); }
                else { TileGuard tg(false);
                       launch_m5_routed_experts(d_x, ew, d_ids, d_wts, d_out, d_mid, d_acc, 4u, TOPK, 0.f, st);
                       launch_m5_routed_experts(d_x + 4u * H, ew, d_ids + 4u * TOPK, d_wts + 4u * TOPK, d_out + 4u * H, d_mid, d_acc, 4u, TOPK, 0.f, st); }
            }
            cudaEventRecord(e0, st);
            for (int r = 0; r < reps; ++r) {
                if (mode == 1) { TileGuard tg(true); launch_m5_routed_experts(d_x, ew, d_ids, d_wts, d_out, d_mid, d_acc, 8u, TOPK, 0.f, st); }
                else { TileGuard tg(false);
                       launch_m5_routed_experts(d_x, ew, d_ids, d_wts, d_out, d_mid, d_acc, 4u, TOPK, 0.f, st);
                       launch_m5_routed_experts(d_x + 4u * H, ew, d_ids + 4u * TOPK, d_wts + 4u * TOPK, d_out + 4u * H, d_mid, d_acc, 4u, TOPK, 0.f, st); }
            }
            cudaEventRecord(e1, st); cudaEventSynchronize(e1);
            float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("[BENCH-W7] routed_moe_d128 T=8 hot-shared %s: %.2f us\n", mode ? "single-read" : "2x-tile4", ms * 1000.f / reps);
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    cudaFree(d_x); cudaFree(d_mid); cudaFree(d_acc); cudaFree(d_ref); cudaFree(d_out);
    cudaFree(d_w1); cudaFree(d_w1s); cudaFree(d_w2); cudaFree(d_w2s);
    cudaFree(d_w2c); cudaFree(d_w2cs); cudaFree(d_ids); cudaFree(d_wts);
    cudaStreamDestroy(st);
    std::puts("[PASS] Wave 7 single-read routed MoE MXFP4 cnt=5..8 (T=5..8) 0-ULP bit-exact");
    return 0;
}

static int check_fused_q2_top32(bool bench, uint32_t V) {
    namespace q2 = sparkles::sm121::lm_head_q2::detail;
    cudaStream_t st{};
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "w7 q2 stream");
    const uint32_t H = m5_df::H; // 3072
    const uint32_t n_tiles = V / 16u;
    const uint32_t n_k = H / 32u;
    const uint32_t stage_cap = m5_df::MaxDepth * m5_df::detail::FirstPass;
    const uint32_t leg_grid = (V + 1023u) / 1024u;
    uint64_t seed = 0x3c6ef372fe94f82bULL;

    std::vector<uint16_t> h_x(7u * H);
    for (auto& v : h_x) v = w7_f2bf(w7_randf(seed, 1.2f));
    std::vector<uint32_t> h_codes(size_t(n_tiles) * 32u * n_k);
    std::vector<uint32_t> h_meta(size_t(n_tiles) * 16u * n_k);
    for (auto& c : h_codes) c = static_cast<uint32_t>(w7_rng(seed));
    for (size_t i = 0; i < h_meta.size(); ++i) {
        __half s = __float2half(0.02f + 0.01f * float(w7_rng(seed) & 7u));
        __half z = __float2half(-0.04f + 0.01f * float(w7_rng(seed) & 7u));
        __half2 hz = __halves2half2(s, z);
        std::memcpy(&h_meta[i], &hz, 4);
    }

    bf* d_x = nullptr;
    uint32_t* d_codes = nullptr;
    __half2* d_meta = nullptr;
    __half* d_xfp16 = nullptr;
    float *d_xscale = nullptr, *d_xsum = nullptr, *d_logits = nullptr;
    uint32_t *d_dummy = nullptr;
    float *d_ref_stage_v = nullptr, *d_ref_v = nullptr, *d_fus_v = nullptr;
    int32_t *d_ref_stage_i = nullptr, *d_ref_i = nullptr, *d_fus_i = nullptr;

    CHECK(cudaMalloc(&d_x, h_x.size() * 2) == cudaSuccess &&
          cudaMalloc(&d_codes, h_codes.size() * 4) == cudaSuccess &&
          cudaMalloc(&d_meta, h_meta.size() * 4) == cudaSuccess &&
          cudaMalloc(&d_xfp16, 8u * H * sizeof(__half)) == cudaSuccess &&
          cudaMalloc(&d_xscale, 8u * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_xsum, 8u * n_k * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_logits, size_t(7u) * V * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_dummy, 64u * sizeof(uint32_t)) == cudaSuccess &&
          cudaMalloc(&d_ref_stage_v, size_t(7u) * leg_grid * m5_df::Top * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_ref_stage_i, size_t(7u) * leg_grid * m5_df::Top * sizeof(int32_t)) == cudaSuccess &&
          cudaMalloc(&d_ref_v, 7u * m5_df::detail::FirstPass * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_ref_i, 7u * m5_df::detail::FirstPass * sizeof(int32_t)) == cudaSuccess &&
          cudaMalloc(&d_fus_v, stage_cap * sizeof(float)) == cudaSuccess &&
          cudaMalloc(&d_fus_i, stage_cap * sizeof(int32_t)) == cudaSuccess, "w7 q2 alloc");

    CHECK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(d_codes, h_codes.data(), h_codes.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(d_meta, h_meta.data(), h_meta.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess, "w7 q2 h2d");

    auto run_legacy = [&](uint32_t rows) {
        q2::k_q2_screen_tc<1><<<288, 128, 0, st>>>(d_codes, d_meta, d_xfp16, d_xscale,
            d_logits, d_dummy, rows, V, H, 1.f);
        m5_df::detail::top32(d_logits, rows, d_ref_v, d_ref_i, d_ref_stage_v, d_ref_stage_i, st, true, V);
    };

    for (uint32_t rows : {3u, 4u, 7u, 1u, 2u, 5u, 6u}) {
        q2::k_q2_prep_x<<<rows, 256, 0, st>>>(d_x, d_xfp16, d_xscale, d_xsum,
            d_dummy, d_dummy + 16, d_dummy + 24, d_dummy + 32, d_dummy + 40, d_dummy + 48, rows, H);
        run_legacy(rows);
        CHECK(m5_df::detail::launch_fused_q2_top32(d_codes, d_meta, d_xfp16, d_xscale,
                                                   rows, V, d_fus_v, d_fus_i, st),
              "launch_fused_q2_top32 failed");
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "w7 q2 sync");

        std::vector<int32_t> ref_i(rows * m5_df::Top), fus_i(rows * m5_df::Top);
        std::vector<float> ref_v(rows * m5_df::Top), fus_v(rows * m5_df::Top);
        CHECK(cudaMemcpy(ref_i.data(), d_ref_i, ref_i.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(fus_i.data(), d_fus_i, fus_i.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(ref_v.data(), d_ref_v, ref_v.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
              cudaMemcpy(fus_v.data(), d_fus_v, fus_v.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "w7 q2 d2h");

        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t k = 0u; k < m5_df::Top; ++k) {
                const uint32_t idx = r * m5_df::Top + k;
                if (ref_i[idx] != fus_i[idx] || std::memcmp(&ref_v[idx], &fus_v[idx], sizeof(float))) {
                    std::fprintf(stderr, "W7 fused Q2 mismatch rows=%u r=%u k=%u: ref=(id=%d v=%.6f) fus=(id=%d v=%.6f)\n",
                                 rows, r, k, ref_i[idx], ref_v[idx], fus_i[idx], fus_v[idx]);
                    return 1;
                }
            }
        }

        // Re-run both 3-row (1-tile) and 6-row (dmtp-seed 2-bank SMEM) regressions with an uneven
        // number of lists and both ends of the supported producer range.
        if (rows == 3u || rows == 6u) {
            for (unsigned blocks : {1u, 95u, 96u, m5_df::detail::MaxQ2Blocks}) {
                CHECK(m5_df::detail::launch_fused_q2_top32(d_codes, d_meta, d_xfp16, d_xscale,
                      rows, V, d_fus_v, d_fus_i, st, blocks), "Q2 boundary regression launch");
                CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
                      cudaMemcpy(fus_i.data(), d_fus_i, fus_i.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(fus_v.data(), d_fus_v, fus_v.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                      ref_i == fus_i && !std::memcmp(ref_v.data(), fus_v.data(), ref_v.size() * sizeof(float)),
                      "Q2 group or merge boundary changed a winning score or ID");
            }
        }

        if (bench) {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            const int reps = 100;
            for (int mode : {0, 1, 1, 0}) {
                for (int w = 0; w < 10; ++w) {
                    if (mode == 0) run_legacy(rows);
                    else m5_df::detail::launch_fused_q2_top32(d_codes, d_meta, d_xfp16, d_xscale, rows, V, d_fus_v, d_fus_i, st);
                }
                cudaEventRecord(e0, st);
                for (int rep = 0; rep < reps; ++rep) {
                    if (mode == 0) run_legacy(rows);
                    else m5_df::detail::launch_fused_q2_top32(d_codes, d_meta, d_xfp16, d_xscale, rows, V, d_fus_v, d_fus_i, st);
                }
                cudaEventRecord(e1, st); cudaEventSynchronize(e1);
                float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
                std::printf("[BENCH-W7] Q2_screen+top32 V=%u rows=%u %s: %.2f us\n",
                            V, rows, mode ? "fused-zero-dram" : "legacy-2pass", ms * 1000.f / reps);
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
    }

    cudaFree(d_x); cudaFree(d_codes); cudaFree(d_meta); cudaFree(d_xfp16); cudaFree(d_xscale);
    cudaFree(d_xsum); cudaFree(d_logits); cudaFree(d_dummy);
    cudaFree(d_ref_stage_v); cudaFree(d_ref_stage_i);
    cudaFree(d_ref_v); cudaFree(d_ref_i); cudaFree(d_fus_v); cudaFree(d_fus_i);
    cudaStreamDestroy(st);
    std::printf("[PASS] Fused Q2 screen + top-32 (V=%u, rows=1..7) bit-exact scores and IDs\n", V);
    return 0;
}

static int check_hybrid_arbiter_and_fork() {
    // 4A. Wave 11 ArbiterV2: [THINK]/[/THINK] instant switch, low-yield probation,
    // high-predictability code gate without hot-burst eviction, 2-cycle low-yield fast-escape,
    // 32->64->128 probe backoff + 3% hysteresis, and 3-tier {3,5,7} depth adaptation.
    m5_df::History h{};
    h.commit(0u, 32u);
    const int32_t begin_think = m5_df::History::TekkenBeginThink;
    const int32_t end_think   = m5_df::History::TekkenEndThink;
    CHECK(!h.should_use_mtp(), "arbiter started in MTP outside [THINK]!");
    h.observe_tokens(&begin_think, 1u);
    CHECK(h.arbiter.thinking && h.should_use_mtp(), "arbiter failed immediate [THINK] -> MTP switch!");
    h.observe_tokens(&end_think, 1u);
    CHECK(!h.arbiter.thinking && !h.should_use_mtp(), "arbiter stayed in MTP after [/THINK]!");
    CHECK(h.depth == 7u, "arbiter did not restore depth=7 after [/THINK]!");
    for (int i = 0; i < 7; ++i) {
        h.arbiter.observe(true, 1u, true);
        CHECK(!h.should_use_mtp(), "arbiter switched before 8-sample probation!");
    }
    h.arbiter.observe(true, 1u, true);
    CHECK(h.should_use_mtp() && h.arbiter.regime == m5_df::Regime::MtpLowYield,
          "arbiter failed probation switch after 8 low-yield DF2 cycles!");
    // Wave 11 fix: hot MTP bursts (emitted=4) must NEVER evict MTP!
    for (int i = 0; i < 6; ++i) h.observe_mtp_cycle(3u);
    CHECK(h.should_use_mtp(), "ArbiterV2 must NOT evict MTP during hot bursts!");
    // High-predictability code entry + 2-cycle low-yield fast escape:
    h.arbiter.reset_for_dflash(false);
    for (int i = 0; i < 6; ++i) h.arbiter.observe_timed(true, 7u, 7u, 8u, 70.0f, true, false);
    CHECK(h.should_use_mtp() && h.arbiter.regime == m5_df::Regime::MtpHighPredict,
          "ArbiterV2 failed MtpHighPredict entry on sustained high acceptance!");
    h.arbiter.observe_timed(false, 3u, 1u, 2u, 30.0f, true, false);
    CHECK(h.should_use_mtp(), "single low-yield MTP cycle must not escape MtpHighPredict");
    h.arbiter.observe_timed(false, 3u, 1u, 2u, 30.0f, true, false);
    CHECK(!h.should_use_mtp() && h.arbiter.regime == m5_df::Regime::DFlash,
          "2 consecutive low-yield MTP cycles must fast-escape back to DFlash!");
    // DMTP-Tree8 root/fork resolution: dual-root when disagree, deeper fork j in {1,2} when agree.
    {
        auto dr = m5_df::DmtpTreePlan::resolve(1234, 5678, true, 0.9f, 0.1f, 0.2f);
        CHECK(dr.dual_root && dr.fork == 0u, "DmtpTreePlan dual-root mismatch");
        auto ag = m5_df::DmtpTreePlan::resolve(1234, 1234, true, 0.9f, 0.1f, 0.2f);
        CHECK(!ag.dual_root && ag.fork == 2u, "DmtpTreePlan agreement deeper fork mismatch");
    }
    for (int i = 0; i < 12; ++i) {
        h.observe(h.depth, 1u);
        CHECK(h.depth == 3u || h.depth == 5u || h.depth == 7u, "adaptive depth out of {3,5,7}!");
    }
    CHECK(h.depth == 3u, "low acceptance should settle at d=3!");
    h.observe_tokens(&begin_think, 1u);
    h.commit(0u, 16u);
    CHECK(!h.arbiter.thinking && !h.should_use_mtp(), "commit(0, ...) failed to reset thinking!");

    // 4B. Adaptive fork TreePath::select at divergence j=0, j=1, j=2
    // j=1 divergence: root(0) -> shared(10) -> primary(20, 30, 40) vs alternate(99, 88)
    {
        int32_t prop[8] = {0, 10, 99, 88, 10, 20, 30, 40};
        int32_t tgt[8]  = {10, 99, 88, 77, 20, 30, 40, 50};
        // Primary matches at i=0 (10==10), both match 10, then i=1: target[physical(1)=4]=20 == proposal[5]=20 -> primary!
        auto p = m5_df::TreePath::select(prop, tgt);
        CHECK(!p.alternate && prop[2] == 20 && tgt[2] == 30, "TreePath j=1 primary failed!");
    }
    {
        int32_t prop[8] = {0, 10, 99, 88, 10, 20, 30, 40};
        int32_t tgt[8]  = {10, 88, 77, 66, 99, 30, 40, 50};
        // i=0: tgt[0]=10 == prop[4]=10 & prop[1]=10. i=1: tgt[4]=99 != prop[5]=20, matches prop[2]=99 -> alternate!
        auto p = m5_df::TreePath::select(prop, tgt);
        CHECK(p.alternate && prop[1] == 10 && prop[2] == 99, "TreePath j=1 alternate failed!");
    }
    {
        int32_t prop[8] = {0, 10, 20, 99, 10, 20, 30, 40};
        int32_t tgt[8]  = {10, 20, 99, 77, 20, 99, 40, 50};
        // i=0: tgt[0]=10, i=1: tgt[4]=20, i=2: tgt[5]=99 != prop[6]=30, matches prop[3]=99 -> alternate!
        auto p = m5_df::TreePath::select(prop, tgt);
        CHECK(p.alternate && prop[3] == 99, "TreePath j=2 alternate failed!");
    }
    std::puts("[PASS] Wave 7 hybrid MTP <-> DFlash-2 arbiter & adaptive fork TreePath invariants");
    return 0;
}


static int check_wave8_dense_linear8_mqa(bool bench) {
    M5CausalScope causal(true);
    cudaStream_t st{};
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "w8 mqa stream");
    constexpr uint32_t B = 8u, H = 16u, D = 256u, PT = 16u, SEQ = 512u;
    constexpr uint32_t NP = (SEQ + PT - 1u) / PT;
    uint64_t seed = 0x517cc1b727220a95ULL;
    std::vector<uint16_t> h_q(B * H * D);
    std::vector<uint8_t> h_kv(NP * PT * D);
    std::vector<float> h_sc(NP * PT * (D / 32u));
    for (auto& v : h_q) v = w7_f2bf(w7_randf(seed, 0.8f));
    for (auto& v : h_kv) v = static_cast<uint8_t>((w7_rng(seed) & 0x3Fu) | ((w7_rng(seed) & 1u) << 7));
    for (auto& v : h_sc) v = 0.05f + 0.01f * float(w7_rng(seed) & 7u);
    std::vector<int32_t> h_pt(NP);
    for (uint32_t i = 0u; i < NP; ++i) h_pt[i] = int32_t(NP - 1u - i); // reversed page mapping!
    std::vector<uint32_t> h_slots(B, 0u), h_lens(B);
    for (uint32_t i = 0u; i < B; ++i) h_lens[i] = SEQ - B + 1u + i;

    bf *d_q = nullptr, *d_ref = nullptr, *d_out = nullptr;
    uint8_t *d_k = nullptr, *d_v = nullptr;
    float *d_ks = nullptr, *d_vs = nullptr;
    int32_t *d_pt = nullptr;
    uint32_t *d_slots = nullptr, *d_lens = nullptr;
    CHECK(cudaMalloc(&d_q, h_q.size() * 2) == cudaSuccess &&
          cudaMalloc(&d_ref, h_q.size() * 2) == cudaSuccess &&
          cudaMalloc(&d_out, h_q.size() * 2) == cudaSuccess &&
          cudaMalloc(&d_k, h_kv.size()) == cudaSuccess &&
          cudaMalloc(&d_v, h_kv.size()) == cudaSuccess &&
          cudaMalloc(&d_ks, h_sc.size() * 4) == cudaSuccess &&
          cudaMalloc(&d_vs, h_sc.size() * 4) == cudaSuccess &&
          cudaMalloc(&d_pt, h_pt.size() * 4) == cudaSuccess &&
          cudaMalloc(&d_slots, B * 4) == cudaSuccess &&
          cudaMalloc(&d_lens, B * 4) == cudaSuccess, "w8 mqa alloc");
    CHECK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(d_k, h_kv.data(), h_kv.size(), cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(d_v, h_kv.data(), h_kv.size(), cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(d_ks, h_sc.data(), h_sc.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(d_vs, h_sc.data(), h_sc.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(d_pt, h_pt.data(), h_pt.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(d_slots, h_slots.data(), B * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(d_lens, h_lens.data(), B * 4, cudaMemcpyHostToDevice, st) == cudaSuccess, "w8 mqa h2d");

    const float sc = 1.0f / std::sqrt(float(D));
    // Reference: two 4-row passes
    launch_nope_mqa_decode_batch(d_q, d_k, d_v, d_ks, d_vs, d_pt, d_slots, d_lens,
                                 nullptr, nullptr, d_ref, 4u, NP, H, D, PT, 0u, sc, true, st, 1u);
    launch_nope_mqa_decode_batch(d_q + 4u * H * D, d_k, d_v, d_ks, d_vs, d_pt, d_slots + 4u, d_lens + 4u,
                                 nullptr, nullptr, d_ref + 4u * H * D, 4u, NP, H, D, PT, 0u, sc, true, st, 1u);
    // Wave 8 single-pass dense 8-row Linear8
    launch_nope_mqa_decode_batch(d_q, d_k, d_v, d_ks, d_vs, d_pt, d_slots, d_lens,
                                 nullptr, nullptr, d_out, 8u, NP, H, D, PT, 0u, sc, true, st, 1u);
    std::vector<uint16_t> ref_h(h_q.size()), out_h(h_q.size());
    CHECK(cudaStreamSynchronize(st) == cudaSuccess &&
          cudaMemcpy(ref_h.data(), d_ref, ref_h.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(out_h.data(), d_out, out_h.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess, "w8 mqa d2h");
    CHECK(std::memcmp(ref_h.data(), out_h.data(), ref_h.size() * 2) == 0,
          "Wave 8 fused dense Linear8 MQA diverged from 4+4 reference!");

    if (bench) {
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int mode : {0, 1, 1, 0}) {
            auto run = [&]() {
                if (mode == 0) {
                    launch_nope_mqa_decode_batch(d_q, d_k, d_v, d_ks, d_vs, d_pt, d_slots, d_lens, nullptr, nullptr, d_ref, 4u, NP, H, D, PT, 0u, sc, true, st, 1u);
                    launch_nope_mqa_decode_batch(d_q + 4u * H * D, d_k, d_v, d_ks, d_vs, d_pt, d_slots + 4u, d_lens + 4u, nullptr, nullptr, d_ref + 4u * H * D, 4u, NP, H, D, PT, 0u, sc, true, st, 1u);
                } else {
                    launch_nope_mqa_decode_batch(d_q, d_k, d_v, d_ks, d_vs, d_pt, d_slots, d_lens, nullptr, nullptr, d_out, 8u, NP, H, D, PT, 0u, sc, true, st, 1u);
                }
            };
            for (int w = 0; w < 20; ++w) run();
            cudaEventRecord(e0, st);
            for (int r = 0; r < 200; ++r) run();
            cudaEventRecord(e1, st); cudaEventSynchronize(e1);
            float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
            std::printf("[BENCH-W8] dense_linear8_mqa seq=%u %s: %.2f us\n", SEQ, mode ? "fused-8row" : "split-4+4", ms * 1000.f / 200.f);
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    cudaFree(d_q); cudaFree(d_ref); cudaFree(d_out); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_pt); cudaFree(d_slots); cudaFree(d_lens);
    cudaStreamDestroy(st);
    std::puts("[PASS] Wave 8 fused dense Linear8 MQA (B=8, reversed pages) 0-ULP bytewise exact");
    return 0;
}

static int run_wave7_tests(bool bench = false) {
    CHECK(check_hybrid_arbiter_and_fork() == 0, "Wave 7 hybrid arbiter & adaptive fork");
    CHECK(check_single_read_dense_t58(bench) == 0, "Wave 7 single-read T=5..8 BF16 & MXFP8");
    CHECK(check_single_read_moe_t58(bench) == 0, "Wave 7 single-read T=5..8 routed MoE MXFP4");
    CHECK(check_fused_q2_top32(false, 65536u) == 0, "Q2 prefix control");
    CHECK(check_fused_q2_top32(bench, m5_df::V) == 0, "full-vocabulary fused Q2 screen + top32");
    CHECK(check_wave8_dense_linear8_mqa(bench) == 0, "Wave 8 fused dense Linear8 MQA");
    return 0;
}

} // namespace wave7_test_helper
