#pragma once

// Wave 6 0-ULP parity tests & RTX microbenchmarks:
//   1. Fused GDP WY v4 MXFP8 epilogue + prepacked gdp_out_proj (single-item + ragged multi-item)
//   2. Dual-packed fc1_latent_proj (wide_write_pack) + in-place packed fc2_latent_proj
//   3. B >= 2 fused MoE acc_f32 -> BF16 -> RMSNorm768 (T = 4, 16, 32)

#include "m5_engine_internal.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace wave6_test_helper {
using namespace sparkles::m5;

static inline uint64_t w6_rng(uint64_t& s) {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return s * 2685821657736338717ULL;
}

static inline uint16_t w6_f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float w6_randf(uint64_t& s, float scale) {
    return (static_cast<float>(w6_rng(s) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

static int check_gdp_packed_parity(bool bench) {
    constexpr uint32_t H = 3072u;
    constexpr uint32_t NH = 24u, DK = 128u, DV = 64u, CK = 4u, HH = 3u;
    constexpr uint32_t VDIM = NH * DV;   // 1536
    constexpr uint32_t KDIM = NH * DK;   // 3072
    constexpr uint32_t CDIM = 3u * VDIM + 4u * KDIM; // 16896
    constexpr uint32_t IDIM = VDIM + CDIM + 4u * NH; // 18528
    constexpr float EPS = 1e-5f;

    const uint32_t maxT = bench ? 8192u : 1024u;
    uint64_t seed = 0x6a09e667f3bcc909ULL;

    std::vector<uint16_t> h_proj((size_t)maxT * IDIM);
    std::vector<uint16_t> h_cw((size_t)CDIM * CK);
    std::vector<float>    h_alog(NH), h_dt(NH);
    std::vector<uint16_t> h_nw(VDIM);
    std::vector<uint16_t> h_cstate((size_t)CDIM * (CK - 1u));
    std::vector<float>    h_sstate((size_t)NH * DK * DV);
    std::vector<uint8_t>  h_w_data((size_t)H * VDIM);
    std::vector<uint8_t>  h_w_sf((size_t)H * (VDIM / 32u));

    for (size_t i = 0; i < h_proj.size(); ++i) h_proj[i] = w6_f2bf(w6_randf(seed, 0.35f));
    for (size_t i = 0; i < h_cw.size(); ++i)   h_cw[i]   = w6_f2bf(w6_randf(seed, 0.25f));
    for (uint32_t i = 0; i < NH; ++i) { h_alog[i] = -0.5f + w6_randf(seed, 0.3f); h_dt[i] = w6_randf(seed, 0.4f); }
    for (size_t i = 0; i < h_nw.size(); ++i)   h_nw[i]   = w6_f2bf(0.75f + w6_randf(seed, 0.25f));
    for (size_t i = 0; i < h_cstate.size(); ++i) h_cstate[i] = w6_f2bf(w6_randf(seed, 0.2f));
    for (size_t i = 0; i < h_sstate.size(); ++i) h_sstate[i] = w6_randf(seed, 0.05f);
    for (size_t i = 0; i < h_w_data.size(); ++i) h_w_data[i] = static_cast<uint8_t>((w6_rng(seed) & 0x7Fu) & 0x77u);
    for (size_t i = 0; i < h_w_sf.size(); ++i)   h_w_sf[i]   = static_cast<uint8_t>(125u + (w6_rng(seed) & 3u));

    cudaStream_t st = nullptr;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);

    __nv_bfloat16 *d_proj = nullptr, *d_cw = nullptr, *d_nw = nullptr;
    __nv_bfloat16 *d_cs0 = nullptr, *d_cs1 = nullptr;
    __nv_bfloat16 *d_tmp0 = nullptr, *d_tmp1 = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
    float *d_alog = nullptr, *d_dt = nullptr, *d_ss0 = nullptr, *d_ss1 = nullptr;
    uint8_t *d_wd = nullptr, *d_ws = nullptr;

    auto ok = [&](cudaError_t e) { return e == cudaSuccess; };
    bool alloc_ok =
        ok(cudaMalloc(&d_proj, h_proj.size() * 2)) &&
        ok(cudaMalloc(&d_cw,   h_cw.size() * 2)) &&
        ok(cudaMalloc(&d_alog, h_alog.size() * 4)) &&
        ok(cudaMalloc(&d_dt,   h_dt.size() * 4)) &&
        ok(cudaMalloc(&d_nw,   h_nw.size() * 2)) &&
        ok(cudaMalloc(&d_cs0,  h_cstate.size() * 2)) &&
        ok(cudaMalloc(&d_cs1,  h_cstate.size() * 2)) &&
        ok(cudaMalloc(&d_ss0,  h_sstate.size() * 4)) &&
        ok(cudaMalloc(&d_ss1,  h_sstate.size() * 4)) &&
        ok(cudaMalloc(&d_tmp0, (size_t)maxT * VDIM * 2)) &&
        ok(cudaMalloc(&d_tmp1, (size_t)maxT * VDIM * 2)) &&
        ok(cudaMalloc(&d_y0,   (size_t)maxT * H * 2)) &&
        ok(cudaMalloc(&d_y1,   (size_t)maxT * H * 2)) &&
        ok(cudaMalloc(&d_wd,   h_w_data.size())) &&
        ok(cudaMalloc(&d_ws,   h_w_sf.size()));
    if (!alloc_ok) return 1;

    cudaMemcpyAsync(d_proj, h_proj.data(), h_proj.size() * 2, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_cw,   h_cw.data(),   h_cw.size() * 2,   cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_alog, h_alog.data(), h_alog.size() * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_dt,   h_dt.data(),   h_dt.size() * 4,   cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_nw,   h_nw.data(),   h_nw.size() * 2,   cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_wd,   h_w_data.data(), h_w_data.size(), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_ws,   h_w_sf.data(),   h_w_sf.size(),   cudaMemcpyHostToDevice, st);

    M5LinearWeight W{};
    W.format = M5_WEIGHT_MXFP8;
    W.rows = H; W.cols = VDIM;
    W.data = d_wd; W.scale = d_ws;

    const uint32_t widths[] = {64u, 65u, 128u, 1024u};
    for (uint32_t T : widths) {
        cudaMemcpyAsync(d_cs0, h_cstate.data(), h_cstate.size() * 2, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_cs1, h_cstate.data(), h_cstate.size() * 2, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_ss0, h_sstate.data(), h_sstate.size() * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_ss1, h_sstate.data(), h_sstate.size() * 4, cudaMemcpyHostToDevice, st);

        // Unfused reference
        launch_gdp_prefill(d_proj, d_cw, d_alog, d_dt, d_nw, d_cs0, d_ss0, d_tmp0,
                           T, NH, DK, DV, CK, HH, EPS, false, 0.f, st);
        launch_linear_bf16(d_tmp0, W, d_y0, T, false, st);

        // Fused MXFP8 epilogue + prepacked gdp_out_proj
        if (!m5_prefill_tc_ready_for_prepacked(W, d_tmp1, d_y1, T, st)) {
            std::fprintf(stderr, "[Wave6 GDP] preflight ready_for_prepacked returned false at T=%u\n", T);
            return 1;
        }
        bool packed = false;
        launch_gdp_prefill(d_proj, d_cw, d_alog, d_dt, d_nw, d_cs1, d_ss1, d_tmp1,
                           T, NH, DK, DV, CK, HH, EPS, false, 0.f, st, &packed);
        if (!packed) {
            std::fprintf(stderr, "[Wave6 GDP] packed_for_out was false at T=%u\n", T);
            return 1;
        }
        if (!try_launch_linear_bf16_prefill_tc(d_tmp1, W, d_y1, T, false, st, 0.f,
                                               reinterpret_cast<uint8_t*>(d_tmp1))) {
            std::fprintf(stderr, "[Wave6 GDP] prepacked gdp_out_proj returned false at T=%u\n", T);
            return 1;
        }
        cudaStreamSynchronize(st);

        std::vector<uint16_t> y0((size_t)T * H), y1((size_t)T * H);
        std::vector<uint16_t> c0(h_cstate.size()), c1(h_cstate.size());
        std::vector<float>    s0(h_sstate.size()), s1(h_sstate.size());
        cudaMemcpy(y0.data(), d_y0, y0.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(y1.data(), d_y1, y1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(c0.data(), d_cs0, c0.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(c1.data(), d_cs1, c1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(s0.data(), d_ss0, s0.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s1.data(), d_ss1, s1.size() * 4, cudaMemcpyDeviceToHost);

        size_t y_diff = 0, c_diff = 0, s_diff = 0;
        for (size_t i = 0; i < y0.size(); ++i) if (y0[i] != y1[i]) ++y_diff;
        for (size_t i = 0; i < c0.size(); ++i) if (c0[i] != c1[i]) ++c_diff;
        for (size_t i = 0; i < s0.size(); ++i) if (std::memcmp(&s0[i], &s1[i], 4) != 0) ++s_diff;
        if (y_diff || c_diff || s_diff) {
            std::fprintf(stderr, "[Wave6 GDP] T=%u mismatch: y_diff=%zu c_diff=%zu s_diff=%zu\n",
                         T, y_diff, c_diff, s_diff);
            return 1;
        }
    }

    // Multi-item ragged superbatch pack check (L0=64, L1=80 -> T_total=144)
    {
        const uint32_t L0 = 64u, L1 = 80u, TT = L0 + L1;
        cudaMemcpyAsync(d_cs0, h_cstate.data(), h_cstate.size() * 2, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_ss0, h_sstate.data(), h_sstate.size() * 4, cudaMemcpyHostToDevice, st);
        launch_gdp_prefill(d_proj, d_cw, d_alog, d_dt, d_nw, d_cs0, d_ss0, d_tmp0,
                           L0, NH, DK, DV, CK, HH, EPS, false, 0.f, st);
        cudaMemcpyAsync(d_cs0, h_cstate.data(), h_cstate.size() * 2, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_ss0, h_sstate.data(), h_sstate.size() * 4, cudaMemcpyHostToDevice, st);
        launch_gdp_prefill(d_proj + (size_t)L0 * IDIM, d_cw, d_alog, d_dt, d_nw, d_cs0, d_ss0,
                           d_tmp0 + (size_t)L0 * VDIM, L1, NH, DK, DV, CK, HH, EPS, false, 0.f, st);
        launch_linear_bf16(d_tmp0, W, d_y0, TT, false, st);

        bool p0 = false, p1 = false;
        cudaMemcpyAsync(d_cs1, h_cstate.data(), h_cstate.size() * 2, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_ss1, h_sstate.data(), h_sstate.size() * 4, cudaMemcpyHostToDevice, st);
        launch_gdp_prefill(d_proj, d_cw, d_alog, d_dt, d_nw, d_cs1, d_ss1, d_tmp1,
                           L0, NH, DK, DV, CK, HH, EPS, false, 0.f, st, &p0, 0u, TT);
        cudaMemcpyAsync(d_cs1, h_cstate.data(), h_cstate.size() * 2, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_ss1, h_sstate.data(), h_sstate.size() * 4, cudaMemcpyHostToDevice, st);
        launch_gdp_prefill(d_proj + (size_t)L0 * IDIM, d_cw, d_alog, d_dt, d_nw, d_cs1, d_ss1, d_tmp1,
                           L1, NH, DK, DV, CK, HH, EPS, false, 0.f, st, &p1, L0, TT);
        if (!p0 || !p1 || !try_launch_linear_bf16_prefill_tc(d_tmp1, W, d_y1, TT, false, st, 0.f,
                                                             reinterpret_cast<uint8_t*>(d_tmp1))) {
            std::fprintf(stderr, "[Wave6 GDP ragged] packed dispatch failed\n");
            return 1;
        }
        cudaStreamSynchronize(st);
        std::vector<uint16_t> y0((size_t)TT * H), y1((size_t)TT * H);
        cudaMemcpy(y0.data(), d_y0, y0.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(y1.data(), d_y1, y1.size() * 2, cudaMemcpyDeviceToHost);
        if (y0 != y1) {
            std::fprintf(stderr, "[Wave6 GDP ragged] mismatch!\n");
            return 1;
        }
    }
    std::printf("[Wave6 GDP MXFP8] 0-ULP bit-exact across T=64,65,128,1024 + ragged(64+80) PASS\n");

    if (bench) {
        const uint32_t T = 8192u;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        // Pre-warm immutable WSF for fair timing
        m5_prefill_register_immutable_wsf(d_wd, W.scale, W.rows, W.cols, false, st);
        cudaStreamSynchronize(st);

        auto time_ms = [&](bool fused) -> float {
            std::vector<float> times;
            for (int it = 0; it < 20; ++it) {
                cudaEventRecord(e0, st);
                if (fused) {
                    bool pk = false;
                    launch_gdp_prefill(d_proj, d_cw, d_alog, d_dt, d_nw, d_cs1, d_ss1, d_tmp1,
                                       T, NH, DK, DV, CK, HH, EPS, false, 0.f, st, &pk);
                    try_launch_linear_bf16_prefill_tc(d_tmp1, W, d_y1, T, false, st, 0.f,
                                                      reinterpret_cast<uint8_t*>(d_tmp1));
                } else {
                    launch_gdp_prefill(d_proj, d_cw, d_alog, d_dt, d_nw, d_cs0, d_ss0, d_tmp0,
                                       T, NH, DK, DV, CK, HH, EPS, false, 0.f, st);
                    launch_linear_bf16(d_tmp0, W, d_y0, T, false, st);
                }
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms = 0.f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (it >= 5) times.push_back(ms);
            }
            std::sort(times.begin(), times.end());
            return times[times.size() / 2];
        };
        const float ms_unfused = time_ms(false);
        const float ms_fused   = time_ms(true);
        std::printf("[Bench Wave6 GDP+out_proj T=8192] unfused=%.3f ms  fused=%.3f ms  delta=%.3f ms/L (32L=%.2f ms)\n",
                    ms_unfused, ms_fused, ms_unfused - ms_fused, 32.0f * (ms_unfused - ms_fused));
        m5_prefill_unregister_wsf_owner(d_wd);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    cudaFree(d_proj); cudaFree(d_cw); cudaFree(d_alog); cudaFree(d_dt); cudaFree(d_nw);
    cudaFree(d_cs0); cudaFree(d_cs1); cudaFree(d_ss0); cudaFree(d_ss1);
    cudaFree(d_tmp0); cudaFree(d_tmp1); cudaFree(d_y0); cudaFree(d_y1);
    cudaFree(d_wd); cudaFree(d_ws);
    cudaStreamDestroy(st);
    return 0;
}

static int check_fc1_fc2_and_b2_norm_parity(bool bench) {
    constexpr uint32_t H = 3072u, R = 3u, D = 768u, I = 4096u, E = 16u, K = 6u;
    constexpr float EPS = 1e-5f, CLAMP = 7.0f;
    const uint32_t maxT = bench ? 8192u : 512u;
    uint64_t seed = 0xbb67ae8584caa73bULL;

    std::vector<uint16_t> h_streams((size_t)maxT * R * H);
    std::vector<uint16_t> h_upd((size_t)maxT * H);
    std::vector<uint16_t> h_nw_a(H), h_nw_b(H), h_fc2_nw(D);
    std::vector<float>    h_wl(R, 0.2f), h_rl(R, -1.0f), h_ra(R, 0.1f), h_rb(R, -0.3f);
    std::vector<uint8_t>  h_fc1_d((size_t)D * H), h_fc1_s((size_t)D * (H / 32u));
    std::vector<uint8_t>  h_fc2_d((size_t)H * D), h_fc2_s((size_t)H * (D / 32u));

    for (size_t i = 0; i < h_streams.size(); ++i) h_streams[i] = w6_f2bf(w6_randf(seed, 0.5f));
    for (size_t i = 0; i < h_upd.size(); ++i)     h_upd[i]     = w6_f2bf(w6_randf(seed, 0.4f));
    for (size_t i = 0; i < H; ++i) { h_nw_a[i] = w6_f2bf(0.9f + w6_randf(seed, 0.2f)); h_nw_b[i] = w6_f2bf(0.8f + w6_randf(seed, 0.2f)); }
    for (size_t i = 0; i < D; ++i) h_fc2_nw[i] = w6_f2bf(0.9f + w6_randf(seed, 0.2f));
    for (size_t i = 0; i < h_fc1_d.size(); ++i) h_fc1_d[i] = static_cast<uint8_t>((w6_rng(seed) & 0x7Fu) & 0x77u);
    for (size_t i = 0; i < h_fc1_s.size(); ++i) h_fc1_s[i] = static_cast<uint8_t>(125u + (w6_rng(seed) & 3u));
    for (size_t i = 0; i < h_fc2_d.size(); ++i) h_fc2_d[i] = static_cast<uint8_t>((w6_rng(seed) & 0x7Fu) & 0x77u);
    for (size_t i = 0; i < h_fc2_s.size(); ++i) h_fc2_s[i] = static_cast<uint8_t>(125u + (w6_rng(seed) & 3u));

    // MXFP4 experts (E=16, D=768, I=4096, col-major down)
    const size_t ex_el = (size_t)E * D * I;
    std::vector<uint8_t> h_up(ex_el / 2u), h_up_s(ex_el / 32u), h_dn(ex_el / 2u), h_dn_s(ex_el / 32u);
    for (size_t i = 0; i < h_up.size(); ++i)   h_up[i]   = static_cast<uint8_t>(w6_rng(seed));
    for (size_t i = 0; i < h_up_s.size(); ++i) h_up_s[i] = static_cast<uint8_t>(124u + (w6_rng(seed) & 3u));
    for (size_t i = 0; i < h_dn.size(); ++i)   h_dn[i]   = static_cast<uint8_t>(w6_rng(seed));
    for (size_t i = 0; i < h_dn_s.size(); ++i) h_dn_s[i] = static_cast<uint8_t>(124u + (w6_rng(seed) & 3u));

    std::vector<int32_t> h_ids((size_t)maxT * K);
    std::vector<float>   h_tw((size_t)maxT * K);
    for (uint32_t t = 0; t < maxT; ++t) {
        for (uint32_t k = 0; k < K; ++k) {
            h_ids[(size_t)t * K + k] = static_cast<int32_t>((t * 3u + k * 2u) % E);
            h_tw[(size_t)t * K + k]  = 1.0f / (float)K;
        }
    }

    cudaStream_t st = nullptr;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);

    __nv_bfloat16 *d_s0 = nullptr, *d_s1 = nullptr, *d_upd = nullptr;
    __nv_bfloat16 *d_nwa = nullptr, *d_nwb = nullptr, *d_fc2_nw = nullptr;
    __nv_bfloat16 *d_ra0 = nullptr, *d_ra1 = nullptr;
    __nv_bfloat16 *d_lat_in0 = nullptr, *d_lat_in1 = nullptr;
    __nv_bfloat16 *d_lat_out0 = nullptr, *d_lat_out1 = nullptr;
    __nv_bfloat16 *d_mid = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
    uint8_t *d_pk_x0 = nullptr, *d_pk_x1 = nullptr, *d_pk_a = nullptr;
    uint8_t *d_fc1_d = nullptr, *d_fc1_s = nullptr, *d_fc2_d = nullptr, *d_fc2_s = nullptr;
    uint8_t *d_up = nullptr, *d_up_s = nullptr, *d_dn = nullptr, *d_dn_s = nullptr;
    float *d_wl = nullptr, *d_rl = nullptr, *d_rla = nullptr, *d_rlb = nullptr, *d_acc = nullptr, *d_tw = nullptr;
    int32_t *d_ids = nullptr;

    const size_t pk_h_bytes = (size_t)maxT * H + (size_t)(H / 128u) * maxT * 4u + 1024u;
    const size_t mid_bytes  = std::max(pk_h_bytes, (size_t)maxT * K * I * 2u);
    auto ok = [&](cudaError_t e) { return e == cudaSuccess; };
    bool alloc_ok =
        ok(cudaMalloc(&d_s0, h_streams.size() * 2)) && ok(cudaMalloc(&d_s1, h_streams.size() * 2)) &&
        ok(cudaMalloc(&d_upd, h_upd.size() * 2)) &&
        ok(cudaMalloc(&d_nwa, H * 2)) && ok(cudaMalloc(&d_nwb, H * 2)) && ok(cudaMalloc(&d_fc2_nw, D * 2)) &&
        ok(cudaMalloc(&d_wl, R * 4)) && ok(cudaMalloc(&d_rl, R * 4)) &&
        ok(cudaMalloc(&d_rla, R * 4)) && ok(cudaMalloc(&d_rlb, R * 4)) &&
        ok(cudaMalloc(&d_ra0, (size_t)maxT * H * 2)) && ok(cudaMalloc(&d_ra1, (size_t)maxT * H * 2)) &&
        ok(cudaMalloc(&d_pk_x0, pk_h_bytes)) && ok(cudaMalloc(&d_pk_x1, pk_h_bytes)) &&
        ok(cudaMalloc(&d_pk_a, pk_h_bytes)) &&
        ok(cudaMalloc(&d_lat_in0, (size_t)maxT * D * 2)) && ok(cudaMalloc(&d_lat_in1, (size_t)maxT * D * 2)) &&
        ok(cudaMalloc(&d_lat_out0, (size_t)maxT * D * 2)) && ok(cudaMalloc(&d_lat_out1, (size_t)maxT * D * 2)) &&
        ok(cudaMalloc(&d_mid, mid_bytes)) && ok(cudaMalloc(&d_acc, (size_t)maxT * D * 4)) &&
        ok(cudaMalloc(&d_y0, (size_t)maxT * H * 2)) && ok(cudaMalloc(&d_y1, (size_t)maxT * H * 2)) &&
        ok(cudaMalloc(&d_fc1_d, h_fc1_d.size())) && ok(cudaMalloc(&d_fc1_s, h_fc1_s.size())) &&
        ok(cudaMalloc(&d_fc2_d, h_fc2_d.size())) && ok(cudaMalloc(&d_fc2_s, h_fc2_s.size())) &&
        ok(cudaMalloc(&d_up, h_up.size())) && ok(cudaMalloc(&d_up_s, h_up_s.size())) &&
        ok(cudaMalloc(&d_dn, h_dn.size())) && ok(cudaMalloc(&d_dn_s, h_dn_s.size())) &&
        ok(cudaMalloc(&d_ids, h_ids.size() * 4)) && ok(cudaMalloc(&d_tw, h_tw.size() * 4));
    if (!alloc_ok) return 1;

    cudaMemcpyAsync(d_upd, h_upd.data(), h_upd.size() * 2, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_nwa, h_nw_a.data(), H * 2, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_nwb, h_nw_b.data(), H * 2, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_fc2_nw, h_fc2_nw.data(), D * 2, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_wl, h_wl.data(), R * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_rl, h_rl.data(), R * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_rla, h_ra.data(), R * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_rlb, h_rb.data(), R * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_fc1_d, h_fc1_d.data(), h_fc1_d.size(), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_fc1_s, h_fc1_s.data(), h_fc1_s.size(), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_fc2_d, h_fc2_d.data(), h_fc2_d.size(), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_fc2_s, h_fc2_s.data(), h_fc2_s.size(), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_up, h_up.data(), h_up.size(), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_up_s, h_up_s.data(), h_up_s.size(), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_dn, h_dn.data(), h_dn.size(), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_dn_s, h_dn_s.data(), h_dn_s.size(), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_tw, h_tw.data(), h_tw.size() * 4, cudaMemcpyHostToDevice, st);

    M5LinearWeight W_fc1{M5_WEIGHT_MXFP8, D, H, d_fc1_d, d_fc1_s, nullptr};
    M5LinearWeight W_fc2{M5_WEIGHT_MXFP8, H, D, d_fc2_d, d_fc2_s, nullptr};
    M5ExpertWeights ex{};
    ex.format = M5_WEIGHT_MXFP4;
    ex.n_experts = E; ex.latent_dim = D; ex.inter_dim = I;
    ex.up_data = d_up; ex.up_scale = d_up_s;
    ex.down_data = d_dn; ex.down_scale = d_dn_s;
    ex.down_col_major = true;

    // 2a. Dual-packed fc1 + in-place packed fc2 parity across T = 64, 128, 512
    for (uint32_t T : {64u, 128u, 512u}) {
        cudaMemcpyAsync(d_s0, h_streams.data(), (size_t)T * R * H * 2, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_s1, h_streams.data(), (size_t)T * R * H * 2, cudaMemcpyHostToDevice, st);

        // Unfused fc1
        launch_nano_wide_write_pack(d_s0, d_upd, d_wl, d_rl, 0.5f, d_rlb, d_nwb, d_pk_x0,
                                    T, EPS, st, nullptr, d_rla, d_nwa, d_ra0, nullptr);
        launch_linear_bf16(d_ra0, W_fc1, d_lat_in0, T, false, st);

        // Dual-packed fc1
        launch_nano_wide_write_pack(d_s1, d_upd, d_wl, d_rl, 0.5f, d_rlb, d_nwb, d_pk_x1,
                                    T, EPS, st, nullptr, d_rla, d_nwa, d_ra1, d_pk_a);
        if (!try_launch_linear_bf16_prefill_tc(d_ra1, W_fc1, d_lat_in1, T, false, st, 0.f, d_pk_a)) {
            std::fprintf(stderr, "[Wave6 FC1] prepacked fc1 failed at T=%u\n", T);
            return 1;
        }

        // Unfused fc2
        if (!try_launch_m5_routed_experts_mxfp4_prefill_tc_ex(
                d_lat_in0, ex, d_ids, d_tw, d_lat_out0, d_mid, d_acc,
                T, K, CLAMP, d_fc2_nw, EPS, st, false)) {
            std::fprintf(stderr, "[Wave6 FC2] unfused prefill_tc_ex failed at T=%u\n", T);
            return 1;
        }
        launch_linear_bf16(d_lat_out0, W_fc2, d_y0, T, false, st);

        // In-place packed fc2
        if (!try_launch_m5_routed_experts_mxfp4_prefill_tc_ex(
                d_lat_in1, ex, d_ids, d_tw, d_lat_out1, d_mid, d_acc,
                T, K, CLAMP, d_fc2_nw, EPS, st, true)) {
            std::fprintf(stderr, "[Wave6 FC2] packed prefill_tc_ex failed at T=%u\n", T);
            return 1;
        }
        if (!try_launch_linear_bf16_prefill_tc(d_lat_out1, W_fc2, d_y1, T, false, st, 0.f,
                                               reinterpret_cast<uint8_t*>(d_lat_out1))) {
            std::fprintf(stderr, "[Wave6 FC2] prepacked fc2 failed at T=%u\n", T);
            return 1;
        }
        cudaStreamSynchronize(st);

        std::vector<uint16_t> l0((size_t)T * D), l1((size_t)T * D);
        std::vector<uint16_t> y0((size_t)T * H), y1((size_t)T * H);
        cudaMemcpy(l0.data(), d_lat_in0, l0.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(l1.data(), d_lat_in1, l1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(y0.data(), d_y0, y0.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(y1.data(), d_y1, y1.size() * 2, cudaMemcpyDeviceToHost);
        if (l0 != l1 || y0 != y1) {
            std::fprintf(stderr, "[Wave6 FC1/FC2] mismatch at T=%u (fc1_eq=%d fc2_eq=%d)\n",
                         T, (int)(l0 == l1), (int)(y0 == y1));
            return 1;
        }
    }
    std::printf("[Wave6 FC1+FC2 MXFP8] 0-ULP bit-exact across T=64,128,512 PASS\n");

    // 3. B >= 2 fused MoE acc_f32 -> BF16 -> RMSNorm768 parity at T = 4, 16, 32
    for (uint32_t T : {4u, 16u, 32u}) {
        launch_m5_routed_experts(d_lat_in0, ex, d_ids, d_tw, d_lat_out0, d_mid, d_acc,
                                 T, K, CLAMP, st, nullptr, 0.f);
        launch_rmsnorm_bf16(d_lat_out0, d_fc2_nw, d_lat_out0, T, D, EPS, st);

        const bool fused = launch_m5_routed_experts(d_lat_in0, ex, d_ids, d_tw, d_lat_out1, d_mid, d_acc,
                                                    T, K, CLAMP, st, d_fc2_nw, EPS);
        if (!fused) {
            std::fprintf(stderr, "[Wave6 B>=2 MoE+Norm] expected fused=true at T=%u\n", T);
            return 1;
        }
        cudaStreamSynchronize(st);
        std::vector<uint16_t> o0((size_t)T * D), o1((size_t)T * D);
        cudaMemcpy(o0.data(), d_lat_out0, o0.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o1.data(), d_lat_out1, o1.size() * 2, cudaMemcpyDeviceToHost);
        if (o0 != o1) {
            std::fprintf(stderr, "[Wave6 B>=2 MoE+Norm] mismatch at T=%u\n", T);
            return 1;
        }
    }
    std::printf("[Wave6 B>=2 MoE acc+RMSNorm768] 0-ULP bit-exact across T=4,16,32 PASS\n");

    if (bench) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        m5_prefill_register_immutable_wsf(d_fc1_d, W_fc1.scale, W_fc1.rows, W_fc1.cols, false, st);
        m5_prefill_register_immutable_wsf(d_fc2_d, W_fc2.scale, W_fc2.rows, W_fc2.cols, false, st);
        cudaStreamSynchronize(st);

        auto bench_fn = [&](auto&& fn) -> float {
            std::vector<float> times;
            for (int it = 0; it < 20; ++it) {
                cudaEventRecord(e0, st);
                fn();
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float ms = 0.f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (it >= 5) times.push_back(ms);
            }
            std::sort(times.begin(), times.end());
            return times[times.size() / 2];
        };

        const uint32_t T = 8192u;
        cudaMemcpyAsync(d_s0, h_streams.data(), (size_t)T * R * H * 2, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(d_s1, h_streams.data(), (size_t)T * R * H * 2, cudaMemcpyHostToDevice, st);
        launch_nano_wide_write_pack(d_s0, d_upd, d_wl, d_rl, 0.5f, d_rlb, d_nwb, d_pk_x0,
                                    T, EPS, st, nullptr, d_rla, d_nwa, d_ra0, nullptr);
        launch_linear_bf16(d_ra0, W_fc1, d_lat_in0, T, false, st);
        cudaStreamSynchronize(st);

        auto bench_pair = [&](auto&& fn_u, auto&& fn_f, float& out_u, float& out_f) {
            cudaEvent_t em;
            cudaEventCreate(&em);
            std::vector<float> tu, tf;
            for (int it = 0; it < 20; ++it) {
                cudaEventRecord(e0, st); fn_u();
                cudaEventRecord(em, st); fn_f();
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                float mu = 0.f, mf = 0.f;
                cudaEventElapsedTime(&mu, e0, em);
                cudaEventElapsedTime(&mf, em, e1);
                if (it >= 5) { tu.push_back(mu); tf.push_back(mf); }
            }
            cudaEventDestroy(em);
            std::sort(tu.begin(), tu.end());
            std::sort(tf.begin(), tf.end());
            out_u = tu[tu.size() / 2];
            out_f = tf[tf.size() / 2];
        };
        float fc1_u = 0.f, fc1_f = 0.f, fc2_u = 0.f, fc2_f = 0.f;
        bench_pair(
            [&]() {
                launch_nano_wide_write_pack(d_s0, d_upd, d_wl, d_rl, 0.5f, d_rlb, d_nwb, d_pk_x0,
                                            T, EPS, st, nullptr, d_rla, d_nwa, d_ra0, nullptr);
                launch_linear_bf16(d_ra0, W_fc1, d_lat_in1, T, false, st);
            },
            [&]() {
                launch_nano_wide_write_pack(d_s1, d_upd, d_wl, d_rl, 0.5f, d_rlb, d_nwb, d_pk_x1,
                                            T, EPS, st, nullptr, d_rla, d_nwa, d_ra1, d_pk_a);
                try_launch_linear_bf16_prefill_tc(d_ra1, W_fc1, d_lat_in1, T, false, st, 0.f, d_pk_a);
            }, fc1_u, fc1_f);
        bench_pair(
            [&]() {
                try_launch_m5_routed_experts_mxfp4_prefill_tc_ex(
                    d_lat_in0, ex, d_ids, d_tw, d_lat_out0, d_mid, d_acc, T, K, CLAMP, d_fc2_nw, EPS, st, false);
                launch_linear_bf16(d_lat_out0, W_fc2, d_y0, T, false, st);
            },
            [&]() {
                try_launch_m5_routed_experts_mxfp4_prefill_tc_ex(
                    d_lat_in0, ex, d_ids, d_tw, d_lat_out1, d_mid, d_acc, T, K, CLAMP, d_fc2_nw, EPS, st, true);
                try_launch_linear_bf16_prefill_tc(d_lat_out1, W_fc2, d_y1, T, false, st, 0.f,
                                                  reinterpret_cast<uint8_t*>(d_lat_out1));
            }, fc2_u, fc2_f);
        std::printf("[Bench Wave6 WW+FC1 T=8192] unfused=%.3f ms  fused=%.3f ms  delta=%.3f ms/L (28L=%.2f ms)\n",
                    fc1_u, fc1_f, fc1_u - fc1_f, 28.0f * (fc1_u - fc1_f));
        std::printf("[Bench Wave6 MoE+FC2 T=8192] unfused=%.3f ms  fused=%.3f ms  delta=%.3f ms/L (28L=%.2f ms)\n",
                    fc2_u, fc2_f, fc2_u - fc2_f, 28.0f * (fc2_u - fc2_f));

        for (uint32_t bt : {16u, 32u}) {
            const float m_u = bench_fn([&]() {
                launch_m5_routed_experts(d_lat_in0, ex, d_ids, d_tw, d_lat_out0, d_mid, d_acc,
                                         bt, K, CLAMP, st, nullptr, 0.f);
                launch_rmsnorm_bf16(d_lat_out0, d_fc2_nw, d_lat_out0, bt, D, EPS, st);
            });
            const float m_f = bench_fn([&]() {
                launch_m5_routed_experts(d_lat_in0, ex, d_ids, d_tw, d_lat_out1, d_mid, d_acc,
                                         bt, K, CLAMP, st, d_fc2_nw, EPS);
            });
            std::printf("[Bench Wave6 B>=2 MoE+Norm T=%u] unfused=%.3f ms  fused=%.3f ms  delta=%.3f ms/L (28L=%.2f ms)\n",
                        bt, m_u, m_f, m_u - m_f, 28.0f * (m_u - m_f));
        }

        m5_prefill_unregister_wsf_owner(d_fc1_d);
        m5_prefill_unregister_wsf_owner(d_fc2_d);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    cudaFree(d_s0); cudaFree(d_s1); cudaFree(d_upd);
    cudaFree(d_nwa); cudaFree(d_nwb); cudaFree(d_fc2_nw);
    cudaFree(d_wl); cudaFree(d_rl); cudaFree(d_rla); cudaFree(d_rlb);
    cudaFree(d_ra0); cudaFree(d_ra1); cudaFree(d_pk_x0); cudaFree(d_pk_x1); cudaFree(d_pk_a);
    cudaFree(d_lat_in0); cudaFree(d_lat_in1); cudaFree(d_lat_out0); cudaFree(d_lat_out1);
    cudaFree(d_mid); cudaFree(d_acc); cudaFree(d_y0); cudaFree(d_y1);
    cudaFree(d_fc1_d); cudaFree(d_fc1_s); cudaFree(d_fc2_d); cudaFree(d_fc2_s);
    cudaFree(d_up); cudaFree(d_up_s); cudaFree(d_dn); cudaFree(d_dn_s);
    cudaFree(d_ids); cudaFree(d_tw);
    cudaStreamDestroy(st);
    return 0;
}

static int run_wave6_tests(bool bench = false) {
    if (check_gdp_packed_parity(bench) != 0) return 1;
    if (check_fc1_fc2_and_b2_norm_parity(bench) != 0) return 1;
    return 0;
}

} /* namespace wave6_test_helper */
