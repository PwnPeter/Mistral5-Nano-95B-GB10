#pragma once

// Included by test_m5_parity.cu after its BF16 bit helpers and CHECK macro.
#include <cuda_fp8.h>

namespace sparkles::m5 {
bool m5_prefill_register_immutable_wsf(const void*, const uint8_t*, uint32_t, uint32_t, bool, cudaStream_t);
size_t m5_prefill_wsf_owner_bytes(const void*);
void m5_prefill_unregister_wsf_owner(const void*);
}

namespace native_w3_test_helper {

// Reconstruct UE8M0 directly from each 32-value maximum. Use the independent
// host CUDA FP8 conversion and check every packed byte, including signed zeros.
static int check_packed_rows(const __nv_bfloat16* activation, const uint8_t* packed, uint32_t T, uint32_t H) {
    using wave19a_test_helper::bf16_bits_to_f32;
    std::vector<uint16_t> x(T * H);
    std::vector<uint8_t> bytes(x.size() + x.size() / 32u);
    CHECK(cudaMemcpy(x.data(), activation, 2 * x.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
          cudaMemcpy(bytes.data(), packed, bytes.size(), cudaMemcpyDeviceToHost) == cudaSuccess, "read packed rows");
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t c = 0; c < H; c += 32) {
            const size_t base = size_t(t) * H + c;
            float amax = 0.f;
            for (int j = 0; j < 32; ++j)
                amax = std::max(amax, std::fabs(bf16_bits_to_f32(x[base + j])));
            CHECK(std::isfinite(amax), "non-finite BF16 activation");
            int sf = 0;
            float inv = 0.f;
            if (amax > 0.f) {
                sf = 127;
                float scale = 1.f;
                while (amax > 448.f * scale) { ++sf; scale *= 2.f; }
                while (amax <= 224.f * scale) { --sf; scale *= 0.5f; }
                inv = 1.f / scale;
            }
            const size_t ix = x.size() + ((c / 128u) * T + t) * 4u + (c / 32u) % 4u;
            CHECK(bytes[ix] == sf, "transposed UE8M0 activation scale differs");
            for (int j = 0; j < 32; ++j) {
                const float v = bf16_bits_to_f32(x[base + j]) * inv;
                CHECK(bytes[base + j] == __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3),
                      "E4M3 differs from independently packed BF16 activation");
            }
        }
    }
    return 0;
}

// The reference materializes BF16, then invokes the standalone MXFP8 quantizer.
// Compare both the stream update and GEMM result at and across tile boundaries.
static int run_native_shared_parity() {
    using namespace sparkles::m5;
    using bf = __nv_bfloat16;
    constexpr uint32_t H = 3072, R = 3, M = 4096, N = 2048;
    cudaStream_t st{};
    CHECK(cudaStreamCreate(&st) == cudaSuccess, "native prefill stream");
    bf *a, *b, *update, *norm, *tmp, *ref, *got;
    uint8_t *packed, *data, *scale;
    float* coeff;
    const size_t row = H * sizeof(bf);
    CHECK(cudaMalloc(&a, N * R * row) == cudaSuccess && cudaMalloc(&b, N * R * row) == cudaSuccess &&
          cudaMalloc(&update, N * row) == cudaSuccess && cudaMalloc(&norm, row) == cudaSuccess &&
          cudaMalloc(&tmp, N * row) == cudaSuccess && cudaMalloc(&packed, N * row) == cudaSuccess &&
          cudaMalloc(&data, H * M) == cudaSuccess && cudaMalloc(&scale, H * M / 32) == cudaSuccess &&
          cudaMalloc(&ref, N * M * sizeof(bf)) == cudaSuccess && cudaMalloc(&got, N * M * sizeof(bf)) == cudaSuccess &&
          cudaMalloc(&coeff, 9 * sizeof(float)) == cudaSuccess, "native prefill allocation");

    uint64_t seed = 0x5EED1234ULL;
    std::vector<uint16_t> x(N * R * H), u(N * H), w(H);
    std::vector<uint8_t> weights(H * M), scales(H * M / 32);
    auto rand = [&] { return wave19a_test_helper::xorshift64(seed); };
    for (auto& v : x) v = wave19a_test_helper::f32_to_bf16_bits((int(rand() % 501) - 250) / 91.f);
    for (auto& v : u) v = wave19a_test_helper::f32_to_bf16_bits((int(rand() % 301) - 150) / 37.f);
    for (auto& v : w) v = wave19a_test_helper::f32_to_bf16_bits((rand() % 401) / 256.f);
    std::fill(w.begin(), w.begin() + 32, 0); // entire zero scale group
    for (auto& v : weights) v = uint8_t((rand() & 128) | (rand() % 64));
    for (auto& v : scales) v = uint8_t(118 + rand() % 5);
    // A unit-weight dot at k=0/128/256 reinforces sensitivity to split-K.
    // In-order accumulation gives 1. Adding k=0 and k=256 first gives 0
    // after cancellation because (2^25 + 1) rounds back to 2^25 in FP32.
    std::fill(u.begin(), u.begin() + H, 0);
    u[0]   = wave19a_test_helper::f32_to_bf16_bits(0x1p25f);
    u[128] = wave19a_test_helper::f32_to_bf16_bits(-0x1p25f);
    u[256] = wave19a_test_helper::f32_to_bf16_bits(1.f);
    std::fill(weights.begin(), weights.begin() + H, 0x38);
    std::fill(scales.begin(), scales.begin() + H / 32u, 127);
    float coeffs[9] = {0.4f, -0.75f, 0.1f, 0.2f, -0.3f, 0.4f, -0.5f, 0.6f, -0.7f};
    CHECK(cudaMemcpy(update, u.data(), N * row, cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(norm, w.data(), row, cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(data, weights.data(), weights.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(scale, scales.data(), scales.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
          cudaMemcpy(coeff, coeffs, sizeof(coeffs), cudaMemcpyHostToDevice) == cudaSuccess, "upload native inputs");
    M5LinearWeight W{};
    W.format = M5_WEIGHT_MXFP8; W.rows = M; W.cols = H; W.data = data; W.scale = scale;
    // The materialized and fused paths both use this reshaped random weight
    // for the down GEMM. Its transposed scale cache key must include the shape.
    M5LinearWeight down = W;
    down.rows = H;
    down.cols = M;
    auto equal = [](bf* first, bf* second, size_t n) {
        std::vector<uint16_t> original(n), fused(n);
        return cudaMemcpy(original.data(), first, 2 * n, cudaMemcpyDeviceToHost) == cudaSuccess &&
               cudaMemcpy(fused.data(), second, 2 * n, cudaMemcpyDeviceToHost) == cudaSuccess &&
               original == fused && std::any_of(fused.begin(), fused.end(), [](uint16_t v) { return v != 0; });
    };

    // Regression for the Wave 1 shortcut that changed FP32 reduction order.
    // These are also the sizes of the four fidelity prompts (22 appears twice).
    CHECK(!try_launch_linear_bf16_prefill_tc(update, W, got, 63, false, st, 7.f, packed),
          "prepacked input must never bypass the short-prompt dispatch");
    for (uint32_t t : {8u, 16u, 18u, 22u, 28u, 63u}) {
        CHECK(try_launch_linear_bf16_prefill_tc(update, W, ref, t, false, st),
              "short prompt must have a staged BF16 reference");
        launch_linear_bf16(update, W, got, t, false, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess && equal(ref, got, t * M),
              "native short-prompt reduction differs from staged reference");
    }

    CHECK(!try_launch_linear_bf16_prefill_tc(update, W, got, 64, true, st, 7.f, packed, true),
          "packed ReLU2 must reject accumulation");
    CHECK(!try_launch_linear_bf16_prefill_tc(update, W, got, 64, false, st, 0.f, packed, true),
          "packed ReLU2 must require the activation");
    for (uint32_t t : {64u, 65u, 127u, 128u, 131u, 512u, N}) {
        CHECK(cudaMemcpyAsync(a, x.data(), t * R * row, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(b, x.data(), t * R * row, cudaMemcpyHostToDevice, st) == cudaSuccess, "seed streams");
        launch_wide_write_and_read_rmsnorm(a, update, coeff, coeff + 3, 0.07f, coeff + 6, norm, tmp,
                                           nullptr, nullptr, nullptr, t, R, H, 1.e-6f, false, st);
        launch_linear_bf16_relu2(tmp, W, ref, t, 7.f, st);
        // T=65 exercises the transient transpose alongside a prepacked X.
        if (t != 65u) {
            CHECK(m5_prefill_register_immutable_wsf(&W, scale, M, H, false, st) &&
                  m5_prefill_register_immutable_wsf(&W, scale, H, M, false, st),
                  "register native WSF cache");
            const char* cache = std::getenv("SPARKLES_M5_CACHE_WSF");
            if (!cache || !*cache) {
                CHECK(m5_prefill_wsf_owner_bytes(&W) == 2 * scales.size(), "native WSF ownership accounting");
            }
        }
        launch_nano_shared_mxfp8(b, update, coeff, coeff + 3, 0.07f, coeff + 6, norm, packed, t, 1.e-6f, st);
        CHECK(try_launch_linear_bf16_prefill_tc(tmp, W, got, t, false, st, 7.f, packed), "packed TC path");
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "native prefill sync");
        CHECK(check_packed_rows(tmp, packed, t, H) == 0, "packed BF16 activation parity");
        CHECK(equal(a, b, t * R * H), "packed stream update differs");
        CHECK(equal(ref, got, t * M), "packed RMSNorm + MXFP8 ReLU2 differs");
        launch_wide_read_rmsnorm(b, coeff + 6, norm, got, t, R, H, 1.e-6f, false, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess && equal(tmp, got, t * H),
              "read-only recovery after a packed dispatch miss differs");

        // Reuse a and b for the routed contribution. The reference materializes
        // all 4096 BF16 ReLU² outputs, then packs them inside the down launcher.
        CHECK(cudaMemcpyAsync(a, update, t * row, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(b, update, t * row, cudaMemcpyDeviceToDevice, st) == cudaSuccess,
              "seed native accumulation");
        launch_linear_bf16(ref, down, a, t, true, st);
        CHECK(cudaMemsetAsync(tmp, 0x7f, t * row, st) == cudaSuccess &&
              cudaMemsetAsync(got, 0x7f, t * M * sizeof(bf), st) == cudaSuccess,
              "poison stale BF16 inputs");
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "native down reference sync");
        const bool capture = t == 131u || t == N;
        if (capture) {
            CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) == cudaSuccess, "capture shared pair");
        }
        auto* const mid = reinterpret_cast<uint8_t*>(got);
        CHECK(try_launch_linear_bf16_prefill_tc(tmp, W, got, t, false, st, 7.f, packed, true),
              "pack clamped ReLU2 epilogue");
        CHECK(try_launch_linear_bf16_prefill_tc(got, down, b, t, true, st, 0.f, mid),
              "consume packed ReLU2 epilogue");
        if (capture) {
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess &&
                  cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess &&
                  cudaGraphLaunch(exec, st) == cudaSuccess, "replay shared pair");
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
        }
        CHECK(cudaStreamSynchronize(st) == cudaSuccess, "native shared pair sync");
        CHECK(check_packed_rows(ref, mid, t, M) == 0, "packed ReLU2 activation parity");
        CHECK(equal(a, b, t * H), "packed ReLU2 + accumulated down GEMM differs");
        m5_prefill_unregister_wsf_owner(&W);
        CHECK(m5_prefill_wsf_owner_bytes(&W) == 0, "native WSF cache leak");
    }
    cudaFree(a); cudaFree(b); cudaFree(update); cudaFree(norm); cudaFree(tmp); cudaFree(ref); cudaFree(got);
    cudaFree(packed); cudaFree(data); cudaFree(scale); cudaFree(coeff);
    cudaStreamDestroy(st);
    std::puts("[PASS] Nano shared RMSNorm, ReLU2 pack and accumulated MXFP8 prefill parity");
    return 0;
}

} // namespace native_w3_test_helper

static int m5_native_w3_tests() {
    return native_w3_test_helper::run_native_shared_parity();
}
