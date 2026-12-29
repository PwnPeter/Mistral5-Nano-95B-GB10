#pragma once

#include "test_m5_df_kernels.cuh"
#include "m5_df_linear.cuh"

// Compare the fused kernels against the original scalar operations, including
// the BF16 residual that survives into the next attention or MLP sublayer.
static int test_m5_df_body() {
    using namespace m5_df;
    using namespace m5_df::detail;
    m5_df_test::Buffers mem;
    auto* table = mem.make<bf>((Mask + 1) * H);
    auto* anchor = mem.make<int32_t>(1);
    auto* gamma = mem.make<bf>(H);
    auto* delta = mem.make<bf>(Block * Delta);
    auto* base = mem.make<bf>(8 * H);
    auto* value = mem.make<bf>(Block * H);
    auto* gate = mem.make<bf>(Block * I * 2);
    auto* a = mem.make<bf>(Block * H);
    auto* b = mem.make<bf>(Block * H);
    auto* ra = mem.make<bf>(Block * I);
    auto* rb = mem.make<bf>(Block * I);
    CHECK(table && anchor && gamma && delta && base && value && gate && a && b && ra && rb, "body buffers");
    uint32_t rng = 43;
    auto fill = [&](bf* p, unsigned n, float scale) {
        for (unsigned i = 0; i < n; ++i) {
            rng = rng * 1664525u + 1013904223u;
            p[i] = bf(float(int(rng >> 16) - 32768) * scale);
        }
    };
    auto same = [](const bf* x, const bf* y, unsigned n) {
        return std::memcmp(x, y, n * sizeof(bf)) == 0;
    };
    *anchor = 39;
    fill(table + *anchor * H, H, 3.e-4f);
    fill(table + Mask * H, H, 4.e-5f);
    fill(gamma, H, 1.e-4f);
    fill(delta, Block * Delta, 2.e-5f);
    fill(base, 8 * H, 3.e-5f);
    fill(value, Block * H, 5.e-4f);
    fill(gate, 2 * Block * I, 2.e-3f);
    for (unsigned rows : {8u, Block}) {
        embeddings<<<Block,256>>>(table, anchor, a);
        sparkles::m5::launch_rmsnorm_bf16(a, gamma, ra, Block, H, 1.e-6f, nullptr);
        body_norm<NormSource::Embedding><<<Block,256>>>(table, anchor, nullptr, nullptr, b, gamma, rb);
        CHECK(cudaDeviceSynchronize() == cudaSuccess && same(a, b, Block * H) && same(ra, rb, Block * H),
              "fused embedding and first RMSNorm");
        grouped_conv<false><<<dim3(H / 256, Block),256>>>(value, delta, base, ra);
        conv_pre8<<<dim3(H / 1024, rows),128>>>(value, delta, base, rb);
        CHECK(cudaDeviceSynchronize() == cudaSuccess && same(ra, rb, rows * H), "vectorized pre-convolution");
        grouped_conv<true><<<dim3(H / 256, Block),256>>>(value, delta, base, a);
        sparkles::m5::launch_rmsnorm_bf16(a, gamma, ra, Block, H, 1.e-6f, nullptr);
        body_norm<NormSource::Post><<<rows,256>>>(value, nullptr, delta, base, b, gamma, rb);
        CHECK(cudaDeviceSynchronize() == cudaSuccess && same(a, b, rows * H) && same(ra, rb, rows * H),
              "fused post-convolution, residual and RMSNorm");
        grouped_conv<true><<<dim3(H / 256, Block),256>>>(value, delta, base, a);
        sparkles::m5::launch_rmsnorm_bf16(a + H, gamma, ra, rows - 1, H, 1.e-6f, nullptr);
        body_norm<NormSource::Final><<<rows-1,256>>>(value, nullptr, delta, base, b, gamma, rb);
        CHECK(cudaDeviceSynchronize() == cudaSuccess && same(ra, rb, (rows - 1) * H),
              "last RMSNorm skips anchor and packs predicted rows");
        swiglu<<<dim3(I / 256, Block),256>>>(gate, ra);
        swiglu8<<<dim3(I / 1024, rows),128>>>(gate, rb);
        CHECK(cudaDeviceSynchronize() == cudaSuccess && same(ra, rb, rows * I), "vectorized SwiGLU");
    }

    // The final layer can stop after row 7. Check both M5 HMMA dispatches
    // (rows above/below 4608) with nonzero, nonsymmetric packed projections.
    std::unique_ptr<M5Engine, decltype(&m5_engine_free)> owner(new M5Engine{}, m5_engine_free);
    auto* eng = owner.get();
    CHECK(cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking) == cudaSuccess, "body stream");
    constexpr unsigned cols = 512, large = 5120;
    auto* src = mem.make<bf>(2 * I * cols);
    CHECK(src, "body weights");
    fill(src, 2 * I * cols, 2.e-5f);
    for (unsigned n : {Delta, H, large}) {
        PackedLinear w;
        CHECK(w.pack(eng, src, n, cols), "body projection pack");
        w.run(value, ra, Block, eng->stream);
        w.run(value, rb, 8, eng->stream);
        CHECK(cudaStreamSynchronize(eng->stream) == cudaSuccess && same(ra, rb, 8 * n),
              "eight-row and sixteen-row draft HMMA prefix");
    }
    // Two independent packs of the same BF16 matrix. Cover the second
    // K tile and both graph widths with all 12,288 gate/up channel pairs.
    PackedLinear original, folded;
    CHECK(original.pack(eng, src, 2 * I, cols) && folded.pack(eng, src, 2 * I, cols, true),
          "gate/up packs");
    CHECK(!folded.slice(0, 64).valid() && !folded.run_fused_gate(value, rb, 7, eng->stream),
          "retiled gate/up is private to the aligned fused kernel");
    for (unsigned rows : {8u, Block}) {
        original.run(value, gate, rows, eng->stream);
        swiglu<<<dim3(I / 256, rows),256,0,eng->stream>>>(gate, ra);
        CHECK(folded.run_fused_gate(value, rb, rows, eng->stream) &&
              cudaStreamSynchronize(eng->stream) == cudaSuccess && same(ra, rb, rows * I),
              "retiled gate/up with fused SwiGLU matches row-major HMMA and scalar SwiGLU");
    }
    std::printf("[PASS] DFlash-2 fused proposal body matches scalar kernels and HMMA prefixes\n");
    return 0;
}
