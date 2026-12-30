#pragma once

#include "test_m5_df_kernels.cuh"
#include "m5_df_linear.cuh"
#include <type_traits>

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
        if (rows == 8) {
            auto* dp = mem.make<DraftParams>(1);
            CHECK(dp, "joint head metadata");
            dp->mtp_hidden = value;
            for (bool tree : {false, true}) {
                dp->tree = tree;
                body_norm<NormSource::Final><<<rows-1,256>>>(value, nullptr, delta, base, b, gamma, rb, dp);
                CHECK(cudaDeviceSynchronize() == cudaSuccess, "joint final norm");
                for (unsigned i = 0; i < rows-1; ++i)
                    CHECK(same(rb+i*H, i == (tree ? 4u : 0u) ? value : ra+i*H, H),
                          "only the MTP row bypasses DF2 normalization");
            }
        }
        // Wave 11 dmtp-seed: FinalSkip1 skips both anchor (row 0) and MTP-1 seed (row 1).
        sparkles::m5::launch_rmsnorm_bf16(a + 2 * H, gamma, ra, rows - 2, H, 1.e-6f, nullptr);
        body_norm<NormSource::FinalSkip1><<<rows-2,256>>>(value, nullptr, delta, base, b, gamma, rb);
        CHECK(cudaDeviceSynchronize() == cudaSuccess && same(ra, rb, (rows - 2) * H),
              "dmtp-seed FinalSkip1 RMSNorm skips rows 0..1 and packs rows 2..rows-1");
        swiglu<<<dim3(I / 256, Block),256>>>(gate, ra);
        swiglu8<<<dim3(I / 1024, rows),128>>>(gate, rb);
        CHECK(cudaDeviceSynchronize() == cudaSuccess && same(ra, rb, rows * I), "vectorized SwiGLU");
    }

    // Wave 11 dmtp-inject: row 1 loads T1_mtp embedding instead of Mask token.
    {
        auto* dp = mem.make<DraftParams>(1);
        auto* t1_dev = mem.make<int32_t>(1);
        CHECK(dp && t1_dev, "dmtp-inject fixture buffers");
        *t1_dev = 77;
        fill(table + 77 * H, H, 2.5e-4f);
        dp->t1_mtp_dev = t1_dev;
        dp->dmtp_inject = true;
        embeddings<<<Block,256>>>(table, anchor, a, dp);
        sparkles::m5::launch_rmsnorm_bf16(a, gamma, ra, Block, H, 1.e-6f, nullptr);
        body_norm<NormSource::Embedding><<<Block,256>>>(table, anchor, nullptr, nullptr, b, gamma, rb, dp);
        CHECK(cudaDeviceSynchronize() == cudaSuccess &&
              same(a, table + (*anchor) * H, H) &&
              same(a + H, table + 77 * H, H) &&
              same(a + 2 * H, table + Mask * H, H) &&
              same(a, b, Block * H) && same(ra, rb, Block * H),
              "dmtp-inject embedding & fused first RMSNorm mismatch");
    }

    // Compare the folded consumers with explicit FP32 -> BF16 reductions.
    // Avoid values already representable in BF16 so early rounding is visible.
    constexpr unsigned stride = attn_detail::Stride;
    auto* sums = mem.make<float>(3 * Block * stride);
    auto* post = mem.make<bf>(Block * Delta);
    auto* ctx = mem.make<Context>(1);
    CHECK(sums && post && ctx, "folded projection buffers");
    *ctx = Context{13, 4099, 0};
    for (unsigned j = 0; j < 3 * Block * stride; ++j) {
        rng = rng * 1664525u + 1013904223u;
        sums[j] = float(int(rng >> 8) - (1 << 23)) * 1.7e-7f;
    }
    for (unsigned rows : {8u, Block}) {
        std::fill_n(post, Block * Delta, bf(-99.f));
        gate_detail::reduce_splitk<4><<<rows * Delta / 1024,256>>>(sums, delta, rows * Delta);
        conv_pre8<<<dim3(H / 1024, rows),128>>>(value, delta, base, ra);
        conv_pre8_split4<<<dim3(H / 1024, rows),128>>>(value, sums, post, base, rb);
        CHECK(cudaDeviceSynchronize() == cudaSuccess && same(ra, rb, rows * H),
              "folded delta projection and pre-convolution");
        for (unsigned t = 0; t < rows; ++t) {
            unsigned off = t * Delta + Delta / 2;
            CHECK(same(delta + off, post + off, Delta / 2), "post-convolution coefficients");
            for (unsigned g = 0; g < Delta / 2; ++g)
                CHECK(float(post[t * Delta + g]) == -99.f, "private pre-convolution tap stored globally");
        }
        for (bool rope : {false, true}) {
            std::fill_n(rb, Block * stride, bf(-99.f));
            gate_detail::reduce_splitk<3><<<Block * stride / 1024,256>>>(sums, ra, Block * stride);
            attn_detail::norm_qk<false><<<dim3(Block, (Q + KV) / 8),256>>>(
                ra, gamma, gamma + D, ctx, rope, rows, nullptr);
            attn_detail::norm_qk<true><<<dim3(Block, (Q + 2 * KV) / 8),256>>>(
                rb, gamma, gamma + D, ctx, rope, rows, sums);
            CHECK(cudaDeviceSynchronize() == cudaSuccess, "folded QKV projection");
            for (unsigned t = 0; t < Block; ++t) {
                unsigned first = t < rows ? 0 : H;
                CHECK(same(ra + t * stride + first, rb + t * stride + first, stride - first),
                      "folded Q/K normalization or V rounding mismatch");
                for (unsigned j = 0; j < first; ++j)
                    CHECK(float(rb[t * stride + j]) == -99.f, "unused final query overwritten");
            }
        }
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
    // Exercise the long-K scale stripes and all four down-projection
    // partitions independently. With every nibble set to E2M1 +1 and a
    // one-hot input, the expected answer is the chosen scale itself.
    constexpr unsigned channels = 128;
    auto* codes = mem.make<uint8_t>(channels * I / 2);
    auto* scales = mem.make<uint8_t>(channels * I / 16);
    auto* partial = mem.make<float>(4 * Block * channels);
    CHECK(codes && scales && partial, "long-K scale fixture");
    std::memset(codes, 0x22, channels * I / 2);
    auto mantissa = [](unsigned r, unsigned group) {
        return (r + 3u * (r / 8) + group + 5u * (group / 16)) & 7u;
    };
    auto check_stripes = [&](auto k_tag, auto split_tag, auto warp_tag) {
        constexpr unsigned k = decltype(k_tag)::value;
        constexpr unsigned parts = decltype(split_tag)::value;
        constexpr unsigned warps = decltype(warp_tag)::value;
        for (unsigned r = 0; r < channels; ++r)
            for (unsigned j = 0; j < k / 16; ++j)
                scales[r * (k / 16) + j] = uint8_t(0x38 + mantissa(r, j));
        auto column = [](unsigned t) { return (t % parts) * (k / parts) + (197 * t + 255) % (k / parts); };
        std::fill_n(gate, Block * k, bf(0.f));
        for (unsigned t = 0; t < Block; ++t) gate[t * k + column(t)] = bf(1.f);
        gate_detail::stripe_scales<<<channels / 16,256,k,eng->stream>>>(scales, k);
        for (unsigned rows : {8u, Block}) {
            const dim3 grid(channels / (warps * 16), parts);
            if (rows == 8)
                gate_detail::project_splitk<8, parts, warps><<<grid,warps*32,0,eng->stream>>>(
                    gate, codes, scales, 1.f, channels, k, partial);
            else
                gate_detail::project_splitk<16, parts, warps><<<grid,warps*32,0,eng->stream>>>(
                    gate, codes, scales, 1.f, channels, k, partial);
            gate_detail::reduce_splitk<parts><<<rows * channels / 1024,256,0,eng->stream>>>(partial, rb, rows * channels);
            CHECK(cudaStreamSynchronize(eng->stream) == cudaSuccess, "split projection");
            for (unsigned t = 0; t < rows; ++t)
                for (unsigned r = 0; r < channels; ++r) {
                    const float expected = 1.f + mantissa(r, column(t) / 16) * 0.125f;
                    CHECK(float(rb[t * channels + r]) == expected, "striped projection scale mismatch");
                    for (unsigned j = 0; j < parts; ++j)
                        CHECK(partial[(j * rows + t) * channels + r] == (j == t % parts ? expected : 0.f),
                              "wrong K partition");
                }
        }
        return 0;
    };
    using Two = std::integral_constant<unsigned, 2>;
    using Three = std::integral_constant<unsigned, 3>;
    using Four = std::integral_constant<unsigned, 4>;
    CHECK(check_stripes(std::integral_constant<unsigned, I>{}, Four{}, Four{}) == 0, "down schedule");
    CHECK(check_stripes(std::integral_constant<unsigned, H>{}, Four{}, Two{}) == 0, "delta schedule");
    CHECK(check_stripes(std::integral_constant<unsigned, H>{}, Three{}, Four{}) == 0, "QKV and O schedule");
    std::printf("[PASS] DFlash-2 fused proposal body, folded split-K & dmtp-seed/inject kernels match scalar references\n");
    return 0;
}
