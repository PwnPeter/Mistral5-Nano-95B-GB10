#pragma once

#include "core/lm_head_q2.cuh"

namespace m5_df {
// Draft only. Unlike the target, top32 consumes the complete score array
// and never reads global maxima, NaN masks or the fallback flags. Keep the
// exact same 16x8x16 MMA order and affine half2 unpack as the shared head.
template<unsigned Capacity, unsigned Threads>
static __global__ void __launch_bounds__(Threads) draft_screen(
        const uint32_t* __restrict__ codes, const __half2* __restrict__ meta,
        const __half* __restrict__ x, const float* __restrict__ scales,
        float* __restrict__ logits, unsigned rows, unsigned vocab) {
    using namespace sparkles::sm121;
    using namespace sparkles::sm121::lm_head_q2::detail;
    constexpr unsigned Width = 3072, Stride = Width / 4;
    static_assert(Capacity == 4 || Capacity == 8);
    __shared__ uint2 panel[Capacity][Stride];
    const unsigned tid = threadIdx.x, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    // Cache all 12 K slices once. After this barrier each warp advances
    // independently. Padded token columns never reach the output.
    for (unsigned j = tid; j < Capacity * Stride; j += Threads) {
        const unsigned tok = j / Stride, c = j % Stride;
        panel[tok][c ^ ((tok & 3u) << 2) ^ ((c >> 4) & 3u)] =
            tok < rows ? reinterpret_cast<const uint2*>(x)[j] : make_uint2(0, 0);
    }
    const unsigned i = t * 2;
    const float s0 = i < rows ? scales[i] : 0.f;
    const float s1 = i + 1 < rows ? scales[i + 1] : 0.f;
    const unsigned tok = g % Capacity;
    const unsigned swizzle = ((tok & 3u) << 2) ^ t;
    const uint64_t policy = l2_evict_first_policy();
    __syncthreads();
    for (unsigned rt = (blockIdx.x * Threads + tid) >> 5; rt < vocab / 16; rt += gridDim.x * (Threads / 32)) {
        float a = 0.f, b = 0.f, c = 0.f, d = 0.f;
        #pragma unroll 1
        for (unsigned k = 0; k < Width; k += 256) {
            uint4 lo, hi;
            ld_evict_first_256b_u8(codes + rt * Width + k + lane * 8, policy, lo, hi);
            const uint4 m = ld_evict_first_u4(reinterpret_cast<const uint32_t*>(meta) +
                (rt * Width + k) / 2 + lane * 4, policy);
            auto group = [&](unsigned w0, unsigned w1, unsigned m0, unsigned m1, unsigned base) {
                unsigned sc0, mn0, sc1, mn1;
                unpack_meta_h2(m0, sc0, mn0);
                unpack_meta_h2(m1, sc1, mn1);
                #pragma unroll
                for (unsigned half = 0; half < 2; ++half) {
                    const unsigned x0 = w0 >> (half * 8), x1 = w1 >> (half * 8);
                    const unsigned col = t * 16 + base + half * 2;
                    const uint2 p = panel[tok][k / 4 + (col ^ swizzle)];
                    const uint2 q = panel[tok][k / 4 + ((col + 1) ^ swizzle)];
                    mma_m16n8k16_f16_f32(a, b, c, d, q2_extract_w_h2<0>(x0, sc0, mn0),
                        q2_extract_w_h2<0>(x1, sc1, mn1), q2_extract_w_h2<1>(x0, sc0, mn0),
                        q2_extract_w_h2<1>(x1, sc1, mn1), p.x, p.y);
                    mma_m16n8k16_f16_f32(a, b, c, d, q2_extract_w_h2<2>(x0, sc0, mn0),
                        q2_extract_w_h2<2>(x1, sc1, mn1), q2_extract_w_h2<3>(x0, sc0, mn0),
                        q2_extract_w_h2<3>(x1, sc1, mn1), q.x, q.y);
                }
            };
            group(lo.x, hi.x, m.x, m.z, 0);
            group(lo.y, hi.y, m.x, m.z, 4);
            group(lo.z, hi.z, m.y, m.w, 8);
            group(lo.w, hi.w, m.y, m.w, 12);
        }
        const unsigned off = i * vocab + rt * 16 + g;
        if (i < rows) {
            logits[off] = a * s0;
            logits[off + 8] = c * s0;
        }
        if (i + 1 < rows) {
            logits[off + vocab] = b * s1;
            logits[off + vocab + 8] = d * s1;
        }
    }
}

inline void launch_draft_screen(const uint32_t* codes, const __half2* meta, const __half* x,
                                const float* scales, float* logits, unsigned rows,
                                unsigned vocab, cudaStream_t st) {
    // At 24/48 KiB per CTA the shared-memory budget permits four/two
    // residents on each of the 48 GB10 SMs.
    if (rows <= 4)
        draft_screen<4, 256><<<192, 256, 0, st>>>(codes, meta, x, scales, logits, rows, vocab);
    else
        draft_screen<8, 256><<<96, 256, 0, st>>>(codes, meta, x, scales, logits, rows, vocab);
}
} // namespace m5_df
