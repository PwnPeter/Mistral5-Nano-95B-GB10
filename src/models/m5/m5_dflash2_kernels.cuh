#pragma once
// Wave 2 DFlash-2 device kernels shared by m5_dflash2.cu and tests/test_m5_dflash2_attn.cu.
//
// GQA-shared split-K draft attention. Wave 1 ran one 4-warp CTA per (block row, query head), so
// every KV row was re-read 16 rows x 3 heads = 48 times per layer: ~3.2 GB per draft on the four
// 4096-window layers and ~20 GB at 100K on the full-attention layer 4 (the 100K C1 collapse).
// Here one CTA owns ALL 48 queries (16 block rows x 3 heads) of one KV head and one key chunk,
// so each KV row is read once per draft and the context is split across CTAs (FlashDecoding).
// Drafter-only: none of this touches target logits, verification stays exact.
#include "m5_dflash2.h"

#include <cuda_bf16.h>
#include <math_constants.h>
#include <cstddef>
#include <cstdint>

namespace m5_df {
namespace kern {
using bf = __nv_bfloat16;
constexpr unsigned MaxB = 8;
constexpr unsigned KVWidth = KV * D, Pair = 2 * KVWidth, QKV = H + Pair;
constexpr unsigned Group = Q / KV, QB = Block * Group, AttnWarps = 8, QPW = QB / AttnWarps;
static_assert(Q % KV == 0 && QB % AttnWarps == 0 && D == 128, "DFlash-2 attention tiling");

struct Batch {
    unsigned slot[MaxB], begin[MaxB], pos[MaxB];
    size_t stride;
};

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

// grid (KV, splits, B), 256 threads. Writes unnormalized partials:
//   part[((b*KV + g)*splits + s)*QB + qi][D], stat[...][2] = {running max, running sum}.
// Query qi = r*Group + (h % Group) for block row r and query head h = g*Group + (qi % Group).
__global__ void __launch_bounds__(256) attention_split(const bf* __restrict__ cache, const bf* __restrict__ noise,
                                                       float* __restrict__ part, float* __restrict__ stat,
                                                       const __grid_constant__ Batch batch, unsigned layer,
                                                       unsigned splits) {
    const unsigned g = blockIdx.x, s = blockIdx.y, b = blockIdx.z;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const bool sliding = layer + 1u < L;
    const unsigned end = batch.pos[b], begin = batch.begin[b];
    const unsigned lo = attn_first(sliding, begin, end);
    const unsigned total = end - lo + Block;
    const unsigned chunk = (total + splits - 1u) / splits;
    const unsigned k0 = lo + s * chunk;
    const unsigned k1 = min(k0 + chunk, end + Block);
    const bf* base = cache + (batch.stride * batch.slot[b] + size_t(layer) * Window) * Pair + g * D;
    const bf* block = noise + size_t(b) * Block * QKV + H + g * D;

    float q[QPW][4], acc[QPW][4], m[QPW], l[QPW];
    unsigned first[QPW];
    #pragma unroll
    for (unsigned i = 0; i < QPW; ++i) {
        const unsigned qi = warp * QPW + i, r = qi / Group, h = g * Group + qi % Group;
        const bf* qrow = noise + (size_t(b) * Block + r) * QKV + h * D;
        #pragma unroll
        for (unsigned d = 0; d < 4; ++d) {
            q[i][d] = __bfloat162float(qrow[lane + 32u * d]) * 0.08838834764831845f;
            acc[i][d] = 0.f;
        }
        first[i] = attn_first(sliding, begin, end + r);
        m[i] = -CUDART_INF_F;
        l[i] = 0.f;
    }
    for (unsigned j = k0; j < k1; ++j) {
        const bf* k = j < end ? base + size_t(sliding ? j % Window : j) * Pair
                              : block + size_t(j - end) * QKV;
        float kk[4], vv[4];
        #pragma unroll
        for (unsigned d = 0; d < 4; ++d) {
            kk[d] = __bfloat162float(k[lane + 32u * d]);
            vv[d] = __bfloat162float(k[KVWidth + lane + 32u * d]);
        }
        #pragma unroll
        for (unsigned i = 0; i < QPW; ++i) {
            if (j < first[i]) continue; // warp-uniform: sliding window lower edge of this row
            float dot = q[i][0] * kk[0];
            dot = fmaf(q[i][1], kk[1], dot);
            dot = fmaf(q[i][2], kk[2], dot);
            dot = fmaf(q[i][3], kk[3], dot);
            dot = warp_sum(dot);
            const float mn = fmaxf(m[i], dot);
            const float corr = __expf(m[i] - mn), p = __expf(dot - mn);
            l[i] = fmaf(l[i], corr, p);
            #pragma unroll
            for (unsigned d = 0; d < 4; ++d) acc[i][d] = fmaf(p, vv[d], acc[i][d] * corr);
            m[i] = mn;
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < QPW; ++i) {
        const size_t o = ((size_t(b) * KV + g) * splits + s) * QB + warp * QPW + i;
        #pragma unroll
        for (unsigned d = 0; d < 4; ++d) part[o * D + lane + 32u * d] = acc[i][d];
        if (!lane) {
            stat[2 * o] = m[i];
            stat[2 * o + 1] = l[i];
        }
    }
}

// grid (Q, Block, B), D threads. Exact log-sum-exp merge of the split partials.
__global__ void __launch_bounds__(128) attention_combine(const float* __restrict__ part,
                                                         const float* __restrict__ stat,
                                                         bf* __restrict__ out, unsigned splits) {
    const unsigned h = blockIdx.x, r = blockIdx.y, b = blockIdx.z, d = threadIdx.x;
    const unsigned g = h / Group, qi = r * Group + h % Group;
    const size_t o0 = (size_t(b) * KV + g) * splits * QB + qi;
    float mx = -CUDART_INF_F;
    for (unsigned s = 0; s < splits; ++s) mx = fmaxf(mx, stat[2 * (o0 + size_t(s) * QB)]);
    float z = 0.f, v = 0.f;
    for (unsigned s = 0; s < splits; ++s) {
        const size_t o = o0 + size_t(s) * QB;
        const float ms = stat[2 * o];
        if (ms == -CUDART_INF_F) continue; // empty split (or fully masked rows)
        const float w = __expf(ms - mx);
        z = fmaf(stat[2 * o + 1], w, z);
        v = fmaf(part[o * D + d], w, v);
    }
    out[(size_t(b) * Block + r) * H + h * D + d] = __float2bfloat16(z > 0.f ? v / z : 0.f);
}

// Pre-RMSNorm block readout x = sum_k sigmoid(read_logit[k]) * streams[t, k, :] (opt-in tap mode).
__global__ void wide_readout(const void* __restrict__ streams, const float* __restrict__ logit,
                             bf* __restrict__ taps, unsigned R, bool fp32, size_t tap_stride) {
    const unsigned t = blockIdx.x;
    const unsigned n = R < 4u ? R : 4u;
    float w[4] = {0.f, 0.f, 0.f, 0.f};
    for (unsigned k = 0; k < n; ++k) w[k] = 1.f / (1.f + __expf(-logit[k]));
    for (unsigned c = threadIdx.x; c < H; c += blockDim.x) {
        float x = 0.f;
        for (unsigned k = 0; k < n; ++k) {
            const size_t idx = (size_t(t) * R + k) * H + c;
            const float v = fp32 ? static_cast<const float*>(streams)[idx]
                                 : __bfloat162float(static_cast<const bf*>(streams)[idx]);
            x = fmaf(w[k], v, x);
        }
        taps[size_t(t) * tap_stride + c] = __float2bfloat16(x);
    }
}
} // namespace kern
} // namespace m5_df
