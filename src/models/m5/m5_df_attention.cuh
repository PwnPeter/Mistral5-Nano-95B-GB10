#pragma once

// C1 DFlash-2 attention. This cache belongs exclusively to the proposer.
// Tensor layout in each cache row is [K0..K7, V0..V7], D E4M3 values per head.
#include "m5_dflash2.h"
#include "m5_common.cuh"
#include "core/sm121_primitives.cuh"

#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include <math_constants.h>

namespace m5_df {

// Patched on the engine stream before graph replay. Only [begin,pos) is valid,
// even if a restored slot has other pages mapped at the same absolute indices.
struct Context {
    unsigned begin, pos;
    size_t base;  // start of this slot, in KV rows
};

constexpr size_t KvRowBytes = 2 * KV * D;
constexpr unsigned MaxAttnSplits = 128;
constexpr size_t AttnScratchFloats = size_t(MaxAttnSplits) * Block * Q * (D + 2);

inline unsigned fp8_attn_splits(unsigned valid_prefix_rows) {
    return valid_prefix_rows <= 1024 ? 8 : valid_prefix_rows <= 8192 ? 32 : MaxAttnSplits;
}

// Both the standalone epilogue and convolution must round *after*
// adding the FP32 partials in increasing split order.
template<unsigned SplitK>
__device__ __forceinline__ uint2 reduced_bf16x4(const float* partial, unsigned idx, unsigned total) {
    float4 acc = *reinterpret_cast<const float4*>(partial + idx);
    #pragma unroll
    for (unsigned s = 1; s < SplitK; ++s) {
        const float4 v = *reinterpret_cast<const float4*>(partial + size_t(s) * total + idx);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    return sparkles::sm121::pack_bf16x4(acc);
}

namespace attn_detail {
using bf = __nv_bfloat16;
using sparkles::sm121::mma_m16n8k16_f16_f32;
constexpr unsigned Width = KV * D;
constexpr unsigned Stride = H + 2 * Width;
constexpr unsigned Gqa = Q / KV;
static_assert(D == 128 && Block == 16 && Gqa == 3 && Q * D == H);
static_assert(MaxAttnSplits <= D);

// A warp owns a head and both coordinates of two half-split NeoX pairs per lane.
__device__ __forceinline__ void normalize_values(const bf* w, unsigned pos, bool rope,
                                                 float (&y)[4]) {
    const unsigned lane = threadIdx.x % 32;
    float ss = 0;
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        ss = fmaf(y[i], y[i], ss);
    }
    const float inv = rsqrtf(sparkles::sm121::warp_sum(ss) * (1.f / D) + 1.e-6f);
    #pragma unroll
    for (unsigned i = 0; i < 2; ++i) {
        const unsigned j = lane + 32 * i;
        float a = y[i] * inv * float(w[j]), b = y[i + 2] * inv * float(w[j + D / 2]);
        if (rope) {
            float s, c;
            sincosf(float(pos) * exp2f(-13.28771237955f * (float(j) / 64.f)), &s, &c);
            const float aa = a * c - b * s;
            b = b * c + a * s;
            a = aa;
        }
        y[i] = a;
        y[i + 2] = b;
    }
}

static __global__ void install(const bf* src, const bf* kn, uint8_t* cache, size_t layer_base,
                               unsigned first, bool sliding) {
    const unsigned pos = first + blockIdx.x, head = threadIdx.x / 32;
    const bf* x = src + size_t(blockIdx.x) * (2 * Width) + head * D;
    uint8_t* y = cache + (layer_base + (sliding ? pos % Window : pos)) * KvRowBytes + head * D;
    float k[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) k[i] = float(x[threadIdx.x % 32 + 32 * i]);
    normalize_values(kn, pos, sliding, k);
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned j = (threadIdx.x % 32) + 32 * i;
        y[j] = sparkles::sm121::dev_float_to_e4m3_rn(k[i]);
        y[Width + j] = sparkles::sm121::dev_float_to_e4m3_rn(float(x[Width + j]));
    }
}

// A split projection has not written noise yet. Materialize V directly
// and keep rounded Q/K in registers through RMSNorm and optional RoPE.
template<bool Split>
static __global__ void norm_qk(bf* noise, const bf* qn, const bf* kn, const Context* ctx,
                               bool rope, unsigned query_rows, const float* partial) {
    const unsigned h = blockIdx.y * 8 + threadIdx.x / 32;
    // A short final layer still needs the entire bidirectional K/V block.
    if (blockIdx.x >= query_rows && h < Q) return;
    constexpr unsigned plane = Block * Stride;
    const unsigned first = blockIdx.x * Stride + h * D + threadIdx.x % 32;
    float y[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned j = first + 32 * i;
        if constexpr (Split) {
            float sum = partial[j] + partial[plane + j];
            sum += partial[2 * plane + j];
            y[i] = float(bf(sum));
        } else {
            y[i] = float(noise[j]);
        }
    }
    if (h < Q + KV)
        normalize_values(h < Q ? qn : kn, ctx->pos + blockIdx.x, rope, y);
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) noise[first + 32 * i] = bf(y[i]);
}

// A single partition calculation keeps the producer, merge, and host checks in
// agreement when only a suffix is available after restoring a target snapshot.
struct Partition {
    unsigned first, tiles, active;
    __host__ __device__ unsigned boundary(unsigned split) const { return (tiles * split) / active; }
};

__host__ __device__ inline Partition partition(const Context& ctx, bool sliding, unsigned splits) {
    unsigned rows = ctx.pos > ctx.begin ? ctx.pos - ctx.begin : 0;
    if (sliding && rows >= Window) rows = Window - 1;
    const unsigned tiles = 1 + (rows + Block - 1) / Block;
    return {ctx.pos - rows, tiles, tiles < splits ? tiles : splits};
}

__host__ __device__ inline bool visible(unsigned pos, unsigned row, unsigned key, bool sliding) {
    return key < pos && (!sliding || pos + row - key < Window);
}

__device__ __forceinline__ uint32_t pack_pair(float x, float y) {
    const __half2 v = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t load_pair(const bf* p) {
    const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
    return pack_pair(v.x, v.y);
}

__device__ __forceinline__ uint32_t unpack_pair(uint16_t x) {
    // All finite E4M3 values are exactly representable in half, including subnormals.
    const __half2_raw v = __nv_cvt_fp8x2_to_halfraw2(x, __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template<bool Transpose>
__device__ __forceinline__ uint4 load_tile(const uint4* src) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(src));
    uint4 b;
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "r"(addr) : "memory");
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "r"(addr) : "memory");
    }
    return b;
}

// Split the sequence along 16-key tile boundaries. Tile zero is the independent
// noise block. Three warps reuse each cache tile across 3 heads x 16 queries.
// The packed half fragments feed both tensor-core products with FP32 accumulators.
template<bool Sliding, unsigned QueryRows = Block>
static __global__ void __launch_bounds__(Gqa * 32) partial(
    const uint8_t* cache, const bf* noise, const Context* d_ctx, unsigned layer, float* scratch) {
    static_assert(QueryRows == Block || (!Sliding && QueryRows == 8));
    constexpr unsigned Halves = QueryRows / 8;
    const Context ctx = *d_ctx;
    const Partition part = partition(ctx, Sliding, gridDim.x);
    const unsigned split = blockIdx.x;
    if (split >= part.active) return;
    const unsigned lo = part.boundary(split), hi = part.boundary(split + 1);
    const unsigned kh = blockIdx.y, h = kh * Gqa + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32, qr = lane / 4, col = (lane % 4) * 2;
    const size_t layer_base = ctx.base + layer * Window;
    const bf* q = noise + qr * Stride + h * D + col;

    uint4 query[D / 16];
    #pragma unroll
    for (unsigned k = 0; k < D / 16; ++k) {
        const bf* a = q + 16 * k;
        // The two eight-query halves are independent MMA rows. Masking the
        // upper half changes neither the order of the dot product nor the
        // keys seen by the lower half.
        query[k] = make_uint4(load_pair(a), Halves == 2 ? load_pair(a + 8 * Stride) : 0u,
                              load_pair(a + 8), Halves == 2 ? load_pair(a + 8 * Stride + 8) : 0u);
    }
    __shared__ uint4 kv[2][Block][D / 8 + 1];  // 16-byte pad rotates banks between rows
    float out[D / 8][4] = {};
    float maximum[2] = {-FLT_MAX, -FLT_MAX}, sum[2] = {};
    for (unsigned t = lo; t < hi; ++t) {
        const unsigned start = t ? part.first + (t - 1) * Block : 0;
        if (t == 0) {
            #pragma unroll
            for (unsigned j = threadIdx.x; j < Block * 32; j += Gqa * 32) {
                const unsigned r = j / 32, v = (j / 16) % 2, c = j % 16;
                const bf* p = noise + r * Stride + H + v * Width + kh * D + c * 8;
                kv[v][r][c] = make_uint4(load_pair(p), load_pair(p + 2), load_pair(p + 4), load_pair(p + 6));
            }
        } else {
            // Issue all vector loads before unpacking. Zero-fill the last
            // tile without touching an uncommitted (possibly unmapped) row.
            constexpr unsigned N = (Block * 16 + Gqa * 32 - 1) / (Gqa * 32);
            uint4 bytes[N] = {};
            #pragma unroll
            for (unsigned i = 0; i < N; ++i) {
                const unsigned j = threadIdx.x + i * Gqa * 32, r = j / 16;
                if (r < Block && start + r < ctx.pos) {
                    const unsigned idx = Sliding ? (start + r) % Window : start + r;
                    const unsigned off = ((j / 8) % 2) * Width + kh * D + (j % 8) * 16;
                    bytes[i] = *reinterpret_cast<const uint4*>(cache + (layer_base + idx) * KvRowBytes + off);
                }
            }
            #pragma unroll
            for (unsigned i = 0; i < N; ++i) {
                const unsigned j = threadIdx.x + i * Gqa * 32, r = j / 16;
                if (r < Block) {
                    uint4* dst = &kv[(j / 8) % 2][r][(j % 8) * 2];
                    const uint4 b = bytes[i];
                    dst[0] = make_uint4(unpack_pair(b.x), unpack_pair(b.x >> 16),
                                        unpack_pair(b.y), unpack_pair(b.y >> 16));
                    dst[1] = make_uint4(unpack_pair(b.z), unpack_pair(b.z >> 16),
                                        unpack_pair(b.w), unpack_pair(b.w >> 16));
                }
            }
        }
        __syncthreads();

        float s[2][4] = {};
        #pragma unroll
        for (unsigned k = 0; k < D / 16; ++k) {
            const uint4 a = query[k];
            const uint4 b = load_tile<false>(&kv[0][(lane % 8) + (lane / 16) * 8][2 * k + (lane / 8) % 2]);
            mma_m16n8k16_f16_f32(s[0][0], s[0][1], s[0][2], s[0][3], a.x, a.y, a.z, a.w, b.x, b.y);
            mma_m16n8k16_f16_f32(s[1][0], s[1][1], s[1][2], s[1][3], a.x, a.y, a.z, a.w, b.z, b.w);
        }

        // Two query rows per four-lane group. Keep the denominator distributed
        // until the final tile. A masked key has weight zero even on an empty row.
        uint32_t p[4] = {};
        #pragma unroll
        for (unsigned u = 0; u < Halves; ++u) {
            float m = maximum[u];
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned key = start + col + 8 * (j / 2) + j % 2;
                const bool valid = !t || visible(ctx.pos, qr + 8 * u, key, Sliding);
                float& score = s[j / 2][2 * u + j % 2];
                score = valid ? score * 0.12751743082459868f : -CUDART_INF_F; // log2(e) / sqrt(D)
                m = fmaxf(m, score);
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            const float old = exp2f(maximum[u] - m);
            maximum[u] = m;
            sum[u] *= old;
            #pragma unroll
            for (unsigned j = 0; j < 2; ++j) {
                const float a = exp2f(s[j][2 * u] - m), b = exp2f(s[j][2 * u + 1] - m);
                sum[u] += a + b;
                p[j * 2 + u] = pack_pair(a, b);
            }
            #pragma unroll
            for (unsigned j = 0; j < D / 8; ++j) {
                out[j][2 * u] *= old;
                out[j][2 * u + 1] *= old;
            }
        }
        #pragma unroll
        for (unsigned k = 0; k < D / 16; ++k) {
            const uint4 v = load_tile<true>(&kv[1][lane % 16][2 * k + lane / 16]);
            float* a = out[2 * k], *b = out[2 * k + 1];
            // Let the compiler discard unused accumulators between tiles.
            if constexpr (Halves == 1) a[2] = a[3] = b[2] = b[3] = 0.f;
            mma_m16n8k16_f16_f32(a[0], a[1], a[2], a[3], p[0], p[1], p[2], p[3], v.x, v.y);
            mma_m16n8k16_f16_f32(b[0], b[1], b[2], b[3], p[0], p[1], p[2], p[3], v.z, v.w);
        }
        __syncthreads();  // the next tile can reuse shared K and V
    }

    auto* stats = reinterpret_cast<float2*>(scratch + Block * H * gridDim.x);
    #pragma unroll
    for (unsigned u = 0; u < Halves; ++u) {
        const unsigned idx = ((qr + u * 8) * Q + h) * gridDim.x + split;
        sum[u] += __shfl_xor_sync(0xffffffffu, sum[u], 1);
        sum[u] += __shfl_xor_sync(0xffffffffu, sum[u], 2);
        if (!col) stats[idx] = make_float2(maximum[u], sum[u]);
        #pragma unroll
        for (unsigned j = 0; j < D / 8; ++j) {
            auto* dst = reinterpret_cast<float2*>(scratch + idx * D + 8 * j + col);
            *dst = make_float2(out[j][2 * u], out[j][2 * u + 1]);
        }
    }
}

// Combine unnormalized (max, denominator, weighted value) triples in FP32.
static __global__ void merge(const float* scratch, bf* out, const Context* ctx,
                             unsigned splits, bool sliding) {
    using Reduce = cub::BlockReduce<float, D>;
    __shared__ typename Reduce::TempStorage tmp;
    __shared__ float weight[D], high, denom;
    const unsigned col = threadIdx.x;
    const unsigned active = partition(*ctx, sliding, splits).active;
    const unsigned first = blockIdx.x * splits;
    const auto* stats = reinterpret_cast<const float2*>(scratch + Block * H * splits);
    const float2 stat = col < active ? stats[first + col] : make_float2(-FLT_MAX, 0.f);
    const float m = Reduce(tmp).Reduce(stat.x, cuda::maximum<>{});
    if (!col) high = m;
    __syncthreads();
    const float w = exp2f(stat.x - high);
    weight[col] = w;
    const float z = Reduce(tmp).Sum(w * stat.y);
    if (!col) denom = z;
    __syncthreads();
    float value = 0;
    #pragma unroll 4
    for (unsigned i = 0; i < active; ++i)
        value = fmaf(weight[i], scratch[(first + i) * D + col], value);
    // Wave 10 PDL: let dependent w.out projection hoist tile-0 cold NVFP4 weights
    // while merge drains its final BF16 stores (w.out waits before reading out / writing scratch).
    sparkles::m5::m5_pdl_launch_dependents();
    // Tile zero always contributes at least one visible key, so the max-shifted
    // denominator is >= 1. Its reciprocal needs no exceptional division path.
    out[blockIdx.x * D + col] = bf(value * sparkles::sm121::fast_rcp_f32(denom));
}
} // namespace attn_detail

// Source starts at 'first'. For a long prefill chunk pass only its last
// Window rows to the sliding layers, with layer_base already including l*Window.
inline void install_kv(const __nv_bfloat16* src, const __nv_bfloat16* kn, uint8_t* cache,
                       size_t layer_base, unsigned first, unsigned count, bool sliding, cudaStream_t st) {
    if (count) attn_detail::install<<<count, KV * 32, 0, st>>>(src, kn, cache, layer_base, first, sliding);
}

inline void attention(const uint8_t* cache, __nv_bfloat16* qkv, const __nv_bfloat16* qn,
                      const __nv_bfloat16* kn, __nv_bfloat16* out, const Context* ctx, unsigned layer,
                      unsigned splits, float* scratch, cudaStream_t st, bool short_final = false,
                      bool split_qkv = false) {
    const bool sliding = layer + 1 < L;
    const unsigned rows = !sliding && short_final ? 8u : Block;
    if (split_qkv)
        attn_detail::norm_qk<true><<<dim3(Block, (Q + 2 * KV) / 8), 256, 0, st>>>(
            qkv, qn, kn, ctx, sliding, rows, scratch);
    else
        attn_detail::norm_qk<false><<<dim3(Block, (Q + KV) / 8), 256, 0, st>>>(
            qkv, qn, kn, ctx, sliding, rows, nullptr);
    if (sliding) {
        splits = std::min(splits, fp8_attn_splits(Window));
        attn_detail::partial<true><<<dim3(splits, KV), 32 * attn_detail::Gqa, 0, st>>>(cache, qkv, ctx, layer, scratch);
    } else if (short_final) {
        attn_detail::partial<false, 8><<<dim3(splits, KV), 32 * attn_detail::Gqa, 0, st>>>(cache, qkv, ctx, layer, scratch);
    } else {
        attn_detail::partial<false><<<dim3(splits, KV), 32 * attn_detail::Gqa, 0, st>>>(cache, qkv, ctx, layer, scratch);
    }
    attn_detail::merge<<<rows * Q, D, 0, st>>>(scratch, out, ctx, splits, sliding);
}
} // namespace m5_df
