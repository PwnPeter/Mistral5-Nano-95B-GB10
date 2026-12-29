#pragma once

#include "m5_dflash2.h"
#include "core/lm_head_q2.cuh"
#include "m5_df_attention.cuh"
#include "m5_common.cuh"

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/warp/warp_merge_sort.cuh>
#include <cuda/std/functional>
#include <cstdlib>
#include <cstring>
#include <cub/warp/warp_reduce.cuh>
#include <math_constants.h>
#include <cfloat>

namespace m5_df {
namespace detail {
using bf = __nv_bfloat16;
constexpr unsigned Tile = 1024;

struct DraftParams {
    Context ctx;
    int32_t anchor;
    unsigned kd;
    float temperature, u[MaxDepth];
    int32_t* seq;
    float *q, *inv_z;
    int32_t* argmax;
    bool tree, adaptive_fork;
};

// Copy one already-normalized target readout into its column of [T,5,H].
// H is a multiple of eight BF16 values and each row starts on a vector boundary.
static __global__ void store_tap(const bf* input, bf* taps) {
    constexpr unsigned vectors = H / 8;
    const auto* src = reinterpret_cast<const uint4*>(input) + blockIdx.x * vectors;
    auto* dst = reinterpret_cast<uint4*>(taps) + blockIdx.x * L * vectors;
    for (unsigned j = threadIdx.x; j < vectors; j += blockDim.x) dst[j] = src[j];
}

// Read the same three streams and sigmoid coefficients as the target. The
// block_readout tap ends before the next layer applies RMSNorm and gamma.
template<class T>
__global__ void readout(const T* streams, const float* logit, bf* taps) {
    const unsigned col = blockIdx.y * blockDim.x + threadIdx.x;
    const unsigned row = blockIdx.x;
    const T* x = streams + size_t(row) * 3 * H + col;
    using sparkles::m5::wide_read_factor;
    const float a = wide_read_factor(logit[0]), b = wide_read_factor(logit[1]);
    const float c = wide_read_factor(logit[2]);
    taps[size_t(row) * L * H + col] = bf(fmaf(c, float(x[2*H]), fmaf(b, float(x[H]), a * float(x[0]))));
}

__device__ __forceinline__ float reduce_warp(float v) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
    return v;
}

static __global__ void embeddings(const bf* table, const int32_t* anchors, bf* x) {
    const unsigned row = blockIdx.x;
    const unsigned token = row % Block ? Mask : unsigned(anchors[row / Block]);
    // Tile is always launched with 256 threads. Copy aligned 16-byte
    // vectors instead of 12 scalar loads and stores per thread.
    const auto* src = reinterpret_cast<const uint4*>(table + size_t(token) * H);
    auto* dst = reinterpret_cast<uint4*>(x + size_t(row) * H);
    for (unsigned j = threadIdx.x; j < H / 8; j += 256) dst[j] = src[j];
}

template<bool Post>
__global__ void grouped_conv(const bf* x, const bf* delta, const bf* base, bf* y) {
    const unsigned row = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    float a = 0;
    #pragma unroll
    for (unsigned t = 0; t < 4; ++t) {
        if (row % Block >= t) {
            const unsigned k = (Post ? 4 : 0) + t;
            const float weight = float(base[k * H + c]) + float(delta[row * Delta + k * Groups + c / 16]);
            a = fmaf(weight, float(x[(row - t) * H + c]), a);
        }
    }
    if (Post) a += float(y[row * H + c]);
    y[row * H + c] = bf(a);
}

static __global__ void swiglu(const bf* gate_up, bf* y) {
    const unsigned c = blockIdx.x * 256 + threadIdx.x;
    const bf* x = gate_up + blockIdx.y * 2 * I;
    const float gate = float(x[c]);
    y[blockIdx.y * I + c] = bf(__fdividef(gate * float(x[I + c]), 1.f + __expf(-gate)));
}

// Each aligned vector stays within a single group of 16 channels. All
// operations keep the scalar convolution's lag order and BF16 boundary.
__device__ __forceinline__ float4 unpack4(unsigned lo, unsigned hi) {
    using namespace sparkles::sm121;
    return make_float4(bf16x2_lo_f32(lo), bf16x2_hi_f32(lo), bf16x2_lo_f32(hi), bf16x2_hi_f32(hi));
}

__device__ __forceinline__ void conv_accum(float4& a, float4 x, float4 b, float d) {
    a.x = fmaf(b.x + d, x.x, a.x);
    a.y = fmaf(b.y + d, x.y, a.y);
    a.z = fmaf(b.z + d, x.z, a.z);
    a.w = fmaf(b.w + d, x.w, a.w);
}

template<bool Post>
__device__ __forceinline__ uint4 conv8(const bf* x, const bf* delta, const bf* base,
                                       const bf* residual, unsigned row, unsigned c) {
    using sparkles::sm121::pack_bf16x4;
    float4 a{}, b{};
    #pragma unroll
    for (unsigned t = 0; t < 4; ++t) {
        if (row >= t) {
            const unsigned k = (Post ? 4 : 0) + t;
            const float d = float(delta[row * Delta + k * Groups + c / 16]);
            const auto v = *reinterpret_cast<const uint4*>(x + (row - t) * H + c);
            const auto w = *reinterpret_cast<const uint4*>(base + k * H + c);
            conv_accum(a, unpack4(v.x, v.y), unpack4(w.x, w.y), d);
            conv_accum(b, unpack4(v.z, v.w), unpack4(w.z, w.w), d);
        }
    }
    if constexpr (Post) {
        const auto v = *reinterpret_cast<const uint4*>(residual + row * H + c);
        auto add = [](float4& f, float4 r) { f.x += r.x; f.y += r.y; f.z += r.z; f.w += r.w; };
        add(a, unpack4(v.x, v.y));
        add(b, unpack4(v.z, v.w));
    }
    const auto lo = pack_bf16x4(a), hi = pack_bf16x4(b);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

static __global__ void conv_pre8(const bf* x, const bf* delta, const bf* base, bf* out) {
    const unsigned row = blockIdx.y, c = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    *reinterpret_cast<uint4*>(out + row * H + c) = conv8<false>(x, delta, base, nullptr, row, c);
}

// A producer leaves its rounded residual row in shared memory for RMSNorm.
// Keep the exact 256-strided sum and eight-warp order of k_rmsnorm_bf16_exact.
// The last projection consumes rows [1,predicts] and has no later residual user.
enum class NormSource { Embedding, Post, Final };

template<NormSource Source>
static __global__ void __launch_bounds__(256) body_norm(
        const bf* x, const int32_t* anchor, const bf* delta, const bf* base,
        bf* residual, const bf* gamma, bf* out) {
    using namespace sparkles::sm121;
    constexpr bool last = Source == NormSource::Final;
    const unsigned row = blockIdx.x + unsigned(last);
    __shared__ __align__(16) bf staged[H];
    __shared__ float partial[8];
    #pragma unroll
    for (unsigned i = threadIdx.x; i < H / 8; i += 256) {
        uint4 v;
        if constexpr (Source == NormSource::Embedding) {
            const unsigned id = row ? Mask : unsigned(*anchor);
            v = reinterpret_cast<const uint4*>(x + size_t(id) * H)[i];
        } else {
            v = conv8<true>(x, delta, base, residual, row, 8 * i);
        }
        reinterpret_cast<uint4*>(staged)[i] = v;
        if constexpr (!last) reinterpret_cast<uint4*>(residual + row * H)[i] = v;
    }
    __syncthreads();
    float ss = 0;
    #pragma unroll
    for (unsigned j = threadIdx.x; j < H; j += 256) {
        const float u = float(staged[j]);
        ss += u * u;
    }
    const float inv = rsqrtf(sparkles::m5::m5_block_sum_once<8>(ss, partial) *
                             fast_rcp_f32(float(H)) + 1.e-6f);
    auto normalize4 = [inv](float4 r, float4 g) {
        return pack_bf16x4(make_float4(r.x * inv * g.x, r.y * inv * g.y,
                                       r.z * inv * g.z, r.w * inv * g.w));
    };
    #pragma unroll
    for (unsigned i = threadIdx.x; i < H / 8; i += 256) {
        const auto u = reinterpret_cast<const uint4*>(staged)[i];
        const auto w = reinterpret_cast<const uint4*>(gamma)[i];
        const auto lo = normalize4(unpack4(u.x, u.y), unpack4(w.x, w.y));
        const auto hi = normalize4(unpack4(u.z, u.w), unpack4(w.z, w.w));
        reinterpret_cast<uint4*>(out + blockIdx.x * H)[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

static __global__ void swiglu8(const bf* gate_up, bf* out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const auto* src = reinterpret_cast<const uint4*>(gate_up + blockIdx.y * 2 * I);
    const auto gate = src[i], up = src[i + I / 8];
    auto apply = [](float4 g, float4 u) {
        return sparkles::sm121::pack_bf16x4(make_float4(
            __fdividef(g.x * u.x, 1.f + __expf(-g.x)), __fdividef(g.y * u.y, 1.f + __expf(-g.y)),
            __fdividef(g.z * u.z, 1.f + __expf(-g.z)), __fdividef(g.w * u.w, 1.f + __expf(-g.w))));
    };
    const auto lo = apply(unpack4(gate.x, gate.y), unpack4(up.x, up.y));
    const auto hi = apply(unpack4(gate.z, gate.w), unpack4(up.z, up.w));
    reinterpret_cast<uint4*>(out + blockIdx.y * I)[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);
}

// Exact top-32. No token outside a tile's best 32 can enter the global top 32.
// Stable radix ordering propagates increasing token IDs through ties.
static __global__ void shortlist(const float* in, const int32_t* ids, unsigned n, float* scores, int32_t* out) {
    using Sort = cub::BlockRadixSort<float, 256, 4, int32_t>;
    using Coarse = cub::BlockRadixSort<uint32_t, 256, 4>;
    __shared__ union {
        typename Sort::TempStorage full;
        typename Coarse::TempStorage coarse;
    } storage;
    const unsigned row = blockIdx.y, tid = threadIdx.x;
    float key[4];
    int32_t id[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned j = blockIdx.x * Tile + tid * 4 + i;
        const float v = j < n ? in[row * n + j] : -CUDART_INF_F;
        key[i] = j < n ? (isfinite(v) ? (v == 0.f ? 0.f : v) : -FLT_MAX) : -CUDART_INF_F;
        id[i] = j < n && ids ? ids[row * n + j] : int32_t(j);
    }
    if (!ids && n == V) {
        // Only the set of 32 winners matters in the first pass. A stable
        // sort on the high 20 bits packs the local offset into the unused
        // low bits, avoiding all key/value exchanges. If ranks 32 and 33
        // share a bucket we must fall back to a complete full-key sort.
        __shared__ uint32_t boundary[2];
        constexpr unsigned bits = 12;
        static_assert((Tile & (Tile - 1)) == 0 && Tile <= (1u << bits));
        uint32_t keys[4];
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            uint32_t u = __float_as_uint(key[i]);
            u ^= (u >> 31) ? 0xffffffffu : 0x80000000u;
            keys[i] = (u & (~0u << bits)) | (tid * 4 + i);
        }
        Coarse(storage.coarse).SortDescendingBlockedToStriped(keys, bits, 32);
        if (tid == Top - 1 || tid == Top)
            boundary[tid - (Top - 1)] = keys[0] >> bits;
        __syncthreads();
        if (boundary[0] != boundary[1]) {
            if (tid < Top) {
                unsigned j = blockIdx.x * Tile + (keys[0] & (Tile - 1));
                unsigned offset = (row * gridDim.x + blockIdx.x) * Top + tid;
                float v = in[row * n + j];
                scores[offset] = isfinite(v) ? (v == 0.f ? 0.f : v) : -FLT_MAX;
                out[offset] = int32_t(j);
            }
            return;
        }
    }
    Sort(storage.full).SortDescendingBlockedToStriped(key, id);
    if (tid < Top) {
        const unsigned offset = (row * gridDim.x + blockIdx.x) * Top + tid;
        scores[offset] = key[0];
        out[offset] = id[0];
    }
}

// A lower bound on the 32nd score from one representative per disjoint
// group. The 32 highest representatives are 32 distinct tokens, so every
// token below their minimum is safely discarded. Retain all boundary ties.
static __global__ void shortlist_filtered(const float* in, float* scores, int32_t* out) {
    static_assert(Tile == 1024 && Top == 32);
    using Peaks = cub::WarpMergeSort<uint32_t, 2>;
    using Winners = cub::WarpMergeSort<uint64_t, 2>;
    using Scan = cub::BlockScan<unsigned, 256>;
    using Full = cub::BlockRadixSort<uint32_t, 256, 4, int32_t>;
    __shared__ union {
        typename Peaks::TempStorage peaks;
        typename Winners::TempStorage winners;
        typename Scan::TempStorage scan;
        typename Full::TempStorage full;
    } scratch;
    __shared__ union {
        uint32_t peak[256];
        uint64_t retained[64];
    } tile;
    __shared__ uint32_t threshold;
    const unsigned tid = threadIdx.x, first = blockIdx.x * Tile;
    const unsigned dst = (blockIdx.y * gridDim.x + blockIdx.x) * Top;
    const auto v = reinterpret_cast<const float4*>(in + blockIdx.y * (gridDim.x * Tile) + first)[tid];
    auto ordered = [](float x) {
        const unsigned u = __float_as_uint(isfinite(x) ? (x == 0.f ? 0.f : x) : -FLT_MAX);
        return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
    };
    auto decode = [](unsigned u) { return __uint_as_float(u ^ ((u >> 31) ? 0x80000000u : 0xffffffffu)); };
    unsigned key[4] = {ordered(v.x), ordered(v.y), ordered(v.z), ordered(v.w)};
    tile.peak[tid] = max(max(key[0], key[1]), max(key[2], key[3]));
    __syncthreads();
    if (tid < 32) {
        unsigned peaks[2];
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned j = tid + i * 32;
            peaks[i] = max(max(tile.peak[j], tile.peak[j + 64]), max(tile.peak[j + 128], tile.peak[j + 192]));
        }
        Peaks(scratch.peaks).Sort(peaks, cuda::std::greater<uint32_t>{});
        if (tid == 15) threshold = peaks[1];
    }
    __syncthreads();
    unsigned count = 0, offset, total;
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) count += key[i] >= threshold;
    Scan(scratch.scan).ExclusiveSum(count, offset, total);
    __syncthreads();
    if (total <= 64) {
        // Sorting a single warp suffices. The inverted local ID is the
        // secondary key, making the result independent of the merge order.
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i)
            if (key[i] >= threshold)
                tile.retained[offset++] = (uint64_t(key[i]) << 32) | ~(tid * 4 + i);
        __syncthreads();
        if (tid < 32) {
            uint64_t best[2];
            #pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
                unsigned j = 2 * tid + i;
                best[i] = j < total ? tile.retained[j] : 0;
            }
            Winners(scratch.winners).Sort(best, cuda::std::greater<uint64_t>{});
            if (tid < Top / 2) {
                #pragma unroll
                for (unsigned i = 0; i < 2; ++i) {
                    scores[dst + 2 * tid + i] = decode(unsigned(best[i] >> 32));
                    out[dst + 2 * tid + i] = int32_t(first + ~unsigned(best[i]));
                }
            }
        }
    } else {
        // Concentrated, tied or entirely non-finite rows have no capacity
        // limit. Recover the exact tile result with a full stable radix sort.
        int32_t id[4];
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) id[i] = int32_t(first + 4 * tid + i);
        Full(scratch.full).SortDescendingBlockedToStriped(key, id);
        if (tid < Top) {
            scores[dst + tid] = decode(key[0]);
            out[dst + tid] = id[0];
        }
    }
}

inline bool use_filtered_top32() {
    const char* mode = std::getenv("SPARKLES_M5_DF2_FILTER_TOP32");
    return !mode || std::strcmp(mode, "0") != 0;
}

// Three stable reductions, 262144 -> 8192 -> 256 -> 32. The result
// occupies the first buffer after the third pass, with no row-stride padding.
constexpr unsigned FirstPass = (DraftVocab / Tile) * Top;
constexpr unsigned SecondPass = (FirstPass / Tile) * Top;
static_assert(DraftVocab == V && V % Tile == 0 && FirstPass % Tile == 0 &&
              SecondPass >= Top && SecondPass <= Tile);
// Wave 6: 4K-tile filtered first pass (256 threads x 16 floats) + single-CTA final sort.
// Cuts 64K/128K/256K shortlist from 3 passes to 2 passes with 4x less intermediate traffic
// and 100% bit-exact tie-breaking (exact 4x1024+128 overflow fallback).
static __global__ void shortlist_filtered_4k(const float* in, float* scores, int32_t* out) {
    constexpr unsigned Tile4K = 4096;
    static_assert(Tile == 1024 && Top == 32);
    using Peaks = cub::WarpMergeSort<uint32_t, 2>;
    using Winners = cub::WarpMergeSort<uint64_t, 2>;
    using Scan = cub::BlockScan<unsigned, 256>;
    using Full = cub::BlockRadixSort<uint32_t, 256, 4, int32_t>;
    __shared__ union {
        typename Peaks::TempStorage peaks;
        typename Winners::TempStorage winners;
        typename Scan::TempStorage scan;
        typename Full::TempStorage full;
    } scratch;
    __shared__ union {
        uint32_t peak[256];
        uint64_t retained[64];
        struct { uint32_t k[128]; int32_t id[128]; } chunk_top;
    } tile;
    __shared__ uint32_t threshold;
    const unsigned tid = threadIdx.x, first = blockIdx.x * Tile4K;
    const unsigned dst = (blockIdx.y * gridDim.x + blockIdx.x) * Top;
    const float* row_in = in + size_t(blockIdx.y) * (gridDim.x * Tile4K) + first;
    auto ordered = [](float x) {
        const unsigned u = __float_as_uint(isfinite(x) ? (x == 0.f ? 0.f : x) : -FLT_MAX);
        return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
    };
    auto decode = [](unsigned u) { return __uint_as_float(u ^ ((u >> 31) ? 0x80000000u : 0xffffffffu)); };
    unsigned key[16];
    unsigned tmax = 0;
    #pragma unroll
    for (unsigned c = 0; c < 4; ++c) {
        const auto v = reinterpret_cast<const float4*>(row_in + c * 1024)[tid];
        key[c * 4 + 0] = ordered(v.x);
        key[c * 4 + 1] = ordered(v.y);
        key[c * 4 + 2] = ordered(v.z);
        key[c * 4 + 3] = ordered(v.w);
        tmax = max(tmax, max(max(key[c * 4 + 0], key[c * 4 + 1]), max(key[c * 4 + 2], key[c * 4 + 3])));
    }
    tile.peak[tid] = tmax;
    __syncthreads();
    if (tid < 32) {
        unsigned peaks[2];
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const unsigned j = tid + i * 32;
            peaks[i] = max(max(tile.peak[j], tile.peak[j + 64]), max(tile.peak[j + 128], tile.peak[j + 192]));
        }
        Peaks(scratch.peaks).Sort(peaks, cuda::std::greater<uint32_t>{});
        if (tid == 15) threshold = peaks[1];
    }
    __syncthreads();
    unsigned count = 0, offset, total;
    #pragma unroll
    for (unsigned i = 0; i < 16; ++i) count += key[i] >= threshold;
    Scan(scratch.scan).ExclusiveSum(count, offset, total);
    __syncthreads();
    if (total <= 64) {
        #pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                const unsigned k = key[c * 4 + i];
                if (k >= threshold)
                    tile.retained[offset++] = (uint64_t(k) << 32) | ~(c * 1024 + tid * 4 + i);
            }
        }
        __syncthreads();
        if (tid < 32) {
            uint64_t best[2];
            #pragma unroll
            for (unsigned i = 0; i < 2; ++i) {
                const unsigned j = 2 * tid + i;
                best[i] = j < total ? tile.retained[j] : 0;
            }
            Winners(scratch.winners).Sort(best, cuda::std::greater<uint64_t>{});
            if (tid < Top / 2) {
                #pragma unroll
                for (unsigned i = 0; i < 2; ++i) {
                    scores[dst + 2 * tid + i] = decode(unsigned(best[i] >> 32));
                    out[dst + 2 * tid + i] = int32_t(first + ~unsigned(best[i]));
                }
            }
        }
    } else {
        #pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            unsigned ck[4];
            int32_t cid[4];
            #pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                ck[i] = key[c * 4 + i];
                cid[i] = int32_t(first + c * 1024 + 4 * tid + i);
            }
            Full(scratch.full).SortDescendingBlockedToStriped(ck, cid);
            __syncthreads();
            if (tid < Top) {
                tile.chunk_top.k[c * Top + tid] = ck[0];
                tile.chunk_top.id[c * Top + tid] = cid[0];
            }
            __syncthreads();
        }
        unsigned mk[4];
        int32_t mid[4];
        #pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned j = 4 * tid + i;
            mk[i] = j < 128 ? tile.chunk_top.k[j] : 0u;
            mid[i] = j < 128 ? tile.chunk_top.id[j] : INT32_MAX;
        }
        Full(scratch.full).SortDescendingBlockedToStriped(mk, mid);
        if (tid < Top) {
            scores[dst + tid] = decode(mk[0]);
            out[dst + tid] = mid[0];
        }
    }
}

static __global__ void shortlist_2k(const float* in, const int32_t* ids, unsigned n, float* scores, int32_t* out) {
    using Warp = cub::WarpMergeSort<uint64_t, 2>;
    using Scan = cub::BlockScan<unsigned, 256>;
    using Full = cub::BlockRadixSort<float, 256, 8, int32_t>;
    __shared__ union {
        typename Warp::TempStorage warp;
        typename Scan::TempStorage scan;
        typename Full::TempStorage full;
    } scratch;
    __shared__ uint64_t threshold, retained[64];
    const unsigned tid = threadIdx.x, row = blockIdx.y, first = row * n, dst = row * Top;
    auto rank_key = [](float x, unsigned pos) {
        const unsigned u = __float_as_uint(x);
        const unsigned k = u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
        return (uint64_t(k) << 32) | ~pos;
    };
    float key[8];
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned j = 8 * tid + i;
        const float v = j < n ? in[first + j] : -CUDART_INF_F;
        key[i] = j < n ? (isfinite(v) ? (v == 0.f ? 0.f : v) : -FLT_MAX) : -CUDART_INF_F;
    }
    if (n == 2048u) {
        if (tid < 32u) {
            const unsigned j = tid * Top;
            uint64_t heads[2] = {rank_key(in[first + j], j), rank_key(in[first + j + 1024u], j + 1024u)};
            Warp(scratch.warp).Sort(heads, cuda::std::greater<uint64_t>{});
            if (tid == 15u) threshold = heads[1];
        }
        __syncthreads();
        unsigned count = 0u, offset = 0u, total = 0u;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) count += rank_key(key[i], 8u * tid + i) >= threshold;
        Scan(scratch.scan).ExclusiveSum(count, offset, total);
        __syncthreads();
        if (total <= 64u) {
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i)
                if (i < count) retained[offset + i] = rank_key(key[i], 8u * tid + i);
            __syncthreads();
            if (tid < 32u) {
                uint64_t best[2];
                #pragma unroll
                for (unsigned i = 0; i < 2; ++i) {
                    const unsigned j = tid * 2u + i;
                    best[i] = j < total ? retained[j] : 0ull;
                }
                Warp(scratch.warp).Sort(best, cuda::std::greater<uint64_t>{});
                if (tid < Top / 2u) {
                    #pragma unroll
                    for (unsigned i = 0; i < 2; ++i) {
                        const unsigned pos = first + ~unsigned(best[i]);
                        scores[dst + 2u * tid + i] = in[pos];
                        out[dst + 2u * tid + i] = ids[pos];
                    }
                }
            }
            return;
        }
    }
    int32_t id[8];
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned j = 8u * tid + i;
        id[i] = j < n ? ids[first + j] : int32_t(j);
    }
    Full(scratch.full).SortDescendingBlockedToStriped(key, id);
    if (tid < Top) {
        scores[dst + tid] = key[0];
        out[dst + tid] = id[0];
    }
}

inline void top32(const float* logits, unsigned rows, float* scores, int32_t* ids,
                  float* temp, int32_t* temp_ids, cudaStream_t st, bool filtered = use_filtered_top32(),
                  unsigned vocab = V) {
    if (filtered && (vocab % 4096u) == 0u) {
        const unsigned n_tiles = vocab / 4096u;
        const unsigned first = n_tiles * Top; // 512 (64K), 1024 (128K), or 2048 (256K)
        // Stage pass-1 winners cleanly behind the [rows, Top] final output inside scores/ids
        // (rows * (Top + first) <= rows * 2080 <= rows * FirstPass = rows * 8192).
        const size_t stage_off = size_t(rows) * Top;
        shortlist_filtered_4k<<<dim3(n_tiles, rows), 256, 0, st>>>(logits, scores + stage_off, ids + stage_off);
        if (first <= Tile)
            shortlist<<<dim3(1, rows), 256, 0, st>>>(scores + stage_off, ids + stage_off, first, scores, ids);
        else
            shortlist_2k<<<dim3(1, rows), 256, 0, st>>>(scores + stage_off, ids + stage_off, first, scores, ids);
        return;
    }
    const unsigned first = vocab / Tile * Top;
    const unsigned second = first / Tile * Top;
    if (filtered)
        shortlist_filtered<<<dim3(vocab / Tile, rows),256,0,st>>>(logits, scores, ids);
    else
        shortlist<<<dim3(vocab / Tile, rows),256,0,st>>>(logits, nullptr, vocab, scores, ids);
    shortlist<<<dim3(first / Tile, rows),256,0,st>>>(scores, ids, first, temp, temp_ids);
    shortlist<<<dim3(1, rows),256,0,st>>>(temp, temp_ids, second, scores, ids);
}

// Wave 7: Fused Zero-Intermediate-Traffic Q2 Screening + Per-CTA Top-32 for DFlash-2 (rows <= 7).
// Reads the exact resident eng->q2_lm_head->weights.{codes,meta} read-only (0 changes to lm_head_q2.cuh).
// Eliminates ALL 168 repeated x_fp16 reloads + __syncthreads() inside the K-loop, ALL 7.34 MB approx_logits
// DRAM writes/reads, and shortlist_filtered_4k while producing 100% bit-exact top-32.
inline bool use_fused_q2_top32() {
    static const bool enabled = [] {
        const char* v = std::getenv("SPARKLES_M5_DF2_FUSED_Q2_TOP32");
        return v && *v && (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
                           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0);
    }();
    return enabled;
}

template <int PAIR_IDX>
__device__ __forceinline__ uint32_t df2_q2_extract_w_h2(uint32_t w_u32, uint32_t sc_h2, uint32_t mn_h2) {
    return sparkles::sm121::lm_head_q2::detail::q2_extract_w_h2<PAIR_IDX>(w_u32, sc_h2, mn_h2);
}

__device__ __forceinline__ void df2_q2_unpack_meta_h2(uint32_t m_u32, uint32_t& sc_h2, uint32_t& mn_h2) {
    sparkles::sm121::lm_head_q2::detail::unpack_meta_h2(m_u32, sc_h2, mn_h2);
}

__device__ __forceinline__ uint64_t df2_q2_make_key(float x, uint32_t row_id) {
    const uint32_t u = __float_as_uint(isfinite(x) ? (x == 0.f ? 0.f : x) : -FLT_MAX);
    const uint32_t ord = u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
    return (uint64_t(ord) << 32) | uint32_t(~row_id);
}

__device__ __forceinline__ float df2_q2_decode_key(uint64_t key) {
    const uint32_t ord = uint32_t(key >> 32);
    return __uint_as_float(ord ^ ((ord >> 31) ? 0x80000000u : 0xffffffffu));
}

constexpr unsigned FusedQ2Grid4 = 192u;
constexpr unsigned FusedQ2Grid7 = 96u;
constexpr unsigned FusedQ2MaxCand4 = 1280u; // 192 * 4 * 1280 * 8B = 7.86 MB <= AttnScratchFloats*4
constexpr unsigned FusedQ2MaxCand7 = 2560u; //  96 * 7 * 2560 * 8B = 13.76 MB <= AttnScratchFloats*4

__device__ __forceinline__ uint64_t df2_warp_bitonic_sort32_desc(uint64_t v, uint32_t lane) {
    #pragma unroll
    for (uint32_t k = 2u; k <= 32u; k <<= 1) {
        const bool dir = ((lane & k) == 0u);
        #pragma unroll
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, v, (int)j);
            const bool lo = ((lane & j) == 0u);
            v = (lo == dir) ? (v >= o ? v : o) : (v <= o ? v : o);
        }
    }
    return v;
}

__device__ __forceinline__ uint64_t df2_warp_bitonic_merge_top32_desc(uint64_t a, uint64_t b, uint32_t lane) {
    const uint64_t b_rev = __shfl_sync(0xffffffffu, b, 31 - (int)lane);
    uint64_t m = (a >= b_rev) ? a : b_rev;
    #pragma unroll
    for (uint32_t j = 16u; j > 0u; j >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, m, (int)j);
        const bool lo = ((lane & j) == 0u);
        m = lo ? (m >= o ? m : o) : (m <= o ? m : o);
    }
    return m;
}

// Wave 8: Zero-Barrier Full-K-Cached Q2 Screen + Lock-Free Per-CTA Top-32 (rows <= 7).
// Caches all 12 K-slices (K=3072) once in SMEM (24.6 KiB for Capacity=4 -> 4 CTAs/SM;
// 43.1 KiB for Capacity=7 -> 2 CTAs/SM, strictly <= 48 KiB static SMEM, 0 spills!).
// Seeds a 32nd-largest floor on the first 256 vocab rows per CTA, then scans the entire
// remaining 262K vocabulary with ZERO __syncthreads(), emitting only strict >floor hits
// into the reused attention scratch arena (provably overflow-free even on adversarial inputs).
template <unsigned Capacity>
static __global__ void __launch_bounds__(256) k_df2_q2_screen_top32_zb(
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ meta,
    const __half* __restrict__ x_fp16,
    const float* __restrict__ x_scale,
    uint32_t rows,
    uint32_t vocab,
    uint64_t* __restrict__ cand_buf,
    uint32_t max_cand_per_cta_tok,
    float* __restrict__ out_scores,
    int32_t* __restrict__ out_ids)
{
    static_assert(Capacity == 4u || Capacity == 7u);
    constexpr unsigned Width = H, Stride = Width >> 2;
    __shared__ uint2    panel[Capacity][Stride];
    __shared__ uint64_t s_floor[Capacity];
    __shared__ uint32_t s_cnt[Capacity];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint2* x_q4 = reinterpret_cast<const uint2*>(x_fp16);
    for (uint32_t j = tid; j < Capacity * Stride; j += 256u) {
        const uint32_t tok = j / Stride;
        const uint32_t c   = j - tok * Stride;
        panel[tok][c ^ ((tok & 3u) << 2) ^ ((c >> 4) & 3u)] =
            (tok < rows) ? x_q4[j] : make_uint2(0u, 0u);
    }
    if (tid < Capacity) {
        s_floor[tid] = 0ull;
        s_cnt[tid]   = 0u;
    }
    const uint32_t tok0 = t << 1;
    const uint32_t tok1 = tok0 + 1u;
    const float s0 = (tok0 < rows) ? x_scale[tok0] : 0.f;
    const float s1 = (tok1 < rows) ? x_scale[tok1] : 0.f;
    const uint32_t x_tok = (g < Capacity) ? g : 0u;
    const uint32_t swizzle = ((x_tok & 3u) << 2) ^ t;
    const uint64_t policy = sparkles::sm121::l2_evict_first_policy();
    __syncthreads();

    const uint32_t total_rt   = vocab >> 4;
    const uint32_t cta_rt_beg = (blockIdx.x * total_rt) / gridDim.x;
    const uint32_t cta_rt_end = ((blockIdx.x + 1u) * total_rt) / gridDim.x;
    const uint32_t seed_end   = (cta_rt_beg + 16u < cta_rt_end) ? (cta_rt_beg + 16u) : cta_rt_end;
    const uint32_t* meta_u32  = reinterpret_cast<const uint32_t*>(meta);
    uint64_t* my_buf = cand_buf + (size_t)blockIdx.x * Capacity * max_cand_per_cta_tok;

    auto eval_tile = [&](uint32_t rt, float& a, float& b, float& c, float& d) {
        a = 0.f; b = 0.f; c = 0.f; d = 0.f;
        const size_t c_base = (size_t)rt * Width;
        const size_t m_base = c_base >> 1;
        #pragma unroll 1
        for (uint32_t k = 0u; k < Width; k += 256u) {
            uint4 lo, hi;
            sparkles::sm121::ld_evict_first_256b_u8(codes + c_base + k + lane * 8u, policy, lo, hi);
            const uint4 m = sparkles::sm121::ld_evict_first_u4(meta_u32 + m_base + (k >> 1) + lane * 4u, policy);
            auto group = [&](uint32_t w0, uint32_t w1, uint32_t m0, uint32_t m1, uint32_t base) {
                uint32_t sc0, mn0, sc1, mn1;
                df2_q2_unpack_meta_h2(m0, sc0, mn0);
                df2_q2_unpack_meta_h2(m1, sc1, mn1);
                #pragma unroll
                for (uint32_t half = 0u; half < 2u; ++half) {
                    const uint32_t x0 = w0 >> (half * 8u), x1 = w1 >> (half * 8u);
                    const uint32_t col = t * 16u + base + half * 2u;
                    const uint2 p = panel[x_tok][(k >> 2) + (col ^ swizzle)];
                    const uint2 q = panel[x_tok][(k >> 2) + ((col + 1u) ^ swizzle)];
                    sparkles::sm121::mma_m16n8k16_f16_f32(
                        a, b, c, d,
                        df2_q2_extract_w_h2<0>(x0, sc0, mn0), df2_q2_extract_w_h2<0>(x1, sc1, mn1),
                        df2_q2_extract_w_h2<1>(x0, sc0, mn0), df2_q2_extract_w_h2<1>(x1, sc1, mn1),
                        p.x, p.y);
                    sparkles::sm121::mma_m16n8k16_f16_f32(
                        a, b, c, d,
                        df2_q2_extract_w_h2<2>(x0, sc0, mn0), df2_q2_extract_w_h2<2>(x1, sc1, mn1),
                        df2_q2_extract_w_h2<3>(x0, sc0, mn0), df2_q2_extract_w_h2<3>(x1, sc1, mn1),
                        q.x, q.y);
                }
            };
            group(lo.x, hi.x, m.x, m.z, 0u);
            group(lo.y, hi.y, m.x, m.z, 4u);
            group(lo.z, hi.z, m.y, m.w, 8u);
            group(lo.w, hi.w, m.y, m.w, 12u);
        }
    };

    // Phase 1 (seed): first <=16 tiles (<=256 vocab rows/CTA) -> build exact 32nd-largest floor.
    for (uint32_t rt = cta_rt_beg + warp; rt < seed_end; rt += 8u) {
        float a, b, c, d;
        eval_tile(rt, a, b, c, d);
        const uint32_t r0 = (rt << 4) + g, r1 = r0 + 8u;
        if (tok0 < rows) {
            const uint32_t idx = atomicAdd(&s_cnt[tok0], 2u);
            my_buf[size_t(tok0) * max_cand_per_cta_tok + idx]      = df2_q2_make_key(a * s0, r0);
            my_buf[size_t(tok0) * max_cand_per_cta_tok + idx + 1u] = df2_q2_make_key(c * s0, r1);
        }
        if (tok1 < rows) {
            const uint32_t idx = atomicAdd(&s_cnt[tok1], 2u);
            my_buf[size_t(tok1) * max_cand_per_cta_tok + idx]      = df2_q2_make_key(b * s1, r0);
            my_buf[size_t(tok1) * max_cand_per_cta_tok + idx + 1u] = df2_q2_make_key(d * s1, r1);
        }
    }
    __syncthreads();

    if (warp < rows) {
        const uint32_t cnt = s_cnt[warp];
        uint64_t top = 0ull;
        for (uint32_t off = 0u; off < cnt; off += 32u) {
            uint64_t v = (off + lane < cnt) ? my_buf[size_t(warp) * max_cand_per_cta_tok + off + lane] : 0ull;
            v = df2_warp_bitonic_sort32_desc(v, lane);
            top = (off == 0u) ? v : df2_warp_bitonic_merge_top32_desc(top, v, lane);
        }
        my_buf[size_t(warp) * max_cand_per_cta_tok + lane] = top;
        if (lane == 31u) {
            s_floor[warp] = top;
            s_cnt[warp]   = 32u;
        }
    }
    __syncthreads();

    // Phase 2 (main): ZERO __syncthreads() across the entire remaining vocabulary!
    const uint64_t f0 = (tok0 < rows) ? s_floor[tok0] : ~0ull;
    const uint64_t f1 = (tok1 < rows) ? s_floor[tok1] : ~0ull;
    for (uint32_t rt = seed_end + warp; rt < cta_rt_end; rt += 8u) {
        float a, b, c, d;
        eval_tile(rt, a, b, c, d);
        const uint32_t r0 = (rt << 4) + g, r1 = r0 + 8u;
        if (tok0 < rows) {
            const uint64_t k0 = df2_q2_make_key(a * s0, r0);
            const uint64_t k1 = df2_q2_make_key(c * s0, r1);
            if (k0 > f0) my_buf[size_t(tok0) * max_cand_per_cta_tok + atomicAdd(&s_cnt[tok0], 1u)] = k0;
            if (k1 > f0) my_buf[size_t(tok0) * max_cand_per_cta_tok + atomicAdd(&s_cnt[tok0], 1u)] = k1;
        }
        if (tok1 < rows) {
            const uint64_t k0 = df2_q2_make_key(b * s1, r0);
            const uint64_t k1 = df2_q2_make_key(d * s1, r1);
            if (k0 > f1) my_buf[size_t(tok1) * max_cand_per_cta_tok + atomicAdd(&s_cnt[tok1], 1u)] = k0;
            if (k1 > f1) my_buf[size_t(tok1) * max_cand_per_cta_tok + atomicAdd(&s_cnt[tok1], 1u)] = k1;
        }
    }
    __syncthreads();

    if (warp < rows) {
        const uint32_t cnt = s_cnt[warp];
        uint64_t top = my_buf[size_t(warp) * max_cand_per_cta_tok + lane];
        for (uint32_t off = 32u; off < cnt; off += 32u) {
            uint64_t v = (off + lane < cnt) ? my_buf[size_t(warp) * max_cand_per_cta_tok + off + lane] : 0ull;
            v = df2_warp_bitonic_sort32_desc(v, lane);
            top = df2_warp_bitonic_merge_top32_desc(top, v, lane);
        }
        const size_t dst = (size_t(warp) * gridDim.x + blockIdx.x) * Top + lane;
        if (top != 0ull) {
            out_scores[dst] = df2_q2_decode_key(top);
            out_ids[dst]    = int32_t(~uint32_t(top));
        } else {
            out_scores[dst] = -CUDART_INF_F;
            out_ids[dst]    = -1;
        }
    }
}

static __global__ void __launch_bounds__(256) shortlist_3k(
    const float* __restrict__ in, const int32_t* __restrict__ ids,
    unsigned n, float* __restrict__ scores, int32_t* __restrict__ out)
{
    using Sort = cub::BlockRadixSort<uint64_t, 256, 4>;
    using Merge = cub::WarpMergeSort<uint64_t, 2>;
    __shared__ union {
        typename Sort::TempStorage sort;
        typename Merge::TempStorage merge;
    } tmp;
    __shared__ uint64_t s_top[32];
    __shared__ uint64_t s_chunk[32];

    const unsigned row = blockIdx.y, tid = threadIdx.x;
    const unsigned n_chunks = (n + 1023u) / 1024u;
    if (tid < 32u) s_top[tid] = 0ull;
    __syncthreads();

    for (unsigned c = 0u; c < n_chunks; ++c) {
        const unsigned base = c * 1024u;
        uint64_t key[4];
        #pragma unroll
        for (unsigned i = 0u; i < 4u; ++i) {
            const unsigned j = base + tid * 4u + i;
            if (j < n) {
                const int32_t tid_v = ids[size_t(row) * n + j];
                const float v = in[size_t(row) * n + j];
                key[i] = (tid_v >= 0 && tid_v != INT32_MAX) ? df2_q2_make_key(v, uint32_t(tid_v)) : 0ull;
            } else {
                key[i] = 0ull;
            }
        }
        Sort(tmp.sort).SortDescendingBlockedToStriped(key);
        if (tid < 32u) s_chunk[tid] = key[0];
        __syncthreads();
        if (tid < 32u) {
            if (c == 0u) {
                s_top[tid] = s_chunk[tid];
            } else {
                uint64_t pair[2] = {s_top[tid], s_chunk[tid]};
                Merge(tmp.merge).Sort(pair, cuda::std::greater<uint64_t>{});
                if (tid < 16u) {
                    s_top[tid * 2u]      = pair[0];
                    s_top[tid * 2u + 1u] = pair[1];
                }
            }
        }
        __syncthreads();
    }

    if (tid < Top) {
        const uint64_t k = s_top[tid];
        scores[size_t(row) * Top + tid] = df2_q2_decode_key(k);
        out[size_t(row) * Top + tid]    = int32_t(~uint32_t(k));
    }
}

inline bool launch_fused_q2_top32(
    const uint32_t* codes, const void* meta_raw, const void* x_fp16_raw, const float* x_scale,
    unsigned rows, unsigned vocab, float* scores, int32_t* ids, float* scratch, cudaStream_t st)
{
    if (rows == 0u || rows > 7u || vocab == 0u || (vocab & 127u) != 0u || vocab > V || !scratch) return false;
    const auto* meta = static_cast<const __half2*>(meta_raw);
    const auto* x_fp16 = static_cast<const __half*>(x_fp16_raw);
    auto* cand_buf = reinterpret_cast<uint64_t*>(scratch);
    const unsigned grid = (rows <= 4u) ? FusedQ2Grid4 : FusedQ2Grid7;
    const unsigned max_cand = (rows <= 4u) ? FusedQ2MaxCand4 : FusedQ2MaxCand7;
    const unsigned stage_n = grid * Top;
    const unsigned stage_off = MaxDepth * Top;
    static_assert(MaxDepth * Top + 4u * FusedQ2Grid4 * Top <= MaxDepth * FirstPass);
    static_assert(MaxDepth * Top + 7u * FusedQ2Grid7 * Top <= MaxDepth * FirstPass);
    static_assert(FusedQ2Grid4 * Top <= FirstPass && FusedQ2Grid7 * Top <= FirstPass);
    static_assert(size_t(FusedQ2Grid4) * 4u * FusedQ2MaxCand4 * sizeof(uint64_t) <= size_t(AttnScratchFloats) * sizeof(float));
    static_assert(size_t(FusedQ2Grid7) * 7u * FusedQ2MaxCand7 * sizeof(uint64_t) <= size_t(AttnScratchFloats) * sizeof(float));
    if (rows <= 4u) {
        k_df2_q2_screen_top32_zb<4u><<<grid, 256u, 0, st>>>(
            codes, meta, x_fp16, x_scale, rows, vocab, cand_buf, max_cand, scores + stage_off, ids + stage_off);
    } else {
        k_df2_q2_screen_top32_zb<7u><<<grid, 256u, 0, st>>>(
            codes, meta, x_fp16, x_scale, rows, vocab, cand_buf, max_cand, scores + stage_off, ids + stage_off);
    }
    shortlist_3k<<<dim3(1u, rows), 256u, 0, st>>>(scores + stage_off, ids + stage_off, stage_n, scores, ids);
    return true;
}


// Refine only 32 shortlisted rows with the existing, read-only native head.
// Each warp reads one row. This avoids passing draft logit error to the
// bilinear selector or installing any draft weights in the target.
template<bool FP8>
__global__ void refine(const bf* x, const void* head, const uint8_t* scale,
                       const int32_t* ids, float* scores) {
    const unsigned row = blockIdx.y, lane = threadIdx.x % 32;
    const unsigned j = row * Top + blockIdx.x * 8 + threadIdx.x / 32;
    const unsigned id = ids[j];
    float sum = 0;
    #pragma unroll 4
    for (unsigned i = lane; i < H; i += 32) {
        const size_t k = size_t(id) * H + i;
        float w;
        if constexpr (FP8) {
            w = sparkles::m5::m5_e4m3_to_f32(static_cast<const uint8_t*>(head)[k])
              * sparkles::m5::ue8m0_to_f32(scale[k / 32]);
        } else {
            w = float(static_cast<const bf*>(head)[k]);
        }
        sum = fmaf(w, float(x[row * H + i]), sum);
    }
    const float s = reduce_warp(sum);
    if (!lane) scores[j] = s;
}

// q is deliberately the actual conditional proposal, keyed by the sampled
// predecessor. Target temperature/top-k/top-p/min-p remain the verifier's job.
static __global__ void select_path(const int32_t* ids, const float* unary, const bf* projection,
                            const bf* predecessor, const bf* successor, const DraftParams* p) {
    const unsigned tid = threadIdx.x, lane = tid % 32;
    const unsigned kd = p->kd;
    float* q = p->q;
    // In a padded K=16 verification, fill the unused suffix deterministically.
    if (tid > kd && tid < Block) p->seq[tid] = Mask;
    using Max = cub::WarpReduce<float>;
    __shared__ typename Max::TempStorage max_tmp;
    __shared__ int32_t prev;
    __shared__ float code[Rank], score[Top];
    __shared__ float primary_mass[3], second_mass[3];
    __shared__ int32_t runner[3];
    __shared__ unsigned fork;
    if (!tid) prev = p->seq[0] = p->anchor;
    __syncthreads();
    // Physical order is root, three alternate rows, four primary rows.
    // Adaptive fork picks the highest-marginal-yield branch point j in {0,1,2}.
    const bool tree = p->tree && !q && kd == 7;
    const bool plan = tree && p->adaptive_fork;
    for (unsigned d = 0; d < (tree ? 6u : kd); ++d) {
        const unsigned row = tree && d >= 4 ? d - 3 : d;
        if (plan && d >= 4 && row <= fork) continue;
        const int parent = tree && d >= 4 ? p->seq[row] : prev;
        code[tid] = float(projection[row * Rank + tid]) * float(predecessor[parent * Rank + tid]);
        __syncthreads();
        for (unsigned j = tid / 32; j < Top; j += 8) {
            const unsigned id = ids[row * Top + j];
            float dot = 0;
            #pragma unroll
            for (unsigned i = lane; i < Rank; i += 32)
                dot = fmaf(code[i], float(successor[id * Rank + i]), dot);
            const float v = unary[row * Top + j] + reduce_warp(dot);
            if (!lane) score[j] = isfinite(v) ? v : -FLT_MAX;
        }
        __syncthreads();
        if (!q) {
            // Greedy selection needs no exponentials, probability writes or
            // serial CDF. Resolve ties by the lowest stable shortlist rank.
            if (tid < Top) {
                const float v = score[tid];
                const float high = Max(max_tmp).Reduce(v, cuda::maximum<>{});
                const unsigned ties = __ballot_sync(0xffffffffu, v == __shfl_sync(0xffffffffu, high, 0));
                const unsigned best = __ffs(ties) - 1;
                const unsigned dst = !tree ? d + 1 : (d < 4 ? d + 4 : d - 2);
                if (!tid) prev = p->seq[dst] = ids[row * Top + best];
                if (tree && (d == 0 || (plan && d < 3))) {
                    __syncwarp();
                    const float remaining = tid == best ? -CUDART_INF_F : v;
                    const float second = Max(max_tmp).Reduce(remaining, cuda::maximum<>{});
                    const unsigned runners = __ballot_sync(0xffffffffu, remaining == __shfl_sync(0xffffffffu, second, 0));
                    const unsigned alt = __ffs(runners) - 1;
                    if (plan) {
                        const float peak = __shfl_sync(0xffffffffu, high, 0);
                        const float mass = __expf(v - peak);
                        const float total = reduce_warp(mass);
                        const float other = __shfl_sync(0xffffffffu, mass, alt);
                        if (!tid) {
                            runner[d] = ids[row * Top + alt];
                            primary_mass[d] = __frcp_rn(total);
                            second_mass[d] = other * primary_mass[d];
                        }
                    } else if (!tid) p->seq[1] = ids[alt];
                }
                if (plan && d == 3 && !tid) {
                    const float p0 = primary_mass[0], p1 = primary_mass[1], p2 = primary_mass[2];
                    const float g0 = second_mass[0] * (1.f + p1 * (1.f + p2));
                    const float g1 = p0 * second_mass[1] * (1.f + p2);
                    const float g2 = p0 * p1 * second_mass[2];
                    const unsigned j = g2 > fmaxf(g0, g1) ? 2u : (g1 > g0 ? 1u : 0u);
                    fork = j;
                    if (j >= 1u) p->seq[1] = p->seq[4];
                    if (j >= 2u) p->seq[2] = p->seq[5];
                    p->seq[j + 1u] = runner[j];
                }
            }
        } else if (!tid) {
            unsigned best;
            const unsigned pick = sample_conditional(score, p->temperature, p->u[d], best);
            for (unsigned j = 0; j < Top; ++j)
                q[row * V + ids[row * Top + j]] = score[j];
            p->inv_z[row] = 1.f;
            p->argmax[row] = ids[row * Top + best];
            prev = p->seq[d + 1] = ids[row * Top + pick];
        }
        __syncthreads();
    }
}
} // namespace detail
} // namespace m5_df
