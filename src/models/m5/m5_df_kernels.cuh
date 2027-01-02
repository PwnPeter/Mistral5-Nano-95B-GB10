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
    float *q, *inv_z, *qp;
    int32_t* argmax;
    const int32_t* t1_mtp_dev;
    const bf* mtp_hidden;
    bool tree, adaptive_fork;
    bool dmtp_seed, dmtp_tree, dmtp_inject, dmtp_skip_row0;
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

static __global__ void embeddings(const bf* table, const int32_t* anchors, bf* x,
                                  const DraftParams* dp = nullptr) {
    const unsigned row = blockIdx.x;
    unsigned token = row % Block ? Mask : unsigned(anchors[row / Block]);
    if (row == 1u && dp && dp->dmtp_inject && dp->t1_mtp_dev) {
        const int32_t t1 = *dp->t1_mtp_dev;
        if (t1 >= 0 && unsigned(t1) < V) token = unsigned(t1);
    }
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

template<bool Post, unsigned Pitch = Groups>
__device__ __forceinline__ uint4 conv8(const bf* x, const bf* delta, const bf* base,
                                       const bf* residual, unsigned row, unsigned c) {
    using sparkles::sm121::pack_bf16x4;
    float4 a{}, b{};
    #pragma unroll
    for (unsigned t = 0; t < 4; ++t) {
        if (row >= t) {
            const unsigned k = (Post ? 4 : 0) + t;
            const unsigned di = Pitch == Groups ? row * Delta + k * Groups + c / 16
                                                : k * Pitch + (c / 16) % Pitch;
            const float d = float(delta[di]);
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
    const uint4 v = conv8<false>(x, delta, base, nullptr, row, c);
    // Wave 10 PDL: let dependent w.qkv / w.gate_up launch on idle SMs and prefetch tile-0 weights.
    sparkles::m5::m5_pdl_launch_dependents();
    *reinterpret_cast<uint4*>(out + row * H + c) = v;
}

// One CTA owns 64 groups of 16 channels. The first four taps never
// leave this CTA. Only the post-convolution needs the last four later.
// Signals PDL dependents right before storing df.prepared so w.qkv / w.gate_up
// hoists tile-0 immutable NVFP4 weights concurrently (partial is read before __syncthreads).
static __global__ void conv_pre8_split4(const bf* x, const float* partial, bf* delta,
                                        const bf* base, bf* out) {
    constexpr unsigned pitch = 64;
    static_assert(Groups == 3 * pitch && Delta == 8 * Groups);
    __shared__ __align__(8) bf pre[4 * pitch];
    const unsigned row = blockIdx.y, tap = threadIdx.x / 16, g = (threadIdx.x % 16) * 4;
    const unsigned j = row * Delta + tap * Groups + blockIdx.x * pitch + g;
    const uint2 d = reduced_bf16x4<4>(partial, j, gridDim.y * Delta);
    if (tap < 4) *reinterpret_cast<uint2*>(pre + tap * pitch + g) = d;
    else *reinterpret_cast<uint2*>(delta + j) = d;
    __syncthreads();
    const unsigned c = (blockIdx.x * 128 + threadIdx.x) * 8;
    const uint4 v = conv8<false, pitch>(x, pre, base, nullptr, row, c);
    sparkles::m5::m5_pdl_launch_dependents();
    *reinterpret_cast<uint4*>(out + row * H + c) = v;
}

// A producer leaves its rounded residual row in shared memory for RMSNorm.
// Keep the exact 256-strided sum and eight-warp order of k_rmsnorm_bf16_exact.
// Final consumes rows [1,predicts]; FinalSkip1 skips row 1 (dmtp-seed) and packs rows [2,predicts].
enum class NormSource { Embedding, Post, Final, FinalSkip1 };

template<NormSource Source>
static __global__ void __launch_bounds__(256) body_norm(
        const bf* x, const int32_t* anchor, const bf* delta, const bf* base,
        bf* residual, const bf* gamma, bf* out, const DraftParams* dp = nullptr) {
    using namespace sparkles::sm121;
    constexpr bool last = (Source == NormSource::Final || Source == NormSource::FinalSkip1);
    constexpr unsigned row_bias = (Source == NormSource::FinalSkip1) ? 2u
                                : (Source == NormSource::Final) ? 1u : 0u;
    const unsigned row = blockIdx.x + row_bias;
    if constexpr (Source == NormSource::Final) {
        if (dp && dp->mtp_hidden && blockIdx.x == seed_row(dp->tree)) {
            sparkles::m5::m5_pdl_launch_dependents();
            // MTP already applied its own final RMSNorm. Preserve every BF16 bit.
            for (unsigned i = threadIdx.x; i < H / 8; i += 256)
                reinterpret_cast<uint4*>(out + blockIdx.x * H)[i] =
                    reinterpret_cast<const uint4*>(dp->mtp_hidden)[i];
            return;
        }
    }
    __shared__ __align__(16) bf staged[H];
    __shared__ float partial[8];
    #pragma unroll
    for (unsigned i = threadIdx.x; i < H / 8; i += 256) {
        uint4 v;
        if constexpr (Source == NormSource::Embedding) {
            unsigned id = row ? Mask : unsigned(*anchor);
            if (row == 1u && dp && dp->dmtp_inject && dp->t1_mtp_dev) {
                const int32_t t1 = *dp->t1_mtp_dev;
                if (t1 >= 0 && unsigned(t1) < V) id = unsigned(t1);
            }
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
    // Wave 10 PDL: body_norm occupies only 8-16 SMs; signal dependents so conv.projection
    // spins up on the other 32-40 idle SMs and prefetches cold NVFP4 weights concurrently!
    sparkles::m5::m5_pdl_launch_dependents();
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

// Wave 10: Fused Zero-DRAM-Intermediate Q2 Screening + Warp-Register Top-32 + Parallel Bitonic Merge.
// Default ON (SPARKLES_M5_DF2_FUSED_Q2_TOP32=0 opts out to 2-pass draft_screen + shortlist_2k).
// Combines zero-DRAM warp-register top-32 & deferred multi-group ballot flush (with immediate
// post-flush cutoff tightening) + race-free cross-group prefetch_tile(grp+1, 0) + exact
// w0_hi/w1_hi shift-by-8 Q2 extraction (<0..3>) matching lm_head_q2.cuh bit-for-bit.
inline bool use_fused_q2_top32() {
    static const bool enabled = [] {
        const char* v = std::getenv("SPARKLES_M5_DF2_FUSED_Q2_TOP32");
        if (!v || !*v) return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
               std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0;
    }();
    return enabled;
}

template <int PAIR_IDX>
__device__ __forceinline__ uint32_t df2_q2_extract_w_h2(uint32_t w_u32, uint32_t sc_h2, uint32_t mn_h2) {
    // The half2 magic constant only accepts the low byte of each half.
    // The caller shifts both upper bytes down before decoding pairs 4..7.
    static_assert(PAIR_IDX >= 0 && PAIR_IDX < 4);
    return sparkles::sm121::lm_head_q2::detail::q2_extract_w_h2<PAIR_IDX>(w_u32, sc_h2, mn_h2);
}

__device__ __forceinline__ void df2_q2_unpack_meta_h2(uint32_t m_u32, uint32_t& sc_h2, uint32_t& mn_h2) {
    sparkles::sm121::lm_head_q2::detail::unpack_meta_h2(m_u32, sc_h2, mn_h2);
}

__device__ __forceinline__ uint64_t df2_q2_make_key(float x, uint32_t row_id) {
    const uint32_t u = __float_as_uint(isfinite(x) ? (x == 0.f ? 0.f : x) : -FLT_MAX);
    return Q2ScreenLayout::key(u, row_id);
}

__device__ __forceinline__ float df2_q2_decode_key(uint64_t key) {
    const uint32_t ord = uint32_t(key >> 32);
    return __uint_as_float(ord ^ ((ord >> 31) ? 0x80000000u : 0xffffffffu));
}

// Two resident 256-thread blocks per SM, bounded by the score arena.
// The GB10 launch uses 96 lists (2 CTAs/SM x 48 SMs, 0 register spills).
constexpr unsigned MaxQ2Blocks = 192u;
static_assert((MaxQ2Blocks + 1u) * Top <= FirstPass);
inline unsigned fused_q2_blocks() {
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        sms <= 0) return 0u;
    return std::min(MaxQ2Blocks, 2u * unsigned(sms));
}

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

__device__ __forceinline__ uint64_t df2_warp_bitonic_merge_top32_desc(uint64_t a_desc, uint64_t b_desc, uint32_t lane) {
    const uint64_t b_asc = __shfl_sync(0xffffffffu, b_desc, int(31u - lane));
    uint64_t v = (a_desc >= b_asc) ? a_desc : b_asc;
    #pragma unroll
    for (uint32_t j = 16u; j > 0u; j >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, v, (int)j);
        const bool lo = ((lane & j) == 0u);
        v = lo ? (v >= o ? v : o) : (v <= o ? v : o);
    }
    return v;
}

template <unsigned MAX_ROWS>
static __global__ void __launch_bounds__(256, 2) k_df2_q2_screen_top32(
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ meta,
    const __half* __restrict__ x_fp16,
    const float* __restrict__ x_scale,
    uint32_t rows,
    uint32_t vocab,
    float* __restrict__ out_scores,
    int32_t* __restrict__ out_ids)
{
    static_assert(MAX_ROWS <= 7u && H == 3072u);
    constexpr unsigned H_Q4 = H >> 2;
    constexpr unsigned K_TILES = H >> 8;
    // A warp owns the running top 32 for one row. Other warps feed it
    // raw logits for one group of 128 IDs. Two score banks for MAX_ROWS<=6
    // (4 rows = 29,696 B; 6 rows dmtp-seed = 44,544 B <= 48 KiB, 2 CTAs/SM!)
    // eliminate 2,048 trailing __syncthreads() barriers; 7 rows uses 1 bank (48,384 B).
    __shared__ uint2 panel[MAX_ROWS][H_Q4];
    constexpr unsigned Banks = MAX_ROWS <= 6u ? 2u : 1u;
    __shared__ float scores[Banks][MAX_ROWS][128];
    __shared__ uint64_t pending[MAX_ROWS][32];
    uint64_t best = 0ull;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint2* x_q4_g = reinterpret_cast<const uint2*>(x_fp16);
    for (uint32_t idx = tid; idx < rows * H_Q4; idx += 256u) {
        const uint32_t tok  = idx / H_Q4;
        const uint32_t col  = idx - tok * H_Q4;
        const uint32_t kt   = col >> 6;
        const uint32_t c_in = col & 63u;
        const uint32_t cs   = c_in ^ ((tok & 3u) << 2) ^ (c_in >> 4);
        panel[tok][(kt << 6) | cs] = x_q4_g[size_t(tok) * H_Q4 + col];
    }
    __syncthreads();

    const uint32_t total_groups = vocab / 128u;
    const uint32_t grp_beg = Q2ScreenLayout::boundary(blockIdx.x, total_groups, gridDim.x);
    const uint32_t grp_end = Q2ScreenLayout::boundary(blockIdx.x + 1u, total_groups, gridDim.x);
    const uint32_t* meta_u32 = reinterpret_cast<const uint32_t*>(meta);
    const uint64_t l2_pol = sparkles::sm121::l2_evict_first_policy();
    const uint32_t tok0 = t << 1;
    const uint32_t tok1 = tok0 + 1u;
    const float scale = (warp < rows) ? x_scale[warp] : 0.f;
    const unsigned dest = Q2ScreenLayout::column(tok0, warp * 16u + g);

    // Carry a partial ballot across groups (minimizes bitonic sort+merge rounds).
    unsigned count = 0u;
    auto flush = [&]() {
        __syncwarp();
        const uint64_t v = (lane < count) ? pending[warp][lane] : 0ull;
        __syncwarp();
        best = df2_warp_bitonic_merge_top32_desc(best, df2_warp_bitonic_sort32_desc(v, lane), lane);
        count = 0u;
    };

    // Race-free cross-group software pipelining into warp-private registers (immutable codes/meta).
    uint4 nx{}, ny{}, nm{};
    auto prefetch_tile = [&](uint32_t grp_id, uint32_t kt) {
        const uint32_t rt = (grp_id << 3) + warp;
        const uint32_t k0 = kt << 8;
        sparkles::sm121::ld_evict_first_256b_u8(codes + uint64_t(rt) * H + k0 + (lane << 3), l2_pol, nx, ny);
        nm = sparkles::sm121::ld_evict_first_u4(meta_u32 + uint64_t(rt) * (H >> 1) + (k0 >> 1) + (lane << 2), l2_pol);
    };
    if (grp_beg < grp_end) prefetch_tile(grp_beg, 0u);

    for (uint32_t grp = grp_beg; grp < grp_end; ++grp) {
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;

        #pragma unroll 1
        for (uint32_t kt = 0u; kt < K_TILES; ++kt) {
            const uint4 c0 = nx, c1 = ny, m01 = nm;
            if (kt + 1u < K_TILES) {
                prefetch_tile(grp, kt + 1u);
            } else if (grp + 1u < grp_end) {
                prefetch_tile(grp + 1u, 0u);
            }
            const uint32_t kt_off = kt << 6;

            auto run_u32_4steps = [&](uint32_t w0_u32, uint32_t w1_u32,
                                      uint32_t sc0, uint32_t mn0, uint32_t sc1, uint32_t mn1,
                                      uint32_t s_base) {
                const uint32_t tok = g;
                const uint32_t row_safe = (tok < rows) ? tok : 0u;
                const uint32_t sw_mask = ((row_safe & 3u) << 2) ^ t;
                auto mma_step = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t step) {
                    const uint32_t c_idx = (t << 4) + s_base + step;
                    const uint2 xv = panel[row_safe][kt_off | (c_idx ^ sw_mask)];
                    sparkles::sm121::mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                };
                mma_step(df2_q2_extract_w_h2<0>(w0_u32, sc0, mn0), df2_q2_extract_w_h2<0>(w1_u32, sc1, mn1),
                         df2_q2_extract_w_h2<1>(w0_u32, sc0, mn0), df2_q2_extract_w_h2<1>(w1_u32, sc1, mn1), 0u);
                mma_step(df2_q2_extract_w_h2<2>(w0_u32, sc0, mn0), df2_q2_extract_w_h2<2>(w1_u32, sc1, mn1),
                         df2_q2_extract_w_h2<3>(w0_u32, sc0, mn0), df2_q2_extract_w_h2<3>(w1_u32, sc1, mn1), 1u);
                const uint32_t w0_hi = Q2ScreenLayout::upper_bytes(w0_u32);
                const uint32_t w1_hi = Q2ScreenLayout::upper_bytes(w1_u32);
                mma_step(df2_q2_extract_w_h2<0>(w0_hi, sc0, mn0), df2_q2_extract_w_h2<0>(w1_hi, sc1, mn1),
                         df2_q2_extract_w_h2<1>(w0_hi, sc0, mn0), df2_q2_extract_w_h2<1>(w1_hi, sc1, mn1), 2u);
                mma_step(df2_q2_extract_w_h2<2>(w0_hi, sc0, mn0), df2_q2_extract_w_h2<2>(w1_hi, sc1, mn1),
                         df2_q2_extract_w_h2<3>(w0_hi, sc0, mn0), df2_q2_extract_w_h2<3>(w1_hi, sc1, mn1), 3u);
            };

            uint32_t sc0a, mn0a, sc1a, mn1a;
            df2_q2_unpack_meta_h2(m01.x, sc0a, mn0a);
            df2_q2_unpack_meta_h2(m01.z, sc1a, mn1a);
            run_u32_4steps(c0.x, c1.x, sc0a, mn0a, sc1a, mn1a, 0u);
            run_u32_4steps(c0.y, c1.y, sc0a, mn0a, sc1a, mn1a, 4u);

            uint32_t sc0b, mn0b, sc1b, mn1b;
            df2_q2_unpack_meta_h2(m01.y, sc0b, mn0b);
            df2_q2_unpack_meta_h2(m01.w, sc1b, mn1b);
            run_u32_4steps(c0.z, c1.z, sc0b, mn0b, sc1b, mn1b, 8u);
            run_u32_4steps(c0.w, c1.w, sc0b, mn0b, sc1b, mn1b, 12u);
        }

        auto& raw = scores[grp % Banks];
        // XOR the output column within the 32-bank group to let the four
        // token pairs write distinct banks. Each reader inverts its own XOR.
        if (tok0 < rows) {
            raw[tok0][dest] = d0;
            raw[tok0][dest ^ 8u] = d2;
        }
        if (tok1 < rows) {
            raw[tok1][dest] = d1;
            raw[tok1][dest ^ 8u] = d3;
        }
        __syncthreads();
        if (warp < rows) {
            uint64_t floor = __shfl_sync(0xffffffffu, best, 31);
            #pragma unroll 1
            for (unsigned q = 0u; q < 128u; q += 32u) {
                const unsigned col = q + lane;
                const uint64_t key = df2_q2_make_key(raw[warp][Q2ScreenLayout::column(warp, col)] * scale, grp * 128u + col);
                const bool hit = (key > floor);
                const unsigned mask = __ballot_sync(0xffffffffu, hit);
                const unsigned added = __popc(mask);
                if (count + added > Top) {
                    flush();
                    floor = __shfl_sync(0xffffffffu, best, 31);
                }
                if (hit) {
                    const unsigned rank = __popc(mask & ((1u << lane) - 1u));
                    pending[warp][count + rank] = key;
                }
                count += added;
            }
            // Seed the cutoff after the first group. Thereafter merge
            // only full buffers or the last incomplete ballot.
            if (Q2ScreenLayout::drain(count, grp + 1u == grp_end)) flush();
        }
        // With two banks, the next publication barrier also retires
        // every reader of this bank before any writer can reuse it.
        if constexpr (Banks == 1u) {
            if (grp + 1u < grp_end) __syncthreads();
        }
    }

    if (warp < rows) {
        const size_t dst = (size_t(warp) * gridDim.x + blockIdx.x) * Top + lane;
        out_scores[dst] = df2_q2_decode_key(best);
        out_ids[dst]    = int32_t(~uint32_t(best));
    }
}

static __global__ void __launch_bounds__(256) merge_q2_lists(
    const float* __restrict__ in, const int32_t* __restrict__ ids,
    unsigned n, float* __restrict__ scores, int32_t* __restrict__ out)
{
    static_assert(Top == 32u);
    __shared__ uint64_t partial[8][Top];
    const unsigned row = blockIdx.y, warp = threadIdx.x / 32u, lane = threadIdx.x % 32u;
    uint64_t best = 0ull;
    #pragma unroll 2
    for (unsigned list = warp; list < n / Top; list += 8u) {
        const unsigned j = row * n + list * Top + lane;
        const int id = ids[j];
        const uint64_t next = (id >= 0 && id != INT32_MAX) ? df2_q2_make_key(in[j], unsigned(id)) : 0ull;
        best = (list < 8u) ? next : df2_warp_bitonic_merge_top32_desc(best, next, lane);
    }
    #pragma unroll
    for (unsigned stride = 4u; stride; stride >>= 1) {
        if (warp >= stride && warp < 2u * stride) partial[warp][lane] = best;
        __syncthreads();
        if (warp < stride) best = df2_warp_bitonic_merge_top32_desc(best, partial[warp + stride][lane], lane);
    }
    // Wave 10 PDL: let dependent refine<FP8> launch early and stage df.normed into SMEM
    // before waiting for the final 32 shortlisted IDs.
    sparkles::m5::m5_pdl_launch_dependents();
    if (warp == 0u) {
        scores[row * Top + lane] = df2_q2_decode_key(best);
        out[row * Top + lane]    = int32_t(~uint32_t(best));
    }
}

inline bool launch_fused_q2_top32(
    const uint32_t* codes, const void* meta, const void* x_fp16, const float* x_scale,
    unsigned rows, unsigned vocab, float* scores, int32_t* ids, cudaStream_t st,
    unsigned blocks = fused_q2_blocks())
{
    if (!blocks || blocks > MaxQ2Blocks || vocab > V || vocab < blocks * 128u || !scores || !ids) return false;
    if (!codes || !meta || !x_fp16 || !x_scale || rows == 0u || rows > 7u || (vocab % 128u) != 0u) return false;
    const unsigned first = blocks * Top;
    const size_t stage_off = size_t(rows) * Top;
    if (rows <= 4u) {
        k_df2_q2_screen_top32<4u><<<blocks, 256u, 0, st>>>(
            codes, reinterpret_cast<const __half2*>(meta),
            reinterpret_cast<const __half*>(x_fp16), x_scale,
            rows, vocab, scores + stage_off, ids + stage_off);
    } else if (rows <= 6u) {
        k_df2_q2_screen_top32<6u><<<blocks, 256u, 0, st>>>(
            codes, reinterpret_cast<const __half2*>(meta),
            reinterpret_cast<const __half*>(x_fp16), x_scale,
            rows, vocab, scores + stage_off, ids + stage_off);
    } else {
        k_df2_q2_screen_top32<7u><<<blocks, 256u, 0, st>>>(
            codes, reinterpret_cast<const __half2*>(meta),
            reinterpret_cast<const __half*>(x_fp16), x_scale,
            rows, vocab, scores + stage_off, ids + stage_off);
    }
    merge_q2_lists<<<dim3(1u, rows), 256u, 0, st>>>(scores + stage_off, ids + stage_off, first, scores, ids);
    return true;
}

// Refine only 32 shortlisted rows with the existing, read-only native head.
// Wave 10: Vectorized 256-bit MXFP8 / 128-bit BF16 shortlist refine with SMEM x-reuse
// + PDL overlap (stages immutable df.normed into SMEM before fenced ACQBULK + coherent ids load).
template<bool FP8>
__global__ void __launch_bounds__(256) refine(const bf* __restrict__ x, const void* __restrict__ head,
                       const uint8_t* __restrict__ scale,
                       const int32_t* __restrict__ ids, float* __restrict__ scores) {
    static_assert((H % 32u) == 0u);
    constexpr unsigned VEC8 = H >> 3;
    __shared__ __align__(16) uint4 s_x[VEC8];
    const unsigned row  = blockIdx.y;
    const unsigned tid  = threadIdx.x;
    const unsigned lane = tid & 31u;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x + size_t(row) * H);
    for (unsigned v = tid; v < VEC8; v += 256u) {
        s_x[v] = sparkles::m5::m5_pdl_ld_u4(x_u4 + v);
    }
    __syncthreads();

    sparkles::m5::m5_pdl_wait_fenced(static_cast<uint32_t>(head == nullptr));
    const unsigned j  = row * Top + blockIdx.x * 8u + (tid >> 5);
    const unsigned id = static_cast<unsigned>(sparkles::m5::m5_pdl_ld_i32(&ids[j]));
    float sum = 0.0f;
    const uint64_t l2_pol = sparkles::m5::l2_evict_first_policy();
    if constexpr (FP8) {
        constexpr unsigned N_BLKS = H >> 5;
        const uint8_t* w_row = static_cast<const uint8_t*>(head) + size_t(id) * H;
        const uint8_t* s_row = scale + size_t(id) * N_BLKS;
        #pragma unroll
        for (unsigned blk = lane; blk < N_BLKS; blk += 32u) {
            uint4 wa, wb;
            sparkles::m5::m5_ld_evict_first_256b(w_row + (blk << 5), l2_pol, wa, wb);
            const float sc = sparkles::m5::ue8m0_to_f32(s_row[blk]);
            const unsigned xv = blk << 2;
            float d = 0.0f;
            d = sparkles::m5::m5_e4m3x16_bf16x16_fma(d, wa, s_x[xv + 0u], s_x[xv + 1u]);
            d = sparkles::m5::m5_e4m3x16_bf16x16_fma(d, wb, s_x[xv + 2u], s_x[xv + 3u]);
            sum = fmaf(d, sc, sum);
        }
    } else {
        const uint4* w_row = reinterpret_cast<const uint4*>(static_cast<const bf*>(head) + size_t(id) * H);
        #pragma unroll 4
        for (unsigned v = lane; v < VEC8; v += 32u) {
            const uint4 w4 = sparkles::m5::m5_ld_evict_first_128b(w_row + v, l2_pol);
            const uint4 x4 = s_x[v];
            sum = fmaf(sparkles::m5::bf16x2_lo_f32(w4.x), sparkles::m5::bf16x2_lo_f32(x4.x), sum);
            sum = fmaf(sparkles::m5::bf16x2_hi_f32(w4.x), sparkles::m5::bf16x2_hi_f32(x4.x), sum);
            sum = fmaf(sparkles::m5::bf16x2_lo_f32(w4.y), sparkles::m5::bf16x2_lo_f32(x4.y), sum);
            sum = fmaf(sparkles::m5::bf16x2_hi_f32(w4.y), sparkles::m5::bf16x2_hi_f32(x4.y), sum);
            sum = fmaf(sparkles::m5::bf16x2_lo_f32(w4.z), sparkles::m5::bf16x2_lo_f32(x4.z), sum);
            sum = fmaf(sparkles::m5::bf16x2_hi_f32(w4.z), sparkles::m5::bf16x2_hi_f32(x4.z), sum);
            sum = fmaf(sparkles::m5::bf16x2_lo_f32(w4.w), sparkles::m5::bf16x2_lo_f32(x4.w), sum);
            sum = fmaf(sparkles::m5::bf16x2_hi_f32(w4.w), sparkles::m5::bf16x2_hi_f32(x4.w), sum);
        }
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
    __shared__ int32_t t1_mtp_val;
    __shared__ float code[Rank], score[Top];
    __shared__ float primary_mass[3], second_mass[3];
    __shared__ int32_t runner[3];
    __shared__ unsigned fork;
    __shared__ bool dmtp_dual_root;
    // Physical order is root, three alternate rows, four primary rows.
    // Adaptive fork picks the highest-marginal-yield branch point j in {0,1,2}.
    // In dmtp-tree8: if T1_mtp != T1_df2, dual-root verifies {T1_mtp -> DF2(T1_mtp)}
    // on Primary (seq[4..7]) and {T1_df2 -> DF2(T1_df2)} on Alternate (seq[1..3]);
    // when equal, allocates the alternate fork deeper at j in {1,2}.
    const bool tree        = p->tree && !q && kd == 7;
    const bool plan        = tree && p->adaptive_fork;
    const bool seeded      = p->mtp_hidden || p->t1_mtp_dev;
    const bool dmtp_linear = !tree && p->dmtp_seed && seeded;
    const bool dmtp_tree   = tree && p->dmtp_tree && seeded;
    int32_t seed = -1;
    if (p->mtp_hidden && tid < Top) {
        // The seed has no DF2 predecessor term. Resolve native score ties
        // by token ID, independently of the Q2 shortlist order.
        const unsigned i = seed_row(tree) * Top + tid;
        const float v = isfinite(unary[i]) ? unary[i] : -FLT_MAX;
        const float high = Max(max_tmp).Reduce(v, cuda::maximum<>{});
        seed = __reduce_min_sync(0xffffffffu, v == __shfl_sync(0xffffffffu, high, 0) ? ids[i] : int(V));
    }
    if (!tid) {
        p->seq[0] = p->anchor;
        prev = p->anchor;
        fork = 0u;
        dmtp_dual_root = false;
        t1_mtp_val = -1;
        if (dmtp_linear || dmtp_tree) {
            const int32_t raw_t1 = p->mtp_hidden ? seed : *p->t1_mtp_dev;
            if (raw_t1 >= 0 && unsigned(raw_t1) < V) {
                t1_mtp_val = raw_t1;
                if (dmtp_linear) {
                    prev = p->seq[1] = raw_t1;
                    if (p->qp) p->qp[0] = 1.0f;
                }
            }
        }
    }
    __syncthreads();
    const unsigned d_start    = (dmtp_linear && t1_mtp_val >= 0) ? 1u : 0u;
    const unsigned cand_shift = (dmtp_linear && p->dmtp_skip_row0) ? 1u : 0u;
    for (unsigned d = d_start; d < (tree ? 6u : kd); ++d) {
        const unsigned row = tree && d >= 4 ? d - 3 : d;
        if ((plan || dmtp_tree) && d >= 4 && row <= fork) continue;
        const unsigned cand_row = (dmtp_linear && cand_shift)
                                      ? (d >= cand_shift ? d - cand_shift : 0u)
                                      : row;
        const int parent = tree && d >= 4 ? p->seq[row] : prev;
        code[tid] = float(projection[row * Rank + tid]) * float(predecessor[parent * Rank + tid]);
        __syncthreads();
        for (unsigned j = tid / 32; j < Top; j += 8) {
            const unsigned id = ids[cand_row * Top + j];
            float dot = 0;
            #pragma unroll
            for (unsigned i = lane; i < Rank; i += 32)
                dot = fmaf(code[i], float(successor[id * Rank + i]), dot);
            const float v = unary[cand_row * Top + j] + reduce_warp(dot);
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
                const int32_t top_id = ids[cand_row * Top + best];
                if (!tid) {
                    if (dmtp_tree && d == 0 && t1_mtp_val >= 0 && t1_mtp_val != top_id) {
                        dmtp_dual_root = true;
                        fork = 0u;
                        prev = p->seq[4] = t1_mtp_val;
                        p->seq[1] = top_id;
                    } else {
                        prev = p->seq[dst] = top_id;
                    }
                }
                // PlusTen-AI P3342 dfl_conf32: single-warp 32-candidate softmax at T=1 (0 extra launches).
                const bool need_conf = (p->qp && (!tree || d < 4u) && d < MaxDepth) ||
                                       (tree && plan && d < 3u);
                float conf_mass = 0.0f;
                float conf_inv_total = 0.0f;
                if (need_conf) {
                    const float peak = __shfl_sync(0xffffffffu, high, 0);
                    conf_mass = isfinite(peak) ? __expf(v - peak) : 0.0f;
                    const float total = reduce_warp(conf_mass);
                    conf_inv_total = (total > 0.0f) ? __frcp_rn(total) : 0.0f;
                    if (!tid && p->qp && (!tree || d < 4u) && d < MaxDepth) {
                        p->qp[d] = conf_inv_total;
                    }
                }
                if (tree && (d == 0 || (plan && d < 3))) {
                    __syncwarp();
                    const float remaining = tid == best ? -CUDART_INF_F : v;
                    const float second = Max(max_tmp).Reduce(remaining, cuda::maximum<>{});
                    const unsigned runners = __ballot_sync(0xffffffffu, remaining == __shfl_sync(0xffffffffu, second, 0));
                    const unsigned alt = __ffs(runners) - 1;
                    if (plan) {
                        const float other = __shfl_sync(0xffffffffu, conf_mass, alt);
                        if (!tid) {
                            runner[d] = ids[cand_row * Top + alt];
                            primary_mass[d] = conf_inv_total;
                            second_mass[d] = other * conf_inv_total;
                        }
                    } else if (!tid) {
                        if (!dmtp_dual_root) p->seq[1] = ids[alt];
                        if (dmtp_tree) p->seq[kd + 1] = ids[alt];
                    }
                }
                if (plan && d == 3 && !tid) {
                    const float p0 = primary_mass[0], p1 = primary_mass[1], p2 = primary_mass[2];
                    const float g0 = second_mass[0] * (1.f + p1 * (1.f + p2));
                    const float g1 = p0 * second_mass[1] * (1.f + p2);
                    const float g2 = p0 * p1 * second_mass[2];
                    // Past the verified rows: the second root of the tree without MTP.
                    if (dmtp_tree)
                        p->seq[kd + 1] = DmtpTreePlan::resolve(-1, -1, true, g0, g1, g2).fork ? -1 : runner[0];
                    if (!dmtp_dual_root) {
                        const auto res = DmtpTreePlan::resolve(
                            dmtp_tree ? t1_mtp_val : -1, p->seq[4], true, g0, g1, g2);
                        const unsigned j = res.fork;
                        fork = j;
                        if (j >= 1u) p->seq[1] = p->seq[4];
                        if (j >= 2u) p->seq[2] = p->seq[5];
                        p->seq[j + 1u] = runner[j];
                    }
                }
            }
        } else if (!tid) {
            unsigned best;
            const unsigned pick = sample_conditional(score, p->temperature, p->u[d], best);
            for (unsigned j = 0; j < Top; ++j)
                q[row * V + ids[cand_row * Top + j]] = score[j];
            p->inv_z[row] = 1.f;
            p->argmax[row] = ids[cand_row * Top + best];
            prev = p->seq[d + 1] = ids[cand_row * Top + pick];
        }
        __syncthreads();
    }
}
} // namespace detail
} // namespace m5_df
