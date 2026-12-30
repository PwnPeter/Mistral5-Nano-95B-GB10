#pragma once

#include "m5_engine_internal.h"
#include "m5_common.cuh"
#include "m5_df_attention.cuh"

#include <cassert>
#include <cmath>

namespace m5_df {

// Keep load options per engine so the component harness can compare
// independent CUDA graphs without mutating process-wide environment settings.
struct BodyConfig {
    bool fused;
    bool gate;
};
BodyConfig body_config();
bool load_proposer(M5Engine* eng, std::string& err, BodyConfig config);
// Borrowed device view for parity checks. Valid after a draft on the engine
// stream until the next draft, tap capture, or context commit uses the scratch.
const __nv_bfloat16* proposal_rows(const M5Engine* eng);

namespace gate_detail {
using bf = __nv_bfloat16;

// Reorder each 16x256 tile of the private gate/up matrix in place at load.
// A lane consumes four E2M1 pairs per m16n8k16 instruction. Keep the two
// halves of the original k256 accumulation order (0,1,4,5,... then 2,3,6,7,...)
// and permute the corresponding scale vectors separately below.
static __global__ void retile(uint8_t* data, unsigned cols) {
    __shared__ __align__(16) uint8_t bytes[16][128];
    const unsigned tid = threadIdx.x, row = tid / 4, offset = (tid % 4) * 32;
    auto* p = reinterpret_cast<uint4*>(data + (blockIdx.x * 16 + row) * (cols / 2)
                                       + blockIdx.y * 128 + offset);
    auto* dst = reinterpret_cast<uint4*>(&bytes[row][offset]);
    dst[0] = p[0];
    dst[1] = p[1];
    __syncthreads();
    auto word = [&](unsigned i) {
        const unsigned k = (i / 2) * 4 + 2 * (tid / 32) + i % 2;
        const unsigned c = k * 8 + tid % 4, g = row % 8;
        return unsigned(bytes[g][c]) | (unsigned(bytes[g + 8][c]) << 8)
            | (unsigned(bytes[g][c + 4]) << 16) | (unsigned(bytes[g + 8][c + 4]) << 24);
    };
    p[0] = make_uint4(word(0), word(1), word(2), word(3));
    p[1] = make_uint4(word(4), word(5), word(6), word(7));
}

// Transpose the scale vectors of 16 rows in place at load. Each warp
// then reads two contiguous 128-byte spans per K tile (halving scale DRAM sectors),
// paired with L2::evict_first so cold draft scales never evict hot activations/KV.
static __global__ void stripe_scales(uint8_t* scales, unsigned cols) {
    extern __shared__ uint4 tile[];
    const unsigned tiles = cols / 256;
    auto* stripe = reinterpret_cast<uint4*>(scales + size_t(blockIdx.x) * cols);
    for (unsigned j = threadIdx.x; j < 16 * tiles; j += blockDim.x)
        tile[j] = stripe[j];
    __syncthreads();
    for (unsigned j = threadIdx.x; j < 16 * tiles; j += blockDim.x)
        stripe[j] = tile[(j % 16) * tiles + j / 16];
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void load_scales(const uint8_t* scales, unsigned row, unsigned cols,
                                             unsigned i, uint4& lo, uint4& hi) {
    const auto* stripe = reinterpret_cast<const uint4*>(scales + (row / 16) * cols);
    const unsigned offset = i * 16 + row % 16;
    lo = ld_cs_u4(stripe + offset);
    hi = ld_cs_u4(stripe + offset + 8);
}

__device__ __forceinline__ uint32_t expand(unsigned code, unsigned scale) {
    float x, y;
    sparkles::sm121::e2m1x2_to_f32x2_sm121(code, x, y);
    const auto v = __hmul2(__float22bfloat162_rn(make_float2(x, y)),
                            *reinterpret_cast<const __nv_bfloat162*>(&scale));
    return *reinterpret_cast<const unsigned*>(&v);
}

// One CTA of 4 warps executes retiled SM121 NVFP4 MMA:
//   - FusedGate=true:  2 warps gate + 2 warps up on 32 output channels -> fused SwiGLU.
//   - FusedGate=false: 4 warps compute 64 independent output channels -> coalesced uint4 BF16 store.
// Keeps the exact k256 accumulation order and BF16 conversion boundaries of k_linear_nvfp4_hmma.
template<unsigned Rows, bool FusedGate = true, unsigned Warps = 4>
static __global__ void __launch_bounds__(Warps * 32) project(
        const bf* x, const uint8_t* data, const uint8_t* scales,
        float scale2, unsigned n, unsigned cols, bf* product) {
    using namespace sparkles::sm121;
    static_assert(Rows == 8 || Rows == 16);
    static_assert(Warps == 2 || Warps == 4 || Warps == 8);
    constexpr unsigned Threads = Warps * 32;
    constexpr unsigned HalfW = FusedGate ? (Warps / 2) : Warps;
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const unsigned g = lane / 4, t = lane % 4;
    const unsigned row = FusedGate
        ? (blockIdx.x * (HalfW * 16) + (warp % HalfW) * 16 + (warp / HalfW) * n + g)
        : (blockIdx.x * (Warps * 16) + warp * 16 + g);
    __shared__ union {
        uint4 x[2][Rows][32];
        bf y[2][Rows][HalfW * 16 + 8];
        bf lin_y[Rows][Warps * 16 + 8];
    } sm;
    auto swizzle = [](unsigned r, unsigned col) { return col ^ ((r & 7) * 2); };
    auto stage = [&](unsigned i) {
        #pragma unroll
        for (unsigned j = tid; j < Rows * 32; j += Threads) {
            unsigned r = j / 32, col = j % 32;
            cp_async_ca_16(&sm.x[i % 2][r][swizzle(r, col)], x + r * cols + i * 256 + col * 8, 16);
        }
        cp_async_commit();
    };
    uint4 w0, w1, w2, w3, s0, s1;
    auto load = [&](unsigned i) {
        const auto policy = l2_evict_first_policy();
        const unsigned offset = i * 128 + t * 32;
        ld_evict_first_256b_u8(data + row * (cols / 2) + offset, policy, w0, w1);
        ld_evict_first_256b_u8(data + (row + 8) * (cols / 2) + offset, policy, w2, w3);
        load_scales(scales, row, cols, i, s0, s1);
    };
    // Wave 10 PDL: hoist tile-0 immutable NVFP4 weight + striped scale loads BEFORE fenced ACQBULK,
    // overlapping cold LPDDR5X fetch with the predecessor's final stores.
    load(0);
    sparkles::m5::m5_pdl_wait_fenced(static_cast<uint32_t>(cols == 0xFFFFFFFFu));
    stage(0);
    float4 a{}, b{};
    #pragma unroll 1
    for (unsigned i = 0; i < cols / 256; ++i) {
        cp_async_wait_all();
        __syncthreads();
        if (i + 1 < cols / 256) stage(i + 1);
        auto step = [&](unsigned k, unsigned word, unsigned sc0, unsigned sc1) {
            const unsigned r = (lane % 8) + (Rows == 16 ? (lane / 16) * 8 : 0);
            const unsigned col = swizzle(r, 2 * k + ((lane / 8) % 2));
            const uint4 act = attn_detail::load_tile<false>(&sm.x[i % 2][r][col]);
            const unsigned a0 = expand(word, sc0), a1 = expand(word >> 8, sc1);
            const unsigned a2 = expand(word >> 16, sc0), a3 = expand(word >> 24, sc1);
            mma_m16n8k16_bf16_f32(a.x, a.y, a.z, a.w, a0, a1, a2, a3, act.x, act.y);
            if constexpr (Rows == 16)
                mma_m16n8k16_bf16_f32(b.x, b.y, b.z, b.w, a0, a1, a2, a3, act.z, act.w);
        };
        auto pair = [&](unsigned k, unsigned x0, unsigned x1, unsigned sc0, unsigned sc1) {
            unsigned lo0, hi0, lo1, hi1;
            e4m3x2_to_bf16x2_pair_sm121(sc0, lo0, hi0);
            e4m3x2_to_bf16x2_pair_sm121(sc1, lo1, hi1);
            step(k, x0, lo0, lo1);
            step(k + 1, x1, hi0, hi1);
        };
        pair(0,  w0.x, w0.y, s0.x, s1.x);
        pair(4,  w0.z, w0.w, s0.y, s1.y);
        pair(8,  w1.x, w1.y, s0.z, s1.z);
        pair(12, w1.z, w1.w, s0.w, s1.w);
        const auto v2 = w2, v3 = w3;
        const uint32_t u0_xy = __byte_perm(s0.x, s0.y, 0x7632u);
        const uint32_t u0_zw = __byte_perm(s0.z, s0.w, 0x7632u);
        const uint32_t u1_xy = __byte_perm(s1.x, s1.y, 0x7632u);
        const uint32_t u1_zw = __byte_perm(s1.z, s1.w, 0x7632u);
        if (i + 1 < cols / 256) load(i + 1);
        pair(2,  v2.x, v2.y, u0_xy,       u1_xy);
        pair(6,  v2.z, v2.w, u0_xy >> 16, u1_xy >> 16);
        pair(10, v3.x, v3.y, u0_zw,       u1_zw);
        pair(14, v3.z, v3.w, u0_zw >> 16, u1_zw >> 16);
    }
    __syncthreads();
    if constexpr (FusedGate) {
        auto store = [&](unsigned first, float4 v) {
            const unsigned r = first + 2 * t, c = (warp % HalfW) * 16 + g;
            auto& dst = sm.y[warp / HalfW];
            dst[r][c] = bf(v.x * scale2);
            dst[r + 1][c] = bf(v.y * scale2);
            dst[r][c + 8] = bf(v.z * scale2);
            dst[r + 1][c + 8] = bf(v.w * scale2);
        };
        store(0, a);
        if constexpr (Rows == 16) store(8, b);
        __syncthreads();
        // Wave 10 PDL: let dependent w.down hoist tile-0 NVFP4 weights during SwiGLU stores.
        sparkles::m5::m5_pdl_launch_dependents();
        constexpr unsigned C = HalfW * 16;
        #pragma unroll
        for (unsigned j = tid; j < Rows * C; j += Threads) {
            const unsigned r = j / C, c = j % C;
            const float gate = float(sm.y[0][r][c]);
            product[r * n + blockIdx.x * C + c] =
                bf(__fdividef(gate * float(sm.y[1][r][c]), 1.f + __expf(-gate)));
        }
    } else {
        auto store = [&](unsigned first, float4 v) {
            const unsigned r = first + 2 * t, c = warp * 16 + g;
            sm.lin_y[r][c] = bf(v.x * scale2);
            sm.lin_y[r + 1][c] = bf(v.y * scale2);
            sm.lin_y[r][c + 8] = bf(v.z * scale2);
            sm.lin_y[r + 1][c + 8] = bf(v.w * scale2);
        };
        store(0, a);
        if constexpr (Rows == 16) store(8, b);
        __syncthreads();
        constexpr unsigned C8 = Warps * 2;
        #pragma unroll
        for (unsigned j = tid; j < Rows * C8; j += Threads) {
            const unsigned r = j / C8, c8 = j % C8;
            *reinterpret_cast<uint4*>(product + r * n + blockIdx.x * (Warps * 16) + c8 * 8) =
                *reinterpret_cast<const uint4*>(&sm.lin_y[r][c8 * 8]);
        }
    }
}

// Wave 10: 48-SM-saturating Split-K retiled SM121 NVFP4 linear + striped L2-evict scales + PDL prefetch:
//   - w.down (3072x12288): SplitK=4, Warps=4 -> dim3(48,4)=192 CTAs (4.0x48 SMs)
//   - w.qkv  (5120x3072):  SplitK=3, Warps=4 -> dim3(80,3)=240 CTAs (5.0x48 SMs, 0 tail wave)
//   - w.out  (3072x3072):  SplitK=3, Warps=4 -> dim3(48,3)=144 CTAs (3.0x48 SMs)
//   - conv   (1536x3072):  SplitK=4, Warps=2 -> dim3(48,4)=192 CTAs (4.0x48 SMs)
template<unsigned Rows, unsigned SplitK = 4, unsigned Warps = 4>
static __global__ void __launch_bounds__(Warps * 32) project_splitk(
        const bf* x, const uint8_t* data, const uint8_t* scales,
        float scale2, unsigned n, unsigned cols, float* partial) {
    using namespace sparkles::sm121;
    static_assert(Rows == 8 || Rows == 16);
    static_assert(Warps == 2 || Warps == 4);
    constexpr unsigned Threads = Warps * 32;
    constexpr unsigned ColsPerCta = Warps * 16;
    constexpr unsigned C4 = Warps * 4;
    const unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const unsigned g = lane / 4, t = lane % 4;
    const unsigned row = blockIdx.x * ColsPerCta + warp * 16 + g;
    const unsigned ks = blockIdx.y;
    const unsigned kt_per = (cols / 256) / SplitK;
    const unsigned i_beg = ks * kt_per, i_end = i_beg + kt_per;
    __shared__ union {
        uint4 x[2][Rows][32];
        float y[Rows][ColsPerCta + 4];
    } sm;
    auto swizzle = [](unsigned r, unsigned col) { return col ^ ((r & 7) * 2); };
    auto stage = [&](unsigned i) {
        #pragma unroll
        for (unsigned j = tid; j < Rows * 32; j += Threads) {
            unsigned r = j / 32, col = j % 32;
            cp_async_ca_16(&sm.x[i % 2][r][swizzle(r, col)], x + r * cols + i * 256 + col * 8, 16);
        }
        cp_async_commit();
    };
    uint4 w0, w1, w2, w3, s0, s1;
    auto load = [&](unsigned i) {
        const auto policy = l2_evict_first_policy();
        const unsigned offset = i * 128 + t * 32;
        ld_evict_first_256b_u8(data + size_t(row) * (cols / 2) + offset, policy, w0, w1);
        ld_evict_first_256b_u8(data + size_t(row + 8) * (cols / 2) + offset, policy, w2, w3);
        load_scales(scales, row, cols, i, s0, s1);
    };
    // Wave 10 PDL: hoist tile i_beg immutable NVFP4 weight + striped scale loads BEFORE fenced ACQBULK.
    load(i_beg);
    sparkles::m5::m5_pdl_wait_fenced(static_cast<uint32_t>(cols == 0xFFFFFFFFu));
    stage(i_beg);
    float4 a{}, b{};
    #pragma unroll 1
    for (unsigned i = i_beg; i < i_end; ++i) {
        cp_async_wait_all();
        __syncthreads();
        if (i + 1 < i_end) stage(i + 1);
        auto step = [&](unsigned k, unsigned word, unsigned sc0, unsigned sc1) {
            const unsigned r = (lane % 8) + (Rows == 16 ? (lane / 16) * 8 : 0);
            const unsigned col = swizzle(r, 2 * k + ((lane / 8) % 2));
            const uint4 act = attn_detail::load_tile<false>(&sm.x[i % 2][r][col]);
            const unsigned a0 = expand(word, sc0), a1 = expand(word >> 8, sc1);
            const unsigned a2 = expand(word >> 16, sc0), a3 = expand(word >> 24, sc1);
            mma_m16n8k16_bf16_f32(a.x, a.y, a.z, a.w, a0, a1, a2, a3, act.x, act.y);
            if constexpr (Rows == 16)
                mma_m16n8k16_bf16_f32(b.x, b.y, b.z, b.w, a0, a1, a2, a3, act.z, act.w);
        };
        auto pair = [&](unsigned k, unsigned x0, unsigned x1, unsigned sc0, unsigned sc1) {
            unsigned lo0, hi0, lo1, hi1;
            e4m3x2_to_bf16x2_pair_sm121(sc0, lo0, hi0);
            e4m3x2_to_bf16x2_pair_sm121(sc1, lo1, hi1);
            step(k, x0, lo0, lo1);
            step(k + 1, x1, hi0, hi1);
        };
        pair(0,  w0.x, w0.y, s0.x, s1.x);
        pair(4,  w0.z, w0.w, s0.y, s1.y);
        pair(8,  w1.x, w1.y, s0.z, s1.z);
        pair(12, w1.z, w1.w, s0.w, s1.w);
        const auto v2 = w2, v3 = w3;
        const uint32_t u0_xy = __byte_perm(s0.x, s0.y, 0x7632u);
        const uint32_t u0_zw = __byte_perm(s0.z, s0.w, 0x7632u);
        const uint32_t u1_xy = __byte_perm(s1.x, s1.y, 0x7632u);
        const uint32_t u1_zw = __byte_perm(s1.z, s1.w, 0x7632u);
        if (i + 1 < i_end) load(i + 1);
        pair(2,  v2.x, v2.y, u0_xy,       u1_xy);
        pair(6,  v2.z, v2.w, u0_xy >> 16, u1_xy >> 16);
        pair(10, v3.x, v3.y, u0_zw,       u1_zw);
        pair(14, v3.z, v3.w, u0_zw >> 16, u1_zw >> 16);
    }
    __syncthreads();
    auto store = [&](unsigned first, float4 v) {
        const unsigned r = first + 2 * t, c = warp * 16 + g;
        sm.y[r][c] = v.x * scale2;
        sm.y[r + 1][c] = v.y * scale2;
        sm.y[r][c + 8] = v.z * scale2;
        sm.y[r + 1][c + 8] = v.w * scale2;
    };
    store(0, a);
    if constexpr (Rows == 16) store(8, b);
    __syncthreads();
    float* dst = partial + size_t(ks) * Rows * n;
    #pragma unroll
    for (unsigned j = tid; j < Rows * C4; j += Threads) {
        const unsigned r = j / C4, c4 = j % C4;
        *reinterpret_cast<float4*>(dst + r * n + blockIdx.x * ColsPerCta + c4 * 4) =
            *reinterpret_cast<const float4*>(&sm.y[r][c4 * 4]);
    }
}

template<unsigned SplitK = 4>
static __global__ void reduce_splitk(const float* __restrict__ partial, bf* __restrict__ out, unsigned total) {
    const unsigned idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx >= total) return;
    *reinterpret_cast<uint2*>(out + idx) = reduced_bf16x4<SplitK>(partial, idx, total);
}
} // namespace gate_detail

// Draft-only W4A16 weights. A copy of this descriptor, including a KV slice,
// borrows one allocation tracked by M5Engine. Nothing is written to the source
// matrix or installed in a target descriptor.
class PackedLinear {
    sparkles::m5::M5LinearWeight w_{};
    bool gate_layout_ = false;
    bool linear_retiled_ = false;

public:
    bool valid() const { return w_.data != nullptr; }

    // Load time only. The caller can reuse its BF16 upload buffer on return.
    bool pack(M5Engine* eng, const __nv_bfloat16* src, unsigned n, unsigned k,
              bool fused_gate = false, bool retile_linear = false) {
        if (!eng || !src || !n || !k || (k % 128) || valid()) return false;
        if (fused_gate && (n != 2 * I || k % 256)) return false;
        if (retile_linear && (fused_gate || (n % 32) || (k % 256))) return false;
        // The largest retiled Nano matrix has K=12,288.
        if ((fused_gate || retile_linear) && k > 48u * 1024u) return false;
        const size_t count = size_t(n) * k;
        // E2M1 pairs, then one E4M3 scale per 16 weights. Keeping the last
        // four bytes for the global scale avoids a separate temporary allocation.
        auto* packed = eng->alloc_gpu<uint8_t>(count / 2 + count / 16 + sizeof(float));
        if (!packed) return false;
        auto* scales = packed + count / 2;
        auto* global = reinterpret_cast<float*>(scales + count / 16);
        sparkles::m5::launch_quantize_bf16_to_nvfp4(src, packed, scales, global, n, k, eng->stream);
        if (fused_gate || retile_linear) {
            gate_detail::retile<<<dim3(n / 16, k / 256),64,0,eng->stream>>>(packed, k);
            gate_detail::stripe_scales<<<n / 16,256,k,eng->stream>>>(scales, k);
        }
        float scale2;
        if (cudaPeekAtLastError() != cudaSuccess ||
            cudaMemcpyAsync(&scale2, global, sizeof(float), cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
            cudaStreamSynchronize(eng->stream) != cudaSuccess ||
            !std::isfinite(scale2) || scale2 <= 0.f) return false;
        gate_layout_ = fused_gate;
        linear_retiled_ = retile_linear;
        w_.format = M5_WEIGHT_NVFP4;
        w_.rows = n;
        w_.cols = k;
        w_.data = packed;
        w_.scale = scales;
        w_.scale2 = scale2;
        return true;
    }

    bool has_fused_gate() const { return gate_layout_; }

    bool run_fused_gate(const __nv_bfloat16* x, __nv_bfloat16* out, unsigned rows, cudaStream_t st) const {
        if (!gate_layout_ || (rows != 8 && rows != 16)) return false;
        const auto* data = static_cast<const uint8_t*>(w_.data);
        if (rows == 8)
            sparkles::m5::m5_launch_pdl(gate_detail::project<8, true, 8>, dim3(I / 64), dim3(256), 0, st,
                                        x, data, w_.scale, w_.scale2, I, w_.cols, out);
        else
            sparkles::m5::m5_launch_pdl(gate_detail::project<16, true, 8>, dim3(I / 64), dim3(256), 0, st,
                                        x, data, w_.scale, w_.scale2, I, w_.cols, out);
        return true;
    }

    // The MTP head covers a prefix only. Pack a private full head directly
    // from the native weights when the resident Q2 screen is unavailable.
    bool pack_head(M5Engine* eng, unsigned rows) {
        if (!eng || !rows || valid()) return false;
        const auto& src = eng->lm_head;
        if (!src.data || src.rows < rows || !src.cols || src.cols % 128) return false;
        const size_t count = size_t(rows) * src.cols;
        auto* packed = eng->alloc_gpu<uint8_t>(count / 2 + count / 16 + sizeof(float));
        if (!packed) return false;
        auto* scales = packed + count / 2;
        auto* global = reinterpret_cast<float*>(scales + count / 16);
        float scale2;
        if (!m5_mtp_quantize_lmhead_nvfp4(src, rows, packed, scales, global, &scale2, eng->stream) ||
            !std::isfinite(scale2) || scale2 <= 0.f) return false;
        w_.format = M5_WEIGHT_NVFP4;
        w_.rows = rows;
        w_.cols = src.cols;
        w_.data = packed;
        w_.scale = scales;
        w_.scale2 = scale2;
        return true;
    }

    // K and V are the trailing rows of the concatenated QKV projection.
    // They share its tensor scale and have independent block-scale offsets.
    PackedLinear slice(unsigned first_row, unsigned num_rows) const {
        if (gate_layout_ || linear_retiled_ || !num_rows || first_row >= w_.rows || num_rows > w_.rows - first_row) return {};
        PackedLinear part = *this;
        const size_t start = size_t(first_row) * w_.cols;
        part.w_.data = static_cast<const uint8_t*>(w_.data) + start / 2;
        part.w_.scale = w_.scale + start / 16;
        part.w_.rows = num_rows;
        return part;
    }

    // The caller must consume these partials before reusing attention
    // scratch on this stream. Launches via SM121a PDL so tile-0 weights
    // hoist while the preceding consumer drains its stores.
    template<unsigned SplitK, unsigned Warps>
    bool project_partials(const __nv_bfloat16* x, unsigned t, cudaStream_t st, float* scratch) const {
        constexpr unsigned channels = 16 * Warps;
        if (!linear_retiled_ || !scratch || (t != 8 && t != 16) ||
            w_.cols % (256 * SplitK) || w_.rows % channels ||
            size_t(t) * w_.rows * SplitK > AttnScratchFloats) return false;
        const auto* data = static_cast<const uint8_t*>(w_.data);
        const dim3 grid(w_.rows / channels, SplitK);
        if (t == 8)
            sparkles::m5::m5_launch_pdl(gate_detail::project_splitk<8, SplitK, Warps>, grid, dim3(Warps * 32), 0, st,
                                        x, data, w_.scale, w_.scale2, w_.rows, w_.cols, scratch);
        else
            sparkles::m5::m5_launch_pdl(gate_detail::project_splitk<16, SplitK, Warps>, grid, dim3(Warps * 32), 0, st,
                                        x, data, w_.scale, w_.scale2, w_.rows, w_.cols, scratch);
        return true;
    }

    // M5 dispatches aligned T=5..63 directly to register-unpacking HMMA,
    // including the fixed 16-row noise block. Retiled draft projections use the
    // 64-col/CTA SM121 evict-first kernel at rows=8/16. Large context commits use
    // the existing block-scaled OMMA prefill path. No new scratch in draft graphs.
    void run(const __nv_bfloat16* x, __nv_bfloat16* y, unsigned t, cudaStream_t st, float* splitk_scratch = nullptr) const {
        assert(!gate_layout_);
        if (linear_retiled_) {
            assert(t == 8 || t == 16);
            const auto* data = static_cast<const uint8_t*>(w_.data);
            const unsigned total = t * w_.rows;
            const unsigned blocks = (total / 4 + 255u) / 256u;
            if ((w_.cols == I && w_.rows == H && project_partials<4, 4>(x, t, st, splitk_scratch)) ||
                (w_.cols == H && w_.rows == Delta && project_partials<4, 2>(x, t, st, splitk_scratch))) {
                gate_detail::reduce_splitk<4><<<blocks, 256u, 0, st>>>(splitk_scratch, y, total);
            } else if (w_.cols == H && (w_.rows == H || w_.rows == attn_detail::Stride) &&
                       project_partials<3, 4>(x, t, st, splitk_scratch)) {
                gate_detail::reduce_splitk<3><<<blocks, 256u, 0, st>>>(splitk_scratch, y, total);
            } else if (w_.rows <= 2048u) {
                if (t == 8)
                    sparkles::m5::m5_launch_pdl(gate_detail::project<8, false, 2>, dim3(w_.rows / 32), dim3(64), 0, st,
                                                x, data, w_.scale, w_.scale2, w_.rows, w_.cols, y);
                else
                    sparkles::m5::m5_launch_pdl(gate_detail::project<16, false, 2>, dim3(w_.rows / 32), dim3(64), 0, st,
                                                x, data, w_.scale, w_.scale2, w_.rows, w_.cols, y);
            } else {
                if (t == 8)
                    sparkles::m5::m5_launch_pdl(gate_detail::project<8, false, 4>, dim3(w_.rows / 64), dim3(128), 0, st,
                                                x, data, w_.scale, w_.scale2, w_.rows, w_.cols, y);
                else
                    sparkles::m5::m5_launch_pdl(gate_detail::project<16, false, 4>, dim3(w_.rows / 64), dim3(128), 0, st,
                                                x, data, w_.scale, w_.scale2, w_.rows, w_.cols, y);
            }
            return;
        }
        sparkles::m5::launch_linear_bf16(x, w_, y, t, false, st);
    }

    void logits(const __nv_bfloat16* x, float* out, unsigned t, cudaStream_t st) const {
        assert(!gate_layout_);
        sparkles::m5::launch_lm_head_fp32(x, w_, out, t, st);
    }
};

} // namespace m5_df
