/* Exhaustive bit-exactness test for the CUDA 13.0 / PTX 8.8 FP8 (E4M3) and FP4 (E2M1) conversion
 * paths in src/core/sm121_primitives.cuh and the m5 decode helpers in src/models/m5/m5_common.cuh.
 *
 * Checks, for EVERY E4M3x2 (65536) and E2M1x2 (256) input:
 *   1. the FP32-direct converters (e4m3x2_to_f32x2_sm121, e4m3x4_to_f32x4_sm121,
 *      e2m1x2_to_f32x2_sm121, e2m1x8_to_f32x8_sm121) == the BF16x2 polyfill unpacked to FP32,
 *   2. both == an independent software decode of the format (NaN <-> NaN),
 *   3. with -DSPARKLES_TEST_NATIVE_CVT (CUDA 13.4+ native conversion intrinsics), the
 *      polyfill == the native BF16x2 conversion instruction bit for bit,
 * and, on random inputs, that every rewritten dot / FMA helper returns bit-identical results to its
 * pre-Wave-1 formulation (BF16x2 polyfill + bf16x2_{lo,hi}_f32 unpack, same FMA order).
 *
 * Build & run on any sm_120a / sm_121a GPU, e.g.:
 *   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -Isrc -Isrc/core -Isrc/models/m5 \
 *        tests/test_sm121_fp8_cvt_exact.cu -o build/test_sm121_fp8_cvt_exact && ./build/test_sm121_fp8_cvt_exact
 */
#include "core/sm121_primitives.cuh"
#include "m5_common.cuh"

#include <cuda_runtime.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace sparkles::sm121;
using namespace sparkles::m5;

#define CUDA_OK(x)                                                                      \
    do {                                                                                \
        cudaError_t e_ = (x);                                                           \
        if (e_ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(2);                                                               \
        }                                                                               \
    } while (0)

/* ---------------------------------------------------------------------------------------------
 * Pre-Wave-1 reference formulations (verbatim polyfill: f16x2 -> 2x f32 -> bf16x2 pack).
 * ------------------------------------------------------------------------------------------- */
__device__ __forceinline__ uint32_t ref_e4m3x2_to_bf16x2(uint16_t u) {
    uint32_t out;
    asm("{ .reg .b32 _ct; .reg .b16 _ch0, _ch1; .reg .f32 _cf0, _cf1; cvt.rn.f16x2.e4m3x2 _ct, %1; mov.b32 {_ch0, _ch1}, _ct; cvt.f32.f16 _cf0, _ch0; cvt.f32.f16 _cf1, _ch1; cvt.rn.bf16x2.f32 %0, _cf1, _cf0; }" : "=r"(out) : "h"(u));
    return out;
}

__device__ __forceinline__ uint32_t ref_e2m1x2_to_bf16x2(uint32_t byte_val) {
    uint32_t out;
    asm("{ .reg .b8 qb; cvt.u8.u32 qb, %1;\n\t"
        "{ .reg .b32 _ct; .reg .b16 _ch0, _ch1; .reg .f32 _cf0, _cf1; cvt.rn.f16x2.e2m1x2 _ct, qb; mov.b32 {_ch0, _ch1}, _ct; cvt.f32.f16 _cf0, _ch0; cvt.f32.f16 _cf1, _ch1; cvt.rn.bf16x2.f32 %0, _cf1, _cf0; } }"
        : "=r"(out) : "r"(byte_val));
    return out;
}

#if defined(SPARKLES_TEST_NATIVE_CVT)
// Keep the optional native-instruction oracle separate from the PTX 8.8
// implementation under test. CUDA 13.4 exposes both packed conversions.
__device__ __forceinline__ uint32_t native_e4m3x2_to_bf16x2(uint16_t u) {
    const auto raw = __nv_cvt_fp8x2_to_bf162raw(u, __NV_E4M3);
    return uint32_t(raw.x) | (uint32_t(raw.y) << 16);
}
__device__ __forceinline__ uint32_t native_e2m1x2_to_bf16x2(uint32_t byte_val) {
    const auto raw = __nv_cvt_fp4x2_to_bf162raw(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
    return uint32_t(raw.x) | (uint32_t(raw.y) << 16);
}
#endif

__device__ __forceinline__ void ref_e4m3x4_to_f32x4(uint32_t q, float& a, float& b, float& c, float& d) {
    const uint32_t w01 = ref_e4m3x2_to_bf16x2((uint16_t)(q & 0xFFFFu));
    const uint32_t w23 = ref_e4m3x2_to_bf16x2((uint16_t)(q >> 16));
    a = bf16x2_lo_f32(w01); b = bf16x2_hi_f32(w01);
    c = bf16x2_lo_f32(w23); d = bf16x2_hi_f32(w23);
}

__device__ __forceinline__ void ref_e2m1x8_to_f32x8(uint32_t q, float (&f)[8]) {
    for (int k = 0; k < 4; ++k) {
        const uint32_t w = ref_e2m1x2_to_bf16x2(q >> (8 * k));
        f[2 * k] = bf16x2_lo_f32(w);
        f[2 * k + 1] = bf16x2_hi_f32(w);
    }
}

/* ---------------------------------------------------------------------------------------------
 * Exhaustive element kernels: out[i * 8 + j] = raw FP32 bits.
 * ------------------------------------------------------------------------------------------- */
__global__ void k_e4m3x2_all(uint32_t* out) {
    const uint32_t u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= 65536u) return;
    const uint32_t ref = ref_e4m3x2_to_bf16x2((uint16_t)u);
    float lo, hi;
    e4m3x2_to_f32x2_sm121((uint16_t)u, lo, hi);
    /* x4 variant: exercise both halves (low pair = u, high pair = bit-reversed u). */
    const uint32_t v = __brev(u) >> 16;
    float f0, f1, f2, f3;
    e4m3x4_to_f32x4_sm121(u | (v << 16), f0, f1, f2, f3);
    const uint32_t refv = ref_e4m3x2_to_bf16x2((uint16_t)v);
    uint32_t* o = out + (size_t)u * 10u;
    o[0] = __float_as_uint(bf16x2_lo_f32(ref)); o[1] = __float_as_uint(bf16x2_hi_f32(ref));
    o[2] = __float_as_uint(lo);                 o[3] = __float_as_uint(hi);
    o[4] = __float_as_uint(f0); o[5] = __float_as_uint(f1);
    o[6] = __float_as_uint(f2); o[7] = __float_as_uint(f3);
    o[8] = __float_as_uint(bf16x2_lo_f32(refv)); o[9] = __float_as_uint(bf16x2_hi_f32(refv));
#if defined(SPARKLES_TEST_NATIVE_CVT)
    const uint32_t nat = native_e4m3x2_to_bf16x2((uint16_t)u);
    if (nat != ref && !(isnan(bf16x2_lo_f32(nat)) || isnan(bf16x2_hi_f32(nat)))) o[0] = 0xDEADBEEFu;
#endif
}

__global__ void k_e2m1x2_all(uint32_t* out) {
    const uint32_t b = threadIdx.x;
    if (b >= 256u) return;
    const uint32_t ref = ref_e2m1x2_to_bf16x2(b);
    float lo, hi;
    e2m1x2_to_f32x2_sm121(b, lo, hi);
    float f[8];
    e2m1x8_to_f32x8_sm121(b | (b << 8) | ((255u - b) << 16) | (b << 24), f);
    float g[8];
    ref_e2m1x8_to_f32x8(b | (b << 8) | ((255u - b) << 16) | (b << 24), g);
    uint32_t* o = out + (size_t)b * 6u;
    o[0] = __float_as_uint(bf16x2_lo_f32(ref)); o[1] = __float_as_uint(bf16x2_hi_f32(ref));
    o[2] = __float_as_uint(lo);                 o[3] = __float_as_uint(hi);
    uint32_t mism = 0u;
    for (int k = 0; k < 8; ++k) mism |= (__float_as_uint(f[k]) != __float_as_uint(g[k])) ? (1u << k) : 0u;
    o[4] = mism;
    const float2 p = fp4x2_to_f32x2((uint8_t)b);
    o[5] = (__float_as_uint(p.x) == __float_as_uint(lo) && __float_as_uint(p.y) == __float_as_uint(hi)) ? 0u : 1u;
#if defined(SPARKLES_TEST_NATIVE_CVT)
    if (native_e2m1x2_to_bf16x2(b) != ref) o[0] = 0xDEADBEEFu;
#endif
}

/* ---------------------------------------------------------------------------------------------
 * Composite helpers: new implementation vs pre-Wave-1 formulation on random inputs.
 * Each thread writes NCHK result-bit pairs (new, ref).
 * ------------------------------------------------------------------------------------------- */
constexpr int NCHK = 12;

__device__ __forceinline__ float ref_fp8_quad_dot(uint32_t qw, const float4& xv) {
    const uint32_t b01 = ref_e4m3x2_to_bf16x2((uint16_t)(qw & 0xFFFFu));
    const uint32_t b23 = ref_e4m3x2_to_bf16x2((uint16_t)(qw >> 16));
    return fmaf(bf16x2_lo_f32(b01), xv.x, fmaf(bf16x2_hi_f32(b01), xv.y,
           fmaf(bf16x2_lo_f32(b23), xv.z, bf16x2_hi_f32(b23) * xv.w)));
}

__device__ __forceinline__ float ref_fp4_quad_dot_reg(uint32_t q16, const float4& x0) {
    const uint32_t w0 = ref_e2m1x2_to_bf16x2(q16), w1 = ref_e2m1x2_to_bf16x2(q16 >> 8);
    float p = bf16x2_hi_f32(w0) * x0.y;
    p = fmaf(bf16x2_lo_f32(w0), x0.x, p);
    p = fmaf(bf16x2_hi_f32(w1), x0.w, p);
    p = fmaf(bf16x2_lo_f32(w1), x0.z, p);
    return p;
}

__device__ __forceinline__ float ref_fp4_block16_dot_reg(uint32_t qa, uint32_t qb, const float4& x0,
                                                         const float4& x1, const float4& x2, const float4& x3) {
    uint32_t w = ref_e2m1x2_to_bf16x2(qa);
    float p = bf16x2_hi_f32(w) * x0.y;
    p = fmaf(bf16x2_lo_f32(w), x0.x, p);
    w = ref_e2m1x2_to_bf16x2(qa >> 8);  p = fmaf(bf16x2_hi_f32(w), x0.w, p); p = fmaf(bf16x2_lo_f32(w), x0.z, p);
    w = ref_e2m1x2_to_bf16x2(qa >> 16); p = fmaf(bf16x2_hi_f32(w), x1.y, p); p = fmaf(bf16x2_lo_f32(w), x1.x, p);
    w = ref_e2m1x2_to_bf16x2(qa >> 24); p = fmaf(bf16x2_hi_f32(w), x1.w, p); p = fmaf(bf16x2_lo_f32(w), x1.z, p);
    w = ref_e2m1x2_to_bf16x2(qb);       p = fmaf(bf16x2_hi_f32(w), x2.y, p); p = fmaf(bf16x2_lo_f32(w), x2.x, p);
    w = ref_e2m1x2_to_bf16x2(qb >> 8);  p = fmaf(bf16x2_hi_f32(w), x2.w, p); p = fmaf(bf16x2_lo_f32(w), x2.z, p);
    w = ref_e2m1x2_to_bf16x2(qb >> 16); p = fmaf(bf16x2_hi_f32(w), x3.y, p); p = fmaf(bf16x2_lo_f32(w), x3.x, p);
    w = ref_e2m1x2_to_bf16x2(qb >> 24); p = fmaf(bf16x2_hi_f32(w), x3.w, p); p = fmaf(bf16x2_lo_f32(w), x3.z, p);
    return p;
}

__global__ void k_composites(const uint32_t* __restrict__ q, const float* __restrict__ x, uint32_t* out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t qa = q[4 * i], qb = q[4 * i + 1], qc = q[4 * i + 2], qd = q[4 * i + 3];
    const float* xi = x + (size_t)i * 16u;
    const float4 x0 = make_float4(xi[0], xi[1], xi[2], xi[3]);
    const float4 x1 = make_float4(xi[4], xi[5], xi[6], xi[7]);
    const float4 x2 = make_float4(xi[8], xi[9], xi[10], xi[11]);
    const float4 x3 = make_float4(xi[12], xi[13], xi[14], xi[15]);
    const float acc0 = xi[15] * 0.37f;
    uint32_t* o = out + (size_t)i * (2u * NCHK);
    int k = 0;
    auto put = [&](float a, float b) { o[2 * k] = __float_as_uint(a); o[2 * k + 1] = __float_as_uint(b); ++k; };

    put(fp8_quad_dot(qa, x0), ref_fp8_quad_dot(qa, x0));
    put(fp4_quad_dot_reg(qb, x1), ref_fp4_quad_dot_reg(qb, x1));
    put(fp4_block16_dot_reg(qc, qd, x0, x1, x2, x3), ref_fp4_block16_dot_reg(qc, qd, x0, x1, x2, x3));
    {
        float r0, r1, r2, r3;
        ref_e4m3x4_to_f32x4(qa, r0, r1, r2, r3);
        float ref = fmaf(r0, x0.x, acc0); ref = fmaf(r1, x0.y, ref); ref = fmaf(r2, x0.z, ref); ref = fmaf(r3, x0.w, ref);
        put(m5_e4m3x4_f32x4_fma(acc0, qa, x0.x, x0.y, x0.z, x0.w), ref);
    }
    {
        float o0 = x1.x, o1 = x1.y, o2 = x1.z, o3 = x1.w;
        m5_e4m3x4_scale_acc(qb, x2.x, o0, o1, o2, o3);
        float r0, r1, r2, r3;
        ref_e4m3x4_to_f32x4(qb, r0, r1, r2, r3);
        put(o0 + 2.0f * o1 + 4.0f * o2 + 8.0f * o3,
            fmaf(x2.x, r0, x1.x) + 2.0f * fmaf(x2.x, r1, x1.y) + 4.0f * fmaf(x2.x, r2, x1.z) + 8.0f * fmaf(x2.x, r3, x1.w));
    }
    {
        float d0 = 0.f, d1 = 1.f, d2 = 2.f, d3 = 3.f;
        m5_e4m3x4_t4_smem_fma(qc, x0, x1, x2, x3, d0, d1, d2, d3);
        float r0, r1, r2, r3;
        ref_e4m3x4_to_f32x4(qc, r0, r1, r2, r3);
        auto dot = [&](const float4& xv, float a) {
            a = fmaf(r0, xv.x, a); a = fmaf(r1, xv.y, a); a = fmaf(r2, xv.z, a); a = fmaf(r3, xv.w, a); return a; };
        put(d0, dot(x0, 0.f));
        put(d1 + d2 * 3.0f + d3 * 5.0f, dot(x1, 1.f) + dot(x2, 2.f) * 3.0f + dot(x3, 3.f) * 5.0f);
    }
    {
        /* BF16 activations from the float inputs (exact bf16 round). */
        const uint32_t xb01 = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(x3.x)) |
                              ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(x3.y)) << 16);
        const uint32_t xb23 = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(x3.z)) |
                              ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(x3.w)) << 16);
        float r0, r1, r2, r3;
        ref_e4m3x4_to_f32x4(qd, r0, r1, r2, r3);
        float ref = fmaf(r0, bf16x2_lo_f32(xb01), acc0);
        ref = fmaf(r1, bf16x2_hi_f32(xb01), ref);
        ref = fmaf(r2, bf16x2_lo_f32(xb23), ref);
        ref = fmaf(r3, bf16x2_hi_f32(xb23), ref);
        put(m5_e4m3x4_bf16x4_fma(acc0, qd, xb01, xb23), ref);

        const uint4 x8 = make_uint4(xb01, xb23, xb23 ^ 0x00010001u, xb01 ^ 0x80008000u);
        float g[8];
        ref_e2m1x8_to_f32x8(qa, g);
        float ref2 = acc0;
        ref2 = fmaf(g[0], bf16x2_lo_f32(x8.x), ref2); ref2 = fmaf(g[1], bf16x2_hi_f32(x8.x), ref2);
        ref2 = fmaf(g[2], bf16x2_lo_f32(x8.y), ref2); ref2 = fmaf(g[3], bf16x2_hi_f32(x8.y), ref2);
        ref2 = fmaf(g[4], bf16x2_lo_f32(x8.z), ref2); ref2 = fmaf(g[5], bf16x2_hi_f32(x8.z), ref2);
        ref2 = fmaf(g[6], bf16x2_lo_f32(x8.w), ref2); ref2 = fmaf(g[7], bf16x2_hi_f32(x8.w), ref2);
        put(m5_e2m1x8_bf16x8_fma(acc0, qa, x8), ref2);
    }
    {
        const float a = m5_e4m3_to_f32((uint8_t)(qb & 0xFFu));
        const uint32_t r = ref_e4m3x2_to_bf16x2((uint16_t)(qb & 0xFFu));
        put(a, bf16x2_lo_f32(r));
        const float2 f2 = fp8x2_to_f32x2((uint16_t)(qc >> 8));
        const uint32_t r2 = ref_e4m3x2_to_bf16x2((uint16_t)(qc >> 8));
        put(f2.x + 3.0f * f2.y, bf16x2_lo_f32(r2) + 3.0f * bf16x2_hi_f32(r2));
        const float4 f4 = e4m3x4_to_f32x4(qd);
        float r0, r1, r2b, r3;
        ref_e4m3x4_to_f32x4(qd, r0, r1, r2b, r3);
        put(f4.x - f4.y * 7.0f + f4.z * 0.25f - f4.w, r0 - r1 * 7.0f + r2b * 0.25f - r3);
    }
    while (k < NCHK) put(0.f, 0.f);
}

/* ---------------------------------------------------------------------------------------------
 * Host software references.
 * ------------------------------------------------------------------------------------------- */
static float sw_e4m3(uint8_t b) {
    const int s = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
    if (e == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();
    const float v = (e == 0) ? std::ldexp((float)m, -9) : std::ldexp(1.0f + (float)m / 8.0f, e - 7);
    return s ? -v : v;
}
static float sw_e2m1(uint8_t nib) {
    static const float t[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = t[nib & 7];
    return (nib & 8) ? -v : v;
}
static bool same_bits_or_nan(uint32_t a, uint32_t b) {
    float fa, fb;
    std::memcpy(&fa, &a, 4); std::memcpy(&fb, &b, 4);
    if (std::isnan(fa) || std::isnan(fb)) return std::isnan(fa) && std::isnan(fb);
    return a == b;
}
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static uint32_t rev32(uint32_t x) {
    uint32_t r = 0u;
    for (int i = 0; i < 32; ++i) r |= ((x >> i) & 1u) << (31 - i);
    return r;
}

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, dev));
    std::printf("test_sm121_fp8_cvt_exact on %s (sm_%d%d)%s\n", prop.name, prop.major, prop.minor,
#if defined(SPARKLES_TEST_NATIVE_CVT)
                " [+native cvt.rn.bf16x2 cross-check]"
#else
                ""
#endif
    );
    uint64_t checks = 0, fails = 0;

    /* 1+2. E4M3x2 exhaustive */
    {
        uint32_t* d = nullptr;
        CUDA_OK(cudaMalloc(&d, 65536u * 10u * 4u));
        k_e4m3x2_all<<<256, 256>>>(d);
        CUDA_OK(cudaGetLastError());
        std::vector<uint32_t> h(65536u * 10u);
        CUDA_OK(cudaMemcpy(h.data(), d, h.size() * 4u, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaFree(d));
        for (uint32_t u = 0; u < 65536u; ++u) {
            const uint32_t* o = &h[(size_t)u * 10u];
            const uint32_t v = rev32(u) >> 16;
            const uint32_t sw_lo = bits(sw_e4m3((uint8_t)u)), sw_hi = bits(sw_e4m3((uint8_t)(u >> 8)));
            const uint32_t sv_lo = bits(sw_e4m3((uint8_t)v)), sv_hi = bits(sw_e4m3((uint8_t)(v >> 8)));
            const bool ok = o[0] != 0xDEADBEEFu &&
                            same_bits_or_nan(o[2], o[0]) && same_bits_or_nan(o[3], o[1]) &&      /* direct == polyfill */
                            same_bits_or_nan(o[0], sw_lo) && same_bits_or_nan(o[1], sw_hi) &&    /* == software */
                            same_bits_or_nan(o[4], o[2]) && same_bits_or_nan(o[5], o[3]) &&      /* x4 low pair */
                            same_bits_or_nan(o[6], o[8]) && same_bits_or_nan(o[7], o[9]) &&      /* x4 high pair */
                            same_bits_or_nan(o[8], sv_lo) && same_bits_or_nan(o[9], sv_hi);
            ++checks;
            if (!ok && fails++ < 8) std::printf("  E4M3x2 mismatch u=0x%04x\n", u);
        }
    }
    /* E2M1x2 exhaustive */
    {
        uint32_t* d = nullptr;
        CUDA_OK(cudaMalloc(&d, 256u * 6u * 4u));
        k_e2m1x2_all<<<1, 256>>>(d);
        CUDA_OK(cudaGetLastError());
        std::vector<uint32_t> h(256u * 6u);
        CUDA_OK(cudaMemcpy(h.data(), d, h.size() * 4u, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaFree(d));
        for (uint32_t b = 0; b < 256u; ++b) {
            const uint32_t* o = &h[(size_t)b * 6u];
            const bool ok = o[0] != 0xDEADBEEFu && o[2] == o[0] && o[3] == o[1] &&
                            o[0] == bits(sw_e2m1((uint8_t)(b & 15u))) && o[1] == bits(sw_e2m1((uint8_t)(b >> 4))) &&
                            o[4] == 0u && o[5] == 0u;
            ++checks;
            if (!ok && fails++ < 8) std::printf("  E2M1x2 mismatch b=0x%02x\n", b);
        }
    }
    /* 3. Composite helpers on random inputs (all byte patterns incl. NaN / subnormal / zero). */
    {
        const uint32_t n = 1u << 20;
        std::mt19937 rng(0x5eedu);
        std::vector<uint32_t> q(4u * n);
        std::vector<float> x(16u * n);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (auto& v : q) v = rng();
        for (size_t i = 0; i < x.size(); ++i) {
            float v = nd(rng);
            const uint32_t r = rng() % 16u;
            if (r == 0u) v *= 1e-30f;      /* tiny / subnormal products */
            else if (r == 1u) v *= 1e20f;  /* large magnitudes */
            else if (r == 2u) v = 0.0f;
            else if (r == 3u) v = -0.0f;
            x[i] = v;
        }
        uint32_t *dq = nullptr, *dout = nullptr;
        float* dx = nullptr;
        CUDA_OK(cudaMalloc(&dq, q.size() * 4u));
        CUDA_OK(cudaMalloc(&dx, x.size() * 4u));
        CUDA_OK(cudaMalloc(&dout, (size_t)n * 2u * NCHK * 4u));
        CUDA_OK(cudaMemcpy(dq, q.data(), q.size() * 4u, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(dx, x.data(), x.size() * 4u, cudaMemcpyHostToDevice));
        k_composites<<<(n + 255u) / 256u, 256>>>(dq, dx, dout, n);
        CUDA_OK(cudaGetLastError());
        std::vector<uint32_t> h((size_t)n * 2u * NCHK);
        CUDA_OK(cudaMemcpy(h.data(), dout, h.size() * 4u, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaFree(dq)); CUDA_OK(cudaFree(dx)); CUDA_OK(cudaFree(dout));
        for (uint32_t i = 0; i < n; ++i) {
            for (int k = 0; k < NCHK; ++k) {
                const uint32_t a = h[((size_t)i * NCHK + k) * 2u], b = h[((size_t)i * NCHK + k) * 2u + 1u];
                ++checks;
                if (!same_bits_or_nan(a, b) && fails++ < 8) std::printf("  composite %d mismatch at %u: %08x vs %08x\n", k, i, a, b);
            }
        }
    }
    if (fails) {
        std::printf("FAILED: %llu / %llu checks\n", (unsigned long long)fails, (unsigned long long)checks);
        return 1;
    }
    std::printf("PASS: %llu checks bit-exact (65536 E4M3x2 + 256 E2M1x2 exhaustive, %u random composites)\n",
                (unsigned long long)checks, 1u << 20);
    return 0;
}
