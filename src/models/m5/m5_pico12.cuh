#pragma once
/*
 * pico12 v2: lossless 12-bit packing of BF16 weight matrices, and the fused split-K Tensor Core GEMV that reads it.
 *
 * Every weight is split into an 8-bit `lo` (sign << 7 | mant7) and a 4-bit index of its exponent:
 *   0       exponent 0: +-0.0 and subnormals, exact because `lo` keeps the sign and the mantissa
 *   1..14   the 14 most frequent exponents of the row's palette (one or two palettes per matrix)
 *   15      outlier: decodes to +0.0 here, the raw BF16 is added back from a CSR list per 16-row tile
 * All 65,536 BF16 codes survive the round trip bit for bit.
 *
 * The first half (palette choice, encoder, decoder) is plain C++17 and is what tests/test_m5_host.cpp runs. The
 * second half (kernels and launchers) is compiled once, by kernels_core.cu, which defines M5_PICO12_KERNELS.
 *
 * Format and kernel structure ported from SmallTide (https://github.com/raspy135/SmallTide, commit 75dfced):
 *
 * MIT License
 *
 * Copyright (c) 2026 Ryan Kojima
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>

#ifdef __CUDACC__
#define M5_PICO12_HD __host__ __device__ __forceinline__
#else
#define M5_PICO12_HD inline
#endif

namespace sparkles {
namespace m5 {

/* ============================================================================
 * 1. Format, palette choice and reference codec (host, no CUDA)
 * ============================================================================ */

struct M5Pico12ExpMap {
    uint8_t map[256]; /* BF16 exponent -> nibble */
};

/* One packed matrix. All sections live in a single allocation in this order, so none of them needs padding. */
struct M5Pico12Weight {
    uint8_t*    lo       = nullptr; /* [rows, cols] */
    uint8_t*    hi       = nullptr; /* [rows, cols / 2], two nibbles per byte, low nibble first */
    uint32_t*   row_pal  = nullptr; /* [ceil(rows / 32)] palette of each row, or nullptr (one palette) */
    uint32_t*   tile_off = nullptr; /* [rows / 16 + 1] CSR offsets, or nullptr (no outliers) */
    uint32_t*   out_rc   = nullptr; /* (row & 15) << 28 | col, ascending inside a tile */
    uint16_t*   out_val  = nullptr; /* raw BF16 */
    const void* src      = nullptr; /* the BF16 matrix this was packed from */
    uint32_t    lut[2][4] = {};     /* palettes: byte n = exponent of nibble n */
    uint32_t    rows = 0u, cols = 0u;
};

/* SmallTide's size floor. cols % 128 == 0 (true for every Nano projection) gives each warp whole 128-column blocks. */
inline bool m5_pico12_eligible(uint32_t rows, uint32_t cols) {
    const uint64_t n = (uint64_t)rows * cols;
    return rows >= 256u && cols >= 512u && n >= 524288u && n < (1ull << 28) &&
           (rows & 15u) == 0u && (cols & 127u) == 0u;
}

/* Maximum tokens per single-pass pico12 launch (NR=4 -> 4 x 8 = 32 rows, covering C8 K=2/3/4 -> T=16/24/32). */
constexpr uint32_t m5_pico12_max_tile_rows() noexcept { return 32u; }

inline bool m5_pico12_should_dispatch(uint32_t T, bool causal_tiles) noexcept {
    return T > 0u && (T <= m5_pico12_max_tile_rows() || causal_tiles);
}

/* Split-K warps per CTA. Depends on the shape only: if T changed it, T=1 decode and T=2..16 verify would add the
 * K slices in a different order and round differently. */
inline uint32_t m5_pico12_kw(uint32_t cols) { return std::min(8u, cols / 128u); }

inline size_t m5_pico12_bytes(uint32_t rows, uint32_t cols, bool two_pal, uint32_t n_out) {
    const size_t n = (size_t)rows * cols;
    return n + n / 2u + (two_pal ? (rows + 31u) / 32u * 4u : 0u) +
           (n_out ? (rows / 16u + 1u) * sizeof(uint32_t) + (size_t)n_out * 6u : 0u);
}

/* Device scratch for planning and packing: 2 histograms, 2 exponent maps, palette bits and tile counts. */
inline size_t m5_pico12_scratch_bytes(uint32_t rows) {
    return 512u * sizeof(uint32_t) + 2u * sizeof(M5Pico12ExpMap) + ((rows + 31u) / 32u + rows / 16u) * sizeof(uint32_t);
}

/* prmt.b32: result byte i is byte sel[4i+2:4i] of {b, a}; sel[4i+3] replicates that byte's sign bit instead. */
M5_PICO12_HD uint32_t m5_pico12_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r = 0u;
#ifdef __CUDA_ARCH__
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
#else
    const uint64_t ba = ((uint64_t)b << 32) | a;
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t s = sel >> (4u * i);
        uint32_t byte = (uint32_t)(ba >> ((s & 7u) * 8u)) & 0xFFu;
        if (s & 8u) byte = (byte & 0x80u) ? 0xFFu : 0u;
        r |= byte << (8u * i);
    }
#endif
    return r;
}

struct M5Pico12x4 {
    uint32_t w01, w23; /* BF16x2 */
};

/* Decode 4 weights from their `lo` bytes and the low 4 nibbles of `nibs` (bits 16..31 are ignored). */
M5_PICO12_HD M5Pico12x4 m5_pico12_decode4(uint32_t lo, uint32_t nibs, const uint32_t (&lut)[4]) {
    const uint32_t sel  = nibs & 0x7777u;
    const uint32_t e_lo = m5_pico12_prmt(lut[0], lut[1], sel);
    const uint32_t e_hi = m5_pico12_prmt(lut[2], lut[3], sel);
    const uint32_t ge8  = m5_pico12_prmt(nibs, nibs << 4, 0x9D8Cu); /* 0xFF in byte i when nibble i >= 8 */
    const uint32_t e    = (e_lo & ~ge8) | (e_hi & ge8);
    /* BF16 = [s eeeeeee] [e mmmmmmm]: build the 4 high and the 4 low bytes, then interleave them. */
    const uint32_t hb = (lo & 0x80808080u) | ((e >> 1) & 0x7F7F7F7Fu);
    const uint32_t lb = (lo & 0x7F7F7F7Fu) | ((e << 7) & 0x80808080u);
    return M5Pico12x4{m5_pico12_prmt(lb, hb, 0x5140u), m5_pico12_prmt(lb, hb, 0x7362u)};
}

/* Encode one weight: returns its nibble and sets `lo`. */
M5_PICO12_HD uint32_t m5_pico12_encode1(uint32_t bf16, const uint8_t* map, uint32_t& lo) {
    const uint32_t nib = map[(bf16 >> 7) & 0xFFu];
    lo = (nib == 15u) ? 0u : (((bf16 >> 8) & 0x80u) | (bf16 & 0x7Fu));
    return nib;
}

/* Palette of the 14 most frequent nonzero exponents, ties to the smaller one. Returns the outlier count. */
inline uint32_t m5_pico12_build_palette(const uint32_t* hist, M5Pico12ExpMap& map, uint32_t (&lut)[4]) {
    uint8_t order[255];
    for (uint32_t i = 0u; i < 255u; ++i) order[i] = (uint8_t)(i + 1u);
    std::stable_sort(order, order + 255, [&](uint8_t a, uint8_t b) { return hist[a] > hist[b]; });

    std::fill(map.map, map.map + 256, (uint8_t)15u);
    std::fill(lut, lut + 4, 0u);
    map.map[0] = 0u;
    for (uint32_t nib = 1u; nib <= 14u && hist[order[nib - 1u]] > 0u; ++nib) {
        map.map[order[nib - 1u]] = (uint8_t)nib;
        lut[nib >> 2] |= (uint32_t)order[nib - 1u] << ((nib & 3u) * 8u);
    }
    uint32_t n_out = 0u;
    for (uint32_t e = 0u; e < 256u; ++e) n_out += (map.map[e] == 15u) ? hist[e] : 0u;
    return n_out;
}

struct M5Pico12Plan {
    bool                  two_pal    = false;
    uint32_t              n_outliers = 0u;
    uint32_t              max_tile   = 0u; /* most outliers in one 16-row tile */
    size_t                bytes      = 0u;
    M5Pico12ExpMap        map[2]     = {};
    uint32_t              lut[2][4]  = {};
    std::vector<uint32_t> row_pal;  /* [ceil(rows / 32)] when two_pal */
    std::vector<uint32_t> tile_off; /* [rows / 16 + 1] when n_outliers > 0 */
};

/* Straggler cap per 16-row tile: 4096 for cols <= 4096 (preserving exact 3072-col cap),
 * scaling up to 8192 for wide matrices such as mlp_down_proj (cols = 12288, 196,608 weights/tile -> <= 4.17%). */
inline uint32_t m5_pico12_tile_outlier_cap(uint32_t cols) {
    (void)cols;
    return 4096u;
}

/* Decide how to pack a matrix, or return false to keep it raw. Shared by the GPU packer and the host reference so
 * the host tests cover the real decision. `Ops` supplies the passes over the weights (false = failed):
 *   hist(h)                       h[256] exponent counts
 *   classify(map, h, pal, thresh) pal bit r = 1 when row r has more than `thresh` outliers under `map`;
 *                                 h[512] exponent counts of the rows of each palette
 *   reassign(map0, map1, h, pal)  1-pass exact Lloyd row reassignment: pal bit r = 1 when map1 yields strictly
 *                                 fewer outliers on row r than map0; h[512] exact exponent counts per palette
 *   count(plan, c)                c[rows / 16] outliers per tile under plan.map / plan.two_pal */
template <class Ops>
bool m5_pico12_make_plan(Ops& ops, uint32_t rows, uint32_t cols, M5Pico12Plan& plan) {
    if (!m5_pico12_eligible(rows, cols)) return false;
    const size_t   n        = (size_t)rows * cols;
    const uint32_t tiles    = rows / 16u;
    const uint32_t tile_cap = m5_pico12_tile_outlier_cap(cols);
    std::vector<uint32_t> hist(512u), cnt(tiles);

    /* Below 92% of the raw bytes, and at most tile_cap outliers per tile so no CTA ends up as a straggler. */
    auto accept = [&](M5Pico12Plan& p) -> bool {
        p.max_tile = 0u;
        p.bytes = m5_pico12_bytes(rows, cols, p.two_pal, p.n_outliers);
        if (p.bytes * 100u >= n * 2u * 92u) return false;
        if (p.n_outliers == 0u) {
            p.tile_off.clear();
            return true;
        }
        if (!ops.count(p, cnt.data())) return false;
        p.tile_off.assign(tiles + 1u, 0u);
        for (uint32_t t = 0u; t < tiles; ++t) {
            p.tile_off[t + 1u] = p.tile_off[t] + cnt[t];
            p.max_tile         = std::max(p.max_tile, cnt[t]);
        }
        return p.tile_off[tiles] == p.n_outliers && p.max_tile <= tile_cap;
    };

    auto counts_all = [&](size_t bins) { return std::accumulate(hist.begin(), hist.begin() + bins, (size_t)0u) == n; };

    M5Pico12Plan one;
    if (!ops.hist(hist.data()) || !counts_all(256u)) return false;
    one.n_outliers = m5_pico12_build_palette(hist.data(), one.map[0], one.lut[0]);
    const bool ok1 = accept(one);
    if (ok1 && one.n_outliers <= n / 200u && one.max_tile <= 2048u) {
        plan = std::move(one);
        return true;
    }

    /* Rows that one palette serves badly (dead ReLU^2 neurons or stacked projections like gdp_in_proj with
     * distinct binade scales) get their own palette. Probe progressively finer seed thresholds (6.25%, 3.125%,
     * 1.5625% of cols) and apply 1 exact Lloyd row-reassignment pass so bimodal matrices pack losslessly. */
    M5Pico12Plan best_two;
    bool         ok2 = false;
    const uint32_t thresholds[3] = {cols >> 4, cols >> 5, cols >> 6};
    for (uint32_t ti = 0u; ti < 3u; ++ti) {
        const uint32_t thresh = thresholds[ti];
        if (ti > 0u && thresh == thresholds[ti - 1u]) continue;
        M5Pico12Plan cand;
        cand.two_pal = true;
        if (!ops.classify(one.map[0], hist.data(), cand.row_pal, thresh) || !counts_all(512u)) continue;
        const size_t n0 = std::accumulate(hist.begin(), hist.begin() + 256, (size_t)0u);
        const size_t n1 = n - n0;
        if (n0 == 0u || n1 == 0u) continue;
        cand.n_outliers = m5_pico12_build_palette(hist.data(), cand.map[0], cand.lut[0]) +
                          m5_pico12_build_palette(hist.data() + 256, cand.map[1], cand.lut[1]);

        /* 1-pass exact Lloyd reassignment: every row picks whichever palette yields fewer outliers. */
        M5Pico12Plan refined;
        refined.two_pal = true;
        if (ops.reassign(cand.map[0], cand.map[1], hist.data(), refined.row_pal) && counts_all(512u)) {
            const size_t rn0 = std::accumulate(hist.begin(), hist.begin() + 256, (size_t)0u);
            if (rn0 > 0u && rn0 < n) {
                refined.n_outliers = m5_pico12_build_palette(hist.data(), refined.map[0], refined.lut[0]) +
                                     m5_pico12_build_palette(hist.data() + 256, refined.map[1], refined.lut[1]);
                if (refined.n_outliers <= cand.n_outliers) {
                    cand = std::move(refined);
                }
            }
        }

        if (accept(cand)) {
            if (!ok2 || cand.n_outliers < best_two.n_outliers ||
                (cand.n_outliers == best_two.n_outliers && cand.max_tile < best_two.max_tile)) {
                best_two = std::move(cand);
                ok2      = true;
            }
            if (best_two.n_outliers <= n / 200u && best_two.max_tile <= 2048u) break;
        }
    }
    if (ok2 && (!ok1 || (uint64_t)best_two.n_outliers * 4u < (uint64_t)one.n_outliers * 3u ||
                best_two.max_tile * 2u < one.max_tile)) {
        plan = std::move(best_two);
        return true;
    }
    if (ok1) plan = std::move(one);
    return ok1;
}

/* Lay the sections of a planned matrix out in `mem` (plan.bytes bytes, 32B aligned). */
inline M5Pico12Weight m5_pico12_bind(void* mem, const M5Pico12Plan& plan, uint32_t rows, uint32_t cols, const void* src) {
    M5Pico12Weight P;
    const size_t n = (size_t)rows * cols;
    P.lo = static_cast<uint8_t*>(mem);
    P.hi = P.lo + n;
    uint32_t* next = reinterpret_cast<uint32_t*>(P.hi + n / 2u);
    if (plan.two_pal) {
        P.row_pal = next;
        next += (rows + 31u) / 32u;
    }
    if (plan.n_outliers) {
        P.tile_off = next;
        P.out_rc   = P.tile_off + rows / 16u + 1u;
        P.out_val  = reinterpret_cast<uint16_t*>(P.out_rc + plan.n_outliers);
    }
    P.src  = src;
    P.rows = rows;
    P.cols = cols;
    for (uint32_t p = 0u; p < 2u; ++p) {
        for (uint32_t i = 0u; i < 4u; ++i) P.lut[p][i] = plan.lut[p][i];
    }
    return P;
}

/* Host reference encoder and decoder: same plan, per-weight encoder, decode4 and CSR order as the kernels. */
struct M5Pico12HostOps {
    const uint16_t* w;
    uint32_t        rows, cols;

    bool hist(uint32_t* h) {
        std::fill(h, h + 256, 0u);
        for (size_t i = 0u; i < (size_t)rows * cols; ++i) ++h[(w[i] >> 7) & 0xFFu];
        return true;
    }
    bool classify(const M5Pico12ExpMap& map, uint32_t* h, std::vector<uint32_t>& pal, uint32_t thresh) {
        std::fill(h, h + 512, 0u);
        pal.assign((rows + 31u) / 32u, 0u);
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint16_t* wr = w + (size_t)r * cols;
            const uint32_t  n_out = (uint32_t)std::count_if(wr, wr + cols, [&](uint16_t b) {
                return map.map[(b >> 7) & 0xFFu] == 15u;
            });
            const uint32_t p = n_out > thresh ? 1u : 0u;
            pal[r >> 5] |= p << (r & 31u);
            for (uint32_t c = 0u; c < cols; ++c) ++h[p * 256u + ((wr[c] >> 7) & 0xFFu)];
        }
        return true;
    }
    bool reassign(const M5Pico12ExpMap& map0, const M5Pico12ExpMap& map1, uint32_t* h, std::vector<uint32_t>& pal) {
        std::fill(h, h + 512, 0u);
        pal.assign((rows + 31u) / 32u, 0u);
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint16_t* wr = w + (size_t)r * cols;
            uint32_t out0 = 0u, out1 = 0u;
            for (uint32_t c = 0u; c < cols; ++c) {
                const uint32_t e = (wr[c] >> 7) & 0xFFu;
                out0 += (map0.map[e] == 15u) ? 1u : 0u;
                out1 += (map1.map[e] == 15u) ? 1u : 0u;
            }
            const uint32_t p = (out1 < out0) ? 1u : 0u;
            pal[r >> 5] |= p << (r & 31u);
            for (uint32_t c = 0u; c < cols; ++c) ++h[p * 256u + ((wr[c] >> 7) & 0xFFu)];
        }
        return true;
    }
    bool count(const M5Pico12Plan& p, uint32_t* c) {
        std::fill(c, c + rows / 16u, 0u);
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint8_t* map = p.map[p.two_pal ? (p.row_pal[r >> 5] >> (r & 31u)) & 1u : 0u].map;
            for (uint32_t k = 0u; k < cols; ++k) c[r / 16u] += map[(w[(size_t)r * cols + k] >> 7) & 0xFFu] == 15u;
        }
        return true;
    }
};

inline bool m5_pico12_encode_host(const uint16_t* w, uint32_t rows, uint32_t cols, M5Pico12Plan& plan,
                                  std::vector<uint8_t>& mem, M5Pico12Weight& P) {
    M5Pico12HostOps ops{w, rows, cols};
    if (!m5_pico12_make_plan(ops, rows, cols, plan)) return false;
    mem.assign(plan.bytes, 0u);
    P = m5_pico12_bind(mem.data(), plan, rows, cols, w);
    std::copy(plan.row_pal.begin(), plan.row_pal.end(), P.row_pal);
    std::copy(plan.tile_off.begin(), plan.tile_off.end(), P.tile_off);
    uint32_t pos = 0u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t* map = plan.map[P.row_pal ? (P.row_pal[r >> 5] >> (r & 31u)) & 1u : 0u].map;
        for (uint32_t c = 0u; c < cols; ++c) {
            const size_t   i = (size_t)r * cols + c;
            uint32_t       lo;
            const uint32_t nib = m5_pico12_encode1(w[i], map, lo);
            P.lo[i] = (uint8_t)lo;
            P.hi[i >> 1] |= (uint8_t)(nib << ((i & 1u) * 4u));
            if (nib == 15u) {
                P.out_rc[pos]    = ((r & 15u) << 28) | c;
                P.out_val[pos++] = w[i];
            }
        }
    }
    return true;
}

inline void m5_pico12_decode_host(const M5Pico12Weight& P, uint16_t* w) {
    for (uint32_t r = 0u; r < P.rows; ++r) {
        const uint32_t p = P.row_pal ? (P.row_pal[r >> 5] >> (r & 31u)) & 1u : 0u;
        for (uint32_t c = 0u; c < P.cols; c += 4u) {
            const size_t   i  = (size_t)r * P.cols + c;
            const uint32_t lo = P.lo[i] | (uint32_t)P.lo[i + 1u] << 8 | (uint32_t)P.lo[i + 2u] << 16 | (uint32_t)P.lo[i + 3u] << 24;
            const uint32_t hi = P.hi[i >> 1] | (uint32_t)P.hi[(i >> 1) + 1u] << 8;
            const M5Pico12x4 v = m5_pico12_decode4(lo, hi, P.lut[p]);
            w[i]      = (uint16_t)v.w01;
            w[i + 1u] = (uint16_t)(v.w01 >> 16);
            w[i + 2u] = (uint16_t)v.w23;
            w[i + 3u] = (uint16_t)(v.w23 >> 16);
        }
    }
    for (uint32_t t = 0u; P.tile_off && t < P.rows / 16u; ++t) {
        for (uint32_t o = P.tile_off[t]; o < P.tile_off[t + 1u]; ++o) {
            w[(size_t)(t * 16u + (P.out_rc[o] >> 28)) * P.cols + (P.out_rc[o] & 0x0FFFFFFFu)] = P.out_val[o];
        }
    }
}

} /* namespace m5 */
} /* namespace sparkles */

#if defined(__CUDACC__) && defined(M5_PICO12_KERNELS)

/* ============================================================================
 * 2. Kernels and launchers (kernels_core.cu only: needs m5_common.cuh, m5_kernels.h and store_linear_out)
 * ============================================================================ */

namespace sparkles {
namespace m5 {

namespace {

__device__ __forceinline__ uint32_t m5_pico12_word(const uint4& v, uint32_t i) {
    return i == 0u ? v.x : i == 1u ? v.y : i == 2u ? v.z : v.w;
}

__device__ __forceinline__ uint32_t m5_pico12_half(const uint4& v, uint32_t j) {
    return (m5_pico12_word(v, j >> 1) >> ((j & 1u) * 16u)) & 0xFFFFu;
}

__device__ __forceinline__ void m5_pico12_tally(const uint4& v, uint32_t* s_hist) {
    #pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) atomicAdd(&s_hist[(m5_pico12_half(v, j) >> 7) & 0xFFu], 1u);
}

/* hist[e] += number of the n weights with exponent e. The CTAs stride over the matrix, any grid size works. */
__global__ void __launch_bounds__(256) k_m5_bf16_pico12_hist(
    const uint16_t* __restrict__ w, uint32_t n, uint32_t* __restrict__ hist)
{
    __shared__ uint32_t s_hist[256];
    const uint32_t tid = threadIdx.x;
    s_hist[tid] = 0u;
    __syncthreads();
    const uint4* wv = reinterpret_cast<const uint4*>(w);
    for (uint32_t i = blockIdx.x * 256u + tid; i < (n >> 3); i += gridDim.x * 256u) {
        m5_pico12_tally(__ldg(wv + i), s_hist);
    }
    __syncthreads();
    if (s_hist[tid] != 0u) atomicAdd(hist + tid, s_hist[tid]);
}

/* One CTA per row: rows with more than `thresh` outliers under palette 0 move to palette 1 (row_pal bit), and
 * hist512[p * 256 + e] counts the rows of palette p. */
__global__ void __launch_bounds__(256) k_m5_bf16_pico12_row_classify_hist(
    const uint16_t* __restrict__ w, uint32_t cols, uint32_t thresh, const M5Pico12ExpMap* __restrict__ map0,
    uint32_t* __restrict__ hist512, uint32_t* __restrict__ row_pal)
{
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_out;
    const uint32_t tid = threadIdx.x;
    const uint32_t row = blockIdx.x;
    s_hist[tid] = 0u;
    if (tid == 0u) s_out = 0u;
    __syncthreads();
    const uint4* wv = reinterpret_cast<const uint4*>(w + (size_t)row * cols);
    for (uint32_t i = tid; i < (cols >> 3); i += 256u) m5_pico12_tally(__ldg(wv + i), s_hist);
    __syncthreads();
    if (map0->map[tid] == 15u) atomicAdd(&s_out, s_hist[tid]);
    __syncthreads();
    const uint32_t pal = s_out > thresh ? 1u : 0u;
    if (tid == 0u && pal != 0u) atomicOr(row_pal + (row >> 5), 1u << (row & 31u));
    if (s_hist[tid] != 0u) atomicAdd(hist512 + pal * 256u + tid, s_hist[tid]);
}

/* One CTA per row: exact 1-pass Lloyd palette reassignment — assigns row `blockIdx.x` to whichever of map[0] or
 * map[1] produces strictly fewer outliers on that row, and accumulates exact hist512[p * 256 + e]. */
__global__ void __launch_bounds__(256) k_m5_bf16_pico12_row_reassign_hist(
    const uint16_t* __restrict__ w, uint32_t cols, const M5Pico12ExpMap* __restrict__ maps,
    uint32_t* __restrict__ hist512, uint32_t* __restrict__ row_pal)
{
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_out[2];
    const uint32_t tid = threadIdx.x;
    const uint32_t row = blockIdx.x;
    s_hist[tid] = 0u;
    if (tid < 2u) s_out[tid] = 0u;
    __syncthreads();
    const uint4* wv = reinterpret_cast<const uint4*>(w + (size_t)row * cols);
    for (uint32_t i = tid; i < (cols >> 3); i += 256u) m5_pico12_tally(__ldg(wv + i), s_hist);
    __syncthreads();
    const uint32_t h = s_hist[tid];
    if (h != 0u) {
        if (maps[0].map[tid] == 15u) atomicAdd(&s_out[0], h);
        if (maps[1].map[tid] == 15u) atomicAdd(&s_out[1], h);
    }
    __syncthreads();
    const uint32_t pal = (s_out[1] < s_out[0]) ? 1u : 0u;
    if (tid == 0u && pal != 0u) atomicOr(row_pal + (row >> 5), 1u << (row & 31u));
    if (h != 0u) atomicAdd(hist512 + pal * 256u + tid, h);
}

/* Palette bits of the 16 rows of a tile (0 = palette 0 everywhere). */
__device__ __forceinline__ uint32_t m5_pico12_tile_pal(const uint32_t* row_pal, uint32_t tile) {
    return row_pal ? (__ldg(row_pal + (tile >> 1)) >> ((tile & 1u) * 16u)) & 0xFFFFu : 0u;
}

/* One CTA per 16-row tile: tile_cnt[tile] = number of outliers. */
__global__ void __launch_bounds__(256) k_m5_bf16_pico12_count_tile_outliers(
    const uint16_t* __restrict__ w, uint32_t cols, const M5Pico12ExpMap* __restrict__ map,
    const uint32_t* __restrict__ row_pal, uint32_t* __restrict__ tile_cnt)
{
    __shared__ uint8_t  s_map[2][256];
    __shared__ uint32_t s_cnt;
    const uint32_t tid  = threadIdx.x;
    const uint32_t tile = blockIdx.x;
    s_map[0][tid] = map[0].map[tid];
    s_map[1][tid] = map[1].map[tid];
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();
    const uint32_t pal    = m5_pico12_tile_pal(row_pal, tile);
    const uint32_t row_u4 = cols >> 3;
    const uint4*   wv     = reinterpret_cast<const uint4*>(w + (size_t)tile * 16u * cols);
    uint32_t cnt = 0u;
    for (uint32_t v = tid; v < 16u * row_u4; v += 256u) {
        const uint8_t* m = s_map[(pal >> (v / row_u4)) & 1u];
        const uint4    x = __ldg(wv + v);
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) cnt += m[(m5_pico12_half(x, j) >> 7) & 0xFFu] == 15u ? 1u : 0u;
    }
    atomicAdd(&s_cnt, cnt);
    __syncthreads();
    if (tid == 0u) tile_cnt[tile] = s_cnt;
}

/* One CTA per 16-row tile: writes the lo and hi planes and the tile's CSR entries. An exclusive prefix sum over the
 * 256 threads places the outliers, so the list is sorted by (row, col) and every load produces the same bytes. */
__global__ void __launch_bounds__(256) k_m5_bf16_pico12_pack(
    const uint16_t* __restrict__ w, const M5Pico12ExpMap* __restrict__ map, const __grid_constant__ M5Pico12Weight P)
{
    __shared__ uint8_t  s_map[2][256];
    __shared__ uint32_t s_cnt[8];
    const uint32_t tid  = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t tile = blockIdx.x;
    s_map[0][tid] = map[0].map[tid];
    s_map[1][tid] = map[1].map[tid];
    __syncthreads();
    const uint32_t pal    = m5_pico12_tile_pal(P.row_pal, tile);
    const uint32_t row_u4 = P.cols >> 3;
    const size_t   e0     = (size_t)tile * 16u * P.cols;
    const uint4*   wv     = reinterpret_cast<const uint4*>(w + e0);
    uint2*         lo_v   = reinterpret_cast<uint2*>(P.lo + e0);
    uint32_t*      hi_v   = reinterpret_cast<uint32_t*>(P.hi + (e0 >> 1));
    uint32_t       base   = P.tile_off ? P.tile_off[tile] : 0u;

    for (uint32_t v = tid; v < 16u * row_u4; v += 256u) { /* 2 * cols vectors, a multiple of 256: all threads stay in */
        const uint32_t lrow = v / row_u4;
        const uint8_t* m    = s_map[(pal >> lrow) & 1u];
        const uint4    x    = __ldg(wv + v);
        uint32_t lo0 = 0u, lo1 = 0u, nibs = 0u, out = 0u;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            uint32_t       lo;
            const uint32_t nib = m5_pico12_encode1(m5_pico12_half(x, j), m, lo);
            if (j < 4u) lo0 |= lo << (j * 8u);
            else        lo1 |= lo << ((j - 4u) * 8u);
            nibs |= nib << (j * 4u);
            out  |= (nib == 15u ? 1u : 0u) << j;
        }
        lo_v[v] = make_uint2(lo0, lo1);
        hi_v[v] = nibs;
        if (P.tile_off == nullptr) continue;

        const uint32_t n_out = __popc(out);
        uint32_t end = n_out;
        #pragma unroll
        for (uint32_t s = 1u; s < 32u; s <<= 1) {
            const uint32_t below = __shfl_up_sync(0xffffffffu, end, s);
            if (lane >= s) end += below;
        }
        if (lane == 31u) s_cnt[warp] = end;
        __syncthreads();
        uint32_t pos = base + end - n_out;
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t c = s_cnt[i];
            if (i < warp) pos += c;
            base += c;
        }
        for (; out != 0u; out &= out - 1u, ++pos) {
            const uint32_t j = __ffs(out) - 1u;
            P.out_rc[pos]  = (lrow << 28) | (((v - lrow * row_u4) << 3) + j);
            P.out_val[pos] = (uint16_t)m5_pico12_half(x, j);
        }
        __syncthreads();
    }
}

struct M5Pico12Tile {
    uint4 a, b, h; /* one row, 32 columns: 32 lo bytes and 32 nibbles */
};

/* Inline L2::evict_first policy + load so CUDA 13.0 sm_121a emits real L2::evict_first without
 * waiting for SPARKLES_HAS_L2_CACHE_HINT (CUDA 13.4+) and without keeping a 64-bit policy live.
 * Guarded on CUDA >= 12.9 (SmallTide fe147378, MIT) so older toolkits fall back cleanly. */
__device__ __forceinline__ void m5_pico12_ld_evict_256b(const void* ptr, uint4& lo, uint4& hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
    asm volatile(
        "{ .reg .b64 policy; createpolicy.fractional.L2::evict_first.b64 policy, 1.0;\n"
        "  ld.global.nc.L1::no_allocate.L2::cache_hint.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], policy; }"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
          "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(ptr));
#else
    m5_ld_evict_first_256b(ptr, l2_evict_first_policy(), lo, hi);
#endif
}

__device__ __forceinline__ uint4 m5_pico12_ld_evict_128b(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9))
    uint4 v;
    asm volatile(
        "{ .reg .b64 policy; createpolicy.fractional.L2::evict_first.b64 policy, 1.0;\n"
        "  ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], policy; }"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return m5_ld_evict_first_128b(ptr, l2_evict_first_policy());
#endif
}

/* Y[n][r] = sum_k W[r][k] * X[n][k] (+ Y) for up to NR*8 tokens (NR in {1, 2, 4} -> T <= 8, 16, 32),
 * straight from the packed planes.
 * One CTA per 16 rows with m5_pico12_kw(cols) warps, warp w taking every kw-th block of 128 columns. Lane 4g + t holds
 * rows g and g + 8, token g (+ 8/16/24), and quarter t of the block, which feeds 8 MMA steps of 4 columns.
 *
 * A (row, token) result never depends on T: the block order inside a warp, the warp order of the split-K sum and the
 * one-by-one CSR order of the outliers are all fixed. T=1 decode and T=2..32 verify are therefore bit-identical. */
template <bool L2_STREAM, uint32_t NR, bool TWO_PAL, bool FP32_OUT, bool FUSE_RELU2>
__global__ void __launch_bounds__(256, 2) k_m5_linear_bf16_pico12_wmma_n16_sk(
    const __nv_bfloat16* __restrict__ X, const __grid_constant__ M5Pico12Weight P, void* __restrict__ Y,
    uint32_t T, bool accumulate, float relu2_clamp)
{
    static_assert(NR == 1u || NR == 2u || NR == 4u, "NR must be 1, 2 or 4 (T <= 8, 16, 32)");
    static_assert(!(FP32_OUT && FUSE_RELU2), "ReLU2 is fused into the BF16 epilogue only");

    __shared__ union {
        alignas(16) float4 red[NR][8][32];    /* split-K partial sums (4 / 8 / 16 KiB) */
        alignas(16) float  prod[NR * 1024u];  /* then x * w for a run of outliers */
    } sm;
    __shared__ uint32_t s_start[17];          /* first entry of each row in that run */

    const uint32_t tid  = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    const uint32_t tile = blockIdx.x, row = tile * 16u + g, cols = P.cols, kw = blockDim.x >> 5;

    uint32_t lut0[4], lut1[4]; /* rows g and g + 8 (when !TWO_PAL, P.lut[0] is read directly from const-mem!) */
    if constexpr (TWO_PAL) {
        const uint32_t pal = m5_pico12_tile_pal(P.row_pal, tile);
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            lut0[i] = ((pal >> g) & 1u) ? P.lut[1][i] : P.lut[0][i];
            lut1[i] = ((pal >> (g + 8u)) & 1u) ? P.lut[1][i] : P.lut[0][i];
        }
    }
    uint32_t o_beg = 0u, o_end = 0u;
    if (P.tile_off) {
        o_beg = __ldg(P.tile_off + tile);
        o_end = __ldg(P.tile_off + tile + 1u);
    }

    const uint8_t* lo_p = P.lo + (size_t)row * cols + t * 32u;
    const uint8_t* hi_p = P.hi + (size_t)row * (cols >> 1) + t * 16u;
    auto ld_lo = [&](uint32_t r, uint32_t k, M5Pico12Tile& w) {
        const uint8_t* p = lo_p + (size_t)(r * 8u) * cols + k;
        if constexpr (L2_STREAM) m5_pico12_ld_evict_256b(p, w.a, w.b);
        else                     m5_ld_l2_normal_256b(p, w.a, w.b);
    };
    auto ld_hi = [&](uint32_t r, uint32_t k, M5Pico12Tile& w) {
        const uint8_t* p = hi_p + (size_t)(r * 4u) * cols + (k >> 1);
        if constexpr (L2_STREAM) w.h = m5_pico12_ld_evict_128b(p);
        else                     w.h = m5_ld_l2_normal_128b(p);
    };

    /* The first weights are requested before the PDL wait, every later block overlapped where register budget allows. */
    uint32_t     k = warp * 128u;
    M5Pico12Tile w0{}, w1{}, n0{}, n1{};
    ld_lo(0u, k, w0);
    ld_hi(0u, k, w0);
    ld_lo(1u, k, w1);
    ld_hi(1u, k, w1);
    m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));

    const uint4  zero = make_uint4(0u, 0u, 0u, 0u);
    const bool   on0  = g < T;
    const bool   on1  = (NR >= 2u) && (g + 8u < T);
    const bool   on2  = (NR == 4u) && (g + 16u < T);
    const bool   on3  = (NR == 4u) && (g + 24u < T);
    const uint4* x0   = reinterpret_cast<const uint4*>(X + (size_t)g * cols) + t * 4u;
    const size_t x_s8 = (size_t)cols; /* +8 tokens in uint4 units (8 * cols * 2B / 16B = cols) */
    (void)on1; (void)on2; (void)on3; (void)x_s8; (void)n0; (void)n1;
    float d[NR][4];
    #pragma unroll
    for (uint32_t r = 0u; r < NR; ++r) d[r][0] = d[r][1] = d[r][2] = d[r][3] = 0.0f;

    for (;;) {
        const uint32_t kn   = k + kw * 128u;
        const bool     more = kn < cols;
        if constexpr (NR <= 2u) {
            if (more) {
                ld_lo(0u, kn, n0);
                ld_lo(1u, kn, n1);
                if constexpr (NR == 1u) {
                    ld_hi(0u, kn, n0);
                    ld_hi(1u, kn, n1);
                }
            }
        }
        uint4 xa = zero, xb = zero;
        uint4 xc = zero, xd = zero;
        #pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) {
            /* For NR==2, w0.a and w1.a are dead once s==4; hoist next hi loads early to overlap with s=4..7 MMAs! */
            if constexpr (NR == 2u) {
                if (s == 4u && more) {
                    ld_hi(0u, kn, n0);
                    ld_hi(1u, kn, n1);
                }
            }
            if ((s & 1u) == 0u) {
                const size_t x_off = (k >> 3) + (s >> 1);
                xa = on0 ? m5_pdl_ld_u4(x0 + x_off) : zero;
                if constexpr (NR >= 2u) xb = on1 ? m5_pdl_ld_u4(x0 + x_s8 + x_off) : zero;
                if constexpr (NR == 4u) {
                    xc = on2 ? m5_pdl_ld_u4(x0 + x_s8 * 2u + x_off) : zero;
                    xd = on3 ? m5_pdl_ld_u4(x0 + x_s8 * 3u + x_off) : zero;
                }
            }
            const M5Pico12x4 a = [&]() {
                const uint32_t w = m5_pico12_word(s < 4u ? w0.a : w0.b, s & 3u);
                const uint32_t h = m5_pico12_half(w0.h, s);
                if constexpr (TWO_PAL) return m5_pico12_decode4(w, h, lut0);
                else                   return m5_pico12_decode4(w, h, P.lut[0]);
            }();
            const M5Pico12x4 b = [&]() {
                const uint32_t w = m5_pico12_word(s < 4u ? w1.a : w1.b, s & 3u);
                const uint32_t h = m5_pico12_half(w1.h, s);
                if constexpr (TWO_PAL) return m5_pico12_decode4(w, h, lut1);
                else                   return m5_pico12_decode4(w, h, P.lut[0]);
            }();
            mma_m16n8k16_bf16_f32(d[0][0], d[0][1], d[0][2], d[0][3], a.w01, b.w01, a.w23, b.w23,
                                  (s & 1u) ? xa.z : xa.x, (s & 1u) ? xa.w : xa.y);
            if constexpr (NR >= 2u) {
                mma_m16n8k16_bf16_f32(d[1][0], d[1][1], d[1][2], d[1][3], a.w01, b.w01, a.w23, b.w23,
                                      (s & 1u) ? xb.z : xb.x, (s & 1u) ? xb.w : xb.y);
            }
            if constexpr (NR == 4u) {
                mma_m16n8k16_bf16_f32(d[2][0], d[2][1], d[2][2], d[2][3], a.w01, b.w01, a.w23, b.w23,
                                      (s & 1u) ? xc.z : xc.x, (s & 1u) ? xc.w : xc.y);
                mma_m16n8k16_bf16_f32(d[3][0], d[3][1], d[3][2], d[3][3], a.w01, b.w01, a.w23, b.w23,
                                      (s & 1u) ? xd.z : xd.x, (s & 1u) ? xd.w : xd.y);
            }
        }
        if (!more) break;
        if constexpr (NR == 4u) {
            /* Keep peak register pressure <= 96 regs (0 spills at 2 CTAs/SM): reload next K-block after 32 MMAs. */
            ld_lo(0u, kn, w0);
            ld_hi(0u, kn, w0);
            ld_lo(1u, kn, w1);
            ld_hi(1u, kn, w1);
        } else {
            w0 = n0;
            w1 = n1;
        }
        k = kn;
    }
    m5_pdl_launch_dependents();

    if (warp > 0u) {
        #pragma unroll
        for (uint32_t r = 0u; r < NR; ++r) sm.red[r][warp][lane] = make_float4(d[r][0], d[r][1], d[r][2], d[r][3]);
    }
    __syncthreads();
    if (warp == 0u) {
        for (uint32_t w = 1u; w < kw; ++w) {
            #pragma unroll
            for (uint32_t r = 0u; r < NR; ++r) {
                const float4 v = sm.red[r][w][lane];
                d[r][0] += v.x;
                d[r][1] += v.y;
                d[r][2] += v.z;
                d[r][3] += v.w;
            }
        }
    }

    /* Outliers, in runs that fit `prod`: all threads multiply, then each lane of warp 0 adds its two rows' entries in
     * CSR order. No floating-point atomics: their order, and so the rounding, would change from run to run. */
    if (o_beg < o_end) {
        const uint32_t sh  = T <= 1u ? 0u : 32u - (uint32_t)__clz(T - 1u); /* T rounded up to a power of two */
        const uint32_t cap = (NR * 1024u) >> sh;
        for (uint32_t o = o_beg; o < o_end; o += cap) {
            const uint32_t n = o_end - o < cap ? o_end - o : cap;
            __syncthreads(); /* warp 0 is done with `sm` */
            for (uint32_t i = tid; i < (n << sh); i += blockDim.x) {
                const uint32_t c = i >> sh, tok = i & ((1u << sh) - 1u);
                const uint32_t rc = __ldg(P.out_rc + o + c);
                if (tok < T) {
                    const float x = __bfloat162float(m5_pdl_ld_bf16(X + (size_t)tok * cols + (rc & 0x0FFFFFFFu)));
                    sm.prod[i] = x * __uint_as_float((uint32_t)__ldg(P.out_val + o + c) << 16);
                }
                if (tok == 0u) {
                    for (uint32_t l = c == 0u ? 0u : (__ldg(P.out_rc + o + c - 1u) >> 28) + 1u; l <= (rc >> 28); ++l) s_start[l] = c;
                    if (c + 1u == n) {
                        for (uint32_t l = (rc >> 28) + 1u; l <= 16u; ++l) s_start[l] = n;
                    }
                }
            }
            __syncthreads();
            if (warp == 0u) {
                #pragma unroll
                for (uint32_t h = 0u; h < 2u; ++h) {
                    const uint32_t end = s_start[g + h * 8u + 1u];
                    for (uint32_t c = s_start[g + h * 8u]; c < end; ++c) {
                        #pragma unroll
                        for (uint32_t q = 0u; q < NR * 2u; ++q) {
                            const uint32_t tok = (q >> 1) * 8u + t * 2u + (q & 1u);
                            if (tok < T) d[q >> 1][h * 2u + (q & 1u)] += sm.prod[(c << sh) + tok];
                        }
                    }
                }
            }
        }
    }

    if (warp != 0u) return;
    #pragma unroll
    for (uint32_t h = 0u; h < 2u; ++h) {
        #pragma unroll
        for (uint32_t q = 0u; q < NR * 2u; ++q) {
            const uint32_t tok = (q >> 1) * 8u + t * 2u + (q & 1u);
            if (tok < T) {
                store_linear_out<FP32_OUT, FUSE_RELU2>(Y, (uint64_t)tok * P.rows + row + h * 8u,
                                                       d[q >> 1][h * 2u + (q & 1u)], accumulate, relu2_clamp);
            }
        }
    }
}

template <bool FP32_OUT, bool FUSE_RELU2>
inline void launch_bf16_pico12(const __nv_bfloat16* X, const M5Pico12Weight& P, void* Y, uint32_t T,
                               bool accumulate, float relu2_clamp, cudaStream_t stream)
{
    const dim3 grid(P.rows / 16u), block(m5_pico12_kw(P.cols) * 32u);
    if (T <= 8u && !P.row_pal) {
        m5_launch_pdl(k_m5_linear_bf16_pico12_wmma_n16_sk<true, 1u, false, FP32_OUT, FUSE_RELU2>, grid, block, 0, stream,
            X, P, Y, T, accumulate, relu2_clamp);
    } else if (T <= 8u) {
        m5_launch_pdl(k_m5_linear_bf16_pico12_wmma_n16_sk<true, 1u, true, FP32_OUT, FUSE_RELU2>, grid, block, 0, stream,
            X, P, Y, T, accumulate, relu2_clamp);
    } else if (T <= 16u && !P.row_pal) {
        m5_launch_pdl(k_m5_linear_bf16_pico12_wmma_n16_sk<true, 2u, false, FP32_OUT, FUSE_RELU2>, grid, block, 0, stream,
            X, P, Y, T, accumulate, relu2_clamp);
    } else if (T <= 16u) {
        m5_launch_pdl(k_m5_linear_bf16_pico12_wmma_n16_sk<true, 2u, true, FP32_OUT, FUSE_RELU2>, grid, block, 0, stream,
            X, P, Y, T, accumulate, relu2_clamp);
    } else if (!P.row_pal) {
        m5_launch_pdl(k_m5_linear_bf16_pico12_wmma_n16_sk<true, 4u, false, FP32_OUT, FUSE_RELU2>, grid, block, 0, stream,
            X, P, Y, T, accumulate, relu2_clamp);
    } else {
        m5_launch_pdl(k_m5_linear_bf16_pico12_wmma_n16_sk<true, 4u, true, FP32_OUT, FUSE_RELU2>, grid, block, 0, stream,
            X, P, Y, T, accumulate, relu2_clamp);
    }
}

/* Run a linear layer from the packed copy of W, if it has one: T <= 32 (covering C8 K=2/3/4 -> T=16/24/32 and
 * short prompts in a single pass), or any T under causal decode in tiles of 32 (results do not depend on T). */
template <bool FP32_OUT, bool FUSE_RELU2>
inline bool try_launch_bf16_pico12(const __nv_bfloat16* X, const M5LinearWeight& W, void* Y, uint32_t T,
                                   bool accumulate, float relu2_clamp, cudaStream_t stream)
{
    const M5Pico12Weight* P = W.pico12;
    if (!P || W.format != M5_WEIGHT_BF16 || P->src != W.data || P->rows != W.rows || P->cols != W.cols) return false;
    if ((((uintptr_t)X) & 15u) != 0u || !m5_pico12_should_dispatch(T, m5_causal_tiles(T))) return false;
    constexpr uint32_t kTile = m5_pico12_max_tile_rows();
    const size_t y_stride = (size_t)W.rows * (FP32_OUT ? sizeof(float) : sizeof(__nv_bfloat16));
    for (uint32_t t0 = 0u; t0 < T; t0 += kTile) {
        launch_bf16_pico12<FP32_OUT, FUSE_RELU2>(X + (size_t)t0 * W.cols, *P, static_cast<uint8_t*>(Y) + t0 * y_stride,
                                                 std::min(T - t0, kTile), accumulate, relu2_clamp, stream);
    }
    return true;
}

/* The passes of m5_pico12_make_plan on the GPU. `scratch` holds m5_pico12_scratch_bytes(rows) bytes. */
struct M5Pico12GpuOps {
    const uint16_t* w;
    uint32_t        rows, cols;
    uint32_t*       d_hist; /* [512] */
    M5Pico12ExpMap* d_map;  /* [2] */
    uint32_t*       d_pal;  /* [ceil(rows / 32)] */
    uint32_t*       d_cnt;  /* [rows / 16] */
    cudaStream_t    stream;

    M5Pico12GpuOps(const M5LinearWeight& W, void* scratch, cudaStream_t s)
        : w(static_cast<const uint16_t*>(W.data)), rows(W.rows), cols(W.cols),
          d_hist(static_cast<uint32_t*>(scratch)), d_map(reinterpret_cast<M5Pico12ExpMap*>(d_hist + 512)),
          d_pal(reinterpret_cast<uint32_t*>(d_map + 2)), d_cnt(d_pal + (W.rows + 31u) / 32u), stream(s) {}

    bool put(void* dst, const void* src, size_t bytes) {
        return bytes == 0u || cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
    }
    bool get(uint32_t* dst, const uint32_t* src, size_t n) {
        return cudaMemcpyAsync(dst, src, n * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess && sync();
    }
    bool zero(uint32_t* dst, size_t n) {
        return cudaMemsetAsync(dst, 0, n * sizeof(uint32_t), stream) == cudaSuccess;
    }
    bool sync() { return cudaStreamSynchronize(stream) == cudaSuccess && cudaGetLastError() == cudaSuccess; }

    bool hist(uint32_t* h) {
        if (!zero(d_hist, 256u)) return false;
        k_m5_bf16_pico12_hist<<<std::min((rows * cols + 2047u) / 2048u, 512u), 256u, 0, stream>>>(w, rows * cols, d_hist);
        return get(h, d_hist, 256u);
    }
    bool classify(const M5Pico12ExpMap& map, uint32_t* h, std::vector<uint32_t>& pal, uint32_t thresh) {
        pal.resize((rows + 31u) / 32u);
        if (!put(d_map, &map, sizeof(map)) || !zero(d_hist, 512u) || !zero(d_pal, pal.size())) return false;
        k_m5_bf16_pico12_row_classify_hist<<<rows, 256u, 0, stream>>>(w, cols, thresh, d_map, d_hist, d_pal);
        return get(pal.data(), d_pal, pal.size()) && get(h, d_hist, 512u);
    }
    bool reassign(const M5Pico12ExpMap& map0, const M5Pico12ExpMap& map1, uint32_t* h, std::vector<uint32_t>& pal) {
        pal.resize((rows + 31u) / 32u);
        const M5Pico12ExpMap both[2] = {map0, map1};
        if (!put(d_map, both, sizeof(both)) || !zero(d_hist, 512u) || !zero(d_pal, pal.size())) return false;
        k_m5_bf16_pico12_row_reassign_hist<<<rows, 256u, 0, stream>>>(w, cols, d_map, d_hist, d_pal);
        return get(pal.data(), d_pal, pal.size()) && get(h, d_hist, 512u);
    }
    bool count(const M5Pico12Plan& p, uint32_t* c) {
        if (!put(d_map, p.map, sizeof(p.map))) return false;
        if (p.two_pal && !put(d_pal, p.row_pal.data(), p.row_pal.size() * sizeof(uint32_t))) return false;
        k_m5_bf16_pico12_count_tile_outliers<<<rows / 16u, 256u, 0, stream>>>(w, cols, d_map, p.two_pal ? d_pal : nullptr, d_cnt);
        return get(c, d_cnt, rows / 16u);
    }
};

} /* anonymous namespace */

bool m5_pico12_plan(const M5LinearWeight& W, void* scratch, M5Pico12Plan& plan, cudaStream_t stream) {
    if (W.format != M5_WEIGHT_BF16 || !W.data || (((uintptr_t)W.data) & 15u) != 0u) return false;
    M5Pico12GpuOps ops(W, scratch, stream);
    return m5_pico12_make_plan(ops, W.rows, W.cols, plan);
}

bool m5_pico12_pack_async(const M5LinearWeight& W, const M5Pico12Plan& plan, M5Pico12ExpMap* d_map_slot, void* mem,
                          M5Pico12Weight& out, cudaStream_t stream)
{
    if (!d_map_slot || !mem || !W.data) return false;
    out = m5_pico12_bind(mem, plan, W.rows, W.cols, W.data);
    if (cudaMemcpyAsync(d_map_slot, plan.map, sizeof(plan.map), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
    }
    if (!plan.row_pal.empty() &&
        cudaMemcpyAsync(out.row_pal, plan.row_pal.data(), plan.row_pal.size() * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
    }
    if (!plan.tile_off.empty() &&
        cudaMemcpyAsync(out.tile_off, plan.tile_off.data(), plan.tile_off.size() * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
    }
    k_m5_bf16_pico12_pack<<<W.rows / 16u, 256u, 0, stream>>>(static_cast<const uint16_t*>(W.data), d_map_slot, out);
    return cudaGetLastError() == cudaSuccess;
}

bool m5_pico12_pack(const M5LinearWeight& W, const M5Pico12Plan& plan, void* scratch, void* mem, M5Pico12Weight& out,
                    cudaStream_t stream)
{
    M5Pico12GpuOps ops(W, scratch, stream);
    return m5_pico12_pack_async(W, plan, ops.d_map, mem, out, stream) && ops.sync();
}

} /* namespace m5 */
} /* namespace sparkles */

#endif /* __CUDACC__ && M5_PICO12_KERNELS */
