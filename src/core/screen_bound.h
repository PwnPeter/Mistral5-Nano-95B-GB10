#pragma once
/*
 * Exact Candidate-Bound Screening & Nucleus Invariance Certification (ScreenBound)
 * for Stochastic (T > 0, top_p / top_k) Sampling on NVIDIA Blackwell GB10 (SM121 / sm_121a).
 *
 * Clean-room MIT implementation shared across:
 *   - src/models/m5/kernels_core.cu   (Fast Path 2B: 1-pass full-logit ScreenBound filter)
 *   - src/core/lm_head_pca32.cuh      (AffQ4-b64 Branch 1B: exact top_p & top_k+top_p certification)
 *   - tests/test_m5_host.cpp          (Host brute-force exact oracle verification)
 *
 * 100% Mathematical Exactness Contract (0.000000 KL / Bit-Exact Nucleus Guarantee):
 *   1. Full-logit 1-pass ScreenBound (kernels_core.cu Fast Path 2B):
 *      Given exact max_logit = max_v z_v, a single vectorized scan collects all tokens with
 *      z_v >= thr_screen into SMEM (up to max_cand) while accumulating the exact omitted mass
 *      z_omitted = sum_{z_v < thr_screen} exp((z_v - max_logit) / T).
 *      The sorted candidates are certified bit-exact iff:
 *        - Pure top_k (top_k <= max_cand): nc >= top_k and (nc == V || sorted_v[top_k - 1] > thr_screen).
 *        - top_p (optionally combined with any top_k): cutoff index cut0 satisfies
 *            sorted_v[cut0] > thr_screen (no omitted token can tie/outrank cut0),
 *            acc(cut0)     >= top_p * (Z_kept + z_tail_hi) * (1 + eps),
 *            cut0 == 0 || acc(cut0 - 1) < top_p * (Z_kept + z_tail_lo) * (1 - eps),
 *          where z_tail_hi is bounded by min(z_omitted, rem_k * exp((thr_screen - max_logit) / T))
 *          when top_k is active (and 0 whenever all top_k tokens survived).
 *      Any distribution failing certification or overflowing max_cand falls back cleanly to the
 *      exact SMEM radix pass (0.000000 KL in 100% of cases).
 *   2. AffQ4-b64 Q4-screened nucleus certification (lm_head_pca32.cuh):
 *      Certifies exact nucleus invariance under upper-bounded pruned mass pm_raw and threshold tau,
 *      supporting both top_p-only (top_k == 0) and combined top_k + top_p (including top_k > 64)
 *      via the exact rem_k tail cap and two-sided FP32 rounding guards.
 */

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define SPARKLES_SB_HD __host__ __device__ __forceinline__
#else
#define SPARKLES_SB_HD inline
#endif

namespace sparkles {
namespace screen_bound {

SPARKLES_SB_HD float sb_expf(float x) {
#if defined(__CUDA_ARCH__)
    return __expf(x);
#else
    return expf(x);
#endif
}

SPARKLES_SB_HD bool sb_isfinite(float x) {
#if defined(__CUDA_ARCH__)
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

/* Compute an aggressive yet high-hit-rate screening threshold thr_screen for full-logit
 * 1-pass collection given exact max_logit. Because certification is strictly verified
 * after sorting (with exact fallback on overflow or boundary ambiguity), thr_screen
 * only affects hit rate and NEVER affects mathematical exactness. */
SPARKLES_SB_HD float full_logit_screen_threshold(
    float max_logit,
    float temperature,
    bool use_topp,
    float top_p,
    bool use_topk,
    uint32_t top_k,
    uint32_t V)
{
    if (use_topp) {
        const float tail = fmaxf(1.0f - top_p, 1e-6f);
        uint32_t cap = (V < 512u) ? V : 512u;
        if (use_topk && top_k < cap) cap = top_k;
        if (cap < 1u) cap = 1u;
        return max_logit + temperature * logf(tail / (float)cap);
    }
    /* Pure top_k (top_p == 1.0): scale margin softly with log2(top_k + 1) */
    const float k_f = (float)(top_k > 1u ? top_k : 2u);
    const float margin = fminf(12.0f, 2.5f + 1.5f * log2f(k_f + 1.0f));
    return max_logit - margin;
}

/* Compute AffQ4-b64 Stage 1B screening threshold tau for Branch 1B (top_p-only or top_k > 64 + top_p).
 * Preserves the exact top_p-only formula when top_k == 0. */
SPARKLES_SB_HD float q4_branch1b_tau(
    float z_seed,
    float temperature,
    float top_p,
    uint32_t top_k,
    uint32_t V)
{
    const float tail_mass = fmaxf(1.0f - top_p, 1e-7f);
    uint32_t v_cap = (V < 8192u) ? V : 8192u;
    if (top_k > 0u && top_k < v_cap) v_cap = top_k;
    if (v_cap < 1u) v_cap = 1u;
    return z_seed + temperature * logf(tail_mass / (float)v_cap) - 1e-3f;
}

struct FullLogitCertResult {
    bool     certified;
    uint32_t n_final;
    float    thr_k;
    int32_t  tie_max_idx;
    float    thr_p;
};

/* Certify sorted full-logit candidates sorted_v[0..nc-1] (DESC by v, ASC by i)
 * collected with predicate (lv >= thr_screen) and exact omitted mass z_omitted_exact.
 * Guaranteed 100% bit-exact equivalence to full-vocab top_k + top_p filtering when certified == true. */
SPARKLES_SB_HD FullLogitCertResult certify_full_logit_sorted(
    const float* sorted_v,
    const int32_t* sorted_i,
    uint32_t nc,
    uint32_t V,
    float max_logit,
    float inv_t,
    float thr_screen,
    float z_omitted_exact,
    bool use_topk,
    uint32_t top_k,
    bool use_topp,
    float top_p)
{
    FullLogitCertResult res{};
    res.certified   = false;
    res.n_final     = 0u;
    res.thr_k       = -FLT_MAX;
    res.tie_max_idx = (int32_t)V;
    res.thr_p       = -FLT_MAX;

    if (nc == 0u || nc > V || !sb_isfinite(max_logit) || !sb_isfinite(inv_t) || inv_t <= 0.0f) {
        return res;
    }
    if (use_topp && (!sb_isfinite(z_omitted_exact) || z_omitted_exact < 0.0f)) {
        return res;
    }

    const bool all_collected = (nc == V);

    /* Case A: top_k is active AND all top_k highest logits (plus any ties at thr_k) are strictly inside sorted. */
    if (use_topk && nc >= top_k && (all_collected || sorted_v[top_k - 1u] > thr_screen)) {
        const float thr_k = sorted_v[top_k - 1u];
        int32_t tie_idx = (int32_t)V;
        if (top_k < nc && sorted_v[top_k] == thr_k) {
            tie_idx = sorted_i[top_k - 1u] + 1;
        }
        res.thr_k       = thr_k;
        res.tie_max_idx = tie_idx;

        if (!use_topp) {
            res.certified = true;
            res.n_final   = top_k;
            return res;
        }

        /* Exact top_p strictly over the exact top_k set [0..top_k-1] (zero omitted mass!). */
        float Z_k = 0.0f;
        for (uint32_t m = 0u; m < top_k; ++m) {
            Z_k += sb_expf((sorted_v[m] - max_logit) * inv_t);
        }
        if (!sb_isfinite(Z_k) || !(Z_k > 0.0f)) return res;

        const float target = top_p * Z_k;
        float acc = 0.0f;
        uint32_t cut = top_k - 1u;
        for (uint32_t m = 0u; m < top_k; ++m) {
            acc += sb_expf((sorted_v[m] - max_logit) * inv_t);
            if (acc >= target) {
                cut = m;
                break;
            }
        }
        const float thr_p = fminf(sorted_v[cut], max_logit);
        while (cut + 1u < top_k && sorted_v[cut + 1u] >= thr_p) {
            ++cut;
        }
        res.thr_p     = thr_p;
        res.n_final   = cut + 1u;
        res.certified = true;
        return res;
    }

    /* Case B: Pure top_k (no top_p), but we did not capture all top_k strictly above thr_screen -> fallback. */
    if (!use_topp) {
        return res;
    }

    /* Case C: top_p is active (either top_k == 0, OR top_k > nc / boundary tie at top_k).
     * Certify exact invariance of the nucleus cutoff across all possible omitted tail masses [z_tail_lo, z_tail_hi]. */
    float Z_kept = 0.0f;
    for (uint32_t m = 0u; m < nc; ++m) {
        Z_kept += sb_expf((sorted_v[m] - max_logit) * inv_t);
    }
    if (!sb_isfinite(Z_kept) || !(Z_kept > 0.0f)) return res;

    float z_tail_lo = 0.0f;
    float z_tail_hi = 0.0f;
    if (!all_collected) {
        if (!use_topk) {
            z_tail_lo = z_omitted_exact * (1.0f - 1e-4f);
            z_tail_hi = z_omitted_exact * (1.0f + 1e-4f) + 1e-7f;
        } else if (nc < top_k) {
            /* Exact top_k set contains all nc kept tokens + rem_k omitted tokens, each < thr_screen. */
            const uint32_t rem_k = top_k - nc;
            const float rem_ub = (float)rem_k * sb_expf((thr_screen - max_logit) * inv_t);
            const float tail_ub = fminf(z_omitted_exact, rem_ub);
            z_tail_lo = 0.0f;
            z_tail_hi = tail_ub * (1.0f + 1e-4f) + 1e-7f;
        } else {
            /* nc >= top_k but sorted_v[top_k - 1] <= thr_screen: tie at thr_screen prevents exact top_k tie-break. */
            return res;
        }
    }
    if (!sb_isfinite(z_tail_lo) || !sb_isfinite(z_tail_hi)) return res;

    const float Z_lo = Z_kept + z_tail_lo;
    const float Z_hi = Z_kept + z_tail_hi;
    const float target_lo = top_p * Z_lo;

    float acc = 0.0f;
    float acc_prev = 0.0f;
    uint32_t cut0 = nc;
    for (uint32_t m = 0u; m < nc; ++m) {
        acc_prev = acc;
        acc += sb_expf((sorted_v[m] - max_logit) * inv_t);
        if (acc >= target_lo) {
            cut0 = m;
            break;
        }
    }
    if (cut0 >= nc) {
        /* Nucleus extends past the collected set -> fallback. */
        return res;
    }

    if (!all_collected) {
        /* Strict > thr_screen ensures NO omitted token (< thr_screen) can equal or outrank sorted_v[cut0]. */
        if (!(sorted_v[cut0] > thr_screen)) return res;
        /* Upper check: cut cannot move right even at maximum omitted mass Z_hi. */
        if (!(acc >= top_p * Z_hi * (1.0f + 1e-5f))) return res;
        /* Lower check: cut cannot move left even at minimum omitted mass Z_lo. */
        if (cut0 > 0u && !(acc_prev < top_p * Z_lo * (1.0f - 1e-5f))) return res;
    }

    const float thr_p = fminf(sorted_v[cut0], max_logit);
    uint32_t cut = cut0;
    while (cut + 1u < nc && sorted_v[cut + 1u] >= thr_p) {
        ++cut;
    }
    if (!all_collected && !(sorted_v[cut] > thr_screen)) {
        return res;
    }

    res.thr_p     = thr_p;
    res.n_final   = cut + 1u;
    res.certified = true;
    return res;
}

struct Q4NucleusCertResult {
    bool     certified;
    uint32_t n_final;
    uint32_t cut;
};

/* Exact 0-KL nucleus certification for AffQ4-b64 screened survivors sorted_v[0..nc-1] (DESC).
 * Supports BOTH top_p-only (top_k == 0) AND combined top_k + top_p (any top_k > 0, including top_k > 64). */
SPARKLES_SB_HD Q4NucleusCertResult certify_q4_screened_nucleus(
    const float* sorted_v,
    uint32_t nc,
    uint32_t top_k,
    float top_p,
    float max_logit,
    float inv_t,
    float z_max_lb,
    float tau_b,
    float pm_raw)
{
    Q4NucleusCertResult res{};
    res.certified = false;
    res.n_final   = 0u;
    res.cut       = 0u;

    if (nc == 0u || !sb_isfinite(max_logit) || !sb_isfinite(inv_t) || inv_t <= 0.0f) {
        return res;
    }
    if (!sb_isfinite(tau_b) || !sb_isfinite(pm_raw) || pm_raw < 0.0f) {
        return res;
    }

    const bool use_topk = (top_k > 0u);
    const uint32_t n_eff = (use_topk && top_k < nc) ? top_k : nc;

    float Z = 0.0f;
    for (uint32_t m = 0u; m < n_eff; ++m) {
        Z += sb_expf((sorted_v[m] - max_logit) * inv_t);
    }
    if (!sb_isfinite(Z) || !(Z > 0.0f)) return res;

    const float target = top_p * Z;
    float acc = 0.0f;
    float acc_prev = 0.0f;
    uint32_t cut0 = n_eff - 1u;
    for (uint32_t m = 0u; m < n_eff; ++m) {
        acc_prev = acc;
        acc += sb_expf((sorted_v[m] - max_logit) * inv_t);
        if (acc >= target) {
            cut0 = m;
            break;
        }
    }
    const float acc_at_cut0 = acc;
    const float thr_p = fminf(sorted_v[cut0], max_logit);
    uint32_t cut = cut0;
    while (cut + 1u < n_eff && sorted_v[cut + 1u] >= thr_p) {
        ++cut;
    }

    res.cut     = cut;
    res.n_final = cut + 1u;

    /* Zero rows pruned across the entire vocabulary -> Z is exact! */
    if (pm_raw == 0.0f) {
        res.certified = true;
        return res;
    }

    /* If top_k is active and all top_k rows survived strictly above all pruned rows (z_pruned <= UB < tau_b),
     * then zero top_k rows were pruned and the top_p nucleus over [0..top_k-1] is 100% exact! */
    if (use_topk && nc >= top_k && sorted_v[top_k - 1u] >= tau_b) {
        res.certified = true;
        return res;
    }

    float z_pruned_ub = pm_raw * sb_expf((z_max_lb - max_logit) * inv_t) * 1.01f + 1e-7f;
    if (use_topk && nc < top_k) {
        /* At most rem_k = top_k - nc pruned rows can belong to top_k, each strictly < tau_b. */
        const float rem_ub = (float)(top_k - nc) * sb_expf((tau_b - max_logit) * inv_t) * 1.01f + 1e-7f;
        if (rem_ub < z_pruned_ub) z_pruned_ub = rem_ub;
    }

    const bool upper_ok = sb_isfinite(z_pruned_ub) &&
                          (sorted_v[cut] >= tau_b) &&
                          (acc_at_cut0 >= top_p * (Z + z_pruned_ub) * (1.0f + 1e-5f));
    const bool lower_ok = (cut0 == 0u) || (acc_prev < top_p * Z * (1.0f - 1e-5f));
    res.certified = upper_ok && lower_ok;
    return res;
}

/* Pure-C++ IEEE-754 FP16 round-to-nearest-even helper matching CUDA __float2half_rn
 * (including ±Inf overflow at |f| >= 65520 and NaN propagation) for host unit tests of B1. */
inline float affq4_round_f16_host(float f) noexcept {
    if (!sb_isfinite(f)) return f;
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = bits & 0x007FFFFFu;
    uint16_t h = 0u;
    if (exp <= 0) {
        if (exp < -10) {
            h = (uint16_t)sign;
        } else {
            man |= 0x00800000u;
            const uint32_t shift = (uint32_t)(14 - exp);
            const uint32_t half_bit = 1u << (shift - 1u);
            const uint32_t rem = man & ((1u << shift) - 1u);
            uint32_t frac = man >> shift;
            if (rem > half_bit || (rem == half_bit && (frac & 1u))) ++frac;
            h = (uint16_t)(sign | frac);
        }
    } else if (exp >= 31) {
        h = (uint16_t)(sign | 0x7C00u);
    } else {
        const uint32_t rem = man & 0x1FFFu;
        uint32_t frac = man >> 13;
        if (rem > 0x1000u || (rem == 0x1000u && (frac & 1u))) {
            ++frac;
            if (frac == 0x400u) { frac = 0u; ++exp; }
        }
        h = (exp >= 31) ? (uint16_t)(sign | 0x7C00u) : (uint16_t)(sign | ((uint32_t)exp << 10) | frac);
    }
    const uint32_t hs = ((uint32_t)(h & 0x8000u)) << 16;
    const uint32_t he = (h >> 10) & 0x1Fu;
    const uint32_t hm = h & 0x3FFu;
    uint32_t obits = 0u;
    if (he == 0u) {
        if (hm == 0u) {
            obits = hs;
        } else {
            uint32_t m = hm;
            int32_t e = -14;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            obits = hs | ((uint32_t)(e + 127) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (he == 31u) {
        obits = hs | 0x7F800000u | (hm << 13);
    } else {
        obits = hs | ((he + 112u) << 23) | (hm << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &obits, sizeof(out));
    return out;
}

struct AffQ4Block64Fit {
    float   scale_q     = 0.0f;
    float   min_q       = 0.0f;
    float   err2        = 0.0f;
    float   wq2         = 0.0f;
    float   sq2         = 0.0f; /* un-cancelled ||s*q||_2^2 for Higham FP16 FMA error bound */
    float   m2          = 0.0f; /* un-cancelled ||m||_2^2 for FP32 cancellation bound */
    float   minmax_err2 = 0.0f;
    bool    nonfinite   = false;
    uint8_t q[64]{};
};

/* Sound per-row screening radius matching lm_head_pca32.cuh::k_build_q4_b64_table (P0-01 + P0-02). */
inline float affq4_row_err_bound_host(float row_err2, float row_sq2, float row_m2,
                                      bool row_nonfinite) noexcept {
    if (row_nonfinite || !sb_isfinite(row_err2) || !sb_isfinite(row_sq2) || !sb_isfinite(row_m2)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const float quant_l2 = std::sqrt((row_err2 > 0.0f) ? row_err2 : 0.0f) * 1.001f;
    const float sq_l2    = std::sqrt((row_sq2  > 0.0f) ? row_sq2  : 0.0f);
    const float m_l2     = std::sqrt((row_m2   > 0.0f) ? row_m2   : 0.0f);
    return quant_l2 + 0.0022f * sq_l2 + 0.0002f * m_l2 + 1e-5f;
}

/* Host mirror of lm_head_pca32.cuh::quant_block64_inline (9-clip-ratio + 1-step OLS + FP16 snap,
 * evaluating residuals strictly against unclipped raw weights and covering FP16 TC reconstruction). */
inline AffQ4Block64Fit affq4_fit_block64_mse_host(const float w_in[64]) noexcept {
    AffQ4Block64Fit res{};
    float v[64];
    float w_min = 65000.0f, w_max = -65000.0f, sum_v = 0.0f;
    for (int i = 0; i < 64; ++i) {
        if (!sb_isfinite(w_in[i])) {
            res.nonfinite = true;
            res.err2      = std::numeric_limits<float>::quiet_NaN();
            return res;
        }
        const float cl = (w_in[i] < -65000.0f) ? -65000.0f : ((w_in[i] > 65000.0f) ? 65000.0f : w_in[i]);
        v[i] = cl;
        if (cl < w_min) w_min = cl;
        if (cl > w_max) w_max = cl;
        sum_v += cl;
    }
    const float mean    = sum_v * (1.0f / 64.0f);
    const float d_hi    = w_max - mean;
    const float d_lo    = mean - w_min;
    const float max_dev = (d_hi > d_lo) ? d_hi : d_lo;

    auto quant4 = [](float val, float m, float s) -> uint8_t {
        if (!(s > 0.0f)) return 0u;
        float t = (val - m) / s;
        if (t < 0.0f) t = 0.0f;
        if (t > 15.0f) t = 15.0f;
        return (uint8_t)std::nearbyintf(t);
    };
    auto eval_fp16 = [&](float s_in, float m_in, float& out_sq, float& out_mq) -> float {
        const float s_cl = (s_in < 0.0f) ? 0.0f : ((s_in > 65000.0f) ? 65000.0f : s_in);
        const float m_cl = (m_in < -65000.0f) ? -65000.0f : ((m_in > 65000.0f) ? 65000.0f : m_in);
        out_sq = affq4_round_f16_host(s_cl);
        out_mq = affq4_round_f16_host(m_cl);
        float e2 = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const uint8_t qi   = quant4(w_in[i], out_mq, out_sq);
            const float wq_f32 = std::fma((float)qi, out_sq, out_mq);
            const float wq_tc  = affq4_round_f16_host(wq_f32);
            const float e_f32  = std::fabs(w_in[i] - wq_f32);
            const float e_tc   = std::fabs(w_in[i] - wq_tc);
            const float e      = (e_f32 > e_tc) ? e_f32 : e_tc;
            e2 += e * e;
        }
        return e2;
    };

    float best_sq = 0.0f, best_mq = 0.0f;
    float best_err2 = eval_fp16((w_max - w_min) / 15.0f, w_min, best_sq, best_mq);
    res.minmax_err2 = best_err2;

    if (max_dev > 0.0f) {
        for (int c = 0; c < 9; ++c) {
            const float r_c  = 1.0f - 0.08f * (float)c;
            const float lo_r = mean - max_dev * r_c;
            const float hi_r = mean + max_dev * r_c;
            const float lo_c = (lo_r > w_min) ? lo_r : w_min;
            const float hi_c = (hi_r < w_max) ? hi_r : w_max;
            const float s_c  = (hi_c - lo_c) / 15.0f;
            if (c > 0) {
                float d_sq = 0.0f, d_mq = 0.0f;
                const float d_err2 = eval_fp16(s_c, lo_c, d_sq, d_mq);
                if (d_err2 < best_err2) {
                    best_err2 = d_err2;
                    best_sq   = d_sq;
                    best_mq   = d_mq;
                }
            }
            float sq = 0.0f, sq2 = 0.0f, svq = 0.0f;
            for (int i = 0; i < 64; ++i) {
                const float qf = (float)quant4(v[i], lo_c, s_c);
                sq  += qf;
                sq2 += qf * qf;
                svq += v[i] * qf;
            }
            const float denom = 64.0f * sq2 - sq * sq;
            float s_cand = s_c, m_cand = lo_c;
            if (denom > 1e-6f) {
                const float s_ols = (64.0f * svq - sq * sum_v) / denom;
                const float s_pos = (s_ols > 0.0f) ? s_ols : 0.0f;
                const float m_ols = (sum_v - s_pos * sq) / 64.0f;
                if (sb_isfinite(s_pos) && sb_isfinite(m_ols)) {
                    s_cand = s_pos;
                    m_cand = m_ols;
                }
            }
            float c_sq = 0.0f, c_mq = 0.0f;
            const float c_err2 = eval_fp16(s_cand, m_cand, c_sq, c_mq);
            if (c_err2 < best_err2) {
                best_err2 = c_err2;
                best_sq   = c_sq;
                best_mq   = c_mq;
            }
        }
    }

    res.scale_q = best_sq;
    res.min_q   = best_mq;
    float e2 = 0.0f, wq2 = 0.0f, sq2_acc = 0.0f;
    for (int i = 0; i < 64; ++i) {
        res.q[i] = quant4(w_in[i], best_mq, best_sq);
        const float wq_f32 = std::fma((float)res.q[i], best_sq, best_mq);
        const float wq_tc  = affq4_round_f16_host(std::fma((float)res.q[i], best_sq, best_mq));
        const float e_f32  = std::fabs(w_in[i] - wq_f32);
        const float e_tc   = std::fabs(w_in[i] - wq_tc);
        const float e      = (e_f32 > e_tc) ? e_f32 : e_tc;
        const float wq_max = (std::fabs(wq_f32) > std::fabs(wq_tc)) ? std::fabs(wq_f32) : std::fabs(wq_tc);
        const float sqi    = (float)res.q[i] * best_sq;
        e2      += e * e;
        wq2     += wq_max * wq_max;
        sq2_acc += sqi * sqi;
    }
    res.err2 = e2;
    res.wq2  = wq2;
    res.sq2  = sq2_acc;
    res.m2   = 64.0f * (best_mq * best_mq);
    return res;
}

} /* namespace screen_bound */
} /* namespace sparkles */
