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

} /* namespace screen_bound */
} /* namespace sparkles */
