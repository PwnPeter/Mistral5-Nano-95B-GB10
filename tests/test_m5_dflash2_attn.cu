// Wave 2: GPU unit test for the DFlash-2 GQA split-K draft attention (m5_dflash2_kernels.cuh).
// Compares attention_split + attention_combine against a double-precision CPU reference of the
// Wave 1 semantics (per row: context keys [attn_first(row), pos) from the per-slot ring/linear
// cache plus all 16 non-causal noise keys, softmax(q.k / sqrt(128)) . v), across sliding and
// full layers, ring wrap-around, begin > 0, multi-slot batches and forced split counts
// (including empty splits). Drafter-only kernel: it never touches target logits.
#include "m5_dflash2_kernels.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace m5_df;
using namespace m5_df::kern;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

static float bf2f(bf v) { return __bfloat162float(v); }

int main() {
    const unsigned max_ctx = 9000, B = 2;
    const size_t stride = size_t(L - 1) * Window + max_ctx;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    std::vector<bf> cache(stride * B * Pair), noise(size_t(B) * Block * QKV);
    for (auto& v : cache) v = __float2bfloat16(U(rng));
    for (auto& v : noise) v = __float2bfloat16(U(rng) * 2.f);
    bf *d_cache, *d_noise, *d_out;
    float *d_part, *d_stat;
    const size_t parts = size_t(B) * KV * AttnMaxSplit * QB;
    CK(cudaMalloc(&d_cache, cache.size() * sizeof(bf)));
    CK(cudaMalloc(&d_noise, noise.size() * sizeof(bf)));
    CK(cudaMalloc(&d_out, size_t(B) * Block * H * sizeof(bf)));
    CK(cudaMalloc(&d_part, parts * D * sizeof(float)));
    CK(cudaMalloc(&d_stat, parts * 2 * sizeof(float)));
    CK(cudaMemcpy(d_cache, cache.data(), cache.size() * sizeof(bf), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_noise, noise.data(), noise.size() * sizeof(bf), cudaMemcpyHostToDevice));

    struct Case { unsigned layer, pos0, begin0, pos1, begin1, force_splits; };
    const Case cases[] = {
        {0, 0, 0, 0, 0, 0},          {0, 5, 0, 37, 0, 0},       {4, 5, 0, 37, 0, 0},
        {0, 4095, 0, 4096, 0, 0},    {1, 4100, 0, 6000, 100, 0}, {3, 8999 - 16, 0, 5000, 4990, 0},
        {4, 8000, 0, 300, 0, 0},     {4, 8000, 2000, 1, 0, 0},  {2, 7000, 0, 7000, 6990, 1},
        {4, 3000, 0, 20, 0, AttnMaxSplit}, {0, 4500, 0, 17, 0, 7}, {4, 0, 0, 8983, 0, 3},
    };
    std::vector<bf> out(size_t(B) * Block * H);
    unsigned fails = 0, checked = 0;
    double worst = 0.0;
    for (const Case& c : cases) {
        Batch batch{};
        batch.stride = stride;
        const unsigned pos[2] = {c.pos0, c.pos1}, begin[2] = {c.begin0, c.begin1};
        const bool sliding = c.layer + 1 < L;
        unsigned keys = 0;
        for (unsigned b = 0; b < B; ++b) {
            batch.slot[b] = B - 1 - b; // slots independent of batch order
            batch.pos[b] = pos[b];
            batch.begin[b] = begin[b];
            const unsigned k = pos[b] - attn_first(sliding, begin[b], pos[b]) + Block;
            keys = k > keys ? k : keys;
        }
        const unsigned splits = c.force_splits ? c.force_splits : attn_splits(keys);
        attention_split<<<dim3(KV, splits, B), 256>>>(d_cache, d_noise, d_part, d_stat, batch, c.layer, splits);
        attention_combine<<<dim3(Q, Block, B), D>>>(d_part, d_stat, d_out, splits);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(out.data(), d_out, out.size() * sizeof(bf), cudaMemcpyDeviceToHost));
        double case_worst = 0.0;
        for (unsigned b = 0; b < B; ++b) {
            const bf* base = cache.data() + (stride * batch.slot[b] + size_t(c.layer) * Window) * Pair;
            for (unsigned r = 0; r < Block; ++r) {
                const unsigned p = pos[b] + r, first = attn_first(sliding, begin[b], p);
                for (unsigned h = 0; h < Q; ++h) {
                    const unsigned g = h / Group;
                    const bf* qrow = noise.data() + (size_t(b) * Block + r) * QKV + h * D;
                    std::vector<double> sc;
                    std::vector<const bf*> rows;
                    for (unsigned j = first; j < pos[b] + Block; ++j) {
                        const bf* k = j < pos[b] ? base + size_t(sliding ? j % Window : j) * Pair + g * D
                                                 : noise.data() + (size_t(b) * Block + (j - pos[b])) * QKV + H + g * D;
                        double dot = 0;
                        for (unsigned d = 0; d < D; ++d) dot += double(bf2f(qrow[d])) * bf2f(k[d]);
                        sc.push_back(dot / std::sqrt(double(D)));
                        rows.push_back(k);
                    }
                    double mx = -1e300, z = 0;
                    for (double v : sc) mx = v > mx ? v : mx;
                    for (double& v : sc) { v = std::exp(v - mx); z += v; }
                    // Stream each CPU reference row once while preserving
                    // the order of every double-precision dot product.
                    double accum[D]{};
                    for (size_t t = 0; t < sc.size(); ++t)
                        for (unsigned d = 0; d < D; ++d)
                            accum[d] += sc[t] * bf2f(rows[t][KVWidth + d]);
                    for (unsigned d = 0; d < D; ++d) {
                        const double ref = accum[d] / z;
                        const double got = bf2f(out[(size_t(b) * Block + r) * H + h * D + d]);
                        const double err = std::fabs(got - ref);
                        const double tol = 4e-3 + 8e-3 * std::fabs(ref);
                        case_worst = err > case_worst ? err : case_worst;
                        ++checked;
                        if (!(err <= tol)) {
                            if (fails < 10)
                                std::printf("  FAIL layer=%u b=%u r=%u h=%u d=%u got=%.6f ref=%.6f\n",
                                            c.layer, b, r, h, d, got, ref);
                            ++fails;
                        }
                    }
                }
            }
        }
        worst = case_worst > worst ? case_worst : worst;
        std::printf("[dflash2-attn] layer=%u pos=(%u,%u) begin=(%u,%u) splits=%u max_abs_err=%.3e\n",
                    c.layer, pos[0], pos[1], begin[0], begin[1], splits, case_worst);
    }
    // Host planning helpers.
    const bool plan_ok = attn_first(true, 0, 4095) == 0 && attn_first(true, 0, 4096) == 1 &&
                         attn_first(true, 10, 4096) == 10 && attn_first(false, 7, 100000) == 7 &&
                         attn_splits(1) == 1 && attn_splits(256) == 1 && attn_splits(257) == 2 &&
                         attn_splits(100016) == AttnMaxSplit;
    if (!plan_ok) { std::printf("  FAIL attention planning helpers\n"); ++fails; }
    std::printf("[dflash2-attn] %u values checked, worst abs err %.3e, %u failures\n", checked, worst, fails);
    if (fails) { std::printf("DFLASH2 ATTENTION TEST FAILED\n"); return 1; }
    std::printf("DFLASH2 ATTENTION TEST PASSED\n");
    return 0;
}
