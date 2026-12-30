// The proposal and exact verifier share the same packed table. Compare every
// raw score before top-k, including unwritten row tails and nonunit scales.
#include "m5_df_q2.cuh"
#include "m5_df_kernels.cuh"
#include <algorithm>
#include <numeric>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr unsigned H = 3072, V = 262144;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "Q2 test failed: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class T> struct Buffer {
    T* p{};
    explicit Buffer(size_t count) { check(cudaMalloc(&p, sizeof(T) * count)); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
};

__global__ void fill(uint32_t* p, bool fp16) {
    const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    const unsigned v = ((i + 137u) * 14143211u) ^ ((i * 324331u) >> 5);
    // Finite positive and negative half values, with nonzero affine minima.
    p[i] = fp16 ? (v & 0x03ff03ffu) | 0xb8003400u : v;
}
}

int main(int argc, char** argv) {
    namespace q2 = sparkles::sm121::lm_head_q2::detail;
    const bool bench = argc == 2 && !std::strcmp(argv[1], "--bench");
    Buffer<uint32_t> codes(H * V / 16), maxima(8);
    Buffer<__half2> meta(H * V / 32);
    Buffer<__half> x(8 * H);
    Buffer<float> scales(8), reference(8 * V), actual(8 * V);
    fill<<<H * V / 16 / 256, 256>>>(codes.p, false);
    fill<<<H * V / 32 / 256, 256>>>(reinterpret_cast<uint32_t*>(meta.p), true);
    fill<<<4 * H / 256, 256>>>(reinterpret_cast<uint32_t*>(x.p), true);
    const float s[8] = {1.f, .0625f, .77f, 1.336f, .3f, 1.f, 2.f, 1.2f};
    check(cudaMemcpy(scales.p, s, sizeof(s), cudaMemcpyHostToDevice));
    std::vector<float> a(8 * V), b(8 * V);
    constexpr unsigned top = m5_df::Top, blocks = 96;
    constexpr unsigned capacity = 7 * (blocks + 1) * top;
    Buffer<float> winners(capacity + 1);
    Buffer<int32_t> tokens(capacity + 1);
    std::vector<float> scores(capacity + 1);
    std::vector<int32_t> ids(capacity + 1), order(V);
    cudaEvent_t begin{}, end{};
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    for (unsigned rows : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}) {
        check(cudaMemset(maxima.p, 0, 8 * sizeof(unsigned)));
        check(cudaMemset(reference.p, 0xde, a.size() * sizeof(float)));
        check(cudaMemset(actual.p, 0xde, b.size() * sizeof(float)));
        auto run = [&](bool cached) {
            if (cached) m5_df::launch_draft_screen(codes.p, meta.p, x.p, scales.p, actual.p, rows, V, nullptr);
            else q2::k_q2_screen_tc<1><<<288, 128>>>(codes.p, meta.p, x.p, scales.p, reference.p,
                                                       maxima.p, rows, V, H, 1.f);
        };
        run(false);
        run(true);
        check(cudaMemcpy(a.data(), reference.p, a.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), actual.p, b.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float))) {
            std::fprintf(stderr, "draft screen differs at width %u\n", rows);
            return 1;
        }
        if (rows <= 7) {
            // Rank the independent target scores on the CPU. This tests
            // the actual fused selector (including 2-bank SMEM for rows<=6)
            // without relying on another GPU sort.
            const size_t limit = rows * (blocks + 1) * top;
            check(cudaMemset(winners.p, 0x5a, (limit + 1) * sizeof(float)));
            check(cudaMemset(tokens.p, 0x5a, (limit + 1) * sizeof(int32_t)));
            if (!m5_df::detail::launch_fused_q2_top32(codes.p, meta.p, x.p, scales.p, rows, V,
                                                       winners.p, tokens.p, nullptr, blocks)) return 1;
            check(cudaMemcpy(scores.data(), winners.p, (limit + 1) * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(ids.data(), tokens.p, (limit + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost));
            if (ids[limit] != 0x5a5a5a5a || std::memcmp(&scores[limit], &ids[limit], 4)) {
                std::fprintf(stderr, "Q2 screening exceeded the list arena at width %u\n", rows);
                return 1;
            }
            for (unsigned r = 0; r < rows; ++r) {
                std::iota(order.begin(), order.end(), 0);
                const float* ref = a.data() + r * V;
                std::partial_sort(order.begin(), order.begin() + top, order.end(), [ref](int i, int j) {
                    return ref[i] == ref[j] ? i < j : ref[i] > ref[j];
                });
                for (unsigned rank = 0; rank < top; ++rank) {
                    const unsigned i = r * top + rank;
                    const float expected = ref[order[rank]] == 0.f ? 0.f : ref[order[rank]];
                    if (ids[i] != order[rank] || std::memcmp(&scores[i], &expected, sizeof(float))) {
                        std::fprintf(stderr, "Q2 rank mismatch width=%u row=%u rank=%u got=%d expected=%d\n",
                                     rows, r, rank, ids[i], order[rank]);
                        return 1;
                    }
                }
            }
        }
        if (bench && (rows == 4 || rows == 6 || rows == 7)) {
            for (bool cached : {false, true, true, false}) {
                check(cudaEventRecord(begin));
                for (int rep = 0; rep < 25; ++rep) run(cached);
                check(cudaEventRecord(end));
                check(cudaEventSynchronize(end));
                float ms{};
                check(cudaEventElapsedTime(&ms, begin, end));
                std::printf("[BENCH] Q2 rows=%u cached=%d %.3f us\n", rows, cached, ms * 40.f);
            }
        }
    }
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
    std::puts("[PASS] 262144-row draft Q2 scores, widths 1 through 8 and untouched tails");
    std::puts("[PASS] Fused top-32 against CPU ranking for widths 1 through 7 (incl. 6-row 2-bank dmtp-seed), with guarded output");
    return 0;
}
