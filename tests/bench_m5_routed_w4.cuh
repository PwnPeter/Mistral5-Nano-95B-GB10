// Standalone CUDA-event A/B for the native MoE launcher. Compile with -x cu,
// link the seed kernels_moe.o and the normal kernels_core.o, kernels_prefill.o.
// The renamed candidate gets a separate translation unit and device scratch.
#include "m5_kernels.h"
#define launch_m5_routed_experts candidate_routed_experts
#define launch_m5_moe_router candidate_moe_router
#define launch_m5_transpose_mxfp4_down_to_col candidate_transpose_down
#include "kernels_moe.cu"
#undef launch_m5_routed_experts
#undef launch_m5_moe_router
#undef launch_m5_transpose_mxfp4_down_to_col

#include <cstdio>
#include <vector>

#define GPU(expr) do { cudaError_t ec = (expr); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(ec)); return 1; } } while (0)

namespace {
constexpr unsigned D = 768, I = 4096, K = 10, T = 24, E = 256;
constexpr unsigned WeightBytes = E * D * I / 2;

__global__ void init_experts(uint8_t* w1, uint8_t* w2) {
    for (unsigned j = blockIdx.x * blockDim.x + threadIdx.x; j < WeightBytes; j += gridDim.x * blockDim.x) {
        unsigned u = (j ^ (j >> 16)) * 0x7feb352du;
        u = (u ^ (u >> 15)) * 0x846ca68bu;
        u ^= u >> 16;
        // A small sign bias with positive X produces sparse ReLU² activations.
        w1[j] = uint8_t((u & 0x77) | (((u >> 8) & 255) < 135 ? 8 : 0) |
                        (((u >> 16) & 255) < 135 ? 128 : 0));
        w2[j] = uint8_t(u >> 24);
    }
}
} // namespace

int main() {
    using namespace sparkles::m5;
    cudaStream_t st;
    cudaEvent_t start, stop;
    GPU(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    GPU(cudaEventCreate(&start));
    GPU(cudaEventCreate(&stop));
    uint8_t *w1, *w2, *scales;
    __nv_bfloat16 *in, *out, *mid;
    int32_t* ids;
    float *rw, *acc;
    GPU(cudaMalloc(&w1, WeightBytes));
    GPU(cudaMalloc(&w2, WeightBytes));
    GPU(cudaMalloc(&scales, WeightBytes / 16));
    GPU(cudaMalloc(&in, 2 * T * D));
    GPU(cudaMalloc(&out, 2 * T * D));
    GPU(cudaMalloc(&mid, 2 * T * K * I));
    GPU(cudaMalloc(&ids, sizeof(int32_t) * 2 * T * K));
    GPU(cudaMalloc(&rw, sizeof(float) * T * K));
    GPU(cudaMalloc(&acc, sizeof(float) * T * D));
    init_experts<<<2048, 256, 0, st>>>(w1, w2);
    GPU(cudaGetLastError());
    GPU(cudaMemsetAsync(scales, 121, WeightBytes / 16, st));
    std::vector<__nv_bfloat16> x(T * D);
    std::vector<int32_t> routes(2 * T * K);
    std::vector<float> weights(T * K);
    for (unsigned j = 0; j < T * D; ++j) x[j] = __float2bfloat16_rn(.25f + ((j * 65537u + 119u) % 133) / 96.f);
    for (unsigned t = 0; t < T; ++t) {
        for (unsigned r = 0; r < K; ++r) {
            unsigned idx = t * K + r;
            // Each token shares one hot expert and two more with its neighbor.
            routes[idx] = r == 0 ? 0 : r < 3 ? (t / 2) * 2 + r : 32 + t * 7 + r - 3;
            routes[T*K + idx] = routes[idx] + 128;
            weights[idx] = .25f + r / 64.f;
        }
    }
    GPU(cudaMemcpyAsync(in, x.data(), 2*T*D, cudaMemcpyHostToDevice, st));
    GPU(cudaMemcpyAsync(ids, routes.data(), 2*T*K*sizeof(int32_t), cudaMemcpyHostToDevice, st));
    GPU(cudaMemcpyAsync(rw, weights.data(), T*K*sizeof(float), cudaMemcpyHostToDevice, st));
    GPU(cudaStreamSynchronize(st));

    M5ExpertWeights ex{};
    ex.format = M5_WEIGHT_MXFP4;
    ex.down_col_major = true;
    ex.latent_dim = D; ex.inter_dim = I; ex.n_experts = E;
    ex.up_data = w1; ex.down_data = w2; ex.up_scale = ex.down_scale = scales;
    for (unsigned t : {2u, 3u, 4u, 8u, 12u, 16u, 24u}) {
        // For T<=4 alternate expert banks within each replay, keeping the
        // working set above 48 MiB even for the two-row case.
        unsigned banks = t <= 4 ? 2 : 1;
        cudaGraphExec_t exec[2]{};
        std::vector<uint16_t> ref(t*D), other(t*D), activations(t*K*I);
        for (unsigned arm = 0; arm < 2; ++arm) {
            auto launch = arm ? candidate_routed_experts : launch_m5_routed_experts;
            cudaGraph_t graph;
            GPU(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            for (unsigned b = 0; b < banks; ++b)
                launch(in, ex, ids + b*T*K, rw, out, mid, acc, t, K, 16.f, st);
            GPU(cudaStreamEndCapture(st, &graph));
            GPU(cudaGraphInstantiate(&exec[arm], graph, nullptr, nullptr, 0));
            GPU(cudaGraphDestroy(graph));
        }
        for (unsigned i = 0; i < 6; ++i) {
            GPU(cudaGraphLaunch(exec[i % 2], st));
            GPU(cudaStreamSynchronize(st));
            GPU(cudaMemcpy(i == 0 ? ref.data() : other.data(), out, 2*t*D, cudaMemcpyDeviceToHost));
            if (i && ref != other) {
                unsigned n = 0;
                for (unsigned j = 0; j < t*D; ++j) n += ref[j] != other[j];
                std::fprintf(stderr, "T=%u arm=%u BF16 mismatches=%u\n", t, i % 2, n);
                return 1;
            }
        }
        GPU(cudaMemcpy(activations.data(), mid, 2*t*K*I, cudaMemcpyDeviceToHost));
        unsigned live = 0;
        for (uint16_t v : activations) live += !!(v & 0x7fff);
        constexpr unsigned Replays = 4;
        std::vector<float> us[3];
        for (unsigned i = 0; i < 25; ++i) {
            for (unsigned j = 0; j < 3; ++j) {
                unsigned arm = (i+j) % 3;
                GPU(cudaEventRecord(start, st));
                for (unsigned r = 0; r < Replays; ++r) GPU(cudaGraphLaunch(exec[arm % 2], st));
                GPU(cudaEventRecord(stop, st));
                GPU(cudaEventSynchronize(stop));
                float ms;
                GPU(cudaEventElapsedTime(&ms, start, stop));
                if (i >= 4) us[arm].push_back(ms * 1000.f / (Replays * banks));
            }
        }
        for (auto& arm : us) std::sort(arm.begin(), arm.end());
        std::printf("T=%2u live=%5.2f%% BF16=exact, median us seed/candidate/seed %.2f %.2f %.2f\n",
                    t, 100.*live/activations.size(), us[0][10], us[1][10], us[2][10]);
        for (auto e : exec) GPU(cudaGraphExecDestroy(e));
    }
    GPU(cudaFree(w1)); GPU(cudaFree(w2)); GPU(cudaFree(scales)); GPU(cudaFree(in)); GPU(cudaFree(out));
    GPU(cudaFree(mid)); GPU(cudaFree(ids)); GPU(cudaFree(rw)); GPU(cudaFree(acc));
    GPU(cudaEventDestroy(start)); GPU(cudaEventDestroy(stop)); GPU(cudaStreamDestroy(st));
    return 0;
}
#undef GPU
