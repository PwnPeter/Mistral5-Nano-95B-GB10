// Standalone GPU parity test. Compile as CUDA (-x cu) and link the usual
// M5 engine object list excluding m5_engine.o and main.o. Including this TU
// here gives access to the private launcher without exporting a test API.
#include "m5_engine_internal.h"
namespace tree_gdp_test {
static void record_layer(M5Engine*, unsigned, unsigned, cudaStream_t);
}
#define SPARKLES_M5_TRACE_LAYER tree_gdp_test::record_layer
#include "m5_engine.cu"
#undef SPARKLES_M5_TRACE_LAYER

#include <cstdlib>

namespace tree_gdp_test {

static void check_cuda(cudaError_t status, int line) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "[FAIL] GDP tree line %d, %s\n", line, cudaGetErrorString(status));
    std::exit(1);
}
#define TREE_CUDA(call) check_cuda((call), __LINE__)

template <typename T>
struct Buffer {
    T* ptr{};
    size_t n;
    explicit Buffer(size_t count) : n(count) { TREE_CUDA(cudaMalloc(&ptr, n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(ptr); }
    void copy(const std::vector<T>& src, cudaStream_t st) {
        TREE_CUDA(cudaMemcpyAsync(ptr, src.data(), n * sizeof(T), cudaMemcpyHostToDevice, st));
    }
    void poison(int byte, cudaStream_t st) {
        TREE_CUDA(cudaMemsetAsync(ptr, byte, n * sizeof(T), st));
    }
    std::vector<T> read() const {
        std::vector<T> result(n);
        TREE_CUDA(cudaMemcpy(result.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }
};

template <typename T>
static void exact(const char* label, uint32_t step, const T* a, const T* b, size_t count) {
    if (!std::memcmp(a, b, count * sizeof(T))) return;
    size_t i = 0;
    while (i < count && !std::memcmp(a+i, b+i, sizeof(T))) ++i;
    std::fprintf(stderr, "[FAIL] GDP tree %s step %u first mismatch at %zu\n", label, step, i);
    std::exit(1);
}

using BF = __nv_bfloat16;

struct Snapshot {
    std::vector<BF> output, conv, conv_ckpt;
    std::vector<float> state, state_ckpt;
};

static int compare_branches() {
    M5ModelConfig c{};
    const uint32_t H = c.gdp_num_heads;
    const uint32_t V = c.gdp_value_dim();
    const uint32_t P = c.gdp_in_proj_dim();
    const uint32_t D = c.gdp_conv_dim();
    const uint32_t C = D * (c.gdp_conv_kernel - 1u);
    const uint32_t S = V * c.gdp_key_head_dim;
    if (H != 24 || c.gdp_head_dim != 64 || c.gdp_key_head_dim != 128 ||
        c.gdp_num_householder != 3 || c.gdp_conv_kernel != 4) return 1;

    // Use layer 1 of two layers to exercise both layer and step strides.
    constexpr uint32_t layers = 2, layer = 1, base = 3, steps = 7;
    Buffer<BF> proj(8 * P), main_proj(5 * P), conv_w(4 * D), norm(V), out(8 * V);
    Buffer<float> a(H), dt(H), state(2 * S), state_ckpt(layers * steps * S);
    Buffer<BF> conv(2 * C), conv_ckpt(layers * steps * C);
    Buffer<uint32_t> slot_id(1);
    M5MtpGdpCkptDesc ckpt{};
    ckpt.max_batch = 1;
    ckpt.base_steps = base;
    ckpt.max_steps = steps;
    ckpt.num_layers = layers;
    ckpt.ssm_elems = S;
    ckpt.conv_elems = C;
    ckpt.d_ssm_ckpts = state_ckpt.ptr;
    ckpt.d_conv_ckpts = conv_ckpt.ptr;
    ckpt.d_deep_ssm_ckpts = state_ckpt.ptr + layers * base * S;
    ckpt.d_deep_conv_ckpts = conv_ckpt.ptr + layers * base * C;

    uint32_t seed = 0x45478e8du;
    auto random = [&] {
        seed = 1664525u * seed + 1013904223u;
        return (int(seed >> 16) - 32768) / 32768.f;
    };
    auto random_bf = [&](size_t n) {
        std::vector<BF> r(n);
        for (auto& v : r) v = __float2bfloat16_rn(random());
        return r;
    };
    auto x = random_bf(8 * P);
    std::vector<BF> main(x.begin(), x.begin() + P);
    main.insert(main.end(), x.begin() + 4 * P, x.end());
    auto cw = random_bf(4 * D), nw = random_bf(V), initial_c = random_bf(2 * C);
    std::vector<float> alog(H), bias(H), initial_s(2 * S);
    for (auto& v : alog) v = random();
    for (auto& v : bias) v = random();
    for (auto& v : initial_s) v = random() / 8.f;

    cudaStream_t st;
    TREE_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    proj.copy(x, st);
    main_proj.copy(main, st);
    conv_w.copy(cw, st);
    norm.copy(nw, st);
    a.copy(alog, st);
    dt.copy(bias, st);
    TREE_CUDA(cudaStreamSynchronize(st));

    auto launch = [&](BF* rows, uint32_t k, bool tree) {
        launch_gdp_verify_batch(rows, conv_w.ptr, a.ptr, dt.ptr, norm.ptr,
            conv.ptr, state.ptr, slot_id.ptr, out.ptr, 1, k, layer, c, ckpt, st, tree);
        TREE_CUDA(cudaGetLastError());
    };
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    TREE_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    launch(proj.ptr, 8, true);
    TREE_CUDA(cudaStreamEndCapture(st, &graph));
    TREE_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    TREE_CUDA(cudaGraphDestroy(graph));

    for (uint32_t slot : {1u, 0u, 1u}) {
        TREE_CUDA(cudaMemcpyAsync(slot_id.ptr, &slot, sizeof(slot), cudaMemcpyHostToDevice, st));
        auto run = [&](uint32_t k) {
            state.copy(initial_s, st);
            conv.copy(initial_c, st);
            // Vary the sentinels to detect stale or unwritten values.
            out.poison(0xa0 + k, st);
            state_ckpt.poison(0xb0 + k, st);
            conv_ckpt.poison(0xc0 + k, st);
            if (k == 8) TREE_CUDA(cudaGraphLaunch(exec, st));
            else launch(k == 4 ? proj.ptr : main_proj.ptr, k, false);
            TREE_CUDA(cudaStreamSynchronize(st));
            return Snapshot{out.read(), conv.read(), conv_ckpt.read(), state.read(), state_ckpt.read()};
        };
        auto alt = run(4), primary = run(5), tree = run(8);
        // Replay each input separately. Checking the raw FP32 state catches
        // small differences well before a later layer changes the winning ID.
        state.copy(initial_s, st);
        conv.copy(initial_c, st);
        for (uint32_t t = 0; t < 4; ++t) {
            launch_gdp_decode_batch(proj.ptr + t * P, conv_w.ptr, a.ptr, dt.ptr, norm.ptr,
                conv.ptr, state.ptr, slot_id.ptr, out.ptr, 1, 1, H, c.gdp_key_head_dim, c.gdp_head_dim,
                c.gdp_conv_kernel, c.gdp_num_householder, c.gdp_norm_eps, c.gdp_has_g_clamp,
                c.gdp_g_clamp_value, st);
            TREE_CUDA(cudaStreamSynchronize(st));
            const uint32_t src = t * layers + layer;
            exact("AR conv", t, conv.read().data() + slot * C,
                  t == 3 ? alt.conv.data() + slot * C : alt.conv_ckpt.data() + src * C, C);
            exact("AR SSM", t, state.read().data() + slot * S,
                  t == 3 ? alt.state.data() + slot * S : alt.state_ckpt.data() + src * S, S);
            exact("AR output", t, out.read().data(), alt.output.data() + t * V, V);
        }
        exact("shared root", 0, alt.output.data(), primary.output.data(), V);
        for (uint32_t t = 0; t < 8; ++t) {
            const auto& ref = t < 4 ? alt : primary;
            const uint32_t r = t < 4 ? t : t - 3;
            exact("output", t, tree.output.data() + t * V, ref.output.data() + r * V, V);
            if (t == 7) continue;
            const uint32_t dst = t * layers + layer;
            const uint32_t src = r * layers + layer;
            // Alternate row 3 is the final state of the linear K=4 call.
            exact("conv checkpoint", t, tree.conv_ckpt.data() + dst * C,
                  t == 3 ? alt.conv.data() + slot * C : ref.conv_ckpt.data() + src * C, C);
            exact("SSM checkpoint", t, tree.state_ckpt.data() + dst * S,
                  t == 3 ? alt.state.data() + slot * S : ref.state_ckpt.data() + src * S, S);
        }
        exact("final conv", 7, tree.conv.data(), primary.conv.data(), 2 * C);
        exact("final SSM", 7, tree.state.data(), primary.state.data(), 2 * S);
        const uint32_t other = 1u - slot;
        exact("other conv slot", 7, tree.conv.data() + other * C, initial_c.data() + other * C, C);
        exact("other SSM slot", 7, tree.state.data() + other * S, initial_s.data() + other * S, S);
    }
    TREE_CUDA(cudaGraphExecDestroy(exec));
    TREE_CUDA(cudaStreamDestroy(st));
    std::puts("[PASS] GDP reg32 tree, 24 heads, 8 rows, 7 checkpoints, final states and dynamic slots");
    return 0;
}


// A fixed eight-row pitch lets one eager AR call fill exactly one column
// of the reference. The production engine contains no trace storage or copies.
static uint8_t* trace;
static size_t row_bytes;
static unsigned first_row;
static void record_layer(M5Engine* e, unsigned layer, unsigned rows, cudaStream_t stream) {
    if (!trace) return;
    if (first_row + rows > 8u) std::abort();
    TREE_CUDA(cudaMemcpyAsync(trace + (layer*8u + first_row)*row_bytes, e->d_streams,
                             rows*row_bytes, cudaMemcpyDeviceToDevice, stream));
}

static int compare_layers(const char* model, bool native, const char* draft) {
    M5RuntimeOptions opts{};
    opts.max_ctx = native ? 4096 : 128;
    opts.prefill_chunk = opts.max_ctx;
    opts.use_cuda_graph = false;
    opts.paged_kv = false;
    opts.use_suffix = false;
    opts.kv_fp8 = 1;
    opts.mtp_depth = 7;
    opts.dense_mode = native ? M5_DENSE_FP8 : M5_DENSE_BF16;
    if (draft) opts.dflash2_dir = draft;
    std::unique_ptr<M5Engine, decltype(&m5_engine_free)> owner(
        m5_engine_create(model, &opts, nullptr), m5_engine_free);
    auto* e = owner.get();
    if (!e || !m5_engine_has_mtp(e) || !m5_engine_has_vision(e) || m5_engine_vision_is_fp8(e) ||
        !m5_engine_has_lm_head_q2(e) || (draft && !m5_engine_has_dflash2(e))) return 1;
    const auto& c = e->cfg;
    if (native && (c.variant != M5_VARIANT_NANO || c.hidden_size != M5NanoSpec::H ||
                   m5_engine_expert_format(e) != M5_WEIGHT_MXFP4)) return 1;
    row_bytes = c.wide_streams*c.hidden_size*(c.residual_in_fp32 ? sizeof(float) : sizeof(BF));
    const unsigned layers = c.num_hidden_layers;
    Buffer<uint8_t> expected(8*layers*row_bytes), actual(expected.n);
    M5SamplingParams greedy{};
    greedy.temperature = 0.f;
    const uint32_t slot = 0;
    const int32_t tokens[8] = {101,991,375,418,282,293,247,985};
    const std::vector<unsigned> positions = native ? std::vector<unsigned>{23,42,2046,3004} :
                                                     std::vector<unsigned>{9,15,42};
    for (unsigned pos : positions) {
        std::vector<int32_t> prefix(pos);
        for (unsigned i = 0; i < pos; ++i) prefix[i] = 100 + (i*37 + pos)%800;
        auto reset = [&] {
            trace = nullptr;
            int32_t next;
            m5_engine_reset_session(e, slot);
            return m5_engine_prefill_chunk(e, slot, prefix.data(), pos, true, &greedy, &next, true);
        };
        for (bool tree : {false,true}) {
            int32_t ids[8]{}, got[8]{};
            expected.poison(0xa5, e->stream);
            auto decode = [&](unsigned r) {
                trace = expected.ptr;
                first_row = r;
                return m5_engine_decode_slots(e, 1, &slot, tokens+r, &greedy, ids+r);
            };
            if (!reset()) return 1;
            for (unsigned r = 0; r < (tree ? 4u : 8u); ++r) if (!decode(r)) return 1;
            if (tree) {
                if (!reset() || !decode(0)) return 1;
                for (unsigned r = 4; r < 8; ++r) if (!decode(r)) return 1;
            }
            TREE_CUDA(cudaStreamSynchronize(e->stream));
            const auto ref = expected.read();
            auto verify = [&](unsigned width, M5VerifyLayout layout) {
                if (!reset()) return false;
                trace = actual.ptr;
                first_row = 0;
                actual.poison(0x5a, e->stream);
                if (!m5_engine_forward_verify_batch_q2(e, 1, &slot, tokens, width, got, nullptr, nullptr, layout))
                    return false;
                const auto y = actual.read();
                for (unsigned l = 0; l < layers; ++l) {
                    for (unsigned r = 0; r < width; ++r) {
                        const size_t at = (8*l+r)*row_bytes;
                        if (std::memcmp(ref.data()+at, y.data()+at, row_bytes)) {
                            std::fprintf(stderr, "[FAIL] first residual difference pos=%u width=%u tree=%d layer=%u row=%u\n",
                                         pos, width, int(tree), l, r);
                            return false;
                        }
                    }
                }
                return !std::memcmp(ids, got, width*sizeof(int32_t));
            };
            if (!tree) {
                for (unsigned w : {2,3,4,5,6,7,8})
                    if (!verify(w, M5VerifyLayout::Standard)) return 1;
            }
            if (!verify(8, tree ? M5VerifyLayout::Tree8 : M5VerifyLayout::Linear8)) return 1;
        }
    }
    trace = nullptr;
    std::printf("[PASS] AR vs linear and both tree branches, %u layers, %zu prefixes, all residual bytes and IDs\n",
                layers, positions.size());
    return 0;
}
#undef TREE_CUDA
} // namespace tree_gdp_test

int main(int argc, char** argv) {
    if (argc == 1) return tree_gdp_test::compare_branches();
    if (argc == 3 && !std::strcmp(argv[1], "--fixture-layers"))
        return tree_gdp_test::compare_layers(argv[2], false, nullptr);
    if ((argc == 3 || argc == 4) && !std::strcmp(argv[1], "--native-layers"))
        return tree_gdp_test::compare_layers(argv[2], true, argc == 4 ? argv[3] : nullptr);
    return 2;
}
