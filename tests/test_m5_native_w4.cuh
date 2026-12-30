#pragma once

// Included after test_m5_native_w3.cuh for its independent CPU pack reference.
// The default test uses generated matrices. --bench-native-mixer loads just the
// native projections of three representative layers and times their graphs.
// --check-native-mixer runs the same parity cases without the timing loops.
#include "m5_engine_internal.h"

namespace native_w4_test_helper {
using namespace sparkles::m5;
using bf = __nv_bfloat16;
constexpr unsigned H = M5NanoSpec::H, I = M5NanoSpec::DENSE_I, GDP = 18528u;

static bool load_gdp(M5Engine* e, const M5SafetensorsReader& reader, M5LinearWeight& w) {
    // Layer 7. Use the same gate, V, K, Q, beta, decay order and head to
    // Householder permutation as the Nano loader. Quantization is per row.
    auto* data = e->alloc_gpu<uint8_t>(GDP * H);
    auto* scales = e->alloc_gpu<uint8_t>(GDP * H / 32);
    if (!data || !scales) return false;
    unsigned offset = 0;
    auto append = [&](const char* name, unsigned rows, unsigned width) {
        M5LinearWeight part{};
        if (!e->load_linear(reader, std::string("layers.7.attention.") + name, rows, H, false, part, true) ||
            part.format != M5_WEIGHT_MXFP8 || offset + rows > GDP) return false;
        const unsigned block = width ? width : rows;
        for (unsigned i = 0; i < rows / block; ++i) {
            unsigned src = width ? (i % 24) * 3 + i / 24 : i;
            const size_t dst = size_t(offset + i * block) * H;
            if (cudaMemcpyAsync(data + dst, static_cast<const uint8_t*>(part.data) + src * block * H,
                                block * H, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess ||
                cudaMemcpyAsync(scales + dst / 32, part.scale + src * block * H / 32,
                                block * H / 32, cudaMemcpyDeviceToDevice, e->stream) != cudaSuccess) return false;
        }
        offset += rows;
        return true;
    };
    w.format = M5_WEIGHT_MXFP8;
    w.rows = GDP; w.cols = H; w.data = data; w.scale = scales;
    return append("wo_gate", 1536, 0) && append("wv", 4608, 64) && append("wk", 9216, 128) &&
           append("wq", 3072, 0) && append("w_beta", 72, 1) && append("w_decay", 24, 0) && offset == GDP;
}

// Compare two independent width-four calls against the eight-row verifier,
// both with the original grid and with adjacent consumers of each weight tile.
struct TreeDispatch {
    bool prior_tree, prior_layout;
    explicit TreeDispatch(int mode)
        : prior_tree(m5_tree_verify), prior_layout(m5_set_tree_pair_tiles(mode == 2)) {
        m5_tree_verify = mode != 0;
    }
    ~TreeDispatch() {
        m5_tree_verify = prior_tree;
        m5_set_tree_pair_tiles(prior_layout);
    }
};

static int check_tree_tiles(const M5LinearWeight& gdp, const M5LinearWeight& q,
                            const M5LinearWeight& k, const M5LinearWeight& v,
                            const M5LinearWeight& up, const M5LinearWeight& down,
                            const bf* x, const bf* idx_weights, bf* mid, bf* out,
                            cudaStream_t st, cudaEvent_t start, cudaEvent_t stop, bool bench) {
    M5LinearWeight wk{}, ww{};
    wk.rows = 128; wk.cols = H; wk.data = idx_weights;
    ww.rows = 4; ww.cols = H; ww.data = idx_weights + 128 * H;
    const char* names[] = {"GDP-in", "QKV", "MLP-f32", "head-f32", "indexer"};
    // Strides in 16-bit words. Use the Q projection as a 4096-row head.
    const unsigned strides[] = {GDP, 4608, 2 * H, 2 * 4096, 132};
    for (int kind = 0; kind < 5; ++kind) {
        const size_t words = 8u * strides[kind];
        auto body = [&](int mode, unsigned width = 0u) {
            TreeDispatch scope(mode);
            const unsigned step = width ? width : mode == 0 ? 4u : 8u;
            for (unsigned off = 0; off < 8; off += step) {
                const unsigned n = std::min(step, 8u - off);
                const auto* src = x + off * H;
                if (kind == 0) {
                    launch_linear_bf16(src, gdp, out + off * GDP, n, false, st);
                } else if (kind == 1) {
                    launch_linear_bf16(src, q, out + off * 4096, n, false, st);
                    launch_linear_bf16(src, k, out + 8 * 4096 + off * 256, n, false, st);
                    launch_linear_bf16(src, v, out + 8 * 4352 + off * 256, n, false, st);
                } else if (kind == 2) {
                    launch_linear_bf16_relu2(src, up, mid, n, 16.f, st);
                    if (!try_launch_linear_fp32_out(mid, down, reinterpret_cast<float*>(out) + off * H,
                                                    n, st)) return false;
                } else if (kind == 3) {
                    launch_lm_head_fp32(src, q, reinterpret_cast<float*>(out) + off * 4096, n, st);
                } else {
                    launch_idx_wk_w_bf16(src, wk, ww, out + off * 128, out + 8 * 128 + off * 4, n, st);
                }
            }
            return true;
        };
        cudaGraphExec_t exec[3]{};
        std::vector<uint16_t> ref;
        for (int mode = 0; mode < 3; ++mode) {
            CHECK(body(mode) && cudaStreamSynchronize(st) == cudaSuccess, "tree warmup");
            cudaGraph_t graph{};
            CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
                  body(mode) && cudaStreamEndCapture(st, &graph) == cudaSuccess &&
                  cudaGraphInstantiate(&exec[mode], graph, 0) == cudaSuccess, "tree graph capture");
            cudaGraphDestroy(graph);
            std::vector<uint16_t> got(words);
            CHECK(cudaMemsetAsync(out, 0xff, words * 2, st) == cudaSuccess &&
                  cudaGraphLaunch(exec[mode], st) == cudaSuccess &&
                  cudaMemcpyAsync(got.data(), out, words * 2, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                  cudaStreamSynchronize(st) == cudaSuccess, "tree graph replay");
            if (mode == 0) {
                const bool fp32 = kind == 2 || kind == 3;
                bool nonzero = false;
                for (size_t j = fp32 ? 1u : 0u; j < words; j += fp32 ? 2u : 1u) {
                    CHECK((got[j] & 0x7f80u) != 0x7f80u, "finite tree reference");
                    nonzero |= (got[j] & 0x7fffu) != 0u;
                }
                CHECK(nonzero, "nonzero tree reference");
                ref.swap(got);
            } else {
                CHECK(got == ref, "eight-row projection differs from two four-row calls");
            }
        }
        for (unsigned width : {1u, 2u, 3u, 5u, 6u, 7u}) {
            M5CausalScope causal(true);
            std::vector<uint16_t> got(words);
            CHECK(cudaMemsetAsync(out, 0xff, words * 2, st) == cudaSuccess && body(0, width) &&
                  cudaMemcpyAsync(got.data(), out, words * 2, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                  cudaStreamSynchronize(st) == cudaSuccess, "causal projection");
            if (got != ref) std::fprintf(stderr, "%s width %u differs at word %zu\n", names[kind], width,
                size_t(std::mismatch(got.begin(), got.end(), ref.begin()).first - got.begin()));
            CHECK(got == ref, "one-row and tiled projections differ");
            if (width == 6u) {
                CHECK(cudaMemsetAsync(out, 0xff, words * 2, st) == cudaSuccess && body(2, width) &&
                      cudaMemcpyAsync(got.data(), out, words * 2, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                      cudaStreamSynchronize(st) == cudaSuccess && got == ref, "paired Linear6 native projection");
            }
        }
        if (kind == 1) {
            // Compare each grouped width, including odd tails, against the
            // three independent projections in the width-four reference.
            M5CausalScope causal(true);
            TreeDispatch paired(2);
            std::vector<uint16_t> got(words);
            for (unsigned width = 1; width <= 8; ++width) {
                CHECK(cudaMemsetAsync(out, 0xff, words * 2, st) == cudaSuccess, "poison grouped QKV");
                for (unsigned off = 0; off < 8; off += width) {
                    CHECK(try_launch_nano_qkv_mxfp8(x + off * H, q, k, v, out + off * 4096,
                          out + 8 * 4096 + off * 256, out + 8 * 4352 + off * 256,
                          std::min(width, 8u - off), st), "grouped QKV dispatch");
                }
                CHECK(cudaMemcpyAsync(got.data(), out, words * 2, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                      cudaStreamSynchronize(st) == cudaSuccess && got == ref, "grouped QKV projection");
            }
            std::puts("[PASS] Grouped widths 1..8 match three independent QKV projections");
        }
        if (bench && kind < 4) {
            std::array<std::vector<float>, 4> samples;
            constexpr int arms[] = {0, 1, 2, 1};
            for (int round = 0; round < 15; ++round) for (int a = 0; a < 4; ++a) {
                CHECK(cudaEventRecord(start, st) == cudaSuccess &&
                      cudaGraphLaunch(exec[arms[a]], st) == cudaSuccess &&
                      cudaEventRecord(stop, st) == cudaSuccess && cudaEventSynchronize(stop) == cudaSuccess,
                      "time tree projection");
                float ms = 0.f;
                CHECK(cudaEventElapsedTime(&ms, start, stop) == cudaSuccess, "tree event duration");
                if (round >= 4) samples[a].push_back(ms * 1000.f);
            }
            std::printf("[PASS] verifier %s rows=8 median_us 4+4/grid/paired/grid", names[kind]);
            for (auto& arm : samples) {
                std::sort(arm.begin(), arm.end());
                std::printf(" %.2f", arm[arm.size()/2]);
            }
            std::puts("");
        }
        for (auto graph : exec) cudaGraphExecDestroy(graph);
    }
    std::puts("[PASS] Eight-row verifier projection and indexer graphs match independent width-four calls");
    return 0;
}

static int run(const char* target, bool bench = false) {
    std::unique_ptr<M5Engine, decltype(&m5_engine_free)> owner(new M5Engine{}, m5_engine_free);
    auto* e = owner.get();
    e->opts.dense_mode = M5_DENSE_FP8;
    M5SafetensorsReader reader;
    std::string err;
    if (target) {
        CHECK(m5_load_config_json(target, e->cfg, err) && reader.open(target, err), err.c_str());
        CHECK(e->cfg.hidden_size == H && e->cfg.gdp_in_proj_dim() == GDP, "Nano dimensions");
    }
    CHECK(cudaStreamCreateWithFlags(&e->stream, cudaStreamNonBlocking) == cudaSuccess, "prefill stream");
    if (target) CHECK(load_checkpoint_pixtral(e, target) == 0, "checkpoint Pixtral");
    const auto st = e->stream;
    uint64_t seed = 0xcafe001299ULL;
    auto rand = [&] { return wave19a_test_helper::xorshift64(seed); };
    auto init = [&](M5LinearWeight& w, const char* name, unsigned rows, unsigned cols) {
        if (target) {
            if (name) {
                if (!e->load_linear(reader, name, rows, cols, false, w)) return false;
            } else if (!load_gdp(e, reader, w)) return false;
        } else {
            const size_t n = size_t(rows) * cols;
            auto* data = e->alloc_gpu<uint8_t>(n);
            auto* scale = e->alloc_gpu<uint8_t>(n / 32);
            std::vector<uint8_t> bytes(n), scales(n / 32);
            for (auto& x : bytes) x = uint8_t(rand() & 0xbf);
            for (auto& x : scales) x = uint8_t(118 + rand() % 6);
            if (!data || !scale || cudaMemcpyAsync(data, bytes.data(), n, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(scale, scales.data(), n / 32, cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess) return false;
            w.format = M5_WEIGHT_MXFP8;
            w.rows = rows; w.cols = cols; w.data = data; w.scale = scale;
        }
        return w.format == M5_WEIGHT_MXFP8 && m5_prefill_register_immutable_wsf(e, w.scale, rows, cols, false, st);
    };
    M5LinearWeight gdp, q, k, v, up, down;
    CHECK(init(gdp, nullptr, GDP, H) && init(q, "layers.5.attention.wq", 4096, H) &&
          init(k, "layers.5.attention.wk", 256, H) && init(v, "layers.5.attention.wv", 256, H) &&
          init(up, "layers.1.ffn.ffn.w1", I, H) && init(down, "layers.1.ffn.ffn.w2", H, I),
          "native mixer weights");
    const unsigned N = target ? 8192u : 131u;
    auto* initial = e->alloc_gpu<bf>(N * 3 * H);
    auto* streams = e->alloc_gpu<bf>(N * 3 * H);
    auto* update = e->alloc_gpu<bf>(N * H);
    auto* input = e->alloc_gpu<bf>(N * H);
    auto* routed = e->alloc_gpu<bf>(N * H);
    auto* norm = e->alloc_gpu<bf>(2 * H);
    auto* coeff = e->alloc_gpu<float>(12);
    auto* mid = e->alloc_gpu<bf>(N * I);
    auto* output = e->alloc_gpu<bf>(N * GDP);
    auto* packed_qkv = e->alloc_gpu<uint8_t>(N * 2 * H);
    auto* ref_x = target ? nullptr : e->alloc_gpu<bf>(N * H);
    auto* ref_mid = target ? nullptr : e->alloc_gpu<bf>(N * I);
    CHECK(initial && streams && update && input && routed && norm && coeff && mid && output && packed_qkv &&
          (target || (ref_x && ref_mid)), "native mixer storage");
    std::vector<bf> x(N * 3 * H), w(2 * H);
    for (auto& a : x) a = float(int(rand() % 701) - 350) / 211.f;
    for (auto& a : w) a = float(rand() % 512) / 256.f;
    std::fill_n(w.begin(), 32, bf(0.f));
    float c[12] = {0.4f, -0.75f, 0.1f, 0.2f, -0.3f, 0.4f, -0.5f, 0.6f, -0.7f, 0.9f, -1.3f, .22f};
    CHECK(cudaMemcpyAsync(initial, x.data(), 2*x.size(), cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(update, x.data()+13, 2*N*H, cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(norm, w.data(), 2*w.size(), cudaMemcpyHostToDevice, st) == cudaSuccess &&
          cudaMemcpyAsync(coeff, c, sizeof(c), cudaMemcpyHostToDevice, st) == cudaSuccess, "native mixer fixture");
    cudaEvent_t start{}, stop{};
    CHECK(cudaEventCreate(&start) == cudaSuccess && cudaEventCreate(&stop) == cudaSuccess, "mixer events");
    CHECK(check_tree_tiles(gdp, q, k, v, up, down, update, initial, mid, output,
                           st, start, stop, bench) == 0, "tree projection grids");
    if (!target) {
        // The fused producer must write just one [T,5,H] column. Exercise
        // standalone, dual BF16 and dual BF16+packed routed reads.
        constexpr unsigned taps = M5NanoSpec::DF2_TAPS, n = 65;
        auto* columns = e->alloc_gpu<bf>(n*taps*H);
        auto* packed_routes = e->alloc_gpu<uint8_t>(2*n*H);
        CHECK(columns && packed_routes, "strided tap storage");
        std::vector<uint16_t> reference(n*H), actual(n*taps*H);
        for (unsigned mode : {0u, 1u, 2u}) {
            const unsigned col = mode + 1;
            CHECK(cudaMemcpyAsync(streams, initial, 6*n*H, cudaMemcpyDeviceToDevice, st) == cudaSuccess,
                  "readout reference reset");
            launch_wide_write_and_read_rmsnorm(streams, update, coeff, coeff+3, .1f,
                mode ? coeff+9 : coeff+6, mode ? norm+H : norm, mode ? routed : ref_x,
                mode ? coeff+6 : nullptr, mode ? norm : nullptr, mode ? ref_x : nullptr,
                n, 3u, H, 1.e-5f, false, st);
            CHECK(cudaMemcpyAsync(reference.data(), ref_x, 2*n*H, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                  cudaMemcpyAsync(streams, initial, 6*n*H, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
                  cudaMemsetAsync(columns, 0x5a, actual.size()*2, st) == cudaSuccess &&
                  cudaStreamSynchronize(st) == cudaSuccess, "readout fixture");
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "tap graph");
            launch_nano_wide_write_pack(streams, update, coeff, coeff+3, .1f, coeff+6, norm,
                reinterpret_cast<uint8_t*>(input), n, 1.e-5f, st, columns + col*H, mode ? coeff+9 : nullptr,
                mode ? norm+H : nullptr, mode ? routed : nullptr, mode == 2 ? packed_routes : nullptr, true);
            CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess &&
                  cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess &&
                  cudaGraphLaunch(exec, st) == cudaSuccess &&
                  cudaMemcpyAsync(actual.data(), columns, actual.size()*2, cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                  cudaStreamSynchronize(st) == cudaSuccess, "strided readout graph");
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            for (unsigned r = 0; r < n; ++r) for (unsigned j = 0; j < taps; ++j) {
                auto* got = actual.data() + (r*taps + j)*H;
                if (j == col) {
                    CHECK(!std::memcmp(got, reference.data() + r*H, 2*H), "strided readout BF16 bits");
                } else {
                    CHECK(std::all_of(got, got+H, [](uint16_t w) { return w == 0x5a5a; }),
                          "adjacent tap overwritten");
                }
            }
            CHECK(native_w3_test_helper::check_packed_rows(ref_x, reinterpret_cast<uint8_t*>(input), n, H) == 0,
                  "direct readout changed packed mixer input");
        }
        std::puts("[PASS] Strided DFlash readouts, three graph layouts, guard columns and MXFP8 bytes");
    }
    const std::vector<unsigned> cases = target ? std::vector<unsigned>{512, 2048, 8192}
                                                : std::vector<unsigned>{64, 65, 127, 128, 131};
    // Also cover a standalone, non-MoE attention layer on generated data.
    // It preserves the BF16 indexer read in the normally routed output.
    for (unsigned n : cases) for (int kind = 0; kind < (target ? 3 : 4); ++kind) {
        const bool qkv = kind == 1 || kind == 3, mlp = kind == 2, dual = kind < 2;
        const unsigned cols = mlp ? H : qkv ? 4608u : GDP;
        auto* packed = qkv ? packed_qkv : reinterpret_cast<uint8_t*>(input);
        auto reset = [&] {
            return cudaMemcpyAsync(streams, initial, 6*n*H, cudaMemcpyDeviceToDevice, st) == cudaSuccess;
        };
        auto body = [&](bool fused) {
            if (fused) {
                launch_nano_wide_write_pack(streams, update, coeff, coeff+3, .1f, coeff+6, norm, packed,
                    n, 1.e-5f, st, qkv ? input : nullptr, dual ? coeff+9 : nullptr,
                    dual ? norm+H : nullptr, dual ? routed : nullptr);
            } else {
                launch_wide_write_and_read_rmsnorm(streams, update, coeff, coeff+3, .1f,
                    dual ? coeff+9 : coeff+6, dual ? norm+H : norm, dual ? routed : input,
                    dual ? coeff+6 : nullptr, dual ? norm : nullptr, dual ? input : nullptr,
                    n, 3u, H, 1.e-5f, false, st);
            }
            auto project = [&](const M5LinearWeight& weight, bf* out) {
                if (fused) return try_launch_linear_bf16_prefill_tc(input, weight, out, n, false, st, 0.f, packed);
                launch_linear_bf16(input, weight, out, n, false, st);
                return true;
            };
            if (qkv) return project(q, output) && project(k, output+n*4096) && project(v, output+n*4352);
            if (!mlp) return project(gdp, output);
            if (fused) return try_launch_linear_bf16_prefill_tc(input, up, mid, n, false, st, 16.f, packed, true) &&
                try_launch_linear_bf16_prefill_tc(mid, down, output, n, false, st, 0.f, reinterpret_cast<uint8_t*>(mid));
            launch_linear_bf16_relu2(input, up, mid, n, 16.f, st);
            launch_linear_bf16(mid, down, output, n, false, st);
            return true;
        };
        auto download = [&](const bf* src, size_t count) {
            std::vector<uint16_t> h(count);
            if (cudaMemcpy(h.data(), src, 2*count, cudaMemcpyDeviceToHost) != cudaSuccess) h.clear();
            return h;
        };
        cudaGraphExec_t exec[2]{};
        std::vector<uint16_t> ref, ref_routed, ref_streams, ref_index;
        for (int mode = 0; mode < 2; ++mode) {
            CHECK(reset() && body(mode) && cudaStreamSynchronize(st) == cudaSuccess, "mixer warmup");
            cudaGraph_t graph{};
            CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess && body(mode) &&
                  cudaStreamEndCapture(st, &graph) == cudaSuccess &&
                  cudaGraphInstantiate(&exec[mode], graph, 0) == cudaSuccess, "mixer graph capture");
            cudaGraphDestroy(graph);
            CHECK(reset() && cudaMemsetAsync(output, 0xff, 2*n*cols, st) == cudaSuccess &&
                  cudaMemsetAsync(input, 0xff, 2*n*H, st) == cudaSuccess &&
                  cudaMemsetAsync(routed, 0xff, 2*n*H, st) == cudaSuccess &&
                  cudaGraphLaunch(exec[mode], st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess,
                  "mixer graph replay");
            if (mode == 0) {
                ref = download(output, n*cols);
                ref_streams = download(streams, 3*n*H);
                if (dual) ref_routed = download(routed, n*H);
                if (qkv) ref_index = download(input, n*H);
                CHECK(!ref_streams.empty() && (!dual || !ref_routed.empty()) && (!qkv || !ref_index.empty()) &&
                      std::any_of(ref.begin(), ref.end(), [](uint16_t z) { return z != 0; }) &&
                      std::all_of(ref.begin(), ref.end(), [](uint16_t z) { return (z & 0x7f80) != 0x7f80; }),
                      "finite nonzero reference");
                if (!target) {
                    CHECK(cudaMemcpyAsync(ref_x, input, 2*n*H, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
                          (!mlp || cudaMemcpyAsync(ref_mid, mid, 2*n*I, cudaMemcpyDeviceToDevice, st) == cudaSuccess),
                          "save materialized activations");
                }
            } else {
                CHECK(download(output, n*cols) == ref, "mixer projection bits");
                CHECK(download(streams, 3*n*H) == ref_streams, "mixer wide update bits");
                CHECK(!dual || download(routed, n*H) == ref_routed, "routed read bits");
                CHECK(!qkv || download(input, n*H) == ref_index, "indexer activation bits");
                if (!target) {
                    CHECK(native_w3_test_helper::check_packed_rows(ref_x, packed, n, H) == 0, "packed mixer input");
                    CHECK(!mlp || native_w3_test_helper::check_packed_rows(
                        ref_mid, reinterpret_cast<uint8_t*>(mid), n, I) == 0, "packed dense ReLU2");
                }
            }
        }
        if (bench) {
            // Interleaved control, candidate, control. Reset outside the events.
            std::array<std::vector<float>, 3> samples;
            for (int round = 0; round < 15; ++round) for (int arm = 0; arm < 3; ++arm) {
                CHECK(reset() && cudaEventRecord(start, st) == cudaSuccess &&
                      cudaGraphLaunch(exec[arm == 1], st) == cudaSuccess &&
                      cudaEventRecord(stop, st) == cudaSuccess && cudaEventSynchronize(stop) == cudaSuccess,
                      "time native mixer");
                float ms = 0;
                CHECK(cudaEventElapsedTime(&ms, start, stop) == cudaSuccess, "mixer event duration");
                if (round >= 4) samples[arm].push_back(ms * 1000.f);
            }
            std::printf("[PASS] native %s rows=%u median_us reference/packed/reference",
                        qkv ? "QKV" : mlp ? "MLP" : "GDP-in", n);
            for (auto& times : samples) {
                std::sort(times.begin(), times.end());
                std::printf(" %.2f", times[times.size()/2]);
            }
            std::puts("");
        }
        for (auto graph : exec) cudaGraphExecDestroy(graph);
    }
    m5_prefill_unregister_wsf_owner(e);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    std::puts("[PASS] Native GDP, QKV and dense MLP prefill bit parity");
    return 0;
}
} // namespace native_w4_test_helper

static int m5_native_w4_tests() { return native_w4_test_helper::run(nullptr); }
static int bench_m5_native_mixer(const char* target) { return native_w4_test_helper::run(target, true); }
