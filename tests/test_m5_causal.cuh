#pragma once

// Width invariance at Nano shapes. The small synthetic VLM uses D=32 and
// cannot enter the FP8 d256 attention or neuron-major sparse W2 paths.
#include "m5_engine_internal.h"

namespace causal_test {
using namespace sparkles::m5;
using bf = __nv_bfloat16;

template<class T> struct Buffer {
    T* p{};
    std::vector<T> host;
    explicit Buffer(size_t n) : host(n) {
        if (cudaMalloc(&p, bytes()) != cudaSuccess) std::abort();
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    size_t bytes() const { return host.size() * sizeof(T); }
    bool upload() { return cudaMemcpy(p, host.data(), bytes(), cudaMemcpyHostToDevice) == cudaSuccess; }
    bool read() { return cudaMemcpy(host.data(), p, bytes(), cudaMemcpyDeviceToHost) == cudaSuccess; }
};

static int compare(bool time_projection = false) {
    M5CausalScope causal(true);
    uint32_t seed = 135792468;
    auto random = [&] {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    auto fill = [&](Buffer<bf>& b) {
        for (auto& x : b.host) x = bf((int(random() % 65536) - 32768) / 16384.f);
        return b.upload();
    };
    cudaStream_t st{};
    CHECK(cudaStreamCreate(&st) == cudaSuccess, "causal stream");
    constexpr unsigned T = 8, N = 4096, H = 16, D = 256, Q = D*H, top = 2048, pages = N/16;
    Buffer<bf> q(T*Q), kin(N*D), vin(N*D), out(T*Q), ref(T*Q), iq(T*512), ikin(N*128), iw(T*4);
    Buffer<uint8_t> k(N*D), v(N*D), ik(N*128);
    Buffer<float> ks(N*8), vs(N*8), iks(N*4), temp(T*N);
    Buffer<int32_t> pt(pages), tk(T*top), counts(T), reftk(T*top), refcnt(T);
    Buffer<uint32_t> slots(T), lengths(T);
    for (unsigned i = 0; i < pages; ++i) pt.host[i] = pages - 1 - i;
    CHECK(pt.upload() && slots.upload() && fill(q) && fill(kin) && fill(vin) && fill(iq) && fill(iw) && fill(ikin),
          "attention inputs");
    launch_kv_write_prefill_ex(kin.p, vin.p, ikin.p, k.p, v.p, ks.p, vs.p, ik.p, iks.p,
                               pt.p, 0, N, 16, D, 128, true, true, st);
    CHECK(cudaStreamSynchronize(st) == cudaSuccess, "FP8 reversed KV pages");
    for (unsigned base : {15, 23, 29, 32, 33, 42, 47, 63, 82, 127, 254, 511, 705, 2046, 2050, 3004}) {
        for (unsigned t = 0; t < T; ++t) lengths.host[t] = base + t;
        CHECK(lengths.upload(), "causal lengths");
        auto run = [&](unsigned width, unsigned start, bool single) {
            const bool sparse = base + start + width - 1 > top;
            auto* ids = (single ? reftk.p : tk.p) + start*top;
            auto* vc = (single ? refcnt.p : counts.p) + start;
            if (sparse) launch_sdsa_select_topk_verify_grouped_ex(
                iq.p + start*512, ik.p, iks.p, iw.p + start*4, pt.p, slots.p + start, lengths.p + start,
                1, width, pages, N, 16, 4, 128, top, temp.p, ids, vc, true, st);
            launch_nope_mqa_decode_batch(q.p + start*Q, k.p, v.p, ks.p, vs.p, pt.p, slots.p + start,
                lengths.p + start, sparse ? ids : nullptr, sparse ? vc : nullptr, (single ? ref.p : out.p) + start*Q,
                width, pages, H, D, 16, top, 1.f/16, true, st);
        };
        for (unsigned t = 0; t < T; ++t) run(1, t, true);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess && ref.read() && reftk.read() && refcnt.read(),
              "single-row attention reference");
        for (unsigned width = 2; width <= T; ++width) {
            run(width, 0, false);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess && out.read() && tk.read() && counts.read(),
                  "verify attention");
            CHECK(!std::memcmp(ref.host.data(), out.host.data(), width*Q*sizeof(bf)), "causal BF16 attention");
            for (unsigned t = 0; t < width; ++t) if (base + t > top) {
                CHECK(counts.host[t] == int(top) && refcnt.host[t] == int(top), "sparse row count");
                CHECK(!std::memcmp(reftk.host.data() + t*top, tk.host.data() + t*top, top*sizeof(int32_t)),
                      "sparse positions and order");
            }
        }
        if (base == 2046 || base == 3004) {
            // Capture only attention with the previously selected eight
            // rows. A 4+4 fallback would emit four kernel nodes.
            cudaGraph_t graph{};
            cudaGraphExec_t executable{};
            CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
                  "sparse MQA capture");
            launch_nope_mqa_decode_batch(q.p, k.p, v.p, ks.p, vs.p, pt.p, slots.p, lengths.p,
                tk.p, counts.p, out.p, T, pages, H, D, 16, top, 1.f/16, true, st);
            size_t nodes = 0;
            CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess &&
                  cudaGraphGetNodes(graph, nullptr, &nodes) == cudaSuccess && nodes == 2,
                  "eight-row sparse MQA must emit one producer and one merge");
            CHECK(cudaGraphInstantiate(&executable, graph, 0) == cudaSuccess &&
                  cudaMemsetAsync(out.p, 0xa5, out.bytes(), st) == cudaSuccess &&
                  cudaGraphLaunch(executable, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess &&
                  out.read() && !std::memcmp(ref.host.data(), out.host.data(), out.bytes()),
                  "sparse MQA graph replay differs from single-row attention");
            CHECK(cudaGraphExecDestroy(executable) == cudaSuccess && cudaGraphDestroy(graph) == cudaSuccess,
                  "sparse MQA graph cleanup");
        }
        if (time_projection && (base == 127 || base == 511 || base == 705)) {
            cudaEvent_t begin{}, end{};
            CHECK(cudaEventCreate(&begin) == cudaSuccess && cudaEventCreate(&end) == cudaSuccess, "MQA events");
            for (bool paired : {false, true, true, false}) {
                CHECK(cudaEventRecord(begin, st) == cudaSuccess, "MQA start");
                for (int rep = 0; rep < 120; ++rep) {
                    if (paired) run(T, 0, false);
                    else { run(4, 0, false); run(4, 4, false); }
                }
                float ms = 0.f;
                CHECK(cudaEventRecord(end, st) == cudaSuccess && cudaEventSynchronize(end) == cudaSuccess &&
                      cudaEventElapsedTime(&ms, begin, end) == cudaSuccess, "MQA stop");
                std::printf("[BENCH] causal dense M=8 context=%u combined=%d %.3f us\n", base, paired, ms * 1000 / 120);
            }
            cudaEventDestroy(begin);
            cudaEventDestroy(end);
        }
        if (base == 23) {
            // Perturb only the first future V scale. A masked key must not
            // influence the scale of even one visible probability.
            const unsigned idx = (pt.host[base/16]*16 + base%16)*8;
            CHECK(vs.read(), "value scales");
            const float saved = vs.host[idx];
            vs.host[idx] *= 10000.f;
            CHECK(vs.upload(), "perturb masked V");
            run(2, 0, false);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess && out.read() &&
                  !std::memcmp(ref.host.data(), out.host.data(), Q*sizeof(bf)) &&
                  std::memcmp(ref.host.data()+Q, out.host.data()+Q, Q*sizeof(bf)), "future V leaked through mask");
            vs.host[idx] = saved;
            CHECK(vs.upload(), "restore scales");
        }
    }
    {
        // Relocate an identical sparse list to the last 4096 positions of a
        // 100K context. Only referenced pages have a physical allocation.
        constexpr unsigned shift = 96000, late_pages = shift/16 + pages;
        Buffer<int32_t> late(late_pages);
        std::fill(late.host.begin(), late.host.end(), -1);
        std::copy(pt.host.begin(), pt.host.end(), late.host.begin()+shift/16);
        CHECK(late.upload(), "sparse 100K page table");
        constexpr int valid[T] = {1, 15, 16, 17, 31, 32, 33, int(top)};
        for (unsigned off : {0u, shift}) {
            for (unsigned t = 0; t < T; ++t) {
                lengths.host[t] = off + N - T + t;
                counts.host[t] = valid[t];
                for (unsigned j = 0; j < top; ++j)
                    tk.host[t*top+j] = j < unsigned(valid[t]) ? int(off + j + 1024) : -1;
            }
            CHECK(lengths.upload() && counts.upload() && tk.upload(), "sparse page metadata");
            launch_nope_mqa_decode_batch(q.p, k.p, v.p, ks.p, vs.p, off ? late.p : pt.p, slots.p, lengths.p,
                tk.p, counts.p, off ? out.p : ref.p, T, off ? late_pages : pages, H, D, 16, top, 1.f/16, true, st);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess, "sparse page lookahead");
        }
        CHECK(out.read() && ref.read() && !std::memcmp(ref.host.data(), out.host.data(), out.bytes()),
              "100K sparse page remap changed attention");
    }
    std::puts("[PASS] FP8 D256 MQA and SDSA, widths 1..8, masked V, reversed pages, 16 context lengths");

    {
        // Keep a full real page table. All selected logical positions are
        // in the first 4096 keys even though this is a late prompt chunk.
        constexpr unsigned rows = 128, prefix = 8192;
        Buffer<bf> x(rows*Q), a(rows*Q), b(rows*Q);
        Buffer<int32_t> indices(rows*top), valid(rows), table((prefix+rows)/16);
        std::fill(valid.host.begin(), valid.host.end(), top);
        for (unsigned i = 0; i < table.host.size(); ++i) table.host[i] = pt.host[i%pages];
        for (unsigned i = 0; i < rows*top; ++i) indices.host[i] = 2*(i%top) + (i/top)%2;
        for (unsigned i = 0; i < rows; ++i)
            std::copy_n(q.host.begin() + (i%T)*Q, Q, x.host.begin() + i*Q);
        CHECK(x.upload() && indices.upload() && valid.upload() && table.upload(), "sparse prompt");
        auto attention = [&](bf* dst, bool* packed) {
            launch_nope_mqa_prefill(x.p, k.p, v.p, ks.p, vs.p, table.p, indices.p, valid.p,
                dst, prefix, rows, H, D, 16, top, 1.f/16, true, st, packed);
        };
        bool packed = false;
        attention(a.p, nullptr);
        attention(b.p, &packed);
        CHECK(packed && cudaStreamSynchronize(st) == cudaSuccess, "MQ2 packed epilogue");
        CHECK(native_w3_test_helper::check_packed_rows(a.p, reinterpret_cast<uint8_t*>(b.p), rows, Q) == 0,
              "MQ2 O-projection handoff");
        constexpr unsigned hidden = 3072;
        Buffer<uint8_t> weights(hidden*Q), scales(hidden*Q/32);
        Buffer<bf> normal(rows*hidden), direct(rows*hidden);
        for (auto& u : weights.host) u = random() % 254 + 1;
        for (auto& u : weights.host) if ((u & 127) == 127) u = 0;
        for (auto& u : scales.host) u = 115u + random()%7;
        M5LinearWeight w{M5_WEIGHT_MXFP8, hidden, Q, weights.p, scales.p};
        CHECK(weights.upload() && scales.upload() &&
              m5_prefill_register_immutable_wsf(&w, w.scale, hidden, Q, false, st), "O weights");
        auto project = [&](bool fused) {
            return try_launch_linear_bf16_prefill_tc(fused ? b.p : a.p, w, fused ? direct.p : normal.p,
                rows, false, st, 0.f, fused ? reinterpret_cast<uint8_t*>(b.p) : nullptr);
        };
        CHECK(project(false) && project(true) && cudaStreamSynchronize(st) == cudaSuccess &&
              normal.read() && direct.read() && !std::memcmp(normal.host.data(), direct.host.data(), normal.bytes()),
              "MXFP8 O projection differs");
        if (time_projection) {
            cudaEvent_t begin{}, end{};
            CHECK(cudaEventCreate(&begin) == cudaSuccess && cudaEventCreate(&end) == cudaSuccess, "O events");
            std::vector<float> times[2];
            for (unsigned round = 0; round < 17; ++round) {
                for (unsigned arm = 0; arm < 2; ++arm) {
                    bool fused = (round ^ arm) & 1;
                    CHECK(cudaEventRecord(begin, st) == cudaSuccess, "O start");
                    for (int rep = 0; rep < 4; ++rep) {
                        attention(fused ? b.p : a.p, fused ? &packed : nullptr);
                        CHECK(project(fused), "O timing dispatch");
                    }
                    float ms = 0.f;
                    CHECK(cudaEventRecord(end, st) == cudaSuccess && cudaEventSynchronize(end) == cudaSuccess &&
                          cudaEventElapsedTime(&ms, begin, end) == cudaSuccess, "O stop");
                    times[fused].push_back(ms * 250.f);
                }
            }
            for (auto& row : times) std::sort(row.begin(), row.end());
            std::printf("[BENCH] sparse MQA + O, 128 rows, median us separate=%.3f packed=%.3f\n",
                        times[0][8], times[1][8]);
            cudaEventDestroy(begin);
            cudaEventDestroy(end);
        }
        m5_prefill_unregister_wsf_owner(&w);
        std::puts("[PASS] FP8 sparse attention O-projection, all 524288 data bytes and 16384 scales");
    }

    {
        constexpr unsigned C = 3072;
        Buffer<bf> x(T*C), golden(T*(Q + 2*D)), grouped(T*(Q + 2*D));
        Buffer<uint8_t> data((Q + 2*D)*C), scale((Q + 2*D)*C / 32);
        for (auto& v : data.host) {
            v = random() & 255;
            if ((v & 127) == 127) v = 0;
        }
        for (auto& v : scale.host) v = 116u + random()%10;
        CHECK(fill(x) && data.upload() && scale.upload(), "grouped QKV input");
        auto projection = [&](unsigned first, unsigned rows) {
            return M5LinearWeight{M5_WEIGHT_MXFP8, rows, C, data.p + first*C, scale.p + first*C/32};
        };
        const auto wq = projection(0,Q), wk = projection(Q,D), wv = projection(Q+D,D);
        bf* const yq = grouped.p;
        bf* const yk = yq + Q*T;
        bf* const yv = yk + D*T;
        auto bad = wk;
        bad.scale = nullptr;
        CHECK(!try_launch_nano_qkv_mxfp8(x.p, wq, bad, wv, yq, yk, yv, 4, st),
              "decline missing K scales");
        for (unsigned r = 0; r < T; ++r) {
            launch_linear_bf16(x.p + r*C, wq, golden.p + r*Q, 1, false, st);
            launch_linear_bf16(x.p + r*C, wk, golden.p + T*Q + r*D, 1, false, st);
            launch_linear_bf16(x.p + r*C, wv, golden.p + T*(Q+D) + r*D, 1, false, st);
        }
        CHECK(cudaStreamSynchronize(st) == cudaSuccess && golden.read(), "independent QKV outputs");
        for (unsigned rows = 1; rows <= T; ++rows) {
            native_w4_test_helper::TreeDispatch tiles(rows > 4 ? 2 : 0);
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess &&
                  try_launch_nano_qkv_mxfp8(x.p, wq, wk, wv, yq, yk, yv, rows, st) &&
                  cudaStreamEndCapture(st, &graph) == cudaSuccess, "capture grouped QKV");
            size_t nodes = 0;
            CHECK(cudaGraphGetNodes(graph, nullptr, &nodes) == cudaSuccess &&
                  nodes == ((rows == 5 || rows == 7) ? 2u : 1u), "grouped QKV kernel count");
            CHECK(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess &&
                  cudaMemsetAsync(grouped.p, 0xa5, grouped.bytes(), st) == cudaSuccess &&
                  cudaGraphLaunch(exec, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess &&
                  grouped.read(), "replay grouped QKV");
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            for (unsigned col : {0u, Q, Q+D}) {
                const unsigned width = col == 0 ? Q : D;
                const auto* got = grouped.host.data() + T*col;
                CHECK(!std::memcmp(got, golden.host.data() + T*col, rows*width*sizeof(bf)),
                      "grouped QKV changed the causal reduction");
                const auto* tail = reinterpret_cast<const uint8_t*>(got + rows*width);
                CHECK(std::all_of(tail, tail + (T-rows)*width*sizeof(bf), [](uint8_t b){return b == 0xa5;}),
                      "grouped QKV overwrote a padded row");
            }
        }
        std::puts("[PASS] Native Nano QKV graphs, widths 1..8, separate Q/K/V strides and guards");
    }

    {
        // Wave 12: Verify bit-exact parity of guarded EARLY_W (ROWS_PER_W=2, 3072x3072 and
        // ROWS_PER_W=1, gdp_out 3072x1536 / fc1_latent 768x3072 / fc2_latent 3072x768)
        // across T in {3,4,6,8} (without FULL=true), plus batched HMMA MXFP8 parity for
        // fc1_latent/fc2_latent at T=8..24.
        constexpr unsigned MAX_T = 24, H_DIM = 3072;
        Buffer<bf> x(MAX_T * H_DIM), out_a(MAX_T * H_DIM), out_b(MAX_T * H_DIM);
        Buffer<float> f32_a(T * H_DIM), f32_b(T * H_DIM);
        Buffer<uint8_t> wdata(H_DIM * H_DIM), wscale(H_DIM * H_DIM / 32);
        for (auto& v : wdata.host) {
            v = random() & 255;
            if ((v & 127) == 127) v = 0;
        }
        for (auto& v : wscale.host) v = 117u + random() % 8;
        CHECK(fill(x) && wdata.upload() && wscale.upload(), "W12 MXFP8 linear inputs");

        struct Shape { unsigned rows, cols; bool relu2; };
        const Shape shapes[] = {
            {3072u, 3072u, false},
            {3072u, 3072u, true},
            {3072u, 1536u, false}, // gdp_out (ROWS_PER_W=1 EARLY_W)
            {768u,  3072u, false}, // fc1_latent (ROWS_PER_W=1 EARLY_W + HMMA rows<=768)
            {3072u, 768u,  false}, // fc2_latent (ROWS_PER_W=1 EARLY_W + HMMA k128 cols>=768)
        };
        for (const auto& s : shapes) {
            M5LinearWeight wm{M5_WEIGHT_MXFP8, s.rows, s.cols, wdata.p, wscale.p};
            for (unsigned r = 0; r < T; ++r) {
                if (s.relu2) launch_linear_bf16_relu2(x.p + r * s.cols, wm, out_a.p + r * s.rows, 1, 16.f, st);
                else         launch_linear_bf16(x.p + r * s.cols, wm, out_a.p + r * s.rows, 1, false, st);
            }
            CHECK(cudaStreamSynchronize(st) == cudaSuccess && out_a.read(), "W12 T=1 MXFP8 reference");
            for (unsigned n : {3u, 4u, 6u, 8u}) {
                native_w4_test_helper::TreeDispatch tiles(n > 4 ? 2 : 0);
                if (s.relu2) launch_linear_bf16_relu2(x.p, wm, out_b.p, n, 16.f, st);
                else         launch_linear_bf16(x.p, wm, out_b.p, n, false, st);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess && out_b.read() &&
                      !std::memcmp(out_a.host.data(), out_b.host.data(), size_t(n) * s.rows * sizeof(bf)),
                      "W12 EARLY_W MXFP8 causal parity mismatch");
            }
            if (s.rows == 3072u && s.cols == 3072u && !s.relu2) {
                for (unsigned r = 0; r < T; ++r) {
                    CHECK(try_launch_linear_fp32_out(x.p + r * s.cols, wm, f32_a.p + r * s.rows, 1u, st), "W12 FP32 T=1 ref");
                }
                CHECK(cudaStreamSynchronize(st) == cudaSuccess && f32_a.read(), "W12 FP32 T=1 read");
                for (unsigned n : {4u, 6u, 8u}) {
                    native_w4_test_helper::TreeDispatch tiles(n > 4 ? 2 : 0);
                    CHECK(try_launch_linear_fp32_out(x.p, wm, f32_b.p, n, st), "W12 FP32 EARLY_W");
                    CHECK(cudaStreamSynchronize(st) == cudaSuccess && f32_b.read() &&
                          !std::memcmp(f32_a.host.data(), f32_b.host.data(), size_t(n) * s.rows * sizeof(float)),
                          "W12 EARLY_W FP32 output parity mismatch");
                }
            }
        }
        {
            M5CausalScope batch(false);
            for (const auto& s : {Shape{768u, 3072u, false}, Shape{3072u, 768u, false}}) {
                M5LinearWeight wm{M5_WEIGHT_MXFP8, s.rows, s.cols, wdata.p, wscale.p};
                for (unsigned r = 0; r < MAX_T; ++r)
                    launch_linear_bf16(x.p + r * s.cols, wm, out_a.p + r * s.rows, 1, false, st);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess && out_a.read(), "W12 HMMA T=1 ref");
                for (unsigned n : {8u, 12u, 16u, 24u}) {
                    // Capture inside a CUDA Graph so launch_linear_bf16 dispatches directly to
                    // launch_mxfp8_hmma_batched (48-CTA fc1_latent & 256-bit k128 fc2_latent).
                    cudaGraph_t graph{};
                    cudaGraphExec_t exec{};
                    CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
                          "W12 HMMA begin capture");
                    launch_linear_bf16(x.p, wm, out_b.p, n, false, st);
                    size_t nodes = 0;
                    CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess &&
                          cudaGraphGetNodes(graph, nullptr, &nodes) == cudaSuccess && nodes == 1u &&
                          cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess &&
                          cudaMemsetAsync(out_b.p, 0, size_t(n) * s.rows * sizeof(bf), st) == cudaSuccess &&
                          cudaGraphLaunch(exec, st) == cudaSuccess &&
                          cudaStreamSynchronize(st) == cudaSuccess && out_b.read(),
                          "W12 HMMA graphed replay");
                    cudaGraphExecDestroy(exec);
                    cudaGraphDestroy(graph);
                    double dot = 0.0, na = 0.0, nb = 0.0;
                    const size_t cnt = size_t(n) * s.rows;
                    for (size_t i = 0; i < cnt; ++i) {
                        const double a = float(out_a.host[i]), b = float(out_b.host[i]);
                        CHECK(std::isfinite(b), "W12 HMMA non-finite output");
                        dot += a * b; na += a * a; nb += b * b;
                    }
                    const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
                    CHECK(cos_sim >= 0.9999, "W12 HMMA fc1/fc2 latent cosine mismatch");
                }
            }
        }
        std::puts("[PASS] Wave 12 guarded EARLY_W (R=2 + R=1) MXFP8 0-ULP parity (T=3..8) & HMMA fc1/fc2 latent parity (T=8..24)");
    }

    {
        constexpr unsigned h = 3072, latent = 768, e = 512, k = 10;
        Buffer<bf> x(T*h), weight(h*latent), gate(e*h), z(T*latent), zref(T*latent);
        Buffer<float> bias(e), rw(T*k), rwref(T*k);
        Buffer<int32_t> ids(T*k), idref(T*k);
        for (float& b : bias.host) b = (int(random()%2048) - 1024) * .001f;
        CHECK(fill(x) && fill(weight) && fill(gate) && bias.upload(), "latent inputs");
        M5LinearWeight fc1{M5_WEIGHT_BF16, latent, h, weight.p};
        M5LinearWeight fc2{M5_WEIGHT_BF16, h, latent, weight.p};
        auto latent_path = [&](unsigned first, unsigned n, bool single) {
            native_w4_test_helper::TreeDispatch tiles(n > 4 ? 2 : 0);
            bf* y = (single ? zref.p : z.p) + first*latent;
            launch_linear_bf16(x.p + first*h, fc1, y, n, false, st);
            launch_linear_bf16(y, fc2, (single ? ref.p : out.p) + first*h, n, false, st);
            launch_m5_moe_router(x.p + first*h, gate.p, nullptr, bias.p,
                (single ? idref.p : ids.p) + first*k, (single ? rwref.p : rw.p) + first*k,
                n, h, e, k, 3.16f, M5_ROUTER_BIAS_SCORE, st);
        };
        for (unsigned t = 0; t < T; ++t) latent_path(t, 1, true);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess && zref.read() && ref.read() && idref.read() && rwref.read(),
              "latent AR reference");
        for (unsigned n = 2; n <= T; ++n) {
            latent_path(0, n, false);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess && z.read() && out.read() && ids.read() && rw.read(),
                  "latent verify");
            CHECK(!std::memcmp(zref.host.data(), z.host.data(), n*latent*sizeof(bf)), "causal FC1");
            CHECK(!std::memcmp(ref.host.data(), out.host.data(), n*h*sizeof(bf)), "causal FC2");
            CHECK(!std::memcmp(idref.host.data(), ids.host.data(), n*k*sizeof(int32_t)) &&
                  !std::memcmp(rwref.host.data(), rw.host.data(), n*k*sizeof(float)), "causal router");
        }
        std::puts("[PASS] BF16 FC1, FC2 and 512-expert router IDs and FP32 weights, widths 1..8");
    }

    constexpr unsigned E = 24, I = 4096, L = 768, K = 10, W = E*I*L;
    Buffer<uint8_t> up(W/2), down(W/2), su(W/32), sd(W/32);
    for (auto& u : up.host) u = random();
    for (auto& u : down.host) u = random();
    for (auto& u : su.host) u = 116 + random()%7;
    for (auto& u : sd.host) u = 116 + random()%7;
    CHECK(up.upload() && down.upload() && su.upload() && sd.upload(), "MXFP4 expert weights");
    M5ExpertWeights ex{};
    ex.format = M5_WEIGHT_MXFP4;
    ex.down_col_major = true;
    ex.n_experts = E;
    ex.latent_dim = L;
    ex.inter_dim = I;
    ex.up_data = up.p;
    ex.down_data = down.p;
    ex.up_scale = su.p;
    ex.down_scale = sd.p;
    Buffer<bf> in(T*L), mid(T*K*I), norm(L);
    CHECK(fill(norm), "FC2 normalization weights");
    Buffer<float> acc(T*L), rw(T*K);
    Buffer<int32_t> ids(T*K);
    for (unsigned round = 0; round < 8; ++round) {
        CHECK(fill(in), "expert inputs");
        for (unsigned i = 0; i < T*K; ++i) {
            ids.host[i] = (i%K + (i/K)*round)%E;
            if (round == 6 && i % 3 == 0) ids.host[i] = i % 2 ? -1 : int(E);
            if (round == 7) ids.host[i] = int(E - 1); // ten tiles of the same expert
            rw.host[i] = (random()%32768)/65536.f;
        }
        CHECK(ids.upload() && rw.upload(), "top-10 routing");
        auto run = [&](unsigned t, unsigned n, bf* dst) {
            native_w4_test_helper::TreeDispatch tiles(n > 4 ? 2 : 0);
            launch_m5_routed_experts(in.p + t*L, ex, ids.p + t*K, rw.p + t*K, dst + t*L,
                                     mid.p, acc.p, n, K, 16.f, st);
        };
        for (unsigned t = 0; t < T; ++t) run(t, 1, ref.p);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess && ref.read(), "single-row experts");
        for (unsigned n : {2, 3, 4, 5, 6, 7, 8, 8}) {
            run(0, n, out.p);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess && out.read() &&
                  !std::memcmp(ref.host.data(), out.host.data(), n*L*sizeof(bf)), "causal expert outputs");
        }
        launch_rmsnorm_bf16(ref.p, norm.p, ref.p, T, L, M5_RMS_EPS, st);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess && ref.read(), "standalone FC2 normalization");
        for (unsigned n = 1; n <= T; ++n) {
            // Retain the split dispatch control and exercise the actual
            // verifier dispatch at every width, including the Linear6 graph.
            for (int mode : {0, 2}) {
                native_w4_test_helper::TreeDispatch tiles(mode);
                bool fused = launch_m5_routed_experts(in.p, ex, ids.p, rw.p, out.p, mid.p, acc.p, n,
                                                       K, 16.f, st, norm.p, M5_RMS_EPS);
                CHECK(fused == (n <= 4 || mode == 2), "FC2 normalization dispatch");
                if (!fused) launch_rmsnorm_bf16(out.p, norm.p, out.p, n, L, M5_RMS_EPS, st);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess && out.read() &&
                      !std::memcmp(ref.host.data(), out.host.data(), n*L*sizeof(bf)), "fused FC2 normalization");
            }
        }
    }
    {
        // MTP draft batches use the unordered accumulator. A single
        // nonzero rank isolates the epilogue from atomic addition order.
        M5CausalScope batch(false);
        for (unsigned i = 0; i < T*K; ++i) rw.host[i] = i % K == 0 ? 0.75f : 0.f;
        CHECK(rw.upload(), "draft route weights");
        for (unsigned n : {2u, 4u, 8u}) {
            launch_m5_routed_experts(in.p, ex, ids.p, rw.p, ref.p, mid.p, acc.p, n, K, 16.f, st);
            launch_rmsnorm_bf16(ref.p, norm.p, ref.p, n, L, M5_RMS_EPS, st);
            const bool fused = launch_m5_routed_experts(in.p, ex, ids.p, rw.p, out.p, mid.p, acc.p, n,
                                                        K, 16.f, st, norm.p, M5_RMS_EPS);
            CHECK(fused && cudaStreamSynchronize(st) == cudaSuccess && out.read() && ref.read() &&
                  !std::memcmp(ref.host.data(), out.host.data(), n*L*sizeof(bf)), "batched MTP FC2 epilogue");
        }
    }
    CHECK(cudaStreamDestroy(st) == cudaSuccess, "causal stream cleanup");
    std::puts("[PASS] MXFP4 768x4096 experts, widths 1..8, eight top-10 patterns including masked and repeated IDs");
    return 0;
}
} // namespace causal_test
