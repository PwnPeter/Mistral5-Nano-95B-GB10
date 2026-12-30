#pragma once

// Included by test_m5_parity.cu. No checkpoint is needed for these kernels.
#include "m5_df_attention.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace m5_df_attention_test {
using namespace m5_df;
using bf = __nv_bfloat16;
constexpr unsigned W = KV * D, Stride = H + 2 * W;

inline int check_partitions() {
    CHECK(fp8_attn_splits(0) == 8 && fp8_attn_splits(1024) == 8 && fp8_attn_splits(1025) == 32 &&
          fp8_attn_splits(8192) == 32 && fp8_attn_splits(8193) == 128 && fp8_attn_splits(100000) == 128, "DFlash split buckets");
    for (unsigned pos : {0u, 1u, 15u, 16u, 17u, 1024u, 4095u, 4096u, 4097u, 8193u, 100000u, 1048576u}) {
        for (unsigned begin : {0u, pos / 2, pos}) {
            for (bool sliding : {false, true}) {
                const auto part = attn_detail::partition({begin, pos, 0}, sliding, fp8_attn_splits(pos - begin));
                CHECK(part.active && part.active <= MaxAttnSplits && part.boundary(0) == 0 &&
                      part.boundary(part.active) == part.tiles, "DFlash tile coverage");
                for (unsigned s = 0; s < part.active; ++s)
                    CHECK(part.boundary(s) < part.boundary(s + 1), "DFlash nonempty partition");
                CHECK(part.first >= begin && part.first <= pos &&
                      part.tiles == 1 + (pos - part.first + Block - 1) / Block, "DFlash valid KV range");
                for (unsigned row = 0; row < Block; ++row) {
                    const unsigned expect = sliding && pos + row >= Window ?
                        std::max(begin, pos + row + 1 - Window) : begin;
                    unsigned start = part.first;
                    while (start < pos && !attn_detail::visible(pos, row, start, sliding)) ++start;
                    CHECK(start == expect && !attn_detail::visible(pos, row, pos, sliding), "DFlash row mask");
                }
            }
        }
    }
    return 0;
}

struct Buffers {
    cudaStream_t stream{};
    cudaGraph_t graph{};
    cudaGraphExec_t replay{};
    Context* ctx = nullptr;
    float* scratch = nullptr;
    bf *src = nullptr, *qkv = nullptr, *out = nullptr, *norms = nullptr;
    uint8_t* cache = nullptr;
    ~Buffers() {
        if (stream) cudaStreamSynchronize(stream);
        if (replay) cudaGraphExecDestroy(replay);
        if (graph) cudaGraphDestroy(graph);
        if (stream) cudaStreamDestroy(stream);
        cudaFree(ctx);
        cudaFree(scratch);
        cudaFree(src);
        cudaFree(qkv);
        cudaFree(out);
        cudaFree(norms);
        cudaFree(cache);
    }
};

inline float fp8(unsigned b) {
    if ((b & 127) == 127) return std::numeric_limits<float>::quiet_NaN();
    const int exp = int(b / 8) % 16;
    const float mantissa = float(b % 8) + (exp ? 8.f : 0.f);
    return std::ldexp((b & 128) ? -mantissa : mantissa, std::max(exp, 1) - 10);
}

inline std::array<double, D> normalized(const bf* x, const bf* w, unsigned pos, bool rope) {
    double sum = 0;
    for (unsigned j = 0; j < D; ++j) sum += double(float(x[j])) * float(x[j]);
    const double s = 1.0 / std::sqrt(sum / D + 1.e-6);
    std::array<double, D> ref{};
    for (unsigned j = 0; j < D / 2; ++j) {
        const double a = float(x[j]) * s * float(w[j]);
        const double b = float(x[j + D / 2]) * s * float(w[j + D / 2]);
        const double theta = rope ? pos * std::pow(10000., -2. * j / D) : 0.;
        ref[j] = a * std::cos(theta) - b * std::sin(theta);
        ref[j + D / 2] = b * std::cos(theta) + a * std::sin(theta);
    }
    return ref;
}

// Independent dense softmax in double, using actual stored FP8/BF16 inputs.
// This isolates index, mask, tile transpose and split-reduction errors from rounding.
inline int reference(const Context& ctx, bool sliding, const std::vector<uint8_t>& cache,
                     const std::vector<bf>& qkv, const std::vector<bf>& output) {
    std::array<float, 256> lut;
    for (unsigned i = 0; i < 256; ++i) lut[i] = fp8(i);
    for (unsigned row = 0; row < Block; ++row) {
        unsigned first = ctx.begin;
        if (sliding && ctx.pos + row >= Window) first = std::max(first, ctx.pos + row + 1 - Window);
        for (unsigned h = 0; h < Q; ++h) {
            // Cover every query on short contexts. The longer cases probe all rows
            // of one head plus multiple GQA groups on the boundary and middle rows.
            if (ctx.pos - first > 128 && h && !(row == 0 || row == 7 || row == 15)) continue;
            const bf* q = qkv.data() + row * Stride + h * D;
            const unsigned off = h / (Q / KV) * D;
            double sum = 0;
            std::array<double, D> value{};
            for (unsigned j = first; j < ctx.pos + Block; ++j) {
                const bool prefix = j < ctx.pos;
                const uint8_t* kv = prefix ? cache.data() + (sliding ? j % Window : j) * KvRowBytes + off : nullptr;
                const bf* noise = prefix ? nullptr : qkv.data() + (j - ctx.pos) * Stride + H + off;
                double dot = 0;
                for (unsigned c = 0; c < D; ++c)
                    dot += double(float(q[c])) * (prefix ? lut[kv[c]] : float(noise[c]));
                const double w = std::exp(dot / std::sqrt(double(D)));
                sum += w;
                for (unsigned c = 0; c < D; ++c)
                    value[c] += w * (prefix ? lut[kv[W + c]] : float(noise[W + c]));
            }
            for (unsigned c = 0; c < D; ++c) {
                const double ref = value[c] / sum, got = float(output[row * H + h * D + c]);
                // BF16 output rounding plus FP16 rounding of P in P*V.
                if (!(std::abs(got - ref) <= 0.005 * std::abs(ref) + 0.0005)) {
                    std::fprintf(stderr, "[DFlash-2] sliding=%d begin=%u pos=%u row=%u h=%u c=%u got=%g expected=%g\n",
                                 int(sliding), ctx.begin, ctx.pos, row, h, c, got, ref);
                    return 1;
                }
            }
        }
    }
    return 0;
}

// A 100K prefix exercises the full NoPE address range without a quadratic
// reference or model weights. Zero queries make every softmax row uniform.
// The sign boundary is deliberately inside a tile, and partial replays use
// the same 128-way grid with different first and last valid keys.
inline int run_full_100k() {
    constexpr unsigned layer = L - 1, n = 100000, boundary = 50003;
    constexpr size_t offset = size_t(layer) * Window * KvRowBytes;
    Buffers b;
    std::vector<bf> raw(Block * Stride, bf(0.f)), out(Block * H);
    for (unsigned r = 0; r < Block; ++r)
        std::fill_n(raw.data() + r * Stride + H + W, W, bf(16.f));
    CHECK(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking) == cudaSuccess &&
          cudaMalloc(&b.cache, offset + size_t(n) * KvRowBytes) == cudaSuccess &&
          cudaMalloc(&b.qkv, raw.size() * sizeof(bf)) == cudaSuccess &&
          cudaMalloc(&b.norms, 2 * D * sizeof(bf)) == cudaSuccess &&
          cudaMalloc(&b.out, out.size() * sizeof(bf)) == cudaSuccess &&
          cudaMalloc(&b.ctx, sizeof(Context)) == cudaSuccess &&
          cudaMalloc(&b.scratch, AttnScratchFloats * sizeof(float)) == cudaSuccess, "100K attention allocation");
    CHECK(cudaMemsetAsync(b.cache, 0x7f, offset, b.stream) == cudaSuccess &&
          cudaMemsetAsync(b.cache + offset, 0x38, boundary * KvRowBytes, b.stream) == cudaSuccess &&
          cudaMemsetAsync(b.cache + offset + boundary * KvRowBytes, 0xb8, (n - boundary) * KvRowBytes,
                          b.stream) == cudaSuccess &&
          cudaMemsetAsync(b.norms, 0, 2 * D * sizeof(bf), b.stream) == cudaSuccess &&
          cudaMemcpyAsync(b.qkv, raw.data(), raw.size() * sizeof(bf), cudaMemcpyHostToDevice, b.stream)
              == cudaSuccess, "100K attention setup");
    for (const Context ctx : {Context{0, n, 0}, Context{19, n - 7, 0}, Context{201, n - 1, 0}}) {
        CHECK(cudaMemcpyAsync(b.ctx, &ctx, sizeof(ctx), cudaMemcpyHostToDevice, b.stream) == cudaSuccess,
              "100K attention context");
        attention(b.cache, b.qkv, b.norms, b.norms + D, b.out, b.ctx, layer, MaxAttnSplits, b.scratch, b.stream);
        CHECK(cudaMemcpyAsync(out.data(), b.out, out.size() * sizeof(bf), cudaMemcpyDeviceToHost, b.stream)
                  == cudaSuccess && cudaStreamSynchronize(b.stream) == cudaSuccess, "100K attention output");
        const int net = int(boundary - ctx.begin) - int(ctx.pos - boundary) + int(Block * 16);
        const float expected = float(bf(float(net) / float(ctx.pos - ctx.begin + Block)));
        for (auto v : out) CHECK(float(v) == expected, "100K signed prefix plus noncausal noise mean");
    }
    return 0;
}

inline int run_layer(bool sliding) {
    constexpr unsigned base = 7, first = 41;
    const unsigned layer = sliding ? 2 : 4;
    const unsigned layer_base = base + layer * Window;
    const unsigned count = sliding ? Window : 8227;
    const unsigned end = first + count;
    const unsigned splits = fp8_attn_splits(count);
    std::vector<bf> src(count * 2 * W), raw(Block * Stride), qkv(raw.size()), output(Block * H);
    std::vector<uint8_t> cache(size_t(sliding ? Window : end) * KvRowBytes);
    std::array<bf, 2 * D> norms;
    uint32_t rng = 43;
    auto random_bf = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return bf(float(int(rng >> 24) - 128) / 128.f);
    };
    for (auto& x : raw) x = random_bf();
    for (auto& x : src) x = random_bf();
    for (auto& x : norms) x = bf(0.625f + 0.25f * float(random_bf()));

    // Make the row-dependent left-edge mask visible as a large mean shift.
    // Head 0 uses uniform probabilities. Distinct signs detect cutoffs on both sides.
    for (unsigned r = 0; r < Block; ++r) {
        std::fill_n(raw.data() + r * Stride, D, bf(0.f));
        src[r * 2 * W + W + r] = bf(r % 2 ? -320.f : 320.f);
    }

    Buffers b;
    const size_t arena_bytes = layer_base * KvRowBytes + cache.size();
    CHECK(cudaStreamCreateWithFlags(&b.stream, cudaStreamNonBlocking) == cudaSuccess, "DFlash stream");
    CHECK(cudaMalloc(&b.cache, arena_bytes) == cudaSuccess &&
          cudaMalloc(&b.src, src.size() * sizeof(bf)) == cudaSuccess &&
          cudaMalloc(&b.qkv, raw.size() * sizeof(bf)) == cudaSuccess &&
          cudaMalloc(&b.norms, 2 * D * sizeof(bf)) == cudaSuccess &&
          cudaMalloc(&b.out, output.size() * sizeof(bf)) == cudaSuccess &&
          cudaMalloc(&b.ctx, sizeof(Context)) == cudaSuccess &&
          cudaMalloc(&b.scratch, AttnScratchFloats * sizeof(float)) == cudaSuccess, "DFlash attention allocation");
    CHECK(cudaMemsetAsync(b.cache, 0x7f, arena_bytes, b.stream) == cudaSuccess &&
          cudaMemcpyAsync(b.src, src.data(), src.size() * sizeof(bf), cudaMemcpyHostToDevice, b.stream) == cudaSuccess &&
          cudaMemcpyAsync(b.norms, norms.data(), 2 * D * sizeof(bf), cudaMemcpyHostToDevice, b.stream) == cudaSuccess,
          "DFlash KV setup");
    install_kv(b.src, b.norms + D, b.cache, layer_base, first, count, sliding, b.stream);
    CHECK(cudaPeekAtLastError() == cudaSuccess &&
          cudaMemcpyAsync(cache.data(), b.cache + layer_base * KvRowBytes, cache.size(),
                          cudaMemcpyDeviceToHost, b.stream) == cudaSuccess &&
          cudaStreamSynchronize(b.stream) == cudaSuccess, "DFlash install KV");
    for (unsigned r : {0u, 1u, Window - first - 1, Window - first, count - 1}) {
        for (unsigned h = 0; h < KV; ++h) {
            const unsigned pos = first + r;
            const bf* x = src.data() + r * 2 * W + h * D;
            const uint8_t* y = cache.data() + (sliding ? pos % Window : pos) * KvRowBytes + h * D;
            const auto ref = normalized(x, norms.data() + D, pos, sliding);
            for (unsigned c = 0; c < D; ++c) {
                CHECK(std::abs(fp8(y[c]) - ref[c]) <= 0.064 * std::abs(ref[c]) + 0.003, "DFlash context K norm/RoPE");
                CHECK(std::abs(fp8(y[W + c]) - float(x[W + c])) <= 0.063 * std::abs(float(x[W + c])) + 0.001,
                      "DFlash context V packing");
            }
        }
    }

    CHECK(cudaStreamBeginCapture(b.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "DFlash capture");
    attention(b.cache, b.qkv, b.norms, b.norms + D, b.out, b.ctx, layer, splits, b.scratch, b.stream);
    CHECK(cudaStreamEndCapture(b.stream, &b.graph) == cudaSuccess &&
          cudaGraphInstantiate(&b.replay, b.graph, 0) == cudaSuccess, "DFlash graph");
    // Run the longest case first to poison unused split slots on subsequent replays.
    for (const Context ctx : {Context{sliding ? 0u : first, end, base},
                              Context{end - 36, end - 3, base}, Context{end, end, base}}) {
        CHECK(cudaMemcpyAsync(b.ctx, &ctx, sizeof(ctx), cudaMemcpyHostToDevice, b.stream) == cudaSuccess &&
              cudaMemcpyAsync(b.qkv, raw.data(), raw.size() * sizeof(bf), cudaMemcpyHostToDevice, b.stream) == cudaSuccess &&
              cudaGraphLaunch(b.replay, b.stream) == cudaSuccess &&
              cudaMemcpyAsync(qkv.data(), b.qkv, qkv.size() * sizeof(bf), cudaMemcpyDeviceToHost, b.stream) == cudaSuccess &&
              cudaMemcpyAsync(output.data(), b.out, output.size() * sizeof(bf), cudaMemcpyDeviceToHost, b.stream) == cudaSuccess &&
              cudaStreamSynchronize(b.stream) == cudaSuccess, "DFlash attention replay");
        for (unsigned r = 0; r < Block; ++r) {
            for (unsigned h = 0; h < Q + KV; ++h) {
                const unsigned off = r * Stride + h * D;
                const auto ref = normalized(raw.data() + off, norms.data() + (h < Q ? 0 : D), ctx.pos + r, sliding);
                for (unsigned c = 0; c < D; ++c)
                    CHECK(std::abs(float(qkv[off + c]) - ref[c]) <= 0.004 * std::abs(ref[c]) + 0.002,
                          "DFlash noise QK norm/RoPE");
            }
            const unsigned off = r * Stride + H + W;
            CHECK(std::memcmp(raw.data() + off, qkv.data() + off, W * sizeof(bf)) == 0, "DFlash noise V unchanged");
        }
        CHECK(reference(ctx, sliding, cache, qkv, output) == 0, "DFlash split-K attention against dense CPU reference");
        if (!sliding) {
            // The final eight-query path must still consume K and V from
            // every noise row. Restore raw QKV before normalizing again.
            std::vector<bf> shallow(Block * H);
            CHECK(cudaMemcpyAsync(b.qkv, raw.data(), raw.size() * sizeof(bf), cudaMemcpyHostToDevice, b.stream)
                      == cudaSuccess && cudaMemsetAsync(b.out, 0x5a, output.size() * sizeof(bf), b.stream)
                      == cudaSuccess, "reset short final attention");
            attention(b.cache, b.qkv, b.norms, b.norms + D, b.out, b.ctx, layer, splits, b.scratch, b.stream, true);
            CHECK(cudaMemcpyAsync(shallow.data(), b.out, shallow.size() * sizeof(bf), cudaMemcpyDeviceToHost, b.stream)
                      == cudaSuccess && cudaStreamSynchronize(b.stream) == cudaSuccess, "short final attention output");
            CHECK(std::memcmp(shallow.data(), output.data(), 8 * H * sizeof(bf)) == 0,
                  "short final attention matches first eight full results bytewise");
            const auto* tail = reinterpret_cast<const unsigned char*>(shallow.data() + 8 * H);
            CHECK(std::all_of(tail, tail + 8 * H * sizeof(bf), [](unsigned char b) { return b == 0x5a; }),
                  "short final attention preserved unused rows");
        }
    }
    return 0;
}
} // namespace m5_df_attention_test

static int test_m5_df_attention() {
    CHECK(m5_df_attention_test::check_partitions() == 0, "DFlash split coverage");
    CHECK(m5_df_attention_test::run_layer(true) == 0, "DFlash sliding attention");
    CHECK(m5_df_attention_test::run_layer(false) == 0, "DFlash full attention");
    CHECK(m5_df_attention_test::run_full_100k() == 0, "DFlash full attention at 100K");
    std::printf("[DFlash-2] FP8 cache, RoPE, sliding mask, split-K and graph replay PASSED!\n");
    return 0;
}
