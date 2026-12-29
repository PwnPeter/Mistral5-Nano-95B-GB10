#pragma once
#include <random>

// Verify B independent sequences with K adjacent queries per slot. The
// previous paired kernel is the bytewise reference for both new paths.
namespace batched_w6 {
using namespace sparkles::m5;
using causal_test::Buffer;
using bf = __nv_bfloat16;

static int compare(bool bench = false) {
    M5CausalScope batch(false);
    constexpr unsigned max_b = 8, max_k = 4, max_rows = max_b*max_k;
    constexpr unsigned D = 256, H = 16, Q = H*D, top = 2048, N = 4352, pages = N/16;
    constexpr unsigned max_pages = 100352/16;
    Buffer<bf> q(max_rows*Q), out(max_rows*Q), ref(max_rows*Q);
    Buffer<uint8_t> k(max_b*N*D), v(max_b*N*D);
    Buffer<float> ks(max_b*N*8), vs(max_b*N*8);
    Buffer<int32_t> pt(max_b*max_pages), ids(max_rows*top), counts(max_rows);
    Buffer<uint32_t> slots(max_rows), lengths(max_rows);
    std::mt19937 gen(60512);
    for (auto& f : q.host) f = (int(gen()%8193) - 4096) / 4096.f;
    for (auto* p : {&k,&v}) for (auto& z : p->host) z = uint8_t(gen() & 0xbu) | uint8_t(gen() & 0xb0u);
    for (auto* p : {&ks,&vs}) for (auto& z : p->host) z = float(1+gen()%512)/512;
    for (unsigned s = 0; s < max_b; ++s)
        for (unsigned j = 0; j < max_pages; ++j)
            pt.host[s*max_pages+j] = s*pages + (pages - 1 - j%pages);
    cudaStream_t st{};
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "MQA stream");
    // A pageable host-to-device copy may return after staging. Put all
    // uploads on the same stream as the two kernels that consume them.
    auto upload = [&](auto& data) {
        return cudaMemcpyAsync(data.p, data.host.data(), data.bytes(), cudaMemcpyHostToDevice, st) == cudaSuccess;
    };
    CHECK(upload(q) && upload(k) && upload(v) && upload(ks) && upload(vs) && upload(pt), "batched KV");
    for (unsigned B : {2u,4u,8u}) for (unsigned width : {2u,3u,4u}) {
        const unsigned rows = B*width;
        for (unsigned pattern = 0; pattern < 7; ++pattern) {
            const bool sparse = pattern >= 2;
            for (unsigned t = 0; t < rows; ++t) {
                const unsigned s = t/width;
                slots.host[t] = B - 1 - s;
                lengths.host[t] = (pattern == 0 ? 23u : pattern == 1 ? 1513u :
                                   pattern == 5 ? 100000u : 4256u) + t;
                if (pattern == 6) lengths.host[t] = top + (t & 1u);
                counts.host[t] = pattern == 4 ? 1 + (t*513 % top) : top;
                for (unsigned j = 0; j < top; ++j) {
                    const unsigned offset = pattern == 3 ? (t&1u) :
                                            pattern == 5 ? ((j+t)%3 == 0) : 0u;
                    ids.host[t*top+j] = pattern == 6 ? j : (pattern == 5 ? 95000 : 0) + 2*j + offset;
                }
            }
            CHECK(upload(slots) && upload(lengths) && upload(ids) && upload(counts), "slot metadata");
            auto launch = [&](bool fast) {
                launch_nope_mqa_decode_batch(q.p, k.p, v.p, ks.p, vs.p, pt.p, slots.p, lengths.p,
                    sparse ? ids.p : nullptr, sparse ? counts.p : nullptr, fast ? out.p : ref.p,
                    rows, max_pages, H, D, 16, top, 1.f/16, true, st, fast ? width : 1);
            };
            launch(false);
            launch(true);
            CHECK(cudaStreamSynchronize(st) == cudaSuccess && out.read() && ref.read(), "paired readback");
            if (std::memcmp(ref.host.data(), out.host.data(), size_t(rows)*Q*sizeof(bf))) {
                std::fprintf(stderr, "batched MQA parity failed B=%u K=%u pattern=%u\n", B, width, pattern);
                return 1;
            }
            if (pattern == 5) {
                // All other slots now point at an unrelated cache. No bit
                // of the first slot's answers should move.
                std::fill(slots.host.begin()+width, slots.host.end(), 0u);
                CHECK(upload(slots), "change partners");
                launch(true);
                CHECK(cudaStreamSynchronize(st) == cudaSuccess && out.read() &&
                      !std::memcmp(ref.host.data(),out.host.data(),size_t(width)*Q*2), "slot isolation");
                for (unsigned i = 0; i < rows; ++i) slots.host[i] = B - 1 - i/width;
                CHECK(upload(slots), "restore partners");
            }
            if (bench && (pattern == 1 || pattern == 5)) {
                cudaEvent_t start, end;
                CHECK(cudaEventCreate(&start) == cudaSuccess && cudaEventCreate(&end) == cudaSuccess, "MQA timers");
                for (bool fast : {false,true,true,false}) {
                    CHECK(cudaEventRecord(start, st) == cudaSuccess, "MQA timer start");
                    for (int rep = 0; rep < 101; ++rep) launch(fast);
                    float ms = 0.f;
                    CHECK(cudaEventRecord(end, st) == cudaSuccess && cudaEventSynchronize(end) == cudaSuccess &&
                          cudaEventElapsedTime(&ms, start, end) == cudaSuccess, "MQA timer end");
                    std::printf("[BENCH] synthetic MQA B=%u K=%u sparse=%u grouped=%u mean=%.3f us\n",
                                B,width,sparse,fast,ms*1000/101);
                }
                cudaEventDestroy(start);
                cudaEventDestroy(end);
            }
        }
    }
    cudaStreamDestroy(st);
    std::puts("[PASS] paired MQA B=2/4/8 K=2/3/4, dense, disjoint, identical, skewed and mixed sparse lists, slot isolation");
    return 0;
}
} // namespace batched_w6
