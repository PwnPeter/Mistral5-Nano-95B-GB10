#pragma once

#include "m5_df_kernels.cuh"

namespace m5_df_test {
using namespace m5_df;
using namespace m5_df::detail;

// Small independent probes, with no external model or Python dependencies.
struct Buffers {
    std::vector<void*> allocations;
    template<class T> T* make(size_t count) {
        T* p = nullptr;
        if (cudaMallocManaged(&p, sizeof(T)*count) != cudaSuccess) return nullptr;
        allocations.push_back(p);
        std::memset(static_cast<void*>(p), 0, count*sizeof(T));
        return p;
    }
    ~Buffers() { for (auto p : allocations) cudaFree(p); }
};

static int read_and_convolve() {
    Buffers mem;
    auto* streams = mem.make<bf>(Block*3*H);
    auto* fp32 = mem.make<float>(Block*3*H);
    auto* factors = mem.make<float>(3);
    auto* taps = mem.make<bf>(Block*L*H);
    auto* x = mem.make<bf>(Block*H);
    auto* y = mem.make<bf>(Block*H);
    auto* delta = mem.make<bf>(Block*Delta);
    auto* base = mem.make<bf>(8*H);
    auto* table = mem.make<bf>((Mask+1)*H);
    auto* anchor = mem.make<int32_t>(1);
    auto* gate = mem.make<bf>(Block*2*I);
    auto* product = mem.make<bf>(Block*I);
    CHECK(streams && fp32 && factors && taps && x && y && delta && base && table && anchor &&
          gate && product, "DFlash readout buffers");
    *anchor = 17;
    for (unsigned j = 0; j < H; ++j) {
        table[17*H+j] = bf(3);
        table[Mask*H+j] = bf(5);
    }
    for (unsigned r = 0; r < Block; ++r) {
        for (unsigned j = 0; j < 3*H; ++j) {
            const unsigned k = r*3*H+j;
            fp32[k] = float(2*(r + j/H + j%3));
            streams[k] = bf(fp32[k]);
        }
        for (unsigned j = 0; j < H; ++j) x[r*H+j] = bf(r+1);
        for (unsigned j = 0; j < I; ++j) {
            gate[(2*r)*I+j] = bf(int(j%7)-3);
            gate[(2*r+1)*I+j] = bf(r+1);
        }
        for (unsigned j = 0; j < Delta; ++j) delta[r*Delta+j] = bf((r + j%Groups)%3);
    }
    for (unsigned j = 0; j < 8*H; ++j) base[j] = bf(j/H);
    const dim3 grid(H/256,Block);
    readout<<<dim3(Block,H/256),256>>>(streams, factors, taps + H);
    readout<<<dim3(Block,H/256),256>>>(fp32, factors, taps + 4*H);
    store_tap<<<Block-3,128>>>(x + 3*H, taps + (3*L+2)*H);
    embeddings<<<Block,256>>>(table, anchor, y);
    swiglu<<<dim3(I/256,Block),256>>>(gate, product);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "readout and SwiGLU");
    for (unsigned r = 0; r < Block; ++r) {
        for (unsigned j = 0; j < H; ++j) {
            const unsigned t = r*L*H+j;
            const float wide = float(3*(r+j%3)+3);
            CHECK(float(taps[t+H]) == wide && float(taps[t+4*H]) == wide &&
                  float(taps[t]) == 0, "pre-norm residual tap and row stride");
            CHECK(float(taps[t+2*H]) == (r < 3 ? 0.f : float(r+1)) && float(taps[t+3*H]) == 0,
                  "post-norm gather and nonzero offset");
            CHECK(float(y[r*H+j]) == (r ? 5.f : 3.f), "anchor and mask embeddings");
        }
        for (unsigned j = 0; j < I; ++j) {
            const double a = int(j%7)-3;
            const double ref = a*(r+1)/(1.+std::exp(-a));
            CHECK(std::abs(float(product[r*I+j])-ref) < 0.004*std::abs(ref)+1.e-6, "SwiGLU");
        }
    }
    for (bool post : {false,true}) {
        if (post) grouped_conv<true><<<grid,256>>>(x, delta, base, y);
        else grouped_conv<false><<<grid,256>>>(x, delta, base, y);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "grouped convolution launch");
        for (unsigned r = 0; r < Block; ++r) {
            for (unsigned j = 0; j < H; ++j) {
                float pre = 0.f, add = 0.f;
                const unsigned group = j / 16;
                for (unsigned lag = 0; lag <= r && lag < 4; ++lag) {
                    const unsigned weight = lag+(r+group)%3;
                    pre += float((r+1-lag)*weight);
                    add += float((r+1-lag)*(weight+4));
                }
                CHECK(float(y[r*H+j]) == float(bf(float(bf(pre)) + (post ? add : 0.f))),
                      "causal group, post weights and residual");
            }
        }
    }
    return 0;
}

static int head_and_selector() {
    Buffers mem;
    auto* logits = mem.make<float>(DraftVocab);
    auto* scores = mem.make<float>(FirstPass);
    auto* tmp = mem.make<float>(SecondPass);
    auto* ids = mem.make<int32_t>(FirstPass);
    auto* tmp_ids = mem.make<int32_t>(SecondPass);
    auto* x = mem.make<bf>(H);
    auto* weights = mem.make<bf>(Top*H);
    auto* bytes = mem.make<uint8_t>(Top*H);
    auto* scales = mem.make<uint8_t>(Top*H/32);
    auto* pred = mem.make<bf>(Top*Rank);
    auto* succ = mem.make<bf>(Top*Rank);
    auto* projection = mem.make<bf>(MaxDepth*Rank);
    auto* p = mem.make<DraftParams>(1);
    CHECK(logits && scores && tmp && ids && tmp_ids && x && weights && bytes && scales &&
          pred && succ && projection && p, "DFlash selector buffers");
    for (unsigned i = 0; i < DraftVocab; ++i) logits[i] = float(i%1024);
    logits[DraftVocab-1] = 9000;
    logits[10] = NAN;
    top32(logits, 1, scores, ids, tmp, tmp_ids, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "top-32 reduction");
    CHECK(ids[0] == DraftVocab-1 && scores[0] == 9000, "last tile max");
    for (unsigned j = 1; j < Top; ++j)
        CHECK(ids[j] == int32_t(j*1024-1) && scores[j] == 1023, "stable ties across tiles");
    // Compare every retained ID and full-precision score with an independent
    // CPU sort. Exercise both distinct buckets and ties straddling rank 32.
    std::vector<int32_t> order(V);
    for (unsigned trial = 0; trial < 6; ++trial) {
        uint32_t state = 0x13579bdu + trial;
        for (unsigned i = 0; i < V; ++i) {
            state = state * 1664525u + 1013904223u;
            order[i] = int32_t(i);
            switch (trial) {
                case 0: logits[i] = float(int(state >> 8) - (1 << 23)) / 4096.f; break;
                case 1: logits[i] = 1.f + float(state & 4095u) * 0x1p-23f; break;
                case 2: logits[i] = -1.f - float(state & 4095u) * 0x1p-23f; break;
                case 3: logits[i] = (state & 1u) ? 0.f : -0.f; break;
                case 4: logits[i] = i % 3 == 0 ? NAN : (i % 3 == 1 ? INFINITY : -INFINITY); break;
                default: logits[i] = i >= V - Tile ? -float(state >> 16) : -100000.f; break;
            }
        }
        auto clean = [&](int32_t j) { return std::isfinite(logits[j]) ? logits[j] : -FLT_MAX; };
        std::partial_sort(order.begin(), order.begin() + Top, order.end(), [&](int32_t a, int32_t b) {
            return clean(a) != clean(b) ? clean(a) > clean(b) : a < b;
        });
        top32(logits, 1, scores, ids, tmp, tmp_ids, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "radix selection");
        for (unsigned j = 0; j < Top; ++j)
            CHECK(ids[j] == order[j] && scores[j] == clean(order[j]), "top-32 CPU order mismatch");
        for (bool filtered : {false, true}) {
            top32(logits, 1, scores, ids, tmp, tmp_ids, nullptr, filtered);
            CHECK(cudaDeviceSynchronize() == cudaSuccess, "top-32 strategy comparison");
            for (unsigned j = 0; j < Top; ++j)
                CHECK(ids[j] == order[j] && scores[j] == clean(order[j]), "exact top-32 strategy CPU mismatch");
        }
    }
    for (unsigned j = 0; j < Top; ++j) {
        ids[j] = int32_t(Top-1-j);
        x[j*32+29] = bf(j+1);
        weights[j*H+j*32+29] = bf(2);
        bytes[j*H+j*32+29] = 0x38;
    }
    std::fill_n(scales, Top*H/32, 128);
    refine<false><<<Top/8,256>>>(x, weights, nullptr, ids, scores);
    refine<true><<<Top/8,256>>>(x, bytes, scales, ids, tmp);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "shortlist native heads");
    for (unsigned j = 0; j < Top; ++j)
        CHECK(scores[j] == float(2*(Top-j)) && tmp[j] == scores[j], "BF16 and MXFP8 native rescore");
    p->seq = mem.make<int32_t>(Block);
    p->q = mem.make<float>(7*V);
    p->argmax = mem.make<int32_t>(7);
    p->inv_z = mem.make<float>(7);
    CHECK(p->seq && p->q && p->argmax && p->inv_z, "conditional output buffers");
    for (unsigned d = 0; d < MaxDepth; ++d) {
        for (unsigned j = 0; j < Top; ++j) {
            ids[d*Top+j] = j;
            scores[d*Top+j] = j == 2 ? 1.f : -10.f;
        }
        projection[d*Rank+231] = bf(2);
        p->u[d] = .5f;
    }
    pred[Rank+231] = bf(3);
    pred[2*Rank+231] = bf(3);
    pred[3*Rank+231] = bf(-3);
    succ[3*Rank+231] = bf(3);
    p->anchor = 1;
    p->temperature = 1;
    p->kd = 7;
    cudaStream_t st{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
          cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "capture selector");
    select_path<<<1,Rank,0,st>>>(ids, scores, projection, pred, succ, p);
    CHECK(cudaStreamEndCapture(st, &graph) == cudaSuccess &&
          cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess &&
          cudaGraphLaunch(exec, st) == cudaSuccess &&
          cudaStreamSynchronize(st) == cudaSuccess, "graph selector replay");
    for (unsigned d = 0; d < 7; ++d) {
        const int chosen = d%2 ? 2 : 3;
        CHECK(p->seq[d+1] == chosen && p->argmax[d] == chosen && p->inv_z[d] == 1, "conditional history");
        double mass = 0;
        for (unsigned j = 0; j < V; ++j) {
            const float q = p->q[size_t(d)*V+j];
            CHECK(q >= 0 && (j < Top || q == 0), "zero proposal tail");
            mass += q;
        }
        CHECK(std::abs(mass-1.) < 2.e-6, "normalized conditional");
        const double odds = p->q[d*V+3]/p->q[d*V+2];
        CHECK(std::abs(std::log(odds)-(d%2 ? -29. : 7.)) < 1.e-4, "unscaled bilinear score plus unary");
    }
    p->anchor = 3;
    p->q = nullptr;
    for (unsigned kd : {1u,8u,12u,15u}) {
        p->kd = kd;
        CHECK(cudaGraphLaunch(exec, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess,
              "variable depth replay");
        CHECK(p->seq[0] == 3, "replay updates anchor");
        for (unsigned d = 0; d < MaxDepth; ++d)
            CHECK(p->seq[d+1] == (d < kd ? (d%2 ? 3 : 2) : int(Mask)), "causal path and verifier padding");
    }
    p->kd = 7;
    p->anchor = 1;
    p->tree = true;
    CHECK(cudaGraphLaunch(exec, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess,
          "forked conditional replay");
    constexpr int expected[] = {1, 2, 3, 2, 3, 2, 3, 2};
    CHECK(std::equal(p->seq, p->seq + 8, expected), "alternate predecessor must restart at the runner-up");
    // Joint head: unconditional MTP seed in row 4 (tree) or row 0 (linear), tie-broken by token ID.
    p->mtp_hidden = x;
    p->dmtp_tree = true;
    CHECK(cudaGraphLaunch(exec, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess &&
          p->seq[4] == 2 && p->seq[1] == 3, "joint tree keeps unconditional seed and conditional DF2 root");
    p->tree = p->dmtp_tree = false;
    p->dmtp_seed = true;
    CHECK(cudaGraphLaunch(exec, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess &&
          p->seq[1] == 2 && p->seq[2] == 3, "joint linear conditions on MTP");
    std::swap(ids[1], ids[8]);
    scores[8] = scores[2];
    CHECK(cudaGraphLaunch(exec, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess &&
          p->seq[1] == 1, "joint seed breaks native ties by smallest token ID");
    std::swap(ids[1], ids[8]);
    scores[8] = -10.f;
    p->tree = true;
    p->dmtp_seed = false;
    p->mtp_hidden = nullptr;
    // The MTP root owns the primary path. The ninth entry is the second root DFlash-2 would
    // have used alone, or -1 when it would have forked deeper: the host prices MTP with it.
    auto* root = mem.make<int32_t>(1);
    CHECK(root, "MTP root");
    p->adaptive_fork = p->dmtp_tree = true;
    p->t1_mtp_dev = root;
    const struct { int32_t mtp; float second; int32_t seq[9]; } roots[] = {
        {5,   1.f, {1, 3, 2, 3, 5, 2, 3, 2,  2}},
        {3,   1.f, {1, 3, 2, 2, 3, 2, 3, 2,  2}},
        {5, -10.f, {1, 3, 2, 3, 5, 2, 3, 2, -1}},
    };
    for (const auto& r : roots) {
        *root = r.mtp;
        scores[2] = r.second;
        CHECK(cudaGraphLaunch(exec, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess &&
              std::equal(p->seq, p->seq + 9, r.seq), "DMTP roots, fork and exported runner-up");
    }
    p->adaptive_fork = p->dmtp_tree = false;
    p->t1_mtp_dev = nullptr;
    for (unsigned j = 0; j < Top; ++j) scores[j] = -FLT_MAX;
    CHECK(cudaGraphLaunch(exec, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess &&
          p->seq[4] == 0 && p->seq[1] == 1, "stable top-two when every score is tied");
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(st);
    return 0;
}
} // namespace m5_df_test

static int test_m5_df_kernels() {
    CHECK(m5_df_test::read_and_convolve() == 0, "DFlash-2 wide reads, embeddings, conv and SwiGLU");
    CHECK(m5_df_test::head_and_selector() == 0, "DFlash-2 head and selector");
    std::puts("[PASS] DFlash-2 pre-norm taps, grouped conv, SwiGLU, native rescore, conditional graph");
    return 0;
}
