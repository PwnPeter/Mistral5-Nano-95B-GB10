#pragma once

// Optional, model-backed CUDA-event microbenchmark. Requires no full model
// allocation. Only the shared projections and the read/write parameters of
// checkpoint layer 12 are loaded. All activation and routed inputs are synthetic.
#include "m5_engine_internal.h"

static int bench_m5_native_shared(const char* target) {
    using namespace sparkles::m5;
    using bf = __nv_bfloat16;
    constexpr unsigned H = 3072, I = 4096, N = 8192;
    std::unique_ptr<M5Engine, decltype(&m5_engine_free)> owner(new M5Engine{}, m5_engine_free);
    auto* e = owner.get();
    e->opts.dense_mode = M5_DENSE_FP8;
    M5SafetensorsReader reader;
    std::string err;
    CHECK(m5_load_config_json(target, e->cfg, err) && reader.open(target, err), err.c_str());
    CHECK(cudaStreamCreateWithFlags(&e->stream, cudaStreamNonBlocking) == cudaSuccess, "stream");
    if (target) CHECK(load_checkpoint_pixtral(e, target) == 0, "checkpoint Pixtral");
    auto st = e->stream;
    M5LinearWeight up{}, down{};
    const float *write, *retention, *read;
    const bf* norm;
    CHECK(e->load_linear(reader, "layers.12.shared_experts.w1", I, H, false, up) &&
          e->load_linear(reader, "layers.12.shared_experts.w2", H, I, false, down) &&
          e->upload_bf16(reader, reader.find_lm("layers.12.ffn_norm.weight"), norm) &&
          e->upload_f32(reader, reader.find_lm("layers.12.attention_connection.writer.write_logit"), write) &&
          e->upload_f32(reader, reader.find_lm("layers.12.attention_connection.writer.discount.retention_logit"), retention) &&
          e->upload_f32(reader, reader.find_lm("layers.12.ffn_connection.reader.read_logit"), read), "layer 12");
    CHECK(up.format == M5_WEIGHT_MXFP8 && down.format == M5_WEIGHT_MXFP8 &&
          m5_prefill_register_immutable_wsf(e, up.scale, I, H, false, st) &&
          m5_prefill_register_immutable_wsf(e, down.scale, H, I, false, st), "MXFP8 scales");
    auto* streams = e->alloc_gpu<bf>(N * 3 * H);
    auto* initial = e->alloc_gpu<bf>(N * 3 * H);
    auto* mixer = e->alloc_gpu<bf>(N * H);
    auto* input = e->alloc_gpu<bf>(N * H);
    auto* packed = e->alloc_gpu<uint8_t>(N * 2 * H);
    auto* mid = e->alloc_gpu<bf>(N * I);
    auto* out = e->alloc_gpu<bf>(N * H);
    CHECK(streams && initial && mixer && input && packed && mid && out, "storage");
    std::vector<bf> x(N * 3 * H);
    uint32_t seed = 42;
    for (auto& v : x) {
        seed = seed * 1664525u + 1013904223u;
        v = float(int(seed >> 22) - 512) / 256.f;
    }
    CHECK(cudaMemcpy(initial,x.data(),x.size()*sizeof(bf),cudaMemcpyHostToDevice)==0 &&
          cudaMemcpy(mixer,x.data()+19,N*H*sizeof(bf),cudaMemcpyHostToDevice)==0,"seed");
    const auto& c = e->cfg;
    cudaEvent_t t0{}, t1{};
    CHECK(cudaEventCreate(&t0)==0 && cudaEventCreate(&t1)==0, "events");
    std::puts("Layer 12 shared expert. Columns in microseconds: original, fused norm, both fusions.");
    for (unsigned n : {512u, 2048u, 8192u}) {
        auto body = [&](int mode) {
            if (!mode) {
                launch_wide_write_and_read_rmsnorm(streams, mixer, write, retention, c.wide_max_forget, read, norm,
                    input, nullptr, nullptr, nullptr, n, 3, H, c.rms_norm_eps, false, st);
                launch_linear_bf16_relu2(input, up, mid, n, c.activation_clamp_value, st);
            } else {
                launch_nano_shared_mxfp8(streams, mixer, write, retention, c.wide_max_forget, read, norm, packed,
                                         n, c.rms_norm_eps, st);
                if (!try_launch_linear_bf16_prefill_tc(input, up, mid, n, false, st, c.activation_clamp_value,
                                                        packed, mode == 2)) return false;
            }
            if (mode == 2)
                return try_launch_linear_bf16_prefill_tc(mid, down, out, n, true, st, 0.f,
                                                          reinterpret_cast<uint8_t*>(mid));
            launch_linear_bf16(mid,down,out,n,true,st);
            return cudaPeekAtLastError()==0;
        };
        std::vector<uint16_t> ref(n*H), actual(n*H);
        cudaGraphExec_t exec[3]{};
        auto reset = [&]() {
            return cudaMemcpyAsync(streams,initial,6*n*H,cudaMemcpyDeviceToDevice,st)==0 &&
                   cudaMemcpyAsync(out,mixer,2*n*H,cudaMemcpyDeviceToDevice,st)==0;
        };
        for (int mode=0;mode<3;++mode) {
            CHECK(reset() && body(mode) && cudaStreamSynchronize(st)==0 &&
                  cudaMemcpy(actual.data(),out,2*n*H,cudaMemcpyDeviceToHost)==0,"shared projection");
            if (!mode) ref=actual;
            CHECK(ref == actual && std::any_of(ref.begin(), ref.end(), [](uint16_t v) { return v != 0; }),
                  "native shared output differs");
            cudaGraph_t graph{};
            CHECK(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal)==0 && body(mode) &&
                  cudaStreamEndCapture(st,&graph)==0 && cudaGraphInstantiate(&exec[mode],graph,0)==0, "capture");
            cudaGraphDestroy(graph);
        }
        // Rotate the order to distribute clock drift. The reset is outside
        // the timed interval. Report the median of 21 four-replay means.
        std::array<std::vector<float>,3> times;
        for (int round=0;round<27;++round) {
            for (int j=0;j<3;++j) {
                const int mode=(round+j)%3;
                CHECK(reset() && cudaEventRecord(t0,st)==0, "start");
                for (int rep=0;rep<4;++rep) CHECK(cudaGraphLaunch(exec[mode],st)==0,"replay");
                CHECK(cudaEventRecord(t1,st)==0 && cudaEventSynchronize(t1)==0,"finish");
                float elapsed{};
                CHECK(cudaEventElapsedTime(&elapsed,t0,t1)==0,"duration");
                if(round>=6) times[mode].push_back(elapsed*250.f);
            }
        }
        std::printf("[PASS] Layer 12 synthetic residuals rows=%u bit-exact median_us", n);
        for (int mode=0;mode<3;++mode) {
            std::sort(times[mode].begin(),times[mode].end());
            std::printf(" %.2f",times[mode][10]);
            cudaGraphExecDestroy(exec[mode]);
        }
        std::puts("");
    }
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    m5_prefill_unregister_wsf_owner(e);
    return 0;
}
