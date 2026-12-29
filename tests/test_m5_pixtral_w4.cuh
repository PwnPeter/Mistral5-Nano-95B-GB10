#pragma once
#include "m5_engine_internal.h"
#include "m5_vision.h"
#include <chrono>

// Keep the published Pixtral tower resident even in partial-checkpoint
// microbenchmarks. This exercises the encoder, not end-to-end captioning.
static int load_checkpoint_pixtral(M5Engine* e, const char* target, bool exercise = false) {
    CHECK(e->opts.enable_vision && e->cfg.has_vision_config && !e->opts.vision_fp8, "original Nano Pixtral");
    e->vision = m5_vision_create(target, e->cfg, false);
    CHECK(m5_engine_has_vision(e) && !m5_engine_vision_is_fp8(e), "BF16 Pixtral checkpoint");
    if (!exercise) return 0;
    std::string image = "P6\n448 448\n255\n";
    for (unsigned y = 0; y < 448; ++y) {
        for (unsigned x = 0; x < 448; ++x) {
            image.push_back(char((x ^ y) & 255));
            image.push_back(char((3*x + y) & 255));
            image.push_back(char(((x/28 + y/28) & 1) * 255));
        }
    }
    sparkles::ImageSpanPayload payload{};
    std::string err;
    CHECK(m5_vision_prepare_image_bytes(reinterpret_cast<const uint8_t*>(image.data()), image.size(),
                                       e->cfg, payload, err), err.c_str());
    const unsigned tokens = payload.meta.tok_len;
    CHECK(tokens == 256, "448px Pixtral patch merge");
    const size_t n = size_t(tokens) * e->cfg.hidden_size;
    auto* out = e->alloc_gpu<__nv_bfloat16>(n);
    CHECK(out, "Pixtral output allocation");
    std::vector<uint16_t> ref(n), got(n);
    double cold = 0., warm = 0.;
    for (unsigned pass = 0; pass < 3; ++pass) {
        if (pass == 2) {
            // Same shape, different pixels. Exercise the encoder again with
            // a warm CUDA context and without hitting the embedding cache.
            std::reverse(image.end() - 3 * 448 * 448, image.end());
            payload = {};
            CHECK(m5_vision_prepare_image_bytes(reinterpret_cast<const uint8_t*>(image.data()), image.size(),
                                               e->cfg, payload, err) && payload.meta.tok_len == tokens,
                  "second Pixtral image");
        }
        uint32_t count = 0;
        CHECK(cudaMemsetAsync(out, 0xff, 2*n, e->stream) == cudaSuccess &&
              cudaStreamSynchronize(e->stream) == cudaSuccess, "Pixtral scratch reset");
        const auto start = std::chrono::steady_clock::now();
        CHECK(m5_vision_encode_to_gpu(e->vision, payload, out, &count, e->stream) &&
              cudaStreamSynchronize(e->stream) == cudaSuccess && count == tokens, "Pixtral encode");
        const auto elapsed = std::chrono::steady_clock::now() - start;
        CHECK(cudaMemcpy(got.data(), out, n*2, cudaMemcpyDeviceToHost) == cudaSuccess, "Pixtral embeddings");
        if (pass != 1) {
            (pass ? warm : cold) = std::chrono::duration<double, std::milli>(elapsed).count();
            CHECK(std::none_of(got.begin(), got.end(), [](uint16_t v) { return (v & 0x7f80) == 0x7f80; }) &&
                  std::any_of(got.begin(), got.end(), [](uint16_t v) { return v & 0x7fff; }), "finite Pixtral output");
            if (!pass) ref = got;
            else CHECK(got != ref, "different pixels must change Pixtral embeddings");
        } else {
            CHECK(got == ref && m5_vision_last_encode_ms(e->vision) == 0., "Pixtral cache replay");
        }
    }
    std::printf("[PASS] Native Pixtral 448x448, %u tokens, BF16 cache hit, uncached wall first %.3f ms, warm %.3f ms\n",
                tokens, cold, warm);
    return 0;
}
