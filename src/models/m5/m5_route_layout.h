#pragma once

#include <cstdint>

namespace sparkles::m5 {

// A single scan allocates consecutive route positions (low half) and
// W1/W2 descriptors (high half). At most 96 routes enter this planner.
struct M5RouteSpan {
    unsigned rank, count;

    template<unsigned Warps>
#ifdef __CUDACC__
    __host__ __device__
#endif
    static M5RouteSpan from_masks(const uint32_t (&mask)[Warps], unsigned warp, unsigned lane) {
        M5RouteSpan span{};
#ifdef __CUDA_ARCH__
        #pragma unroll
#endif
        for (unsigned w = 0; w < Warps; ++w) {
            const uint32_t prior = w < warp ? mask[w] : w == warp ? mask[w] & ((1u << lane) - 1u) : 0u;
#ifdef __CUDA_ARCH__
            span.count += __popc(mask[w]);
            span.rank += __popc(prior);
#else
            span.count += __builtin_popcount(mask[w]);
            span.rank += __builtin_popcount(prior);
#endif
        }
        return span;
    }

#ifdef __CUDACC__
    __host__ __device__
#endif
    constexpr unsigned contribution(unsigned capacity) const {
        if (rank || !count) return 0;
        const unsigned tiles = count <= capacity ? 1u : (count + capacity - 1u) / capacity;
        return (tiles << 16) | count;
    }
};

} // namespace sparkles::m5
