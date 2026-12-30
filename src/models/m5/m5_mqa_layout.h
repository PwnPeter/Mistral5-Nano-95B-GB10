#pragma once

// The split output pool stores pairs of rows, each with sixteen heads.
// Sparse causal CTAs own just one half of a slot. The merge always uses
// the logical row, regardless of how many rows the producer computed.
namespace sparkles::m5 {
struct M5MqaSplitLayout {
    static constexpr unsigned Slots = 96;
    static constexpr unsigned Rows = 8;
    static constexpr unsigned Splits = 24;
    static constexpr unsigned Heads = 16;
    static constexpr unsigned Dim = 256;
    static constexpr unsigned Floats = Slots * 2 * Heads * Dim;
    static_assert(Rows * Splits == 2 * Slots);

#ifdef __CUDACC__
    __host__ __device__
#endif
    static constexpr unsigned offset(unsigned row, unsigned head, unsigned split, unsigned splits) {
        const unsigned slot = (row / 2) * splits + split;
        return ((slot * 2 + row % 2) * Heads + head) * Dim;
    }
};
} // namespace sparkles::m5
