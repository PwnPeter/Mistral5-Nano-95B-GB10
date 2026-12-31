#pragma once

// The split output pool stores pairs of rows, each with sixteen heads.
// Sparse causal CTAs own just one half of a slot. The merge always uses
// the logical row, regardless of how many rows the producer computed.
namespace sparkles::m5 {
// DSA indexer prefill launch flags. Bit 0: swizzled grid. Bit 1: L2::evict_first on idx_k, only when a single
// q-row block reads each key tile; with more the later blocks must still find the tile in L2.
constexpr unsigned m5_sdsa_opt_flags(bool l2_opt, bool stream_k, unsigned q_blocks) {
    return (l2_opt && q_blocks > 1u ? 1u : 0u) | (stream_k && q_blocks == 1u ? 2u : 0u);
}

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
