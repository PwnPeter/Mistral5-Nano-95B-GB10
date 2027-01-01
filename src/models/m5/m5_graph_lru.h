#pragma once
/*
 * Optional LRU eviction policy for captured M5 decode / verify CUDA Graphs
 * (SPARKLES_M5_GRAPH_CACHE_MAX; 0 = unlimited default, values 1..31 clamped to 32).
 *
 * Pure C++17 header (zero CUDA dependency) so host tests verify eviction order,
 * capacity bounds, and re-capture tracking offline.
 *
 * Inspired by MiaAI-Lab/NemoChonk-Engine PR #116 (Apache License, Version 2.0).
 */

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>

namespace sparkles {
namespace m5 {

enum class M5GraphKind : uint8_t {
    DecodeFull    = 0u,
    DecodeQ2      = 1u,
    DecodeStoch   = 2u,
    VerifyFull    = 3u,
    VerifyQ2      = 4u,
    VerifyStoch   = 5u,
    VerifyDf      = 6u,
    VerifyBigJump = 7u,
};

struct M5GraphKey {
    M5GraphKind kind = M5GraphKind::DecodeFull;
    uint8_t     mode = 0u; /* 0 = dense, 1 = sparse */
    uint8_t     b    = 0u; /* batch size or slot index */
    uint8_t     k    = 0u; /* verify width (0 for decode / df / bigjump) */

    static constexpr uint32_t pack(M5GraphKind kind, uint8_t mode, uint8_t b, uint8_t k = 0u) noexcept {
        return (static_cast<uint32_t>(kind) << 24) |
               (static_cast<uint32_t>(mode) << 16) |
               (static_cast<uint32_t>(b)    << 8)  |
               static_cast<uint32_t>(k);
    }

    static constexpr M5GraphKey unpack(uint32_t raw) noexcept {
        return M5GraphKey{
            static_cast<M5GraphKind>((raw >> 24) & 0xFFu),
            static_cast<uint8_t>((raw >> 16) & 0xFFu),
            static_cast<uint8_t>((raw >> 8)  & 0xFFu),
            static_cast<uint8_t>(raw & 0xFFu),
        };
    }
};

class M5GraphLru {
public:
    static constexpr long kMinPositiveCap = 32L;

    /* Parse SPARKLES_M5_GRAPH_CACHE_MAX: 0 / unset / <=0 means unlimited; 1..31 clamps to 32. */
    static long parse_max_keep(const char* env_val) noexcept {
        if (!env_val || env_val[0] == '\0') return 0L;
        char* end = nullptr;
        const long v = std::strtol(env_val, &end, 10);
        if (end == env_val || v <= 0L) return 0L;
        return (v < kMinPositiveCap) ? kMinPositiveCap : v;
    }

    /* Number of graphs to evict so (kept + incoming) <= max_keep (max_keep <= 0: unlimited). */
    static size_t excess(size_t kept, size_t incoming, long max_keep) noexcept {
        if (max_keep <= 0L) return 0u;
        const size_t cap = static_cast<size_t>(max_keep);
        if (kept + incoming <= cap) return 0u;
        const size_t over = kept + incoming - cap;
        return (over < kept) ? over : kept;
    }

    /* Register a newly captured graph with tick=0 (oldest until launched) or current tick. */
    void register_key(uint32_t key, bool mark_used = false) {
        last_[key] = mark_used ? ++tick_ : 0ull;
    }

    void touch(uint32_t key) {
        last_[key] = ++tick_;
    }

    void forget(uint32_t key) {
        last_.erase(key);
    }

    void clear() {
        last_.clear();
        tick_ = 0ull;
    }

    size_t tracked_count() const noexcept { return last_.size(); }

    uint64_t last_tick(uint32_t key) const {
        const auto it = last_.find(key);
        return (it == last_.end()) ? 0ull : it->second;
    }

    /* Pick the least-recently-used tracked graph (deterministic smallest-key tie-break). */
    bool pick_victim(uint32_t& out_key) const {
        if (last_.empty()) return false;
        bool     found     = false;
        uint32_t best_key  = 0u;
        uint64_t best_tick = ~0ull;
        for (const auto& kv : last_) {
            if (!found || kv.second < best_tick || (kv.second == best_tick && kv.first < best_key)) {
                found     = true;
                best_key  = kv.first;
                best_tick = kv.second;
            }
        }
        if (found) out_key = best_key;
        return found;
    }

private:
    std::unordered_map<uint32_t, uint64_t> last_;
    uint64_t                               tick_ = 0ull;
};

} /* namespace m5 */
} /* namespace sparkles */
