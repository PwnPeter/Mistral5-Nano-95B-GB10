#pragma once
/*
 * GB10 LPDDR5X 2 MiB Physical Page-Kind Sorted VMM Weight Allocator (MIT).
 *
 * On unified-memory LPDDR5X systems (e.g. NVIDIA GB10 / Grace Blackwell UMA),
 * consecutive 2 MiB physical chunks allocated by the OS/driver can land in
 * distinct physical memory controllers / rank groups with measurable streaming
 * bandwidth spread. Mixing mismatched page kinds inside a single large weight
 * tensor degrades streaming decode bandwidth.
 *
 * Design (100% header-only C++17 + CUDA VMM via VmmDriverApi, ZERO -lcuda):
 *   1. Pure-C++ classification & bucket-selection logic (host-testable without CUDA):
 *      - Computes p10 / p50 / p90 latencies across candidate 2 MiB chunks paired
 *        with a fixed 2 MiB anchor chunk.
 *      - Fail-closed gate: disables sorting when spread = 100*(p90-p10)/p10 is
 *        below min_spread_pct (default 4.0%), so flat HBM/GDDR GPUs incur zero
 *        overhead and fall back cleanly to cudaMalloc.
 *      - Assigns each large weight slab (>= 8 MiB) strictly homogeneous 2 MiB
 *        physical chunks from a single kind bucket, alternating buckets across
 *        slabs to balance pool usage.
 *   2. Runtime CUDA VMM allocator (compiled once via SPARKLES_VMM_PAGE_SORT_IMPL):
 *      - Uses VmmDriverApi::instance() (kVmmDriverApiVersion = 12000, zero -lcuda).
 *      - Batches candidate VA mapping & event timing per probe batch (1 stream sync
 *        per batch instead of per page) for sub-second boot overhead.
 *      - Caps transient probe pool (<= 2 GiB) & enforces >= 4 GiB UMA free headroom;
 *        immediately releases every unused cached probe handle via flush_pool()
 *        once weight loading finishes (0 MiB steady-state tax).
 *      - Controlled by SPARKLES_M5_WEIGHT_PAGE_SORT (default ON; 0/false/off or
 *        SPARKLES_DISABLE_VMM=1 disables).
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__CUDACC__) && !defined(M5_CONSENSUS_SUFFIX_HOST_ONLY)
#include "core/vmm_slab.h"
#include <cstdio>
#include <unordered_map>
#endif

namespace sparkles {

struct VmmPageSortStats {
    bool   probed         = false;
    bool   active         = false;
    float  spread_pct     = 0.0f;
    size_t pages_probed   = 0u;
    size_t pages_fast     = 0u;
    size_t pages_slow     = 0u;
    size_t mapped_slabs   = 0u;
    size_t mapped_bytes   = 0u;
    size_t fallback_slabs = 0u;
};

inline bool vmm_weight_page_sort_enabled() noexcept {
    const char* dis = std::getenv("SPARKLES_DISABLE_VMM");
    if (dis && dis[0] != '\0' && std::strcmp(dis, "0") != 0) return false;
    const char* env = std::getenv("SPARKLES_M5_WEIGHT_PAGE_SORT");
    if (!env || env[0] == '\0') return true;
    return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
           std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "off") != 0;
}

inline float vmm_weight_page_sort_min_spread_pct() noexcept {
    const char* env = std::getenv("SPARKLES_M5_WEIGHT_PAGE_SORT_MIN_SPREAD");
    if (!env || env[0] == '\0') return 4.0f;
    char* end = nullptr;
    const float v = std::strtof(env, &end);
    if (end == env || !std::isfinite(v) || v < 0.0f || v > 500.0f) return 4.0f;
    return v;
}

/* Classify candidate page probe timings (milliseconds) into two physical-kind
 * buckets: 0 = fast (<= p50), 1 = slow (> p50).
 * Returns false (fail-closed -> use cudaMalloc) if fewer than 8 valid samples,
 * if 100*(p90 - p10)/p10 < min_spread_pct, or if either bucket is empty. */
inline bool classify_page_latencies(
    const std::vector<float>& ms,
    float min_spread_pct,
    std::vector<uint8_t>& out_kind,
    float& out_spread_pct,
    float* out_p50 = nullptr)
{
    out_kind.clear();
    out_spread_pct = 0.0f;
    if (out_p50) *out_p50 = 0.0f;
    if (ms.size() < 8u) return false;

    std::vector<float> sorted;
    sorted.reserve(ms.size());
    for (float t : ms) {
        if (!std::isfinite(t) || t <= 0.0f) return false;
        sorted.push_back(t);
    }
    std::sort(sorted.begin(), sorted.end());
    const size_t n   = sorted.size();
    const float  p10 = sorted[(n - 1u) * 10u / 100u];
    const float  p50 = sorted[(n - 1u) * 50u / 100u];
    const float  p90 = sorted[(n - 1u) * 90u / 100u];
    if (!(p10 > 0.0f)) return false;

    const float spread = 100.0f * (p90 - p10) / p10;
    out_spread_pct = spread;
    if (out_p50) *out_p50 = p50;
    if (spread < min_spread_pct) return false;

    out_kind.resize(n, 0u);
    size_t n_fast = 0u, n_slow = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (ms[i] <= p50) {
            out_kind[i] = 0u;
            ++n_fast;
        } else {
            out_kind[i] = 1u;
            ++n_slow;
        }
    }
    if (n_fast == 0u || n_slow == 0u) {
        out_kind.clear();
        return false;
    }
    return true;
}

/* Pick a homogeneous bucket (0 = fast, 1 = slow, or -1 if neither can fit need_pages).
 * Alternates buckets across allocations when both qualify so both pools drain evenly
 * without leaving large unused probe remainders. */
inline int pick_weight_page_bucket(
    size_t need_pages,
    size_t fast_avail,
    size_t slow_avail,
    uint32_t& rr_cursor) noexcept
{
    if (need_pages == 0u) return -1;
    const bool fast_ok = (fast_avail >= need_pages);
    const bool slow_ok = (slow_avail >= need_pages);
    if (!fast_ok && !slow_ok) return -1;
    if (fast_ok && !slow_ok) {
        rr_cursor = 1u;
        return 0;
    }
    if (!fast_ok && slow_ok) {
        rr_cursor = 0u;
        return 1;
    }
    const int pick = (int)(rr_cursor & 1u);
    rr_cursor ^= 1u;
    return pick;
}

#if defined(__CUDACC__) && !defined(M5_CONSENSUS_SUFFIX_HOST_ONLY)

class VmmPageKindAllocator {
public:
    static constexpr size_t kPageBytes       = 2ULL << 20;  /* 2 MiB physical chunk */
    static constexpr size_t kMinSlabBytes    = 8ULL << 20;  /* 8 MiB minimum weight slab */
    static constexpr size_t kMaxSlabBytes    = 2ULL << 30;  /* 2 GiB max single sorted slab */
    static constexpr size_t kInitProbePages  = 32u;         /* 64 MiB transient boot probe */
    static constexpr size_t kMaxBatchPages   = 64u;         /* 128 MiB max refill batch */
    static constexpr size_t kMaxPoolPages    = 1024u;       /* 2 GiB transient cached-pool ceiling */
    static constexpr size_t kMinFreeHeadroom = 4ULL << 30;  /* 4 GiB safety margin on UMA */

    VmmPageKindAllocator() = default;
    ~VmmPageKindAllocator() { release_all(); }

    VmmPageKindAllocator(const VmmPageKindAllocator&) = delete;
    VmmPageKindAllocator& operator=(const VmmPageKindAllocator&) = delete;

    bool init(int device, cudaStream_t stream);
    bool alloc_sorted(size_t bytes, void*& out_ptr);
    bool release_ptr(void* ptr);
    void flush_pool();
    void release_all();

    bool                    is_active() const noexcept { return active_; }
    const VmmPageSortStats& stats() const noexcept     { return stats_; }

private:
    struct MappedSlab {
        CUdeviceptr                               va           = 0;
        size_t                                    mapped_bytes = 0u;
        std::vector<CUmemGenericAllocationHandle> handles;
    };

    bool probe_batch(size_t n_pages, bool initial_gate);
    void release_mapped_slab(MappedSlab& s);
    void destroy_probe_resources();

    int                          device_        = 0;
    cudaStream_t                 stream_        = nullptr;
    size_t                       page_bytes_    = kPageBytes;
    bool                         active_        = false;
    bool                         flushed_       = false;
    bool                         anchor_mapped_ = false;
    float                        ref_p50_ms_    = 0.0f;
    uint32_t                     rr_cursor_     = 0u;
    VmmPageSortStats             stats_{};

    /* Transient boot-only probe handles & scratch (released immediately in flush_pool()) */
    CUmemGenericAllocationHandle anchor_handle_ = 0;
    CUdeviceptr                  probe_va_      = 0;
    size_t                       probe_va_size_ = 0u;
    uint32_t*                    d_probe_sink_  = nullptr;
    std::vector<cudaEvent_t>     probe_events_;

    std::vector<CUmemGenericAllocationHandle> pool_[2];
    std::unordered_map<void*, MappedSlab>     live_slabs_;
};

#ifdef SPARKLES_VMM_PAGE_SORT_IMPL

namespace detail {

/* Streaming dual-page micro-probe: 48 CTAs x 256 threads, 2 passes over two 2 MiB pages
 * using 128-bit read-only loads into a 32-bit XOR sink (0 spills, 0 PTX 9.1). */
static __global__ void __launch_bounds__(256) k_vmm_dual_page_probe(
    const uint4* __restrict__ page_a,
    const uint4* __restrict__ page_b,
    uint32_t n_u4,
    uint32_t* __restrict__ sink)
{
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    uint32_t acc = 0u;
    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t i = tid; i < n_u4; i += stride) {
            const uint4 va = __ldg(page_a + i);
            const uint4 vb = __ldg(page_b + i);
            acc ^= (va.x ^ vb.x) ^ (va.y ^ vb.y) ^ (va.z ^ vb.z) ^ (va.w ^ vb.w);
        }
    }
    if (tid == 0u) *sink = acc;
}

} /* namespace detail */

inline void VmmPageKindAllocator::release_mapped_slab(MappedSlab& s) {
    const detail::VmmDriverApi& api = detail::VmmDriverApi::instance();
    if (api.loaded) {
        if (s.va != 0 && s.mapped_bytes > 0u) {
            (void)api.cuMemUnmap(s.va, s.mapped_bytes);
            (void)api.cuMemAddressFree(s.va, s.mapped_bytes);
        }
        for (CUmemGenericAllocationHandle h : s.handles) {
            if (h != 0) (void)api.cuMemRelease(h);
        }
    }
    s.va = 0;
    s.mapped_bytes = 0u;
    s.handles.clear();
}

inline void VmmPageKindAllocator::destroy_probe_resources() {
    const detail::VmmDriverApi& api = detail::VmmDriverApi::instance();
    if (api.loaded) {
        for (int b = 0; b < 2; ++b) {
            for (CUmemGenericAllocationHandle h : pool_[b]) {
                if (h != 0) (void)api.cuMemRelease(h);
            }
            pool_[b].clear();
        }
        if (probe_va_ != 0 && probe_va_size_ > 0u) {
            if (anchor_mapped_) {
                (void)api.cuMemUnmap(probe_va_, page_bytes_);
                anchor_mapped_ = false;
            }
            (void)api.cuMemAddressFree(probe_va_, probe_va_size_);
            probe_va_      = 0;
            probe_va_size_ = 0u;
        }
        if (anchor_handle_ != 0) {
            (void)api.cuMemRelease(anchor_handle_);
            anchor_handle_ = 0;
        }
    }
    if (d_probe_sink_) {
        (void)cudaFree(d_probe_sink_);
        d_probe_sink_ = nullptr;
    }
    for (cudaEvent_t ev : probe_events_) {
        if (ev) (void)cudaEventDestroy(ev);
    }
    probe_events_.clear();
}

inline void VmmPageKindAllocator::flush_pool() {
    flushed_ = true;
    active_  = false;
    destroy_probe_resources();
}

inline void VmmPageKindAllocator::release_all() {
    destroy_probe_resources();
    for (auto& kv : live_slabs_) {
        release_mapped_slab(kv.second);
    }
    live_slabs_.clear();
    active_  = false;
    flushed_ = true;
}

inline bool VmmPageKindAllocator::probe_batch(size_t n_pages, bool initial_gate) {
    const detail::VmmDriverApi& api = detail::VmmDriverApi::instance();
    if (!api.loaded || !anchor_mapped_ || probe_va_ == 0 || !d_probe_sink_) {
        return false;
    }
    if (n_pages == 0u) return true;
    const size_t cur_pool = pool_[0].size() + pool_[1].size();
    if (cur_pool >= kMaxPoolPages) return false;
    n_pages = std::min(n_pages, std::min(kMaxBatchPages, kMaxPoolPages - cur_pool));
    if (probe_events_.size() < n_pages + 1u) return false;

    size_t free_b = 0u, total_b = 0u;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
        free_b < kMinFreeHeadroom + (n_pages + 2u) * page_bytes_) {
        return false;
    }

    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = device_;

    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id   = device_;
    access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    std::vector<CUmemGenericAllocationHandle> cands;
    cands.reserve(n_pages);
    for (size_t i = 0u; i < n_pages; ++i) {
        CUmemGenericAllocationHandle h = 0;
        if (api.cuMemCreate(&h, page_bytes_, &prop, 0) != CUDA_SUCCESS || h == 0) {
            for (CUmemGenericAllocationHandle oh : cands) (void)api.cuMemRelease(oh);
            return false;
        }
        cands.push_back(h);
    }

    const CUdeviceptr cand_base = probe_va_ + page_bytes_;
    size_t mapped_cnt = 0u;
    bool ok = true;
    for (size_t i = 0u; i < n_pages; ++i) {
        if (api.cuMemMap(cand_base + i * page_bytes_, page_bytes_, 0, cands[i], 0) != CUDA_SUCCESS) {
            ok = false;
            break;
        }
        ++mapped_cnt;
    }
    if (ok && api.cuMemSetAccess(cand_base, n_pages * page_bytes_, &access, 1u) != CUDA_SUCCESS) {
        ok = false;
    }
    if (ok && cudaMemsetAsync(reinterpret_cast<void*>(cand_base), 0, n_pages * page_bytes_, stream_) != cudaSuccess) {
        ok = false;
    }

    const uint32_t n_u4 = (uint32_t)(page_bytes_ / sizeof(uint4));
    if (ok) {
        /* Warmup pass on initial batch to stabilize clocks before timed measurements. */
        if (initial_gate) {
            detail::k_vmm_dual_page_probe<<<48u, 256u, 0, stream_>>>(
                reinterpret_cast<const uint4*>(probe_va_),
                reinterpret_cast<const uint4*>(cand_base),
                n_u4, d_probe_sink_);
        }
        if (cudaEventRecord(probe_events_[0], stream_) != cudaSuccess) ok = false;
        for (size_t i = 0u; ok && i < n_pages; ++i) {
            const CUdeviceptr cva = cand_base + i * page_bytes_;
            detail::k_vmm_dual_page_probe<<<48u, 256u, 0, stream_>>>(
                reinterpret_cast<const uint4*>(probe_va_),
                reinterpret_cast<const uint4*>(cva),
                n_u4, d_probe_sink_);
            if (cudaEventRecord(probe_events_[i + 1u], stream_) != cudaSuccess) ok = false;
        }
        if (ok && cudaStreamSynchronize(stream_) != cudaSuccess) ok = false;
    }

    std::vector<float> timings(n_pages, 0.0f);
    for (size_t i = 0u; ok && i < n_pages; ++i) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, probe_events_[i], probe_events_[i + 1u]) != cudaSuccess ||
            !std::isfinite(ms) || ms <= 0.0f) {
            ok = false;
            break;
        }
        timings[i] = ms;
    }

    if (mapped_cnt > 0u) {
        (void)api.cuMemUnmap(cand_base, mapped_cnt * page_bytes_);
    }

    if (!ok) {
        for (CUmemGenericAllocationHandle h : cands) (void)api.cuMemRelease(h);
        return false;
    }

    stats_.pages_probed += n_pages;
    if (initial_gate) {
        std::vector<uint8_t> kinds;
        float spread = 0.0f;
        float p50    = 0.0f;
        const float min_spread = vmm_weight_page_sort_min_spread_pct();
        const bool pass = classify_page_latencies(timings, min_spread, kinds, spread, &p50);
        stats_.spread_pct = spread;
        if (!pass) {
            for (CUmemGenericAllocationHandle h : cands) (void)api.cuMemRelease(h);
            return false;
        }
        ref_p50_ms_ = p50;
        for (size_t i = 0u; i < n_pages; ++i) {
            const uint8_t b = kinds[i];
            pool_[b].push_back(cands[i]);
            if (b == 0u) ++stats_.pages_fast;
            else         ++stats_.pages_slow;
        }
        return true;
    }

    /* Subsequent refill batches classify directly against the calibrated boot median. */
    for (size_t i = 0u; i < n_pages; ++i) {
        const uint8_t b = (timings[i] <= ref_p50_ms_) ? 0u : 1u;
        pool_[b].push_back(cands[i]);
        if (b == 0u) ++stats_.pages_fast;
        else         ++stats_.pages_slow;
    }
    return true;
}

inline bool VmmPageKindAllocator::init(int device, cudaStream_t stream) {
    release_all();
    flushed_ = false;
    device_  = device;
    stream_  = stream;
    stats_   = VmmPageSortStats{};

    if (!vmm_weight_page_sort_enabled()) return false;
    if (!detail::vmm_ensure_device_ctx(device)) return false;

    const detail::VmmDriverApi& api = detail::VmmDriverApi::instance();
    if (!api.loaded) return false;

    CUdevice cu_dev = 0;
    int supported = 0;
    if (api.cuDeviceGet(&cu_dev, device) != CUDA_SUCCESS ||
        api.cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev) != CUDA_SUCCESS ||
        supported == 0) {
        return false;
    }

    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = device;

    size_t gran = 0u;
    if (api.cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
        gran == 0u || gran > kPageBytes || (kPageBytes % gran) != 0u) {
        return false;
    }
    page_bytes_ = kPageBytes;

    size_t free_b = 0u, total_b = 0u;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
        free_b < kMinFreeHeadroom + (kInitProbePages + 4u) * page_bytes_) {
        return false;
    }

    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id   = device;
    access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    const size_t va_bytes = (1u + kMaxBatchPages) * page_bytes_;
    if (api.cuMemAddressReserve(&probe_va_, va_bytes, page_bytes_, 0, 0) != CUDA_SUCCESS || probe_va_ == 0) {
        destroy_probe_resources();
        return false;
    }
    probe_va_size_ = va_bytes;

    if (api.cuMemCreate(&anchor_handle_, page_bytes_, &prop, 0) != CUDA_SUCCESS || anchor_handle_ == 0 ||
        api.cuMemMap(probe_va_, page_bytes_, 0, anchor_handle_, 0) != CUDA_SUCCESS) {
        destroy_probe_resources();
        return false;
    }
    anchor_mapped_ = true;

    if (api.cuMemSetAccess(probe_va_, page_bytes_, &access, 1u) != CUDA_SUCCESS ||
        cudaMalloc(&d_probe_sink_, sizeof(uint32_t)) != cudaSuccess ||
        cudaMemsetAsync(reinterpret_cast<void*>(probe_va_), 0, page_bytes_, stream_) != cudaSuccess) {
        destroy_probe_resources();
        return false;
    }

    probe_events_.resize(kMaxBatchPages + 1u, nullptr);
    for (size_t i = 0u; i < probe_events_.size(); ++i) {
        if (cudaEventCreate(&probe_events_[i]) != cudaSuccess) {
            destroy_probe_resources();
            return false;
        }
    }

    stats_.probed = true;
    if (!probe_batch(kInitProbePages, /*initial_gate=*/true)) {
        destroy_probe_resources();
        active_ = false;
        return false;
    }

    active_       = true;
    stats_.active = true;
    return true;
}

inline bool VmmPageKindAllocator::alloc_sorted(size_t bytes, void*& out_ptr) {
    out_ptr = nullptr;
    if (!active_ || flushed_ || bytes < kMinSlabBytes || bytes > kMaxSlabBytes) return false;

    const detail::VmmDriverApi& api = detail::VmmDriverApi::instance();
    if (!api.loaded) return false;

    const size_t aligned = detail::vmm_align_up(bytes, page_bytes_);
    const size_t n_pages = aligned / page_bytes_;
    if (n_pages > kMaxPoolPages) {
        ++stats_.fallback_slabs;
        return false;
    }

    const size_t max_tries = std::min<size_t>(24u, (n_pages + 15u) / 16u + 4u);
    for (size_t tries = 0u; tries < max_tries; ++tries) {
        if (pool_[0].size() >= n_pages || pool_[1].size() >= n_pages) break;
        const size_t deficit = n_pages - std::max(pool_[0].size(), pool_[1].size());
        const size_t want    = std::min(kMaxBatchPages, std::max<size_t>(16u, deficit * 2u));
        if (!probe_batch(want, /*initial_gate=*/false)) break;
    }

    const int bucket = pick_weight_page_bucket(n_pages, pool_[0].size(), pool_[1].size(), rr_cursor_);
    if (bucket < 0) {
        ++stats_.fallback_slabs;
        return false;
    }

    CUdeviceptr va = 0;
    if (api.cuMemAddressReserve(&va, aligned, page_bytes_, 0, 0) != CUDA_SUCCESS || va == 0) {
        ++stats_.fallback_slabs;
        return false;
    }

    MappedSlab slab{};
    slab.va           = va;
    slab.mapped_bytes = aligned;
    slab.handles.reserve(n_pages);

    std::vector<CUmemGenericAllocationHandle>& src_pool = pool_[bucket];
    size_t mapped_cnt = 0u;
    bool   ok         = true;
    for (size_t i = 0u; i < n_pages; ++i) {
        CUmemGenericAllocationHandle h = src_pool.back();
        src_pool.pop_back();
        slab.handles.push_back(h);
        if (api.cuMemMap(va + i * page_bytes_, page_bytes_, 0, h, 0) != CUDA_SUCCESS) {
            ok = false;
            break;
        }
        ++mapped_cnt;
    }

    if (ok) {
        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id   = device_;
        access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (api.cuMemSetAccess(va, aligned, &access, 1u) != CUDA_SUCCESS) {
            ok = false;
        }
    }

    if (!ok) {
        if (mapped_cnt > 0u) (void)api.cuMemUnmap(va, mapped_cnt * page_bytes_);
        (void)api.cuMemAddressFree(va, aligned);
        for (CUmemGenericAllocationHandle h : slab.handles) src_pool.push_back(h);
        ++stats_.fallback_slabs;
        return false;
    }

    void* ptr = reinterpret_cast<void*>(va);
    live_slabs_.emplace(ptr, std::move(slab));
    ++stats_.mapped_slabs;
    stats_.mapped_bytes += aligned;
    out_ptr = ptr;
    return true;
}

inline bool VmmPageKindAllocator::release_ptr(void* ptr) {
    if (!ptr) return false;
    auto it = live_slabs_.find(ptr);
    if (it == live_slabs_.end()) return false;
    release_mapped_slab(it->second);
    live_slabs_.erase(it);
    return true;
}

#endif /* SPARKLES_VMM_PAGE_SORT_IMPL */
#endif /* __CUDACC__ && !M5_CONSENSUS_SUFFIX_HOST_ONLY */

} /* namespace sparkles */
