#pragma once

#include <cstdint>

namespace hnd::ptx {

// Warp / lane helpers (mirrors `deep_ep/include/deep_ep/common/ptx.cuh`)
__forceinline__ __device__ int get_warp_idx() {
    return __shfl_sync(0xffffffff, static_cast<int>(threadIdx.x) / 32, 0);
}

__forceinline__ __device__ int get_lane_idx() {
    int lane_idx;
    asm volatile("mov.s32 %0, %%laneid;" : "=r"(lane_idx));
    return lane_idx;
}

// Elect exactly one active lane per warp.
// On SM90+ this maps to a single `elect.sync` instruction; otherwise fall back to lane 0.
__forceinline__ __device__ int elect_one_sync() {
#if __CUDA_ARCH__ >= 900
    int pred = 0;
    asm volatile(
        "{\n"
        ".reg .b32 %%rx;\n"
        ".reg .pred %%px;\n"
        "     elect.sync %%rx | %%px, %1;\n"
        "@%%px mov.s32 %0, 1;\n"
        "}\n"
        : "+r"(pred)
        : "r"(0xffffffff));
    return pred;
#else
    return get_lane_idx() == 0;
#endif
}

/**
 * Acquire load at system scope.
 *
 * Needed whenever a kernel consumes a location that the NIC DMA-wrote: the write lands in HBM
 * without going through the SM caches, so a plain load may observe stale data. The completion
 * path here relies on `ncclGin::wait`, which already orders the payload, but this helper is
 * kept for flag/counter polling schemes built on top of the engine.
 */
template <typename dtype_t>
__forceinline__ __device__ dtype_t ld_acquire_sys(const dtype_t* ptr) {
    if constexpr (sizeof(dtype_t) == 4) {
        uint32_t value;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(ptr) : "memory");
        return reinterpret_cast<const dtype_t&>(value);
    } else {
        uint64_t value;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(ptr) : "memory");
        return reinterpret_cast<const dtype_t&>(value);
    }
}

}  // namespace hnd::ptx
