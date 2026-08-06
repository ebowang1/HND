#include "baseline.hpp"
#include "common.hpp"
#include "ptx.cuh"

namespace hnd {

namespace {

/**
 * One warp copies one entry, moving `sizeof(Vec)` bytes per lane per round.
 *
 * `Vec` is `int4` when the entry size is a multiple of 16 bytes, which is the case worth
 * optimizing (a 1 KB entry is 64 x int4, i.e. 2 rounds per warp). Entry sizes that are only
 * 4-byte aligned -- 276 B, say -- fall back to `uint32_t`: lanes still read consecutive words,
 * so a round coalesces into one 128-byte transaction instead of 512.
 *
 * NOTES: the payload load is a plain `ld.global`, deliberately not `__ldg` / `ld.global.nc`.
 * The source may live in host DDR behind a mapped pointer, where the read-only data path is
 * not a safe assumption.
 */
template <typename Vec>
__global__ void gather_copy_kernel(const Vec* src, Vec* dst,
                                   const int* __restrict__ indices,
                                   const int num_entries, const int num_vecs_per_entry) {
    const auto num_warps = static_cast<int>(blockDim.x) / 32;
    const auto warp_idx = ptx::get_warp_idx();
    const auto lane_idx = ptx::get_lane_idx();
    const auto global_warp_idx = static_cast<int>(blockIdx.x) * num_warps + warp_idx;
    const auto num_global_warps = static_cast<int>(gridDim.x) * num_warps;

    for (int i = global_warp_idx; i < num_entries; i += num_global_warps) {
        const auto src_entry_idx = __ldg(indices + i);
        const auto* src_ptr = src + static_cast<int64_t>(src_entry_idx) * num_vecs_per_entry;
        auto* dst_ptr = dst + static_cast<int64_t>(i) * num_vecs_per_entry;

        for (int j = lane_idx; j < num_vecs_per_entry; j += 32)
            dst_ptr[j] = src_ptr[j];
    }
}

/**
 * Pick the widest access type the entry size allows and launch.
 *
 * Kept in one place so the zero-copy baseline and the on-device reference gather cannot drift
 * apart -- they must agree byte for byte, since one validates the other.
 */
void dispatch_gather_copy(const void* src, void* dst, const int* indices,
                          const int num_entries, const int entry_bytes,
                          const int num_blocks, const int num_threads,
                          const cudaStream_t stream) {
    if (entry_bytes % static_cast<int>(sizeof(int4)) == 0) {
        gather_copy_kernel<int4><<<num_blocks, num_threads, 0, stream>>>(
            static_cast<const int4*>(src), static_cast<int4*>(dst),
            indices, num_entries, entry_bytes / static_cast<int>(sizeof(int4)));
    } else {
        HND_HOST_ASSERT_MSG(entry_bytes % static_cast<int>(sizeof(uint32_t)) == 0,
                            "entry_bytes must be at least 4-byte aligned");
        gather_copy_kernel<uint32_t><<<num_blocks, num_threads, 0, stream>>>(
            static_cast<const uint32_t*>(src), static_cast<uint32_t*>(dst),
            indices, num_entries, entry_bytes / static_cast<int>(sizeof(uint32_t)));
    }
    CUDA_CHECK(cudaGetLastError());
}

/**
 * Read a region the NIC wrote via GPUDirect RDMA.
 *
 * The `fence.acq_rel.sys` makes prior system-scope writes (the NIC's DMA) visible to this
 * thread and drops stale L2 lines for those addresses; the volatile load then keeps the
 * compiler from reusing anything held in registers or L1.
 */
__global__ void consume_after_rdma_kernel(const int4* src, int4* dst, const int64_t num_vecs) {
    asm volatile("fence.acq_rel.sys;" ::: "memory");

    const auto stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (auto i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < num_vecs; i += stride) {
        int4 v;
        asm volatile("ld.volatile.global.v4.s32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(src + i));
        dst[i] = v;
    }
}

/// Same, for a byte count that is not a multiple of 16.
__global__ void consume_after_rdma_kernel_u32(const uint32_t* src, uint32_t* dst,
                                              const int64_t num_words) {
    asm volatile("fence.acq_rel.sys;" ::: "memory");

    const auto stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (auto i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < num_words; i += stride) {
        uint32_t v;
        asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(src + i));
        dst[i] = v;
    }
}

}  // namespace

void launch_consume_after_rdma(const void* src, void* dst, const int64_t num_bytes,
                               const cudaStream_t stream) {
    if (num_bytes == 0)
        return;

    constexpr int kNumThreads = 256;
    if (num_bytes % static_cast<int64_t>(sizeof(int4)) == 0) {
        const auto num_vecs = num_bytes / static_cast<int64_t>(sizeof(int4));
        const auto num_blocks = static_cast<int>(std::min<int64_t>(
            1024, (num_vecs + kNumThreads - 1) / kNumThreads));
        consume_after_rdma_kernel<<<num_blocks, kNumThreads, 0, stream>>>(
            static_cast<const int4*>(src), static_cast<int4*>(dst), num_vecs);
    } else {
        HND_HOST_ASSERT_MSG(num_bytes % static_cast<int64_t>(sizeof(uint32_t)) == 0,
                            "the received byte count must be at least 4-byte aligned");
        const auto num_words = num_bytes / static_cast<int64_t>(sizeof(uint32_t));
        const auto num_blocks = static_cast<int>(std::min<int64_t>(
            1024, (num_words + kNumThreads - 1) / kNumThreads));
        consume_after_rdma_kernel_u32<<<num_blocks, kNumThreads, 0, stream>>>(
            static_cast<const uint32_t*>(src), static_cast<uint32_t*>(dst), num_words);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_zerocopy_gather(const void* host_mapped_src, void* dst,
                            const int* indices, const int num_entries, const int entry_bytes,
                            const int num_sms, const int num_threads,
                            const cudaStream_t stream) {
    HND_HOST_ASSERT(num_sms > 0 and num_threads >= 32 and num_threads % 32 == 0);
    if (num_entries == 0)
        return;

    dispatch_gather_copy(host_mapped_src, dst, indices, num_entries, entry_bytes,
                         num_sms, num_threads, stream);
}

void launch_reference_gather(const void* device_src, void* dst,
                             const int* indices, const int num_entries, const int entry_bytes,
                             const cudaStream_t stream) {
    if (num_entries == 0)
        return;

    constexpr int kNumThreads = 256;
    constexpr int kNumWarpsPerBlock = kNumThreads / 32;
    const auto num_blocks = (num_entries + kNumWarpsPerBlock - 1) / kNumWarpsPerBlock;
    dispatch_gather_copy(device_src, dst, indices, num_entries, entry_bytes,
                         num_blocks, kNumThreads, stream);
}

}  // namespace hnd
