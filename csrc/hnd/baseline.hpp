#pragma once

#include <cuda_runtime.h>

namespace hnd {

/**
 * Baseline / helper kernels that do not depend on NCCL at all, so both the GIN engine and the
 * ibverbs engine can use them (and so theibverbs engine remains buildable on systems without
 * NCCL 2.30+).
 */

/**
 * Baseline A: zero-copy gather. SMs read host pinned memory directly over PCIe through the
 * mapped device pointer. This is the strongest competitor to the NIC path -- it also avoids
 * any CPU-side packing -- so the RDMA path must beat it to be worth anything.
 */
void launch_zerocopy_gather(const void* host_mapped_src, void* dst,
                            const int* indices, int num_entries, int entry_bytes,
                            int num_sms, int num_threads,
                            cudaStream_t stream);

/// Build the reference result on device from a device-resident copy of the storage.
void launch_reference_gather(const void* device_src, void* dst,
                             const int* indices, int num_entries, int entry_bytes,
                             cudaStream_t stream);

/**
 * Copy a buffer that a NIC just DMA-wrote, safely.
 *
 * GPUDirect RDMA writes reach HBM through BAR1 without invalidating L2, so a consumer that
 * previously touched the same addresses may otherwise observe stale cache lines. This kernel
 * issues a system-scope fence before reading and uses volatile loads, which makes it correct
 * without resorting to `cudaDeviceSynchronize()` (that would serialize against unrelated
 * compute and defeat the whole point of driving the transfer from the CPU).
 *
 * `num_bytes` must be a multiple of 16.
 */
void launch_consume_after_rdma(const void* src, void* dst, int64_t num_bytes,
                               cudaStream_t stream);

}  // namespace hnd
