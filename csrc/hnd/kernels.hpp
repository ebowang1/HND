#pragma once

#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>

#include "baseline.hpp"

namespace hnd {

/**
 * Issue the discrete RDMA READ gather: for every `i`, fetch `entry_bytes` from
 * `src_window[src_base_offset + indices[i] * entry_bytes]` (host DDR) into
 * `dst_window[dst_base_offset + i * entry_bytes]` (GPU HBM).
 *
 * Grid is `[num_qps]`: one CTA owns one GIN context (QP) exclusively, matching
 * `NCCL_GIN_RESOURCE_SHARING_CTA`. Each warp issues messages with a single elected lane.
 *
 * @param fused  if `true`, the kernel also rings the doorbell *and* blocks until all
 *               reads complete, saving one kernel launch (~3-4 us). Use this for the
 *               latency-critical path. If `false`, per-QP request handles are written to
 *               `requests` and the caller must later run `launch_gather_wait`.
 * @param coalesce if `true`, each warp owns a contiguous index range and merges runs of
 *               consecutive indices into single larger messages.
 */
void launch_gather_issue(const ncclDevComm_t& dev_comm,
                         const ncclWindow_t& src_window, int64_t src_base_offset,
                         const ncclWindow_t& dst_window, int64_t dst_base_offset,
                         const int* indices, int num_entries, int entry_bytes,
                         int src_rank_idx,
                         ncclGinRequest_t* requests,
                         int num_qps, int num_threads,
                         bool fused, bool coalesce,
                         cudaStream_t stream);

/// Block until every request handle produced by `launch_gather_issue` has completed.
void launch_gather_wait(const ncclDevComm_t& dev_comm,
                        ncclGinRequest_t* requests,
                        int num_qps,
                        cudaStream_t stream);

}  // namespace hnd
