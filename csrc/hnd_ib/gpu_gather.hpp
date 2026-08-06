#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "gpu_qp.hpp"

namespace hnd::ib {

/**
 * Post RDMA WRITE work requests from a GPU kernel, using the NIC's gather capability.
 *
 * Grid is one CTA per queue pair. Each warp builds one work request: the elected lane writes
 * the control and address segments, and the remaining lanes write one16-byte data segment
 * each, so a30-SGE WQE is filled almost entirely in parallel.
 *
 * Completion is still reaped by the CPU (`LoopbackQPSet::poll_completions`). That keeps the
 * expensive part -- building work requests from GPU-resident indices -- off the host without
 * also having to map the completion queue into CUDA. Only the tail WQE of each QP is signaled,
 * which is sufficient because an RC queue pair retires work in order.
 *
 * @param device_qps  device-resident array of `num_qps` handles
 * @param sge_per_wr  gather entries per work request. Must come from `clamp_gpu_sge_per_wr`.
 */
void launch_gpu_write_gather(const GpuQpHandle* device_qps, int num_qps,
           const int* indices, int num_entries,
    uint64_t host_base, uint32_t host_lkey,
            uint64_t device_base, uint32_t device_rkey,
    uint32_t entry_bytes, uint32_t sge_per_wr,
  int num_threads, cudaStream_t stream);

/**
 * Largest legal gather count not exceeding `requested` nor the device's `max_send_sge`.
 *
 * Unlike `ibv_post_send`, a kernel writing the send queue directly cannot split a work-queue
 * entry that wraps the ring, nor pad a short one by skipping slots. Both constraints are met by
 * uniform work-queue entries spanning a power-of-two number of 64-byte blocks, which restricts
 * the gather count to 2, 6, 14, 30 or 61. On a ConnectX-7 reporting max_send_sge = 30, asking
 * for 32 therefore yields 30.
 */
uint32_t clamp_gpu_sge_per_wr(uint32_t requested, uint32_t device_max_send_sge);

}  // namespace hnd::ib
