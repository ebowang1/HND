#include <algorithm>

#include "../hnd/common.hpp"
#include "gpu_gather.hpp"
#include "mlx5_wqe.cuh"

namespace hnd::ib {

namespace {

/**
 * Build RDMA WRITE work requests entirely on the GPU, using the NIC's gather capability.
 *
 * Layout: one CTA per queue pair, one warp per work request, one 16-byte gather entry per lane.
 * Because every WQE is emitted at full length -- surplus gather entries carry a zero byte count
 * -- all work-queue slots are known in advance, so no atomics or cross-CTA coordination are
 * needed and each warp computes its own slot.
 *
 * Why gather matters more here than on the CPU path: the send queue lives in host memory, so
 * every WQE byte crosses PCIe. One entry per work request would emit 1024 x 64 B = 64 KiB of
 * WQEs for a 1024-entry batch, while 30 entries per work request emit 35 x 512 B = 17.5 KiB,
 * 3.6x less. A 512-byte WQE also matches a warp exactly: 32 lanes x 16 B of contiguous stores.
 *
 * IMPORTANT -- concurrent warps per queue pair must stay small. The send queue is
 * write-combining host memory, and once more than about 4-5 warps store into the same queue at
 * once the WC buffers thrash, so each 512-byte WQE degenerates into many small PCIe
 * transactions. Measured on H20 + CX7 with 1024 x 1 KB, p50 microseconds:
 *
 *     active warps per QP:    4      5      8     16
 *     latency:             40.3   41.0  117.5  131.4
 *
 * The effect depends on warps *actually building work requests* -- `min(warps_per_cta,
 * wr_per_qp)` -- not on the CTA count, which is why 8 CTAs x 512 threads is fine (only 5 of the
 * 16 warps get work) while 4 CTAs x 256 threads is 3x slower (all 8 warps do). Scale the CTA
 * count, keep threads per CTA at 128.
 *
 * Why this backend exists at all: the CPU-driven path must first copy the index array to the
 * host in order to build work requests, which measured ~11 us (25% of the total). Here the
 * indices are consumed in place on the GPU.
 *
 * Its costs, which is why both backends are kept and compared:
 *   - each WQE store crosses PCIe, whereas the CPU writes to local DRAM. Together with the
 *     kernel launch this eats most of the 11 us saved: the best configuration lands at 40.3 us
 *     against 43.8 us for the CPU path on the same input, only 8% better;
 *   - the kernel needs an SM, so a saturated GPU delays the transfer badly -- measured 58x worse
 *     (2365 us) while the CPU-driven path is completely unaffected.
 */
__global__ void gpu_write_gather_kernel(const GpuQpHandle* __restrict__ qps,
      const int* __restrict__ indices, const int num_entries,
                     const uint64_t host_base, const uint32_t host_lkey,
        const uint64_t device_base, const uint32_t device_rkey,
         const uint32_t entry_bytes, const uint32_t sge_per_wr,
           const int num_wrs) {
    const auto qp_idx = static_cast<int>(blockIdx.x);
    const auto num_qps = static_cast<int>(gridDim.x);
    const auto num_warps = static_cast<int>(blockDim.x) / 32;
    const auto warp_idx = static_cast<int>(threadIdx.x) / 32;
    const auto lane_idx = static_cast<int>(threadIdx.x) % 32;

  const auto qp = qps[qp_idx];

    // Contiguous slice of work requests per QP, so its producer index advances sequentially
    const auto wr_per_qp = (num_wrs + num_qps - 1) / num_qps;
    const auto wr_begin = qp_idx * wr_per_qp;
    const auto wr_end = min(wr_begin + wr_per_qp, num_wrs);
    if (wr_begin >= wr_end)
        return;

    // Uniform, and a power of two, so WQEs tile the ring with neither gap nor wrap
  const auto wqebb_per_wqe = write_wqe_num_wqebb(sge_per_wr);
    // Producer index is per queue pair and persists across launches: the send queue is a ring
    // and the index is monotonic. Every CTA touches a different QP, so this read is race-free.
    const auto pi_start = *qp.pi;
    const auto num_local_wrs = wr_end - wr_begin;

    for (int wr = wr_begin + warp_idx; wr < wr_end; wr += num_warps) {
        const auto entry_begin = wr * static_cast<int>(sge_per_wr);
      // Gather entries that carry data. A surplus entry is still emitted, with a zero byte
        // count, to keep every WQE the same length -- see `write_wqe_tiles_ring`.
   const auto num_live_sge = static_cast<uint32_t>(
      min(entry_begin + static_cast<int>(sge_per_wr), num_entries) - entry_begin);

  const auto wqebb_index = pi_start + static_cast<uint32_t>(wr - wr_begin) * wqebb_per_wqe;
    auto* base = static_cast<uint8_t*>(qp.sq_base) +
           static_cast<size_t>(wqebb_index & (qp.sq_num_wqebb - 1)) * kWqebbBytes;

        // Lane 0 writes the 32-byte header; all lanes write data segments in parallel
        if (lane_idx == 0) {
  auto* ctrl = reinterpret_cast<Mlx5WqeCtrlSeg*>(base);
        ctrl->opmod_idx_opcode = hto_be32((wqebb_index << 8) | kMlx5OpcodeRdmaWrite);
       // `sge_per_wr`, not `num_live_sge`: the declared length must stay uniform
  ctrl->qpn_ds = hto_be32((qp.qp_num << 8) | write_wqe_num_ds(sge_per_wr));
            ctrl->signature = 0;
  ctrl->reserved[0] = 0;
        ctrl->reserved[1] = 0;
   // Only the QP's tail work request asks for a CQE; RC retires in order
            ctrl->fm_ce_se = (wr == wr_end - 1) ? kMlx5WqeCtrlCqUpdate : 0;
  ctrl->imm = 0;

       auto* raddr = reinterpret_cast<Mlx5WqeRaddrSeg*>(base + sizeof(Mlx5WqeCtrlSeg));
            raddr->raddr =
                hto_be64(device_base + static_cast<uint64_t>(entry_begin) * entry_bytes);
            raddr->rkey = hto_be32(device_rkey);
      raddr->reserved = 0;
    }

        // One gather entry per lane: a full warp emits 512 B of contiguous WQE bytes
        auto* data = reinterpret_cast<Mlx5WqeDataSeg*>(
 base + sizeof(Mlx5WqeCtrlSeg) + sizeof(Mlx5WqeRaddrSeg));
        for (auto i = static_cast<uint32_t>(lane_idx); i < sge_per_wr; i += 32) {
            // Padding lanes repeat the work request's first index instead of carrying a zero
            // byte count, because mlx5 drops zero-length gather entries and would then transfer
            // fewer bytes than `ds` promises (local length error). The repeated payload lands in
            // the receive buffer's slack region, past the last real entry.
            const auto entry_idx =
                __ldg(indices + entry_begin + (i < num_live_sge ? i : 0));
            data[i].byte_count = hto_be32(entry_bytes);
            data[i].lkey = hto_be32(host_lkey);
            data[i].addr = hto_be64(host_base + static_cast<uint64_t>(entry_idx) * entry_bytes);
        }
}

    // All WQEs of this QP must be visible before the doorbell is rung
    __syncthreads();

    if (threadIdx.x == 0) {
        // The doorbell publishes the control segment of the last WQE plus the new producer
        // index. Both are recomputed here rather than passed between warps.
        const auto last_wqebb =
   pi_start + static_cast<uint32_t>(num_local_wrs - 1) * wqebb_per_wqe;
        const auto* last_ctrl = reinterpret_cast<const Mlx5WqeCtrlSeg*>(
      static_cast<uint8_t*>(qp.sq_base) +
            static_cast<size_t>(last_wqebb & (qp.sq_num_wqebb - 1)) * kWqebbBytes);
        const auto new_pi = pi_start + static_cast<uint32_t>(num_local_wrs) * wqebb_per_wqe;

        ring_doorbell(qp.dbrec, qp.bf_reg, last_ctrl, new_pi);
        *qp.pi = new_pi;
    }
}

}  // namespace

uint32_t clamp_gpu_sge_per_wr(const uint32_t requested, const uint32_t device_max_send_sge) {
  return largest_tiling_sge(std::min(requested, device_max_send_sge));
}

void launch_gpu_write_gather(const GpuQpHandle* device_qps, const int num_qps,
const int* indices, const int num_entries,
      const uint64_t host_base, const uint32_t host_lkey,
    const uint64_t device_base, const uint32_t device_rkey,
             const uint32_t entry_bytes, const uint32_t sge_per_wr,
   const int num_threads, const cudaStream_t stream) {
    HND_HOST_ASSERT(num_qps > 0 and num_entries > 0 and sge_per_wr > 0);
    HND_HOST_ASSERT(num_threads >= 32 and num_threads % 32 == 0 and num_threads <= 1024);
    HND_HOST_ASSERT_MSG(sge_per_wr <= kMaxWqeSge,
         "gather count exceeds what the control segment's 6-bit ds field can hold");
    // The kernel writes the send queue directly and relies on uniform power-of-two WQEs; see
    // `write_wqe_tiles_ring`. Callers should pass a value from `clamp_gpu_sge_per_wr`.
    HND_HOST_ASSERT_MSG(write_wqe_tiles_ring(sge_per_wr),
         "gather count would make WQEs leave gaps in, or wrap around, the ring; "
           "use 2, 6, 14, 30 or 61 gather entries per work request");

    const auto num_wrs =
        (num_entries + static_cast<int>(sge_per_wr) - 1) / static_cast<int>(sge_per_wr);
    // Never launch more CTAs than there are work requests, or a QP would get an empty slice
    const auto grid = std::min(num_qps, num_wrs);

    gpu_write_gather_kernel<<<grid, num_threads, 0, stream>>>(
        device_qps, indices, num_entries, host_base, host_lkey,
        device_base, device_rkey, entry_bytes, sge_per_wr, num_wrs);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace hnd::ib
