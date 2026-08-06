#pragma once

#include <cstdint>

namespace hnd::ib {

/**
 * Minimal mlx5 work-queue-entry layout, sufficient to post RDMA WRITEs from a GPU kernel.
 *
 * These structures are hardware ABI and are laid out exactly as the NIC expects. All
 * multi-byte fields are big-endian. The equivalent definitions live in rdma-core's private
 * headers and in DeepEP's `csrc/kernels/legacy/ibgda_device.cuh`; they are restated here so
 * that device code has no dependency on host-only headers.
 *
 * A WRITE work request is laid out as:
 *
 *     [ctrl_seg 16B] [raddr_seg 16B] [data_seg 16B] x num_sge
 *
 * and occupies `ceil((32 + 16 * num_sge) / 64)` work-queue basic blocks (WQEBBs) of 64 B each.
 * With 30 SGEs that is 512 B, i.e. 8 WQEBBs.
 *
 * The gather list is the whole point: it is what lets one work request collect many scattered
 * host buffers into one contiguous remote range, and it is identical whether the CPU or a kernel
 * writes the WQE -- the NIC only sees bytes in the send queue.
 */

constexpr uint32_t kMlx5OpcodeRdmaWrite = 0x08;
constexpr uint32_t kMlx5OpcodeRdmaRead  = 0x10;

/// Request a completion queue entry for this WQE.
constexpr uint8_t kMlx5WqeCtrlCqUpdate = 0x8;
/// Doorbell record slot used by the send queue.
constexpr int kMlx5SndDbr = 1;
/// Size of one work-queue basic block.
constexpr uint32_t kWqebbBytes = 64;
/**
 * Largest gather count a single WRITE can express.
 *
 * The control segment's `ds` field is 6 bits wide, so a WQE holds at most 63 sixteen-byte
 * segments, two of which are the control and remote-address segments. Independently of this ABI
 * ceiling, the count must also stay within the `max_send_sge` the queue pair was created with,
 * because mlx5 sizes the send-queue slots from that capability.
 */
constexpr uint32_t kMaxWqeSge = 63 - 2;

struct alignas(16) Mlx5WqeCtrlSeg {
    uint32_t opmod_idx_opcode;   ///< (opmod << 24) | (wqe_index << 8) | opcode, big-endian
    uint32_t qpn_ds;             ///< (qpn << 8) | num_16byte_segments, big-endian
    uint8_t signature;
  uint8_t reserved[2];
    uint8_t fm_ce_se;            ///< fence / completion / solicited-event flags
    uint32_t imm;
};
static_assert(sizeof(Mlx5WqeCtrlSeg) == 16, "unexpected ctrl segment size");

struct alignas(16) Mlx5WqeRaddrSeg {
 uint64_t raddr;         ///< remote address, big-endian
    uint32_t rkey;               ///< remote key, big-endian
uint32_t reserved;
};
static_assert(sizeof(Mlx5WqeRaddrSeg) == 16, "unexpected raddr segment size");

struct alignas(16) Mlx5WqeDataSeg {
    uint32_t byte_count;  ///< big-endian; zero is legal and transfers nothing
    uint32_t lkey;    ///< big-endian
    uint64_t addr;     ///< local address, big-endian
};
static_assert(sizeof(Mlx5WqeDataSeg) == 16, "unexpected data segment size");

// Geometry helpers. Host code needs them to validate and size batches, device code to place
// work-queue entries, so they are compiled for both.
#if defined(__CUDACC__)
#define HND_WQE_FN __host__ __device__ __forceinline__
#else
#define HND_WQE_FN inline
#endif

/**
 * Number of 16-byte segments ("ds") and of WQEBBs consumed by a WRITE with `num_sge` gather
 * entries. The NIC derives the WQE length from the ds count in the control segment.
 */
HND_WQE_FN uint32_t write_wqe_num_ds(const uint32_t num_sge) {
    return 2 + num_sge;   // ctrl + raddr + one data segment per gather entry
}

HND_WQE_FN uint32_t write_wqe_num_wqebb(const uint32_t num_sge) {
    return (write_wqe_num_ds(num_sge) * 16 + kWqebbBytes - 1) / kWqebbBytes;
}

/**
 * Whether uniform WQEs of `num_sge` gather entries tile the ring without special handling.
 * Two independent hardware rules apply:
 *
 *   - the send queue must be *densely* packed. The NIC walks it from its own consumer index,
 *     deriving each WQE's length from the `ds` field, until it reaches the published producer
 *     index. A gap would be parsed as the header of the next WQE, so padding a short WQE by
 *     simply skipping WQEBBs is not allowed -- that needs either a NOP WQE or a full-length WQE
 *     whose surplus gather entries carry a zero byte count (what the GPU backend does).
 *   - a WQE must not straddle the end of the ring, because writing it would have to be split in
 *     two. `ibv_post_send` handles that internally; code that writes the queue directly cannot.
 *
 * Both hold at once exactly when a WQE occupies a power-of-two number of WQEBBs: the ring length
 * is a power of two, so uniform power-of-two WQEs tile it with neither gap nor wrap. That admits
 * `num_sge` in {2, 6, 14, 30, 61}, i.e. `num_ds` in {4, 8, 16, 32, 63}.
 */
HND_WQE_FN bool write_wqe_tiles_ring(const uint32_t num_sge) {
    const auto num_wqebb = write_wqe_num_wqebb(num_sge);
    return (num_wqebb & (num_wqebb - 1)) == 0;
}

/// Largest gather count not exceeding `limit` that satisfies `write_wqe_tiles_ring`.
HND_WQE_FN uint32_t largest_tiling_sge(const uint32_t limit) {
    uint32_t best = 2;
    for (uint32_t candidate = 2; candidate <= limit and candidate <= kMaxWqeSge; ++ candidate)
        if (write_wqe_tiles_ring(candidate))
         best = candidate;
    return best;
}

#if defined(__CUDACC__)

/// Byte-swap helpers. `__byte_perm(x, 0, 0x0123)` selects x's bytes in reverse order.
__device__ __forceinline__ uint32_t hto_be32(const uint32_t value) {
    return __byte_perm(value, 0, 0x0123);
}

__device__ __forceinline__ uint64_t hto_be64(const uint64_t value) {
    const auto lo = static_cast<uint32_t>(value);
    const auto hi = static_cast<uint32_t>(value >> 32);
    return (static_cast<uint64_t>(hto_be32(lo)) << 32) | hto_be32(hi);
}

/**
 * Write one RDMA WRITE WQE into the send queue.
 *
 * @param sq_base     mapped send-queue buffer (host memory made visible to the GPU)
 * @param wqebb_index producer index in WQEBB units. `num_sge` must satisfy
 *   `write_wqe_tiles_ring` and the index must be a multiple of
 *         `write_wqe_num_wqebb(num_sge)`, so that the WQE stays contiguous; the
 *         hardware wraps the index modulo `sq_num_wqebb`
 * @param sq_num_wqebb  send-queue capacity in WQEBBs, always a power of two
 * @param qp_num      queue-pair number
 * @param raddr       destination address in GPU memory
 * @param rkey remote key for the destination MR
 * @param sge_addrs   local (host DDR) addresses to gather from
 * @param sge_bytes   byte count per gather entry; zero is legal and transfers nothing, which is
 *               how a partially filled work request is padded to full length
 * @param num_sge     number of gather entries
 * @param signaled    request a CQE for this WQE
 * @return pointer to the control segment, needed later to ring the doorbell
 */
__device__ __forceinline__ Mlx5WqeCtrlSeg* build_rdma_write_wqe(
        void* sq_base, const uint32_t wqebb_index, const uint32_t sq_num_wqebb,
        const uint32_t qp_num,
        const uint64_t raddr, const uint32_t rkey,
        const uint64_t* sge_addrs, const uint32_t* sge_bytes, const uint32_t num_sge,
        const uint32_t lkey, const bool signaled) {
    auto* base = static_cast<uint8_t*>(sq_base);
    auto* ctrl = reinterpret_cast<Mlx5WqeCtrlSeg*>(
        base + static_cast<size_t>(wqebb_index & (sq_num_wqebb - 1)) * kWqebbBytes);

    const auto num_ds = write_wqe_num_ds(num_sge);
 ctrl->opmod_idx_opcode = hto_be32((wqebb_index << 8) | kMlx5OpcodeRdmaWrite);
    ctrl->qpn_ds = hto_be32((qp_num << 8) | num_ds);
  ctrl->signature = 0;
    ctrl->reserved[0] = 0;
    ctrl->reserved[1] = 0;
    ctrl->fm_ce_se = signaled ? kMlx5WqeCtrlCqUpdate : 0;
    ctrl->imm = 0;

  auto* raddr_seg = reinterpret_cast<Mlx5WqeRaddrSeg*>(ctrl + 1);
    raddr_seg->raddr = hto_be64(raddr);
    raddr_seg->rkey = hto_be32(rkey);
    raddr_seg->reserved = 0;

    // NOTES: the caller guarantees `wqebb_index` is aligned to the WQE size, so the segments
    // below never cross the end of the send-queue buffer and can be written linearly.
    auto* data_seg = reinterpret_cast<Mlx5WqeDataSeg*>(raddr_seg + 1);
    for (uint32_t i = 0; i < num_sge; ++ i) {
        data_seg[i].byte_count = hto_be32(sge_bytes[i]);
    data_seg[i].lkey = hto_be32(lkey);
        data_seg[i].addr = hto_be64(sge_addrs[i]);
    }
    return ctrl;
}

/**
 * Publish the send-queue producer index and ring the doorbell.
 *
 * Order matters and both steps need release semantics: the NIC may read the WQE as soon as it
 * observes either update, so the WQE stores must be visible first. `st.release.sys` is used
 * because the NIC is a peer device, not another GPU thread.
 *
 * NOTE: this is the doorbell-register path, not BlueFlame. True BlueFlame inlines the whole WQE
 * into the MMIO window, but that window is only `bf.size` bytes (typically 256 B) while a
 * multi-gather WRITE reaches 512 B, so inlining is not an option once the gather list is used.
 * Writing the first 8 bytes of the control segment is the standard non-inline kick and costs the
 * same regardless of how many gather entries the WQE carries.
 */
__device__ __forceinline__ void ring_doorbell(uint32_t* dbrec, void* bf_reg,
                 const Mlx5WqeCtrlSeg* ctrl,
    const uint32_t next_wqebb_index) {
    // 1) doorbell record: tells the NIC how far the queue has advanced
const auto value = hto_be32(next_wqebb_index & 0xffff);
    asm volatile("st.release.sys.global.u32 [%0], %1;"
         :: "l"(dbrec + kMlx5SndDbr), "r"(value) : "memory");

    // 2) doorbell register: writing the first 8 bytes of the control segment kicks the NIC.
    //    This is device MMIO space, so it must be a volatile store and must not be reordered.
    const auto* src = reinterpret_cast<const uint64_t*>(ctrl);
    asm volatile("st.volatile.global.u64 [%0], %1;"
        :: "l"(bf_reg), "l"(*src) : "memory");
}

#endif  // __CUDACC__

}  // namespace hnd::ib
