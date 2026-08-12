#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <infiniband/verbs.h>

#include "../hnd/common.hpp"

namespace hnd::ib {

#ifndef IB_CHECK
#define IB_CHECK(cond, what)                                                              \
do {                                                                                      \
    if (not (cond)) {                                                                      \
        throw hnd::HNDException("IB", __FILE__, __LINE__,                \
            std::string(what) + " (errno=" + std::to_string(errno) + ": " + strerror(errno) + ")"); \
    }                                                \
} while (0)
#endif

/// Describe one local RDMA port so callers can pick a device close to the GPU.
struct PortInfo {
    std::string device_name;
    uint8_t port_num = 1;
    bool active = false;
    bool ethernet = false;   // RoCE when true, InfiniBand otherwise
    int gid_index = -1;      // index of a RoCE v2 GID, -1 if none
    uint32_t active_mtu = 0;
    uint16_t lid = 0;
};

/// Enumerate all local devices/ports with their RoCE v2 GID index.
std::vector<PortInfo> list_ports();

/**
 * An RC queue-pair set for the DDR -> NIC -> HBM path, in one of two topologies.
 *
 * **Loopback (default).** The queue pairs are connected to themselves. The payload lives in this
 * host's DDR and must land in this GPU's HBM, so there is no remote peer at all and a
 * self-connected QP is exactly the right primitive: the NIC DMA-reads host memory and
 * DMA-writes GPU memory, both endpoints local. This is also what makes the design independent
 * of NCCL, which only exposes GIN when the communicator holds a peer that genuinely needs the
 * network. Lowest latency, but the packets never reach the transmit path -- measured, the
 * traffic shows up only in `rx_vport_rdma_unicast_*` and never in any `tx_prio*` counter --
 * so DSCP, ETS and PFC have nothing to act on.
 *
 * **Cross-NIC.** Pass a separate `egress_device_name` and the transfer becomes
 * `host DDR -> NIC A (transmit) -> fabric -> NIC B (receive) -> HBM`, where NIC B is the one
 * sharing a PCIe switch with the GPU. The packets genuinely leave the wire, so the egress port's
 * scheduler sees them and DSCP/ETS/PFC become effective -- the only way to get hardware QoS on
 * this path without new hardware. Costs two PHY crossings plus a switch hop.
 *
 * Why many QPs: an RDMA READ consumes an entry from the QP's outstanding-read budget
 * (`max_rd_atomic`, typically 16 on CX7). A single QP therefore serializes 1024 discrete reads
 * into ~64 round trips and can only keep 16 KB in flight. Spreading the reads across
 * `num_qps` QPs is the only way to reach useful concurrency, which is also why DeepEP's
 * Engram kernel dedicates one QP per CTA.
 *
 * Memory registration:
 *   - host staging buffer: ordinary `ibv_reg_mr` on the *transmit* PD, pinned via `cudaHostAlloc`
 *   - GPU receive buffer: `ibv_reg_mr` on the *receive* PD straight on the device pointer, which
 *     works because `nvidia_peermem` is loaded (GPUDirect RDMA). This avoids needing dma-buf,
 *     which the 5.4 kernel here does not support.
 */
class LoopbackQPSet {
public:
    /**
     * @param device_name  device holding the destination (GPU) side; pick one sharing a PCIe
     *      switch with the GPU
     * @param traffic_class  value written into the GRH traffic class, i.e. `DSCP << 2`.
     *          0 leaves it to the global `tc/1/traffic_class` sysfs setting. Only
     *      meaningful in cross-NIC mode, since loopback packets are never scheduled.
     * @param egress_device_name  when non-empty and different from `device_name`, transmit from
     *              this device instead of looping back, so the egress port's
     *          QoS applies
     */
    LoopbackQPSet(const std::string& device_name, uint8_t port_num, int gid_index,
                  int num_qps, int max_send_wr, int sl,
                  int traffic_class = 0, const std::string& egress_device_name = "");
    ~LoopbackQPSet();

    void destroy();

    /**
     * Register the source (host DDR) region on the transmit side.
     *
     * The scatter/gather list of an RDMA WRITE describes the local side, so this region's `lkey`
     * is what the gather entries carry. In cross-NIC mode that means the egress device's PD.
     */
    ibv_mr* register_src_region(void* ptr, size_t num_bytes);

    /**
     * Register the destination (GPU HBM) region on the receive side.
     *
     * Its `rkey` goes into `wr.wr.rdma.rkey`. In cross-NIC mode this must be the PD of the
     * device that shares a PCIe switch with the GPU, otherwise the inbound DMA would cross the
     * switch and lose the affinity the whole design is built on.
     */
    ibv_mr* register_dst_region(void* ptr, size_t num_bytes);

    /**
     * Post a batch of RDMA READs spread over all QPs.
     *
     * Each QP receives a contiguous slice of the batch as one linked work-request list, so the
     * whole slice costs a single `ibv_post_send` (one doorbell) instead of one per message.
     * Only the last request of each slice is signaled: an RC QP completes reads in order, so
     * that one completion implies the entire slice has landed.
     *
     * NOTE: for a scattered source this is the *wrong* primitive and is kept only as a
     * reference point. A READ's `remote_addr` must be contiguous, so every scattered entry
     * needs its own work request, and each one also consumes an outstanding-read slot
     * (`max_rd_atomic`). Prefer `post_write_batch_sge`.
     *
     * @param entry_indices  source entry index per message, length `num_entries`
     * @return number of completions to expect
     */
    int post_read_batch(const int* entry_indices, int num_entries,
                        const ibv_mr* src_mr, uint64_t src_base,
                        const ibv_mr* dst_mr, uint64_t dst_base,
                        uint32_t entry_bytes, bool coalesce);

    /**
     * Post a batch of RDMA WRITEs that let the NIC do the gathering.
     *
     * This is the primitive that actually matches the workload. For an RDMA WRITE the scatter/
     * gather list describes the *local* side, so up to `max_send_sge` scattered host entries
     * can be pulled together by the NIC and written into one contiguous destination range on
     * the GPU. A 1024-entry batch collapses from 1024 work requests to about
     * `1024 / max_send_sge` of them.
     *
     * Two further advantages over READ:
     *   - WRITEs are not charged against `max_rd_atomic`, so a single QP can already keep many
     *     of them in flight;
     *   - far fewer WQEs means far less doorbell and completion traffic.
     *
     * Direction note: local (`sg_list`, host memory, `src_mr->lkey`) is the source, remote
     * (`remote_addr`, GPU memory, `dst_mr->rkey`) is the destination -- the opposite of the
     * READ path.
     *
     * @return number of completions to expect
     */
    int post_write_batch_sge(const int* entry_indices, int num_entries,
                             const ibv_mr* src_mr, uint64_t src_base,
                             const ibv_mr* dst_mr, uint64_t dst_base,
                             uint32_t entry_bytes, bool coalesce, int max_sge_per_wr);

    /**
     * Post multi-SGE RDMA READs for D2H cache spill.
     *
     * The remote source is a contiguous GPU range; each local SGE names one scattered host
     * cache destination. Thus one READ transfers consecutive GPU entries into up to
     * `max_sge_per_wr` host slots selected by `dst_entry_indices`.
     */
    int post_read_batch_sge(const int* dst_entry_indices, int num_entries,
                            const ibv_mr* src_mr, uint64_t src_base,
                            const ibv_mr* dst_mr, uint64_t dst_base,
                            uint32_t entry_bytes, int max_sge_per_wr);

    /// Block until `num_completions` completions arrive, throwing on any CQE error.
    void poll_completions(int num_completions, int timeout_ms);

    int get_num_qps() const { return num_qps; }
    uint32_t get_max_rd_atomic() const { return max_rd_atomic; }
    uint32_t get_max_send_sge() const { return max_send_sge; }
    bool is_cross_nic() const { return cross_nic; }

    /// Last CPU WRITE+SGE submission and its cumulative WQE count, for test diagnostics.
    std::string describe_last_write_submission() const;

    /// Raw queue pair on the transmit side, for handing the doorbell path to CUDA (see
    /// `GpuPostableQP`). A QP exposed this way must not also be driven by `ibv_post_send`,
    /// since the two would disagree about the producer index.
    ibv_qp* get_qp(const int idx) const { return qps.at(idx); }

    std::string describe() const;

private:
    /// One unit of transfer after run-length merging.
    struct Message {
        uint64_t host_addr;///< address inside the host staging buffer
        uint32_t num_bytes;     ///< payload size (entry_bytes, or a multiple when merged)
        int dst_entry_idx;      ///< slot in the contiguous destination buffer
    };

    /// Everything needed to open one device/port and address it from the other side.
    struct Endpoint {
        std::string device_name;
        uint8_t port_num = 1;
        int gid_index = -1;
        ibv_context* ctx = nullptr;
        ibv_gid gid{};
        uint16_t lid = 0;
        ibv_mtu path_mtu = IBV_MTU_1024;
        bool is_ethernet = false;
        uint32_t max_rd_atomic = 0;
        uint32_t max_sge = 1;
    };

    int num_qps = 0;
    int max_send_wr = 0;          // requested SQ capacity, in work requests per QP
    int granted_max_send_wr = 0;  // minimum capacity granted across transmit QPs
    int sl = 0;
    int traffic_class = 0;
    uint32_t max_rd_atomic = 0;
    uint32_t max_send_sge = 1;   // actual per-WR SGE capacity granted by the device

    // S2/S2host diagnostics. A gather call waits for its tail CQEs, so these record the
    // per-QP depth submitted by the last batch rather than an asynchronous live depth.
    uint64_t total_write_wqes_posted = 0;
    int last_write_num_messages = 0;
    int last_write_num_wrs = 0;
    int last_write_sge_per_wr = 0;
    std::string last_write_submission_kind;
    std::vector<int> last_write_wrs_per_qp;
    bool cross_nic = false;
    bool destroyed = false;
    ibv_mtu path_mtu = IBV_MTU_1024;   // min of both endpoints in cross-NIC mode

    // Transmit side: where the host staging buffer is registered and where work requests are
    // posted. In loopback mode these alias the receive side and are NOT owned.
    Endpoint tx;
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    ibv_cq* cq = nullptr;
    std::vector<ibv_qp*> qps;

    // Receive side: the device sharing a PCIe switch with the GPU. Always owned.
    Endpoint rx;
    ibv_pd* rx_pd = nullptr;
    ibv_cq* rx_cq = nullptr;
    std::vector<ibv_qp*> rx_qps;

    std::vector<ibv_mr*> mrs;              // owned, released on destroy

    // Scratch buffers reused across batches so the hot path never allocates
    std::vector<Message> messages;
    std::vector<ibv_send_wr> wr_scratch;
    std::vector<ibv_sge> sge_scratch;

    /// Bring `qp` to RTS, pointing it at `dest_qp_num` on `remote`.
    void connect_qp(ibv_qp* qp, const Endpoint& local, const Endpoint& remote,
                    uint32_t dest_qp_num);
    ibv_qp* create_qp(ibv_pd* on_pd, ibv_cq* on_cq, uint32_t desired_sge);
};

}  // namespace hnd::ib
