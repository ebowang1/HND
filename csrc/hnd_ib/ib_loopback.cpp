#include <chrono>

#include "ib_loopback.hpp"

namespace hnd::ib {

namespace {

/// Pick a RoCE v2 GID, preferring an IPv4-mapped one (typical for RoCE deployments).
int find_roce_v2_gid_index(ibv_context* ctx, uint8_t port_num, int gid_tbl_len) {
    int fallback = -1;
    for (int i = 0; i < gid_tbl_len; ++ i) {
        ibv_gid_entry entry{};
        if (ibv_query_gid_ex(ctx, port_num, i, &entry, 0) != 0)
            continue;
        if (entry.gid_type != IBV_GID_TYPE_ROCE_V2)
            continue;

        // IPv4-mapped GIDs look like ::ffff:a.b.c.d
        const auto* raw = entry.gid.raw;
        bool ipv4_mapped = true;
        for (int k = 0; k < 10; ++ k)
            ipv4_mapped &= (raw[k] == 0);
        ipv4_mapped &= (raw[10] == 0xff and raw[11] == 0xff);
        if (ipv4_mapped)
            return i;
        if (fallback < 0)
            fallback = i;
    }
    return fallback;
}

ibv_mtu to_ibv_mtu(uint32_t active_mtu) {
    switch (active_mtu) {
        case IBV_MTU_256:  return IBV_MTU_256;
        case IBV_MTU_512:  return IBV_MTU_512;
        case IBV_MTU_1024: return IBV_MTU_1024;
        case IBV_MTU_2048: return IBV_MTU_2048;
        case IBV_MTU_4096: return IBV_MTU_4096;
        default:           return IBV_MTU_1024;
    }
}

uint32_t mtu_to_bytes(ibv_mtu mtu) {
    switch (mtu) {
        case IBV_MTU_256:  return 256;
        case IBV_MTU_512:  return 512;
        case IBV_MTU_1024: return 1024;
        case IBV_MTU_2048: return 2048;
        case IBV_MTU_4096: return 4096;
        default:           return 0;
    }
}

}  // namespace

std::vector<PortInfo> list_ports() {
    std::vector<PortInfo> result;

    int num_devices = 0;
    auto** device_list = ibv_get_device_list(&num_devices);
    if (device_list == nullptr)
        return result;

    for (int d = 0; d < num_devices; ++ d) {
        auto* ctx = ibv_open_device(device_list[d]);
        if (ctx == nullptr)
            continue;

        ibv_device_attr dev_attr{};
        if (ibv_query_device(ctx, &dev_attr) == 0) {
            for (uint8_t p = 1; p <= dev_attr.phys_port_cnt; ++ p) {
                ibv_port_attr port_attr{};
                if (ibv_query_port(ctx, p, &port_attr) != 0)
                    continue;

                PortInfo info;
                info.device_name = ibv_get_device_name(device_list[d]);
                info.port_num = p;
                info.active = port_attr.state == IBV_PORT_ACTIVE;
                info.ethernet = port_attr.link_layer == IBV_LINK_LAYER_ETHERNET;
                info.active_mtu = mtu_to_bytes(to_ibv_mtu(port_attr.active_mtu));
                info.lid = port_attr.lid;
                info.gid_index = info.ethernet
                    ? find_roce_v2_gid_index(ctx, p, port_attr.gid_tbl_len)
                    : 0;
                result.push_back(info);
            }
        }
        ibv_close_device(ctx);
    }

    ibv_free_device_list(device_list);
    return result;
}

namespace {

/// Open one device/port and collect everything needed to address it from the other side.
ibv_context* open_port(const std::string& device_name, const uint8_t port_num,
                       int& gid_index, ibv_gid& gid, uint16_t& lid, ibv_mtu& mtu,
                       bool& is_ethernet, uint32_t& max_rd_atomic, uint32_t& max_sge) {
    int num_devices = 0;
    auto** device_list = ibv_get_device_list(&num_devices);
    IB_CHECK(device_list != nullptr, "ibv_get_device_list returned nothing");

    ibv_device* chosen = nullptr;
    for (int d = 0; d < num_devices; ++ d) {
        if (device_name == ibv_get_device_name(device_list[d])) {
            chosen = device_list[d];
            break;
        }
    }
    if (chosen == nullptr) {
        ibv_free_device_list(device_list);
        throw HNDException("IB", __FILE__, __LINE__, "RDMA device not found: " + device_name);
    }

    auto* ctx = ibv_open_device(chosen);
    ibv_free_device_list(device_list);
    IB_CHECK(ctx != nullptr, "ibv_open_device failed for " + device_name);

    // `max_qp_rd_atom` is the hard cap on concurrent RDMA READs per QP and is the single most
    // important number for the READ path.
    ibv_device_attr dev_attr{};
    IB_CHECK(ibv_query_device(ctx, &dev_attr) == 0, "ibv_query_device failed");
    max_rd_atomic = static_cast<uint32_t>(dev_attr.max_qp_rd_atom);
    max_sge = std::min<uint32_t>(static_cast<uint32_t>(dev_attr.max_sge), 32u);

    ibv_port_attr port_attr{};
    IB_CHECK(ibv_query_port(ctx, port_num, &port_attr) == 0, "ibv_query_port failed");
    IB_CHECK(port_attr.state == IBV_PORT_ACTIVE,
             "port is not ACTIVE on " + device_name + ":" + std::to_string(port_num));
    is_ethernet = port_attr.link_layer == IBV_LINK_LAYER_ETHERNET;
    mtu = to_ibv_mtu(port_attr.active_mtu);
    lid = port_attr.lid;

    if (gid_index < 0)
        gid_index = is_ethernet ? find_roce_v2_gid_index(ctx, port_num, port_attr.gid_tbl_len) : 0;
    IB_CHECK(gid_index >= 0, "no usable RoCE v2 GID found on " + device_name);
    IB_CHECK(ibv_query_gid(ctx, port_num, gid_index, &gid) == 0, "ibv_query_gid failed");
    return ctx;
}

}  // namespace

LoopbackQPSet::LoopbackQPSet(const std::string& device_name, const uint8_t port_num,
                             const int gid_index, const int num_qps, const int max_send_wr,
                             const int sl, const int traffic_class,
                             const std::string& egress_device_name):
    num_qps(num_qps), max_send_wr(max_send_wr), sl(sl), traffic_class(traffic_class) {
    HND_HOST_ASSERT(num_qps > 0 and max_send_wr > 0);

    // Receive side: the device that shares a PCIe switch with the GPU. Always present.
    rx.device_name = device_name;
    rx.port_num = port_num;
    rx.gid_index = gid_index;
    rx.ctx = open_port(rx.device_name, rx.port_num, rx.gid_index, rx.gid, rx.lid,
                       rx.path_mtu, rx.is_ethernet, rx.max_rd_atomic, rx.max_sge);
    rx_pd = ibv_alloc_pd(rx.ctx);
    IB_CHECK(rx_pd != nullptr, "ibv_alloc_pd failed on the receive device");
    // One shared CQ per side: each batch signals once per QP, so it stays shallow
    rx_cq = ibv_create_cq(rx.ctx, num_qps * 4 + 16, nullptr, nullptr, 0);
    IB_CHECK(rx_cq != nullptr, "ibv_create_cq failed on the receive device");

    cross_nic = not egress_device_name.empty() and egress_device_name != device_name;

    if (cross_nic) {
        // Transmit side: a different NIC, so the packets must traverse the wire and the egress
        // port's scheduler sees them -- that is the whole point of this mode.
        tx.device_name = egress_device_name;
        tx.port_num = port_num;
        tx.gid_index = -1;   // resolved independently; GID tables differ per device
        tx.ctx = open_port(tx.device_name, tx.port_num, tx.gid_index, tx.gid, tx.lid,
                           tx.path_mtu, tx.is_ethernet, tx.max_rd_atomic, tx.max_sge);
        IB_CHECK(tx.is_ethernet == rx.is_ethernet,
                 "cross-NIC mode needs both ports on the same link layer");
        ctx = tx.ctx;
        pd = ibv_alloc_pd(ctx);
        IB_CHECK(pd != nullptr, "ibv_alloc_pd failed on the egress device");
        cq = ibv_create_cq(ctx, num_qps * 4 + 16, nullptr, nullptr, 0);
        IB_CHECK(cq != nullptr, "ibv_create_cq failed on the egress device");
        // A path is only as wide as its narrower end
        path_mtu = std::min(tx.path_mtu, rx.path_mtu);
        max_rd_atomic = std::min(tx.max_rd_atomic, rx.max_rd_atomic);
    } else {
        // Loopback: the transmit side *is* the receive side. Not owned, so destroy() must not
        // release these a second time.
        tx = rx;
        ctx = rx.ctx;
        pd = rx_pd;
        cq = rx_cq;
        path_mtu = rx.path_mtu;
        max_rd_atomic = rx.max_rd_atomic;
    }
    tx.path_mtu = rx.path_mtu = path_mtu;

    // Ask for as many SGEs per WR as the transmit device allows. This is what lets the NIC
    // gather many scattered host entries into one contiguous remote write.
    qps.reserve(num_qps);
    if (cross_nic) {
        rx_qps.reserve(num_qps);
        // Create both ends first: connecting needs the peer's QP number.
        for (int q = 0; q < num_qps; ++ q) {
            qps.push_back(create_qp(pd, cq, tx.max_sge));
            rx_qps.push_back(create_qp(rx_pd, rx_cq, rx.max_sge));
        }
        for (int q = 0; q < num_qps; ++ q) {
            connect_qp(qps[q], tx, rx, rx_qps[q]->qp_num);
            // The destination QP never posts anything -- an RDMA WRITE is one-sided -- but it
            // must still reach RTR to accept inbound traffic, and RTS is harmless.
            connect_qp(rx_qps[q], rx, tx, qps[q]->qp_num);
        }
    } else {
        for (int q = 0; q < num_qps; ++ q) {
            auto* qp = create_qp(pd, cq, tx.max_sge);
            qps.push_back(qp);
            connect_qp(qp, tx, rx, qp->qp_num);   // destination is this very QP
        }
    }

    // Initial sizing only; both scratch arrays grow on demand in the post paths
    wr_scratch.resize(max_send_wr * num_qps);
    sge_scratch.resize(max_send_wr * num_qps);
    messages.reserve(max_send_wr * num_qps);
}

ibv_qp* LoopbackQPSet::create_qp(ibv_pd* on_pd, ibv_cq* on_cq, const uint32_t desired_sge) {
    ibv_qp_init_attr init_attr{};
    init_attr.send_cq = on_cq;
    init_attr.recv_cq = on_cq;
    init_attr.qp_type = IBV_QPT_RC;
    init_attr.sq_sig_all = 0;
    init_attr.cap.max_send_wr = max_send_wr;
    init_attr.cap.max_recv_wr = 1;
    init_attr.cap.max_send_sge = desired_sge;
    init_attr.cap.max_recv_sge = 1;

    auto* qp = ibv_create_qp(on_pd, &init_attr);
    IB_CHECK(qp != nullptr, "ibv_create_qp failed (try lowering max_send_wr or num_qps)");
    // `ibv_create_qp` writes back the capabilities actually granted. Only transmit-side
    // capacities matter for posting, and every transmit QP must be able to accept a batch.
    if (on_pd == pd) {
        max_send_sge = std::max(1u, init_attr.cap.max_send_sge);
        const auto granted = static_cast<int>(init_attr.cap.max_send_wr);
        granted_max_send_wr = granted_max_send_wr == 0
            ? granted : std::min(granted_max_send_wr, granted);
    }
    return qp;
}

void LoopbackQPSet::connect_qp(ibv_qp* qp, const Endpoint& local, const Endpoint& remote,
              const uint32_t dest_qp_num) {
    // INIT
    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = local.port_num;
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
    IB_CHECK(ibv_modify_qp(qp, &attr,
    IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0,
       "ibv_modify_qp to INIT failed");

    // RTR: `remote` is this very endpoint in loopback mode, which is what makes it a loopback,
    // or the peer NIC in cross-NIC mode.
    std::memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = path_mtu;
 attr.dest_qp_num = dest_qp_num;
    attr.rq_psn = 0;
 attr.max_dest_rd_atomic = static_cast<uint8_t>(max_rd_atomic);
    attr.min_rnr_timer = 12;
    attr.ah_attr.port_num = local.port_num;
    attr.ah_attr.sl = static_cast<uint8_t>(sl);
    attr.ah_attr.src_path_bits = 0;
    if (local.is_ethernet) {
        // RoCE has no LID, so the address handle must carry a GRH with the destination GID
 attr.ah_attr.is_global = 1;
      attr.ah_attr.dlid = 0;
        attr.ah_attr.grh.dgid = remote.gid;
   attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(local.gid_index);
   attr.ah_attr.grh.hop_limit = 255;
        // DSCP << 2. Only has an effect when the packets actually reach a scheduler, i.e. in
     // cross-NIC mode; loopback traffic is never classified.
 attr.ah_attr.grh.traffic_class = static_cast<uint8_t>(traffic_class);
        attr.ah_attr.grh.flow_label = 0;
    } else {
        attr.ah_attr.is_global = 0;
        attr.ah_attr.dlid = remote.lid;
    }
    IB_CHECK(ibv_modify_qp(qp, &attr,
           IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
        IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0,
           "ibv_modify_qp to RTR failed");

    // RTS
    std::memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = 0;
    attr.max_rd_atomic = static_cast<uint8_t>(max_rd_atomic);
    IB_CHECK(ibv_modify_qp(qp, &attr,
                           IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                           IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0,
             "ibv_modify_qp to RTS failed");
}

ibv_mr* LoopbackQPSet::register_src_region(void* ptr, const size_t num_bytes) {
 // REMOTE_READ is what lets a READ-based path pull from this region; LOCAL_WRITE lets it be
    // a destination. On the WRITE path only the lkey is used.
  auto* mr = ibv_reg_mr(pd, ptr, num_bytes,
     IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE);
    IB_CHECK(mr != nullptr, "ibv_reg_mr failed for the host staging buffer");
    mrs.push_back(mr);
    return mr;
}

ibv_mr* LoopbackQPSet::register_dst_region(void* ptr, const size_t num_bytes) {
    // Registered on the receive side, so the inbound DMA stays on the NIC that shares a PCIe
    // switch with the GPU. Registering a CUDA device pointer here relies on `nvidia_peermem`.
    auto* mr = ibv_reg_mr(rx_pd, ptr, num_bytes,
   IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE);
    IB_CHECK(mr != nullptr,
          "ibv_reg_mr failed; for device pointers make sure nvidia_peermem is loaded");
    mrs.push_back(mr);
    return mr;
}

int LoopbackQPSet::post_read_batch(const int* entry_indices, const int num_entries,
                                   const ibv_mr* src_mr, const uint64_t src_base,
                                   const ibv_mr* dst_mr, const uint64_t dst_base,
                                   const uint32_t entry_bytes, const bool coalesce) {
    HND_HOST_ASSERT(num_entries > 0);

    // Build the message list, optionally merging runs of consecutive source indices. The
    // destination is contiguous by construction, so only the source needs checking.
    messages.clear();
    if (messages.capacity() < static_cast<size_t>(num_entries))
        messages.reserve(num_entries);

    for (int i = 0; i < num_entries;) {
        const auto entry_idx = entry_indices[i];
        int run = 1;
        if (coalesce) {
            while (i + run < num_entries and entry_indices[i + run] == entry_idx + run)
                ++ run;
        }
        messages.push_back(Message{
            src_base + static_cast<uint64_t>(entry_idx) * entry_bytes,
            static_cast<uint32_t>(run) * entry_bytes,
            i});
        i += run;
    }

    const auto num_messages = static_cast<int>(messages.size());
    const auto per_qp = (num_messages + num_qps - 1) / num_qps;
    HND_HOST_ASSERT_MSG(per_qp <= max_send_wr,
                        "batch too large for the send queue; raise max_send_wr or num_qps");
    if (static_cast<int>(wr_scratch.size()) < num_messages)
        wr_scratch.resize(num_messages);
    if (static_cast<int>(sge_scratch.size()) < num_messages)
        sge_scratch.resize(num_messages);

    int num_completions = 0;
    for (int q = 0; q < num_qps; ++ q) {
        const auto begin = q * per_qp;
        const auto end = std::min(begin + per_qp, num_messages);
        if (begin >= end)
            break;

        for (int i = begin; i < end; ++ i) {
            auto& sge = sge_scratch[i];
            // For a READ the local side is the destination: GPU memory
            sge.addr = dst_base + static_cast<uint64_t>(messages[i].dst_entry_idx) * entry_bytes;
            sge.length = messages[i].num_bytes;
            sge.lkey = dst_mr->lkey;

            auto& wr = wr_scratch[i];
            std::memset(&wr, 0, sizeof(wr));
            wr.wr_id = static_cast<uint64_t>(i);
            wr.sg_list = &sge;
            wr.num_sge = 1;
            wr.opcode = IBV_WR_RDMA_READ;
            // Only the tail is signaled: an RC QP retires reads in order, so one completion
            // proves the entire slice arrived.
            wr.send_flags = (i == end - 1) ? IBV_SEND_SIGNALED : 0;
            wr.wr.rdma.remote_addr = messages[i].host_addr;
            wr.wr.rdma.rkey = src_mr->rkey;
            wr.next = (i == end - 1) ? nullptr : &wr_scratch[i + 1];
        }

        ibv_send_wr* bad_wr = nullptr;
        const auto rc = ibv_post_send(qps[q], &wr_scratch[begin], &bad_wr);
        IB_CHECK(rc == 0, "ibv_post_send failed (rc=" + std::to_string(rc) + ")");
        ++ num_completions;
    }
    return num_completions;
}

int LoopbackQPSet::post_write_batch_sge(const int* entry_indices, const int num_entries,
                                        const ibv_mr* src_mr, const uint64_t src_base,
                                        const ibv_mr* dst_mr, const uint64_t dst_base,
                                        const uint32_t entry_bytes, const bool coalesce,
                                        const int max_sge_per_wr) {
    HND_HOST_ASSERT(num_entries > 0);

    // Build the per-entry gather list. Runs of consecutive source indices are merged first,
    // which shrinks the SGE count before the SGE grouping below shrinks the WR count -- the
    // two optimizations compound.
    //
    // `dst_entry_idx` records where this message lands in the contiguous destination. Because
    // messages are produced in destination order, every group of SGEs below maps onto one
    // contiguous remote range, which is exactly what an RDMA WRITE requires.
    messages.clear();
    if (messages.capacity() < static_cast<size_t>(num_entries))
        messages.reserve(num_entries);

    for (int i = 0; i < num_entries;) {
        const auto entry_idx = entry_indices[i];
        int run = 1;
        if (coalesce) {
            while (i + run < num_entries and entry_indices[i + run] == entry_idx + run)
                ++ run;
        }
        messages.push_back(Message{
            src_base + static_cast<uint64_t>(entry_idx) * entry_bytes,
            static_cast<uint32_t>(run) * entry_bytes,
            i});
        i += run;
    }

    const auto num_messages = static_cast<int>(messages.size());
    const auto sge_per_wr = std::max(1, std::min(max_sge_per_wr, static_cast<int>(max_send_sge)));
    const auto num_wrs = (num_messages + sge_per_wr - 1) / sge_per_wr;
    const auto wr_per_qp = (num_wrs + num_qps - 1) / num_qps;
    const auto sq_capacity = granted_max_send_wr > 0 ? granted_max_send_wr : max_send_wr;
    HND_HOST_ASSERT_MSG(wr_per_qp <= sq_capacity,
                        "batch too large for the send queue; raise max_send_wr or num_qps");

    last_write_num_messages = num_messages;
    last_write_num_wrs = num_wrs;
    last_write_sge_per_wr = sge_per_wr;
    last_write_submission_kind = "RDMA_WRITE H2D";
    last_write_wrs_per_qp.assign(static_cast<size_t>(num_qps), 0);

    if (static_cast<int>(wr_scratch.size()) < num_wrs)
        wr_scratch.resize(num_wrs);
    if (static_cast<int>(sge_scratch.size()) < num_messages)
        sge_scratch.resize(num_messages);

    int num_completions = 0;
    for (int q = 0; q < num_qps; ++ q) {
        const auto wr_begin = q * wr_per_qp;
        const auto wr_end = std::min(wr_begin + wr_per_qp, num_wrs);
        if (wr_begin >= wr_end)
            break;
        last_write_wrs_per_qp[static_cast<size_t>(q)] = wr_end - wr_begin;

        for (int w = wr_begin; w < wr_end; ++ w) {
            const auto msg_begin = w * sge_per_wr;
            const auto msg_end = std::min(msg_begin + sge_per_wr, num_messages);

            for (int m = msg_begin; m < msg_end; ++ m) {
                auto& sge = sge_scratch[m];
                sge.addr = messages[m].host_addr;       // host DDR, gathered by the NIC
                sge.length = messages[m].num_bytes;
                sge.lkey = src_mr->lkey;
            }

            auto& wr = wr_scratch[w];
            std::memset(&wr, 0, sizeof(wr));
            wr.wr_id = static_cast<uint64_t>(w);
            wr.sg_list = &sge_scratch[msg_begin];
            wr.num_sge = msg_end - msg_begin;
            wr.opcode = IBV_WR_RDMA_WRITE;
            wr.send_flags = (w == wr_end - 1) ? IBV_SEND_SIGNALED : 0;
            // Destination is one contiguous GPU range starting at the first message's slot
            wr.wr.rdma.remote_addr =
                dst_base + static_cast<uint64_t>(messages[msg_begin].dst_entry_idx) * entry_bytes;
            wr.wr.rdma.rkey = dst_mr->rkey;
            wr.next = (w == wr_end - 1) ? nullptr : &wr_scratch[w + 1];
        }

        ibv_send_wr* bad_wr = nullptr;
        const auto rc = ibv_post_send(qps[q], &wr_scratch[wr_begin], &bad_wr);
        IB_CHECK(rc == 0, "ibv_post_send (RDMA_WRITE) failed (rc=" + std::to_string(rc) + ")");
        ++ num_completions;
    }
    total_write_wqes_posted += static_cast<uint64_t>(num_wrs);
    return num_completions;
}

int LoopbackQPSet::post_read_batch_sge(const int* dst_entry_indices, const int num_entries,
                                       const ibv_mr* src_mr, const uint64_t src_base,
                                       const ibv_mr* dst_mr, const uint64_t dst_base,
                                       const uint32_t entry_bytes, const int max_sge_per_wr) {
    HND_HOST_ASSERT(num_entries > 0);
    const auto sge_per_wr = std::max(1, std::min(max_sge_per_wr, static_cast<int>(max_send_sge)));
    const auto num_wrs = (num_entries + sge_per_wr - 1) / sge_per_wr;
    const auto wr_per_qp = (num_wrs + num_qps - 1) / num_qps;
    const auto sq_capacity = granted_max_send_wr > 0 ? granted_max_send_wr : max_send_wr;
    HND_HOST_ASSERT_MSG(wr_per_qp <= sq_capacity,
                        "batch too large for the send queue; raise max_send_wr or num_qps");

    last_write_num_messages = num_entries;
    last_write_num_wrs = num_wrs;
    last_write_sge_per_wr = sge_per_wr;
    last_write_submission_kind = "RDMA_READ D2H";
    last_write_wrs_per_qp.assign(static_cast<size_t>(num_qps), 0);

    if (static_cast<int>(wr_scratch.size()) < num_wrs)
        wr_scratch.resize(num_wrs);
    if (static_cast<int>(sge_scratch.size()) < num_entries)
        sge_scratch.resize(num_entries);

    int num_completions = 0;
    for (int q = 0; q < num_qps; ++ q) {
        const auto wr_begin = q * wr_per_qp;
        const auto wr_end = std::min(wr_begin + wr_per_qp, num_wrs);
        if (wr_begin >= wr_end)
            break;
        last_write_wrs_per_qp[static_cast<size_t>(q)] = wr_end - wr_begin;

        for (int w = wr_begin; w < wr_end; ++ w) {
            const auto sge_begin = w * sge_per_wr;
            const auto sge_end = std::min(sge_begin + sge_per_wr, num_entries);
            for (int i = sge_begin; i < sge_end; ++ i) {
                auto& sge = sge_scratch[i];
                sge.addr = dst_base + static_cast<uint64_t>(dst_entry_indices[i]) * entry_bytes;
                sge.length = entry_bytes;
                sge.lkey = dst_mr->lkey;
            }

            auto& wr = wr_scratch[w];
            std::memset(&wr, 0, sizeof(wr));
            wr.wr_id = static_cast<uint64_t>(w);
            wr.sg_list = &sge_scratch[sge_begin];
            wr.num_sge = sge_end - sge_begin;
            wr.opcode = IBV_WR_RDMA_READ;
            wr.send_flags = (w == wr_end - 1) ? IBV_SEND_SIGNALED : 0;
            wr.wr.rdma.remote_addr = src_base + static_cast<uint64_t>(sge_begin) * entry_bytes;
            wr.wr.rdma.rkey = src_mr->rkey;
            wr.next = (w == wr_end - 1) ? nullptr : &wr_scratch[w + 1];
        }

        ibv_send_wr* bad_wr = nullptr;
        const auto rc = ibv_post_send(qps[q], &wr_scratch[wr_begin], &bad_wr);
        IB_CHECK(rc == 0, "ibv_post_send (RDMA_READ D2H) failed (rc=" + std::to_string(rc) + ")");
        ++ num_completions;
    }
    total_write_wqes_posted += static_cast<uint64_t>(num_wrs);
    return num_completions;
}

void LoopbackQPSet::poll_completions(const int num_completions, const int timeout_ms) {
    ibv_wc wcs[32];
    int received = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

    while (received < num_completions) {
        const auto n = ibv_poll_cq(cq, 32, wcs);
        IB_CHECK(n >= 0, "ibv_poll_cq failed");
        for (int i = 0; i < n; ++ i) {
            IB_CHECK(wcs[i].status == IBV_WC_SUCCESS,
      std::string("work request completed with error: ") +
                     ibv_wc_status_str(wcs[i].status) +
                     " (wr_id=" + std::to_string(wcs[i].wr_id) +
             ", opcode=" + std::to_string(static_cast<int>(wcs[i].opcode)) + ")");
            ++ received;
        }
        if (n == 0)
            IB_CHECK(std::chrono::steady_clock::now() < deadline,
        "timed out waiting for completions (" +
                     std::to_string(received) + "/" + std::to_string(num_completions) + ")");
    }
}

std::string LoopbackQPSet::describe() const {
    char gid_str[64];
    std::snprintf(gid_str, sizeof(gid_str),
       "%02x%02x:%02x%02x:%02x%02x:%02x%02x",
   rx.gid.raw[8], rx.gid.raw[9], rx.gid.raw[10], rx.gid.raw[11],
     rx.gid.raw[12], rx.gid.raw[13], rx.gid.raw[14], rx.gid.raw[15]);
    const auto path = cross_nic
        ? tx.device_name + " -> wire -> " + rx.device_name + " (cross-NIC, egress QoS applies)"
        : rx.device_name + " (loopback, never scheduled)";
    return "[HND-IB] " + path + ":" + std::to_string(rx.port_num) +
        " | " + (rx.is_ethernet ? "RoCE v2" : "InfiniBand") +
     " | gid_index=" + std::to_string(rx.gid_index) +
      " | gid_tail=" + gid_str +
     " | mtu=" + std::to_string(mtu_to_bytes(path_mtu)) +
           " | qps=" + std::to_string(num_qps) +
        " | traffic_class=" + std::to_string(traffic_class) +
      " | sl=" + std::to_string(sl) +
        " | max_rd_atomic=" + std::to_string(max_rd_atomic) +
    " | max_send_sge=" + std::to_string(max_send_sge) +
       " | max_send_wr_requested=" + std::to_string(max_send_wr) +
       " | max_send_wr_granted=" + std::to_string(granted_max_send_wr);
}

std::string LoopbackQPSet::describe_last_write_submission() const {
    const auto sq_capacity = granted_max_send_wr > 0 ? granted_max_send_wr : max_send_wr;
    std::string text = "[HND-IB] CPU SGE SQ | capacity=" + std::to_string(sq_capacity) +
                       " WQE/QP";
    if (last_write_num_wrs == 0)
        return text + " | no CPU SGE batch submitted";

    int active_qps = 0;
    int peak_depth = 0;
    text += " | kind=" + last_write_submission_kind +
            " | last_batch=" + std::to_string(last_write_num_wrs) +
            " WQE from " + std::to_string(last_write_num_messages) +
            " SGE messages | max_sge_per_wqe=" + std::to_string(last_write_sge_per_wr) +
            " | submitted_depth_per_qp=[";
    for (size_t q = 0; q < last_write_wrs_per_qp.size(); ++ q) {
        const auto depth = last_write_wrs_per_qp[q];
        if (q != 0)
            text += ",";
        text += std::to_string(depth);
        if (depth > 0)
            ++ active_qps;
        peak_depth = std::max(peak_depth, depth);
    }
    text += "] | active_qps=" + std::to_string(active_qps) +
            " | peak_submitted_depth=" + std::to_string(peak_depth) +
            " WQE/QP | cumulative_posted=" + std::to_string(total_write_wqes_posted) +
            " WQE | outstanding_after_wait=0";
    return text;
}

void LoopbackQPSet::destroy() {
    if (destroyed)
        return;
    destroyed = true;

    for (auto* qp : qps)
        if (qp != nullptr) ibv_destroy_qp(qp);
    qps.clear();
    for (auto* qp : rx_qps)
        if (qp != nullptr) ibv_destroy_qp(qp);
    rx_qps.clear();
    for (auto* mr : mrs)
        if (mr != nullptr) ibv_dereg_mr(mr);
    mrs.clear();

    // In loopback mode the transmit handles alias the receive ones and must not be freed twice
    if (cross_nic) {
        if (cq != nullptr) ibv_destroy_cq(cq);
        if (pd != nullptr) ibv_dealloc_pd(pd);
    }
    cq = nullptr;
    pd = nullptr;

    if (rx_cq != nullptr) { ibv_destroy_cq(rx_cq); rx_cq = nullptr; }
    if (rx_pd != nullptr) { ibv_dealloc_pd(rx_pd); rx_pd = nullptr; }

    if (cross_nic and tx.ctx != nullptr) ibv_close_device(tx.ctx);
    tx.ctx = nullptr;
    ctx = nullptr;
    if (rx.ctx != nullptr) { ibv_close_device(rx.ctx); rx.ctx = nullptr; }
}

LoopbackQPSet::~LoopbackQPSet() {
    try {
        destroy();
    } catch (const std::exception& e) {
        printf("[HND-IB] error during teardown: %s\n", e.what());
    }
}

}  // namespace hnd::ib
