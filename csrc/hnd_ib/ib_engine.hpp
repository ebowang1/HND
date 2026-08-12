#pragma once

#include <memory>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/python.h>
#include <c10/cuda/CUDAStream.h>

#include "../hnd/baseline.hpp"
#include "../hnd/common.hpp"
#include "gpu_gather.hpp"
#include "gpu_qp.hpp"
#include "ib_loopback.hpp"
// Header, not a translation unit: the geometry helpers used below compile under g++ too
#include "mlx5_wqe.cuh"

namespace hnd::ib {

/**
 * CPU-initiated DDR -> NIC -> HBM discrete gather (Layer 1).
 *
 * This deliberately does NOT depend on NCCL. A self-connected RoCE QP is all that is needed:
 * the NIC reads from registered host DDR and writes into registered GPU HBM. Compared to the
 * GIN-based engine it loses "zero CPU involvement" -- the indices must be copied back to the
 * host so that the CPU can build the work requests -- but it works on a single GPU with no
 * peer, which the NCCL GIN path fundamentally cannot do.
 *
 * The purpose of this layer is to establish the ceiling of the data path itself: whether
 * `nvidia_peermem` registration works, whether a loopback QP can be created, and what latency
 * and message rate 1K x 1KB discrete reads actually achieve. Layer 2 (GPU-initiated WQE
 * writing) reuses every piece of this infrastructure and only removes the CPU from the loop.
 */
class IBGatherEngine {
public:
    IBGatherEngine(const std::string& device_name, const int& port_num, const int& gid_index,
   const int64_t& num_storage_entries, const int64_t& num_max_fetch_entries,
            const int& entry_bytes, const int& num_qps, const int& sl,
     const bool& with_device_mirror, const int& gpu_num_qps,
                   const int& traffic_class, const std::string& egress_device_name,
                   const int& qp_queue_depth):
 num_storage_entries(num_storage_entries), num_max_fetch_entries(num_max_fetch_entries),
        entry_bytes(entry_bytes), qp_queue_depth(qp_queue_depth), gpu_num_qps(gpu_num_qps) {
        // RDMA itself places no alignment requirement on a transfer length; the 4-byte floor
        // comes from the on-device baselines, which need a vector type to copy with.
        HND_HOST_ASSERT_MSG(entry_bytes > 0 and entry_bytes % 4 == 0,
                            "entry_bytes must be a positive multiple of 4");
        HND_HOST_ASSERT(num_storage_entries > 0 and num_max_fetch_entries > 0 and num_qps > 0);
        HND_HOST_ASSERT_MSG(qp_queue_depth > 0, "qp_queue_depth must be positive");

        qp_set = std::make_unique<LoopbackQPSet>(device_name, static_cast<uint8_t>(port_num),
        gid_index, num_qps, qp_queue_depth, sl,
      traffic_class, egress_device_name);

        host_num_bytes = num_storage_entries * entry_bytes;
        // Slack of one full gather list: the GPU-initiated path keeps every work request the
        // same length by padding with repeated entries, whose payload lands past the last real
        // entry. mlx5 silently drops zero-length gather entries, so padding with them is not an
        // option -- the hardware would then see fewer bytes than the ds field promises and
        // complete the transfer with a local length error.
        device_num_bytes = (num_max_fetch_entries + kMaxWqeSge) * entry_bytes;

        CUDA_CHECK(cudaHostAlloc(&host_ptr, static_cast<size_t>(host_num_bytes),
                                 cudaHostAllocMapped | cudaHostAllocPortable));
        std::memset(host_ptr, 0, static_cast<size_t>(host_num_bytes));
        if (cudaHostGetDevicePointer(&host_device_alias, host_ptr, 0) != cudaSuccess) {
            host_device_alias = nullptr;
            cudaGetLastError();
        }

        CUDA_CHECK(cudaMalloc(&device_ptr, static_cast<size_t>(device_num_bytes)));
        CUDA_CHECK(cudaMemset(device_ptr, 0, static_cast<size_t>(device_num_bytes)));

        // Registering a CUDA device pointer works thanks to GPUDirect RDMA (nvidia_peermem)
        host_mr = qp_set->register_src_region(host_ptr, static_cast<size_t>(host_num_bytes));
        device_mr = qp_set->register_dst_region(device_ptr, static_cast<size_t>(device_num_bytes));

        if (with_device_mirror)
            CUDA_CHECK(cudaMalloc(&device_mirror, static_cast<size_t>(host_num_bytes)));

        host_index_scratch.resize(static_cast<size_t>(num_max_fetch_entries));

        if (gpu_num_qps > 0)
            init_gpu_path(device_name, port_num, gid_index, sl);
    }

    ~IBGatherEngine() {
        try {
            destroy();
        } catch (const std::exception& e) {
            printf("[HND-IB] error during engine teardown: %s\n", e.what());
        }
    }

    void destroy() {
        if (destroyed)
            return;
        destroyed = true;

        // Unmap the doorbell path before the queue pairs go away
        gpu_qps.clear();
        if (device_qp_handles != nullptr) { CUDA_CHECK(cudaFree(device_qp_handles)); device_qp_handles = nullptr; }
        if (device_pi != nullptr) { CUDA_CHECK(cudaFree(device_pi)); device_pi = nullptr; }
        if (gpu_qp_set) gpu_qp_set->destroy();

        // MRs are owned by the QP set and released there
        qp_set->destroy();
        if (device_mirror != nullptr) { CUDA_CHECK(cudaFree(device_mirror)); device_mirror = nullptr; }
        if (device_ptr != nullptr) { CUDA_CHECK(cudaFree(device_ptr)); device_ptr = nullptr; }
        if (host_ptr != nullptr) { CUDA_CHECK(cudaFreeHost(host_ptr)); host_ptr = nullptr; }
    }

    std::string describe() const {
        auto text = qp_set->describe() +
                    " | storage=" + std::to_string(host_num_bytes / 1024 / 1024) + "MB" +
                    " | recv=" + std::to_string(device_num_bytes / 1024) + "KB" +
                    " | entry=" + std::to_string(entry_bytes) + "B";
        if (gpu_num_qps > 0)
            text += "\n" + gpu_qps.front()->describe() +
                    " (x" + std::to_string(gpu_num_qps) + " for the GPU-initiated path)";
        return text;
    }

    int get_gpu_num_qps() const { return gpu_num_qps; }

    int get_max_rd_atomic() const { return static_cast<int>(qp_set->get_max_rd_atomic()); }
    int get_max_send_sge() const { return static_cast<int>(qp_set->get_max_send_sge()); }
    int get_num_qps() const { return qp_set->get_num_qps(); }
    std::string write_sq_stats() const { return qp_set->describe_last_write_submission(); }

    torch::Tensor host_storage_tensor() const {
        return torch::from_blob(host_ptr, {num_storage_entries, static_cast<int64_t>(entry_bytes)},
                                torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    }

    torch::Tensor host_storage_device_alias() const {
        HND_HOST_ASSERT_MSG(host_device_alias != nullptr, "no mapped device alias available");
        return torch::from_blob(host_device_alias,
                                {num_storage_entries, static_cast<int64_t>(entry_bytes)},
                                torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
    }

    torch::Tensor device_mirror_tensor() const {
        HND_HOST_ASSERT_MSG(device_mirror != nullptr, "engine was built without a device mirror");
        return torch::from_blob(device_mirror, {num_storage_entries, static_cast<int64_t>(entry_bytes)},
                                torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
    }

    void sync_device_mirror() const {
        HND_HOST_ASSERT_MSG(device_mirror != nullptr, "engine was built without a device mirror");
        CUDA_CHECK(cudaMemcpyAsync(device_mirror, host_ptr, static_cast<size_t>(host_num_bytes),
                                   cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()));
        CUDA_CHECK(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream()));
    }

    /**
     * Gather with GPU-resident indices using RDMA READ (one work request per entry).
     *
     * Kept as a reference point only. For a scattered source this is the wrong primitive:
     * a READ's remote address must be contiguous, so every entry needs its own work request
     * and each one consumes an outstanding-read slot (`max_rd_atomic`). Prefer `gather_write`.
     */
    torch::Tensor gather(const torch::Tensor& indices, const bool& coalesce, const int& timeout_ms) {
        const auto num_entries = copy_indices_to_host(indices);
        return issue_and_wait(host_index_scratch.data(), num_entries, coalesce, timeout_ms,
                              /* use_write_sge = */ false, 1);
    }

    /// RDMA READ with host-resident indices: isolates pure RDMA cost from the index copy.
    torch::Tensor gather_host_indices(const torch::Tensor& indices, const bool& coalesce,
                                      const int& timeout_ms) {
        const auto num_entries = check_indices(indices, /* expect_cuda = */ false);
        return issue_and_wait(indices.data_ptr<int>(), num_entries, coalesce, timeout_ms,
                              /* use_write_sge = */ false, 1);
    }

    /**
     * Gather with GPU-resident indices using RDMA WRITE with a multi-SGE gather list.
     *
     * This is the primitive that matches the workload. The scatter/gather list of a WRITE
     * describes the *local* side, so the NIC collects up to `max_sge_per_wr` scattered host
     * entries per work request and writes them into one contiguous GPU range. A 1024-entry
     * batch collapses to roughly `1024 / max_send_sge` work requests, and WRITEs are not
     * charged against `max_rd_atomic` at all.
     *
     * Includes the device-to-host index copy, which a CPU-initiated design cannot avoid.
     */
    torch::Tensor gather_write(const torch::Tensor& indices, const bool& coalesce,
                               const int& max_sge_per_wr, const int& timeout_ms) {
        const auto num_entries = copy_indices_to_host(indices);
        return issue_and_wait(host_index_scratch.data(), num_entries, coalesce, timeout_ms,
                              /* use_write_sge = */ true, max_sge_per_wr);
    }

    /// RDMA WRITE + SGE with host-resident indices: pure RDMA cost.
    torch::Tensor gather_write_host_indices(const torch::Tensor& indices, const bool& coalesce,
                                           const int& max_sge_per_wr, const int& timeout_ms) {
        const auto num_entries = check_indices(indices, /* expect_cuda = */ false);
        return issue_and_wait(indices.data_ptr<int>(), num_entries, coalesce, timeout_ms,
                              /* use_write_sge = */ true, max_sge_per_wr);
    }

    /** Load the contiguous GPU source used by the D2H cache-spill path. */
    void load_d2h_source(const torch::Tensor& source) {
        HND_HOST_ASSERT_MSG(source.scalar_type() == torch::kUInt8, "D2H source must be uint8");
        HND_HOST_ASSERT_MSG(source.is_cuda() and source.is_contiguous(),
                            "D2H source must be a contiguous CUDA tensor");
        HND_HOST_ASSERT_MSG(source.dim() == 2 and source.size(1) == entry_bytes,
                            "D2H source must have shape [num_entries, entry_bytes]");
        HND_HOST_ASSERT_MSG(source.size(0) > 0 and source.size(0) <= num_max_fetch_entries,
                            "D2H source exceeds the pre-allocated GPU source buffer");
        const auto num_bytes = static_cast<size_t>(source.numel());
        const auto stream = at::cuda::getCurrentCUDAStream();
        CUDA_CHECK(cudaMemcpyAsync(device_ptr, source.data_ptr(), num_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        d2h_source_entries = static_cast<int>(source.size(0));
    }

    /**
     * D2H cache spill with host-resident destination indices.
     *
     * `device_ptr[j]` is a contiguous GPU source entry; it is placed into
     * `host_storage[indices[j]]`. RDMA READ uses one contiguous remote GPU range and a
     * multi-SGE local host destination list, preserving the `max_sge_per_wr` batching model.
     */
    void scatter_read_host_indices(const torch::Tensor& indices, const int& max_sge_per_wr,
                                   const int& timeout_ms) {
        const auto num_entries = check_indices(indices, /* expect_cuda = */ false);
        HND_HOST_ASSERT_MSG(d2h_source_entries >= num_entries,
                            "load_d2h_source must provide at least as many entries as the D2H batch");
        const auto num_completions = qp_set->post_read_batch_sge(
            indices.data_ptr<int>(), num_entries,
            device_mr, reinterpret_cast<uint64_t>(device_ptr),
            host_mr, reinterpret_cast<uint64_t>(host_ptr),
            static_cast<uint32_t>(entry_bytes), max_sge_per_wr);
        qp_set->poll_completions(num_completions, timeout_ms);
    }

    /// Baseline: SMs read host DDR over PCIe through the mapped pointer, no NIC involved.
    torch::Tensor zerocopy_gather(const torch::Tensor& indices, const int& num_sms,
                                  const int& num_threads) {
        const auto num_entries = check_indices(indices, /* expect_cuda = */ true);
        HND_HOST_ASSERT_MSG(host_device_alias != nullptr, "no mapped device alias available");
        launch_zerocopy_gather(host_device_alias, device_ptr, indices.data_ptr<int>(),
                               num_entries, entry_bytes, num_sms, num_threads,
                               at::cuda::getCurrentCUDAStream());
        return recv_tensor(num_entries);
    }

    /**
   * Scheme 1: GPU-initiated. Work requests are built by a CUDA kernel from GPU-resident
     * indices, so the index array never leaves the device and the CPU is off the build path.
     * The NIC's gather list is used exactly as in `gather_write` -- the WQE layout is hardware
     * ABI and does not care who wrote it -- but the legal gather counts are more restricted,
     * see `clamp_gpu_sge_per_wr`.
     *
     * Costs SM occupancy and pushes every WQE store across PCIe -- benchmark it against
     * `gather_write` rather than assuming it wins.
     *
     * Completions are still reaped on the host, which needs no CQ mapping and is cheap: it is
     * a spin on already-issued work, not work generation.
     */
    torch::Tensor gather_gpu(const torch::Tensor& indices, const int& max_sge_per_wr,
                 const int& num_threads, const int& timeout_ms) {
        HND_HOST_ASSERT_MSG(gpu_num_qps > 0, "engine was built without the GPU-initiated path");
   const auto num_entries = check_indices(indices, /* expect_cuda = */ true);

        const auto sge = static_cast<int>(clamp_gpu_sge_per_wr(
      static_cast<uint32_t>(std::max(max_sge_per_wr, 1)),
     gpu_qp_set->get_max_send_sge()));
        const auto num_wrs = (num_entries + sge - 1) / sge;
        // The kernel gives each QP a contiguous slice of `wr_per_qp` work requests, so when the
        // slices do not divide evenly the trailing QPs get nothing and must not be polled.
        const auto wr_per_qp = (num_wrs + gpu_num_qps - 1) / gpu_num_qps;
        const auto num_completions = (num_wrs + wr_per_qp - 1) / wr_per_qp;

        // The kernel cannot grow the send queue, so a batch must fit in one pass per QP
        HND_HOST_ASSERT_MSG(
     static_cast<uint32_t>(wr_per_qp) * write_wqe_num_wqebb(static_cast<uint32_t>(sge)) <=
                gpu_sq_num_wqebb,
        "batch needs more send-queue space than one queue pair provides; "
      "use more queue pairs or a larger max_send_wr");

        launch_gpu_write_gather(device_qp_handles, gpu_num_qps,
          indices.data_ptr<int>(), num_entries,
              reinterpret_cast<uint64_t>(host_ptr), gpu_host_mr->lkey,
      reinterpret_cast<uint64_t>(device_ptr), gpu_device_mr->rkey,
           static_cast<uint32_t>(entry_bytes), static_cast<uint32_t>(sge),
 num_threads, at::cuda::getCurrentCUDAStream());

        // The kernel rings the doorbell itself; this only waits for the NIC to finish
        gpu_qp_set->poll_completions(num_completions, timeout_ms);
        return recv_tensor(num_entries);
    }

    /**
     * Read the receive buffer with the consistency guarantees an RDMA transfer requires.
     *
     * Use this instead of `.clone()` on the tensor returned by the gather calls. A plain copy
     * may hit stale L2 lines, because GPUDirect RDMA writes bypass the GPU caches; this path
     * issues a system-scope fence and volatile loads instead, without stalling the device.
     */
    torch::Tensor read_recv(const int& num_entries) const {
        HND_HOST_ASSERT(num_entries > 0 and num_entries <= num_max_fetch_entries);
        auto out = torch::empty({static_cast<int64_t>(num_entries), static_cast<int64_t>(entry_bytes)},
                                torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
        launch_consume_after_rdma(device_ptr, out.data_ptr(),
                                  static_cast<int64_t>(num_entries) * entry_bytes,
                                  at::cuda::getCurrentCUDAStream());
        return out;
    }

    /// Ground truth, gathered on device from the HBM mirror.
    torch::Tensor reference_gather(const torch::Tensor& indices) const {
        const auto num_entries = check_indices(indices, /* expect_cuda = */ true);
        HND_HOST_ASSERT_MSG(device_mirror != nullptr, "engine was built without a device mirror");
        auto out = torch::empty({num_entries, static_cast<int64_t>(entry_bytes)},
                                torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
        launch_reference_gather(device_mirror, out.data_ptr(), indices.data_ptr<int>(),
                                num_entries, entry_bytes, at::cuda::getCurrentCUDAStream());
        return out;
    }

private:
    std::unique_ptr<LoopbackQPSet> qp_set;
    int64_t num_storage_entries = 0, num_max_fetch_entries = 0;
    int entry_bytes = 0;
    int qp_queue_depth = 0;  // fixed requested SQ capacity, in WQEs per QP
    int64_t host_num_bytes = 0, device_num_bytes = 0;

    void* host_ptr = nullptr;
    void* host_device_alias = nullptr;
    void* device_ptr = nullptr;
    void* device_mirror = nullptr;
    ibv_mr* host_mr = nullptr;
    ibv_mr* device_mr = nullptr;
    int d2h_source_entries = 0;
    std::vector<int> host_index_scratch;
    bool destroyed = false;

    // GPU-initiated path. It needs its own queue pairs, because a QP whose doorbell is driven
    // by a kernel must not also be posted to by `ibv_post_send` -- both sides would maintain
    // their own producer index. Memory regions are protection-domain scoped, so the same
    // buffers are registered a second time against this QP set's PD.
    int gpu_num_qps = 0;
    std::unique_ptr<LoopbackQPSet> gpu_qp_set;
    std::vector<std::unique_ptr<GpuPostableQP>> gpu_qps;
    ibv_mr* gpu_host_mr = nullptr;
    ibv_mr* gpu_device_mr = nullptr;
    GpuQpHandle* device_qp_handles = nullptr;
    uint32_t* device_pi = nullptr;
    uint32_t gpu_sq_num_wqebb = 0;   ///< send-queue capacity, identical across the GPU QPs

    void init_gpu_path(const std::string& device_name, const int port_num, const int gid_index,
                       const int sl) {
        gpu_qp_set = std::make_unique<LoopbackQPSet>(device_name, static_cast<uint8_t>(port_num),
                                                     gid_index, gpu_num_qps, qp_queue_depth, sl);
        gpu_host_mr = gpu_qp_set->register_src_region(host_ptr, static_cast<size_t>(host_num_bytes));
gpu_device_mr = gpu_qp_set->register_dst_region(device_ptr, static_cast<size_t>(device_num_bytes));

        // Producer indices live in device memory: the kernel both reads and advances them
        CUDA_CHECK(cudaMalloc(&device_pi, sizeof(uint32_t) * gpu_num_qps));
        CUDA_CHECK(cudaMemset(device_pi, 0, sizeof(uint32_t) * gpu_num_qps));

        std::vector<GpuQpHandle> handles;
        handles.reserve(gpu_num_qps);
        for (int q = 0; q < gpu_num_qps; ++ q) {
       gpu_qps.push_back(std::make_unique<GpuPostableQP>(gpu_qp_set->get_qp(q), device_pi + q));
   handles.push_back(gpu_qps.back()->handle());
        }
        gpu_sq_num_wqebb = handles.front().sq_num_wqebb;
        CUDA_CHECK(cudaMalloc(&device_qp_handles, sizeof(GpuQpHandle) * gpu_num_qps));
        CUDA_CHECK(cudaMemcpy(device_qp_handles, handles.data(),
                              sizeof(GpuQpHandle) * gpu_num_qps, cudaMemcpyHostToDevice));
    }

    torch::Tensor issue_and_wait(const int* entry_indices, const int num_entries,
                                 const bool coalesce, const int timeout_ms,
                                 const bool use_write_sge, const int max_sge_per_wr) {
        const auto num_completions = use_write_sge
            ? qp_set->post_write_batch_sge(entry_indices, num_entries,
                                           host_mr, reinterpret_cast<uint64_t>(host_ptr),
                                           device_mr, reinterpret_cast<uint64_t>(device_ptr),
                                           static_cast<uint32_t>(entry_bytes), coalesce,
                                           max_sge_per_wr)
            : qp_set->post_read_batch(entry_indices, num_entries,
                                      host_mr, reinterpret_cast<uint64_t>(host_ptr),
                                      device_mr, reinterpret_cast<uint64_t>(device_ptr),
                                      static_cast<uint32_t>(entry_bytes), coalesce);
        qp_set->poll_completions(num_completions, timeout_ms);

        // NOTES on the consistency contract -- deliberately NO `cudaDeviceSynchronize()` here.
        //
        // Synchronizing the whole device would wait for every unrelated kernel this process has
        // queued, which destroys exactly the overlap this design exists to enable (the point of
        // driving the transfer from the CPU is that the GPU keeps computing meanwhile).
        //
        // Ordering is already guaranteed without it: the completion has been observed by this
        // thread, so any kernel launched afterwards on any stream is ordered after the NIC's
        // writes. What is NOT guaranteed is cache freshness -- GPUDirect RDMA writes land in
        // HBM through BAR1 and do not invalidate L2, so a consumer that previously read the
        // same addresses could hit a stale line. Consumers must therefore either
        //   (a) read the receive buffer with `volatile` / `ld.acquire.sys` loads, or
        //   (b) call `barrier_for_consumers()` once before touching it.
        // `launch_reference_gather` and the correctness tests take route (b).
        return recv_tensor(num_entries);
    }

    int copy_indices_to_host(const torch::Tensor& indices) {
        const auto num_entries = check_indices(indices, /* expect_cuda = */ true);
        const auto stream = at::cuda::getCurrentCUDAStream();
        CUDA_CHECK(cudaMemcpyAsync(host_index_scratch.data(), indices.data_ptr<int>(),
                                   sizeof(int) * num_entries, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return num_entries;
    }

    int check_indices(const torch::Tensor& indices, const bool expect_cuda) const {
        HND_HOST_ASSERT_MSG(indices.scalar_type() == torch::kInt32, "indices must be int32");
        HND_HOST_ASSERT_MSG(indices.is_contiguous(), "indices must be contiguous");
        HND_HOST_ASSERT_MSG(indices.is_cuda() == expect_cuda,
                            expect_cuda ? "indices must be on CUDA" : "indices must be on CPU");
        HND_HOST_ASSERT(indices.dim() == 1);
        const auto num_entries = static_cast<int>(indices.size(0));
        HND_HOST_ASSERT_MSG(num_entries <= num_max_fetch_entries,
                            "too many entries for the pre-allocated receive buffer");
        return num_entries;
    }

    torch::Tensor recv_tensor(const int& num_entries) const {
        return torch::from_blob(device_ptr,
                                {static_cast<int64_t>(num_entries), static_cast<int64_t>(entry_bytes)},
                                torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
    }
};

inline void register_ib_apis(pybind11::module_& m) {
    pybind11::class_<PortInfo>(m, "PortInfo")
        .def_readonly("device_name", &PortInfo::device_name)
        .def_readonly("port_num", &PortInfo::port_num)
        .def_readonly("active", &PortInfo::active)
        .def_readonly("ethernet", &PortInfo::ethernet)
        .def_readonly("gid_index", &PortInfo::gid_index)
        .def_readonly("active_mtu", &PortInfo::active_mtu)
        .def_readonly("lid", &PortInfo::lid);

    m.def("ib_list_ports", &list_ports);
    m.def("ib_gpu_doorbell_supported", &gpu_doorbell_supported);

    pybind11::class_<IBGatherEngine>(m, "IBGatherEngine")
        .def(pybind11::init<std::string, int, int, int64_t, int64_t, int, int, int, bool, int,
      int, std::string, int>())
        .def("destroy", &IBGatherEngine::destroy)
        .def("describe", &IBGatherEngine::describe)
        .def("get_max_rd_atomic", &IBGatherEngine::get_max_rd_atomic)
        .def("get_max_send_sge", &IBGatherEngine::get_max_send_sge)
        .def("get_num_qps", &IBGatherEngine::get_num_qps)
        .def("write_sq_stats", &IBGatherEngine::write_sq_stats)
        .def("get_gpu_num_qps", &IBGatherEngine::get_gpu_num_qps)
        .def("host_storage_tensor", &IBGatherEngine::host_storage_tensor)
        .def("host_storage_device_alias", &IBGatherEngine::host_storage_device_alias)
        .def("device_mirror_tensor", &IBGatherEngine::device_mirror_tensor)
        .def("sync_device_mirror", &IBGatherEngine::sync_device_mirror)
        .def("gather", &IBGatherEngine::gather)
        .def("gather_host_indices", &IBGatherEngine::gather_host_indices)
        .def("gather_write", &IBGatherEngine::gather_write)
        .def("gather_write_host_indices", &IBGatherEngine::gather_write_host_indices)
        .def("load_d2h_source", &IBGatherEngine::load_d2h_source)
        .def("scatter_read_host_indices", &IBGatherEngine::scatter_read_host_indices)
        .def("gather_gpu", &IBGatherEngine::gather_gpu)
        .def("read_recv", &IBGatherEngine::read_recv)
        .def("zerocopy_gather", &IBGatherEngine::zerocopy_gather)
        .def("reference_gather", &IBGatherEngine::reference_gather);
}

}  // namespace hnd::ib
