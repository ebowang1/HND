#pragma once

#include <functional>
#include <memory>
#include <vector>

#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/python.h>
#include <c10/cuda/CUDAStream.h>

#include "common.hpp"
#include "context.hpp"
#include "kernels.hpp"

namespace hnd {

/**
 * The H -> NIC -> D discrete gather engine.
 *
 * Memory map:
 *   host window[0, num_storage_entries * entry_bytes)      <- RDMA READ source (pinned DDR)
 *   device window [0, num_max_fetch_entries * entry_bytes)    <- RDMA READ destination (HBM)
 *
 * Everything on the fetch path is pre-allocated, so a fetch performs zero allocations and
 * zero host-device synchronization. That matters because this path is latency critical.
 */
class GatherEngine {
public:
    GatherEngine(const int64_t& comm_handle, const int& num_ranks, const int& rank_idx,
                 const int64_t& num_storage_entries, const int64_t& num_max_fetch_entries,
                 const int& entry_bytes,
                 const int& num_qps, const int& num_threads,
                 const int& sl_idx, const int& host_window_mode,
                 const bool& with_device_mirror):
        num_storage_entries(num_storage_entries), num_max_fetch_entries(num_max_fetch_entries),
        entry_bytes(entry_bytes), num_qps(num_qps), num_threads(num_threads) {
        HND_HOST_ASSERT_MSG(entry_bytes > 0 and entry_bytes % 16 == 0,
                            "entry_bytes must be a positive multiple of 16");
        HND_HOST_ASSERT(num_storage_entries > 0 and num_max_fetch_entries > 0);

        // Queue depth must cover the worst-case in-flight messages per QP, with headroom
        // for the aggregated (deferred-doorbell) batch.
        const auto max_msgs_per_qp = (num_max_fetch_entries + num_qps - 1) / num_qps;
        const auto queue_depth = static_cast<int>(std::max<int64_t>(1024, max_msgs_per_qp * 2));

        context = std::make_unique<Context>(
            comm_handle, num_ranks, rank_idx,
            num_storage_entries * entry_bytes,
            num_max_fetch_entries * entry_bytes,
            num_qps, queue_depth, sl_idx, host_window_mode);

        // Persistent per-QP request handles
        CUDA_CHECK(cudaMalloc(&requests, sizeof(ncclGinRequest_t) * num_qps));
        CUDA_CHECK(cudaMemset(requests, 0, sizeof(ncclGinRequest_t) * num_qps));

        // Optional HBM mirror of the storage, used to build reference results and to
        // benchmark a pure device-side gather.
        if (with_device_mirror)
            CUDA_CHECK(cudaMalloc(&device_mirror, num_storage_entries * entry_bytes));
    }

    ~GatherEngine() {
        try {
            destroy();
        } catch (const std::exception& e) {
            printf("[HND] error during engine teardown: %s\n", e.what());
        }
    }

    void destroy() {
        if (destroyed)
            return;
        destroyed = true;
        if (requests != nullptr) {
            CUDA_CHECK(cudaFree(requests));
            requests = nullptr;
        }
        if (device_mirror != nullptr) {
            CUDA_CHECK(cudaFree(device_mirror));
            device_mirror = nullptr;
        }
        context->finalize();
    }

    std::string describe() const { return context->describe(); }

    int get_host_window_mode() const { return static_cast<int>(context->host_window_mode); }

    /// A CPU view of the pinned staging buffer: fill this with the data to be pulled in.
    torch::Tensor host_storage_tensor() const {
        return torch::from_blob(
            context->host_ptr, {num_storage_entries, static_cast<int64_t>(entry_bytes)},
            torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
    }

    /// A device-visible view of the same pinned buffer (used by the zero-copy baseline).
    torch::Tensor host_storage_device_alias() const {
        HND_HOST_ASSERT_MSG(context->host_device_alias != nullptr,
                            "This platform did not provide a mapped device alias for pinned host memory");
        return torch::from_blob(
            context->host_device_alias, {num_storage_entries, static_cast<int64_t>(entry_bytes)},
            torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
    }

    torch::Tensor device_mirror_tensor() const {
        HND_HOST_ASSERT_MSG(device_mirror != nullptr, "The engine was built without a device mirror");
        return torch::from_blob(
            device_mirror, {num_storage_entries, static_cast<int64_t>(entry_bytes)},
            torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
    }

    /// Copy the whole pinned staging buffer into HBM through the copy engine.
    /// Doubles as the "one big contiguous H2D memcpy" reference point.
    void sync_device_mirror() const {
        HND_HOST_ASSERT_MSG(device_mirror != nullptr, "The engine was built without a device mirror");
        CUDA_CHECK(cudaMemcpyAsync(device_mirror, context->host_ptr,
                                   num_storage_entries * entry_bytes,
                                   cudaMemcpyHostToDevice, at::cuda::getCurrentCUDAStream()));
    }

    /**
     * Split fetch: issue now, wait later. The returned callable runs the wait kernel, so
     * independent compute can be enqueued in between to hide the transfer.
     */
    std::function<torch::Tensor()> fetch(const torch::Tensor& indices,
                                         const int& src_rank_idx,
                                         const bool& coalesce) {
        const auto num_entries = check_indices(indices);
        const auto stream = at::cuda::getCurrentCUDAStream();
        const auto peer = resolve_peer(src_rank_idx);

        launch_gather_issue(context->dev_comm,
                            context->host_window, 0,
                            context->device_window, 0,
                            indices.data_ptr<int>(), num_entries, entry_bytes,
                            peer, requests, num_qps, num_threads,
                            /* fused = */ false, coalesce, stream);

        auto result = recv_tensor(num_entries);
        return [this, result]() {
            launch_gather_wait(context->dev_comm, requests, num_qps,
                               at::cuda::getCurrentCUDAStream());
            return result;
        };
    }

    /// Fused fetch: issue + doorbell + completion wait in a single kernel launch.
    /// Preferred when latency dominates, since it removes one launch from the critical path.
    torch::Tensor fetch_fused(const torch::Tensor& indices,
                              const int& src_rank_idx,
                              const bool& coalesce) {
        const auto num_entries = check_indices(indices);
        launch_gather_issue(context->dev_comm,
                            context->host_window, 0,
                            context->device_window, 0,
                            indices.data_ptr<int>(), num_entries, entry_bytes,
                            resolve_peer(src_rank_idx), requests, num_qps, num_threads,
                            /* fused = */ true, coalesce, at::cuda::getCurrentCUDAStream());
        return recv_tensor(num_entries);
    }

    /// Baseline A: SMs pull from host DDR over PCIe via the mapped pointer, no NIC involved.
    torch::Tensor zerocopy_gather(const torch::Tensor& indices, const int& num_sms, const int& num_threads_arg) {
        const auto num_entries = check_indices(indices);
        HND_HOST_ASSERT_MSG(context->host_device_alias != nullptr,
                            "This platform did not provide a mapped device alias for pinned host memory");
        launch_zerocopy_gather(context->host_device_alias, context->device_ptr,
                               indices.data_ptr<int>(), num_entries, entry_bytes,
                               num_sms, num_threads_arg, at::cuda::getCurrentCUDAStream());
        return recv_tensor(num_entries);
    }

    /**
     * Baseline B: one `cudaMemcpyAsync` per entry. Note that the indices live on the GPU, so
     * this baseline is forced to synchronize and copy them back to the host first -- that
     * cost is intrinsic to the approach and is deliberately included in the measurement.
     */
    torch::Tensor memcpy_gather(const torch::Tensor& indices) {
        const auto num_entries = check_indices(indices);
        const auto stream = at::cuda::getCurrentCUDAStream();

        host_index_scratch.resize(num_entries);
        CUDA_CHECK(cudaMemcpyAsync(host_index_scratch.data(), indices.data_ptr<int>(),
                                   sizeof(int) * num_entries, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto* dst = static_cast<uint8_t*>(context->device_ptr);
        const auto* src = static_cast<const uint8_t*>(context->host_ptr);
        for (int i = 0; i < num_entries; ++ i) {
            CUDA_CHECK(cudaMemcpyAsync(dst + static_cast<int64_t>(i) * entry_bytes,
                                       src + static_cast<int64_t>(host_index_scratch[i]) * entry_bytes,
                                       entry_bytes, cudaMemcpyHostToDevice, stream));
        }
        return recv_tensor(num_entries);
    }

    /// Reference result computed entirely on device from the HBM mirror.
    torch::Tensor reference_gather(const torch::Tensor& indices) const {
        const auto num_entries = check_indices(indices);
        HND_HOST_ASSERT_MSG(device_mirror != nullptr, "The engine was built without a device mirror");
        auto out = torch::empty({num_entries, static_cast<int64_t>(entry_bytes)},
                                torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
        launch_reference_gather(device_mirror, out.data_ptr(),
                                indices.data_ptr<int>(), num_entries, entry_bytes,
                                at::cuda::getCurrentCUDAStream());
        return out;
    }

private:
    std::unique_ptr<Context> context;
    int64_t num_storage_entries = 0, num_max_fetch_entries = 0;
    int entry_bytes = 0, num_qps = 0, num_threads = 0;
    ncclGinRequest_t* requests = nullptr;
    void* device_mirror = nullptr;
    std::vector<int> host_index_scratch;
    bool destroyed = false;

    int check_indices(const torch::Tensor& indices) const {
        HND_HOST_ASSERT_MSG(indices.scalar_type() == torch::kInt32, "indices must be int32");
        HND_HOST_ASSERT_MSG(indices.is_cuda() and indices.is_contiguous(),
                            "indices must be a contiguous CUDA tensor");
        HND_HOST_ASSERT(indices.dim() == 1);
        const auto num_entries = static_cast<int>(indices.size(0));
        HND_HOST_ASSERT_MSG(num_entries <= num_max_fetch_entries,
                            "too many entries requested for the pre-allocated receive buffer");
        return num_entries;
    }

    int resolve_peer(const int& src_rank_idx) const {
        // A negative value means "read from my own host memory", i.e. NIC loopback
        const auto peer = src_rank_idx < 0 ? context->rank_idx : src_rank_idx;
        HND_HOST_ASSERT(peer >= 0 and peer < context->num_ranks);
        return peer;
    }

    torch::Tensor recv_tensor(const int& num_entries) const {
        return torch::from_blob(
            context->device_ptr, {static_cast<int64_t>(num_entries), static_cast<int64_t>(entry_bytes)},
            torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA));
    }
};

inline void register_apis(pybind11::module_& m) {
    m.def("get_nccl_unique_id", &get_nccl_unique_id);
    m.def("create_nccl_comm", &create_nccl_comm);
    m.def("destroy_nccl_comm", &destroy_nccl_comm);
    m.def("probe_host_window_modes", &probe_host_window_modes);
    m.def("query_gin_properties", &query_gin_properties);
    m.def("try_create_gin_dev_comm", &try_create_gin_dev_comm);

    pybind11::class_<GatherEngine>(m, "GatherEngine")
        .def(pybind11::init<int64_t, int, int, int64_t, int64_t, int, int, int, int, int, bool>())
        .def("destroy", &GatherEngine::destroy)
        .def("describe", &GatherEngine::describe)
        .def("get_host_window_mode", &GatherEngine::get_host_window_mode)
        .def("host_storage_tensor", &GatherEngine::host_storage_tensor)
        .def("host_storage_device_alias", &GatherEngine::host_storage_device_alias)
        .def("device_mirror_tensor", &GatherEngine::device_mirror_tensor)
        .def("sync_device_mirror", &GatherEngine::sync_device_mirror)
        .def("fetch", &GatherEngine::fetch)
        .def("fetch_fused", &GatherEngine::fetch_fused)
        .def("zerocopy_gather", &GatherEngine::zerocopy_gather)
        .def("memcpy_gather", &GatherEngine::memcpy_gather)
        .def("reference_gather", &GatherEngine::reference_gather);
}

}  // namespace hnd
