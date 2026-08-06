#include "common.hpp"
#include "gin.cuh"
#include "kernels.hpp"
#include "ptx.cuh"

namespace hnd {

namespace {

__global__ void __launch_bounds__(1024, 1)
gather_issue_kernel(const ncclDevComm_t dev_comm,
                    const ncclWindow_t src_window, const int64_t src_base_offset,
                    const ncclWindow_t dst_window, const int64_t dst_base_offset,
                    const int* __restrict__ indices, const int num_entries, const int entry_bytes,
                    const int src_rank_idx,
                    ncclGinRequest_t* requests,
                    const bool fused, const bool coalesce) {
    const auto qp_idx = static_cast<int>(blockIdx.x);
    const auto num_qps = static_cast<int>(gridDim.x);
    const auto thread_idx = static_cast<int>(threadIdx.x);
    const auto num_warps = static_cast<int>(blockDim.x) / 32;
    const auto warp_idx = ptx::get_warp_idx();
    const auto global_warp_idx = qp_idx * num_warps + warp_idx;
    const auto num_global_warps = num_qps * num_warps;

    // One GIN context (QP) per CTA
    const GinHandle gin(dev_comm, qp_idx, NCCL_GIN_RESOURCE_SHARING_CTA);

    __shared__ int any_issued;
    if (thread_idx == 0)
        any_issued = 0;
    __syncthreads();

    // Only one lane per warp writes work-queue entries: WQE submission is inherently
    // serialized, so spreading it across a warp buys nothing (see DeepEP's Engram kernel).
    bool issued = false;
    if (ptx::elect_one_sync()) {
        if (not coalesce) {
            // Strided assignment: best load balance, one message per entry
            for (int i = global_warp_idx; i < num_entries; i += num_global_warps) {
                const auto src_entry_idx = __ldg(indices + i);
                gin.get(src_window, src_base_offset + static_cast<int64_t>(src_entry_idx) * entry_bytes,
                        dst_window, dst_base_offset + static_cast<int64_t>(i) * entry_bytes,
                        entry_bytes, src_rank_idx, /* aggregate = */ true);
                issued = true;
            }
        } else {
            // Block assignment + run-length merge: consecutive indices collapse into one
            // larger message, which directly cuts the message count (the bottleneck at 1 KB).
            const auto chunk = (num_entries + num_global_warps - 1) / num_global_warps;
            const auto begin = global_warp_idx * chunk;
            const auto end = min(begin + chunk, num_entries);
            for (int i = begin; i < end;) {
                const auto src_entry_idx = __ldg(indices + i);

                // Extend the run while both source and destination stay contiguous.
                // Destination is contiguous by construction, so only the source is checked.
                int run = 1;
                while (i + run < end and __ldg(indices + i + run) == src_entry_idx + run)
                    ++ run;

                gin.get(src_window, src_base_offset + static_cast<int64_t>(src_entry_idx) * entry_bytes,
                        dst_window, dst_base_offset + static_cast<int64_t>(i) * entry_bytes,
                        run * entry_bytes, src_rank_idx, /* aggregate = */ true);
                issued = true;
                i += run;
            }
        }
    }

    // Aggregate across warps: the doorbell must be rung once per QP, after every warp
    // in this CTA has finished writing its WQEs.
    if (issued)
        atomicOr(&any_issued, 1);
    __syncthreads();

    if (thread_idx == 0) {
        if (any_issued != 0) {
            ncclGinRequest_t request;
            gin.flush_async(src_rank_idx, &request);
            if (fused) {
                gin.wait(request);
            } else {
                store_request(requests + qp_idx, request);
            }
        } else if (not fused) {
            store_empty_request(requests + qp_idx);
        }
    }
}

__global__ void __launch_bounds__(32, 1)
gather_wait_kernel(const ncclDevComm_t dev_comm, ncclGinRequest_t* requests) {
    const auto qp_idx = static_cast<int>(blockIdx.x);
    if (threadIdx.x != 0)
        return;

    const GinHandle gin(dev_comm, qp_idx, NCCL_GIN_RESOURCE_SHARING_CTA);

    ncclGinRequest_t request;
    if (load_request(requests + qp_idx, &request))
        gin.wait(request);
}

}  // namespace

void launch_gather_issue(const ncclDevComm_t& dev_comm,
                         const ncclWindow_t& src_window, const int64_t src_base_offset,
                         const ncclWindow_t& dst_window, const int64_t dst_base_offset,
                         const int* indices, const int num_entries, const int entry_bytes,
                         const int src_rank_idx,
                         ncclGinRequest_t* requests,
                         const int num_qps, const int num_threads,
                         const bool fused, const bool coalesce,
                         const cudaStream_t stream) {
    HND_HOST_ASSERT(num_qps > 0 and num_threads >= 32 and num_threads % 32 == 0 and num_threads <= 1024);
    if (num_entries == 0)
        return;

    gather_issue_kernel<<<num_qps, num_threads, 0, stream>>>(
        dev_comm, src_window, src_base_offset, dst_window, dst_base_offset,
        indices, num_entries, entry_bytes, src_rank_idx, requests, fused, coalesce);
    CUDA_CHECK(cudaGetLastError());
}

void launch_gather_wait(const ncclDevComm_t& dev_comm,
                        ncclGinRequest_t* requests,
                        const int num_qps,
                        const cudaStream_t stream) {
    HND_HOST_ASSERT(num_qps > 0);
    gather_wait_kernel<<<num_qps, 32, 0, stream>>>(dev_comm, requests);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace hnd
