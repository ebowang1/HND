#pragma once

#include <nccl.h>
#include <nccl_device.h>

#include "ptx.cuh"

namespace hnd {

// `ncclGinRequest_t` is treated as a 16-byte POD so that it can be stored in / loaded from
// global memory with a single vectorized access (same trick as DeepEP's Engram).
static_assert(sizeof(ncclGinRequest_t) == sizeof(int4),
              "Unexpected ncclGinRequest_t size, please adjust the request store/load helpers");

__forceinline__ __device__ void store_request(ncclGinRequest_t* dst, const ncclGinRequest_t& req) {
    *reinterpret_cast<int4*>(dst) = *reinterpret_cast<const int4*>(&req);
}

__forceinline__ __device__ void store_empty_request(ncclGinRequest_t* dst) {
    *reinterpret_cast<int4*>(dst) = make_int4(0, 0, 0, 0);
}

__forceinline__ __device__ bool load_request(const ncclGinRequest_t* src, ncclGinRequest_t* out) {
    const auto raw = __ldg(reinterpret_cast<const int4*>(src));
    if (raw.x == 0 and raw.y == 0 and raw.z == 0 and raw.w == 0)
        return false;
    *reinterpret_cast<int4*>(out) = raw;
    return true;
}

/**
 * A thin GIN wrapper for the H->NIC->D path.
 *
 * Differences from `deep_ep::elastic::handle::NCCLGin`:
 *   1. Source and destination live in *different* windows (host DDR window vs. HBM window),
 *      so every offset is computed against its own window base instead of a single `lsa_base_ptr`.
 *   2. Only `ncclTeamTagWorld` is used. We never take the NVLink / symmetric-pointer shortcut,
 *      because the whole point is to force the transfer through the NIC.
 *   3. Offsets are passed in directly (the caller owns the address arithmetic), which keeps the
 *      kernel free of pointer translation in the hot loop.
 */
struct GinHandle {
    ncclGin gin;
    ncclTeam team;

    __device__ __forceinline__
    GinHandle(const ncclDevComm_t& dev_comm, const int& qp_idx,
              const ncclGinResourceSharingMode& sharing_mode = NCCL_GIN_RESOURCE_SHARING_CTA):
        gin(ncclGin(dev_comm, qp_idx, sharing_mode)),
        team(ncclTeamWorld(dev_comm)) {}

    /**
     * Issue a one-sided RDMA READ: `src_window[src_offset] -> dst_window[dst_offset]`.
     *
     * `aggregate` maps to `ncclGinOptFlagsAggregateRequests`, which defers the doorbell ring.
     * For 1 KB messages this is the single most important optimization: without it every
     * message pays a full WQE-write + doorbell round, which dominates the transfer itself.
     * A later `flush_async()` on the same QP unconditionally rings the doorbell and pushes
     * all previously aggregated requests.
     */
    __device__ __forceinline__
    void get(const ncclWindow_t& src_window, const int64_t& src_offset,
             const ncclWindow_t& dst_window, const int64_t& dst_offset,
             const int& num_bytes, const int& src_rank_idx,
             const bool& aggregate) const {
        gin.get(
            team,
            src_rank_idx,
            src_window, src_offset,
            dst_window, dst_offset,
            num_bytes,
            ncclCoopThread(),
            ncclGin_None(),
            aggregate ? (ncclGinOptFlagsDefault | ncclGinOptFlagsAggregateRequests)
                      : ncclGinOptFlagsDefault,
            ncclGin_SegmentDevice()
        );
    }

    // Ring the doorbell and obtain a request handle covering every prior GET on this QP
    __device__ __forceinline__
    void flush_async(const int& src_rank_idx, ncclGinRequest_t* request) const {
        gin.flushAsync(team, src_rank_idx, request, ncclCoopThread(), ncclGinOptFlagsDefault);
    }

    __device__ __forceinline__
    void wait(ncclGinRequest_t& request) const {
        gin.wait(request);
    }
};

}  // namespace hnd
