#pragma once

#include <map>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <nccl.h>
#include <nccl_device.h>

#include "common.hpp"

namespace hnd {

/// How the host DDR staging buffer got into a NCCL symmetric window.
enum class HostWindowMode : int {
    kAuto = 0,
    /// Register the device-visible alias returned by `cudaHostGetDevicePointer`.
    kMappedDevicePtr = 1,
    /// Register the raw host pointer returned by `cudaHostAlloc`.
    kRawHostPtr = 2,
};

inline const char* to_string(const HostWindowMode& mode) {
    switch (mode) {
        case HostWindowMode::kMappedDevicePtr: return "mapped-device-ptr";
        case HostWindowMode::kRawHostPtr: return "raw-host-ptr";
        default: return "auto";
    }
}

/**
 * Probe which host-window registration modes this NCCL / driver / NIC combination accepts.
 *
 * IMPORTANT: `ncclCommWindowRegister` is a collective call. Probing inside a multi-rank
 * communicator risks a hang if ranks disagree, so this helper builds a throw-away
 * single-rank communicator instead. Run it once (see `tests/test_probe.py`), then pin the
 * result via the `HND_HOST_WINDOW_MODE` environment variable for real jobs.
 *
 * @return the list of modes that succeeded, in preference order.
 */
std::vector<int> probe_host_window_modes(int64_t num_bytes);

/**
 * Owns everything needed to drive the DDR -> NIC -> HBM path:
 *   - a NCCL communicator plus its device communicator with GIN contexts (QPs),
 *   - a *host* symmetric window backed by pinned DDR (the RDMA READ source),
 *   - a *device* symmetric window backed by HBM (the RDMA READ destination).
 */
class Context {
public:
    ncclComm_t comm = nullptr;
    ncclDevComm_t dev_comm{};
    int rank_idx = 0, num_ranks = 1;
    int num_qps = 0;
    bool gin_enabled = false;
    bool owns_comm = false;

    // Host staging buffer (RDMA source)
    void* host_ptr = nullptr;             // CPU-addressable pointer
    void* host_device_alias = nullptr;    // device-visible alias of `host_ptr`
    ncclWindow_t host_window{};
    int64_t host_num_bytes = 0;
    HostWindowMode host_window_mode = HostWindowMode::kAuto;

    // Device receive buffer (RDMA destination)
    void* device_ptr = nullptr;
    ncclWindow_t device_window{};
    int64_t device_num_bytes = 0;

    Context(int64_t comm_handle, int num_ranks, int rank_idx,
            int64_t host_num_bytes, int64_t device_num_bytes,
            int num_qps, int gin_queue_depth, int sl_idx,
            int host_window_mode);

    ~Context();

    void finalize();

    std::string describe() const;

private:
    bool finalized = false;
    // Tracked explicitly instead of comparing `ncclWindow_t` against `nullptr`, since the
    // handle type is opaque and not guaranteed to be a pointer.
    bool host_window_registered = false;
    bool device_window_registered = false;

    void init_dev_comm(int gin_queue_depth, int sl_idx);
    void init_host_window(int requested_mode);
    void init_device_window();
};

/// Create a NCCL unique ID (to be broadcast by the caller through `torch.distributed`).
std::vector<uint8_t> get_nccl_unique_id();

/// Build a NCCL communicator from a broadcast unique ID.
int64_t create_nccl_comm(int num_ranks, int rank_idx, const std::vector<uint8_t>& unique_id);

/// Abort a communicator created by `create_nccl_comm`.
void destroy_nccl_comm(int64_t comm_handle);

/**
 * Report GIN capability for an existing communicator, without creating a device communicator.
 *
 * This is the cheapest way to find out whether a given rank layout / environment yields a
 * usable GIN backend. In particular, a communicator whose ranks all sit inside one NVLink
 * domain may skip network transport setup entirely, in which case `gin_type` comes back as
 * `NCCL_GIN_TYPE_NONE` and the whole DDR -> NIC -> HBM path is unavailable.
 *
 * @return keys: `gin_type`, `railed_gin_type`, `gin_available`, `railed_gin_available`.
 */
std::map<std::string, int64_t> query_gin_properties(int64_t comm_handle);

/**
 * Try to create a device communicator with GIN contexts and report whether it worked.
 * Unlike the `Context` constructor this never throws, so probes can enumerate configurations.
 *
 * @return keys: `ok`, plus `gin_type` / `railed_gin_type` as in `query_gin_properties`.
 *On failure, `error` holds a non-zero NCCL result code.
 */
std::map<std::string, int64_t> try_create_gin_dev_comm(int64_t comm_handle, int num_qps, int sl_idx);

}  // namespace hnd
