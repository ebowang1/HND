#include <algorithm>
#include <sstream>

#include "context.hpp"

namespace hnd {

namespace {

constexpr unsigned int kHostAllocFlags = cudaHostAllocMapped | cudaHostAllocPortable;

// Try one registration mode without throwing; returns `true` on success.
bool try_register(const ncclComm_t& comm, void* ptr, const int64_t& num_bytes, ncclWindow_t* window) {
    if (ptr == nullptr)
        return false;
    const auto result = ncclCommWindowRegister(comm, ptr, static_cast<size_t>(num_bytes), window, NCCL_WIN_DEFAULT);
    if (result != ncclSuccess) {
        if (is_debug())
            printf("[HND] window registration failed for %p: %s\n", ptr, ncclGetErrorString(result));
        return false;
    }
    return true;
}

}  // namespace

std::vector<uint8_t> get_nccl_unique_id() {
    ncclUniqueId unique_id;
    NCCL_CHECK(ncclGetUniqueId(&unique_id));
    const auto* bytes = reinterpret_cast<const uint8_t*>(&unique_id);
    return std::vector<uint8_t>(bytes, bytes + sizeof(ncclUniqueId));
}

int64_t create_nccl_comm(const int num_ranks, const int rank_idx, const std::vector<uint8_t>& unique_id) {
    HND_HOST_ASSERT(unique_id.size() == sizeof(ncclUniqueId));
    ncclUniqueId id;
    std::memcpy(&id, unique_id.data(), sizeof(ncclUniqueId));

    ncclComm_t comm;
    NCCL_CHECK(ncclCommInitRank(&comm, num_ranks, id, rank_idx));
    return reinterpret_cast<int64_t>(comm);
}

void destroy_nccl_comm(const int64_t comm_handle) {
    NCCL_CHECK(ncclCommAbort(reinterpret_cast<ncclComm_t>(comm_handle)));
}

std::map<std::string, int64_t> query_gin_properties(const int64_t comm_handle) {
    HND_HOST_ASSERT(comm_handle != 0);
    const auto comm = reinterpret_cast<ncclComm_t>(comm_handle);

    ncclCommProperties props = NCCL_COMM_PROPERTIES_INITIALIZER;
    NCCL_CHECK(ncclCommQueryProperties(comm, &props));

    return {
        {"gin_type", static_cast<int64_t>(props.ginType)},
        {"railed_gin_type", static_cast<int64_t>(props.railedGinType)},
        {"gin_available", props.ginType != NCCL_GIN_TYPE_NONE ? 1 : 0},
        {"railed_gin_available", props.railedGinType != NCCL_GIN_TYPE_NONE ? 1 : 0},
    };
}

std::map<std::string, int64_t> try_create_gin_dev_comm(const int64_t comm_handle,
                                                      const int num_qps, const int sl_idx) {
    auto result = query_gin_properties(comm_handle);
    const auto comm = reinterpret_cast<ncclComm_t>(comm_handle);

    ncclDevCommRequirements_t reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.ginContextCount = num_qps;
    reqs.ginExclusiveContexts = true;
    reqs.ginQueueDepth = 1024;
    reqs.ginTrafficClass = sl_idx;
    reqs.ginSignalCount = 8;
    reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;

    ncclDevComm_t dev_comm{};
    const auto status = ncclDevCommCreate(comm, &reqs, &dev_comm);
    result["error"] = static_cast<int64_t>(status);
    result["ok"] = status == ncclSuccess ? 1 : 0;
    if (status == ncclSuccess) {
        result["lsa_size"] = static_cast<int64_t>(dev_comm.lsaSize);
        result["lsa_rank"] = static_cast<int64_t>(dev_comm.lsaRank);
        NCCL_CHECK(ncclDevCommDestroy(comm, &dev_comm));
    }
    return result;
}

std::vector<int> probe_host_window_modes(const int64_t num_bytes) {
    HND_HOST_ASSERT(num_bytes > 0);

    // Throw-away single-rank communicator: window registration is collective, and probing
    // with multiple ranks can deadlock if they take different branches.
    ncclUniqueId unique_id;
    NCCL_CHECK(ncclGetUniqueId(&unique_id));
    ncclComm_t comm;
    NCCL_CHECK(ncclCommInitRank(&comm, 1, unique_id, 0));

    std::vector<int> supported;
    void* host_ptr = nullptr;
    CUDA_CHECK(cudaHostAlloc(&host_ptr, static_cast<size_t>(num_bytes), kHostAllocFlags));

    void* host_device_alias = nullptr;
    if (cudaHostGetDevicePointer(&host_device_alias, host_ptr, 0) != cudaSuccess) {
        host_device_alias = nullptr;
        cudaGetLastError();  // clear the sticky-free error
    }

    ncclWindow_t window{};
    if (try_register(comm, host_device_alias, num_bytes, &window)) {
        supported.push_back(static_cast<int>(HostWindowMode::kMappedDevicePtr));
        NCCL_CHECK(ncclCommWindowDeregister(comm, window));
    }
    if (try_register(comm, host_ptr, num_bytes, &window)) {
        supported.push_back(static_cast<int>(HostWindowMode::kRawHostPtr));
        NCCL_CHECK(ncclCommWindowDeregister(comm, window));
    }

    CUDA_CHECK(cudaFreeHost(host_ptr));
    NCCL_CHECK(ncclCommDestroy(comm));
    return supported;
}

Context::Context(const int64_t comm_handle, const int num_ranks, const int rank_idx,
                 const int64_t host_num_bytes, const int64_t device_num_bytes,
                 const int num_qps, const int gin_queue_depth, const int sl_idx,
                 const int host_window_mode):
    rank_idx(rank_idx), num_ranks(num_ranks), num_qps(num_qps),
    host_num_bytes(host_num_bytes), device_num_bytes(device_num_bytes) {
    HND_HOST_ASSERT(num_ranks >= 1 and rank_idx >= 0 and rank_idx < num_ranks);
    HND_HOST_ASSERT(num_qps > 0);
    HND_HOST_ASSERT(host_num_bytes > 0 and device_num_bytes > 0);

    if (comm_handle != 0) {
        comm = reinterpret_cast<ncclComm_t>(comm_handle);
        owns_comm = false;
    } else {
        HND_HOST_ASSERT_MSG(num_ranks == 1, "A communicator handle is required for multi-rank runs");
        ncclUniqueId unique_id;
        NCCL_CHECK(ncclGetUniqueId(&unique_id));
        NCCL_CHECK(ncclCommInitRank(&comm, 1, unique_id, 0));
        owns_comm = true;
    }

    init_dev_comm(gin_queue_depth, sl_idx);
    init_device_window();
    init_host_window(host_window_mode);

    if (is_debug())
        printf("%s\n", describe().c_str());
}

void Context::init_dev_comm(const int gin_queue_depth, const int sl_idx) {
    // GIN availability check. `NCCL_GIN_CONNECTION_FULL` is required: we may target any peer,
    // including ourselves (the loopback case), rather than just the rail neighbours.
    ncclCommProperties props = NCCL_COMM_PROPERTIES_INITIALIZER;
    NCCL_CHECK(ncclCommQueryProperties(comm, &props));
    gin_enabled = props.ginType != NCCL_GIN_TYPE_NONE;
    if (not gin_enabled) {
        throw HNDException("GIN", __FILE__, __LINE__,
            "NCCL GIN is unavailable (ginType=" + std::to_string(static_cast<int>(props.ginType)) +
            ", railedGinType=" + std::to_string(static_cast<int>(props.railedGinType)) +
            ", num_ranks=" + std::to_string(num_ranks) + "). Common causes: (a) the communicator "
            "has a single rank, so NCCL skips network setup; (b) every rank sits in one NVLink "
            "domain and NCCL decided no network transport is needed -- try NCCL_P2P_DISABLE=1 "
            "and NCCL_SHM_DISABLE=1, or spread the ranks across two nodes; (c) no usable RDMA "
            "device -- check ibstat and NCCL_IB_HCA. Run tests/test_gin.py to enumerate.");
    }

    ncclDevCommRequirements_t reqs = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
    reqs.ginContextCount = num_qps;
    reqs.ginExclusiveContexts = true;
    reqs.ginQueueDepth = gin_queue_depth;
    reqs.ginTrafficClass = sl_idx;
    reqs.ginSignalCount = num_ranks + 4;
    reqs.ginConnectionType = NCCL_GIN_CONNECTION_FULL;
    NCCL_CHECK(ncclDevCommCreate(comm, &reqs, &dev_comm));
}

void Context::init_device_window() {
    // `ncclMemAlloc` gives memory that is guaranteed to be registrable as a symmetric window.
    NCCL_CHECK(ncclMemAlloc(&device_ptr, static_cast<size_t>(device_num_bytes)));
    NCCL_CHECK(ncclCommWindowRegister(comm, device_ptr, static_cast<size_t>(device_num_bytes),
                                      &device_window, NCCL_WIN_DEFAULT));
    device_window_registered = true;
    CUDA_CHECK(cudaMemset(device_ptr, 0, static_cast<size_t>(device_num_bytes)));
}

void Context::init_host_window(const int requested_mode) {
    CUDA_CHECK(cudaHostAlloc(&host_ptr, static_cast<size_t>(host_num_bytes), kHostAllocFlags));
    std::memset(host_ptr, 0, static_cast<size_t>(host_num_bytes));

    if (cudaHostGetDevicePointer(&host_device_alias, host_ptr, 0) != cudaSuccess) {
        host_device_alias = nullptr;
        cudaGetLastError();
    }

    // Registration is collective, so every rank must attempt the exact same sequence.
    // `HND_HOST_WINDOW_MODE` (or the constructor argument) pins the mode for real jobs;
    // auto mode is only safe when all ranks are homogeneous.
    auto mode = static_cast<HostWindowMode>(requested_mode != 0 ? requested_mode
                                                                : get_env_int("HND_HOST_WINDOW_MODE", 0));

    if (mode == HostWindowMode::kAuto) {
        if (try_register(comm, host_device_alias, host_num_bytes, &host_window)) {
            host_window_mode = HostWindowMode::kMappedDevicePtr;
            host_window_registered = true;
            return;
        }
        if (try_register(comm, host_ptr, host_num_bytes, &host_window)) {
            host_window_mode = HostWindowMode::kRawHostPtr;
            host_window_registered = true;
            return;
        }
        throw HNDException("HostWindow", __FILE__, __LINE__,
            "Failed to register pinned host memory as a NCCL symmetric window in any mode. "
            "This NCCL build likely only supports device-resident windows -- fall back to the "
            "self-managed ibverbs loopback QP path (see HND/README.md, route C).");
    }

    void* ptr = (mode == HostWindowMode::kMappedDevicePtr) ? host_device_alias : host_ptr;
    HND_HOST_ASSERT_MSG(ptr != nullptr, "Requested host window mode is unavailable on this platform");
    HND_HOST_ASSERT_MSG(try_register(comm, ptr, host_num_bytes, &host_window),
                        "Explicitly requested host window mode was rejected by NCCL");
    host_window_registered = true;
    host_window_mode = mode;
}

std::string Context::describe() const {
    std::ostringstream oss;
    oss << "[HND] context rank " << rank_idx << "/" << num_ranks
        << " | QPs: " << num_qps
        << " | host window: " << (host_num_bytes / 1024.0 / 1024.0) << " MB (" << to_string(host_window_mode) << ")"
        << " | device window: " << (device_num_bytes / 1024.0 / 1024.0) << " MB"
        << " | host ptr: " << host_ptr
        << " | host device alias: " << host_device_alias;
    return oss.str();
}

void Context::finalize() {
    if (finalized)
        return;
    finalized = true;

    if (host_window_registered) {
        NCCL_CHECK(ncclCommWindowDeregister(comm, host_window));
        host_window_registered = false;
    }
    if (host_ptr != nullptr) {
        CUDA_CHECK(cudaFreeHost(host_ptr));
        host_ptr = nullptr;
    }
    if (device_window_registered) {
        NCCL_CHECK(ncclCommWindowDeregister(comm, device_window));
        device_window_registered = false;
    }
    if (device_ptr != nullptr) {
        NCCL_CHECK(ncclMemFree(device_ptr));
        device_ptr = nullptr;
    }
    NCCL_CHECK(ncclDevCommDestroy(comm, &dev_comm));
    if (owns_comm) {
        NCCL_CHECK(ncclCommDestroy(comm));
        comm = nullptr;
    }
}

Context::~Context() {
    // Never let exceptions escape a destructor
    try {
        finalize();
    } catch (const std::exception& e) {
        printf("[HND] error during context teardown: %s\n", e.what());
    }
}

}  // namespace hnd
