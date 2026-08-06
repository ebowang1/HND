#include <cstdio>

#include <unistd.h>   // sysconf / _SC_PAGESIZE, for the page alignment cudaHostRegister needs

#include "gpu_qp.hpp"
#include "mlx5_wqe.cuh"

namespace hnd::ib {

namespace {

/// Round a pointer/size pair down/up to page boundaries, as cudaHostRegister requires.
void page_align(void* ptr, const size_t num_bytes, void** aligned_ptr, size_t* aligned_bytes) {
    const auto page_size = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const auto address = reinterpret_cast<uintptr_t>(ptr);
    const auto start = address & ~(page_size - 1);
    const auto end = (address + num_bytes + page_size - 1) & ~(page_size - 1);
    *aligned_ptr = reinterpret_cast<void*>(start);
    *aligned_bytes = end - start;
}

bool try_host_register(void* ptr, const size_t num_bytes, const unsigned int flags,
                       void** registered) {
    void* aligned_ptr = nullptr;
    size_t aligned_bytes = 0;
    page_align(ptr, num_bytes, &aligned_ptr, &aligned_bytes);

    const auto status = cudaHostRegister(aligned_ptr, aligned_bytes, flags);
    if (status == cudaErrorHostMemoryAlreadyRegistered) {
        cudaGetLastError();
        *registered = nullptr;   // someone else owns it; do not unregister on teardown
        return true;
    }
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (is_debug())
            printf("[HND-IB] cudaHostRegister(%p, %zu, 0x%x) failed: %s\n",
                   aligned_ptr, aligned_bytes, flags, cudaGetErrorString(status));
        return false;
    }
    *registered = aligned_ptr;
    return true;
}

}  // namespace

bool gpu_doorbell_supported() {
    // Mapping NIC MMIO into CUDA requires the I/O-memory registration flag to be usable.
    // A tiny probe is not possible without a real BAR page, so fall back to a capability check.
    int value = 0;
    if (cudaDeviceGetAttribute(&value, cudaDevAttrHostRegisterSupported, 0) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return value != 0;
}

GpuPostableQP::GpuPostableQP(ibv_qp* qp, uint32_t* device_pi): qp(qp) {
    HND_HOST_ASSERT(qp != nullptr and device_pi != nullptr);

    // Extract the raw send-queue / doorbell resources of an ordinary QP
    mlx5dv_obj obj{};
    mlx5dv_qp dv_qp{};
    obj.qp.in = qp;
    obj.qp.out = &dv_qp;
    const auto rc = mlx5dv_init_obj(&obj, MLX5DV_OBJ_QP);
    HND_HOST_ASSERT_MSG(rc == 0,
        "mlx5dv_init_obj(MLX5DV_OBJ_QP) failed; the GPU-initiated backend needs a mlx5 device");

    HND_HOST_ASSERT_MSG(dv_qp.sq.buf != nullptr and dv_qp.dbrec != nullptr and dv_qp.bf.reg != nullptr,
                        "mlx5dv did not expose the send queue, doorbell record and BlueFlame register");
    HND_HOST_ASSERT_MSG(dv_qp.sq.stride == kWqebbBytes,
                        "unexpected send-queue stride (expected 64-byte WQEBBs)");
    // The hardware wraps the producer index modulo the queue size, which must be a power of two
    HND_HOST_ASSERT_MSG((dv_qp.sq.wqe_cnt & (dv_qp.sq.wqe_cnt - 1)) == 0,
                        "send-queue WQE count is not a power of two");

    const auto sq_bytes = static_cast<size_t>(dv_qp.sq.wqe_cnt) * dv_qp.sq.stride;
    bf_size = dv_qp.bf.size;

    HND_HOST_ASSERT_MSG(
        try_host_register(dv_qp.sq.buf, sq_bytes, cudaHostRegisterDefault, &registered_sq),
        "cudaHostRegister on the send-queue buffer failed");
    HND_HOST_ASSERT_MSG(
        try_host_register(dv_qp.dbrec, sizeof(uint32_t) * 2, cudaHostRegisterDefault, &registered_dbrec),
        "cudaHostRegister on the doorbell record failed");
    // NIC MMIO: needs the I/O-memory flag, and must not be treated as cacheable memory
    HND_HOST_ASSERT_MSG(
        try_host_register(dv_qp.bf.reg, bf_size, cudaHostRegisterIoMemory, &registered_bf),
        "cudaHostRegister(cudaHostRegisterIoMemory) on the BlueFlame register failed; "
        "GPU-initiated doorbells are unavailable on this platform");

    // Translate to device-visible addresses
    void* sq_device = nullptr;
    void* dbrec_device = nullptr;
    void* bf_device = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&sq_device, dv_qp.sq.buf, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&dbrec_device, dv_qp.dbrec, 0));
    CUDA_CHECK(cudaHostGetDevicePointer(&bf_device, dv_qp.bf.reg, 0));

    gpu_handle.sq_base = sq_device;
    gpu_handle.dbrec = static_cast<uint32_t*>(dbrec_device);
    gpu_handle.bf_reg = bf_device;
    gpu_handle.sq_num_wqebb = dv_qp.sq.wqe_cnt;
    gpu_handle.qp_num = qp->qp_num;
    gpu_handle.pi = device_pi;

    if (is_debug())
        printf("%s\n", describe().c_str());
}

std::string GpuPostableQP::describe() const {
    char buffer[256];
    std::snprintf(buffer, sizeof(buffer),
                  "[HND-IB] gpu-postable qp %u | sq %u wqebb | sq@%p dbrec@%p bf@%p (%zu B)",
                  gpu_handle.qp_num, gpu_handle.sq_num_wqebb,
                  gpu_handle.sq_base, gpu_handle.dbrec, gpu_handle.bf_reg, bf_size);
    return buffer;
}

void GpuPostableQP::destroy() {
    if (destroyed)
        return;
    destroyed = true;

    // Unregister in reverse order; ignore failures during teardown
    for (auto** ptr : {&registered_bf, &registered_dbrec, &registered_sq}) {
        if (*ptr != nullptr) {
            if (cudaHostUnregister(*ptr) != cudaSuccess)
                cudaGetLastError();
            *ptr = nullptr;
        }
    }
}

GpuPostableQP::~GpuPostableQP() {
    destroy();
}

}  // namespace hnd::ib
