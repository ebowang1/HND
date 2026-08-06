#pragma once

#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <infiniband/mlx5dv.h>

#include "../hnd/common.hpp"

namespace hnd::ib {

/**
 * Everything a GPU kernel needs to post work on one queue pair, as plain pointers.
 *
 * Passed to kernels by value.
 */
struct GpuQpHandle {
    void* sq_base = nullptr;        ///< send-queue buffer, writable from the GPU
    uint32_t* dbrec = nullptr;      ///< doorbell record, writable from the GPU
    void* bf_reg = nullptr;         ///< BlueFlame register (NIC MMIO), writable from the GPU
    uint32_t sq_num_wqebb = 0;      ///< send-queue capacity in64-byte WQEBBs (power of two)
    uint32_t qp_num = 0;
    uint32_t* pi = nullptr;         ///< device-resident producer index, in WQEBB units
};

/**
 * Expose an existing `ibv_qp`'s doorbell path to CUDA so that kernels can post work requests
 * themselves, without the CPU touching the fast path.
 *
 * How it works:
 *   - `mlx5dv_init_obj` hands back the raw send-queue buffer, the doorbell record and the
 *     BlueFlame (doorbell) register of a normally created QP. No DEVX object creation is
 *     needed, which keeps this far simpler than a from-scratch DEVX queue pair.
 *   - The send queue and doorbell record are ordinary host memory, so `cudaHostRegister` makes
 *     them addressable by the GPU. Writes travel over PCIe; they are posted writes, so the
 *     kernel does not stall waiting for them.
 *   - The BlueFlame register is NIC MMIO, hence `cudaHostRegisterIoMemory`.
 *
 * Trade-off versus the CPU-driven path: the kernel avoids the device-to-host index copy
 * (~10 us measured), but each WQE store now crosses PCIe instead of hitting local DRAM, and
 * the kernel itself must be scheduled onto an SM. On a GPU whose SMs are already saturated
 * that scheduling delay can outweigh the savings, which is precisely why both backends exist
 * and are benchmarked against each other.
 *
 * NOTE: the send queue is left in host memory. A full IBGDA implementation would allocate it
 * in device memory via `mlx5dv_devx_umem_reg` so that WQE stores stay local to the GPU; that
 * is a further optimization on top of this design, not a prerequisite.
 */
class GpuPostableQP {
public:
    GpuPostableQP(ibv_qp* qp, uint32_t* device_pi);
    ~GpuPostableQP();

    void destroy();

    const GpuQpHandle& handle() const { return gpu_handle; }
    std::string describe() const;

private:
    ibv_qp* qp = nullptr;
    GpuQpHandle gpu_handle{};

    // Page-aligned ranges actually passed to cudaHostRegister, needed to unregister later
    void* registered_sq = nullptr;
    void* registered_dbrec = nullptr;
    void* registered_bf = nullptr;
    size_t bf_size = 0;
    bool destroyed = false;
};

/// Query whether this process can map NIC doorbells into CUDA at all.
bool gpu_doorbell_supported();

}  // namespace hnd::ib
