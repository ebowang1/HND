"""
HND: host DDR -> NIC -> device HBM discrete small-message gather.

The transfer never uses a plain PCIe host-to-device copy. Instead the NIC DMA-reads from pinned
host DDR and DMA-writes straight into GPU HBM, which makes scattered fine-grained gathers
(e.g. 1K x 1KB) possible without any CPU-side packing and without occupying the copy engine.

Two independent backends:

  ``ib``  (:class:`IBGather`) - self-managed ibverbs loopback QP. Works with a single GPU and
          no peer whatsoever. This is the right backend for a pure H2D use case.

  ``gin`` (:class:`HNDGather`) - NCCL GPU-Initiated Networking. Fully GPU-driven (no CPU on the
          critical path), but NCCL only exposes GIN when the communicator contains a peer that
          genuinely needs the network, so it cannot be used on a single GPU.

Design notes and validation steps live in ``HND/README.md``.
"""

__version__ = '0.2.0'

# noinspection PyUnresolvedReferences
import hnd._C as _C

HAS_GIN: bool = bool(getattr(_C, 'HAS_GIN', False))
HAS_IB: bool = bool(getattr(_C, 'HAS_IB', False))

# Topology / NIC counter helpers never depend on a specific backend
from .probe import (
    NicTrafficMonitor,
    list_rdma_devices,
    print_topology,
    read_port_counters,
)
from .bench import bench_latency, bench_wall_latency, format_latency

__all__ = [
    'HAS_GIN',
    'HAS_IB',
    'NicTrafficMonitor',
    'list_rdma_devices',
    'print_topology',
    'read_port_counters',
    'bench_latency',
    'bench_wall_latency',
    'format_latency',
]

if HAS_IB:
    from .ib_engine import IBGather, ib_list_ports, pick_device_for_gpu

    def ib_gpu_doorbell_supported() -> bool:
        """Whether NIC doorbells can be mapped into CUDA (needed by the GPU-initiated path)."""
        return bool(_C.ib_gpu_doorbell_supported())

    __all__ += ['IBGather', 'ib_list_ports', 'pick_device_for_gpu', 'ib_gpu_doorbell_supported']

if HAS_GIN:
    from .engine import HNDGather, HostWindowMode, build_nccl_comm, destroy_nccl_comm
    from .probe import probe_host_window, query_gin, try_create_gin_dev_comm

    __all__ +=['HNDGather', 'HostWindowMode', 'build_nccl_comm', 'destroy_nccl_comm',
                'probe_host_window', 'query_gin', 'try_create_gin_dev_comm']
