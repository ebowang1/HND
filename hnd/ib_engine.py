"""
Self-managed ibverbs loopback backend: host DDR -> NIC -> GPU HBM.

Unlike the GIN backend this needs no NCCL communicator, no peer rank and no second GPU. A
self-connected RoCE queue pair is sufficient, because both endpoints of the transfer are
local: the NIC DMA-reads registered host memory and DMA-writes registered GPU memory.
"""

import os
from typing import List, Optional

import torch

# noinspection PyUnresolvedReferences
import hnd._C as _C


def ib_list_ports() -> List['_C.PortInfo']:
    """Enumerate local RDMA ports with their RoCE v2 GID index."""
    return _C.ib_list_ports()


def pick_device_for_gpu(gpu_index: Optional[int] = None) -> str:
    """
    Choose an RDMA device for a GPU.

    Selection order:
      1. `HND_IB_DEVICE` environment variable, if set.
      2. `mlx5_bond_<gpu_index+1>` when that device exists and is active. On these H20 nodes
         there are exactly 8 bond devices for 8 GPUs, and `nvidia-smi topo -m` shows each GPU
         sits behind the same PCIe switch (PIX) as its matching bond -- which is what makes the
         NIC->HBM write stay off the root complex.
      3. The first active device, preferring bonds.

    The mapping in (2) is a naming heuristic; verify against `nvidia-smi topo -m` and override
    with `HND_IB_DEVICE` if the topology differs.
    """
    if 'HND_IB_DEVICE' in os.environ:
        return os.environ['HND_IB_DEVICE']

    ports = [p for p in ib_list_ports() if p.active and p.gid_index >= 0]
    assert ports, 'no active RDMA port with a usable GID was found'
    names = {p.device_name for p in ports}

    if gpu_index is None:
        gpu_index = torch.cuda.current_device()
    preferred = f'mlx5_bond_{gpu_index + 1}'
    if preferred in names:
        return preferred

    bonds = sorted(p.device_name for p in ports if 'bond' in p.device_name)
    return bonds[0] if bonds else sorted(names)[0]


class IBGather:
    """
    Discrete gather over `DDR -> NIC -> HBM` using a self-connected RoCE QP set.

    Arguments:
        num_storage_entries: capacity of the pinned host staging buffer, in entries.
        num_max_fetch_entries: capacity of the HBM receive buffer, in entries.
        entry_bytes: fixed payload per entry; must be a multiple of 16.
        num_qps: number of loopback queue pairs.
        qp_queue_depth: fixed send-queue capacity requested for every QP, in WQEs.

            This is the single most important knob. An RDMA READ occupies a slot in the QP's
            outstanding-read budget (`max_rd_atomic`, typically 16 on CX7), so one QP can only
            keep 16 reads in flight and serializes a 1024-message batch into ~64 round trips.
            Reaching full concurrency needs roughly `num_entries / max_rd_atomic` QPs.
            Read the actual limit from `max_rd_atomic` after construction.

        device_name: RDMA device; `None` auto-selects via `pick_device_for_gpu`.
        gid_index: RoCE v2 GID index; `-1` auto-detects (prefers IPv4-mapped).
        sl: service level for traffic isolation.
        with_device_mirror: allocate an HBM copy of the storage for `reference_gather`.
    """

    def __init__(self,
                 num_storage_entries: int,
                 num_max_fetch_entries: int,
                 entry_bytes: int = 1024,
                 num_qps: int = 8,
                 qp_queue_depth: int = 64,
                 gpu_num_qps: int = 0,
                 device_name: Optional[str] = None,
                 port_num: int = 1,
                 gid_index: int = -1,
       sl: int = 3,
      with_device_mirror: bool = True,
              traffic_class: int = 0,
 egress_device_name: Optional[str] = None):
        assert entry_bytes > 0 and entry_bytes % 4 == 0, 'entry_bytes must be a multiple of 4'
        assert num_qps > 0
        assert qp_queue_depth > 0, 'qp_queue_depth must be positive'

        if device_name is None:
            device_name = pick_device_for_gpu()

        self.device_name = device_name
        self.egress_device_name = egress_device_name or ''
        self.entry_bytes = entry_bytes
        self.num_storage_entries = num_storage_entries
        self.num_max_fetch_entries = num_max_fetch_entries
        self.runtime = _C.IBGatherEngine(
            device_name, port_num, gid_index,
            num_storage_entries, num_max_fetch_entries, entry_bytes,
      num_qps, sl, with_device_mirror, gpu_num_qps,
       traffic_class, self.egress_device_name, qp_queue_depth)
        self._destroyed = False

    # ------------------------------------------------------------------ buffers

    def host_storage(self) -> torch.Tensor:
        """Pinned CPU view of the RDMA source buffer, `[num_storage_entries, entry_bytes]`."""
        return self.runtime.host_storage_tensor()

    def host_storage_device_alias(self) -> torch.Tensor:
        """Device-visible alias of the same pinned buffer (for the zero-copy baseline)."""
        return self.runtime.host_storage_device_alias()

    def device_mirror(self) -> torch.Tensor:
        return self.runtime.device_mirror_tensor()

    def sync_device_mirror(self) -> None:
        """One contiguous H2D memcpy of the whole staging buffer (copy-engine path)."""
        self.runtime.sync_device_mirror()

    # ------------------------------------------------------------------ gather

    def gather(self, indices: torch.Tensor, coalesce: bool = False,
               timeout_ms: int = 5000) -> torch.Tensor:
        """
        Gather with GPU-resident indices using RDMA READ (one work request per entry).

        Kept as a reference point. For a scattered source this is the wrong primitive: a READ's
        remote address must be contiguous, so each entry needs its own work request and each one
        consumes an outstanding-read slot (`max_rd_atomic`). Prefer :meth:`gather_write`.
        """
        return self.runtime.gather(indices, coalesce, timeout_ms)

    def gather_host_indices(self, indices: torch.Tensor, coalesce: bool = False,
                            timeout_ms: int = 5000) -> torch.Tensor:
        """RDMA READ with host-resident indices: isolates the pure RDMA cost."""
        return self.runtime.gather_host_indices(indices, coalesce, timeout_ms)

    def gather_write(self, indices: torch.Tensor, coalesce: bool = False,
                     max_sge_per_wr: int = 32, timeout_ms: int = 5000) -> torch.Tensor:
        """
        Gather with GPU-resident indices using RDMA WRITE with a multi-SGE gather list.

        This is the primitive that fits the workload. A WRITE's scatter/gather list describes
        the *local* side, so the NIC collects up to `max_sge_per_wr` scattered host entries per
        work request and writes them into one contiguous GPU range. A 1024-entry batch collapses
        to about `1024 / max_send_sge` work requests, and WRITEs are not charged against
        `max_rd_atomic` at all.

        Arguments:
            indices: 1-D int32 CUDA tensor of source entry indices.
            coalesce: merge runs of consecutive indices before grouping into SGEs; the two
                optimizations compound.
            max_sge_per_wr: capped internally by the device's `max_send_sge`.
        """
        return self.runtime.gather_write(indices, coalesce, max_sge_per_wr, timeout_ms)

    def gather_write_host_indices(self, indices: torch.Tensor, coalesce: bool = False,
                                  max_sge_per_wr: int = 32,
                                  timeout_ms: int = 5000) -> torch.Tensor:
        """RDMA WRITE + SGE with host-resident indices: the pure RDMA cost of the fast path."""
        return self.runtime.gather_write_host_indices(indices, coalesce, max_sge_per_wr, timeout_ms)

    def load_d2h_source(self, source: torch.Tensor) -> None:
        """Load contiguous CUDA entries that `scatter_read_host_indices` spills to host cache."""
        self.runtime.load_d2h_source(source)

    def scatter_read_host_indices(self, indices: torch.Tensor, max_sge_per_wr: int = 32,
                                  timeout_ms: int = 5000) -> None:
        """
        Spill contiguous GPU entries into indexed Host cache slots via multi-SGE RDMA READ.

        For every position ``j``, ``host_storage()[indices[j]]`` receives GPU source entry ``j``.
        Indices must be a contiguous CPU int32 tensor.
        """
        self.runtime.scatter_read_host_indices(indices, max_sge_per_wr, timeout_ms)

    def read_recv(self, num_entries: int) -> torch.Tensor:
        """
        Read the receive buffer safely after a transfer.

        Use this instead of `.clone()`. GPUDirect RDMA writes bypass the GPU caches, so a plain
        copy can observe stale L2 lines; this path issues a system-scope fence plus volatile
        loads and does not stall the device.
        """
        return self.runtime.read_recv(num_entries)

    def gather_gpu(self, indices: torch.Tensor, max_sge_per_wr: int = 32,
                   num_threads: int = 128, timeout_ms: int = 5000) -> torch.Tensor:
        """
        Scheme 1: GPU-initiated gather. Requires `gpu_num_qps > 0` at construction.

        A CUDA kernel builds the work requests directly from GPU-resident indices, so the index
        array never leaves the device and the CPU is off the request-building path (worth ~11 us
        of D2H plus synchronization). One CTA drives one queue pair; one warp builds one work
        request, with lanes filling the 16-byte data segments in parallel.

        Measured on H20 + CX7, 1024 x 1KB, sweeping CTAs x threads per CTA:

            best        8 CTAs, 128 threads   40.3 us   (4 warps per queue pair)
            too few1 CTA,  128 threads   63.6 us   (one queue pair cannot saturate)
            too many    4 CTAs, 256 threads  117.5 us   (8 warps per queue pair)
            worst       1 CTA,  512 threads  131.4 us   (16 warps per queue pair)

        The cliff is reproducible and is about *concurrent warps per queue pair*, not about the
        total CTA count: the send queue lives in write-combining host memory, and once more than
        ~4-5 warps store into the same queue at once the WC buffers thrash and each 512-byte WQE
        degenerates into many small PCIe transactions. Keep `num_threads` at 128 and scale the
        CTA count instead.

        Even at its best this only beats :meth:`gather_write` on the same input by 8%
        (40.3 vs 43.8 us), because the kernel launch plus the WQE stores crossing PCIe eat most
        of the~11 us the D2H copy would have cost. And under SM contention it collapses by ~58x
        (2365 us) while :meth:`gather_write` is completely unaffected. Prefer scheme 2 unless the
        GPU is known to be idle.

        Completions are still reaped on the host, which requires no CQ mapping and only spins on
        already-issued work.
        """
        assert self.gpu_num_qps > 0, 'construct with gpu_num_qps > 0 to use the GPU-initiated path'
        return self.runtime.gather_gpu(indices, max_sge_per_wr, num_threads, timeout_ms)

    # ------------------------------------------------------------------ baselines

    def zerocopy_gather(self, indices: torch.Tensor, num_sms: int = 16,
                        num_threads: int = 256) -> torch.Tensor:
        """Baseline: SMs read host DDR directly over PCIe. The NIC is not involved."""
        return self.runtime.zerocopy_gather(indices, num_sms, num_threads)

    def reference_gather(self, indices: torch.Tensor) -> torch.Tensor:
        """Ground truth, gathered on device from the HBM mirror."""
        return self.runtime.reference_gather(indices)

    # ------------------------------------------------------------------ misc

    def describe(self) -> str:
        return self.runtime.describe()

    def write_sq_stats(self) -> str:
        """Return the last S2/S2host WRITE+SGE submission's SQ depth diagnostics."""
        return self.runtime.write_sq_stats()

    @property
    def max_rd_atomic(self) -> int:
        """Hardware cap on concurrent RDMA READs *per QP*. Does not apply to WRITEs."""
        return self.runtime.get_max_rd_atomic()

    @property
    def max_send_sge(self) -> int:
        """Hardware cap on SGEs per work request, i.e. how many scattered entries the NIC can
        gather into one contiguous remote write."""
        return self.runtime.get_max_send_sge()

    @property
    def num_qps(self) -> int:
        return self.runtime.get_num_qps()

    @property
    def gpu_num_qps(self) -> int:
        """Number of queue pairs dedicated to the GPU-initiated path (0 if disabled)."""
        return self.runtime.get_gpu_num_qps()

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        self.runtime.destroy()

    def __del__(self):
        # noinspection PyBroadException
        try:
            self.destroy()
        except Exception:
            pass
