"""NIC-detour arm for SM-copy/QoS-vs-NIC dual-path H2D comparisons.

The GPU-issued arm uses ``gpu_write_gather_kernel`` in ``csrc/hnd_ib/gpu_gather.cu``;
the CPU-issued arm uses ``gather_write_host_indices`` from the same engine. This class
only owns their resources and exposes a narrow gather API; it does not claim to implement
in-kernel pause/resume or arbitrary destination scatter.
"""

from __future__ import annotations

from typing import Optional

import torch

from .ib_engine import IBGather


class NicWriteGatherPath:
    """Host pinned DDR -> NIC -> GPU HBM gather with contiguous destination entries.

    Source data is staged once into the MR-registered pinned buffer. Timed calls must use
    :meth:`host_storage` as the source of the SM native/QoS arms too, so all paths read the
    same physical host bytes. ``write_gather`` includes the host CQ completion wait.
    """

    def __init__(
        self,
        source: torch.Tensor,
        max_fetch_entries: int,
        *,
        num_qps: int = 8,
        gpu_num_qps: int = 8,
        qp_queue_depth: int = 64,
        max_sge_per_wr: int = 30,
        num_threads: int = 128,
        device_name: Optional[str] = None,
        traffic_class: int = 0,
    ) -> None:
        if source.device.type != "cpu" or source.dtype != torch.uint8 or source.dim() != 2:
            raise ValueError("source must be a 2-D CPU uint8 tensor")
        if not source.is_contiguous() or not source.is_pinned():
            raise ValueError("source must be contiguous pinned memory")
        if max_fetch_entries <= 0 or max_fetch_entries > source.size(0):
            raise ValueError("max_fetch_entries must be in [1, source.size(0)]")

        self.engine = IBGather(
            num_storage_entries=source.size(0),
            num_max_fetch_entries=max_fetch_entries,
            entry_bytes=source.size(1),
            num_qps=num_qps,
            gpu_num_qps=gpu_num_qps,
            qp_queue_depth=qp_queue_depth,
            device_name=device_name,
            with_device_mirror=False,
            traffic_class=traffic_class,
        )
        self.max_sge_per_wr = max_sge_per_wr
        self.num_threads = num_threads
        self._closed = False
        self.host_storage().copy_(source)
        self.source = source

    def host_storage(self) -> torch.Tensor:
        return self.engine.host_storage()

    def write_gather(self, src_indices: torch.Tensor) -> None:
        """Issue GPU-built RDMA WRITE/SGE requests and wait for their CQEs."""
        if self._closed:
            raise RuntimeError("NIC path is closed")
        if src_indices.device.type != "cuda" or src_indices.dim() != 1:
            raise ValueError("src_indices must be a 1-D CUDA tensor")
        if src_indices.numel() > self.engine.num_max_fetch_entries:
            raise ValueError("too many entries for the receive buffer")
        indices32 = src_indices.to(dtype=torch.int32)
        self.engine.gather_gpu(
            indices32,
            max_sge_per_wr=self.max_sge_per_wr,
            num_threads=self.num_threads,
        )

    def write_gather_cpu_host(self, src_indices: torch.Tensor) -> None:
        """Issue CPU-built WRITE/SGE requests from an existing CPU index tensor."""
        if self._closed:
            raise RuntimeError("NIC path is closed")
        if src_indices.device.type != "cpu" or src_indices.dim() != 1:
            raise ValueError("src_indices must be a 1-D CPU tensor")
        if src_indices.numel() > self.engine.num_max_fetch_entries:
            raise ValueError("too many entries for the receive buffer")
        self.engine.gather_write_host_indices(
            src_indices.to(dtype=torch.int32),
            coalesce=False,
            max_sge_per_wr=self.max_sge_per_wr,
        )

    def read_recv(self, num_entries: int) -> torch.Tensor:
        """Read completed RDMA data with the required system fence/volatile loads."""
        return self.engine.read_recv(num_entries)

    def describe(self) -> str:
        return self.engine.describe()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.engine.destroy()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
