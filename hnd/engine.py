import enum
import os
from typing import Callable, Optional, Tuple

import torch
import torch.distributed as dist

# noinspection PyUnresolvedReferences
import hnd._C as _C


class HostWindowMode(enum.IntEnum):
    """How the pinned host staging buffer is registered as a NCCL symmetric window."""

    AUTO = 0
    MAPPED_DEVICE_PTR = 1
    RAW_HOST_PTR = 2


def build_nccl_comm(group: Optional[dist.ProcessGroup]) -> Tuple[int, int, int]:
    """
    Create a dedicated NCCL communicator for HND.

    A dedicated communicator (rather than reusing the one behind `group`) keeps GIN context
    allocation independent from the rest of the job, and lets us request
    `NCCL_GIN_CONNECTION_FULL` without disturbing other collectives.

    Returns:
        comm_handle, num_ranks, rank_idx
    """
    if group is None:
        # Single-rank: NCCL may not bring up any network transport, so GIN can be missing.
        # Useful only for capability probing, not for the real data path.
        unique_id = _C.get_nccl_unique_id()
        return _C.create_nccl_comm(1, 0, unique_id), 1, 0

    rank, world_size = group.rank(), group.size()

    # Every rank generates an ID so that the buffer length is known without extra messaging;
    # only rank 0's copy survives the broadcast.
    buffer = torch.tensor(_C.get_nccl_unique_id(), dtype=torch.uint8, device='cuda')
    try:
        src = dist.get_global_rank(group, 0)
    except AttributeError:
        src = 0
    dist.broadcast(buffer, src=src, group=group)
    return _C.create_nccl_comm(world_size, rank, buffer.cpu().tolist()), world_size, rank


def destroy_nccl_comm(comm_handle: int) -> None:
    _C.destroy_nccl_comm(comm_handle)


class HNDGather:
    """
    Discrete gather over the DDR -> NIC -> HBM path.

    Memory model:
        - `host_storage()` is a pinned CPU tensor of shape `[num_storage_entries, entry_bytes]`.
          Producers write the payload here; it is registered as an RDMA-readable window.
        - `fetch*()` pulls `indices.numel()` entries into a pre-allocated HBM buffer and
          returns a view of shape `[num_entries, entry_bytes]`.

    The window is symmetric, so rank `i` can read rank `j`'s staging buffer at the same
    offset. Passing `src_rank=-1` reads this rank's own DDR, i.e. NIC loopback.

    Arguments:
        group: process group used to bootstrap a dedicated NCCL communicator. `None` means
            single-rank mode (probing only).
        num_storage_entries: capacity of the host staging buffer, in entries.
        num_max_fetch_entries: capacity of the HBM receive buffer, in entries.
        entry_bytes: fixed payload size per entry. Must be a multiple of 16.
        num_qps: number of GIN contexts, one per CTA. More QPs raise message rate but add
            doorbell contention; sweep it with `tests/test_latency.py`.
        num_threads: threads per CTA. Only one lane per warp writes work-queue entries, so
            this effectively sets how many WQE writers run concurrently per QP.
        sl_idx: InfiniBand service level, for traffic isolation.
        host_window_mode: pin the registration mode. Leave at AUTO only when all ranks are
            homogeneous, since window registration is a collective operation.
        with_device_mirror: allocate an HBM copy of the storage, needed by `reference_gather`.
    """

    def __init__(self,
                 group: Optional[dist.ProcessGroup],
                 num_storage_entries: int,
                 num_max_fetch_entries: int,
                 entry_bytes: int = 1024,
                 num_qps: int = 8,
                 num_threads: int = 512,
                 sl_idx: int = 3,
                 host_window_mode: HostWindowMode = HostWindowMode.AUTO,
                 with_device_mirror: bool = True):
        assert entry_bytes > 0 and entry_bytes % 16 == 0, 'entry_bytes must be a multiple of 16'
        assert num_qps > 0 and 32 <= num_threads <= 1024 and num_threads % 32 == 0

        if 'HND_HOST_WINDOW_MODE' in os.environ and host_window_mode == HostWindowMode.AUTO:
            host_window_mode = HostWindowMode(int(os.environ['HND_HOST_WINDOW_MODE']))

        self.group = group
        self.entry_bytes = entry_bytes
        self.num_storage_entries = num_storage_entries
        self.num_max_fetch_entries = num_max_fetch_entries
        self.num_qps = num_qps
        self.num_threads = num_threads

        self._comm_handle, self.num_ranks, self.rank_idx = build_nccl_comm(group)
        self.runtime = _C.GatherEngine(
            self._comm_handle, self.num_ranks, self.rank_idx,
            num_storage_entries, num_max_fetch_entries, entry_bytes,
            num_qps, num_threads, sl_idx, int(host_window_mode), with_device_mirror)
        self._destroyed = False

    # ------------------------------------------------------------------ buffers

    def host_storage(self) -> torch.Tensor:
        """Pinned CPU view of the RDMA source buffer, shape `[num_storage_entries, entry_bytes]`."""
        return self.runtime.host_storage_tensor()

    def host_storage_device_alias(self) -> torch.Tensor:
        """Device-visible alias of the same pinned buffer (used by the zero-copy baseline)."""
        return self.runtime.host_storage_device_alias()

    def device_mirror(self) -> torch.Tensor:
        """HBM copy of the storage, populated by `sync_device_mirror()`."""
        return self.runtime.device_mirror_tensor()

    def sync_device_mirror(self) -> None:
        """One big contiguous H2D memcpy of the whole staging buffer (copy-engine path)."""
        self.runtime.sync_device_mirror()

    # ------------------------------------------------------------------ fetch

    def fetch(self, indices: torch.Tensor, src_rank: int = -1,
              coalesce: bool = False) -> Callable[[], torch.Tensor]:
        """
        Issue the gather and return a hook. Enqueue independent compute before calling the
        hook to overlap the transfer.

        Arguments:
            indices: 1-D int32 CUDA tensor of entry indices into the source staging buffer.
            src_rank: which rank's host memory to read. `-1` means this rank (NIC loopback).
            coalesce: merge runs of consecutive indices into single larger messages.

        Returns:
            hook: calling it enqueues the completion wait and returns the received tensor.
        """
        return self.runtime.fetch(indices, src_rank, coalesce)

    def fetch_fused(self, indices: torch.Tensor, src_rank: int = -1,
                    coalesce: bool = False) -> torch.Tensor:
        """
        Single-launch gather: issue, ring the doorbell and wait for completion inside one
        kernel. Removes one launch (~3-4 us) from the critical path, so this is the preferred
        entry point for latency-sensitive use.
        """
        return self.runtime.fetch_fused(indices, src_rank, coalesce)

    # ------------------------------------------------------------------ baselines

    def zerocopy_gather(self, indices: torch.Tensor, num_sms: int = 16,
                        num_threads: int = 256) -> torch.Tensor:
        """Baseline A: SMs read host DDR directly over PCIe. The NIC is not involved."""
        return self.runtime.zerocopy_gather(indices, num_sms, num_threads)

    def memcpy_gather(self, indices: torch.Tensor) -> torch.Tensor:
        """
        Baseline B: one `cudaMemcpyAsync` per entry. Includes the mandatory device-to-host
        copy of the indices plus a stream synchronization, which is intrinsic to this approach.
        """
        return self.runtime.memcpy_gather(indices)

    def reference_gather(self, indices: torch.Tensor) -> torch.Tensor:
        """Ground truth, gathered on device from the HBM mirror."""
        return self.runtime.reference_gather(indices)

    # ------------------------------------------------------------------ misc

    def describe(self) -> str:
        return self.runtime.describe()

    @property
    def host_window_mode(self) -> HostWindowMode:
        return HostWindowMode(self.runtime.get_host_window_mode())

    def barrier(self) -> None:
        if self.group is not None:
            dist.barrier(self.group)
            torch.cuda.synchronize()

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        self.runtime.destroy()
        _C.destroy_nccl_comm(self._comm_handle)

    def __del__(self):
        # noinspection PyBroadException
        try:
            self.destroy()
        except Exception:
            pass
