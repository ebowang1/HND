import os
from typing import Tuple

import torch
import torch.distributed as dist


def init_dist() -> Tuple[int, int, dist.ProcessGroup]:
    """
    Initialize the process group from `torchrun` environment variables.

    Returns:
        rank, world_size, group
    """
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))

    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl', world_size=world_size, rank=rank)
    return rank, world_size, dist.group.WORLD


def dist_print(msg: str = '', rank: int = 0) -> None:
    if int(os.environ.get('RANK', 0)) == rank:
        print(msg, flush=True)


def fill_pattern_(dst: torch.Tensor, owner_rank: int, chunk: int = 2048) -> torch.Tensor:
    """
    Fill `dst` (shape `[num_entries, entry_bytes]`, dtype uint8) with a deterministic pattern
    derived from (owner rank, entry index, byte offset).

    Any rank can reproduce any other rank's expected content locally, which is what makes
    cross-rank reads verifiable. Filling proceeds in chunks so that the int64 intermediate
    never blows up for large staging buffers.
    """
    assert dst.dtype == torch.uint8 and dst.dim() == 2
    num_entries, entry_bytes = dst.shape
    byte_idx = torch.arange(entry_bytes, dtype=torch.int64, device=dst.device).unsqueeze(0)
    for begin in range(0, num_entries, chunk):
        end = min(begin + chunk, num_entries)
        entry_idx = torch.arange(begin, end, dtype=torch.int64, device=dst.device).unsqueeze(1)
        raw = (owner_rank * 1315423911 + entry_idx * 2654435761 + byte_idx * 40503) & 0xFF
        dst[begin:end].copy_(raw.to(torch.uint8))
    return dst


def make_block_indices(num_entries: int, num_storage_entries: int, block: int,
                       device: str = 'cuda') -> torch.Tensor:
    """
    Generate block-structured indices: `num_entries / block` random starts, each followed by
    `block` consecutive entries.

    This mimics paged KV-cache access and is exactly the case the run-length merge targets.
    """
    assert num_entries % block == 0
    assert num_storage_entries > block
    num_blocks = num_entries // block
    starts = torch.randint(0, num_storage_entries - block, (num_blocks, 1),
                           device=device, dtype=torch.int32)
    offsets = torch.arange(block, device=device, dtype=torch.int32).unsqueeze(0)
    return (starts + offsets).reshape(-1).contiguous()
