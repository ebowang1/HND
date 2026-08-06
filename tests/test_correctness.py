"""
Step 2: correctness of the DDR -> NIC -> HBM gather.

    torchrun --nproc-per-node=2 tests/test_correctness.py

At least 2 ranks are required: a single-rank NCCL communicator may not bring up any network
transport, in which case GIN is unavailable and even loopback cannot be issued.

Coverage:
  - loopback (`src_rank=-1`): this rank's own DDR -> its own HBM, through the NIC
  - cross-rank: a peer's DDR -> this rank's HBM
  - fused single-launch path and the split issue/wait path
  - run-length merge on block-structured indices
  - NIC counter verification, proving the data really traversed the NIC
"""

import argparse
import os
import sys

# Allow running directly from a source tree built with `build.sh` (in-place extension)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.distributed as dist

import hnd
from common import dist_print, fill_pattern_, init_dist, make_block_indices


def check(name: str, got: torch.Tensor, ref: torch.Tensor) -> bool:
    if torch.equal(got, ref):
        dist_print(f'  [ok ] {name}')
        return True
    mismatch = (got != ref)
    num_bad_entries = mismatch.any(dim=1).sum().item()
    first_bad = int(mismatch.any(dim=1).nonzero()[0].item())
    dist_print(f'  [FAIL] {name}: {num_bad_entries}/{got.size(0)} entries differ, '
               f'first bad entry {first_bad}')
    return False


def main(args: argparse.Namespace) -> int:
    rank, world_size, group = init_dist()
    assert world_size >= 2, 'use at least 2 ranks so that NCCL brings up the network transport'

    entry_bytes = args.entry_bytes
    num_storage_entries = args.num_storage_entries
    num_fetch = args.num_fetch

    dist_print(f'Config: {world_size} ranks | entry {entry_bytes} B | '
               f'storage {num_storage_entries} entries '
               f'({num_storage_entries * entry_bytes / 1024 ** 2:.0f} MB) | '
               f'fetch {num_fetch} entries '
               f'({num_fetch * entry_bytes / 1024:.0f} KB) | QPs {args.num_qps}')

    engine = hnd.HNDGather(group,
                           num_storage_entries=num_storage_entries,
                           num_max_fetch_entries=num_fetch,
                           entry_bytes=entry_bytes,
                           num_qps=args.num_qps,
                           num_threads=args.num_threads)
    dist_print(engine.describe())
    dist_print(f'Host window mode: {engine.host_window_mode.name}\n')

    # Fill this rank's pinned staging buffer with its deterministic pattern, then make it
    # visible to every peer before any RDMA READ is issued.
    fill_pattern_(engine.host_storage(), rank)
    engine.sync_device_mirror()
    torch.cuda.synchronize()
    engine.barrier()

    all_ok = True
    indices = torch.randint(0, num_storage_entries, (num_fetch,), device='cuda', dtype=torch.int32)

    dist_print('--- loopback (own DDR -> own HBM via NIC) --------------------------------')
    with hnd.NicTrafficMonitor() as monitor:
        got = engine.fetch_fused(indices, src_rank=-1).clone()
        torch.cuda.synchronize()
    ref = engine.reference_gather(indices)
    all_ok &= check('fused, scattered indices', got, ref)
    if rank == 0:
        used_nic = monitor.report()
        if not used_nic:
            print('  [!] loopback appears to bypass the NIC. Re-check with the cross-rank case;')
            print('      if only loopback shows no traffic, NCCL is short-circuiting self-reads')
            print('      and you must use a peer rank (or route C) to exercise the NIC.')

    # Split issue/wait: the hook is what enables overlapping compute with the transfer
    hook = engine.fetch(indices, src_rank=-1)
    got = hook().clone()
    torch.cuda.synchronize()
    all_ok &= check('split issue/wait', got, ref)

    dist_print('\n--- run-length merge on block indices ------------------------------------')
    block_indices = make_block_indices(num_fetch, num_storage_entries, args.block)
    ref_block = engine.reference_gather(block_indices)
    got = engine.fetch_fused(block_indices, src_rank=-1, coalesce=False).clone()
    torch.cuda.synchronize()
    all_ok &= check(f'coalesce=False, block={args.block}', got, ref_block)
    got = engine.fetch_fused(block_indices, src_rank=-1, coalesce=True).clone()
    torch.cuda.synchronize()
    all_ok &= check(f'coalesce=True,  block={args.block}', got, ref_block)

    engine.barrier()
    dist_print('\n--- cross-rank (peer DDR -> own HBM via NIC) -----------------------------')
    peer = (rank + 1) % world_size
    # Reconstruct the peer's staging buffer locally to obtain ground truth
    peer_storage = torch.empty((num_storage_entries, entry_bytes), dtype=torch.uint8, device='cuda')
    fill_pattern_(peer_storage, peer)
    with hnd.NicTrafficMonitor() as monitor:
        got = engine.fetch_fused(indices, src_rank=peer).clone()
        torch.cuda.synchronize()
    ref_peer = peer_storage[indices.to(torch.int64)]
    all_ok &= check(f'fused, src_rank={peer}', got, ref_peer)
    if rank == 0:
        monitor.report()
    del peer_storage, ref_peer

    engine.barrier()
    dist_print('')
    result = torch.tensor([1 if all_ok else 0], device='cuda', dtype=torch.int32)
    dist.all_reduce(result, op=dist.ReduceOp.MIN, group=group)
    passed = bool(result.item())
    dist_print('ALL PASSED' if passed else 'FAILURES DETECTED')

    engine.destroy()
    dist.destroy_process_group()
    return 0 if passed else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HND correctness test')
    parser.add_argument('--entry-bytes', type=int, default=1024)
    parser.add_argument('--num-storage-entries', type=int, default=65536, help='64 MB by default')
    parser.add_argument('--num-fetch', type=int, default=1024)
    parser.add_argument('--num-qps', type=int, default=8)
    parser.add_argument('--num-threads', type=int, default=512)
    parser.add_argument('--block', type=int, default=8, help='block size for the merge test')
    sys.exit(main(parser.parse_args()))
