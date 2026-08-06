"""
Step 3: latency benchmark and baseline comparison.

    torchrun --nproc-per-node=2 tests/test_latency.py

The point of this script is not to show that the NIC path is fast in absolute terms -- for a
contiguous 1 MB payload a plain H2D memcpy will always win, since the NIC caps out at
~50 GB/s while PCIe Gen5 x16 reaches ~55-64 GB/s. The point is to show whether it wins on
*scattered* access, where the alternatives must either pay per-block launch overhead, or pack
on the CPU, or burn SMs on inefficient PCIe reads.

Baselines:
  contiguous H2D memcpy   theoretical floor, not a real alternative (data is scattered)
  zero-copy SM gather     strongest real competitor: same semantics, no NIC, but burns SMs
  per-entry memcpy        what you would naively write; includes the forced D2H index copy
"""

import argparse
import os
import sys

# Allow running directly from a source tree built with `build.sh` (in-place extension)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.distributed as dist

import hnd
from hnd import bench_latency, format_latency
from common import dist_print, init_dist, make_block_indices


def build_engine(group, args: argparse.Namespace, num_qps: int) -> hnd.HNDGather:
    return hnd.HNDGather(group,
                         num_storage_entries=args.num_storage_entries,
                         num_max_fetch_entries=args.num_fetch,
                         entry_bytes=args.entry_bytes,
                         num_qps=num_qps,
                         num_threads=args.num_threads)


def main(args: argparse.Namespace) -> int:
    rank, world_size, group = init_dist()
    assert world_size >= 2, 'use at least 2 ranks so that NCCL brings up the network transport'

    entry_bytes, num_fetch = args.entry_bytes, args.num_fetch
    num_bytes = num_fetch * entry_bytes
    peer = (rank + 1) % world_size if args.cross_rank else -1

    dist_print(f'Config: {world_size} ranks | entry {entry_bytes} B | '
               f'fetch {num_fetch} entries = {num_bytes / 1024:.0f} KB | '
               f'source: {"peer rank " + str(peer) if peer >= 0 else "loopback (own DDR)"}')
    dist_print(f'Iterations: {args.num_iters} (warmup {args.num_warmups}), '
               f'CUDA graph: {args.cuda_graph}\n')

    scattered = torch.randint(0, args.num_storage_entries, (num_fetch,),
                              device='cuda', dtype=torch.int32)
    blocked = make_block_indices(num_fetch, args.num_storage_entries, args.block)

    def bench(fn):
        return bench_latency(fn, num_warmups=args.num_warmups, num_iters=args.num_iters,
                             use_cuda_graph=args.cuda_graph)

    # ---------------------------------------------------------------- QP sweep
    dist_print('=' * 104)
    dist_print('RDMA gather: QP sweep (fused single-launch path, scattered indices)')
    dist_print('=' * 104)
    best_qps, best_p50 = None, None
    for num_qps in args.qp_sweep:
        engine = build_engine(group, args, num_qps)
        engine.host_storage().fill_(rank + 1)
        torch.cuda.synchronize()
        engine.barrier()

        stats = bench(lambda: engine.fetch_fused(scattered, src_rank=peer))
        dist_print(format_latency(f'  qps={num_qps:<3} fused', stats, num_bytes, num_fetch))
        if best_p50 is None or stats['p50'] < best_p50:
            best_qps, best_p50 = num_qps, stats['p50']

        engine.barrier()
        engine.destroy()
        del engine

    dist_print(f'\nBest QP count: {best_qps} (p50 {best_p50:.1f} us)\n')

    # ---------------------------------------------------------------- variants + baselines
    engine = build_engine(group, args, best_qps)
    engine.host_storage().fill_(rank + 1)
    engine.sync_device_mirror()
    torch.cuda.synchronize()
    engine.barrier()

    dist_print('=' * 104)
    dist_print(f'Variants and baselines (qps={best_qps})')
    dist_print('=' * 104)

    stats = bench(lambda: engine.fetch_fused(scattered, src_rank=peer))
    dist_print(format_latency('  rdma fused scattered', stats, num_bytes, num_fetch))

    def split_path():
        engine.fetch(scattered, src_rank=peer)()

    stats = bench(split_path)
    dist_print(format_latency('  rdma split issue+wait', stats, num_bytes, num_fetch))

    stats = bench(lambda: engine.fetch_fused(blocked, src_rank=peer, coalesce=False))
    dist_print(format_latency(f'  rdma blocked({args.block}) no-merge', stats, num_bytes, num_fetch))

    stats = bench(lambda: engine.fetch_fused(blocked, src_rank=peer, coalesce=True))
    dist_print(format_latency(f'  rdma blocked({args.block}) merged', stats, num_bytes,
                              num_fetch // args.block))

    dist_print('  ' + '-' * 100)

    # Baseline: zero-copy SM gather, swept over SM count
    for num_sms in args.sm_sweep:
        stats = bench(lambda: engine.zerocopy_gather(scattered, num_sms=num_sms,
                                                     num_threads=args.num_threads))
        dist_print(format_latency(f'  zerocopy sms={num_sms:<3}', stats, num_bytes, num_fetch))

    # Baseline: one contiguous H2D memcpy of the same total size (floor, not an alternative)
    pinned_src = engine.host_storage()[:num_fetch].reshape(-1)
    contiguous_dst = torch.empty(num_bytes, dtype=torch.uint8, device='cuda')
    stats = bench(lambda: contiguous_dst.copy_(pinned_src, non_blocking=True))
    dist_print(format_latency('  contiguous H2D memcpy', stats, num_bytes))

    # Baseline: per-entry memcpy. Synchronizes internally, so CUDA graphs cannot be used and
    # the reported number includes the mandatory device-to-host index copy.
    if args.with_memcpy_gather:
        stats = bench_latency(lambda: engine.memcpy_gather(scattered),
                              num_warmups=5, num_iters=max(10, args.num_iters // 10),
                              use_cuda_graph=False)
        dist_print(format_latency(f'  per-entry memcpy x{num_fetch}', stats, num_bytes, num_fetch))

    dist_print('')
    dist_print('Reading the results:')
    dist_print('  - `rdma fused` vs `zerocopy`: the real comparison. RDMA must win on latency')
    dist_print('    or free up enough SMs to matter, otherwise use zero-copy instead.')
    dist_print('  - `blocked merged` vs `no-merge`: the payoff of collapsing consecutive indices.')
    dist_print('  - `contiguous H2D memcpy`: the floor. The gap is the price of being scattered.')

    engine.barrier()
    engine.destroy()
    dist.destroy_process_group()
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HND latency benchmark')
    parser.add_argument('--entry-bytes', type=int, default=1024)
    parser.add_argument('--num-storage-entries', type=int, default=65536)
    parser.add_argument('--num-fetch', type=int, default=1024)
    parser.add_argument('--num-threads', type=int, default=512)
    parser.add_argument('--block', type=int, default=8)
    parser.add_argument('--qp-sweep', type=int, nargs='+', default=[1, 2, 4, 8, 16])
    parser.add_argument('--sm-sweep', type=int, nargs='+', default=[8, 16, 32])
    parser.add_argument('--num-warmups', type=int, default=20)
    parser.add_argument('--num-iters', type=int, default=200)
    parser.add_argument('--cuda-graph', action='store_true',
                        help='replay through a CUDA graph to remove launch overhead')
    parser.add_argument('--cross-rank', action='store_true',
                        help='read a peer rank DDR instead of doing NIC loopback')
    parser.add_argument('--with-memcpy-gather', action='store_true',
                        help='also measure the per-entry cudaMemcpyAsync baseline (slow)')
    sys.exit(main(parser.parse_args()))
