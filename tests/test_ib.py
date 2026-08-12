"""
Test the self-managed ibverbs loopback backend: host DDR -> NIC -> GPU HBM.

    python tests/test_ib.py
    python tests/test_ib.py --sge-sweep 1 2 4 8 16 32 --qp-sweep 1 4 16 32

No torchrun, no process group, no second GPU: a self-connected RoCE QP needs no peer.

The central comparison is RDMA READ vs RDMA WRITE+SGE. SGE semantics are asymmetric:

    READ   remote_addr = source(must be contiguous)  -> one WR per scattered entry
           sg_list     = destination (may scatter)
    WRITE  sg_list     = source      (may gather!)         -> many entries per WR
           remote_addr = destination (must be contiguous)

Our source is scattered and our destination is contiguous, so WRITE is the primitive that
matches: the NIC gathers up to `max_send_sge` host entries per work request. WRITEs also escape
the `max_rd_atomic` (~16) cap that throttles concurrent READs.
"""

import argparse
import os
import sys

# Allow running directly from a source tree built with `build.sh` (in-place extension)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import hnd
from hnd import bench_wall_latency, format_latency
from common import fill_pattern_, make_block_indices


def check(name: str, got: torch.Tensor, ref: torch.Tensor) -> bool:
    if torch.equal(got, ref):
        print(f'  [ok ] {name}')
        return True
    mismatch = (got != ref)
    num_bad = mismatch.any(dim=1).sum().item()
    first_bad = int(mismatch.any(dim=1).nonzero()[0].item())
    print(f'  [FAIL] {name}: {num_bad}/{got.size(0)} entries differ, first bad entry {first_bad}')
    return False


def build(args: argparse.Namespace, num_qps: int, device_name=None, mirror=True) -> hnd.IBGather:
    return hnd.IBGather(num_storage_entries=args.num_storage_entries,
                        num_max_fetch_entries=args.num_fetch,
                        entry_bytes=args.entry_bytes,
                        num_qps=num_qps,
                        qp_queue_depth=args.qp_queue_depth,
                        device_name=device_name or args.device,
                        gid_index=args.gid_index,
                        with_device_mirror=mirror)


def main(args: argparse.Namespace) -> int:
    assert hnd.HAS_IB, 'the ibverbs backend was not compiled (HND_ENABLE_IB=0?)'
    torch.cuda.set_device(args.gpu)

    print('=' * 108)
    print('HND-IB: ibverbs loopback gather (single GPU, no peer)')
    print('=' * 108)

    print('\n--- active RDMA ports ---')
    for p in hnd.ib_list_ports():
        if p.active:
            print(f'  {p.device_name}:{p.port_num}  {"RoCE" if p.ethernet else "IB"}  '
                  f'gid_index={p.gid_index}  mtu={p.active_mtu}')

    entry_bytes, num_fetch = args.entry_bytes, args.num_fetch
    num_bytes = num_fetch * entry_bytes

    engine = build(args, args.num_qps)
    print(f'\n{engine.describe()}')
    print(f'GPU {args.gpu} -> NIC {engine.device_name}')
    print(f'  max_rd_atomic = {engine.max_rd_atomic:<4} (concurrent READs per QP; WRITEs exempt)')
    print(f'  max_send_sge  = {engine.max_send_sge:<4} '
          f'(=> {num_fetch} entries collapse to ~{-(-num_fetch // max(1, engine.max_send_sge))} WRITE WRs)')

    fill_pattern_(engine.host_storage(), owner_rank=0)
    engine.sync_device_mirror()
    torch.cuda.synchronize()

    all_ok = True
    scattered = torch.randint(0, args.num_storage_entries, (num_fetch,),
                              device='cuda', dtype=torch.int32)
    blocked = make_block_indices(num_fetch, args.num_storage_entries, args.block)
    host_scattered, host_blocked = scattered.cpu(), blocked.cpu()

    print('\n--- correctness ---')
    ref = engine.reference_gather(scattered)
    ref_block = engine.reference_gather(blocked)

    with hnd.NicTrafficMonitor() as monitor:
        engine.gather_write(scattered)
        got = engine.read_recv(num_fetch)
        torch.cuda.synchronize()
    all_ok &= check('WRITE+SGE, scattered', got, ref)

    print('  NIC counter deltas (must be non-zero, else the NIC was bypassed):')
    if not monitor.report():
        all_ok = False

    engine.gather_write_host_indices(host_scattered)
    all_ok &= check('WRITE+SGE, host indices', engine.read_recv(num_fetch), ref)

    engine.gather_write(blocked, coalesce=True)
    all_ok &= check(f'WRITE+SGE, block={args.block}, merged', engine.read_recv(num_fetch), ref_block)

    engine.gather_write(scattered, max_sge_per_wr=1)
    all_ok &= check('WRITE, forced 1 SGE per WR', engine.read_recv(num_fetch), ref)

    engine.gather(scattered)
    all_ok &= check('READ (reference primitive)', engine.read_recv(num_fetch), ref)

    if not all_ok:
        print('\nCORRECTNESS FAILED -- skipping benchmarks')
        engine.destroy()
        return 1
    print('  all correctness checks passed')

    # ---------------------------------------------------------------- SGE sweep
    print('\n' + '=' * 108)
    print(f'SGE sweep ({num_fetch} x {entry_bytes} B = {num_bytes / 1024:.0f} KB, '
          f'qps={engine.num_qps}, host indices, WRITE)')
    print('=' * 108)
    for sge in args.sge_sweep:
        wrs = -(-num_fetch // min(sge, engine.max_send_sge))
        stats = bench_wall_latency(
            lambda: engine.gather_write_host_indices(host_scattered, max_sge_per_wr=sge),
            num_warmups=args.num_warmups, num_iters=args.num_iters)
        print(format_latency(f'  sge={sge:<3} ({wrs} WRs)', stats, num_bytes, num_fetch))

    # ---------------------------------------------------------------- QP sweep
    print('\n' + '=' * 108)
    print(f'QP sweep (WRITE with sge={args.sge_for_qp_sweep} vs READ)')
    print('=' * 108)
    best = None
    for num_qps in args.qp_sweep:
        try:
            e = build(args, num_qps, device_name=engine.device_name, mirror=False)
        except Exception as exc:
            print(f'  qps={num_qps:<4} not creatable: {str(exc)[:100]}')
            continue
        fill_pattern_(e.host_storage(), owner_rank=0)

        w = bench_wall_latency(
            lambda: e.gather_write_host_indices(host_scattered, max_sge_per_wr=args.sge_for_qp_sweep),
            num_warmups=args.num_warmups, num_iters=args.num_iters)
        r = bench_wall_latency(lambda: e.gather_host_indices(host_scattered),
                               num_warmups=args.num_warmups, num_iters=args.num_iters)
        print(f'  qps={num_qps:<4} WRITE p50 {w["p50"]:8.1f} us ({num_bytes / w["p50"] / 1e3:6.2f} GB/s)'
              f'   |   READ p50 {r["p50"]:8.1f} us ({num_bytes / r["p50"] / 1e3:6.2f} GB/s)'
              f'   |   speedup {r["p50"] / w["p50"]:5.2f}x')
        if best is None or w['p50'] < best[1]:
            best = (num_qps, w['p50'])
        e.destroy()
        del e
    print(f'\nBest WRITE config: qps={best[0]} (p50 {best[1]:.1f} us)')

    # ---------------------------------------------------------------- baselines
    print('\n' + '=' * 108)
    print(f'Variants and baselines (qps={engine.num_qps})')
    print('=' * 108)

    stats = bench_wall_latency(lambda: engine.gather_write_host_indices(host_scattered),
                               num_warmups=args.num_warmups, num_iters=args.num_iters)
    print(format_latency('  WRITE+SGE, host idx', stats, num_bytes, num_fetch))

    stats = bench_wall_latency(lambda: engine.gather_write(scattered),
                               num_warmups=args.num_warmups, num_iters=args.num_iters)
    print(format_latency('  WRITE+SGE, gpu idx (+D2H)', stats, num_bytes, num_fetch))

    stats = bench_wall_latency(
        lambda: engine.gather_write_host_indices(host_blocked, coalesce=True),
        num_warmups=args.num_warmups, num_iters=args.num_iters)
    print(format_latency(f'  WRITE+SGE, block({args.block}) merged', stats, num_bytes, num_fetch))

    stats = bench_wall_latency(lambda: engine.gather_host_indices(host_scattered),
                               num_warmups=args.num_warmups, num_iters=args.num_iters)
    print(format_latency('  READ, host idx', stats, num_bytes, num_fetch))

    print('  ' + '-' * 104)

    def zerocopy(num_sms):
        engine.zerocopy_gather(scattered, num_sms=num_sms, num_threads=256)
        torch.cuda.synchronize()

    for num_sms in args.sm_sweep:
        stats = bench_wall_latency(lambda: zerocopy(num_sms),
                                   num_warmups=args.num_warmups, num_iters=args.num_iters)
        print(format_latency(f'  zerocopy sms={num_sms}', stats, num_bytes, num_fetch))

    pinned_src = engine.host_storage()[:num_fetch].reshape(-1)
    contiguous_dst = torch.empty(num_bytes, dtype=torch.uint8, device='cuda')

    def contiguous_copy():
        contiguous_dst.copy_(pinned_src, non_blocking=True)
        torch.cuda.synchronize()

    stats = bench_wall_latency(contiguous_copy, num_warmups=args.num_warmups,
                               num_iters=args.num_iters)
    print(format_latency('  contiguous H2D memcpy', stats, num_bytes))

    print('\nNOTE: zerocopy numbers are optimistic on an idle GPU and collapse under SM')
    print('  contention, whereas the RDMA path is essentially unaffected. Compare under load.')

    engine.destroy()
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HND ibverbs loopback test')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--device', type=str, default=None, help='RDMA device, auto if omitted')
    parser.add_argument('--gid-index', type=int, default=-1)
    parser.add_argument('--entry-bytes', type=int, default=1024)
    parser.add_argument('--num-storage-entries', type=int, default=65536, help='64 MB by default')
    parser.add_argument('--num-fetch', type=int, default=1024)
    parser.add_argument('--num-qps', type=int, default=8)
    parser.add_argument('--qp-queue-depth', type=int, default=1024,
                        help='fixed SQ capacity requested for every HND QP, in WQEs; 1024 covers the default one-QP READ sweep')
    parser.add_argument('--block', type=int, default=8)
    parser.add_argument('--sge-sweep', type=int, nargs='+', default=[1, 2, 4, 8, 16, 32])
    parser.add_argument('--qp-sweep', type=int, nargs='+', default=[1, 2, 4, 8, 16, 32])
    parser.add_argument('--sge-for-qp-sweep', type=int, default=32)
    parser.add_argument('--sm-sweep', type=int, nargs='+', default=[16, 32])
    parser.add_argument('--num-warmups', type=int, default=10)
    parser.add_argument('--num-iters', type=int, default=100)
    sys.exit(main(parser.parse_args()))
