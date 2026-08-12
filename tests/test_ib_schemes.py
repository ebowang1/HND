"""
Compare the two DDR -> NIC -> HBM schemes on a single GPU, with no peer and no NCCL.

    python tests/test_ib_schemes.py
    python tests/test_ib_schemes.py --contend        # also measure under SM contention

Scheme 1 (`gather_gpu`)    GPU-initiated. A kernel builds the WQEs from GPU-resident indices,
                           so the CPU never sees them. Costs SM occupancy; every WQE store
                           crosses PCIe.
Scheme 2 (`gather_write`)  CPU-initiated. Uses RDMA WRITE with a multi-SGE gather list so the
                           NIC collects scattered host entries itself. Uses no SMs at all.

Both rely on the same insight about SGE direction: a WRITE's scatter/gather list describes the
*local* side, so it can gather from scattered host memory into one contiguous remote range. A
READ cannot (its remote side must be contiguous), which is why READ needs one work request per
entry and is throttled by `max_rd_atomic`.
"""

import argparse
import os
import subprocess
import sys
import time
from typing import Callable


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import hnd
from hnd import bench_wall_latency, format_latency
from common import fill_pattern_, make_block_indices

_CONTENDER = r'''
import time, torch
torch.cuda.set_device({gpu})
a = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
b = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
deadline = time.time() + {seconds}
while time.time() < deadline:
    for _ in range(50):
        c = a @ b
    torch.cuda.synchronize()
'''


def check(name: str, got: torch.Tensor, ref: torch.Tensor) -> bool:
    if torch.equal(got, ref):
        print(f'  [ok ] {name}')
        return True
    mismatch = (got != ref)
    num_bad = mismatch.any(dim=1).sum().item()
    first_bad = int(mismatch.any(dim=1).nonzero()[0].item())
    print(f'  [FAIL] {name}: {num_bad}/{got.size(0)} entries differ, first bad {first_bad}')
    return False


def live_measure(label: str, fn: Callable[[], object], num_bytes: int, num_messages: int,
                 args: argparse.Namespace) -> dict[str, float]:
    """Run a synchronous workload continuously and emit one latency window at a time."""
    for _ in range(args.num_warmups):
        fn()

    window_samples: list[float] = []
    measured = 0
    last_stats: dict[str, float] | None = None

    total = 'infinite' if args.live_forever else str(args.num_iters)

    try:
        while args.live_forever or measured < args.num_iters:
            start = time.perf_counter()
            fn()
            window_samples.append((time.perf_counter() - start) * 1e6)
            measured += 1

            final_window = not args.live_forever and measured == args.num_iters
            if len(window_samples) < args.live_report_every and not final_window:
                continue

            ordered = sorted(window_samples)
            avg_us = sum(window_samples) / len(window_samples)
            p99_us = ordered[min(len(ordered) - 1, round(0.99 * (len(ordered) - 1)))]
            avg_gbs = num_bytes / avg_us / 1e3
            msg_rate = num_messages / avg_us
            print(f'[HND-LIVE] workload={label.strip()} iter={measured}/{total} '
                  f'window={len(window_samples)} avg_us={avg_us:.1f} '
                  f'avg_GB/s={avg_gbs:.2f} p99_us={p99_us:.1f} '
                  f'Mmsg/s={msg_rate:.2f}', flush=True)
            last_stats = {'p50': ordered[len(ordered) // 2], 'p99': p99_us,
                          'min': ordered[0], 'mean': avg_us}
            window_samples.clear()
    except KeyboardInterrupt:
        print('\n[HND-LIVE] stopped by user', flush=True)

    return last_stats or {'p50': float('nan'), 'p99': float('nan'),
                          'min': float('nan'), 'mean': float('nan')}


def main(args: argparse.Namespace) -> int:
    assert hnd.HAS_IB, 'the ibverbs backend was not compiled'
    assert args.live_report_every >= 0, '--live-report-every must be non-negative'
    assert args.live_forever or args.num_iters > 0, '--num-iters must be positive'
    torch.cuda.set_device(args.gpu)

    print('=' * 104)
    print('HND-IB: GPU-initiated (scheme 1) vs CPU-initiated WRITE+SGE (scheme 2)')
    print('=' * 104)
    print(f'\nGPU doorbell mapping supported: {hnd.ib_gpu_doorbell_supported()}')

    num_fetch, entry_bytes = args.num_fetch, args.entry_bytes
    num_bytes = num_fetch * entry_bytes

    engine = hnd.IBGather(num_storage_entries=args.num_storage_entries,
                          num_max_fetch_entries=num_fetch,
                          entry_bytes=entry_bytes,
                          num_qps=args.num_qps,
                          qp_queue_depth=args.qp_queue_depth,
                          gpu_num_qps=args.gpu_num_qps,
                          device_name=args.device,
                          gid_index=args.gid_index,
                          sl=args.sl,
                          traffic_class=args.traffic_class,
                          egress_device_name=args.egress_device)
    print(f'\n{engine.describe()}')
    print(f'\nmax_send_sge={engine.max_send_sge}, max_rd_atomic={engine.max_rd_atomic}, '
          f'cpu_qps={engine.num_qps}, gpu_qps={engine.gpu_num_qps}')

    fill_pattern_(engine.host_storage(), owner_rank=0)
    engine.sync_device_mirror()
    torch.cuda.synchronize()

    scattered = torch.randint(0, args.num_storage_entries, (num_fetch,),
                              device='cuda', dtype=torch.int32)
    blocked = make_block_indices(num_fetch, args.num_storage_entries, args.block)
    host_scattered, host_blocked = scattered.cpu(), blocked.cpu()
    ref = engine.reference_gather(scattered)
    ref_block = engine.reference_gather(blocked)

    print('\n--- correctness ---')
    all_ok = True

    engine.gather_write(scattered)
    all_ok &= check('scheme 2: CPU WRITE+SGE', engine.read_recv(num_fetch), ref)

    with hnd.NicTrafficMonitor() as monitor:
        engine.gather_gpu(scattered)
        got = engine.read_recv(num_fetch)
        torch.cuda.synchronize()
    all_ok &= check('scheme 1: GPU-initiated', got, ref)
    print('  NIC counters for the GPU-initiated transfer:')
    if not monitor.report():
        all_ok = False

    engine.gather_gpu(scattered, max_sge_per_wr=1)
    all_ok &= check('scheme 1: forced 1 SGE per WR', engine.read_recv(num_fetch), ref)

    engine.gather_gpu(blocked)
    all_ok &= check('scheme 1: block indices', engine.read_recv(num_fetch), ref_block)

    # Repeat to prove the persistent producer index wraps correctly across launches
    for _ in range(8):
        engine.gather_gpu(scattered)
    all_ok &= check('scheme 1: after 8 more launches (SQ wrap)', engine.read_recv(num_fetch), ref)

    if not all_ok:
        print('\nCORRECTNESS FAILED -- skipping benchmarks')
        engine.destroy()
        return 1
    print('  all correctness checks passed')

    # ------------------------------------------------------------------ benchmarks
    def measure(label_stats):
        for label, fn, msgs in label_stats:
            if args.live_report_every > 0:
                stats = live_measure(label, fn, num_bytes, msgs, args)
            else:
                stats = bench_wall_latency(fn, num_warmups=args.num_warmups,
                                           num_iters=args.num_iters)
                print(format_latency(label, stats, num_bytes, msgs))
            yield label, stats


    def zerocopy():
        engine.zerocopy_gather(scattered, num_sms=32, num_threads=256)
        torch.cuda.synchronize()

    pinned_src = engine.host_storage()[:num_fetch].reshape(-1)
    contiguous_dst = torch.empty(num_bytes, dtype=torch.uint8, device='cuda')

    def contiguous_copy():
        contiguous_dst.copy_(pinned_src, non_blocking=True)
        torch.cuda.synchronize()

    workloads = [
        ('  s1: gpu-initiated',
         lambda: engine.gather_gpu(scattered, max_sge_per_wr=args.max_sge,
                                   num_threads=args.gpu_threads), num_fetch),
        ('  s2: cpu WRITE+SGE (gpu idx)',
         lambda: engine.gather_write(scattered, max_sge_per_wr=args.max_sge), num_fetch),
        ('  s2: cpu WRITE+SGE (host idx)',
         lambda: engine.gather_write_host_indices(host_scattered,
                                                 max_sge_per_wr=args.max_sge), num_fetch),
        ('  s2: cpu WRITE, block no-merge',
         lambda: engine.gather_write_host_indices(host_blocked,
                                                 max_sge_per_wr=args.max_sge), num_fetch),
        ('  s2: cpu WRITE, block merged',
         lambda: engine.gather_write_host_indices(host_blocked, coalesce=True,
                                                 max_sge_per_wr=args.max_sge), num_fetch),
        ('  baseline: zerocopy sms=32', zerocopy, num_fetch),
        ('  baseline: contiguous memcpy', contiguous_copy, None),
    ]
    if args.only:
        workloads = [w for w in workloads if args.only in w[0]]
        assert workloads, f'--only {args.only!r} matched no workload'

    if args.live_forever:
        assert args.live_report_every > 0, '--live-forever requires --live-report-every > 0'
        assert len(workloads) == 1, '--live-forever requires --only to select exactly one workload'
    if args.live_report_every > 0:
        assert not args.contend, 'live reporting and --contend cannot be combined in one invocation'

    print('\n' + '=' * 104)
    print('GPU idle')
    print('=' * 104)
    idle = dict(measure(workloads))

    if not args.contend:
        print('\nRun with --contend to measure under SM contention, which is where the')
        print('CPU-initiated scheme structurally wins (it needs no SMs at all).')
        engine.destroy()
        return 0

    # ------------------------------------------------------------------ contended
    print('\n' + '=' * 104)
    print('SM contention (separate process saturating the GPU)')
    print('=' * 104)
    script = _CONTENDER.format(gpu=args.gpu, seconds=args.contend_seconds)
    contender = subprocess.Popen([sys.executable, '-c', script],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(args.contend_warmup)
        util = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader', '-i',
             str(args.gpu)], capture_output=True, text=True).stdout.strip()
        print(f'GPU utilization during measurement: {util}\n')
        busy = dict(measure(workloads))
    finally:
        contender.terminate()
        contender.wait(timeout=30)

    print('\n' + '=' * 104)
    print('Idle vs contended (p50, us)')
    print('=' * 104)
    for label in idle:
        i, b = idle[label]['p50'], busy[label]['p50']
        print(f'{label:<34} idle {i:9.1f}   busy {b:9.1f}   ratio {b / i:7.2f}x')

    engine.destroy()
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HND scheme comparison')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--gid-index', type=int, default=-1); parser.add_argument('--egress-device', type=str, default=None, help='transmit from this NIC instead of looping back, so egress QoS applies'); parser.add_argument('--traffic-class', type=int, default=0, help='GRH traffic class, i.e. DSCP << 2; 0 keeps the global sysfs value'); parser.add_argument('--sl', type=int, default=3, help='service level, the other candidate knob for egress queue selection')
    parser.add_argument('--entry-bytes', type=int, default=1024)
    parser.add_argument('--num-storage-entries', type=int, default=65536)
    parser.add_argument('--num-fetch', type=int, default=1024)
    parser.add_argument('--num-qps', type=int, default=8)
    parser.add_argument('--qp-queue-depth', type=int, default=64,
                        help='fixed SQ capacity requested for every HND QP, in WQEs')
    parser.add_argument('--gpu-num-qps', type=int, default=8,
      help='queue pairs for scheme 1; also fixes its CTA count, one CTA per QP')
    parser.add_argument('--gpu-threads', type=int, default=256,
help='threads per CTA for scheme 1; one warp builds one work request'); parser.add_argument('--only', type=str, default=None, help='substring filter on workload labels, e.g. --only s1')
    parser.add_argument('--block', type=int, default=8); parser.add_argument('--max-sge', type=int, default=32, help='gather entries per work request for scheme 2')
    parser.add_argument('--num-warmups', type=int, default=10)
    parser.add_argument('--num-iters', type=int, default=80,
                        help='benchmark iterations; with live reporting, total iterations unless --live-forever')
    parser.add_argument('--live-report-every', type=int, default=0,
                        help='emit [HND-LIVE] throughput/latency after this many iterations; 0 disables live reporting')
    parser.add_argument('--live-forever', action='store_true',
                        help='run one workload until Ctrl-C; requires --only and --live-report-every')
    parser.add_argument('--contend', action='store_true')
    parser.add_argument('--contend-seconds', type=int, default=300)
    parser.add_argument('--contend-warmup', type=int, default=20)
    sys.exit(main(parser.parse_args()))
