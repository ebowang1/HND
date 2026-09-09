"""
Measure HND against a concurrent 143 -> 238 RDMA stream on the same NIC.

Run this on 238 (the receiving side). It reports three numbers:

    1. HND alone                -- no external traffic on the NIC
    2. the RDMA stream alone         -- perftest only, HND idle
    3. both at the same time         -- HND bandwidth and stream bandwidth side by side

HND stays on the bond4 *loopback* path, so its payload never reaches the wire: the NIC
DMA-reads pinned host DDR and DMA-writes GPU HBM. The contention therefore happens inside the
NIC pipeline and on PCIe, not in wire egress. The 143 -> 238 stream is inbound on 238, so it
lands in the same NIC's receive pipeline and writes to host memory over the same PCIe path.
That is exactly the overlap this test is meant to quantify.

Because the HND payload is invisible on the wire, the NIC byte counters measured during the
concurrent phase attribute essentially all wire traffic to the perftest stream, which makes
them a clean cross-check of the perftest report itself.

Topology assumption: `--device` is the NIC paired with `--gpu` behind the same PCIe switch.
On 238 that is GPU1 + mlx5_bond_4; do not trust the `mlx5_bond_<gpu+1>` naming heuristic.

Typical use, with the stream marked as low priority and HND as high priority:

    python tests/test_hnd_vs_rdma.py \
        --gpu 1 --device mlx5_bond_4 \
        --server-ip 10.0.0.238 --peer-host 10.0.0.143 --peer-device mlx5_bond_4 \
        --scheme s1 --hnd-dscp 32 --peer-dscp 40 \
        --measure-seconds 20

Without ssh access to 143, pass `--manual`: the script prints the exact client command to run
there and waits for you to start it.
"""

import argparse
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import hnd
from common import fill_pattern_


# perftest bandwidth row: #bytes #iterations BW_peak BW_average MsgRate
_BW_ROW = re.compile(r'^\s*(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)')


# ---------------------------------------------------------------------------- helpers


def dscp_to_tclass(dscp: int) -> int:
    """RoCE v2 puts DSCP in the top 6 bits of the IP traffic class byte."""
    assert 0 <= dscp <= 63, 'dscp must be in [0, 63]'
    return dscp << 2


def summarize(samples: List[float]) -> Dict[str, float]:
    if not samples:
        return {'iters': 0, 'mean': float('nan'), 'p50': float('nan'), 'p99': float('nan')}
    ordered = sorted(samples)
    return {
        'iters': len(samples),
        'mean': statistics.fmean(samples),
        'p50': ordered[len(ordered) // 2],
        'p99': ordered[min(len(ordered) - 1, round(0.99 * (len(ordered) - 1)))],
    }


_IB_SYSFS_ROOT = '/sys/class/infiniband'

# `port_rcv_data` / `port_xmit_data` are 32-bit counters expressed in 4-byte lanes, so they
# roll over every 2^32 * 4 B. HND alone pushes several hundred GB through a 20 s window, which
# wraps this a dozen times over and makes a plain delta meaningless. Deltas above this bound
# are therefore reported as unreliable rather than silently believed.
_PORT_COUNTER_SPAN = (1 << 32) * 4

# 64-bit RoCE counters. `rx_write_requests` is the authoritative proof that the NIC responder
# really executed the RDMA WRITEs, and it is immune to the wrap problem above.
_HW_COUNTERS = ('rx_write_requests', 'rx_read_requests', 'out_of_buffer',
                'req_cqe_error', 'resp_cqe_error', 'packet_seq_err')


def read_hw_counters(device: str, port: int = 1) -> Dict[str, int]:
    """Read the 64-bit RoCE hardware counters, which include NIC-internal loopback."""
    base = os.path.join(_IB_SYSFS_ROOT, device, 'ports', str(port), 'hw_counters')
    result = {}
    for name in _HW_COUNTERS:
        try:
            with open(os.path.join(base, name), 'r') as handle:
                result[name] = int(handle.read().strip())
        except Exception:
            result[name] = -1
    return result


def hw_deltas(before: Dict[str, int], after: Dict[str, int]) -> Dict[str, int]:
    return {k: after[k] - before[k]
            for k in after if k in before and before[k] >= 0 and after[k] >= before[k]}


def wire_rates(before: Dict[str, int], after: Dict[str, int], seconds: float) -> Dict[str, float]:
    """
    Gb/s derived from the IB port byte counters.

    These are 32-bit and count NIC-internal loopback as well, so the result is only meaningful
    when the traffic in the window stays well below `_PORT_COUNTER_SPAN`. The `reliable` flag
    says whether that held; when it is false, use the perftest report and the hardware counters
    instead of these numbers.
    """
    rx = after.get('port_rcv_data_bytes', 0) - before.get('port_rcv_data_bytes', 0)
    tx = after.get('port_xmit_data_bytes', 0) - before.get('port_xmit_data_bytes', 0)
    reliable = 0.0 <= rx < _PORT_COUNTER_SPAN * 0.5 and 0.0 <= tx < _PORT_COUNTER_SPAN * 0.5
    return {'rx_gbps': rx * 8 / seconds / 1e9, 'tx_gbps': tx * 8 / seconds / 1e9,
            'rx_bytes': rx, 'tx_bytes': tx, 'reliable': 1.0 if reliable else 0.0}


def parse_perftest_bw(output: str) -> Optional[float]:
    """Extract `BW average` from a perftest report. Unit follows the invocation flags."""
    for line in output.splitlines():
        match = _BW_ROW.match(line)
        if match:
            return float(match.group(4))
    return None


# ---------------------------------------------------------------------------- perftest


def perftest_common(args: argparse.Namespace, dscp: int) -> List[str]:
    flags = ['ib_write_bw',
             '-F', '--report_gbits',
             '-s', str(args.perf_size),
             '-q', str(args.perf_qp),
             '-D', str(args.perf_seconds)]
    if dscp >= 0:
        flags += ['--tclass', str(dscp_to_tclass(dscp))]
    return flags


def server_command(args: argparse.Namespace) -> List[str]:
    return perftest_common(args, args.peer_dscp) + \
        ['-d', args.device, '-i', str(args.port), '-x', str(args.server_gid)]


def client_command(args: argparse.Namespace) -> List[str]:
    return perftest_common(args, args.peer_dscp) + \
        ['-d', args.peer_device, '-i', str(args.peer_port), '-x', str(args.peer_gid),
         args.server_ip]


def start_server(args: argparse.Namespace) -> subprocess.Popen:
    command = server_command(args)
    print(f'  [238] {" ".join(command)}', flush=True)
    return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def peer_command_line(args: argparse.Namespace) -> str:
    return ' '.join(shlex.quote(part) for part in client_command(args))


def start_client(args: argparse.Namespace) -> Optional[subprocess.Popen]:
    inner = peer_command_line(args)
    if args.manual:
        print(f'\n  >>> Start the client on 143 now:\n\n    {inner}\n\n'
              f'  >>> Then come back here and press Enter to open the measurement window.',
              flush=True)
        input()
        return None
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=no',
               args.peer_host, inner]
    print(f'  [143] ssh {args.peer_host} {inner}', flush=True)
    return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def collect(process: Optional[subprocess.Popen], name: str,
            timeout: float) -> Optional[float]:
    if process is None:
        return None
    try:
        output = process.communicate(timeout=timeout)[0] or ''
    except subprocess.TimeoutExpired:
        process.kill()
        output = process.communicate()[0] or ''
        print(f'  [!] {name} did not finish in time', flush=True)
    bandwidth = parse_perftest_bw(output)
    if bandwidth is None:
        tail = '\n    '.join(output.strip().splitlines()[-8:])
        print(f'  [!] could not parse {name} bandwidth. Tail of its output:\n    {tail}',
              flush=True)
    return bandwidth


# ---------------------------------------------------------------------------- HND driver


def run_hnd(fn: Callable[[], object], seconds: float, num_bytes: int, num_messages: int,
            label: str, report_interval: float) -> Dict[str, float]:
    """Drive one HND workload for a fixed wall-clock duration, printing periodic windows."""
    samples: List[float] = []
    window: List[float] = []
    deadline = time.perf_counter() + seconds
    next_report = time.perf_counter() + report_interval
    failure: Optional[str] = None

    while time.perf_counter() < deadline:
        start = time.perf_counter()
        try:
            fn()
        except RuntimeError as error:
            failure = str(error).splitlines()[0]
            break
        elapsed_us = (time.perf_counter() - start) * 1e6
        samples.append(elapsed_us)
        window.append(elapsed_us)

        if report_interval > 0 and time.perf_counter() >= next_report and window:
            stats = summarize(window)
            print(f'[{label}] iters={len(samples):<7} window={stats["iters"]:<6} '
                  f'avg_us={stats["mean"]:8.1f} GB/s={num_bytes / stats["mean"] / 1e3:6.2f} '
                  f'p99_us={stats["p99"]:8.1f} '
                  f'Mmsg/s={num_messages / stats["mean"]:7.2f}', flush=True)
            window.clear()
            next_report = time.perf_counter() + report_interval

    stats = summarize(samples)
    stats['gbytes_per_s'] = num_bytes / stats['mean'] / 1e3 if samples else float('nan')
    stats['gbits_per_s'] = stats['gbytes_per_s'] * 8 if samples else float('nan')
    stats['msg_rate'] = num_messages / stats['mean'] if samples else float('nan')
    stats['failed'] = 1.0 if failure else 0.0
    if failure:
        print(f'    [{label}] stopped early after {len(samples)} iters: {failure}', flush=True)
    return stats


def idle_for(seconds: float) -> None:
    time.sleep(seconds)


# ---------------------------------------------------------------------------- phases


def measure_phase(args: argparse.Namespace, label: str,
                  hnd_body: Optional[Callable[[], Dict[str, float]]],
                  with_stream: bool) -> Dict[str, Any]:
    """
    One measurement phase.

    The stream, if requested, is started first and given `--warmup-seconds` to reach steady
    state. Only then does the counter window open, so the HND samples and the wire counters
    describe the same interval.
    """
    print(f'\n{"=" * 104}\n{label}\n{"=" * 104}', flush=True)

    server = client = None
    if with_stream:
        server = start_server(args)
        time.sleep(1.0)
        client = start_client(args)
        print(f'  waiting {args.warmup_seconds}s for the stream to reach steady state',
              flush=True)
        time.sleep(args.warmup_seconds)

    before = hnd.read_port_counters(args.device, args.port)
    hw_before = read_hw_counters(args.device, args.port)
    started = time.perf_counter()
    hnd_stats = hnd_body() if hnd_body is not None else None
    if hnd_body is None:
        idle_for(args.measure_seconds)
    window_seconds = time.perf_counter() - started
    after = hnd.read_port_counters(args.device, args.port)
    hw_after = read_hw_counters(args.device, args.port)

    wire = wire_rates(before, after, window_seconds)
    hw = hw_deltas(hw_before, hw_after)
    stream_bw = None
    if with_stream:
        timeout = args.perf_seconds + 60
        stream_bw = collect(client, 'client (143)', timeout)
        server_bw = collect(server, 'server (238)', timeout)
        if stream_bw is None:
            stream_bw = server_bw

    print(f'  window={window_seconds:.1f}s', flush=True)

    # 64-bit RoCE counters first: these are the trustworthy proof that the NIC executed the
    # transfer, and unlike the byte counters they cannot roll over during a run.
    writes = hw.get('rx_write_requests', -1)
    reads = hw.get('rx_read_requests', -1)
    expected_counter = 'rx_read_requests' if args.scheme == 'd2hhost' else 'rx_write_requests'
    expected_requests = reads if args.scheme == 'd2hhost' else writes
    if writes >= 0:
        print(f'  NIC {args.device} hw_counters: rx_write_requests +{writes}, '
              f'rx_read_requests +{reads}', flush=True)
        if hnd_stats is not None and expected_requests == 0:
            print(f'  [!] {expected_counter} did not move: the NIC did NOT execute the transfer',
                  flush=True)
    else:
        print(f'  [!] hw_counters unreadable under {_IB_SYSFS_ROOT}/{args.device}', flush=True)
    for name in ('out_of_buffer', 'req_cqe_error', 'resp_cqe_error', 'packet_seq_err'):
        if hw.get(name, 0) > 0:
            print(f'  [!] {name} +{hw[name]} during this window', flush=True)

    # Byte counters second, with an explicit reliability verdict. They are 32-bit and count
    # loopback, so at HND's message rate they wrap many times per window.
    if wire['reliable'] > 0:
        print(f'  NIC {args.device} port bytes: rx={wire["rx_gbps"]:.2f} Gb/s, '
              f'tx={wire["tx_gbps"]:.2f} Gb/s', flush=True)
    else:
        print(f'  NIC {args.device} port bytes: UNRELIABLE '
              f'(32-bit counters wrapped every {_PORT_COUNTER_SPAN / 1e9:.1f} GB; '
              f'raw delta rx={wire["rx_bytes"]}, tx={wire["tx_bytes"]}). '
              f'Use the perftest report for the stream, andethtool vport counters on the host.',
              flush=True)

    if stream_bw is not None:
        print(f'  perftest reported: {stream_bw:.2f} Gb/s', flush=True)
    if hnd_stats is not None:
        print(f'  HND: {hnd_stats["gbytes_per_s"]:.2f} GB/s '
              f'({hnd_stats["gbits_per_s"]:.2f} Gb/s), avg {hnd_stats["mean"]:.1f} us, '
              f'p99 {hnd_stats["p99"]:.1f} us, {hnd_stats["iters"]} iters', flush=True)

    return {'hnd': hnd_stats, 'stream_gbps': stream_bw, 'wire': wire, 'hw': hw,
            'seconds': window_seconds}


# ---------------------------------------------------------------------------- main


def main(args: argparse.Namespace) -> int:
    assert hnd.HAS_IB, 'the ibverbs backend was not compiled'
    if not args.skip_stream:
        assert args.server_ip, '--server-ip is required unless --skip-stream is given'
        assert args.manual or args.peer_host, 'give --peer-host, or use --manual'
        assert args.perf_seconds > args.warmup_seconds + args.measure_seconds, \
            '--perf-seconds must cover warmup plus the measurement window'
    torch.cuda.set_device(args.gpu)

    print('=' * 104)
    print('HND (bond4 loopback) versus a concurrent 143 -> 238 RDMA stream')
    print('=' * 104)

    num_fetch, entry_bytes = args.num_fetch, args.entry_bytes
    num_bytes = num_fetch * entry_bytes

    engine = hnd.IBGather(num_storage_entries=args.num_storage_entries,
                          num_max_fetch_entries=num_fetch,
                          entry_bytes=entry_bytes,
                          num_qps=args.num_qps,
                          qp_queue_depth=args.qp_queue_depth,
                          gpu_num_qps=args.gpu_num_qps if args.scheme == 's1' else 0,
                          device_name=args.device,
                          port_num=args.port,
                          gid_index=args.gid_index,
                          sl=args.sl,
                          traffic_class=dscp_to_tclass(args.hnd_dscp) if args.hnd_dscp >= 0 else 0)
    print(f'\n{engine.describe()}')
    print(f'\nscheme={args.scheme}, entry={entry_bytes}B x {num_fetch} = '
          f'{num_bytes / 1024:.0f} KiB per gather, max_sge={args.max_sge}')
    print(f'HND dscp={args.hnd_dscp if args.hnd_dscp >= 0 else "unset"}, '
          f'stream dscp={args.peer_dscp if args.peer_dscp >= 0 else "unset"}')

    if not args.skip_stream:
        print('\nThe competing stream is driven from143 with this command, once per stream')
        print(f'phase (phase 2 and phase 3), each time for {args.perf_seconds}s:')
        print(f'\n    {peer_command_line(args)}\n')

    fill_pattern_(engine.host_storage(), owner_rank=0)
    engine.sync_device_mirror()
    torch.cuda.synchronize()

    # D2H writes each contiguous GPU entry into a Host-cache destination slot. Cache allocation
    # must provide distinct slots; repeated destinations would create a cross-QP write race.
    if args.scheme == 'd2hhost':
        scattered = torch.randperm(args.num_storage_entries, device='cuda', dtype=torch.int32)[:num_fetch]
    else:
        scattered = torch.randint(0, args.num_storage_entries, (num_fetch,),
                                  device='cuda', dtype=torch.int32)
    host_scattered = scattered.cpu()
    reference = engine.reference_gather(scattered)
    d2h_expected = None

    if args.scheme == 's1':
        workload = lambda: engine.gather_gpu(scattered, max_sge_per_wr=args.max_sge,
                                             num_threads=args.gpu_threads)
    elif args.scheme == 's2':
        workload = lambda: engine.gather_write(scattered, max_sge_per_wr=args.max_sge)
    elif args.scheme == 's2host':
        workload = lambda: engine.gather_write_host_indices(host_scattered,
                                                           max_sge_per_wr=args.max_sge)
    else:
        # D2H cache spill: the source is contiguous on GPU, while `host_scattered` selects
        # the final Host-cache slot for every source entry. Clear Host storage after loading
        # the source so the correctness gate proves that RDMA actually populated the slots.
        engine.load_d2h_source(reference)
        d2h_expected = torch.zeros_like(engine.host_storage())
        d2h_expected[host_scattered.to(torch.long)] = reference.cpu()
        engine.host_storage().zero_()
        workload = lambda: engine.scatter_read_host_indices(host_scattered,
                                                             max_sge_per_wr=args.max_sge)

    print('\n--- correctness gate ---')
    workload()
    if args.scheme == 'd2hhost':
        correct = torch.equal(engine.host_storage(), d2h_expected)
        expected_description = 'the reference D2H host-cache scatter'
    else:
        correct = torch.equal(engine.read_recv(num_fetch), reference)
        expected_description = 'the reference gather'
    if not correct:
        print(f'  [FAIL] {args.scheme} produced wrong data -- refusing to benchmark')
        engine.destroy()
        return 1
    print(f'  [ok ] {args.scheme} matches {expected_description}')
    if args.print_sq_depth:
        if args.scheme in ('s2', 's2host', 'd2hhost'):
            print(engine.write_sq_stats())
        else:
            print('[HND-IB] SQ depth diagnostics currently apply only to CPU SGE schemes')

    for _ in range(args.num_warmups):
        workload()

    def hnd_body() -> Dict[str, float]:
        return run_hnd(workload, args.measure_seconds, num_bytes, num_fetch,
                       args.scheme, args.report_interval)

    results = {}
    results['hnd_alone'] = measure_phase(
        args, f'HND measurement window -- {args.tag}', hnd_body, with_stream=False)

    if not args.skip_stream:
        results['stream_alone'] = measure_phase(
            args, '2) RDMA stream alone (143 -> 238, HND idle)', None, with_stream=True)
        results['concurrent'] = measure_phase(
            args, '3) HND and the RDMA stream concurrently', hnd_body, with_stream=True)

    # ------------------------------------------------------------------ summary
    print('\n' + '=' * 104)
    print('Summary')
    print('=' * 104)
    hnd_request_counter = 'rx_read_req' if args.scheme == 'd2hhost' else 'rx_write_req'
    header = f'{"phase":<34}{"HND GB/s":>12}{"HND p99 us":>13}{"stream Gb/s":>14}' \
             f'{hnd_request_counter:>14}{"NIC rx Gb/s":>14}'
    print(header)
    print('-' * len(header))

    def row(name: str, data: Optional[Dict[str, Any]]) -> None:
        if data is None:
            return
        stats = data['hnd']
        hnd_bw = f'{stats["gbytes_per_s"]:.2f}' if stats else '-'
        hnd_p99 = f'{stats["p99"]:.1f}' if stats else '-'
        stream = f'{data["stream_gbps"]:.2f}' if data['stream_gbps'] is not None else '-'
        request_name = 'rx_read_requests' if args.scheme == 'd2hhost' else 'rx_write_requests'
        requests = data['hw'].get(request_name, -1)
        requests_str = str(requests) if requests >= 0 else 'n/a'
        rx = f'{data["wire"]["rx_gbps"]:.2f}' if data['wire']['reliable'] > 0 else 'wrapped'
        print(f'{name:<34}{hnd_bw:>12}{hnd_p99:>13}{stream:>14}{requests_str:>14}{rx:>14}')

    row(f'HND -- {args.tag}', results.get('hnd_alone'))
    row('2) stream alone', results.get('stream_alone'))
    row('3) concurrent', results.get('concurrent'))

    alone, both = results.get('hnd_alone'), results.get('concurrent')
    if alone and both and alone['hnd'] and both['hnd']:
        keep = both['hnd']['gbytes_per_s'] / alone['hnd']['gbytes_per_s']
        print(f'\nHND bandwidth retained under contention: {keep * 100:.1f}% '
              f'({alone["hnd"]["gbytes_per_s"]:.2f} -> {both["hnd"]["gbytes_per_s"]:.2f} GB/s)')
        print(f'HND p99 latency: {alone["hnd"]["p99"]:.1f} -> {both["hnd"]["p99"]:.1f} us '
              f'({both["hnd"]["p99"] / alone["hnd"]["p99"]:.2f}x)')
    solo, shared = results.get('stream_alone'), results.get('concurrent')
    if solo and shared and solo['stream_gbps'] and shared['stream_gbps']:
        keep = shared['stream_gbps'] / solo['stream_gbps']
        print(f'Stream bandwidth retained under contention: {keep * 100:.1f}% '
              f'({solo["stream_gbps"]:.2f} -> {shared["stream_gbps"]:.2f} Gb/s)')

    print('\nNote: HND runs on the loopback path. Its payload is executed by the NIC -- which')
    print('`rx_write_requests` proves -- but it never reaches the PHY, so it is invisible in the')
    print('per-priority and *_phy counters. To separate loopback from wire traffic, run this on')
    print('the host:')
    print(f'ethtool -S<netdev of {args.device}> | grep -E '
          f"'vport_unicast_(bytes|packets)|(rx|tx)_bytes_phy'")
    print('vport counters should move while *_phy stays flat. Contention here is NIC pipeline')
    print('and PCIe, not ETS: the bottleneck sits outside the scope of any egress scheduler.')

    engine.destroy()
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HND versus a concurrent RDMA stream')

    local = parser.add_argument_group('local HND side (238)')
    local.add_argument('--gpu', type=int, default=1)
    local.add_argument('--device', type=str, default='mlx5_bond_4')
    local.add_argument('--port', type=int, default=1)
    local.add_argument('--gid-index', type=int, default=-1)
    local.add_argument('--server-gid', type=int, default=3,
                       help='GID index the perftest server binds on238')
    local.add_argument('--sl', type=int, default=3)
    local.add_argument('--scheme', choices=['s1', 's2', 's2host', 'd2hhost'], default='s1',
                       help='s1 = GPU-initiated H2D, s2 = CPU H2D with GPU indices, '
                            's2host = CPU H2D with host indices, '
                            'd2hhost = CPU D2H spill to host-indexed cache slots')
    local.add_argument('--entry-bytes', type=int, default=272)
    local.add_argument('--num-fetch', type=int, default=2048)
    local.add_argument('--num-storage-entries', type=int, default=262144)
    local.add_argument('--num-qps', type=int, default=16)
    local.add_argument('--qp-queue-depth', type=int, default=64,
                       help='fixed SQ capacity requested for every HND QP, in WQEs')
    local.add_argument('--gpu-num-qps', type=int, default=16)
    local.add_argument('--gpu-threads', type=int, default=128)
    local.add_argument('--max-sge', type=int, default=30)
    local.add_argument('--print-sq-depth', action='store_true',
                       help='print S2/S2host per-QP WQE depth and cumulative posted WQEs after correctness')
    local.add_argument('--hnd-dscp', type=int, default=-1,
                       help='DSCP for the HND queue pairs; -1 keeps the sysfs default')

    stream = parser.add_argument_group('competing stream (143 -> 238)')
    stream.add_argument('--server-ip', type=str, default=None,
                        help='IP of --device on 238, which the 143 client connects to')
    stream.add_argument('--peer-host', type=str, default=None, help='ssh target for 143')
    stream.add_argument('--peer-device', type=str, default='mlx5_bond_4')
    stream.add_argument('--peer-port', type=int, default=1)
    stream.add_argument('--peer-gid', type=int, default=3)
    stream.add_argument('--peer-dscp', type=int, default=-1,
                        help='DSCP for the competing stream; -1 keeps the perftest default')
    stream.add_argument('--perf-size', type=int, default=65536)
    stream.add_argument('--perf-qp', type=int, default=4)
    stream.add_argument('--perf-seconds', type=int, default=40,
                        help='perftest -D duration; must exceed warmup + measurement')
    stream.add_argument('--manual', action='store_true',
                        help='print the 143 client command instead of running it over ssh')
    stream.add_argument('--skip-stream', action='store_true',
                        help='only measure phase 1, useful for a quick sanity run')

    timing = parser.add_argument_group('timing')
    timing.add_argument('--warmup-seconds', type=float, default=3.0)
    timing.add_argument('--measure-seconds', type=float, default=20.0)
    timing.add_argument('--num-warmups', type=int, default=20)
    timing.add_argument('--report-interval', type=float, default=2.0,
                        help='seconds between live HND windows; 0 disables them')
    timing.add_argument('--tag', type=str, default='no external traffic',
                        help='label for this run, e.g. "with low-prio stream"; only cosmetic')

    sys.exit(main(parser.parse_args()))
