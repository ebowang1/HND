"""
Step 1: environment and capability probe. Run this single-process, before anything else:

    python tests/test_probe.py

It answers the questions that decide whether the DDR -> NIC -> HBM path is viable at all:
  1. Is the GPU attached to the NIC through the same PCIe switch (PIX/PXB)?
  2. Can pinned host memory be registered as a NCCL symmetric window, and in which mode?

Whatever mode this reports should then be pinned via `HND_HOST_WINDOW_MODE` for real runs,
because window registration is a collective call and auto-detection across ranks can hang.
"""

import argparse
import os
import sys

# Allow running directly from a source tree built with `build.sh` (in-place extension)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

import hnd
from hnd import HostWindowMode


def main(args: argparse.Namespace) -> int:
    print('=' * 78)
    print('HND probe')
    print('=' * 78)

    print(f'\nGPU: {torch.cuda.get_device_name()}')
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    print(f'SMs: {props.multi_processor_count}, '
          f'capability: {props.major}.{props.minor}, '
          f'memory: {props.total_memory / 1024 ** 3:.1f} GB')

    print('\n--- [1/3] PCIe topology (nvidia-smi topo -m) -----------------------------')
    print('Want: GPU<->NIC shown as PIX or PXB. NODE/SYS means the NIC->HBM write crosses')
    print('the root complex, which doubles CPU-side PCIe traffic and hurts latency.\n')
    hnd.print_topology()

    print('--- [2/3] RDMA devices ---------------------------------------------------')
    devices = hnd.list_rdma_devices()
    if not devices:
        print('  no RDMA devices found under /sys/class/infiniband -- the NIC path is unusable')
        return 1
    for name, ports in devices.items():
        for port in ports:
            counters = hnd.read_port_counters(name, port)
            print(f'  {name} port {port}: '
                  f'xmit {counters.get("port_xmit_data_bytes", -1) / 1024 ** 3:.2f} GB, '
                  f'rcv {counters.get("port_rcv_data_bytes", -1) / 1024 ** 3:.2f} GB')
    print('\n  CX7 dual-port note: NCCL spreads GIN contexts across the devices it selects.')
    print('  Restrict or widen the set with NCCL_IB_HCA to compare single- vs dual-port.')

    print('\n--- [3/3] Host window registration (go/no-go) ----------------------------')
    num_bytes = args.probe_mb * 1024 * 1024
    try:
        modes = hnd.probe_host_window(num_bytes)
    except Exception as e:
        print(f'  probe failed: {e}')
        return 1

    if not modes:
        print('  FAIL: pinned host memory cannot be registered as a NCCL symmetric window.')
        print('  This NCCL build only supports device-resident windows, so the GIN-based route')
        print('  is closed. Fall back to route C in README.md: a self-managed ibverbs loopback')
        print('  QP with the host buffer registered via ibv_reg_mr and HBM via dmabuf/peermem.')
        return 2

    print(f'  OK: working modes = {[HostWindowMode(m).name for m in modes]}')
    print(f'  Pin it for real runs:  export HND_HOST_WINDOW_MODE={modes[0]}')
    print('\nNext: torchrun --nproc-per-node=2 tests/test_correctness.py')
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HND environment and capability probe')
    parser.add_argument('--probe-mb', type=int, default=64,
                        help='size of the pinned buffer used for the registration probe, in MB')
    sys.exit(main(parser.parse_args()))
