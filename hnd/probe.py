"""
Environment and capability probing for the DDR -> NIC -> HBM path.

Run `tests/test_probe.py` before anything else: it answers the two go/no-go questions
(can pinned host memory be registered as a NCCL window, and does the traffic actually
traverse the NIC) and reports the PCIe topology that determines achievable performance.
"""

import glob
import os
import subprocess
from typing import Dict, List, Optional

# noinspection PyUnresolvedReferences
import hnd._C as _C

_IB_SYSFS_ROOT = '/sys/class/infiniband'


def _run(cmd: List[str]) -> str:
    # noinspection PyBroadException
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    except Exception as e:
        return f'<failed to run {" ".join(cmd)}: {e}>'


def print_topology() -> str:
    """
    Dump `nvidia-smi topo -m`.

    What to look for: the GPU-to-NIC link should be PIX or PXB (same PCIe switch). If it
    shows NODE or SYS, the NIC write to HBM traverses the root complex, the payload crosses
    PCIe twice through the CPU, and this whole approach loses most of its appeal.
    """
    output = _run(['nvidia-smi', 'topo', '-m'])
    print(output)
    return output


def list_rdma_devices() -> Dict[str, List[int]]:
    """
    Enumerate local RDMA devices and their active ports from sysfs.

    Returns:
        mapping of device name to the list of port numbers.
    """
    devices = {}
    for path in sorted(glob.glob(os.path.join(_IB_SYSFS_ROOT, '*'))):
        name = os.path.basename(path)
        ports = []
        for port_path in sorted(glob.glob(os.path.join(path, 'ports', '*'))):
            # noinspection PyBroadException
            try:
                ports.append(int(os.path.basename(port_path)))
            except Exception:
                continue
        if ports:
            devices[name] = ports
    return devices


def read_port_counters(device: str, port: int = 1) -> Dict[str, int]:
    """
    Read raw port counters for one NIC port.

    `port_xmit_data` / `port_rcv_data` are reported in units of 4 bytes (lanes), which is
    why the helper also exposes the byte-converted values.
    """
    base = os.path.join(_IB_SYSFS_ROOT, device, 'ports', str(port), 'counters')
    result = {}
    for name in ('port_xmit_data', 'port_rcv_data', 'port_xmit_packets', 'port_rcv_packets'):
        path = os.path.join(base, name)
        # noinspection PyBroadException
        try:
            with open(path, 'r') as f:
                result[name] = int(f.read().strip())
        except Exception:
            result[name] = -1
    for name in ('port_xmit_data', 'port_rcv_data'):
        if result[name] >= 0:
            result[f'{name}_bytes'] = result[name] * 4
    return result


class NicTrafficMonitor:
    """
    Context manager that diffs NIC port counters across a block of work.

    This is the only trustworthy way to confirm that a loopback RDMA READ really goes out to
    the NIC instead of being silently short-circuited in software. If the deltas stay at
    zero while data still lands correctly in HBM, the transfer did NOT use the NIC and the
    measurement is meaningless.

    Example:
        with NicTrafficMonitor() as monitor:
            engine.fetch_fused(indices)
            torch.cuda.synchronize()
        monitor.report()
    """

    def __init__(self, devices: Optional[List[str]] = None, port: int = 1):
        self.devices = devices if devices is not None else list(list_rdma_devices().keys())
        self.port = port
        self.before: Dict[str, Dict[str, int]] = {}
        self.after: Dict[str, Dict[str, int]] = {}

    def __enter__(self) -> 'NicTrafficMonitor':
        self.before = {d: read_port_counters(d, self.port) for d in self.devices}
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.after = {d: read_port_counters(d, self.port) for d in self.devices}

    def deltas(self) -> Dict[str, Dict[str, int]]:
        result = {}
        for device in self.devices:
            before, after = self.before.get(device, {}), self.after.get(device, {})
            delta = {k: after[k] - before[k] for k in after if k in before and before[k] >= 0}
            if any(v > 0 for v in delta.values()):
                result[device] = delta
        return result

    def report(self) -> bool:
        """
        Print the per-device deltas.

        Returns:
            `True` if any port observed traffic, i.e. the NIC was really used.
        """
        deltas = self.deltas()
        if not deltas:
            print('  [!] no NIC counter movement detected -- the transfer did NOT go through the NIC')
            return False
        for device, delta in deltas.items():
            xmit = delta.get('port_xmit_data_bytes', 0)
            rcv = delta.get('port_rcv_data_bytes', 0)
            print(f'  {device}: xmit {xmit / 1024 / 1024:.2f} MB '
                  f'({delta.get("port_xmit_packets", 0)} pkts), '
                  f'rcv {rcv / 1024 / 1024:.2f} MB '
                  f'({delta.get("port_rcv_packets", 0)} pkts)')
        return True


def probe_host_window(num_bytes: int = 64 * 1024 * 1024) -> List[int]:
    """
    Check which host-window registration modes NCCL accepts on this machine.

    This is the single most important go/no-go check: the RDMA READ source must live inside a
    registered NCCL symmetric window, and NCCL windows are normally backed by device memory.

    Uses a throw-away single-rank communicator, because window registration is collective and
    probing across ranks could deadlock.

    Returns:
        the list of working modes, in preference order (see `HostWindowMode`).
    """
    return _C.probe_host_window_modes(num_bytes)


def query_gin(comm_handle: int) -> Dict[str, int]:
    """
    Report GIN capability of an existing communicator without creating a device communicator.

    `gin_available == 0` means the DDR -> NIC -> HBM path cannot be built with this rank
    layout. The usual reason on a single node is that NCCL saw every rank inside one NVLink
    domain and skipped network transport setup entirely.

    Returns:
        dict with `gin_type`, `railed_gin_type`, `gin_available`, `railed_gin_available`.
    """
    return _C.query_gin_properties(comm_handle)


def try_create_gin_dev_comm(comm_handle: int, num_qps: int = 8, sl_idx: int = 3) -> Dict[str, int]:
    """
    Attempt to allocate GIN contexts (QPs) on a communicator, without throwing on failure.

    Returns:
        dict with `ok`, `error` (NCCL result code), the GIN types, and on success
        `lsa_size` / `lsa_rank` describing the NVLink domain.
    """
    return _C.try_create_gin_dev_comm(comm_handle, num_qps, sl_idx)
