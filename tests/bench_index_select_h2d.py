import argparse
import ctypes
import statistics
import sys
import time

import torch

# --- load CUDA runtime via ctypes (no cuda-python dependency) ---
_libcudart = None
for _name in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0", "cudart64_12.dll", "cudart64_110.dll"):
    try:
        _libcudart = ctypes.CDLL(_name)
        break
    except OSError:
        continue
if _libcudart is None:
    raise RuntimeError("cannot load libcudart; set LD_LIBRARY_PATH to your CUDA runtime")

cudaHostAllocMapped = 0x02

_libcudart.cudaHostAlloc.restype = ctypes.c_int
_libcudart.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
_libcudart.cudaHostGetDevicePointer.restype = ctypes.c_int
_libcudart.cudaHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
_libcudart.cudaFreeHost.restype = ctypes.c_int
_libcudart.cudaFreeHost.argtypes = [ctypes.c_void_p]
_libcudart.cudaSetDeviceFlags.restype = ctypes.c_int
_libcudart.cudaSetDeviceFlags.argtypes = [ctypes.c_uint]
cudaDeviceMapHost = 0x08


def _cuda_check(ret, msg):
    if ret != 0:
        raise RuntimeError("%s failed with cuda error %d" % (msg, ret))


DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
    "int8": torch.int8,
    "uint8": torch.uint8,
}

TYPESTR = {
    torch.float32: "<f4",
    torch.float16: "<f2",
    torch.bfloat16: "<f2",
    torch.int8: "|i1",
    torch.uint8: "|u1",
}


class _CudaArray:
    """Minimal object exposing __cuda_array_interface__ over a raw device ptr."""

    def __init__(self, dev_ptr, shape, typestr):
        self.__cuda_array_interface__ = {
            "shape": tuple(shape),
            "typestr": typestr,
            "data": (int(dev_ptr), False),
            "version": 3,
            "strides": None,
        }


class UvaHostTable:
    """UVA host-backed table.

    Bytes live in page-locked host memory from cudaHostAlloc(cudaHostAllocMapped).
    cudaHostGetDevicePointer yields a device pointer aliasing that host memory.
    We wrap that device pointer as a torch cuda tensor via __cuda_array_interface__,
    so torch.index_select treats it as a cuda tensor while bytes are fetched from
    host over PCIe (real zero-copy H2D gather).
    """

    def __init__(self, num_rows, hidden, dtype):
        self.num_rows = num_rows
        self.hidden = hidden
        self.dtype = dtype
        self.elem = torch.empty(0, dtype=dtype).element_size()
        self.nbytes = num_rows * hidden * self.elem
        host_ptr = ctypes.c_void_p()
        _cuda_check(_libcudart.cudaHostAlloc(ctypes.byref(host_ptr), self.nbytes, cudaHostAllocMapped), "cudaHostAlloc")
        self.host_ptr = host_ptr.value
        dev_ptr = ctypes.c_void_p()
        _cuda_check(_libcudart.cudaHostGetDevicePointer(ctypes.byref(dev_ptr), host_ptr, 0), "cudaHostGetDevicePointer")
        self.dev_ptr = dev_ptr.value
        self._init_host_data()
        self.tensor = self._wrap_device_tensor()

    def _init_host_data(self):
        buf = (ctypes.c_byte * self.nbytes).from_address(self.host_ptr)
        host_t = torch.frombuffer(buf, dtype=self.dtype).view(self.num_rows, self.hidden)
        if self.dtype in (torch.float16, torch.bfloat16, torch.float32):
            host_t.normal_()
        else:
            host_t.random_(0, 100)

    def _wrap_device_tensor(self):
        arr = _CudaArray(self.dev_ptr, (self.num_rows, self.hidden), TYPESTR[self.dtype])
        t = torch.as_tensor(arr, device="cuda")
        if t.dtype != self.dtype:
            t = t.view(self.dtype)
        return t

    def free(self):
        if self.host_ptr:
            _libcudart.cudaFreeHost(ctypes.c_void_p(self.host_ptr))
            self.host_ptr = 0


def build_indices(num_rows, gather_rows, mode, device, unique=False):
    if mode == "sequential":
        max_start = max(1, num_rows - gather_rows)
        start = int(torch.randint(0, max_start, (1,)).item())
        return torch.arange(start, start + gather_rows, dtype=torch.long, device=device)
    if mode == "random":
        if unique:
            # d2h destination slots must not repeat, otherwise concurrent writes race
            return torch.randperm(num_rows, device=device, dtype=torch.long)[:gather_rows].clone()
        return torch.randint(0, num_rows, (gather_rows,), dtype=torch.long, device=device)
    raise ValueError("unknown index mode: " + str(mode))


def run_case(weight, gather_rows, mode, device, warmup, iters, report_interval=0,
             duration=0.0, report_sec=0.0, direction="h2d", src=None):
    hidden = weight.shape[1]
    elem = weight.element_size()
    moved_bytes = gather_rows * hidden * elem

    # index pool: cycled so that duration mode does not allocate forever
    pool_n = max(1, min(warmup + max(iters, 1), 512))
    if direction == "d2h":
        pool_n = min(pool_n, 64)  # randperm is much heavier than randint

    if direction == "d2h":
        # weight is the UVA host-backed DESTINATION table; src is a contiguous GPU source.
        # index_copy_ writes src[j] into host_table[idx[j]] -> real D2H scattered writes,
        # mirroring HND's d2hhost cache-spill semantics.
        assert src is not None, "d2h needs a GPU source tensor"
        idx_pool = [build_indices(weight.shape[0], gather_rows, mode, device, unique=True)
                    for _ in range(pool_n)]

        def do(index):
            weight.index_copy_(0, index, src)
    else:
        output = torch.empty((gather_rows, hidden), dtype=weight.dtype, device=device)
        idx_pool = [build_indices(weight.shape[0], gather_rows, mode, device)
                    for _ in range(pool_n)]

        def do(index):
            torch.index_select(weight, 0, index.reshape(-1), out=output.reshape(-1, hidden))

    for i in range(warmup):
        do(idx_pool[i % pool_n])
    torch.cuda.synchronize()

    times_ms = []
    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    win_ms = 0.0
    win_n = 0
    t0 = time.time()
    last_report = t0
    i = 0
    while True:
        if duration > 0:
            if time.time() - t0 >= duration:
                break
        elif i >= iters:
            break
        idx = idx_pool[i % pool_n]
        start_evt.record()
        do(idx)
        end_evt.record()
        end_evt.synchronize()
        dt = start_evt.elapsed_time(end_evt)
        times_ms.append(dt)
        i += 1
        win_ms += dt
        win_n += 1

        do_report = False
        if report_sec > 0:
            now = time.time()
            if now - last_report >= report_sec:
                last_report = now
                do_report = True
        elif report_interval > 0 and win_n >= report_interval:
            do_report = True

        if do_report and win_n > 0:
            avg_ms = win_ms / win_n
            if duration > 0:
                prog = "t %6.1f/%-6.1fs" % (time.time() - t0, duration)
            else:
                prog = "iter %6d/%-6d" % (i, iters)
            print("  [live] %s hidden=%d row_B=%d mode=%-10s %s  calls %6d  avg %8.3f ms  BW %7.2f GB/s" % (
                direction.upper(), hidden, hidden * elem, mode, prog, win_n,
                avg_ms, moved_bytes / (avg_ms / 1e3) / 1e9), flush=True)
            win_ms = 0.0
            win_n = 0

    t_ms = statistics.median(times_ms)
    t_min = min(times_ms)
    return {
        "gather_rows": gather_rows,
        "mode": mode,
        "hidden": hidden,
        "row_bytes": hidden * elem,
        "moved_MB": moved_bytes / 1e6,
        "time_ms": t_ms,
        "bw_gbps": moved_bytes / (t_ms / 1e3) / 1e9,
        "bw_gbps_best": moved_bytes / (t_min / 1e3) / 1e9,
    }


def print_table(results, pcie_peak):
    header = "%-11s %7s %8s %11s %9s %9s %9s %10s %7s" % (
        "mode", "hidden", "row_B", "batch_rows", "moved_MB",
        "time_ms", "BW_GB/s", "best_GB/s", "%peak")
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        pct = r["bw_gbps"] / pcie_peak * 100.0 if pcie_peak > 0 else 0.0
        print("%-11s %7d %8d %11d %9.2f %9.3f %9.2f %10.2f %6.1f%%" % (
            r["mode"], r["hidden"], r["row_bytes"], r["gather_rows"],
            r["moved_MB"], r["time_ms"], r["bw_gbps"], r["bw_gbps_best"], pct))
    print("=" * len(header))


def parse_int_list(s):
    return [int(x) for x in s.split(",") if x.strip()]


def main():
    p = argparse.ArgumentParser(description="Benchmark torch.index_select H2D gather from UVA host-backed table.")
    p.add_argument("--num-rows", type=int, default=1000000, help="host table total rows")
    p.add_argument("--hiddens", type=str, default="512,4096", help="comma-separated hidden dims")
    p.add_argument("--dtype", type=str, default="bf16", choices=list(DTYPE_MAP.keys()), help="element dtype")
    p.add_argument("--batches", type=str, default="1024,8192,65536,262144", help="comma-separated gather rows per call")
    p.add_argument("--modes", type=str, default="sequential,random", help="sequential / random (comma-separated)")
    p.add_argument("--warmup", type=int, default=5, help="warmup iters per case")
    p.add_argument("--iters", type=int, default=20, help="timed iters per case")
    p.add_argument("--report-interval", type=int, default=0,
                   help="print live bandwidth every N timed iters (0=off)")
    p.add_argument("--duration", type=float, default=0.0,
                   help="run each case for N seconds instead of --iters (0=off)")
    p.add_argument("--report-sec", type=float, default=0.0,
                   help="print live bandwidth every N wall-clock seconds (0=off, overrides --report-interval)")
    p.add_argument("--direction", type=str, default="h2d", choices=["h2d", "d2h"],
                   help="h2d = index_select gather from host table into GPU; "
                        "d2h = index_copy_ scatter from GPU into host table")
    p.add_argument("--single", action="store_true", help="single-shot cold run: no warmup, measure exactly ONE call (like real business)")
    p.add_argument("--device", type=str, default="cuda:0", help="target GPU")
    p.add_argument("--pcie-peak", type=float, default=26.0, help="theoretical PCIe peak GB/s")
    args = p.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA not available, cannot test H2D transfer.", file=sys.stderr)
        sys.exit(1)

    if args.single:
        args.warmup = 0
        args.iters = 1

    if args.duration > 0 and args.report_sec <= 0 and args.report_interval <= 0:
        args.report_sec = 1.0

    # enable host memory mapping for UVA before any allocation
    _libcudart.cudaSetDeviceFlags(cudaDeviceMapHost)

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.cuda.init()
    dtype = DTYPE_MAP[args.dtype]

    hiddens = parse_int_list(args.hiddens)
    batches = parse_int_list(args.batches)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    elem = torch.empty(0, dtype=dtype).element_size()

    print("=" * 72)
    if args.direction == "d2h":
        print("torch.index_copy_ D2H (GPU -> UVA host-backed) scatter bandwidth test")
    else:
        print("torch.index_select H2D (UVA host-backed) gather bandwidth test")
    print("=" * 72)
    print("GPU    : %s" % torch.cuda.get_device_name(device))
    print("direction        : %s" % args.direction.upper())
    print("host table rows  : {:,}".format(args.num_rows))
    print("dtype  : %s (%d bytes/elem)" % (args.dtype, elem))
    print("hidden dims      : %s" % hiddens)
    print("gather batches   : %s" % batches)
    print("modes: %s" % modes)
    print("warmup/iters     : %d/%d%s" % (args.warmup, args.iters, "  [SINGLE-SHOT COLD RUN]" if args.single else ""))
    if args.duration > 0:
        print("duration mode    : %.1f s per case, report every %.1f s" % (
            args.duration, args.report_sec if args.report_sec > 0 else 1.0))
    print("PCIe peak ref    : %s GB/s" % args.pcie_peak)

    all_results = []
    for hidden in hiddens:
        table_bytes = args.num_rows * hidden * elem
        print("\n[build] UVA host table rows={:,} hidden={} -> {:.2f} GB host memory ...".format(args.num_rows, hidden, table_bytes / 1e9), flush=True)
        try:
            table = UvaHostTable(args.num_rows, hidden, dtype)
        except RuntimeError as e:
            print("  skip (alloc failed?): %s" % e, file=sys.stderr)
            continue
        weight = table.tensor
        hidden_results = []
        for mode in modes:
            for gb in batches:
                if gb > args.num_rows:
                    continue
                src = None
                if args.direction == "d2h":
                    # contiguous GPU-resident source, mirrors HND load_d2h_source
                    src = torch.empty((gb, hidden), dtype=dtype, device=device)
                    if dtype in (torch.float16, torch.bfloat16, torch.float32):
                        src.normal_()
                    else:
                        src.random_(0, 100)
                hidden_results.append(run_case(weight, gb, mode, device, args.warmup,
                                               args.iters, args.report_interval,
                                               args.duration, args.report_sec,
                                               args.direction, src))
                del src
        all_results.extend(hidden_results)
        print_table(hidden_results, args.pcie_peak)
        table.free()
        torch.cuda.empty_cache()

    print("\n[summary] all results")
    print_table(all_results, args.pcie_peak)

    print("\nNotes:")
    print("  - weight is UVA host-backed: bytes in page-locked host memory, accessed via a")
    print("    device pointer, so index_select does real H2D zero-copy gather.")
    print("  - BW_GB/s is effective bandwidth (gathered bytes only), based on median time.")
    print("  - random mode is usually much lower than sequential.")
    print("  - percent-peak is relative to --pcie-peak; set it to your real hardware value.")


if __name__ == "__main__":
    main()
