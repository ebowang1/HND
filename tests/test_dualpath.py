#!/usr/bin/env python3
"""Compare native SM, in-kernel-QoS SM and NIC-detour H2D gather paths."""

import argparse
import json
import time
from statistics import median

import torch

from hnd.dualpath import NicWriteGatherPath
from hnd.probe import NicTrafficMonitor
from in_kernel_qos import HostCudaSignal, QOS_RESUME, transfer_kv_per_layer_mla_qos
from sgl_kernel.kvcacheio import transfer_kv_per_layer_mla


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--shapes", nargs="+", type=int,
                        default=[1024, 2048, 4096, 8192, 16384, 32768, 65536])
    parser.add_argument("--num-items", type=int, default=4096)
    parser.add_argument("--guard-items", type=int, default=128)
    parser.add_argument("--num-qps", type=int, default=64)
    parser.add_argument("--gpu-num-qps", type=int, default=8)
    parser.add_argument("--qp-queue-depth", type=int, default=64)
    parser.add_argument("--max-sge-per-wr", type=int, default=30)
    parser.add_argument("--num-threads", type=int, default=128)
    parser.add_argument("--device-name", default="mlx5_bond_4",
                        help="explicit NIC validated against GPU topology; override for other hosts")
    parser.add_argument("--nic-mode", choices=("gpu", "cpu-host"), default="cpu-host",
                        help="gpu: GPU builds WQEs; cpu-host: CPU builds WQEs from host indices")
    parser.add_argument("--warmup", type=int, default=2, help="untimed three-path rounds")
    parser.add_argument("--iters", type=int, default=25, help="timed rounds; 50 samples/path")
    args = parser.parse_args()
    if args.num_items < 1 or args.guard_items < 1 or args.iters < 1 or args.warmup < 0:
        parser.error("items/guards/iters must be positive and warmup must be nonnegative")
    if any(size <= 0 or size % 16 for size in args.shapes):
        parser.error("all shapes must be positive multiples of 16 bytes")
    return args


def timed_call(fn):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / 1000.0


def check_sm_result(name, dst, src, src_indices, items):
    expected = src[src_indices.cpu()].to(dst.device)
    if not torch.equal(dst[:items].cpu(), expected.cpu()):
        raise RuntimeError(f"{name}: destination mismatch")
    if dst.size(0) > items and not torch.all(dst[items:] == 255):
        raise RuntimeError(f"{name}: guard rows were modified")


def run_shape(args, item_bytes):
    rows = args.num_items + args.guard_items
    source = torch.randint(0, 255, (rows, item_bytes), dtype=torch.uint8, pin_memory=True)
    generator = torch.Generator().manual_seed(42)
    src_indices_cpu = torch.randperm(rows, generator=generator)[:args.num_items]
    src_indices = src_indices_cpu.cuda()
    dst_indices = torch.arange(args.num_items, device="cuda")
    native_dst = torch.full((rows, item_bytes), 255, dtype=torch.uint8, device="cuda")
    qos_dst = torch.full((rows, item_bytes), 255, dtype=torch.uint8, device="cuda")
    signal = HostCudaSignal(initial=QOS_RESUME)
    path = NicWriteGatherPath(
        source,
        args.num_items,
        num_qps=args.num_qps,
        gpu_num_qps=args.gpu_num_qps,
        qp_queue_depth=args.qp_queue_depth,
        max_sge_per_wr=args.max_sge_per_wr,
        num_threads=args.num_threads,
        device_name=args.device_name,
    )
    host = path.host_storage()

    def native():
        transfer_kv_per_layer_mla(
            host, native_dst, src_indices, dst_indices,
            item_bytes, 2, 32,
        )

    def qos():
        transfer_kv_per_layer_mla_qos(
            src=host,
            dst=qos_dst,
            src_indices=src_indices,
            dst_indices=dst_indices,
            item_size=item_bytes,
            block_quota=2,
            num_warps_per_block=32,
            qos_signal_dev_ptr=signal.get_device_address(),
        )

    def nic():
        if args.nic_mode == "gpu":
            path.write_gather(src_indices)
        else:
            path.write_gather_cpu_host(src_indices_cpu)

    try:
        print(path.describe(), flush=True)
        native()
        torch.cuda.synchronize()
        check_sm_result("native", native_dst, host, src_indices_cpu, args.num_items)
        qos()
        torch.cuda.synchronize()
        check_sm_result("qos", qos_dst, host, src_indices_cpu, args.num_items)
        with NicTrafficMonitor(devices=[path.engine.device_name]) as monitor:
            nic()
        if not monitor.report():
            raise RuntimeError("nic: no NIC counter movement detected")
        nic_out = path.read_recv(args.num_items)
        expected = host[src_indices_cpu].to("cuda")
        if not torch.equal(nic_out, expected):
            raise RuntimeError("nic: destination mismatch")

        variants = [("native", native), ("qos", qos), ("nic", nic)]
        samples = {name: [] for name, _ in variants}
        for _ in range(args.warmup):
            for _, fn in variants:
                fn()
        torch.cuda.synchronize()
        for _ in range(args.iters):
            for index in (0, 1, 2, 2, 1, 0):
                name, fn = variants[index]
                samples[name].append(timed_call(fn))

        payload = args.num_items * item_bytes
        result = {
            "status": "ok",
            "item_bytes": item_bytes,
            "items": args.num_items,
            "payload_bytes": payload,
            "gpu": args.gpu,
            "nic_mode": args.nic_mode,
            "destination_layout": "contiguous_gather",
            "num_qps": args.num_qps,
            "gpu_num_qps": args.gpu_num_qps,
            "max_sge_per_wr": args.max_sge_per_wr,
            "samples_per_path": 2 * args.iters,
        }
        for name, _ in variants:
            p50_us = median(samples[name])
            result[f"{name}_p50_us"] = p50_us
            result[f"{name}_GBps"] = payload / (1000 * p50_us)
        result["qos_vs_native_loss_pct"] = 100 * (1 - result["qos_GBps"] / result["native_GBps"])
        result["nic_vs_native_loss_pct"] = 100 * (1 - result["nic_GBps"] / result["native_GBps"])
        result["nic_vs_qos_loss_pct"] = 100 * (1 - result["nic_GBps"] / result["qos_GBps"])
        print(json.dumps(result, separators=(",", ":")), flush=True)
    finally:
        signal.close()
        path.close()


def main():
    args = parse_args()
    torch.cuda.set_device(args.gpu)
    for item_bytes in args.shapes:
        run_shape(args, item_bytes)


if __name__ == "__main__":
    main()
