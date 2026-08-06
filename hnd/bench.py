"""
Latency-oriented benchmarking helpers.

The workload of interest is small (1K x 1KB = 1 MB), so per-iteration launch jitter is
comparable to the transfer itself. We therefore time every iteration individually with CUDA
events and report the distribution instead of an average over a long loop.
"""

from typing import Callable, Dict, List, Optional

import time

import torch


def _summarize(samples: List[float]) -> Dict[str, float]:
    samples = sorted(samples)

    def percentile(q: float) -> float:
        idx = min(len(samples) - 1, max(0, int(round(q * (len(samples) - 1)))))
        return samples[idx]

    return {
        'min': samples[0],
        'p50': percentile(0.50),
        'p90': percentile(0.90),
        'p99': percentile(0.99),
        'mean': sum(samples) / len(samples),
    }


def bench_wall_latency(fn: Callable[[], None],
                       num_warmups: int = 20,
                       num_iters: int = 200) -> Dict[str, float]:
    """
    Measure per-call wall-clock latency in microseconds.

    Use this instead of :func:`bench_latency` for operations that synchronize internally, such
    as the ibverbs gather (which polls completions on the CPU). CUDA events would only capture
    the GPU-side portion and would badly misreport such a call.

    The callable must be fully synchronous on return; add `torch.cuda.synchronize()` inside it
    if it merely enqueues GPU work.
    """
    for _ in range(num_warmups):
        fn()

    samples = []
    for _ in range(num_iters):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1e6)
    return _summarize(samples)


def bench_latency(fn: Callable[[], None],
                  num_warmups: int = 20,
                  num_iters: int = 200,
                  use_cuda_graph: bool = False) -> Dict[str, float]:
    """
    Measure per-call GPU latency in microseconds.

    Arguments:
        fn: the callable under test. It must only enqueue work on the current stream.
        num_warmups: iterations discarded before measuring (JIT, QP warm-up, page faults).
        num_iters: measured iterations.
        use_cuda_graph: capture `fn` into a CUDA graph and replay it. This removes launch
            overhead from the measurement, which isolates the transfer cost. Do not enable it
            for callables that synchronize or allocate.

    Returns:
        dict with `min`, `p50`, `p90`, `p99`, `mean` in microseconds.
    """
    for _ in range(num_warmups):
        fn()
    torch.cuda.synchronize()

    graph = None
    if use_cuda_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        torch.cuda.synchronize()

    def run():
        if graph is not None:
            graph.replay()
        else:
            fn()

    starts = [torch.cuda.Event(enable_timing=True) for _ in range(num_iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(num_iters)]
    for i in range(num_iters):
        starts[i].record()
        run()
        ends[i].record()
    torch.cuda.synchronize()

    samples = [s.elapsed_time(e) * 1e3 for s, e in zip(starts, ends)]
    return _summarize(samples)


def format_latency(name: str, stats: Dict[str, float],
                   num_bytes: Optional[int] = None,
                   num_messages: Optional[int] = None) -> str:
    """Render one benchmark row, deriving bandwidth and message rate from the p50 latency."""
    parts = [f'{name:<28}',
             f'p50 {stats["p50"]:8.1f} us',
             f'p99 {stats["p99"]:8.1f} us',
             f'min {stats["min"]:8.1f} us']
    if num_bytes is not None:
        parts.append(f'{num_bytes / stats["p50"] / 1e3:7.2f} GB/s')
    if num_messages is not None:
        parts.append(f'{num_messages / stats["p50"]:7.2f} Mmsg/s')
    return ' | '.join(parts)
