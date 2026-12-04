#!/usr/bin/env python3
"""Turn tbcopy result.csv into Markdown tables (stdlib only).

- Single rate value (e.g. chunk sweep with R=inf):
    one table, rows = chunk, columns = backend/dir/K.
- Multiple rate values: one table per backend/dir/grid/block, rows = chunk/K.
- One chunk, multiple SM grids: CTA tables, with actual launch counts.
- Duplicate points fail unless --aggregate median is explicitly selected.
"""
import argparse
import csv
import math
import sys
from collections import OrderedDict
from statistics import median

METRIC_NAMES = {"bw_gbps": "带宽", "bw_p5": "带宽 P5", "bw_p95": "带宽 P95", "submit_us": "单次提交开销"}
METRIC_UNITS = {"bw_gbps": "GB/s", "bw_p5": "GB/s", "bw_p95": "GB/s", "submit_us": "µs"}


def rate_key(r):
    return math.inf if r == "inf" else float(r)


def rate_head(r):
    return "R=∞" if r == "inf" else f"R={r}"


def fmt(v):
    return "—" if v is None else f"{v:.2f}"


CONTEXT_FIELDS = ("gpu", "pci_bus_id", "core", "buf_bytes", "bucket", "warmup_s", "duration_s", "bin_ms", "verified")
LAYOUT_FIELDS = ("layout", "gap_bytes", "order", "seed")
BLOCK_FIELDS = ("num_blocks", "block_bytes", "chunk_blocks")
GRID_FIELDS = ("grid_config", "grid_cap", "grid_actual", "block")


def grid_key(row):
    if row["backend"] == "ce":
        return (-1, 0, 0)
    if all(field not in row for field in GRID_FIELDS):
        return (None, None, None)
    if any(row.get(field) in (None, "") for field in GRID_FIELDS):
        raise ValueError("incomplete SM grid metadata")
    return tuple(int(row[field]) for field in ("grid_config", "grid_cap", "block"))


def grid_head(grid):
    config, cap, block = grid
    if config == -1:
        return "CE"
    if config is None:
        return "G 未记录（旧 CSV）"
    label = f"自动({cap})" if config == 0 else str(config)
    return f"G={label}, block={block}"


def make_block_tables(rows, metric, sweep, aggregate):
    contexts = OrderedDict()
    for row in rows:
        if any(row.get(field) in (None, "") for field in BLOCK_FIELDS + LAYOUT_FIELDS):
            raise ValueError("incomplete discrete block metadata")
        context = tuple(row.get(field, "未记录") for field in CONTEXT_FIELDS + LAYOUT_FIELDS)
        contexts.setdefault(context, []).append(row)
    out = []
    name, unit = METRIC_NAMES[metric], METRIC_UNITS[metric]
    for context, data in contexts.items():
        out.append("## " + ", ".join(f"{key}={value}" for key, value in zip(CONTEXT_FIELDS + LAYOUT_FIELDS, context)) + "\n")
        samples, actuals = OrderedDict(), {}
        for row in data:
            shape = tuple(int(row[field]) for field in BLOCK_FIELDS)
            n, m, q = shape
            if min(shape) <= 0 or m % 16:
                raise ValueError("invalid N/M/q")
            cb = min(n, q) * m
            if int(row["chunk_bytes"]) != cb:
                raise ValueError("chunk bytes do not match N/M/q")
            grid = grid_key(row)
            rate = row["rate_gbps"]
            if rate != "inf" and (not math.isfinite(float(rate)) or float(rate) < 0):
                raise ValueError("invalid token rate")
            key = (row["backend"], row["dir"], int(row["k"]), grid, shape, rate)
            if key in samples and aggregate == "error":
                raise ValueError(f"duplicate measurement {key}; use --aggregate median for independent repeats")
            value = float(row[metric])
            if not math.isfinite(value) or value < 0:
                raise ValueError("invalid metric value")
            samples.setdefault(key, []).append(value)
            if row["backend"] == "sm":
                actual = int(row["grid_actual"])
                actual_key = (grid, shape)
                if actual_key in actuals and actuals[actual_key] != actual:
                    raise ValueError("inconsistent actual CTA count")
                actuals[actual_key] = actual
        values = {key: median(sample) for key, sample in samples.items()}
        def cell(key):
            if key not in values:
                return "—"
            value = fmt(values[key])
            return value + (f" (n={len(samples[key])})" if aggregate == "median" else "")
        rates = sorted({key[-1] for key in values}, key=rate_key)
        shapes = sorted({key[-2] for key in values})
        mode = sweep
        if mode == "auto":
            sm_only = all(key[0] == "sm" for key in values)
            grids = {key[3] for key in values}
            mode = "rate" if len(rates) > 1 else "grid" if sm_only and len(shapes) == 1 and len(grids) > 1 else "chunk"
        out.append("统计：" + ("独立重复中位数；单元格括号 n 为样本数。\n" if aggregate == "median" else "单次测量。\n"))
        if mode == "grid":
            if any(key[0] != "sm" for key in values):
                raise ValueError("grid tables require --backend sm only")
            cols = sorted({key[:3] for key in values})
            for shape in shapes:
                n, m, q = shape
                for rate in rates:
                    out.append(f"### CTA 扫描：N={n}, M={m} B, q={q}, {rate_head(rate)}；{name}（{unit}）\n")
                    out.append("| 配置 G / block | 实际 CTA（满 chunk） | " + " | ".join(f"{b.upper()} {d.upper()} K={k}" for b, d, k in cols) + " |")
                    out.append("|---|---:|" + "---:|" * len(cols))
                    grids = list(dict.fromkeys(key[3] for key in values if key[-2] == shape and key[-1] == rate))
                    for grid in grids:
                        out.append(f"| {grid_head(grid)} | {actuals.get((grid, shape), '未记录')} | " + " | ".join(cell((b, d, k, grid, shape, rate)) for b, d, k in cols) + " |")
                    out.append("")
        elif mode == "rate":
            groups = list(dict.fromkeys((key[0], key[1], key[3]) for key in values))
            for b, d, grid in groups:
                out.append(f"### {b.upper()} {d.upper()}，{grid_head(grid)}：令牌速率扫描；{name}（{unit}）\n")
                out.append("| N | M（B） | q | chunk（B，最大） | K | " + " | ".join(rate_head(rate) for rate in rates) + " |")
                out.append("|---:|---:|---:|---:|---:|" + "---:|" * len(rates))
                ks = sorted({key[2] for key in values if (key[0], key[1], key[3]) == (b, d, grid)})
                for shape in shapes:
                    n, m, q = shape
                    for k in ks:
                        if any((b, d, k, grid, shape, rate) in values for rate in rates):
                            out.append(f"| {n} | {m} | {q} | {min(n, q)*m} | {k} | " + " | ".join(cell((b, d, k, grid, shape, rate)) for rate in rates) + " |")
                out.append("")
        else:
            cols = list(dict.fromkeys(key[:4] for key in values))
            for rate in rates:
                title = {"block-size": "块大小 M 基线", "block-count": "块数 N 基线", "chunk": "聚合块数 q 扫描"}.get(mode, "离散 N×M 搬运")
                out.append(f"### {title}，{rate_head(rate)}；{name}（{unit}）\n")
                out.append("| N | M（B） | q | D=N×M（B） | chunk（B，最大） | " + " | ".join(f"{b.upper()} {d.upper()} K={k}" + (f" {grid_head(grid)}" if b == "sm" else "") for b, d, k, grid in cols) + " |")
                out.append("|---:|---:|---:|---:|---:|" + "---:|" * len(cols))
                for shape in shapes:
                    n, m, q = shape
                    out.append(f"| {n} | {m} | {q} | {n*m} | {min(n, q)*m} | " + " | ".join(cell((b, d, k, grid, shape, rate)) for b, d, k, grid in cols) + " |")
                out.append("")
    return "\n".join(out)


def make_tables(rows, metric="bw_gbps", sweep="auto", aggregate="error"):
    if not rows:
        raise ValueError("empty csv")
    if any(row.get("layout") == "discrete" for row in rows):
        if any(row.get("layout") != "discrete" for row in rows):
            raise ValueError("do not mix discrete and contiguous measurements")
        return make_block_tables(rows, metric, sweep, aggregate)
    contexts = OrderedDict()
    for row in rows:
        context = tuple(row.get(field, "未记录") for field in CONTEXT_FIELDS)
        contexts.setdefault(context, []).append(row)
    out = []
    name, unit = METRIC_NAMES[metric], METRIC_UNITS[metric]
    for context, data in contexts.items():
        out.append("## " + ", ".join(f"{key}={value}" for key, value in zip(CONTEXT_FIELDS, context)) + "\n")
        rates = sorted({row["rate_gbps"] for row in data}, key=rate_key)
        chunks = sorted({(int(row["chunk_bytes"]), row["chunk"]) for row in data})
        samples = OrderedDict()
        actuals = {}
        for row in data:
            b, d, k = row["backend"], row["dir"], int(row["k"])
            grid = grid_key(row)
            cb, rate = int(row["chunk_bytes"]), row["rate_gbps"]
            actual = int(row["grid_actual"]) if b == "sm" and grid[0] is not None else None
            actual_key = (grid, cb)
            if b == "sm" and actual_key in actuals and actuals[actual_key] != actual:
                raise ValueError("inconsistent actual CTA count for the same grid/chunk")
            if b == "sm":
                actuals[actual_key] = actual
            key = (b, d, k, grid, cb, rate)
            value = float(row[metric])
            if not math.isfinite(value) or value < 0:
                raise ValueError("invalid metric value")
            if key in samples and aggregate == "error":
                raise ValueError(f"duplicate measurement {key}; use --aggregate median for independent repeats")
            samples.setdefault(key, []).append(value)
        values = {key: median(sample) for key, sample in samples.items()}
        counts = sorted({len(sample) for sample in samples.values()})
        out.append(f"统计：{'独立重复中位数' if aggregate == 'median' else '单次测量'}；每单元格样本数={counts}。\n")
        mode = sweep
        grids = {key[3] for key in values if key[0] == "sm"}
        if mode == "auto":
            sm_only = all(row["backend"] == "sm" for row in data)
            mode = "rate" if len(rates) > 1 else "grid" if sm_only and len(chunks) == 1 and len(grids) > 1 else "chunk"
        if mode == "grid":
            if any(row["backend"] != "sm" for row in data):
                raise ValueError("grid tables require --backend sm only")
            cols = sorted({key[:3] for key in values})
            for cb, cl in chunks:
                for rate in rates:
                    for block in sorted({grid[2] for grid in grids}, key=lambda value: -1 if value is None else value):
                        out.append(f"### CTA 扫描：{cl}, {rate_head(rate)}, block={block}；{name}（{unit}）\n")
                        out.append("| 配置 CTA 数 G | 实际 launch CTA 数 | " + " | ".join(f"{b.upper()} {d.upper()} K={k}" for b, d, k in cols) + " |")
                        out.append("|---|---:|" + "---:|" * len(cols))
                        for grid in sorted((g for g in grids if g[2] == block), key=lambda g: (g[1] or 0, g[0] or 0)):
                            if not any((b, d, k, grid, cb, rate) in values for b, d, k in cols):
                                continue
                            actual = actuals.get((grid, cb))
                            out.append(f"| {grid_head(grid)} | {actual if actual is not None else '未记录'} | " + " | ".join(fmt(values.get((b, d, k, grid, cb, rate))) for b, d, k in cols) + " |")
                        out.append("")
        elif mode == "chunk":
            cols = list(dict.fromkeys(key[:4] for key in values))
            for rate in rates:
                out.append(f"### 不同 chunk 下的{name}（{unit}，{rate_head(rate)}）\n")
                out.append("| chunk | " + " | ".join(f"{b.upper()} {d.upper()} K={k}" + (f" {grid_head(grid)}" if b == "sm" else "") for b, d, k, grid in cols) + " |")
                out.append("|---|" + "---:|" * len(cols))
                for cb, cl in chunks:
                    out.append(f"| {cl} | " + " | ".join(fmt(values.get((b, d, k, grid, cb, rate))) for b, d, k, grid in cols) + " |")
                out.append("")
        else:
            groups = list(dict.fromkeys((key[0], key[1], key[3]) for key in values))
            for b, d, grid in groups:
                out.append(f"### {b.upper()} {d.upper()}，{grid_head(grid)}：不同 R 下的{name}（{unit}）\n")
                out.append("| chunk | K | " + " | ".join(rate_head(rate) for rate in rates) + " |")
                out.append("|---|---:|" + "---:|" * len(rates))
                ks = sorted({key[2] for key in values if (key[0], key[1], key[3]) == (b, d, grid)})
                for cb, cl in chunks:
                    for k in ks:
                        if any((b, d, k, grid, cb, rate) in values for rate in rates):
                            out.append(f"| {cl} | {k} | " + " | ".join(fmt(values.get((b, d, k, grid, cb, rate))) for rate in rates) + " |")
                out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--metric", default="bw_gbps", choices=list(METRIC_NAMES))
    ap.add_argument("--sweep", choices=("auto", "chunk", "rate", "grid", "block-size", "block-count"), default="auto")
    ap.add_argument("--aggregate", choices=("error", "median"), default="error")
    ap.add_argument("-o", "--out", help="write Markdown here (also printed)")
    a = ap.parse_args()
    try:
        with open(a.csv, newline="", encoding="utf-8-sig") as f:
            text = make_tables(list(csv.DictReader(f)), a.metric, a.sweep, a.aggregate)
    except (ValueError, KeyError, TypeError) as error:
        sys.exit(str(error))
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
