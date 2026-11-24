#!/usr/bin/env python3
"""Turn tbcopy result.csv into Markdown tables (stdlib only).

- Single rate value (e.g. chunk sweep with R=inf):
    one table, rows = chunk, columns = backend/dir/K.
- Multiple rate values (rate sweep):
    one table per (backend, dir, K), rows = chunk, columns = token rate R.
"""
import argparse
import csv
import math
import sys
from collections import OrderedDict

METRIC_NAMES = {"bw_gbps": "带宽", "bw_p5": "带宽 P5", "bw_p95": "带宽 P95", "submit_us": "单次提交开销"}
METRIC_UNITS = {"bw_gbps": "GB/s", "bw_p5": "GB/s", "bw_p95": "GB/s", "submit_us": "µs"}


def rate_key(r):
    return math.inf if r == "inf" else float(r)


def rate_head(r):
    return "R=∞" if r == "inf" else f"R={float(r):g}"


def fmt(v):
    return "—" if v is None else f"{v:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--metric", default="bw_gbps", choices=list(METRIC_NAMES))
    ap.add_argument("-o", "--out", help="write Markdown here (also printed)")
    a = ap.parse_args()

    with open(a.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("empty csv")

    rates = sorted({r["rate_gbps"] for r in rows}, key=rate_key)
    chunks = sorted({(int(r["chunk_bytes"]), r["chunk"]) for r in rows})
    groups = OrderedDict()
    for r in rows:
        key = (r["backend"], r["dir"], r["k"])
        groups.setdefault(key, {})[(int(r["chunk_bytes"]), r["rate_gbps"])] = float(r[a.metric])

    name, unit = METRIC_NAMES[a.metric], METRIC_UNITS[a.metric]
    out = []
    if len(rates) == 1:
        rate = rates[0]
        cols = list(groups)
        out.append(f"### 不同 chunk 下的{name}（{unit}，{rate_head(rate)}）\n")
        out.append("| chunk | " + " | ".join(f"{b.upper()} {d.upper()} K={k}" for b, d, k in cols) + " |")
        out.append("|---|" + "---:|" * len(cols))
        for cb, cl in chunks:
            out.append(f"| {cl} | " + " | ".join(fmt(groups[g].get((cb, rate))) for g in cols) + " |")
        out.append("")
    else:
        for (b, d, k), m in groups.items():
            out.append(f"### {b.upper()} {d.upper()}，K={k}：不同令牌速率 R（GB/s）下的{name}（{unit}）\n")
            out.append("| chunk | " + " | ".join(rate_head(r) for r in rates) + " |")
            out.append("|---|" + "---:|" * len(rates))
            for cb, cl in chunks:
                if any((cb, r) in m for r in rates):
                    out.append(f"| {cl} | " + " | ".join(fmt(m.get((cb, r))) for r in rates) + " |")
            out.append("")

    text = "\n".join(out)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
