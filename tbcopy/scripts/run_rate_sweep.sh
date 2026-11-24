#!/usr/bin/env bash
# Sweep token rate R for each chunk size: rows = chunk, columns = R.
# Env overrides: GPU, CORE, NUMA, CHUNKS, RATES, KS, BACKENDS, DIRS, DURATION, WARMUP, OUT, EXTRA
set -euo pipefail
cd "$(dirname "$0")/.."

GPU=${GPU:-0}
CORE=${CORE:--1}
NUMA=${NUMA:-}
CHUNKS=${CHUNKS:-16K,64K,256K,1M,4M}
RATES=${RATES:-1,2,4,8,12,16,20,24,inf}
KS=${KS:-1,2}
BACKENDS=${BACKENDS:-ce,sm}
DIRS=${DIRS:-h2d,d2h}
GRIDS=${GRIDS:-0}
BLOCK=${BLOCK:-512}
DURATION=${DURATION:-2}
WARMUP=${WARMUP:-0.5}
OUT=${OUT:-results/rate_sweep_$(date +%Y%m%d_%H%M%S)}
EXTRA=${EXTRA:-}

make -s
mkdir -p "$OUT"
bash scripts/env_info.sh "$GPU" > "$OUT/env.txt" 2>&1 || true

CMD=(./build/tbcopy --gpu "$GPU" --core "$CORE" --backend "$BACKENDS" --dir "$DIRS"
     --k "$KS" --chunks "$CHUNKS" --rates "$RATES" --grid "$GRIDS" --block "$BLOCK"
     --duration "$DURATION" --warmup "$WARMUP" --out "$OUT/result.csv")
# shellcheck disable=SC2206
[[ -n "$EXTRA" ]] && CMD+=($EXTRA)
[[ -n "$NUMA" ]] && CMD=(numactl --cpunodebind="$NUMA" --membind="$NUMA" "${CMD[@]}")

echo "+ ${CMD[*]}" | tee "$OUT/log.txt"
"${CMD[@]}" 2>&1 | tee -a "$OUT/log.txt"
python3 scripts/to_table.py "$OUT/result.csv" -o "$OUT/table.md"
echo "results in $OUT"
