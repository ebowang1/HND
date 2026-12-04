#!/usr/bin/env bash
# N x M discrete-block baselines; one batch per chunk, R=inf, K retained.
set -euo pipefail
cd "$(dirname "$0")/.."
SWEEP=${SWEEP:-block-size}
GPU=${GPU:-0}
CORE=${CORE:--1}
NUMA=${NUMA:-}
KS=${KS:-1,2}
BACKENDS=${BACKENDS:-ce,sm}
DIRS=${DIRS:-h2d,d2h}
GRIDS=${GRIDS:-0}
BLOCK=${BLOCK:-512}
GAP=${GAP:-4K}
ORDER=${ORDER:-shuffled}
SEED=${SEED:-42}
DURATION=${DURATION:-2}
WARMUP=${WARMUP:-0.5}
OUT=${OUT:-results/${SWEEP}_$(date +%Y%m%d_%H%M%S)}
EXTRA=${EXTRA:-}
case "$SWEEP" in
  block-size)
    BLOCKS=${BLOCKS:-1024}
    BLOCK_BYTES=${BLOCK_BYTES:-256B,512B,1K,2K,4K,8K,16K}
    ;;
  block-count)
    BLOCKS=${BLOCKS:-1,2,4,8,16,32,64,128,256,512,1024,2048,4096}
    BLOCK_BYTES=${BLOCK_BYTES:-1K}
    ;;
  *) echo "SWEEP must be block-size or block-count" >&2; exit 1 ;;
esac
make -s
mkdir -p "$OUT"
bash scripts/env_info.sh "$GPU" > "$OUT/env.txt" 2>&1 || true
CMD=(./build/tbcopy --layout discrete --gpu "$GPU" --core "$CORE"
     --backend "$BACKENDS" --dir "$DIRS" --k "$KS" --rates inf
     --blocks "$BLOCKS" --block-bytes "$BLOCK_BYTES" --chunk-blocks all
     --gap "$GAP" --order "$ORDER" --seed "$SEED" --grid "$GRIDS" --block "$BLOCK"
     --duration "$DURATION" --warmup "$WARMUP" --out "$OUT/result.csv")
# shellcheck disable=SC2206
[[ -n "$EXTRA" ]] && CMD+=($EXTRA)
[[ -n "$NUMA" ]] && CMD=(numactl --cpunodebind="$NUMA" --membind="$NUMA" "${CMD[@]}")
echo "+ ${CMD[*]}" | tee "$OUT/log.txt"
"${CMD[@]}" 2>&1 | tee -a "$OUT/log.txt"
python3 scripts/to_table.py "$OUT/result.csv" --sweep "$SWEEP" -o "$OUT/table.md"
echo "results in $OUT"
