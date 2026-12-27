#!/usr/bin/env bash
# All-devices-running (cross-day) reference evaluation for one channel.
# Usage: bash scripts/run_allrunning.sh /path/to/MFAD_v1 CH1 [ar|mfcc|mfcc_pca] [k]
set -euo pipefail
MFAD="$1"; CH="$2"; FEAT="${3:-ar}"; ROOT="$(cd "$(dirname "$0")/.." && pwd)"; OUT="$ROOT/work/ar/$CH"
[ -f "$OUT/dataset.csv" ] || python "$ROOT/scripts/prepare_inputs.py" --mfad "$MFAD" --split "$ROOT/splits/splits_allrunning_crossday.csv" --channel "$CH" --out "$OUT"
cd "$ROOT/scripts" && python mfad_allrunning.py "$OUT" --features "$FEAT" --k "${4:-8}"
echo "Results in $OUT"
