#!/usr/bin/env bash
# Neighbor-day benchmark (with drift control) for one channel: prepare inputs, then AR(8) features and reference results.
# Usage: bash scripts/run_benchmark.sh /path/to/MFAD_v1 CH2
set -euo pipefail
MFAD="$1"; CH="$2"; ROOT="$(cd "$(dirname "$0")/.." && pwd)"; OUT="$ROOT/work/nd/$CH"
python "$ROOT/scripts/prepare_inputs.py" --mfad "$MFAD" --split "$ROOT/splits/splits_neighbor_day_benchmark.csv" --channel "$CH" --out "$OUT"
python "$ROOT/scripts/mfad_baselines.py" "$OUT"
echo "Results: $OUT/results.csv"
