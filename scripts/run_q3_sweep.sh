#!/usr/bin/env bash
# Q3: compression sweep (17 runs, >= 8 required). Each run appends a row to results/compression_results.csv
# and logs one W&B run -> build the Parallel Coordinates chart in the W&B project UI.
# Usage: bash scripts/run_q3_sweep.sh [QAT_EPOCHS]   (default 0 = post-training quantisation only)
set -e
QAT=${1:-0}
CONFIGS=(
  "8 8 0.0"  "6 8 0.0"  "4 8 0.0"  "3 8 0.0"  "2 8 0.0"
  "8 6 0.0"  "6 6 0.0"  "4 6 0.0"  "8 4 0.0"  "4 4 0.0"
  "8 8 0.5"  "4 8 0.5"  "4 6 0.5"  "4 8 0.7"
  "4 8 0.5 8"  "3 8 0.5 8"  "4 8 0.7 8"           # 4th field = --dw_bits (mixed precision)
)
for c in "${CONFIGS[@]}"; do
  set -- $c
  echo "=== w=$1 a=$2 prune=$3 qat=$QAT ==="
  python test.py --weight_quant_bits "$1" --activation_quant_bits "$2" --prune_amount "$3" \
    --dw_bits "${4:-0}" --qat_epochs "$QAT" --save_packed --wandb
done
python scripts/plot_parallel.py --csv results/compression_results.csv --out results/parallel_coordinates.png
python scripts/select_best.py --csv results/compression_results.csv --max_drop 1.0
