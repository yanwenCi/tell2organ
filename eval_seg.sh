#!/usr/bin/env bash
#SBATCH --job-name=seg_eval
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=5:00:00
#SBATCH --output=logs/seg_eval_%j.out
# Stage 1 evaluation: threshold selection (valid) -> test metrics -> prompt controls
# -> overall and per-organ tables.
#
# Usage (from the repo root, or via sbatch):
#   bash eval_seg.sh                      # every run in runs/*/seed*
#   bash eval_seg.sh runs/film_dec_all/seed0 runs/mc/seed1   # only these runs, no aggregation
#   bash eval_seg.sh aggregate            # only rebuild the tables
#   FORCE=1 bash eval_seg.sh              # re-evaluate even if results exist
#   sbatch eval_seg.sh                    # same, as a SLURM job
# Outputs: <run>/eval_test_<control>/{per_case.csv,matrix.csv,summary.json,matrix.png}
#          runs/table_test_<control>.csv, runs/table_per_organ_test_<control>.csv
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs

source /projects/u6aah/wen/conda/etc/profile.d/conda.sh
conda activate diffusion

FORCE=${FORCE:-0}
THRESHOLDS="0.3 0.4 0.5"
CONTROLS="null shuffled"          # prompt controls, run on conditioned models
CONTROL_CONFIG=film_dec_all       # main conditioned model
CONFIGS="mc ml_all film_head_single film_head_all film_dec_single film_dec_all ctrl_random"

# eval_run <run_dir>: threshold selection + test evaluation (+ controls for CONTROL_CONFIG)
eval_run() {
  local R=${1%/}
  if [[ ! -f $R/best.pt ]]; then echo "skip $R (no best.pt)"; return; fi
  echo "=== $R"
  if [[ "$R" != runs/mc/* ]] && [[ $FORCE == 1 || ! -f $R/threshold_selection.json ]]; then
    python -u -m scripts.evaluate_seg --run $R --phase valid --thresholds $THRESHOLDS
  fi
  if [[ $FORCE == 1 || ! -f $R/eval_test_correct/summary.json ]]; then
    python -u -m scripts.evaluate_seg --run $R --phase test --threshold auto --control correct
  fi
  if [[ "$R" == runs/$CONTROL_CONFIG/* ]]; then
    for CTRL in $CONTROLS; do
      if [[ $FORCE == 1 || ! -f $R/eval_test_$CTRL/summary.json ]]; then
        python -u -m scripts.evaluate_seg --run $R --phase test --threshold auto --control $CTRL
      fi
    done
  fi
}

aggregate() {
  python -u -m scripts.aggregate_seg          --runs_dir runs --reference mc --configs $CONFIGS
  python -u -m scripts.aggregate_seg_per_organ --runs_dir runs --reference mc --configs $CONFIGS
  for CTRL in $CONTROLS; do
    python -u -m scripts.aggregate_seg          --runs_dir runs --control $CTRL \
        --reference $CONTROL_CONFIG --configs $CONTROL_CONFIG
    python -u -m scripts.aggregate_seg_per_organ --runs_dir runs --control $CTRL \
        --reference $CONTROL_CONFIG --configs $CONTROL_CONFIG
  done
}

if [[ "${1:-}" == aggregate ]]; then
  aggregate
elif [[ $# -gt 0 ]]; then
  for R in "$@"; do eval_run "$R"; done
else
  for R in runs/*/seed*; do eval_run "$R"; done
  aggregate
fi
