#!/usr/bin/env bash
#SBATCH --job-name=reg_eval
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=5:00:00
#SBATCH --output=logs/reg_eval_%j.out
# Stage 2 evaluation of trained registration runs: synthetic follow-ups of the TEST
# split, plus real longitudinal pairs if $PAIRS exists.
#
# Usage (from the repo root, or via sbatch):
#   bash eval_reg.sh                                  # runs_reg/text_lam08/seed0
#   bash eval_reg.sh runs_reg/text_lam08/seed1 ...    # these runs
#   sbatch eval_reg.sh [run ...]                      # same, as a SLURM job
#   FORCE=1 CKPT=last.pt MAX_PAIRS=10 bash eval_reg.sh
#   LAMS="0 0.5 1" bash eval_reg.sh runs_reg/text_lamcond/seed0   # dial settings for --lam_cond runs
# Outputs: <run>/reg_eval_<pairs>[_lam<lam>]/{per_pair.csv,summary.json,...}; tables are printed to the log.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs

source /projects/u6aah/wen/conda/etc/profile.d/conda.sh
conda activate diffusion

FORCE=${FORCE:-0}
CKPT=${CKPT:-best.pt}
MAX_PAIRS=${MAX_PAIRS:-0}
PAIRS=${PAIRS:-./longitudinal/pairs.csv}
MODES_SYNTH="identity all composed matrix heldout null"
MODES_LONG="identity all composed matrix heldout"
LAMS=${LAMS:-0 0.25 0.5 0.75 0.8 1}

eval_run() {
  local R=${1%/}
  if [[ ! -f $R/$CKPT ]]; then echo "skip $R (no $CKPT)"; return; fi
  local lams="-"   # "-": fixed-lam run, evaluated once
  grep -q '"lam_cond": true' $R/config.json && lams=$LAMS
  [[ -f $PAIRS ]] || echo "no $PAIRS: longitudinal evaluation skipped"
  local tag; tag=$(basename "$PAIRS" .csv)
  for l in $lams; do
    local sfx="" larg=""
    [[ $l != - ]] && sfx="_lam$l" && larg="--lam $l"
    if [[ $FORCE == 1 || ! -f $R/reg_eval_synthetic$sfx/summary.json ]]; then
      echo "=== $R (synthetic$sfx, $CKPT)"
      python -u -m scripts.evaluate_reg --run $R --ckpt $CKPT --max_pairs $MAX_PAIRS $larg \
          --pairs synthetic --modes $MODES_SYNTH
    else
      echo "skip $R synthetic$sfx (done; FORCE=1 to redo)"
    fi
    if [[ -f $PAIRS ]] && [[ $FORCE == 1 || ! -f $R/reg_eval_$tag$sfx/summary.json ]]; then
      echo "=== $R ($tag$sfx, $CKPT)"
      python -u -m scripts.evaluate_reg --run $R --ckpt $CKPT --max_pairs $MAX_PAIRS $larg \
          --pairs $PAIRS --modes $MODES_LONG
    fi
  done
}

if [[ $# -gt 0 ]]; then
  for R in "$@"; do eval_run "$R"; done
else
  eval_run runs_reg/text_lam08/seed0
fi
