#!/usr/bin/env bash
#SBATCH --job-name=reg_eval
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --output=logs/reg_eval_%j.out

# Evaluate the trained registration runs one after another, then build the tables.
#
#   sbatch eval_reg_simple.sh                               # all runs listed in RUNS below
#   sbatch eval_reg_simple.sh runs_reg/text_lamcond/seed0   # only this run
#
# A run that already has its summary.json is skipped, so you can resubmit after a timeout.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs tables

# ---- 1. environment --------------------------------------------------------
source /projects/u6aah/wen/conda/etc/profile.d/conda.sh
conda activate diffusion

# ---- 2. settings -----------------------------------------------------------
PAIRS=./longitudinal/pairs.csv          # real longitudinal pairs (skipped if the file does not exist)
LAMS="0 0.25 0.5 0.75 1"                # lambda values for the trade-off curve (conditioned runs only)

RUNS=(
  runs_reg/fixed_equal/seed0
  runs_reg/text_lam08/seed0
  runs_reg/text_lam08/seed1
  runs_reg/text_lam08/seed2
  runs_reg/text_lamcond/seed0
  runs_reg/text_lamcond/seed1
  runs_reg/text_lamcond/seed2
  runs_reg/multihot_lam08/seed0
  runs_reg/text_synthonly/seed0
  runs_reg/text_intersubj/seed0
)
if [ $# -gt 0 ]; then RUNS=("$@"); fi   # runs given on the command line replace the list

# ---- 3. evaluate each run --------------------------------------------------
for RUN in "${RUNS[@]}"; do
  echo "=================== $RUN ==================="

  if [ ! -f "$RUN/best.pt" ]; then
    echo "no best.pt -> skipped"
    continue
  fi

  # what to measure
  MODES="identity all composed matrix heldout null"
  if grep -q '"lam_cond": true' "$RUN/config.json"; then
    MODES="$MODES tradeoff"             # conditioned model: also sweep lambda
  fi

  # 3a. synthetic follow-ups of the held-out test cases (have exact ground truth)
  if [ -f "$RUN/reg_eval_synthetic/summary.json" ]; then
    echo "synthetic: already done"
  else
    python -u -m scripts.evaluate_reg --run "$RUN" --pairs synthetic \
        --modes $MODES --lam 0.8 --tradeoff_lams $LAMS
  fi

  # 3b. real longitudinal pairs
  if [ -f "$PAIRS" ]; then
    TAG=$(basename "$PAIRS" .csv)
    if [ -f "$RUN/reg_eval_$TAG/summary.json" ]; then
      echo "$TAG: already done"
    else
      python -u -m scripts.evaluate_reg --run "$RUN" --pairs "$PAIRS" \
          --modes $MODES --lam 0.8 --tradeoff_lams $LAMS
    fi
  fi
done

# ---- 4. build the LaTeX tables ---------------------------------------------
python -u -m scripts.make_reg_table --runs_dir runs_reg --tag synthetic --out tables/ablation_synthetic.tex
if [ -f "$PAIRS" ]; then
  python -u -m scripts.make_reg_table --runs_dir runs_reg --tag "$(basename "$PAIRS" .csv)" \
      --out tables/ablation_real.tex
fi

echo "done. tables are in tables/; per-run results in <run>/reg_eval_*/summary.json"
