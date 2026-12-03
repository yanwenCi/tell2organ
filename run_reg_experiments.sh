#!/usr/bin/env bash
#SBATCH --job-name=reg
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --output=logs/reg_%j.out
# Stage 2: language-guided organ-selective registration trained WITHOUT
# longitudinal data; tested on synthetic follow-ups and on real longitudinal pairs.
#
# Usage (from the repo root):
#   bash run_reg_experiments.sh bank              # build prompt banks (LOGIN node: needs internet once)
#   bash run_reg_experiments.sh list              # list training jobs (index config seed)
#   bash run_reg_experiments.sh train <index>     # one training job from the list
#   bash run_reg_experiments.sh eval [run ...]    # evaluate all (or the given) runs
#   bash run_reg_experiments.sh all               # everything, sequentially (very long)
# On the cluster use submit_reg_experiments.sh, which runs the trainings as a SLURM array.
# Finished runs/evaluations get a DONE marker and are skipped, so any stage can be resubmitted.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs

source /projects/u6aah/wen/conda/etc/profile.d/conda.sh
conda activate diffusion

DATA=./data_preprocessed
SPLIT=./splits/split.json
PAIRS=./longitudinal/pairs.csv          # your real longitudinal test pairs (see README)
TEXT=banks/reg_text.npz
MULTIHOT=banks/reg_multihot.npz
C="--data_dir $DATA --split $SPLIT --amp --epochs 100"

# index -> "<config> <seed> <extra args>"; main models with 3 seeds, ablations with 1 seed.
# The lam sweep (lam = 0 / 0.5 / 1) is replaced by text_lamcond: one lam-conditioned model,
# evaluated at the dial settings in $LAMS below.
JOBS=(
  "text_lam08     0 --text_bank $TEXT     --lam 0.8"
  "text_lam08     1 --text_bank $TEXT     --lam 0.8"
  "text_lam08     2 --text_bank $TEXT     --lam 0.8"
  "text_lamcond   0 --text_bank $TEXT     --lam 0.8 --lam_cond"
  "text_lamcond   1 --text_bank $TEXT     --lam 0.8 --lam_cond"
  "text_lamcond   2 --text_bank $TEXT     --lam 0.8 --lam_cond"
  "multihot_lam08 0 --text_bank $MULTIHOT --lam 0.8"
  "text_synthonly 0 --text_bank $TEXT     --lam 0.8 --p_synthetic 1.0"
  "text_intersubj 0 --text_bank $TEXT     --lam 0.8 --p_synthetic 0.0"
)

bank() {
  # compute nodes usually have no internet: run this stage on the login node
  [[ -f $TEXT ]]     || python -u -m scripts.build_text_bank --task reg --encoder hf       --out $TEXT
  [[ -f $MULTIHOT ]] || python -u -m scripts.build_text_bank --task reg --encoder multihot --out $MULTIHOT
}

list() {
  for i in "${!JOBS[@]}"; do read -r cfg seed _ <<< "${JOBS[$i]}"; echo "$i $cfg seed$seed"; done
}

train() {
  local job=${JOBS[${1:?index required}]:?no such job index}
  read -r cfg seed extra <<< "$job"
  local out=runs_reg/$cfg/seed$seed
  if [[ -f $out/DONE ]]; then echo "skip $out (done)"; return; fi
  for b in $TEXT $MULTIHOT; do
    [[ -f $b ]] || { echo "missing $b: run 'bash run_reg_experiments.sh bank' on the login node"; exit 1; }
  done
  echo "=== train $out"
  python -u -m scripts.train_reg $C $extra --seed $seed --out $out
  touch $out/DONE
}

LAMS="0 0.25 0.5 0.75 0.8 1"   # dial settings evaluated for --lam_cond runs (0.8: main table)

eval_run() {
  local R=${1%/}
  if [[ ! -f $R/best.pt ]]; then echo "skip $R (no best.pt)"; return; fi
  if grep -qE '"model": "(stiff|instruct)"' $R/config.json; then echo "skip $R (stiffness/instruction run: own eval script)"; return; fi
  local lams="-"   # "-": fixed-lam run, evaluated once
  grep -q '"lam_cond": true' $R/config.json && lams=$LAMS
  local tag; tag=$(basename "$PAIRS" .csv)
  for l in $lams; do
    local sfx="" larg=""
    [[ $l != - ]] && sfx="_lam$l" && larg="--lam $l"
    if [[ ! -f $R/reg_eval_synthetic$sfx/DONE ]]; then
      echo "=== eval $R (synthetic$sfx)"
      python -u -m scripts.evaluate_reg --run $R $larg --pairs synthetic --modes identity all composed matrix heldout null
      touch $R/reg_eval_synthetic$sfx/DONE
    fi
    if [[ -f $PAIRS && ! -f $R/reg_eval_$tag$sfx/DONE ]]; then
      echo "=== eval $R (longitudinal$sfx)"
      python -u -m scripts.evaluate_reg --run $R $larg --pairs $PAIRS --modes identity all composed matrix heldout
      touch $R/reg_eval_$tag$sfx/DONE
    fi
  done
}

evaluate() {
  if [[ $# -gt 0 ]]; then
    for R in "$@"; do eval_run "$R"; done
  else
    for R in runs_reg/*/seed*; do eval_run "$R"; done
  fi
  python -u -m scripts.aggregate_reg --pairs synthetic
  if [[ -f $PAIRS ]]; then python -u -m scripts.aggregate_reg --pairs "$(basename "$PAIRS" .csv)"; fi
  # external baselines (ANTs SyN / uniGradICON): export DDFs as <pair_id>_ddf.nii.gz, then
  # python -m scripts.evaluate_reg --pairs $PAIRS --modes external --external_dir baselines/unigradicon --external_name uniGradICON
}

case "${1:-all}" in
  bank)  bank ;;
  list)  list ;;
  train) train "${2:-}" ;;
  eval)  shift; evaluate "$@" ;;
  all)   bank; for i in "${!JOBS[@]}"; do train $i; done; evaluate ;;
  *) echo "unknown stage: $1"; exit 1 ;;
esac
