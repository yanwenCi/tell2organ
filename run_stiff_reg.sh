#!/usr/bin/env bash
#SBATCH --job-name=stiff_reg
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --output=logs/stiff_reg_%A_%a.out
# Stiffness-conditioned registration (per-organ control of stiffness, HyperMorph-style).
#
# Usage (from the repo root):
#   bash run_stiff_reg.sh list                      # index config seed
#   sbatch --array=12-19 run_stiff_reg.sh train      # v3 affine trainings (0-6 = v2, 7-11 = v1, done)
#   bash run_stiff_reg.sh train <index>             # one training
#   sbatch run_stiff_reg.sh eval [run ...]          # evaluate all (or the given) runs + aggregate
#   SMOKE=1 bash run_stiff_reg.sh train 0           # 2 epochs x 5 iters -> runs_reg/_smoke_stiff
# Finished runs get a DONE marker and are skipped.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs

source /projects/u6aah/wen/conda/etc/profile.d/conda.sh
conda activate diffusion

DATA=./data_preprocessed
SPLIT=./splits/split.json
SEG=./data_longitudinal/AS_seg_mc
SETS=${SETS:-AS_baseline AS_consecutive}
SYNTH=${SYNTH:-default as}           # synthetic eval profiles (src/synthetic.py:SYNTH_PROFILES)
FORCE=${FORCE:-0}
CKPT=${CKPT:-best.pt}
C="--data_dir $DATA --split $SPLIT --amp --epochs 100"

# v2 (indices 0-6): relative rigidity penalty (--rig_norm rel), stiffness map as
# an input channel, 30-epoch warm-up. Main model with 3 seeds; rho_max calibration with 1 seed each
# (pick the one where prostate rigRMS at prostate=1 is well below the free field's while
# bladder/rectum Dice stay at their free values); init from text_lam08 and a FiLM-only ablation.
# v2 held stiff regions RIGID; on AS data the stiff organs ended below identity Dice. v3 = stiff_aff*
# (indices 12-16, defaults of train_reg_stiff.py): stiff regions must stay close to the best AFFINE
# map (--rig_mode affine) and the rel-penalty denominator is detached (--rig_den detached).
# stiff_aff_as (17-19): same, trained on the 'as' synthetic profile (closer to the real AS pairs).
# v1 (stiff, stiff_rho1, stiff_rho100: abs penalty, FiLM only, 10-epoch warm-up) collapsed to the
# zero field; its flags are kept at the end so the runs stay reproducible (already DONE -> skipped).
JOBS=(
  "stiff_v2           0 --rho_max 1 --rig_mode rigid --rig_den live"
  "stiff_v2           1 --rho_max 1 --rig_mode rigid --rig_den live"
  "stiff_v2           2 --rho_max 1 --rig_mode rigid --rig_den live"
  "stiff_v2_rho03     0 --rho_max 0.3 --rig_mode rigid --rig_den live"
  "stiff_v2_rho3      0 --rho_max 3 --rig_mode rigid --rig_den live"
  "stiff_v2_init      0 --rho_max 1 --init runs_reg/text_lam08/seed0/best.pt --rho_warmup 5 --rig_mode rigid --rig_den live"
  "stiff_v2_nospatial 0 --rho_max 1 --no_spatial --rig_mode rigid --rig_den live"
  "stiff              0 --rho_max 10 --rig_norm abs --no_spatial --rho_warmup 10 --rig_mode rigid"
  "stiff              1 --rho_max 10 --rig_norm abs --no_spatial --rho_warmup 10 --rig_mode rigid"
  "stiff              2 --rho_max 10 --rig_norm abs --no_spatial --rho_warmup 10 --rig_mode rigid"
  "stiff_rho1         0 --rho_max 1 --rig_norm abs --no_spatial --rho_warmup 10 --rig_mode rigid"
  "stiff_rho100       0 --rho_max 100 --rig_norm abs --no_spatial --rho_warmup 10 --rig_mode rigid"
  "stiff_aff          0 --rho_max 1"
  "stiff_aff          1 --rho_max 1"
  "stiff_aff          2 --rho_max 1"
  "stiff_aff_rho3     0 --rho_max 3"
  "stiff_aff_init     0 --rho_max 1 --init runs_reg/text_lam08/seed0/best.pt --rho_warmup 5"
  "stiff_aff_as       0 --rho_max 1 --synth_profile as"
  "stiff_aff_as       1 --rho_max 1 --synth_profile as"
  "stiff_aff_as       2 --rho_max 1 --synth_profile as"
)

list() {
  for i in "${!JOBS[@]}"; do read -r cfg seed _ <<< "${JOBS[$i]}"; echo "$i $cfg seed$seed"; done
}

train() {
  local job=${JOBS[${1:?index required}]:?no such job index}
  read -r cfg seed extra <<< "$job"
  local out=runs_reg/$cfg/seed$seed cc=$C
  if [[ ${SMOKE:-0} == 1 ]]; then
    out=runs_reg/_smoke_stiff; cc="--data_dir $DATA --split $SPLIT --amp --epochs 2 --max_iters_per_epoch 5 --val_every 1 --val_cases 2"
  elif [[ -f $out/DONE ]]; then echo "skip $out (done)"; return; fi
  echo "=== train $out"
  python -u -m scripts.train_reg_stiff $cc $extra --seed $seed --out $out
  [[ ${SMOKE:-0} == 1 ]] || touch $out/DONE
}

eval_run() {
  local R=${1%/}
  if [[ ! -f $R/$CKPT ]]; then echo "skip $R (no $CKPT)"; return; fi
  for SP in $SYNTH; do
    local T=synthetic; [[ $SP == default ]] || T=synthetic_$SP
    if [[ $FORCE == 1 || ! -f $R/reg_stiff_eval_$T/summary.json ]]; then
      echo "=== $R ($T)"
      python -u -m scripts.evaluate_reg_stiff --run $R --ckpt $CKPT --pairs synthetic --synth_profile $SP
    fi
  done
  for S in $SETS; do
    local P=${S}_prealign
    [[ -f $SEG/$P.csv ]] || { echo "no $SEG/$P.csv (run run_longitudinal_reg.sh prep)"; continue; }
    if [[ $FORCE == 1 || ! -f $R/reg_stiff_eval_$P/summary.json ]]; then
      echo "=== $R ($P)"
      python -u -m scripts.evaluate_reg_stiff --run $R --ckpt $CKPT --pairs $SEG/$P.csv --no_hd95
    fi
  done
}

evaluate() {
  if [[ $# -gt 0 ]]; then
    for R in "$@"; do eval_run "$R"; done
  else
    for i in "${!JOBS[@]}"; do read -r cfg seed _ <<< "${JOBS[$i]}"; eval_run runs_reg/$cfg/seed$seed; done
  fi
  for SP in $SYNTH; do
    local T=synthetic; [[ $SP == default ]] || T=synthetic_$SP
    python -u -m scripts.aggregate_reg_stiff --pairs $T
  done
  for S in $SETS; do
    [[ -f $SEG/${S}_prealign.csv ]] && python -u -m scripts.aggregate_reg_stiff --pairs ${S}_prealign
  done
  return 0
}

case "${1:-}" in
  list)  list ;;
  train) train "${2:-${SLURM_ARRAY_TASK_ID:?index required}}" ;;
  eval)  shift; evaluate "$@" ;;
  *) echo "usage: $0 {list|train <index>|eval [run ...]}"; exit 1 ;;
esac
