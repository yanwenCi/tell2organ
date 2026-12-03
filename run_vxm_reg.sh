#!/usr/bin/env bash
#SBATCH --job-name=vxm_reg
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --output=logs/vxm_reg_%A_%a.out
# Unconditioned baselines (no prompt, no language, no prior): scripts/train_reg_vxm.py,
# VoxelMorph-style U-Net (vxm*) or TransMorph-style Swin transformer (tm*).
#
# Usage (from the repo root):
#   bash run_vxm_reg.sh list                       # index config seed
#   sbatch --array=0-12 run_vxm_reg.sh train       # all trainings (0-6 U-Net, 7-12 TransMorph)
#   bash run_vxm_reg.sh train <index>              # one training
#   sbatch run_vxm_reg.sh eval [run ...]           # evaluate all (or the given) runs + aggregate
#   SMOKE=1 bash run_vxm_reg.sh train 0            # 2 epochs x 5 iters -> runs_reg/_smoke_vxm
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

# vxm        same data and losses as text_lam08 / stiff (Dice on all organs, LNCC, bending, EPE),
#            no conditioning: the direct "no prior / no language" baseline (3 seeds)
# vxm_unsup  classic unsupervised VoxelMorph: LNCC + bending only
# vxm_as     as vxm, trained on the 'as' synthetic profile (compare with stiff_aff_as)
# tm, tm_as  same as vxm / vxm_as with the TransMorph backbone (--backbone transmorph)
#            (out of GPU memory: add --tm_checkpoint, or --tm_embed_dim 32)
JOBS=(
  "vxm        0"
  "vxm        1"
  "vxm        2"
  "vxm_unsup  0 --seg_weight 0 --gamma 0"
  "vxm_as     0 --synth_profile as"
  "vxm_as     1 --synth_profile as"
  "vxm_as     2 --synth_profile as"
  "tm         0 --backbone transmorph"
  "tm         1 --backbone transmorph"
  "tm         2 --backbone transmorph"
  "tm_as      0 --backbone transmorph --synth_profile as"
  "tm_as      1 --backbone transmorph --synth_profile as"
  "tm_as      2 --backbone transmorph --synth_profile as"
)

list() {
  for i in "${!JOBS[@]}"; do read -r cfg seed _ <<< "${JOBS[$i]}"; echo "$i $cfg seed$seed"; done
}

train() {
  local job=${JOBS[${1:?index required}]:?no such job index}
  local cfg seed extra
  read -r cfg seed extra <<< "$job"
  local out=runs_reg/$cfg/seed$seed cc=$C
  if [[ ${SMOKE:-0} == 1 ]]; then
    out=runs_reg/_smoke_vxm; cc="--data_dir $DATA --split $SPLIT --amp --epochs 2 --max_iters_per_epoch 5 --val_every 1 --val_cases 2"
  elif [[ -f $out/DONE ]]; then echo "skip $out (done)"; return; fi
  echo "=== train $out"
  python -u -m scripts.train_reg_vxm $cc ${extra:-} --seed $seed --out $out
  [[ ${SMOKE:-0} == 1 ]] || touch $out/DONE
}

eval_run() {
  local R=${1%/}
  if [[ ! -f $R/$CKPT ]]; then echo "skip $R (no $CKPT)"; return; fi
  for SP in $SYNTH; do
    local T=synthetic; [[ $SP == default ]] || T=synthetic_$SP
    if [[ $FORCE == 1 || ! -f $R/reg_eval_$T/summary.json ]]; then
      echo "=== $R ($T)"
      python -u -m scripts.evaluate_reg --run $R --ckpt $CKPT --pairs synthetic --synth_profile $SP \
          --modes identity all
    fi
  done
  for S in $SETS; do
    local P=${S}_prealign
    [[ -f $SEG/$P.csv ]] || { echo "no $SEG/$P.csv (run run_longitudinal_reg.sh prep)"; continue; }
    if [[ $FORCE == 1 || ! -f $R/reg_eval_$P/summary.json ]]; then
      echo "=== $R ($P)"
      python -u -m scripts.evaluate_reg --run $R --ckpt $CKPT --pairs $SEG/$P.csv --modes identity all
    fi
  done
}

evaluate() {
  if [[ $# -gt 0 ]]; then
    for R in "$@"; do eval_run "$R"; done
  else
    for i in "${!JOBS[@]}"; do read -r cfg seed _ <<< "${JOBS[$i]}"; eval_run runs_reg/$cfg/seed$seed; done
  fi
  local CFGS="vxm vxm_unsup vxm_as tm tm_as text_lam08 text_lamcond"
  for SP in $SYNTH; do
    local T=synthetic; [[ $SP == default ]] || T=synthetic_$SP
    python -u -m scripts.aggregate_reg --pairs $T --configs $CFGS --out runs_reg/table_reg_vxm_$T.csv || true
  done
  for S in $SETS; do
    [[ -f $SEG/${S}_prealign.csv ]] && python -u -m scripts.aggregate_reg --pairs ${S}_prealign --configs $CFGS \
        --out runs_reg/table_reg_vxm_${S}_prealign.csv || true
  done
  return 0
}

case "${1:-}" in
  list)  list ;;
  train) train "${2:-${SLURM_ARRAY_TASK_ID:?index required}}" ;;
  eval)  shift; evaluate "$@" ;;
  *) echo "usage: $0 {list|train <index>|eval [run ...]}"; exit 1 ;;
esac
