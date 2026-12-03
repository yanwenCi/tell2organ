#!/usr/bin/env bash
# Stage 1: controlled conditioning study (ISBI). 3 seeds per configuration.
# Order = priority. If you run out of time, stop after the P0 block.
#
# Usage (from the repo root):
#   bash run_seg_experiments.sh prep          # smoke test + preprocess + split
#   bash run_seg_experiments.sh train <seed>  # all trainings for one seed
#   bash run_seg_experiments.sh ctrl          # prompt-randomised control (needs mc/seed0)
#   bash run_seg_experiments.sh eval          # evaluation + aggregation
#   bash run_seg_experiments.sh all           # everything, sequentially
# On the cluster use submit_seg_experiments.sh, which runs the stages as SLURM jobs.
# Finished runs get a DONE marker and are skipped, so any stage can be resubmitted.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

source /projects/u6aah/wen/conda/etc/profile.d/conda.sh
conda activate diffusion

RAW=/projects/u6aah/wen/ProstateDatasets/MultiOrganData
DATA=./data_preprocessed
SPLIT=./splits/split.json
SEEDS="0 1 2"
FT="--epochs 50 --backbone_lr 1e-5 --head_lr 1e-4"
C="--data_dir $DATA --split $SPLIT --amp"

# train <out_dir> <args...>: skip if already finished
train() {
  local out=$1; shift
  if [[ -f $out/DONE ]]; then echo "skip $out (done)"; return; fi
  python -u -m scripts.train_seg "$@" --out "$out"
  touch "$out/DONE"
}

prep() {
  bash scripts/smoke_test.sh && rm -rf toy_smoke
  if [[ ! -f $DATA/preprocess_meta.json ]]; then
    python -u -m scripts.preprocess --in_dir $RAW --out_dir $DATA --spacing auto --shape 192 192 48
  fi
  # file names <site:3 digits><case:3 digits>; no patient ids available -> one case per patient
  if [[ ! -f $SPLIT ]]; then
    python -u -m scripts.make_split --data_dir $DATA --out $SPLIT --site_regex '^(\d{3})'
  fi
}

train_seed() {
  local S=$1
  # ---------------- P0
  train runs/mc/seed$S --model mc $C --epochs 100 --lr 1e-3 --seed $S
  INIT="--init_from runs/mc/seed$S/best.pt"
  train runs/ml_all/seed$S           --model ml   $C $FT $INIT --seed $S
  train runs/film_head_single/seed$S --model cond $C $FT $INIT --film_levels head --supervision single --seed $S
  train runs/film_head_all/seed$S    --model cond $C $FT $INIT --film_levels head --supervision all    --seed $S
  train runs/film_dec_all/seed$S     --model cond $C $FT $INIT --film_levels dec  --supervision all    --seed $S
  # ---------------- P1
  train runs/film_dec_single/seed$S  --model cond $C $FT $INIT --film_levels dec  --supervision single --seed $S
}

ctrl() {
  # prompt-randomised training control: one seed is enough
  train runs/ctrl_random/seed0 --model cond $C $FT --init_from runs/mc/seed0/best.pt --film_levels dec \
      --supervision single --prompt_control random --seed 0
}

evaluate() {
  for R in runs/*/seed*; do
    if [[ "$R" != runs/mc/* ]]; then
      python -u -m scripts.evaluate_seg --run $R --phase valid --thresholds 0.3 0.4 0.5
    fi
    python -u -m scripts.evaluate_seg --run $R --phase test --threshold auto
  done
  for S in $SEEDS; do
    for CTRL in null shuffled; do
      python -u -m scripts.evaluate_seg --run runs/film_dec_all/seed$S --phase test --control $CTRL
    done
  done

  python -u -m scripts.aggregate_seg --runs_dir runs --reference mc \
      --configs mc ml_all film_head_single film_head_all film_dec_single film_dec_all ctrl_random
  python -u -m scripts.aggregate_seg --runs_dir runs --control null     --reference film_dec_all --configs film_dec_all
  python -u -m scripts.aggregate_seg --runs_dir runs --control shuffled --reference film_dec_all --configs film_dec_all
}

case "${1:-all}" in
  prep)  prep ;;
  train) train_seed "${2:?seed required}" ;;
  ctrl)  ctrl ;;
  eval)  evaluate ;;
  all)   prep; for S in $SEEDS; do train_seed $S; done; ctrl; evaluate ;;
  *) echo "unknown stage: $1"; exit 1 ;;
esac
