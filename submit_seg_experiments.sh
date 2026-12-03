#!/usr/bin/env bash
# Submit the Stage-1 pipeline as chained SLURM jobs:
#   prep -> train (array, one task per seed, in parallel); ctrl after seed 0; eval after all
# Usage: bash submit_seg_experiments.sh [--skip-prep]
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
SB="sbatch --parsable --nodes=1 --gpus=1 --time=24:00:00"

DEP=""
if [[ "${1:-}" != "--skip-prep" ]]; then
  P=$($SB --job-name=seg_prep --output=logs/seg_prep_%j.out run_seg_experiments.sh prep)
  DEP="--dependency=afterok:$P"
  echo "prep  $P"
fi
T=$($SB $DEP --job-name=seg_train --array=0-2 --output=logs/seg_train_%A_%a.out \
      --wrap='bash run_seg_experiments.sh train $SLURM_ARRAY_TASK_ID')
echo "train $T (seeds 0-2)"
R=$($SB --dependency=afterok:${T}_0 --job-name=seg_ctrl --output=logs/seg_ctrl_%j.out run_seg_experiments.sh ctrl)
echo "ctrl  $R"
E=$($SB --dependency=afterok:$T:$R --job-name=seg_eval --output=logs/seg_eval_%j.out run_seg_experiments.sh eval)
echo "eval  $E"
