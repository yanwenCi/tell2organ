#!/usr/bin/env bash
# Submit the Stage-2 pipeline as SLURM jobs:
#   prompt banks (built here, on the login node: needs internet) -> train (array, one task
#   per job in run_reg_experiments.sh, in parallel) -> eval after all trainings
# Usage: bash submit_reg_experiments.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
SB="sbatch --parsable --nodes=1 --gpus=1 --time=24:00:00"

bash run_reg_experiments.sh bank
N=$(bash run_reg_experiments.sh list | wc -l)
T=$($SB --job-name=reg_train --array=0-$((N - 1)) --output=logs/reg_train_%A_%a.out \
      --wrap='bash run_reg_experiments.sh train $SLURM_ARRAY_TASK_ID')
echo "train $T ($N jobs)"
E=$($SB --dependency=afterok:$T --job-name=reg_eval --output=logs/reg_eval_%j.out run_reg_experiments.sh eval)
echo "eval  $E"
