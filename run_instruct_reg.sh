#!/usr/bin/env bash
#SBATCH --job-name=instr_reg
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --output=logs/instr_reg_%A_%a.out
# Instruction-driven registration: deform / prior / trust instructions (src/instructions.py).
#
#   bash run_instruct_reg.sh bank                  # LOGIN node (downloads the text encoder once)
#   bash run_instruct_reg.sh list
#   sbatch --array=0-3 run_instruct_reg.sh train
#   sbatch run_instruct_reg.sh eval [run ...]      # all (or given) runs + aggregate
#   SMOKE=1 bash run_instruct_reg.sh train 0       # 2 epochs x 5 iters -> runs_reg/_smoke_instruct
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs

source /projects/u6aah/wen/conda/etc/profile.d/conda.sh
conda activate diffusion

DATA=./data_preprocessed
SPLIT=./splits/split.json
BANK=banks/reg_instruct.npz
SEG=./data_longitudinal/AS_seg_mc
SETS=${SETS:-AS_baseline AS_consecutive}
FORCE=${FORCE:-0}
CKPT=${CKPT:-best.pt}
C="--data_dir $DATA --split $SPLIT --text_bank $BANK --amp --epochs 100"

JOBS=(
  "instruct_v2       0"
  "instruct_v2       1"
  "instruct_v2       2"
  "instruct_v2_gtcond 0 --p_parsed 0"     # ablation: network only ever sees ground-truth programs
)

bank() { [[ -f $BANK ]] || python -u -m scripts.build_instruction_bank --encoder hf --out $BANK; }

list() { for i in "${!JOBS[@]}"; do read -r cfg seed _ <<< "${JOBS[$i]}"; echo "$i $cfg seed$seed"; done; }

train() {
  local job=${JOBS[${1:?index required}]:?no such job index}
  read -r cfg seed extra <<< "$job"
  [[ -f $BANK ]] || { echo "missing $BANK: run 'bash run_instruct_reg.sh bank' on the login node"; exit 1; }
  local out=runs_reg/$cfg/seed$seed cc=$C
  if [[ ${SMOKE:-0} == 1 ]]; then
    out=runs_reg/_smoke_instruct
    cc="--data_dir $DATA --split $SPLIT --text_bank $BANK --amp --epochs 2 --max_iters_per_epoch 5 --val_every 1 --val_cases 2"
  elif [[ -f $out/DONE ]]; then echo "skip $out (done)"; return; fi
  echo "=== train $out"
  python -u -m scripts.train_reg_instruct $cc $extra --seed $seed --out $out
  [[ ${SMOKE:-0} == 1 ]] || touch $out/DONE
}

eval_run() {
  local R=${1%/}
  if [[ ! -f $R/$CKPT ]]; then echo "skip $R (no $CKPT)"; return; fi
  if [[ $FORCE == 1 || ! -f $R/reg_instruct_eval_synthetic/summary.json ]]; then
    echo "=== $R (synthetic)"
    python -u -m scripts.evaluate_reg_instruct --run $R --ckpt $CKPT --pairs synthetic
  fi
  for S in $SETS; do
    local P=${S}_prealign
    [[ -f $SEG/$P.csv ]] || { echo "no $SEG/$P.csv (run run_longitudinal_reg.sh prep)"; continue; }
    if [[ $FORCE == 1 || ! -f $R/reg_instruct_eval_$P/summary.json ]]; then
      echo "=== $R ($P)"
      python -u -m scripts.evaluate_reg_instruct --run $R --ckpt $CKPT --pairs $SEG/$P.csv --no_hd95
    fi
  done
}

evaluate() {
  if [[ $# -gt 0 ]]; then for R in "$@"; do eval_run "$R"; done
  else for i in "${!JOBS[@]}"; do read -r cfg seed _ <<< "${JOBS[$i]}"; eval_run runs_reg/$cfg/seed$seed; done; fi
  python -u -m scripts.aggregate_reg_instruct --pairs synthetic
  for S in $SETS; do
    [[ -f $SEG/${S}_prealign.csv ]] && python -u -m scripts.aggregate_reg_instruct --pairs ${S}_prealign
  done
  return 0
}

case "${1:-}" in
  bank)  bank ;;
  list)  list ;;
  train) train "${2:-${SLURM_ARRAY_TASK_ID:?index required}}" ;;
  eval)  shift; evaluate "$@" ;;
  *) echo "usage: $0 {bank|list|train <index>|eval [run ...]}"; exit 1 ;;
esac
