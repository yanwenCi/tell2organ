#!/usr/bin/env bash
#SBATCH --job-name=longi_reg
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=24:00:00
#SBATCH --output=logs/longi_reg_%A_%a.out
# Evaluate the trained registration runs on the AS longitudinal pairs.
# Needs run_longitudinal_seg.sh to have run (images, predicted masks, AS_<mode>.csv).
# Masks are predictions from the MC ensemble, so Dice = agreement with propagated predicted masks.
#
# Steps:
#   prep        centroid pre-alignment of every pair set + identity baseline (raw vs. pre-aligned)
#   eval [run]  evaluate_reg on the pre-aligned pairs; all RUNS, the given run,
#               or RUNS[$SLURM_ARRAY_TASK_ID] in an array job
#   agg         tables runs_reg/table_reg_<pairs>.csv (lam-conditioned runs read at lam=0.8)
#
# Usage:
#   sbatch run_longitudinal_reg.sh                 # prep + eval all runs + agg, in one job
#   bash run_longitudinal_reg.sh prep
#   P=$(sbatch --parsable run_longitudinal_reg.sh prep)
#   E=$(sbatch --parsable --dependency=afterok:$P --array=0-8 run_longitudinal_reg.sh eval)
#   sbatch --dependency=afterok:$E run_longitudinal_reg.sh agg
#   bash run_longitudinal_reg.sh eval runs_reg/text_lam08/seed0      # one run
#   FORCE=1 MAX_PAIRS=5 SETS=AS_baseline bash run_longitudinal_reg.sh eval runs_reg/text_lam08/seed0
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs

source /projects/u6aah/wen/conda/etc/profile.d/conda.sh
conda activate diffusion

SEG=./data_longitudinal/AS_seg_mc            # predicted masks + AS_<mode>.csv
ALIGN=./data_longitudinal/AS_prealign        # shifted moving images/masks
OUT_ID=./data_longitudinal/AS_reg_identity   # identity baselines (no model)
SETS=${SETS:-AS_baseline AS_consecutive}     # pair sets (from segment_longitudinal.py)
FORCE=${FORCE:-0}
CKPT=${CKPT:-best.pt}
MAX_PAIRS=${MAX_PAIRS:-0}
MODES="identity all composed matrix heldout"
LAMS=${LAMS:-0 0.5 0.8 1}                    # dial settings for --lam_cond runs (0.8 is read by agg)
RUNS=(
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

prep() {
  for S in $SETS; do
    [[ -f $SEG/$S.csv ]] || { echo "missing $SEG/$S.csv: run run_longitudinal_seg.sh first"; exit 1; }
    python -u -m scripts.prealign_longitudinal --pairs $SEG/$S.csv --out_dir $ALIGN/$S \
        --out_csv $SEG/${S}_prealign.csv
    for P in $S ${S}_prealign; do
      python -u -m scripts.evaluate_reg --pairs $SEG/$P.csv --modes identity --out $OUT_ID/$P
    done
  done
}

eval_run() {
  local R=${1%/}
  if [[ ! -f $R/$CKPT ]]; then echo "skip $R (no $CKPT)"; return; fi
  local lams="-"   # "-": fixed-lam run, evaluated once
  grep -q '"lam_cond": true' $R/config.json && lams=$LAMS
  for S in $SETS; do
    local P=${S}_prealign
    [[ -f $SEG/$P.csv ]] || { echo "missing $SEG/$P.csv: run '$0 prep' first"; exit 1; }
    for l in $lams; do
      local sfx="" larg=""
      [[ $l != - ]] && sfx="_lam$l" && larg="--lam $l"
      if [[ $FORCE == 1 || ! -f $R/reg_eval_$P$sfx/summary.json ]]; then
        echo "=== $R ($P$sfx, $CKPT)"
        python -u -m scripts.evaluate_reg --run $R --ckpt $CKPT --max_pairs $MAX_PAIRS $larg \
            --pairs $SEG/$P.csv --modes $MODES
      else
        echo "skip $R $P$sfx (done; FORCE=1 to redo)"
      fi
    done
  done
}

agg() {
  for S in $SETS; do
    echo "=== identity baselines ($S)"
    for P in $S ${S}_prealign; do
      python -c "import json; print(f'  $P: Dice {json.load(open(\"$OUT_ID/$P/summary.json\"))[\"identity\"][\"dice\"]:.4f}')"
    done
    python -u -m scripts.aggregate_reg --pairs ${S}_prealign --lam 0.8
  done
}

case "${1:-all}" in
  prep) prep ;;
  eval)
    if [[ $# -gt 1 ]]; then
      for R in "${@:2}"; do eval_run "$R"; done
    elif [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
      eval_run "${RUNS[$SLURM_ARRAY_TASK_ID]}"
    else
      for R in "${RUNS[@]}"; do eval_run "$R"; done
    fi ;;
  agg) agg ;;
  all) prep; for R in "${RUNS[@]}"; do eval_run "$R"; done; agg ;;   # plain `sbatch run_longitudinal_reg.sh`
  *) echo "usage: $0 {all|prep|eval [run ...]|agg}"; exit 1 ;;
esac
