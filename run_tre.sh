#!/usr/bin/env bash
#SBATCH --job-name=tre
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/tre_%j.out
# Landmark TRE on the AS pairs that have landmarks (data_longitudinal/AS_landmarks, from
# scripts/map_as_landmarks.py), for stiffness runs and the unconditioned baselines.
# Results: <run>/reg_[stiff_]eval_<set>_prealign_ldmk/ and runs_reg/table_tre_*.csv
#
# Usage:  sbatch run_tre.sh
#         STIFF="stiff_aff_as" BASE="vxm tm" sbatch run_tre.sh
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs
source /projects/u6aah/wen/conda/etc/profile.d/conda.sh
conda activate diffusion

SEG=./data_longitudinal/AS_seg_mc
SETS=${SETS:-AS_baseline AS_consecutive}
STIFF=${STIFF:-stiff_aff_as stiff_v2}
BASE=${BASE:-vxm tm vxm_unsup}
FORCE=${FORCE:-0}

for S in $SETS; do
  P=$SEG/${S}_prealign.csv
  for c in $STIFF; do
    for r in runs_reg/$c/seed*; do
      [[ -f $r/best.pt ]] || continue
      [[ $FORCE == 1 || ! -f $r/reg_stiff_eval_${S}_prealign_ldmk/summary.json ]] || continue
      echo "=== $r ($S)"
      python -u -m scripts.evaluate_reg_stiff --run $r --pairs $P --landmark_pairs_only --no_hd95
    done
  done
  for c in $BASE; do
    for r in runs_reg/$c/seed*; do
      [[ -f $r/best.pt ]] || continue
      [[ $FORCE == 1 || ! -f $r/reg_eval_${S}_prealign_ldmk/summary.json ]] || continue
      echo "=== $r ($S)"
      python -u -m scripts.evaluate_reg --run $r --pairs $P --landmark_pairs_only --modes identity all
    done
  done
  python -u -m scripts.aggregate_reg_stiff --configs $STIFF --pairs ${S}_prealign_ldmk \
      --out runs_reg/table_tre_stiff_${S}_prealign.csv || true
  python -u -m scripts.aggregate_reg --configs $BASE --pairs ${S}_prealign_ldmk \
      --out runs_reg/table_tre_base_${S}_prealign.csv || true
done
