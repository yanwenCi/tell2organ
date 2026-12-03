#!/usr/bin/env bash
#SBATCH --job-name=longi_seg
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=3:00:00
#SBATCH --output=logs/longi_seg_%j.out
# AS longitudinal data: preprocess axial T2 (same grid as data_preprocessed) -> MC-ensemble organ masks.
# The raw data in AS-Data is only read.
#
# Usage: bash run_longitudinal_seg.sh            # or: sbatch run_longitudinal_seg.sh
#        bash run_longitudinal_seg.sh seg        # skip preprocessing
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
mkdir -p logs

source /projects/u6aah/wen/conda/etc/profile.d/conda.sh
conda activate diffusion

RAW=/projects/u6aah/wen/ProstateDatasets/AS-Data
PRE=./data_longitudinal/AS
SEG=./data_longitudinal/AS_seg_mc

if [[ "${1:-all}" != "seg" ]]; then
  python -m scripts.preprocess_longitudinal --in_dir "$RAW" --out_dir "$PRE" \
      --ref_meta ./data_preprocessed/preprocess_meta.json
fi
python -m scripts.segment_longitudinal --data_dir "$PRE" --out_dir "$SEG" \
    --runs runs/mc/seed0 runs/mc/seed1 runs/mc/seed2
