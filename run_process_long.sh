#!/usr/bin/env bash
#SBATCH --job-name=long
#SBATCH --nodes=1
#SBATCH --gpus=0
#SBATCH --time=2:00:00
#SBATCH --output=logs/long_%j.out

# ---- 1. environment --------------------------------------------------------
source /projects/u6aah/wen/conda/etc/profile.d/conda.sh
conda activate diffusion

python -m scripts.preprocess_longitudinal