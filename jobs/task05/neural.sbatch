#!/bin/bash
# Task 05 §3.5: one short Task 02 grid-model run per array index (split × finest_deg). No submission.
#SBATCH --job-name=t05-neural
#SBATCH --account=ag_ilr_russwurm
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=0-11
#SBATCH --output=/home/msjoberg_ext/neuralearthfields-team6/logs/t05-neural-%A_%a.log
set -euo pipefail
cd /home/msjoberg_ext/neuralearthfields-team6
SPLITS=(full T R); DEGS=(0.03 0.06 0.12 0.24)
split=${SPLITS[$((SLURM_ARRAY_TASK_ID / 4))]}; deg=${DEGS[$((SLURM_ARRAY_TASK_ID % 4))]}
echo "commit $(git rev-parse HEAD); host $(hostname); split $split finest_deg $deg; $(date)"
uv run python val_neural.py "$split" "$deg"
