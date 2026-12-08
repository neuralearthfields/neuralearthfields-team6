#!/bin/bash
# Task 07 phase C: run starter_ens_jitter.ipynb top to bottom (trains members on all points,
# exports, times ONNX, scores, submits if local test acc beats the bar). CLAUDE.md rule 6.
#SBATCH --job-name=t07-nb
#SBATCH --account=ag_ilr_russwurm
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/home/msjoberg_ext/neuralearthfields-team6/logs/t07-nb-%j.log
set -euo pipefail
cd /home/msjoberg_ext/neuralearthfields-team6
echo "commit $(git rev-parse HEAD); host $(hostname); $(date)"
uv run jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=2300 starter_ens_jitter.ipynb
echo "done $(date)"
