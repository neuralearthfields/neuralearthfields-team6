#!/bin/bash
# Task 07 server probe: starter_ens_jitter.ipynb top to bottom with EJ_MEMBERS / EJ_NAME / EJ_SIREN_STEPS.
#SBATCH --job-name=t07-var
#SBATCH --account=ag_ilr_russwurm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/home/msjoberg_ext/neuralearthfields-team6/logs/t07-var-%x-%j.log
set -euo pipefail
cd /home/msjoberg_ext/neuralearthfields-team6
echo "commit $(git rev-parse HEAD); host $(hostname); $(date); $EJ_NAME: $EJ_MEMBERS"
mkdir -p "outputs/ens_jitter/$EJ_NAME"
uv run jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=2300 \
    starter_ens_jitter.ipynb --output-dir "outputs/ens_jitter/$EJ_NAME" --output starter_ens_jitter.ipynb
echo "done $(date)"
