#!/bin/bash
# Task 07: several sweep runs on ONE GPU, P at a time (runs are small: < 1 GB GPU memory each).
# Usage: sbatch jobs/task07/pack.sbatch "<arch sigma seed [finest]>;<...>" [P]
# No export, no submission (tasks/07-jitter-ensemble.md).
#SBATCH --job-name=t07p
#SBATCH --account=ag_ilr_russwurm
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/home/msjoberg_ext/neuralearthfields-team6/logs/t07p-%j.log
set -euo pipefail
cd /home/msjoberg_ext/neuralearthfields-team6
export PYTHONUNBUFFERED=1
echo "commit $(git rev-parse HEAD); host $(hostname); $(date)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
tr ';' '\n' <<< "$1" | xargs -P "${2:-4}" -I{} bash -c \
  'uv run python ens_jitter.py sweep {} > logs/t07-run-$(echo {} | tr " " _).log 2>&1; echo "done {} ($?) $(date +%T)"'
