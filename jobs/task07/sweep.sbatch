#!/bin/bash
# Task 07 phase A/B: one member per array index, trained on split R's training points.
# Usage: sbatch --array=0-N jobs/task07/sweep.sbatch "<arch sigma seed [finest]>;<...>;..."
# No export, no submission (tasks/07-jitter-ensemble.md).
#SBATCH --job-name=t07
#SBATCH --account=ag_ilr_russwurm
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/msjoberg_ext/neuralearthfields-team6/logs/t07-%A_%a.log
set -euo pipefail
cd /home/msjoberg_ext/neuralearthfields-team6
IFS=';' read -ra RUNS <<< "$1"
args=${RUNS[$SLURM_ARRAY_TASK_ID]}
echo "commit $(git rev-parse HEAD); host $(hostname); run $args; $(date)"
uv run python ens_jitter.py sweep $args
