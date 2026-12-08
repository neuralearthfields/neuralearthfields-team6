#!/bin/bash
# Task 06: GPU part of the stacking experiment. Usage: sbatch jobs/task06/train.sbatch base_fold|prior_fold
# No export, no submission (tasks/06-regional-prior-tree-stacking.md).
#SBATCH --job-name=t06
#SBATCH --account=ag_ilr_russwurm
#SBATCH --partition=mlgpu_short
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/msjoberg_ext/neuralearthfields-team6/logs/t06-%x-%j.log
set -euo pipefail
cd /home/msjoberg_ext/neuralearthfields-team6
echo "commit $(git rev-parse HEAD); host $(hostname); mode $1; $(date)"
uv run python regional_stacking.py "$1"
