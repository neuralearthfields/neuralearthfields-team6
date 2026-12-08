#!/bin/bash
#SBATCH --job-name=quant
#SBATCH --account=ag_ilr_russwurm
#SBATCH --partition=mlgpu_devel
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/home/msjoberg_ext/neuralearthfields-team6/logs/quant-%j.log
set -euo pipefail
cd /home/msjoberg_ext/neuralearthfields-team6
uv run python jobs/quant/quant_test.py "$@"
