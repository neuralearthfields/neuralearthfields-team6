#!/bin/bash
# One Task 04 run = one notebook run on its own A40 (tasks/04-grid-shrink-lowest-s.md).
# Settings come from the environment: GRID_LOG2_TABLE, GRID_FEATURES, GRID_LONG, TRAIN_DEADLINE,
# SUBMIT, SCORE_WAIT_MIN, FP16_TABLE. GRID_LOG2_TABLE=auto (long run): the best finished sweep run
# by server S, chosen by choose.py. RESUBMIT=<run id>: upload that finished run again, no training.
#SBATCH --job-name=t04
#SBATCH --account=ag_ilr_russwurm
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=/home/msjoberg_ext/neuralearthfields-team6/logs/t04-%x-%j.log
set -euo pipefail
cd /home/msjoberg_ext/neuralearthfields-team6
echo "commit $(git rev-parse HEAD); host $(hostname); $(date)"
if [ "${GRID_LOG2_TABLE:-}" = "auto" ]; then
    pick=$(uv run python jobs/task04/choose.py --pick)
    read -r GRID_LOG2_TABLE GRID_FEATURES <<< "$pick"
    export GRID_LOG2_TABLE GRID_FEATURES
    echo "chosen by the sweep: log2_table=$GRID_LOG2_TABLE features=$GRID_FEATURES"
fi
NB_OUT=starter_grid_small.ipynb
if [ -n "${RESUBMIT:-}" ]; then  # no training: the notebook loads the run's checkpoint and uploads
    RUN_ID="$RESUBMIT"; NB_OUT="starter_grid_small_resubmit_$(date +%H%M).ipynb"
else
    RUN_ID="t${GRID_LOG2_TABLE}f${GRID_FEATURES}$([ "${GRID_LONG:-0}" = 1 ] && echo -long || true)${RUN_TAG:-}"
fi
mkdir -p "outputs/grid_small/$RUN_ID"
echo "run $RUN_ID: deadline ${TRAIN_DEADLINE:-none}, submit ${SUBMIT:-0}"
status=0
uv run jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout="${NB_CELL_TIMEOUT:-2300}" \
    starter_grid_small.ipynb \
    --output-dir "outputs/grid_small/$RUN_ID" --output "$NB_OUT" || status=$?
echo "exit $status at $(date)"
cat "outputs/grid_small/$RUN_ID/result.json" || true
exit $status
