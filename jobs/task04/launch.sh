#!/bin/bash
# Launch Task 04: five sweep runs in parallel (one A40 each, each uploads its submission), then the
# long run of the sweep's best config, which trains until DEADLINE and uploads at the end.
# Usage: jobs/task04/launch.sh [DEADLINE]   (default 2026-12-08T08:00)
set -euo pipefail
cd /home/msjoberg_ext/neuralearthfields-team6
DEADLINE="${1:-2026-12-08T08:00}"
if [ -n "$(git status --porcelain -- starter_grid_small.ipynb grid_small.py jobs/task04)" ]; then
    echo "commit starter_grid_small.ipynb, grid_small.py and jobs/task04 first (CLAUDE.md)"; exit 1
fi
ids=()
for run in "20 2" "19 2" "18 2" "19 1" "17 2"; do
    set -- $run
    id=$(sbatch --parsable --partition=mlgpu_short --time=01:30:00 --job-name="t04-t$1f$2" \
        --export=ALL,GRID_LOG2_TABLE=$1,GRID_FEATURES=$2,GRID_LONG=0,TRAIN_DEADLINE=$DEADLINE,SUBMIT=1,SCORE_WAIT_MIN=5 \
        jobs/task04/run.sbatch)
    echo "sweep t$1f$2: job $id"; ids+=("$id")
done
dep=$(IFS=:; echo "${ids[*]}")
id=$(sbatch --parsable --partition=mlgpu_medium --time=10:00:00 --job-name=t04-long \
    --dependency=afterany:$dep \
    --export=ALL,GRID_LOG2_TABLE=auto,GRID_LONG=1,TRAIN_DEADLINE=$DEADLINE,SUBMIT=1,SCORE_WAIT_MIN=25,NB_CELL_TIMEOUT=-1 \
    jobs/task04/run.sbatch)
echo "long run (after the sweep, until $DEADLINE): job $id"
