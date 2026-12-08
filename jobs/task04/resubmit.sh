#!/bin/bash
# Upload a finished Task 04 run again without retraining (tasks/04-grid-shrink-lowest-s.md §5).
# The notebook runs top to bottom with RESUBMIT=<run id>: it reads the run's saved settings
# (outputs/grid_small/<run id>/run_env.json), loads its checkpoint (or the best-E snapshot of an
# unfinished run), refuses to train, re-scores the ONNX file and uploads it. A name already on the
# server is not uploaded twice; a FAILED one is retried as <name>-r2, -r3, ...
# Usage: jobs/task04/resubmit.sh <run id>          e.g. t18f2 or t18f2-long   (GPU job, ~10 min)
#        jobs/task04/resubmit.sh <run id> --here   (in this shell, e.g. inside an salloc GPU session)
set -euo pipefail
cd /home/msjoberg_ext/neuralearthfields-team6
RUN="${1:?usage: resubmit.sh <run id> [--here]}"
[ -f "outputs/grid_small/$RUN/run_env.json" ] || { echo "no outputs/grid_small/$RUN/run_env.json"; ls outputs/grid_small; exit 1; }
if [ "${2:-}" = "--here" ]; then
    RESUBMIT="$RUN" SCORE_WAIT_MIN="${SCORE_WAIT_MIN:-10}" uv run jupyter nbconvert --to notebook --execute \
        --ExecutePreprocessor.timeout=2300 starter_grid_small.ipynb \
        --output-dir "outputs/grid_small/$RUN" --output "starter_grid_small_resubmit_$(date +%H%M).ipynb"
else
    sbatch --partition=mlgpu_devel --time=00:59:00 --job-name="t04-resubmit-$RUN" \
        --export=ALL,RESUBMIT="$RUN",SCORE_WAIT_MIN="${SCORE_WAIT_MIN:-10}" jobs/task04/run.sbatch
    echo "log: logs/t04-t04-resubmit-$RUN-<job id>.log"
fi
