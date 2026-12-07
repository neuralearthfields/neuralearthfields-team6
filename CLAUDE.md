# CLAUDE.md

Read `AGENTS.md` for the project overview. The rules below come first.

## No lookup tables

The competition does not allow lookup-table models. Never build or submit a model that
stores the training points (or their labels) and looks them up at inference time: no kNN,
no nearest-neighbour search, no hash/grid of stored labels, no memorised point table in the
ONNX graph. The model must be a learned function (e.g. SH/SIREN/grid-feature + MLP). The
`weighted_knn` cell in the starter is only a local benchmark to compare against; never
export or submit it.

## Every new model = a copy of the starter notebook

1. **Copy `starter.ipynb`** to `starter_<model>.ipynb`; only the ending changes, to the
   model's name (e.g. `starter_sh_siren.ipynb`).
2. **Change only what the model needs**: the Config fields, the Model / Training / Export
   cells, and the model's name in the score tables. Keep every other cell as in the starter
   (data, plots, Score 1, Score 2, Submit). Put helper code that gets long in a `.py` file next
   to the notebook and import it.
3. Start cell 0 with a **"Changes from the starter"** table.
4. Set `cfg.output = Path("outputs/<model>")` so runs don't overwrite each other's
   `submission.zip`.
5. Set a new, unique `submission_name` (e.g. `starter-<model>`) and record the git commit in
   `description`. Commit the notebook first, so that the commit has it.
6. **Submit by running the notebook from top to bottom** (`submit = True`); the last cell
   waits for and prints the server score:
   ```sh
   uv run jupyter nbconvert --to notebook --execute --inplace \
       --ExecutePreprocessor.timeout=2300 starter_<model>.ipynb
   ```
   Never upload a `submission.zip` built outside such a notebook run.
7. Submit the model with the **best score** for its track (local test accuracy for the
   Interpolator, `S = P + E²` for the Overfitter). If it doesn't beat the best one so far,
   set `submit = False`.

## Submissions so far

| Name | Notebook / script | Local test acc | Notes |
|---|---|--:|---|

(Earlier kNN lookup-table submissions were removed: lookup tables are not allowed.)

The server gives no reason when a submission fails. The likely cause is run time: the server
scores all 5.5M training points. Before submitting, time `session.run` on all training points
with `intra_op_num_threads=2`, and keep it to a few minutes.
