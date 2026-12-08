# Task 04: Shrink the run 4 grid model to the lowest S

**Status:** ready to implement
**Deadline: 2026-12-08 09:00 (CET), strict: the Hugging Face submission must be in by then.**
Plan for 08:50 (10 min margin): all training stops by 08:00, the submitting run starts by 08:20.
See §3.1 for the time plan.
**Track:** 1 (Most Efficient Overfitter). **Goal: the lowest S the server reports** (`efficiency`
in the Submit cell). Test accuracy is reported but not optimized.
**Notebook:** `starter_grid_small.ipynb`, a copy of `starter.ipynb` (CLAUDE.md rules). Helper code
in `grid_small.py` next to it.
**Replaces:** the old `03-siren-grid-2mb-longrun.md`. A 2 MB SIREN/grid can't reach S below run 4:
its best case was E ≈ 500k, so S ≈ 2.5×10¹¹.

## Changes from the baseline

The baseline is run 4 (`tasks/03-run4-grid-zero-error.md`, `run4_grid_zero_error.ipynb`). Changed
values are in **bold**.

| Setting | Run 4 | **Task 04** |
|---|---|---|
| Goal | E → 0 at fixed P | **lowest S: E stays ≈ 0 while P shrinks** |
| Notebook | `run4_grid_zero_error.ipynb` (copy of `multigrid.ipynb`) | **`starter_grid_small.ipynb`, a copy of `starter.ipynb`; model code in `grid_small.py`** |
| Encoder | Grid 12 × 2, 2° → 0.03°, `log2_table = 22` + SH(16) | same family; **`log2_table` and `features` swept (§3)** |
| Network | ReLU MLP 256 × 2 | same |
| Grid size | 46.27M values (185 MB fp32) | **2.6M–15M values (10–61 MB fp32)** |
| Hard-example replay | from 14,000, every 1,000 steps, half of each batch | **from 10,000** (smaller tables need it longer), otherwise the same |
| Kept weights | last step | **the step with the lowest E** (snapshot at each refresh, §2.2) |
| E check | PyTorch on all points, ONNX on a 100k sample | **ONNX on all 5,504,940 points**; that E goes into S |
| Weight storage in ONNX | fp32 | **fp32 and fp16 grid table both exported and scored; the lower S_MB is packed (§4; step 0 showed P is MB)** |
| Steps | 20,000 | **20,000 in the sweep; then the config the sweep chose trains until 08:00 (§3.2)** |
| Optimizer, LR, schedule, batch, seed | Adam 1e-2 / 1e-3, warmup + cosine to lr/50; 8,192; 0 | same in the sweep; **the long run's cosine runs over wall-clock time and ends at 08:00 (§3.2)** |
| Output dir | `outputs/run4/` | **`outputs/grid_small/<run id>/`** |
| Submit | by hand | **every sweep run submits at the end of its notebook run (`SUBMIT=1`); the long run is submitted at its end. User's decision for this task, in place of CLAUDE.md rule 7** |
| Compute | one SLURM job, A40 | **every run (sweep, long run, submitting run) is its own SLURM job on its own A40 (`jobs/task04/*.sbatch`); nothing runs on the login node** |
| Time limit | none | **wall-clock: training ends by 08:00, submission in by 08:50 (hard limit 09:00) (§3.1); `TRAIN_DEADLINE` stops a run early and keeps its best-E weights** |
| Logging | print + `logs/*.log` | **Weights & Biases (`wandb`), one run per sweep run, group `task04` (§2.4); prints and logs stay** |

## 1. What S rewards now

Run 4 reached **E = 1** with P = 46,406,957 stored values (186.3 MB). The score can be read two ways:

| P counted as | Run 4 S | Full lookup (5.5M values, E = 0) | What lowers S |
|---|--:|--:|---|
| Stored values (README, AGENTS.md) | 4.64×10⁷ | 5.50×10⁶ | P < 5.5M with E ≲ √P ≈ 2,000 |
| ONNX size in MB (server field `size_mb`, see Task 01) | 187.3 | – | each MB costs 1; E = 1, 2, 3 cost 1, 4, 9 |

Under both readings the same step comes next: make the grid much smaller and keep E near zero. Under
the MB reading, losing a few MB is worth only a few errors. So the selection rule is **the lowest
server S**, computed as follows.

**Step 0 result (2026-12-08 01:15):** the server's `efficiency` is `size_mb + errors²`
(`rff-resmlp-overfitter`: 0.184 MB + 1,706,090² = 2,910,743,088,100.18). **P is MB.** Run 4
(`run4-grid12x2-t22-sh16-mlp256x2-hard-20k`) was still `QUEUED` on the server at 01:15, so the bar
is its local server-style S = **187.3**. The scoring queue can take more than 30 minutes: an
upload that returns "Success" counts as submitted, even if the score comes later.

**Step 0 (before any training):** find run 4's server score, from the submission log or from
`my_submissions`. That shows which P the server uses (`efficiency` vs `size_mb` and `errors`), and
it is the bar to beat. Record it in the CLAUDE.md "Submissions so far" table. If run 4 was never
submitted, use its local server-style S (187.3) as the bar, and note that P's definition is still
unconfirmed.

## 2. Implementation

Follow CLAUDE.md "Every new model = a copy of the starter notebook":

1. Copy `starter.ipynb` to `starter_grid_small.ipynb`. Change only Config, Model, Training and
   Export cells, plus the model's name in the score tables. Data, plots, Score 1, Score 2 and Submit
   stay as in the starter.
2. Cell 0 opens with a **"Changes from the starter"** table (starter → this notebook), not the one
   above, which compares with run 4.
3. Move `SphericalHarmonics`, `MultiResGrid`, `GridSHMLP`, `GPUBatches` and `HardExampleReplay`
   from `run4_grid_zero_error.ipynb` into `grid_small.py` unchanged, except for one change: pass
   settings as arguments, not through the global `cfg`. Copy run 4's unit checks 1–7 into the Model
   cell; they must still pass.
4. `cfg.output = Path(f"outputs/grid_small/{run_id}")`, with `run_id` like `t18f2`.
5. `submission_name = f"starter-grid-small-{run_id}"`. `description` holds the git commit.
   Commit the notebook and `grid_small.py` before the submitting run.

### 2.1 Config for the sweep

`log2_table` and `features` come from the environment, so that every sweep run executes the same
notebook top to bottom:

```python
import os
log2_table = int(os.environ.get("GRID_LOG2_TABLE", 19))
features = int(os.environ.get("GRID_FEATURES", 2))
run_id = f"t{log2_table}f{features}"
```

Both are part of `repr(model)` (via `MultiResGrid.extra_repr`), so the checkpoint hash changes. Add
`hard_start`, `hard_refresh`, `hard_fraction` and `label_smoothing` to the hash settings, as in run 4.
`submit` comes from the environment too (`SUBMIT=1`); every sweep run submits (§5). Run each as
its own GPU job, with its own output notebook:

```sh
GRID_LOG2_TABLE=18 GRID_FEATURES=2 uv run jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=2300 starter_grid_small.ipynb \
    --output outputs/grid_small/t18f2/starter_grid_small.ipynb
```

### 2.2 Keep the best-E weights

In run 4, E was already 0 at steps 14,000 and 15,000, then went up to 12 and ended at 1. In
`HardExampleReplay`, after each refresh: if E ≤ the best so far, copy the state dict to CPU
(`{k: v.detach().cpu().clone()}`). Also refresh once after the last step. When training ends,
load the best snapshot and save the checkpoint from it. Log `best_E` and the step it came from.

### 2.2.1 Wall-clock deadline

Read `TRAIN_DEADLINE` (ISO time, e.g. `2026-12-08T08:00`) from the environment in Config. In the
training loop, check the clock at each hard-example refresh: if the next 1,000 steps would end after
the deadline, do a final refresh, load the best-E snapshot and stop. In the long run (§3.2) this is
the normal end of training, not a safety stop. Log `stopped_early` and the last
step. `TRAIN_DEADLINE` is not part of the checkpoint hash. A run that stops early still exports,
scores and counts in the sweep.

### 2.3 Score 1: E from the ONNX file

After export, predict **all** training points with onnxruntime (`intra_op_num_threads = 2`, chunks
of 2¹⁶). Time the full run: per CLAUDE.md the server does the same thing, so it must take a few
minutes at most. E in the Score 1 table is the ONNX E. If it differs from the PyTorch E, print both.
Print `S_values = P + E²` and `S_MB = size_MB + E²`. `size_MB` is the size of `model.onnx` in bytes
divided by 1e6, matching run 4.

### 2.4 Weights & Biases

Add `wandb` with `uv add wandb` (the API key is already in `~/.netrc`; the account has no personal entity on the W&B server, so runs go to the team `f-schi-university-of-m-nster`). The helpers live in
`grid_small.py`; the notebook only calls them.

- `wandb.init(entity="f-schi-university-of-m-nster", project="neural-earth-fields", group="task04", name=run_id, job_type="sweep"` or
  `"submit"`, `config=` all Config fields + the checkpoint hash + the git commit`)`.
- Every 100 steps: `train/loss`, `train/acc`, `lr`.
- Every refresh: `E`, `best_E`, `best_E_step`, hard-set size.
- At the end (`wandb.summary`): grid values, P (ONNX), `size_MB`, ONNX E, PyTorch E, `S_values`,
  `S_MB`, test acc, wall-clock, peak GPU memory, ONNX time on all points, `stopped_early`,
  errors per class (as a `wandb.Table`).
- `WANDB_MODE` comes from the environment. If the GPU nodes have no internet, run with
  `WANDB_MODE=offline` and `wandb sync` the run directories from the login node afterwards.
- A W&B failure must never stop a run: wrap `init`/`log` so they fall back to `mode="disabled"`
  with a warning. W&B settings are not part of the checkpoint hash.

The sweep table in §6 can be read from the W&B project (group `task04`).

## 3. Runs

Fixed: `levels = 12`, `coarsest_deg = 2.0`, `finest_deg = 0.03`, SH(16), MLP 256 × 2 (MLP + SH ≈
0.14M values in every run). Run them in this order, smallest P last, so that an early failure
stops the sweep:

| Run id | `log2_table` | `features` | Hashed levels | Grid values | fp32 MB | Note |
|---|--:|--:|--:|--:|--:|---|
| `t20f2` | 20 | 2 | 6 | 15.33M | 61.3 | safety point |
| `t19f2` | 19 | 2 | 7 | 8.61M | 34.4 | |
| `t18f2` | 18 | 2 | 8 | 4.77M | 19.1 | first under full lookup (5.5M) |
| `t19f1` | 19 | 1 | 7 | 4.30M | 17.2 | same P as `t18f2`: more rows or more features? |
| `t17f2` | 17 | 2 | 9 | 2.61M | 10.5 | only if `t18f2` reaches E ≤ 3 |

Run 4 took 27 min on one A40 with 1.9 GB peak memory. **Each run is its own SLURM job with its own
A40** (`jobs/task04/sweep.sbatch`), so all five sweep runs start at the same time.

### 3.0 Launching (implemented)

`jobs/task04/launch.sh [DEADLINE]` (default `2026-12-08T08:00`) refuses to run unless the notebook,
`grid_small.py` and `jobs/task04/` are committed. It then submits:

- five sweep jobs (`mlgpu_short`, one A40 each, `SUBMIT=1`, `SCORE_WAIT_MIN=5`), all at once;
- the long-run job (`mlgpu_medium`), `--dependency=afterany` on the sweep. It starts with
  `jobs/task04/choose.py --pick` (lowest S_MB over the finished sweep runs' `result.json`), then runs
  the notebook with `GRID_LONG=1` until `DEADLINE`, and uploads `starter-grid-small-<id>-long`.

Each run writes `outputs/grid_small/<run id>/{starter_grid_small.ipynb, result.json, model*.onnx,
submission.zip}`; logs go to `logs/t04-*.log`. `uv run python jobs/task04/choose.py` prints the §6
sweep table.

### 3.1 Time plan (start ≈ 01:00; submission in by 08:50, hard limit 09:00)

| Until | Step |
|---|---|
| 02:15 | Step 0, `grid_small.py`, notebook, unit checks 1–7, W&B check (a 200-step run shows up in W&B), commit |
| +40 min after start | **Sweep: all five runs in parallel**, one GPU job each (20,000 steps ≈ 27 min + export, ONNX E, upload). Each uploads its submission |
| right after | **The sweep chooses the model:** the config with the lowest S_MB (fp32 or fp16, whichever is lower) |
| 08:00 | **Long run of the chosen config (§3.2)**, its own GPU job (`jobs/task04/long.sbatch`): it trains as long as possible and stops at `TRAIN_DEADLINE=2026-12-08T08:00`. The weights it keeps are its best-E snapshot at that point |
| 08:15 | The long-run job exports, scores (ONNX E on all points, fp32 and fp16) and uploads its submission itself. All sweep runs are already submitted |
| 08:50 | Only if the long run's upload failed: a submitting run (top to bottom; it loads the checkpoint by hash, so it doesn't retrain), started by 08:20. 09:00 is a hard limit. Server scores in CLAUDE.md |

If a step runs late, drop the later optional work, not the submission. If the long run crashes,
submit the best sweep run.

### 3.2 The long run

**Deadline moved (04:25):** the submission deadline is 09:00, not 10:00. The long run already
running (`t20f2-long`, job 29551979, started 01:41 with `TRAIN_DEADLINE=09:00` in its schedule)
can't change its schedule, so:

- its SLURM time limit is cut so it ends at 07:59, with replay on from ≈ 05:20 and its best-E
  snapshot saved at every improvement. A dependent job (`RESUBMIT=t20f2-long`) then loads that
  snapshot, scores it and uploads it (≈ 08:10), without retraining;
- a second long run, `t20f2-long-b` (`RUN_TAG=-b`, `TRAIN_DEADLINE=08:00`, started ≈ 04:30), trains
  with a schedule that ends at 08:00 and uploads itself (≈ 08:10).

Both are on the server by 08:50; the lower server S is the result.

- **One run, the config the sweep chose.** It is not given a step count. It trains until the
  deadline `TRAIN_DEADLINE=2026-12-08T08:00`, and the version at that point is the one we use.
- **The learning-rate schedule runs over wall-clock time**, not steps: warmup, then cosine from lr
  to lr/50 over the time from the start to the deadline (progress = elapsed / total time). The LR
  has therefore reached its low end when the deadline stops the run, as it would at the end of a
  normal run. `hard_start` is at 50% of the time; refreshes stay every 1,000 steps.
- **At the deadline:** final refresh, load the best-E snapshot, save the checkpoint, export, score.
  That snapshot is the version that is submitted.
- **Checkpoint:** the long run saves to `outputs/grid_small/<run id>-long/` with `TRAIN_DEADLINE`
  and the schedule mode in the hash. The submitting run sets the same environment values, so it
  loads this checkpoint and doesn't retrain.
- Also save a checkpoint of the best-E snapshot at every refresh after `hard_start` (overwrite one
  file), so that a crash near the end still leaves a usable model.

**Stopping rule:** stop going smaller once a run's S is higher than the previous run's, under the
P definition from step 0. If the best run still has E > 0 and E² is larger than its MB (or than
√P, under the stored-values reading), that is still the config the long run (§3.2) gets: the extra training is meant to bring E down.

## 4. fp16 weights (step 0 showed P is MB)

Under the MB reading, storing the grid table in fp16 halves its size. Stored values stay the same.
Export the table as an fp16 initializer followed by a `Cast` to fp32. Input and output stay fp32,
so the contract is unchanged. Keep the MLP and SH buffers in fp32 (they're small). **E must be
measured on the fp16 ONNX file over all points** (§2.3). Rounding can flip points near decision
boundaries, so compare with the fp32 E. Every run exports both files and measures ONNX E on both;
`submission.zip` gets the one with the lower S_MB (`fp16_table = "auto"` in Config; `True`/`False`
force one). So the submission still comes from one top-to-bottom run.

## 5. Submit

Start the submitting run by 08:20 at the latest; the upload must be done by 08:50 (hard limit 09:00, §3.1). Every sweep run uploads its own submission at the end of its notebook run
(`SUBMIT=1`, name `starter-grid-small-<run id>`). The long run uploads at its end too
(`starter-grid-small-<run id>-long`), around 08:10.

**If an upload fails at the end of a run** (the model is trained and saved, only the submission
failed): `jobs/task04/resubmit.sh <run id>` (e.g. `t18f2-long`). It runs the notebook top to bottom
with `RESUBMIT=<run id>` as a short GPU job (~10 min): the run's settings come from
`outputs/grid_small/<run id>/run_env.json`, so it loads that run's checkpoint (or its best-E
snapshot if training never finished) and **never retrains** (it stops with an error if no checkpoint
exists). It re-scores the ONNX file and uploads. A name already on the server is not uploaded
twice; a `FAILED` one is retried as `<name>-r2`, `-r3`, ... `--here` runs it in the current shell
instead of as a job.

If the long run crashed or ended worse than the best sweep run, nothing new needs uploading: the best
sweep run is already submitted. A separate submitting run is only needed if the long run's upload
failed: put its settings as the Config defaults, commit, then run (it loads the checkpoint by hash):

```sh
uv run jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=2300 starter_grid_small.ipynb
```

The last cell prints the server's S, P (MB) and E. Add a row to the CLAUDE.md "Submissions so far"
table.

## 6. Deliverables

1. Step 0: run 4's server score and the P definition it implies.
2. Unit checks 1–7 pass.
3. Sweep table: run id, grid values, P (ONNX), MB, best E and its step, ONNX E, `S_values`,
   `S_MB`, test acc, wall-clock, peak GPU memory, ONNX inference time on all points (2 threads).
   Run 4 is the first row.
4. Curves per run: train loss/acc and E per refresh (in W&B, group `task04`; link in the report).
5. Errors per class for the submitted run, next to run 4's.
6. Server score of the submission (or the reason it wasn't submitted).

### Success criteria (server S, P in MB; read P/S as stored values if step 0 shows that)

- **Minimum:** S below run 4's (187.3; 4.64×10⁷ as values).
- **Good:** S ≤ 40 (e.g. `t19f2` at E ≤ 2); as values, S < 5.5×10⁶, beating the full lookup.
- **Stretch:** S ≤ 15 (≤ 12 MB with fp16 and E ≤ 1).

## 7. Not in this task

- Lookup tables, kNN, stored labels, exception lists (CLAUDE.md). The grid stores learned features
  that the MLP decodes, which CLAUDE.md allows.
- Excluding classes: each excluded point counts in E.
- Other families (SIREN, Wrap): they're far from E ≈ 0.
