# Task 07: Coordinate jitter + test-time averaging + ensemble

**Status:** in progress (2026-12-08).
**Track:** 2 (Overparameterized Interpolator).
**Goal:** Raise held-out accuracy by (1) training on jittered coordinates so the models learn
local class probabilities instead of exact grid labels, (2) averaging predictions over a
small ring of offsets at inference (TTA), and (3) averaging several independently trained
members in one ONNX file.
**Code:** `ens_jitter.py` (jitter, `TTA`, `Ensemble`, sweep, analysis), `jobs/task07/sweep.sbatch`.
**Final notebook:** `starter_ens_jitter.ipynb` (a copy of `starter.ipynb`).

## Changes from the baseline

The baselines are the best Track 2 models so far: SH(40) + SIREN (Task 01, local test
0.736) and the grid model with `finest_deg` 0.24 (Task 05, local test 0.740, R 0.7235).
Changed values are in **bold**.

| Setting | Baseline | **Task 07** |
|---|---|---|
| Training inputs | exact grid coordinates | **+ Gaussian offset, σ ∈ {0, 1, 2, 3, 4} km per axis, new each batch** |
| Inference | one forward pass | **mean softmax over the query + 8 points on a circle of radius r ∈ {0, 1, 2, 3} km (TTA), inside the ONNX graph** |
| Model | one network | **ensemble: mean of the members' probabilities, logits = log(mean prob)** |
| Members | grid (f 0.24) or SH(40) + SIREN | **grid f ∈ {0.12, 0.24, 0.48} and SH(40) + SIREN, several seeds** |
| Model selection | local test | **R's 100k validation points (Task 05 USE-R); local test only as a final check** |
| Output / checkpoint prefix | – | **`outputs/ens_jitter/`, `ensjit_`** |

## CLAUDE.md rules

- Every member is a learned network; jitter and TTA are fixed coordinate offsets. No
  training point or label is stored in the ONNX file.
- Sweep runs (phase A/B) train on R's training points, export nothing and submit nothing.
- The final model is built in `starter_ens_jitter.ipynb` (copy of `starter.ipynb`; only
  Config, Model, Training, Export and the model name in the score tables change), trained on
  all points, run top to bottom with nbconvert, `submission_name` new, commit in `description`.
- Before submitting, time `session.run` on all 5,504,940 training points with
  `intra_op_num_threads=2`; keep it to a few minutes. Every TTA point and every member costs a
  full forward pass, so this limits K × (TTA points).

## Plan

- **Phase A (one seed each):** grid f0.24 σ 0–4; grid f0.48 σ 0, 2; grid f0.12 σ 2, 4;
  SIREN σ 0–3. Each run saves R and test probabilities for every TTA radius
  (`outputs/ens_jitter/sweep/`). Check: grid f0.24 σ 0 must reproduce Task 05's R 0.7235.
- **Phase B:** extra seeds of the best grid and SIREN configs; `ens_jitter.py analyze`
  gives seed-ensemble curves (K = 1..n) and a greedy mixed ensemble on R.
- **Phase C:** the chosen ensemble, retrained on all points, in `starter_ens_jitter.ipynb`;
  time it, submit if its local test accuracy beats the best Track 2 submission so far.

## Results

(filled in after the runs)
