# Task 05: Is thinned-grid validation worth it? (go / no-go experiment)

**Status:** done (2026-12-08). **Result: USE-R**: tune Track 2 on the random 2% holdout R. See the decision paragraph in `val_scheme.ipynb`.
**Track:** 2 (Overparameterized Interpolator), validation methodology. **No submission.**
**Goal:** Decide, with evidence, whether to tune Track 2 models on a **thinned-grid
validation split** instead of the 2,655-point local test set. Thinned-grid validation means
training on every other ring and every other point within each ring, then validating on the
removed points. The answer is GO, NO-GO, or "use the simpler random holdout instead",
following the decision rule in §5.
**Notebook:** `val_scheme.ipynb` (an analysis notebook, not a model; see "CLAUDE.md rules"
below), helper code in `val_split.py`.
**Used by:** Task 06 (regional prior + tree stacking) takes its held-out split from here.

## Changes from the baseline

The baseline is the starter's evaluation: tune and compare on the 2,655-point local test set.
Changed values are in **bold**.

| Setting | Starter | **Task 05** |
|---|---|---|
| Model selection set | local test set, 2,655 points (±0.9 pp) | **compare three: local test, thinned split T, random 2% holdout R (100k validation points each, ±0.15 pp)** |
| Training set for tuning runs | all 5,504,940 points | **T: even ring and even slot (≈ 1.4M); R: random 98%; Test: all** |
| Distance settings (kNN bandwidth, `finest_deg`) | as tuned for 3.8 km spacing | **×2 on T (7.6 km spacing), ×1 on R and Test** |
| Models | Wrap + MLP | **kNN panel as a local probe only (§3.4, never exported); Task 02 grid model for the neural check (§3.5)** |
| New code | – | **`val_split.py` (ring/slot recovery, both splits), `val_scheme.ipynb`** |
| Output dir / checkpoint prefix | `outputs/`, `wrap_mlp_` | **`outputs/valscheme/`, `valscheme_`** |
| Submit | yes | **no (`submit = False`, no `submission.zip` is built)** |

## CLAUDE.md rules for this task

- **kNN is a measuring tool here, not a model.** The kNN panel in §3.4 runs only in
  `val_scheme.ipynb` to compare validation schemes. It is never exported to ONNX, packed
  or submitted. Nothing from this task is submitted.
- **No starter copy needed for `val_scheme.ipynb`**: it builds no new model and submits
  nothing. Load the data with the starter's `WorldCoverDataset` cell (copy it unchanged) so
  the points and labels are the same as in every other notebook.
- **The neural runs in §3.5 reuse an existing model** (the Task 02 grid model; import it
  from `multigrid.ipynb`'s code or `grid_small.py`, say which). They are short tuning runs, not
  submissions: no export, no Submit cell. If a model tuned with this protocol is submitted
  later, that happens in its own `starter_<model>.ipynb` as CLAUDE.md requires.

## 1. Why

The local test set has only 2,655 points (±0.9 pp standard error), so differences under
~2 pp can't be detected, and tuning on it overfits the test set.

Validating on held-out *grid* points is not the same task as the real test. Test points are
**off-grid**: median 1.97 km from the nearest training point, i.e. ~0.5 grid spacings on
the 3.8 km grid. A held-out grid point in a random holdout is ≥ 1 full spacing from the
nearest remaining point, which is a harder, different task.

Thinning the grid by 2 (~7.6 km spacing) puts the removed points ~0.5–0.7 *thinned*
spacings from the nearest kept point. That copies the test geometry, at twice the scale, with
~100k validation points (≈ ±0.15 pp).

Known costs, which this task measures:
- **Scale shift:** labels 7.6 km apart agree less than labels 3.8 km apart, so absolute
  accuracy will be lower than on the real test.
- **Rescaling:** every setting measured in distance (kNN bandwidth, grid `finest_deg`,
  jitter) is tuned for 2× spacing and must be **halved** for the full-data run. This task
  checks that the factor of 2 actually holds.

## 2. Data facts (verified)

- Training points lie on an **equal-area ring grid**: 4,102 latitude rings ~0.034°
  (~3.8 km) apart, each with `N` points evenly spaced at `360/N` degrees. Ocean is removed.
- Test points: off-grid random land points, median 1.97 km from the nearest training point.
- Reference test accuracies (full train → local test): 1-NN **0.690**, distance-weighted
  15-NN with weights `1/(d_km + 0.5)` **0.747**. The kNN code here must reproduce both
  (±0.1 pp) before anything else counts.

## 3. Implementation

New notebook **`val_scheme.ipynb`**, plus a small importable module **`val_split.py`** so
later tasks can reuse the split. Commit uncommitted changes first.

### 3.1 Recover ring and slot indices

Ocean is removed, so `N` per ring can't be read off directly. Recover it:

1. **Ring index:** sort the unique latitudes (group with a tolerance of ~1e-5°, not exact
   float equality). Expect exactly 4,102 rings; assert it.
2. **Within each ring:** the slot spacing is `360 / N`. Estimate it as the most common
   difference between sorted longitudes, set `N = round(360 / spacing)`, and take the ring's
   longitude offset from any point (`lon mod spacing`). Then
   `slot = round((lon − offset) · N / 360) mod N`.
   Cross-check `N` against the equal-area rule (`N ≈ N_equator · cos(lat)`): a ring with
   only a few land points can show a *multiple* of the true spacing as its most common gap.
   Where the two disagree, use the `cos(lat)` value if it passes the assert below.
3. **Assert the reconstruction:** for every training point, the longitude rebuilt from
   `(ring, slot, N, offset)` matches the stored longitude to < 1e-4°. Also assert that slots
   within a ring are unique. If any ring fails (e.g. a ring with very few land points),
   report it and leave those points in the training set (never in validation).

Store `ring`, `slot` and `N` per training point (int32 tensors, saved to disk with the
split).

### 3.2 Splits to compare

All splits use seed 0. Validation sets are capped at **100,000 points**, sampled uniformly
from the eligible held-out points.

| Split | Train on | Validate on | Distance settings |
|---|---|---|---|
| **T (thinned)** | points with even ring **and** even slot (≈ ¼, ~1.4M) | random 100k of the other ¾ | ×2 relative to full data |
| **R (random holdout)** | random 98% of points | random 100k of the held-out 2% | ×1 |
| **Test (reference)** | all training points | the 2,655 local test points | ×1 |

Within-ring parity uses the slot index, so the kept points in a ring are spaced at
`2 · 360/N`. Neighbouring rings aren't aligned, which is fine.

API in `val_split.py`:

```python
def thinned_split(ring, slot, n_val=100_000, seed=0) -> tuple[Tensor, Tensor]: ...  # train_idx, val_idx
def random_holdout(n_points, frac=0.02, n_val=100_000, seed=0) -> tuple[Tensor, Tensor]: ...
```

### 3.3 Geometry check (do this before any model)

For every split, compute each validation point's great-circle distance to the nearest
point of *its* training set. Divide by that split's grid spacing (7.6 km for T, 3.8 km for R
and Test). Plot the three histograms of this relative distance on one figure and report
median and 90th percentile:

| Split | Median distance (km) | Median relative distance | p90 relative distance |
|---|--:|--:|--:|
| Test | 1.97 (verify) | ≈ 0.52 | |
| T | | | |
| R | | | |

For the nearest-neighbour searches use `scipy.spatial.cKDTree` on **float64** unit vectors.
Convert chord length to km with `d_km = 2 · 6371.0088 · arcsin(chord / 2)`. Query `k = 50`
once per split and reuse the neighbour lists for every kNN configuration in §3.4.

### 3.4 Fidelity test with kNN (cheap, no training)

kNN has no training cost and its main setting is a distance, so it tests both ranking
fidelity and the rescaling rule. Panel of configurations (distances are the **full-data**
values; multiply by 2 for split T):

`k` is a count, not a distance: it stays the same on T.

| Family | Settings |
|---|---|
| Uniform vote | `k ∈ {1, 3, 5, 9, 15, 25, 50}` |
| Inverse distance `1/(d_km + ε)` | `k = 15`, `ε ∈ {0.1, 0.25, 0.5, 1, 2}` km; also `k ∈ {5, 25, 50}` at `ε = 0.5` |
| Gaussian `exp(−d²/2σ²)` | `k = 50`, `σ ∈ {0.5, 1, 2, 4, 8}` km |

That gives ~25 configurations. For each one, compute accuracy on Test, T and R.

Measures:

1. **Ranking fidelity:** Spearman ρ between T and Test accuracies across configurations,
   and between R and Test.
2. **Noise ceiling:** the Test column is itself noisy. Bootstrap the 2,655 test points
   (1,000 resamples), compute ρ between each resample's accuracies and the original Test
   accuracies, and report the median as the ceiling. The resample-vs-original ρ is
   optimistic, which makes this a generous ceiling. Report each split's ρ also as a
   fraction of the ceiling.
3. **Pick agreement:** the best configuration on T (with distances halved back) and the best
   on R. What is each pick's Test accuracy minus the best Test accuracy? Differences within
   the test noise (< 1 pp) count as agreement.
4. **Scale rule:** within the inverse-distance and Gaussian families, compare the best
   `ε` / `σ` on T, in T's own (×2) units, with the best on Test. A ratio of ≈ 2 means the
   halving rule holds. Report the ratio.
   If T is run only at the ×2 values, the ratio can only come out as 2 (or a jump of a whole
   grid step), so the test can't fail. Therefore run T for these two families on the
   **union** of the ×1 and ×2 values (`ε ∈ {0.1, 0.2, 0.25, 0.5, 1, 2, 4}`,
   `σ ∈ {0.5, 1, 2, 4, 8, 16}`), and find each split's best value by fitting a parabola to
   accuracy vs `log ε` (`log σ`) through the best point and its two neighbours. Use these
   extra T runs only for the ratio; ρ, pick and offset use the ×2 panel.
5. **Offset:** T accuracy minus Test accuracy for each configuration (expected negative).
   Report its mean and spread. A roughly constant offset is fine; an offset that changes a
   lot between configurations is a warning sign.

Plots: scatter of T vs Test and of R vs Test (one point per configuration, with Test
±1 SE bars), and accuracy vs `ε` / `σ` for all three splits, with T's x-axis halved.

### 3.5 Neural confirmation (only if §3.4 doesn't already say NO-GO)

kNN is a smoother. Check that the conclusion also holds for a trained model, using a model
whose main setting is a distance. Use the **Task 02 grid model** (or whatever trained
Track 2 model exists if Task 02 isn't implemented, and say which):

- `finest_deg ∈ {0.03, 0.06, 0.12, 0.24}` (full-data values; T uses ×2:
  `{0.06, 0.12, 0.24, 0.48}`).
- Short runs: 5,000 steps, batch 8,192, otherwise Task 02's config. Same seed.
- Train each setting twice: on T's training set (validate on T) and on the full training set
  (score on Test). That's 8 runs in total; R is optional (4 more).
- Report ranking agreement as in §3.4. Settings that differ by < 2 pp on Test are ties.

Checkpoints go to `checkpoints/`, logs to `outputs/valscheme/`. Checkpoint hash: add the split name and `finest_deg` to the `settings` string. Filename
prefix `valscheme_`.

## 4. Deliverables

1. `val_split.py` with both split functions, plus the saved split indices
   (`data/splits/thinned_seed0.pt`, `data/splits/random2pct_seed0.pt`; `data/` is
   gitignored, the files are large) and the recovered `ring` / `slot` / `N` arrays
   (`data/splits/ring_slot.pt`). `val_split.py` rebuilds them if missing.
2. The geometry table and histogram (§3.3).
3. The kNN results table (all ~25 configurations × Test / T / R), the ρ values with the noise
   ceiling, pick agreement, the scale ratio and the offset (§3.4), plus both plots.
4. The neural confirmation table (§3.5), if run.
5. **A decision paragraph** stating GO / NO-GO / USE-R according to §5. Under GO, also give
   the exact protocol later tasks should follow: which split, which distance settings to
   halve, and "retrain on the full data for the final model".
6. Wall-clock time per part.

## 5. Decision rule

**GO (adopt thinned validation for Track 2 tuning)** if all of:
- Geometry: T's median relative distance is within ±25% of Test's.
- Fidelity: ρ(T, Test) ≥ 0.7, **and** ≥ ρ(R, Test) − 0.05.
- Pick: T's best kNN configuration, with distances halved, is within 1 pp of the best
  Test accuracy.
- Scale: the best-bandwidth ratio is between 1.5 and 2.7 (the halving rule roughly holds).
- Neural, if run: no pair of settings that differs by > 2 pp on Test is ranked the other way
  round on T.

**USE-R (random holdout instead)** if R passes the fidelity and pick criteria, and
either T fails a GO criterion or R's ρ is at least T's ρ and R's pick is at least as close
as T's. R is simpler: no rescaling, and 98% of the data stays in training. R is not held to
the geometry criterion (its held-out points are ≥ 1 spacing away by construction).

Apply the rules in this order: USE-R if it holds, else GO if it holds, else NO-GO.

**NO-GO** otherwise. Then keep the local test set for final checks only, tune with the
larger of T/R anyway but treat results as indicative, and write down which criterion
failed.

If the Test noise ceiling is itself below ~0.7, the local test set is too noisy to judge
fidelity at all. Say so, and base the decision on geometry, scale rule and pick agreement.

## 6. Not in this task

- Building new models or submitting anything.
- Off-grid validation labels from external data (see the embedding discussion; needs a
  rules check).
- Multi-fold variants (the other three parity classes as alternative training sets). Add
  them later only if the decision is GO and more validation data is needed.
