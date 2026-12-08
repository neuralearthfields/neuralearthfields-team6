# Task 06: Regional class-probability features + decision tree as a final decision step

**Status:** ready to implement (Task 05's splits exist in `data/splits/`)
**Track:** 2 (Overparameterized Interpolator). Track 1 not considered.
**Notebooks:** `regional_stacking.ipynb` (experiment, no submission) and, only if GO,
`starter_regional_stacking.ipynb` (a copy of `starter.ipynb`, builds and submits the final
model). Helper code in `regional_stacking.py`.
**Goal:** Test whether a final decision step improves test accuracy. The step is a
decision tree, or boosted trees, that sees the base model's class probabilities plus
*regional* information: how likely each class is in the area and whether it occurs nearby
at all. The answer is GO or NO-GO, following §6.

## Changes from the baseline

The baseline is the best Track 2 model so far, used unchanged as the base model (§3.1).
Changed values are in **bold**.

| Setting | Base model alone | **Task 06** |
|---|---|---|
| Pipeline | `coords` → base network → logits | **`coords` → base network + regional-prior network → decision layer (bias / tree) → logits** |
| New network | – | **regional prior: SH(16) → MLP 256 × 2 → 11 frequency + 11 presence outputs (§3.2)** |
| Decision layer | argmax | **M1 per-class bias, M2–M4 trees on base outputs (+ prior) (§4)** |
| Model selection | local test (2,655 points, ±0.9 pp) | **2 × 50k stacking halves of Task 05's validation split (±0.15 pp); local test only as a harm check** |
| Lookup features (kNN votes, class distances) | – | **diagnostic only (M5, M6), never in the ONNX file** |
| ONNX contract | `coords` → `logits` `[batch, 11]` | same; **the tree is inside the file, standard ops only (§5)** |
| Notebook / output / prefix | the base model's starter copy | **`regional_stacking.ipynb` (experiment); if GO `starter_regional_stacking.ipynb`, `outputs/regional_stacking/`, checkpoint prefix `stack_`** |
| Submit | – | **only if GO and the local test accuracy beats the best Track 2 submission so far (§6)** |

## CLAUDE.md rules for this task

- **No lookup tables in anything submitted.** Set X (kNN votes, distance to the nearest
  point of each class, class fractions within a radius) is computed from stored training
  labels, so it only goes into the diagnostics M5/M6. It is never exported. The ball-query
  targets for the regional-prior network (§3.2) are training targets only; the network
  learns them as a smooth SH function and stores no points.
- **The trees are learned functions of model outputs**, not stored points: keep
  `min_samples_leaf ≥ 50`, so no leaf can single out individual training points by location.
- **The experiment notebook builds no submission.** If the decision is GO, the final model is
  built in `starter_regional_stacking.ipynb`, a copy of `starter.ipynb` where only the Config,
  Model, Training and Export cells and the model name in the score tables change. It opens
  with a "Changes from the starter" table and sets `cfg.output = Path("outputs/regional_stacking")`,
  `submission_name = "starter-regional-stacking"` and the git commit in `description`
  (commit the notebook first). Submit by running it top to bottom with nbconvert.
- **Time the ONNX file before submitting:** `session.run` on all 5,504,940 training points
  with `intra_op_num_threads=2` must take only a few minutes. A tree converted to tensor ops
  can be slow; if it is too slow, use fewer or shallower trees, or ship M1.

## 1. Why, and what can go wrong

The idea: the base model sometimes predicts a class that is implausible for the region
(e.g. mangroves inland, snow in the tropics), or misses a class that is common nearby. A
decision layer that knows "class c is (not) present within ~20 km here" could fix those
cases.

What theory says, so the experiment is honest:
- If the base model's probabilities were perfectly calibrated, its argmax would already be
  the accuracy-optimal decision and no post-hoc layer could help. Gains can only come from
  (a) **miscalibration** (per class or per region) or (b) **information the base model
  doesn't use well**. A smooth network can blur rare, localized classes, for example.
- The base model already sees regional context implicitly, so expect **small gains (< 1–2 pp)**.
  That is below the noise of the 2,655-point test set (±0.9 pp), so all decisions here are
  made on a large held-out set, not on the test set.

Hard pitfalls, which the design below avoids:
1. **Never fit the decision layer on predictions for training points.** An overparameterized
   model nearly memorises its training labels, so on its own training points it looks almost
   always right. The tree would learn "always trust the model", which is useless at test
   points. The tree must be fitted on **held-out** predictions.
2. **No lookups in the deployed model** (rules). Regional class statistics stored as a table
   (per-region frequencies, kNN votes, distance to the nearest training point of each class)
   are lookups. In the deployed model, regional information must come from a **learned
   network** (§3.2). Lookup features are used only as a *diagnostic upper bound* (feature
   set X) and are never submitted.
3. **ONNX contract:** the final file must still map `coords` → `logits` `[batch, 11]`, and
   the tree has to be inside it (§4).

## 2. Data and splits

Use Task 05's recommended split (its decision paragraph in `val_scheme.ipynb`; the split
files are in `data/splits/`, loaded with `val_split.load_or_build()`). If Task 05 said NO-GO,
use the random 2% holdout **R**. Hold-out points at test-like distances are
exactly what the decision layer must be trained on.

| Set | Contents | Used for |
|---|---|---|
| fold-train | split's training points | train the base model and the regional-prior network for stacking |
| stack-A, stack-B | split's 100k validation points, randomly halved (seed 0) | fit the decision layer on one half, evaluate on the other, then swap (2-fold) and average |
| full train | all training points | retrain base + prior networks for the final model |
| local test | 2,655 points | final sanity check only |

If Task 05 chose the thinned split T, the fold models run at 2× spacing, so their
probabilities are less confident than the full-data models'. That is a train/deploy shift
for the tree. Report the local-test result of the final pipeline separately, and treat a
big gap between stack-B and test as a warning.

## 3. Features

### 3.1 Base model outputs (set B)

Base model: the Track 2 model with the best local test accuracy so far. Today that is
SH(40) + SIREN (Task 01, `starter_sh_siren.ipynb`, 0.736); the Task 02 grid model scored
0.677 and is not the base. Train it twice with its own config: on fold-train (for stacking)
and on full train (for the final model). State which model and checkpoints were used. From its softmax on each point:
- the 11 class probabilities
- max probability, margin (top-1 minus top-2), entropy
- `sin(lat)`, `cos(lat)·cos(lon)`, `cos(lat)·sin(lon)` (location itself, for regional rules)

### 3.2 Learned regional prior (set P, deployable)

This is the "probability that a class exists in a region" part. It's implemented as a
**network**, so it is allowed in the deployed model. A small SH network
(`SphericalHarmonics(L = 16)` from Task 01 → MLP 256 × 2 → 22 outputs), trained on
fold-train with two heads:

1. **Regional frequency** (11 outputs, softmax, CE): the class distribution at a ~100 km
   scale. Target = soft label from the class fractions of all fold-train points within
   `r_freq = 100 km`. `L = 16` is smooth enough that it can't memorise single points.
2. **Presence** (11 outputs, sigmoid, BCE): target_c = 1 if any fold-train point within
   `r_pres = 20 km` has class c. This is the "does class c exist around here at all"
   signal, most useful for rare classes (mangroves 0.1%, built-up 0.7%, wetland 1.6%).

Build the targets offline with `cKDTree` ball queries on float64 unit vectors. Those are
training targets only, not stored in the model. Distances above are full-data values; if
the split is T, multiply by 2 for the fold models.

Report the presence head's average precision per class on stack-A/B. If it can't separate
presence from absence for rare classes (AP close to the class base rate), set P won't help,
and you should say so.

### 3.3 Lookup features (set X, diagnostic only, never deployed)

Computed directly from fold-train labels with `cKDTree`:
- kNN vote fractions at `k ∈ {5, 15, 50}` (33 values)
- distance in km to the nearest fold-train point of each class (11 values)
- class fractions within 20 km and within 100 km (22 values)

Purpose: the best case for regional information. If even B + X barely beats the base
model, a learned version (P) won't, and the idea is dead.

## 4. Decision layers to compare

All fitted on stack-A, evaluated on stack-B, then swapped; report the mean of both folds.

| ID | Layer | Features | Deployable |
|---|---|---|---|
| M0 | base argmax | – | yes (reference) |
| M1 | per-class logit bias (11 numbers), fitted to maximise accuracy (coordinate search, or logistic regression with only a bias on the fixed log-probs) | B | yes |
| M2 | `DecisionTreeClassifier`, `max_depth ∈ {4, 6, 8, 12}`, `min_samples_leaf ∈ {50, 200, 1000}` | B | yes |
| M3 | same as M2 | B + P | yes |
| M4 | gradient-boosted trees (sklearn `HistGradientBoostingClassifier`, ≤ 300 trees, `max_depth ≤ 6`, early stopping on an inner 10% split of the fitting half) | B + P | yes, if exportable (§5) |
| M5 | same as M4 | B + P + X | **no** (diagnostic upper bound) |
| M6 | same as M4 | B + X | **no** (diagnostic) |

Tune the M2/M4 settings only inside the fitting half (inner split), never on the evaluation
half.

What each comparison answers:
- M1 vs M0: is it just per-class miscalibration? If M1 captures most of the gain, ship M1
  (11 numbers, trivial in ONNX) and skip the tree.
- M2 vs M1: does a tree on the model's own outputs add anything beyond bias correction?
- M3/M4 vs M2: does the **learned regional prior** add information? This is the core
  question.
- M5/M6 vs M4: how much regional information is the learned prior missing compared with
  lookups?

## 5. ONNX integration (only for the winning deployable layer)

The final file contains the base network, the regional-prior network (if used) and the
decision layer, still `coords` → `logits` `[batch, 11]`.

- **M1:** add the bias vector to the base logits. Trivial.
- **Trees (M2–M4):** two routes. Check with the organisers which is allowed:
  1. `skl2onnx` → `ai.onnx.ml` `TreeEnsembleClassifier`. This needs the evaluation runtime to
     support the `ai.onnx.ml` domain.
  2. Convert the tree to standard tensor ops with Microsoft Hummingbird (GEMM strategy), so
     no `ai.onnx.ml` ops are needed. **Use this route** unless the organisers confirm
     `ai.onnx.ml` support. Add `hummingbird-ml` with `uv add` (and `skl2onnx` only if
     route 1 is confirmed).
- The tree outputs probabilities. Emit `logits = log(p + 1e-6)` so argmax is unchanged.
- Merge the graphs with `onnx.compose` or export one PyTorch wrapper. Verify that argmax
  agreement between the ONNX file and the Python pipeline (base → features → tree) is
  ≥ 99.99% on 100k points, and that input/output names match the contract.
- Recompute features exactly as in training, including the order of the 11 classes.
- Time `session.run` on all 5,504,940 training points with `intra_op_num_threads=2`
  (CLAUDE.md); it must stay at a few minutes.

Final model: retrain the base and regional-prior networks on the **full** training set, keep
the decision layer fitted on stack-A ∪ stack-B (refit on all 100k with the chosen settings),
and score on the local test set.

## 6. Decision rule

Gains are measured on stack-B (2-fold mean, ~100k points, SE ≈ 0.15 pp).

**GO** (ship the best deployable layer) if all of:
- It beats M0 by **≥ 0.5 pp** on the stacking evaluation (≈ 3 SE).
- Its local-test accuracy is not below M0's by more than 1 pp (no visible harm; the test set
  can't confirm a gain this small).
- The ONNX file passes §5's agreement, contract and timing checks, using only ops the
  evaluation runtime supports.

**Submit** (CLAUDE.md rule 7) only if GO **and** the final model's local test accuracy beats
the best Track 2 submission so far (CLAUDE.md's table). Otherwise set `submit = False` and
record the result. The 0.5 pp gain needed for GO is below the test noise, so a GO model can
fail this check by chance; report that case instead of submitting.

Prefer the simplest layer within 0.2 pp of the best (M1 < M2 < M3 < M4).

**NO-GO** otherwise. Also NO-GO for the tree approach if M5 (the lookup upper bound) beats
M0 by < 0.5 pp: then regional information doesn't help even in the best case.

## 7. Deliverables

1. Notebook `regional_stacking.ipynb` (experiment), with the base and prior checkpoints
   (prefix `stack_`; split name, `L`, radii and heads in the `settings` string), and helper
   code in `regional_stacking.py`.
2. Presence-head AP per class (§3.2).
3. Results table: M0–M6 accuracy on stack-B (fold mean ± SE) and per-class recall changes
   vs M0 for the best deployable layer and for M5.
4. For the best tree: feature importances and the top 3 levels of the tree printed, so the
   learned "regional rules" can be read and sanity-checked (e.g. "no mangroves where
   presence < 0.05").
5. If GO: `starter_regional_stacking.ipynb` run top to bottom, with the agreement check,
   the 5.5M-point timing, the local-test accuracy, the runtime route used, and the server
   score if submitted (add a row to CLAUDE.md's submissions table).
6. A decision paragraph (GO / NO-GO, which criterion decided it).

## 8. Not in this task

- Changing the base model's training (class weights, focal loss, and so on).
- Deploying any lookup features (set X), whatever their gain.
