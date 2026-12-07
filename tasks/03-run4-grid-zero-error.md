# Run 4 (task 03): Grid + SH + MLP pushed toward zero training errors

**Status:** ready to implement
**Track:** 1 (Most Efficient Overfitter, lowest `S = P + E²`). Track 2 accuracy is reported but not optimized.
**Notebook:** `run4_grid_zero_error.ipynb`, built from `multigrid.ipynb` (run 3).

## Changes from the baseline

Run 3 (`tasks/02-multigrid-sh-mlp.md`, `multigrid.ipynb`) is the baseline for this run. Changed values are in **bold**.

| Setting | Starter (run 1) | Run 3 | **Run 4** |
|---|---|---|---|
| Goal | – | Track 2 | **Track 1: E → 0, P unchanged** |
| Encoder | Wrap (4 feats) | Grid 12 × 2, 2° → 0.03°, `log2_table = 22` + SH(16) | same |
| Network | ReLU MLP 992-496-992 | ReLU MLP 256 × 2 | same |
| Label smoothing | 0 | 0.1 | **0** (smoothing works against exact memorisation) |
| Steps | 5,000 | 15,000 | **20,000** (≈ 25 min; 10-hour budget for all runs) |
| Hard-example replay | – | – | **from step 14,000: every 1,000 steps, find all misclassified training points; half of each batch is drawn from them** |
| Classes | 11 | 11 | 11 (**none excluded**, see §2) |
| Optimizer, LR, schedule, batch size, seed | Adam 1e-3, constant, 4,096, 0 | Adam 1e-2 / 1e-3, warmup + cosine, 8,192, 0 | same as run 3 (cosine over 20,000 steps) |
| Auto-submit | yes | if test acc > 0.736 | **no** (report S; submit by hand) |
| Checkpoint prefix | `wrap_mlp_` | `multigrid_` | **`run4_`** |

## 1. Run 3 result (starting point)

| Model | Train acc | E | P (stored values) | Local S | ONNX | Test acc |
|---|--:|--:|--:|--:|--:|--:|
| SH(40) + SIREN (Task 01, run 2) | 0.7343 | 1,462,743 | 1,352,313 | 2.14×10¹² | 6.0 MB | 0.7360 |
| Grid + SH(16) + MLP (run 3) | 0.9997 | 1,540 | 46,406,957 | 4.88×10⁷ | 186.3 MB | 0.6768 |
| Full lookup (reference) | 1.0000 | 0 | 5,504,940 | 5.50×10⁶ | – | – |

Run 3's training accuracy curve was still rising at step 15,000. Its training loss was label-smoothed, so it can't go below ~0.5.

## 2. Small classes: decision

| Class | Train points | Share | Run 3 errors | Error rate |
|---|--:|--:|--:|--:|
| Tree cover | 1,778,138 | 32.30% | 118 | 0.007% |
| Grassland | 1,296,343 | 23.55% | 64 | 0.005% |
| Bare / sparse | 901,442 | 16.38% | 116 | 0.013% |
| Cropland | 502,143 | 9.12% | 204 | 0.041% |
| Shrubland | 408,173 | 7.41% | 184 | 0.045% |
| Water | 255,604 | 4.64% | 319 | 0.125% |
| Moss / lichen | 130,118 | 2.36% | 15 | 0.012% |
| Snow / ice | 98,748 | 1.79% | 75 | 0.076% |
| Herbaceous wetland | 87,752 | 1.59% | 138 | 0.157% |
| Built-up | 39,991 | 0.73% | 276 | 0.690% |
| Mangroves | 6,488 | 0.12% | 32 | 0.493% |

**Decision: no class is excluded.** E counts every training point, so excluding a class adds all its points
to E. Excluding only mangroves gives E ≥ 6,488 and E² ≥ 4.2×10⁷, about 17× run 3's whole error term
(1,540² = 2.4×10⁶). Excluding built-up gives E² ≥ 1.6×10⁹.

The small classes are still the problem: built-up and mangroves fail 50 to 100 times as often as the
large classes, because they are thin, isolated pixels that the hashed fine levels share with
neighbours. Hard-example replay (§3.2) targets exactly these points without changing the loss for
everything else.

Revisit only for Track 2: mangroves have 2 of 2,655 local test points and built-up 23, with test
accuracy 0.50 and 0.04. Dropping them there would cost at most ~1 pp, so it isn't worth it either.

## 3. Implementation

Copy `multigrid.ipynb`. Change only `Config`, the data loader and the training cell. Model, unit
checks, export and scoring stay as they are.

### 3.1 Config

`label_smoothing = 0.0`, `train_steps = 20_000`, `hard_start = 14_000`, `hard_refresh = 1_000`,
`hard_fraction = 0.5`. Add all three `hard_*` settings to the checkpoint hash. File prefix `run4_`,
logger name `run4`.

### 3.2 Hard-example replay

- `GPUBatches` gets a `hard` index tensor (empty at the start). While it is empty, batches are the
  usual shuffled slices. Otherwise each batch is `(1 - hard_fraction) · B` points from the shuffled
  order plus `hard_fraction · B` points drawn uniformly with replacement from `hard`.
- A Lightning callback runs at `on_train_batch_start` when `step >= hard_start` and
  `(step - hard_start) % hard_refresh == 0`. It predicts all 5.5M training points in eval mode
  (chunks of 2¹⁸, `inference_mode`), stores the misclassified indices in the loader's `hard`, puts
  the model back in train mode and logs `train_errors` (= E so far).
- Fewer than 1 % of points are hard (~1,500 of 5.5M), so each one is drawn about 2.7 times per batch:
  `hard` points are seen ~2,700× more often than in run 3. That is intended.

### 3.3 No auto-submission

The submission cells stay, but `submit = False`. Print the local S with P counted as stored values
and the ONNX size in MB. Task 01's server score suggests that the leaderboard counts P as megabytes:
`2,139,576,127,447 − 1,462,729² = 6 ≈ 5.989 MB`. Until that is confirmed, report both.

## 4. Deliverables

1. Unit checks from run 3 still pass.
2. Curves: train loss/acc, val acc, and `train_errors` per refresh.
3. Table: E, P, local S, ONNX MB, server-style S (`MB + E²`), train acc, test acc, with run 3 as a row.
4. E per class, next to the §2 table.
5. Wall-clock time, step time, peak GPU memory.

### Success criteria
- **Minimum:** E < 1,540 (beats run 3).
- **Good:** E < 300 (E² < 10⁵, small next to P under either P definition).
- **Stretch:** E = 0.

## 5. Next, depending on the result

- If P is stored values: a 46M-value model can't beat the 5.5M full lookup. Next, shrink P
  (`log2_table` 20–21, fewer or finer-only levels, 1 feature per level) or use the ring-lookup model:
  the points lie on 4,102 rings, and there are 1,962,967 runs of one class along the rings.
- If P is MB: grow `log2_table` to 23 if a few hundred errors remain.
