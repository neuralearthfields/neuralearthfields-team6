# Task 03: SIREN / grid under 2 MB, trained for a long time, to minimise S = P + E²

**Status:** ready to implement
**Track:** 1 (efficiency score `S = P + E²` on the training points). Test accuracy is
reported but not optimized.
**Goal:** Find the model type that memorises the training labels best within a 2 MB ONNX
file, then train it for as long as possible, deliberately overfitting, to minimise `S`.
There is no generalisation goal: only mistakes on the training points count.

**Hard constraints**
1. **The exported ONNX file must be < 2,000,000 bytes.** With fp32 weights (4 bytes each)
   plus a few KB of graph overhead, that allows ≈ 495k stored values at most. A run over the
   limit is invalid, whatever its S. (The Wrap + MLP baseline, ≈ 4 MB, would not fit.)
2. **No lookup tables.** The model must compute its prediction from the coordinates with
   learned weights. Not allowed: storing labels, exception or correction lists, a
   coordinate → class table, or nearest-neighbour search over stored training points.
   - The hash-grid encoder (families B and H below) stores *learned features* that a network
     decodes, as in Instant-NGP, not labels. **Confirm with the organisers / AGENTS.md that
     this is acceptable before submitting a B or H model.** Family A (SIREN) is the safe
     fallback.

**Depends on:** Task 01 §3.2 (`Siren`) and §3.5 (GPU-resident batching), Task 02 §3.1
(`MultiResGrid`). If those aren't implemented yet, implement those pieces first, exactly as
specified there.

## 1. Read first: what S rewards

`S = P + E²`, where `P` is the number of stored values in the ONNX file (the starter's
`stored_values`) and `E` is the number of misclassified **training** points
(`len(train_data)` ≈ 5.51M).

| Reference | P | E | S |
|---|--:|--:|--:|
| Majority class | 1 | ≈ 3.73M | ≈ 1.4 × 10¹³ |
| Wrap + MLP baseline | 1,001,435 | 1,983,927 | ≈ 3.94 × 10¹² |

Consequences, which must shape every decision in this task:

1. **E dominates completely.** Under the 2 MB cap, P ≤ ~5 × 10⁵, while E² for any
   realistic model is ≥ 10¹⁰. P becomes relevant only at E ≈ √P ≈ 700 mistakes, which a
   network of this size won't reach on these noisy labels. So **minimising S here means
   minimising E**.
2. **Use the full size budget.** A smaller model saves at most ~5 × 10⁵ in S, which is less
   than **one** fewer mistake at E ≈ 500k. Every model in this task sits just under 2 MB.
3. Small gains in train accuracy are large gains in S: going from 0.80 to 0.90 train accuracy
   cuts S by 4×.
4. **No plain ensembles of the same model type.** Under a fixed byte budget, K copies of a
   1/K-size model mostly learn the same things. Averaging helps generalisation, but here we
   *want* to fit the noise. Combining *different* model types (family H) is different and is
   tested.

The hypothesis under test: the baseline underfits (train acc ≈ test acc ≈ 0.64), so a model
with a better-suited encoding, trained far longer, reaches far lower E within 2 MB.

## 2. What changes compared with Tasks 01/02

Overfitting is the goal, so remove everything that fights it:

| Setting | Tasks 01/02 | **This task** |
|---|---|---|
| Label smoothing | 0.1 | **0** (plain CE) |
| Weight decay | 1e-4 / 1e-6 | **0** |
| Coordinate jitter, kNN distillation | planned | **never** |
| Training data | `train_data` | exactly the points score 1 counts (`train_data`). The validation split is logged for interest only and never used for decisions. |
| Model selection | best val | **best S on the training points** (keep the best-S checkpoint, not the last one) |
| Steps | 15k | screening 20k, then one long run (§3.5) |

**`stored_values` counts every number in the ONNX file**: weights, biases, registered
buffers and constants inside nodes (including scalar constants such as `π/180`, 1 each).
- Avoid encoders with large constant tables. Task 01's `SphericalHarmonics` stores `2L² + 2L`
  buffer values *and* forces a first layer of `L² × hidden` weights, so it isn't used here.
- Always measure P on the exported ONNX file, and the file size in bytes with
  `os.path.getsize`. Report both next to `sum(p.numel())`.
- P counts elements, not bytes, so precision doesn't change S directly, but the 2 MB limit is
  in bytes. Train and export in fp32; fp16 storage is an optional experiment (§3.6 item 3).

## 3. Implementation

Create a **new notebook `tiny_longrun.ipynb`** from `starter.ipynb` (plus the Task 01/02
pieces). Commit uncommitted changes first. Cells to change: `Config`, model, training,
evaluation. Keep the export cell and the score 1 cell; the score 1 cell must be re-run on
every exported model.

### 3.1 Family A: SIREN on the unit vector

No seam at ±180°, no pole singularity, and no stored constants beyond a few scalars, so
nearly all of P is weights.

```python
class UnitXYZ(nn.Module):
    """[lon, lat] degrees -> unit vector on the sphere. No stored tensors."""

    def forward(self, coords):
        rad = coords * (math.pi / 180)
        lon, lat = rad[:, :1], rad[:, 1:]
        c = lat.cos()
        return torch.cat([c * lon.cos(), c * lon.sin(), lat.sin()], 1)


def tiny_siren(hidden, layers, num_classes, w0_initial=100.0, w0=1.0, class_freq=None):
    dims = [3] + [hidden] * layers
    blocks = [Siren(dims[i], dims[i + 1], w0_initial if i == 0 else w0, first=i == 0)
              for i in range(layers)]
    head = Siren(hidden, num_classes, activation=False)
    if class_freq is not None:                       # start at the class prior
        with torch.no_grad():
            head.linear.bias.copy_(torch.log(class_freq))
    return nn.Sequential(UnitXYZ(), *blocks, head)
```

`Siren` is Task 01 §3.2 unchanged (its `extra_repr` keeps `w0` in the checkpoint hash).

**`w0_initial` matters much more than in Task 01.** The labels vary on a ~3.8 km scale,
i.e. ~1/1,700 of the Earth radius, while the input is in [−1, 1]. `w0_initial = 30` (the
paper default) biases the network toward continent-scale maps. Pick it with the sweep in
§3.4 step 1.

### 3.2 Family B: hash grid + small MLP

Task 02's `MultiResGrid` with a small hash table: grid parameters store local detail
directly.

```python
class TinyGridMLP(nn.Module):
    def __init__(self, num_classes, hidden=64, **grid_kwargs):
        super().__init__()
        self.grid = MultiResGrid(**grid_kwargs)
        self.mlp = nn.Sequential(nn.Linear(self.grid.levels * self.grid.features, hidden), nn.ReLU(),
                                 nn.Linear(hidden, num_classes))

    def forward(self, coords):
        return self.mlp(self.grid(coords))
```

Grid settings: `levels = 16`, `coarsest_deg = 2.0`, `finest_deg = 0.03`. With a small table
every level is hashed, so the grid holds `16 × F × 2^log2_table` values. `MultiResGrid`
stores no buffers; its level specs become a few scalar constants in the graph.

### 3.3 Family H: SIREN + grid, logits summed (one model)

The SIREN covers smooth, large-scale structure; the grid corrects local detail the SIREN
can't represent. Trained **jointly** as one network: it is a single model with two branches,
not an ensemble or a lookup.

```python
class HybridSirenGrid(nn.Module):
    def __init__(self, num_classes, siren_hidden=256, siren_layers=4, w0_initial=100.0,
                 class_freq=None, grid_hidden=64, **grid_kwargs):
        super().__init__()
        self.siren = tiny_siren(siren_hidden, siren_layers, num_classes, w0_initial, class_freq=class_freq)
        self.grid = TinyGridMLP(num_classes, hidden=grid_hidden, **grid_kwargs)
        with torch.no_grad():                        # start as the pure SIREN; grid learns a correction
            self.grid.mlp[-1].weight.zero_()
            self.grid.mlp[-1].bias.zero_()

    def forward(self, coords):
        return self.siren(coords) + self.grid(coords)
```

### 3.4 Runs (in this order)

**Step 1, `w0_initial` sweep (family A, short runs):** `hidden = 128`, `layers = 4`,
`w0_initial ∈ {30, 100, 300, 1000}`, 20k steps each. Pick the value with the lowest train E.
If the best is at an end of the range, extend the range by one step in that direction and
rerun. Use the chosen value in A and H.

**Step 2, screening at full size (20k steps each, same config as §3.5 except length):**

| Run | Model | Trainable params | ≈ fp32 file size |
|---|---|--:|--:|
| A | SIREN 336 × 5 | 457,979 | 1.83 MB |
| B | Grid `F = 3`, `log2_table = 13` + MLP 64 | 397,067 | 1.59 MB |
| H | SIREN 256 × 4 + grid `F = 2`, `log2_table = 13` + MLP 64 | 466,198 | 1.87 MB |

Counts: SIREN `4h + (layers−1)(h² + h) + 11h + 11`; grid `16·F·T + (16F·64 + 64) + (64·11 + 11)`.
Print exact numbers, P from the ONNX file, and the actual file size in bytes. If a file comes
out ≥ 2,000,000 bytes, shrink `hidden` or `T` slightly and rerun.

**Pick the winner by trajectory, not only by the final number.** Grids usually drop fast
early and flatten; SIRENs start slower and keep improving. For each run, log E at 10k and
20k steps and report the drop between them. Choose the run with the lowest projected E,
i.e. the lowest E at 20k unless another run is within ~5% and still falling clearly faster.
If two are that close, give both the long run.

**Step 3, long run:** the winner (or the top two) with the config in §3.5.

### 3.5 Training config

| Setting | Value | Notes |
|---|---|---|
| Loss | plain cross-entropy | No smoothing, no class weights. |
| Optimizer | Adam, `betas = (0.9, 0.99)`, no weight decay | SIREN/MLP `lr = 1e-3` (drop to 3e-4 if loss spikes or diverges); grid table `lr = 1e-2`. |
| Schedule | 1,000-step linear warmup, then cosine to `lr / 100` over the planned run length | Long cosine tails matter for the last few % of train accuracy. |
| Batch size | 32,768 | GPU-resident data (Task 01 §3.5). |
| Long-run length | 500,000 steps (≈ 3,000 epochs, 16B samples). Hard wall-clock cap 10 h. | If best S is still improving > 1% per 50k steps at the end, continue with a fresh cosine cycle (§3.6 item 1). |
| Eval | every 5,000 steps: E on **all** training points (batched inference), plus S | Keep the best-S checkpoint. Log E, S, train CE, LR and steps/s. |
| Precision | fp32, no autocast | Argmax ties near decision boundaries change E. |
| Seed | 0 | |

If 500k steps don't fit in 10 h at the measured steps/s, set the planned length to what
fits, so the cosine schedule completes.

**Checkpoint hash (AGENTS.md invariant 6):** add family, sizes, `w0_initial`, `w0`,
`features`, `log2_table`, learning rates, betas, batch size, planned steps, schedule and
`label_smoothing = 0` to the `settings` string. Filename prefix `tiny_<run id>_`
(e.g. `tiny_H_`).

### 3.6 Polishing the winner (one change at a time, from its best checkpoint)

1. **Continue training** with a fresh cosine cycle at `lr / 10`, 100k steps. Check whether
   it has truly saturated.
2. **Error-focused fine-tune:** 50k steps where each batch is half random points and half
   points currently misclassified (recompute the error set every 5k steps). This targets E
   directly; CE spends effort on points that are already correct.
3. **fp16 storage to fit a bigger model under 2 MB** (check first that the rules allow
   non-fp32 initializers). Retrain the winning family at ~2× the parameters, then export
   with hidden/output weights and grid tables stored as fp16, each followed by a `Cast` to
   fp32 in the graph. `Cast` adds no stored values, and input/output stay fp32, so the
   contract is unchanged. **Keep the SIREN first layer in fp32** (only 4h values): with
   large `w0_initial`, fp16 rounding there shifts the sine phases noticeably. Measure E on
   the fp16 ONNX file itself.
4. **Stagewise H (only if H won):** train the SIREN alone to convergence, freeze it, then
   train only the grid branch on the summed logits. Compare with joint H at the same total
   steps.

## 4. Evaluation and deliverables

1. Per run: curves of train CE, E and S vs steps (log-scale S), saved like the starter's
   curves.
2. Screening table (step 2) with E at 10k and 20k steps and the reason for the pick.
3. Results table:

   | Run | P (ONNX) | Trainable params | File size (bytes) | E | Train acc | S = P + E² | Test acc | Steps | Wall-clock |
   |---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
   | Wrap + MLP baseline | 1,001,435 | 1,001,435 | ≈ 4.0M (over limit) | 1,983,927 | ≈ 0.640 | ≈ 3.94 × 10¹² | 0.640 | 5k | … |
   | A / B / H (screen) | | | | | | | | 20k | |
   | Winner (long) | | | | | | | | | |
   | Winner (polished) | | | | | | | | | |

4. **ONNX parity for E:** compute E from `onnxruntime` outputs on **all** training points,
   not only from PyTorch. If ONNX E differs from PyTorch E, report both and use the ONNX value
   in S, because the submitted file is what counts. Check the input/output contract
   (`coords` → `logits`, `[batch, 11]`).
5. Peak GPU memory and steps/s per run.
6. A short conclusion (3–5 sentences): which family memorises best per byte, how far long
   training moved E, and whether polishing helped.
7. Submit the best-S model as `tiny-<family>-<size>-w0<w0>-<steps>k`
   (e.g. `tiny-H-s256x4-g2t13-w0300-500k`), only if its S is below the baseline's **and** its
   ONNX file is < 2,000,000 bytes (assert this in the notebook before submitting). For B or
   H, only after the grid has been confirmed as allowed (hard constraint 2). Log the git
   commit hash in the notebook's `description`.

### Success criteria (thresholds approximate, with N ≈ 5.51M)

- **Minimum:** a valid model (< 2 MB, no lookup) with S below the baseline's
  (E < 1.98M, train acc > 0.64).
- **Good:** S ≤ 1 × 10¹² (E ≤ 1M, train acc ≥ 0.82).
- **Stretch:** S ≤ 2.5 × 10¹¹ (E ≤ 500k, train acc ≥ 0.91).

There is no noise caveat here: E is counted on all ~5.5M training points, so differences of
a few thousand mistakes are real.

## 5. Not in this task

- Lookup tables, exception lists, stored labels or kNN of any kind: **not allowed** by the
  rules.
- Any change aimed at test accuracy (Track 2): see Tasks 01 and 02.
