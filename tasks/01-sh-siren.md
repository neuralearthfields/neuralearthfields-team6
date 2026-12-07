# Task 01: Spherical harmonics + SIREN, slightly longer training

**Status:** ready to implement
**Track:** 2 (Overparameterized Interpolator). Track 1 scores are reported but not optimized.
**Goal:** Replace the `Wrap + ReLU MLP` baseline with a *Siren(SH(lon, lat))* location
encoder (Rußwurm et al., ICLR 2024), train ~6× more samples than the baseline, and
check that it beats both the baseline and the nearest-neighbour references.

## 1. Why

| Model (local 2,655-point test set) | Test accuracy |
|---|--:|
| Wrap + MLP baseline (5k steps × 4,096) | 0.640 (train acc ≈ 0.64 too, E = 1,983,927) |
| 1-nearest neighbour | 0.690 |
| Distance-weighted 15-NN (weights `1/(d_km + 0.5)`) | **0.747** |

The baseline **underfits**: train and test accuracy are equal. Its four
low-frequency `cos/sin` inputs plus ReLU layers can only produce very smooth maps
(spectral bias). Spherical harmonics give a basis that is smooth on the sphere,
with no seam at ±180° and no pole artifacts. SIREN's sine activations add the
higher frequencies that the SH degree cannot reach.

Useful facts about the data (verified):
- Training points lie on an **equal-area ring grid**: 4,102 latitude rings ~0.034°
  (~3.8 km) apart, each with `N` points evenly spaced at `360/N` degrees. Ocean is removed.
- Test points are **off-grid** random land points, median 1.97 km from the nearest training point.
- Class frequencies: tree 32.3%, grassland 23.6%, bare 16.4%, cropland 9.1%,
  shrub 7.4%, water 4.6%, moss 2.4%, snow 1.8%, wetland 1.6%, built-up 0.7%,
  mangroves 0.1%.

## 2. What to take from `marccoru/locationencoder`, and what not

Reviewed at commit `685892ee1f99` (2024-07-23).

**The repo has no LICENSE file. Do not copy its code verbatim.** Reimplement it
from the maths below (written and verified for this task) and cite the paper:
arXiv:2310.06743.

| Repo component | Use? | Reason |
|---|---|---|
| `pe/spherical_harmonics.py` + `spherical_harmonics_ylm.py` ("analytic", default) | **No** | 40k-line generated file with huge literal coefficients (e.g. `2.78e185 · 3.9e-182`). **Returns NaN in float32** at high degree (checked on `Y_100,96`). The notebook trains in float32 and exports float32 ONNX. |
| `pe/spherical_harmonics_closed_form.py` | Idea only | Unnormalized Legendre recurrence; `P_mm` grows like `(2m-1)!!` and overflows float32 at moderate `m`. Also loops per (l, m), which is slow. |
| `pe/discretized_spherical_harmonics.py` | No | Interpolates from a 1° lookup grid. Too coarse for a ~4 km grid. |
| `nn/siren.py` → `Siren`, `SirenNet` | **Yes (reimplement)** | Sine activation, `w0_initial = 30` on the first layer, `w0 = 1` on hidden layers, SIREN init (`U(±1/d_in)` for the first layer, `U(±sqrt(6/d_in)/w0)` after), linear output layer. Skip `Modulator`/`SirenWrapper` and the `einops` dependency. |
| `utils/losses.py` | No | `AN_loss` is plain cross-entropy. The presence-only losses are for species data. |
| `hparams.yaml` SH-SIREN settings (`L = 10–25`, `hidden = 64–128`, `lr ≈ 1.4e-4–5.8e-4`) | Starting point only | Tuned for small toy datasets (5k–10k samples). We have 5.5M points and fine structure, so we need larger `L` and a wider network. |

Convention note: the repo uses colatitude `theta = deg2rad(lat + 90)`, which
mirrors the globe. The code below uses standard `sin(lat) = cos(colatitude)`.
The features span the same space either way.

## 3. Implementation

**Do not edit `starter.ipynb`.** Make a new copy of it named with the model as a
suffix, and do all of this task's work and the training run in that copy:

```sh
cp starter.ipynb starter_sh_siren.ipynb
```

This keeps the baseline reproducible and gives each model its own notebook
(later tasks follow the same pattern: `starter_<model>.ipynb`). Make sure the
working tree is clean (commit any pending changes) before the run, so it can be
tied to a commit.

In `starter_sh_siren.ipynb`, change: `Config` (cell 3), data loading (cell 5),
model (cell 7), training (cell 9). Export, scoring and submission cells stay as
they are. Then run the whole notebook top to bottom in that copy, so its saved
outputs (curves, map, scores table) are the record of this run.

### 3.1 Spherical harmonics encoder (stable, vectorized over `m`, ONNX-friendly)

This uses the fully normalized associated Legendre recurrence, so all values stay
O(1). It's verified in float64 to be orthonormal on the sphere to ~1e-6 for
L = 10, 40 and 64. Float32 vs float64 max error: 1.3e-5 at L = 40, 3.7e-5 at
L = 64. No NaN/inf. The Python loop over `l` unrolls into a fixed graph at export.

```python
class SphericalHarmonics(nn.Module):
    """Real orthonormal spherical harmonics Y_lm (l < L) of [lon, lat] degrees -> L*L features."""

    def __init__(self, L):
        super().__init__()
        self.L = L
        m = torch.arange(L, dtype=torch.float64)
        diag = torch.ones(L, dtype=torch.float64)
        diag[1:] = torch.sqrt((2 * m[1:] + 1) / (2 * m[1:]))
        self.register_buffer("diag", (torch.cumprod(diag, 0) / math.sqrt(4 * math.pi)).float())
        self.register_buffer("m", m.float())
        a = torch.zeros(L, L, dtype=torch.float64)
        b = torch.zeros(L, L, dtype=torch.float64)
        for l in range(2, L):
            for mm in range(l - 1):
                a[l, mm] = math.sqrt((4 * l * l - 1) / (l * l - mm * mm))
                b[l, mm] = math.sqrt(((l - 1) ** 2 - mm * mm) / (4 * (l - 1) ** 2 - 1))
        self.register_buffer("a", a.float())
        self.register_buffer("b", b.float())

    def extra_repr(self):  # makes L part of repr(model) -> checkpoint hash
        return f"L={self.L}"

    def forward(self, coords):
        rad = coords * (torch.pi / 180)
        lon, lat = rad[:, :1], rad[:, 1:]
        x, s = lat.sin(), lat.cos()             # cos(colatitude), sin(colatitude)
        mphi = lon * self.m                     # [B, L]
        cos_m, sin_m = mphi.cos(), mphi.sin()
        pmm = self.diag * s**self.m             # normalized P_mm for every m, [B, L]
        prev2, prev1 = None, pmm[:, :1]
        feats = [pmm[:, :1]]                    # Y_00
        for l in range(1, self.L):
            parts = []
            if l >= 2:                          # m = 0..l-2: three-term recurrence in l
                parts.append(self.a[l, : l - 1]
                             * (x * prev1[:, : l - 1] - self.b[l, : l - 1] * prev2[:, : l - 1]))
            parts.append(math.sqrt(2 * l + 1) * x * pmm[:, l - 1 : l])   # m = l-1
            parts.append(pmm[:, l : l + 1])                               # m = l
            cur = torch.cat(parts, 1)           # P_lm, m = 0..l
            feats += [cur[:, :1],
                      math.sqrt(2) * cur[:, 1:] * cos_m[:, 1 : l + 1],
                      math.sqrt(2) * cur[:, 1:] * sin_m[:, 1 : l + 1]]
            prev2, prev1 = prev1, cur
        return torch.cat(feats, 1)              # [B, L*L]
```

Add a unit check in the notebook: compare against a float64 run of the same
module on ~1,000 random points (max abs diff < 1e-4, all finite).

### 3.2 SIREN head

```python
class Siren(nn.Module):
    def __init__(self, d_in, d_out, w0=1.0, first=False, activation=True):
        super().__init__()
        self.w0, self.activation = w0, activation
        self.linear = nn.Linear(d_in, d_out)
        bound = 1 / d_in if first else math.sqrt(6 / d_in) / w0
        nn.init.uniform_(self.linear.weight, -bound, bound)
        nn.init.uniform_(self.linear.bias, -bound, bound)

    def extra_repr(self):
        return f"w0={self.w0}"

    def forward(self, x):
        x = self.linear(x)
        return torch.sin(self.w0 * x) if self.activation else x


def sh_siren(L, hidden, layers, num_classes, w0_initial=30.0, w0=1.0):
    dims = [L * L] + [hidden] * layers
    blocks = [Siren(dims[i], dims[i + 1], w0_initial if i == 0 else w0, first=i == 0)
              for i in range(layers)]
    return nn.Sequential(SphericalHarmonics(L), *blocks,
                         Siren(hidden, num_classes, activation=False))
```

### 3.3 Config for the run

| Setting | Baseline | **This run** | Notes |
|---|---|---|---|
| Encoder | Wrap (4 feats) | SH, `L = 40` (1,600 feats) | `L = 40` resolves features down to roughly 40,000 km / 40 ≈ 1,000 km; SIREN supplies the finer detail. |
| Network | ReLU MLP 992-496-992 | SIREN, `hidden = 512`, `layers = 3` | ≈ 1.35M params, close to the baseline's 1.0M, so the comparison is fair. |
| `w0_initial / w0` | – | 30 / 1 | Repo defaults. |
| Optimizer | Adam 1e-3 | **AdamW**, `lr = 5e-4`, `weight_decay = 1e-4` (not on biases or SH buffers) | SIRENs are LR-sensitive. If the loss diverges or plateaus at about 1.5, drop `lr` to 2e-4. |
| Schedule | constant | 500-step linear warmup, then cosine to `lr/50` | |
| Batch size | 4,096 | **8,192** | |
| Steps | 5,000 (≈ 3.7 epochs) | **15,000 (≈ 22 epochs, 6× samples)** | "A bit longer, not too long". Note wall-clock time; target < 45 min on one GPU. |
| Eval every | 250 | 1,000 | |
| Precision | fp32 | fp32 (bf16 autocast optional; SH and `sin` stay in fp32) | |
| Seed | 0 | 0 | |

**Checkpoint hash (AGENTS.md invariant 6):** add the new settings (`L`, `hidden`,
`layers`, `w0_initial`, `weight_decay`, `label_smoothing`, schedule) to the
`settings` string, and keep the `extra_repr`s above. Otherwise an old checkpoint
could be loaded silently. Use a filename prefix `sh_siren_` instead of `wrap_mlp_`.

### 3.4 Loss: cross-entropy with label smoothing 0.1

```python
loss = F.cross_entropy(logits, target, label_smoothing=0.1)
```

Why this loss:
- The metric is plain (micro) accuracy, i.e. the argmax. Cross-entropy is the
  right proper scoring rule for that. **Don't use class weights or focal loss.**
  They raise rare-class recall (mangroves 0.1%, built-up 0.7%) at the expense of
  overall accuracy.
- The labels are **noisy relative to the resolution we can achieve**: a single
  10 m WorldCover pixel sampled every ~4 km. Neighbouring points often disagree,
  and the best achievable test accuracy is probably around 75–80%. Label smoothing
  keeps the network from spending capacity on fitting isolated noisy points with
  extreme logits. That matters for interpolation, and SIRENs tend to overfit such
  points.
- Validation `val_loss` should still be logged as *unsmoothed* CE, so the numbers
  stay comparable.

Planned follow-ups (**not** in this run, to keep it a clean A/B test): coordinate
jitter of ±½ grid spacing, and soft-target distillation from the 15-NN votes
(`KL(student ‖ kNN_soft)` mixed 50/50 with CE).

### 3.5 Faster data loading (needed at this batch size)

`DataLoader(train_data, batch_size=8192, shuffle=True)` indexes and collates item
by item, which is slow. Keep `train_data.coords` and `train_data.targets` on the
GPU instead, and sample one random permutation per epoch on the GPU, either with
a tiny `IterableDataset` that yields slices, or a manual training loop inside the
`LightningModule`. The checkpoint must still be a plain `state_dict` of `model`.

## 4. Evaluation and deliverables

1. Training curves (loss and accuracy, train/val) saved as in the starter.
2. Prediction map (cell 11) next to the ground truth. Check by eye for grid,
   striping or ringing artifacts; ringing near the poles is a known SH failure mode.
3. Local scores table with **all** rows:

   | Model | Test acc | Train acc | P | E |
   |---|--:|--:|--:|--:|
   | Wrap + MLP baseline | 0.640 | … | 1,001,435 | 1,983,927 |
   | 1-NN | 0.690 | 1.000 | – | – |
   | 15-NN weighted | 0.747 | – | – | – |
   | **SH(40) + SIREN** | ? | ? | ? | ? |

4. ONNX check: export as in cell 13, run with `onnxruntime` (add it to `pyproject.toml`
   dev dependencies if it isn't installed), and confirm argmax agreement with
   PyTorch on 100k training points is ≥ 99.99%. Also check that the input/output
   names match the contract (`coords` → `logits`, `[batch, 11]`).
5. Record the wall-clock training time and peak GPU memory.
6. Submit as `sh40-siren512x3-ls0.1-15k` only if local test accuracy is above
   0.640. Log the git commit hash in the `description` in `starter_sh_siren.ipynb`.

### Success criteria
- **Minimum:** test accuracy > 0.690 (beats 1-NN). Train accuracy should now be
  clearly above test accuracy, which shows the underfitting is fixed.
- **Good:** ≥ 0.72.
- **Stretch:** ≥ 0.747 (matches weighted 15-NN).

The test set has only 2,655 points (±0.9 pp standard error), so treat
differences under ~2 pp as noise.

## 5. Ablations, if time allows (one change at a time, same seed)

1. `L ∈ {20, 40, 64}`: resolution vs speed.
2. `w0_initial ∈ {10, 30, 60}`: higher values add finer detail but can produce noisy maps.
3. `hidden = 1024`: Track 2 has no size penalty.
4. `label_smoothing ∈ {0, 0.1, 0.2}`.
