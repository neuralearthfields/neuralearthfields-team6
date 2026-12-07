# Task 02: Multi-resolution feature grid + SH branch + small MLP

**Status:** ready to implement
**Track:** 2 (Overparameterized Interpolator). Track 1 scores are reported but not optimized.
**Goal:** Replace the smooth location encoder with a *learned multi-resolution feature grid*
on (lon, lat) (the Instant-NGP idea, Müller et al., SIGGRAPH 2022, arXiv:2201.05989, adapted
to the sphere in 2D). Add a low-degree spherical-harmonics branch as a coarse prior, then a
small ReLU MLP. Check that it beats the baseline, Task 01 (SH + SIREN) and the
nearest-neighbour references.

**Depends on Task 01** for `SphericalHarmonics` (§3.1), the GPU-resident data loading (§3.5),
the loss (§3.4) and the LR schedule. If Task 01 is not implemented yet, implement those
pieces first, exactly as specified there.

## 1. Why

| Model (local 2,655-point test set) | Test accuracy |
|---|--:|
| Wrap + MLP baseline (5k steps × 4,096) | 0.640 (train acc ≈ 0.64, underfits) |
| 1-nearest neighbour | 0.690 |
| Distance-weighted 15-NN (weights `1/(d_km + 0.5)`) | **0.747** |
| SH(40) + SIREN (Task 01) | fill in once Task 01 has run |

The labels have structure down to the ~3.8 km training-grid spacing. A smooth global network
has to build every local detail out of global basis functions: SH at `L = 40` resolves only
~1,000 km, and a ~1.35M-parameter SIREN cannot hold 4 km detail for 5.5M points. The
nearest-neighbour results show that local information is what scores.

A feature grid stores learned vectors at grid nodes and bilinearly interpolates them, which
makes it a *learned, smooth k-NN*:
- Fine levels (down to ~3 km) carry local detail. Coarse levels (~200 km) share information
  across regions.
- The MLP learns how to combine levels and classes, which a fixed kNN kernel cannot do.
- Interpolation is continuous, so off-grid test points (median 1.97 km from the nearest
  training point) get a blend of their neighbours instead of a nearest-node snap.
- Track 2 has no size penalty, so tens of millions of grid parameters are allowed.

The SH branch (`L = 16`, 256 features) gives a smooth global prior for places where local
data is sparse or ambiguous: high latitudes, small islands and hash collisions.

Data facts (verified, same as Task 01):
- Training points lie on an **equal-area ring grid**: 4,102 latitude rings ~0.034°
  (~3.8 km) apart, each with `N` points evenly spaced at `360/N` degrees. Ocean is removed.
- Test points are **off-grid** random land points.
- Class frequencies: tree 32.3%, grassland 23.6%, bare 16.4%, cropland 9.1%,
  shrub 7.4%, water 4.6%, moss 2.4%, snow 1.8%, wetland 1.6%, built-up 0.7%,
  mangroves 0.1%.

## 2. Design choices (and what not to do)

| Choice | Decision | Reason |
|---|---|---|
| Grid space | 2D equirectangular (lon, lat), wrapping in lon | Simple, ONNX-friendly (floor, remainder, Gather), no seam at ±180°. |
| 3D hash grid on unit xyz | **No** (possible later ablation) | Cleaner at the poles, but 8 corners per level, and hashing 3D coordinates in ONNX is more fragile. |
| Hash function | `(x + y · 2654435761) mod T` in int64 | The usual XOR hash needs `BitwiseXor` (opset 18) and uint32 wrap-around. This version needs neither, and `y · PRIME < 2⁶³` for every `y` here, so it never overflows. |
| `tinycudann` / CUDA hash-grid libraries | **No** | They don't export to ONNX. Pure PyTorch is fast enough at batch 8,192. |
| Smoothing the grid (TV loss etc.) | Not in this run | Keep a clean A/B. Label smoothing already limits fitting of isolated noisy points. |
| Class weights / focal loss | **No** | Same reason as Task 01 §3.4: the metric is micro accuracy. |

Known weakness: in an equirectangular grid the node rows at the exact poles have one node per
longitude, so features at lat = ±90° vary with longitude. Only the South Pole has land.
Inspect the prediction map there (§4, item 2).

## 3. Implementation

Create a **new notebook `multigrid.ipynb`** by copying `sh_siren.ipynb` (or `starter.ipynb`
with the Task 01 pieces added), so earlier runs stay reproducible. Commit any uncommitted
changes first, so the run can be tied to a commit. Cells to change: `Config`, model,
training. Export, scoring and submission cells stay as they are.

### 3.1 Multi-resolution grid encoder

This code was written for this task but **has not been run yet**. The unit checks in §3.4 are
mandatory and must pass before training.

```python
class MultiResGrid(nn.Module):
    """Multi-resolution lon/lat feature grid with bilinear interpolation (Instant-NGP idea, 2D on the sphere).

    Level i is an equirectangular node grid with spacing deg_i (geometric from coarsest_deg to finest_deg),
    wrapping in longitude (no seam at +-180) and with node rows on both poles. Levels with at most
    2**log2_table nodes are stored densely; finer levels are hashed into 2**log2_table rows.
    All levels share one table, so a level lookup is a single Gather in ONNX.
    """

    PRIME = 2654435761  # y * PRIME stays < 2**63 for any y here, so int64 never overflows

    def __init__(self, levels=12, features=2, coarsest_deg=2.0, finest_deg=0.03, log2_table=22):
        super().__init__()
        self.levels, self.features = levels, features
        self.coarsest_deg, self.finest_deg, self.log2_table = coarsest_deg, finest_deg, log2_table
        self.table_size = 2**log2_table
        growth = (coarsest_deg / finest_deg) ** (1 / (levels - 1))
        self.specs, offset = [], 0  # (W, H, hashed, offset) per level
        for i in range(levels):
            deg = coarsest_deg / growth**i
            W = math.ceil(360 / deg)          # nodes per row (wraps: node W == node 0)
            H = math.ceil(180 / deg) + 1      # node rows, first at -90, last at +90
            hashed = W * H > self.table_size
            self.specs.append((W, H, hashed, offset))
            offset += self.table_size if hashed else W * H
        self.table = nn.Parameter(torch.empty(offset, features).uniform_(-1e-4, 1e-4))

    def extra_repr(self):  # part of repr(model) -> checkpoint hash
        return (f"levels={self.levels}, features={self.features}, coarsest_deg={self.coarsest_deg}, "
                f"finest_deg={self.finest_deg}, log2_table={self.log2_table}")

    def forward(self, coords):
        lon, lat = coords[:, 0], coords[:, 1]
        out = []
        for W, H, hashed, offset in self.specs:
            u = (lon + 180) * (W / 360)
            v = (lat + 90) * ((H - 1) / 180)
            x0f = torch.floor(u)
            y0f = torch.floor(v).clamp(0, H - 2)   # lat = +90 lands in the top cell with fy = 1
            fx, fy = (u - x0f)[:, None], (v - y0f)[:, None]
            x0 = torch.remainder(x0f.long(), W)
            x1 = torch.remainder(x0 + 1, W)
            y0 = y0f.long()
            y1 = y0 + 1

            def corner(x, y):
                idx = torch.remainder(x + y * self.PRIME, self.table_size) if hashed else y * W + x
                return self.table[idx + offset]

            out.append(corner(x0, y0) * (1 - fx) * (1 - fy) + corner(x1, y0) * fx * (1 - fy)
                       + corner(x0, y1) * (1 - fx) * fy + corner(x1, y1) * fx * fy)
        return torch.cat(out, 1)  # [B, levels * features]
```

Level layout with the defaults (computed from the code above):

| Level | Spacing | Nodes W × H | Storage |
|--:|--:|--:|---|
| 0 | 2.00° (~220 km) | 180 × 91 | dense |
| 1–6 | 1.37° → 0.20° | 264 × 133 → 1,779 × 891 | dense |
| 7 | 0.138° | 2,606 × 1,304 | dense |
| 8 | 0.094° | 3,818 × 1,910 | hashed, T = 2²² |
| 9 | 0.064° | 5,592 × 2,797 | hashed |
| 10 | 0.044° | 8,192 × 4,097 | hashed |
| 11 | 0.030° (~3.3 km) | 12,000 × 6,001 | hashed |

Table: 23,133,029 rows × 2 features ≈ **46.3M grid parameters** (~185 MB in fp32, ~555 MB
extra for Adam state). That is below the 2 GB protobuf limit, so the ONNX file needs no
external data. The finest levels have many collisions: ~5.5M training points share 4.2M
slots, so the coarser levels and the SH branch must disambiguate. `log2_table = 23` is an
ablation.

Float32 precision: at the finest level `u` is up to 12,000, so `fx` has a resolution of
~1e-3 of a cell (~3 m). That is enough, so no fp64 is needed.

### 3.2 Full model

```python
class GridSHMLP(nn.Module):
    """[MultiResGrid(lon, lat), SH_L(lon, lat)] -> ReLU MLP -> class logits."""

    def __init__(self, num_classes, sh_L=16, hidden=256, layers=2, **grid_kwargs):
        super().__init__()
        self.grid = MultiResGrid(**grid_kwargs)
        self.sh = SphericalHarmonics(sh_L)          # from Task 01 §3.1
        dims = [self.grid.levels * self.grid.features + sh_L * sh_L] + [hidden] * layers
        blocks = []
        for i in range(layers):
            blocks += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
        self.mlp = nn.Sequential(*blocks, nn.Linear(hidden, num_classes))

    def forward(self, coords):
        return self.mlp(torch.cat([self.grid(coords), self.sh(coords)], 1))
```

MLP: 280 → 256 → 256 → 11, about 140k parameters. Total ≈ 46.4M (print the exact number).

### 3.3 Config for the run

| Setting | Baseline | Task 01 | **This run** | Notes |
|---|---|---|---|---|
| Encoder | Wrap (4 feats) | SH `L = 40` | Grid 12 levels × 2 feats, 2° → 0.03°, `log2_table = 22` + SH `L = 16` | 24 + 256 = 280 features |
| Network | ReLU MLP 992-496-992 | SIREN 512 × 3 | ReLU MLP 256 × 2 | Capacity sits in the grid; the MLP only decodes. |
| Optimizer | Adam 1e-3 | AdamW 5e-4 | **Adam**, `betas = (0.9, 0.99)`, `eps = 1e-15`, two param groups: grid table `lr = 1e-2`, no weight decay; MLP `lr = 1e-3`, `weight_decay = 1e-6` on MLP weights only | Instant-NGP settings. Weight decay on the table would shrink rarely visited cells toward 0. |
| Schedule | constant | warmup + cosine | 500-step linear warmup, then cosine to `lr/50` (both groups) | Same as Task 01. |
| Batch size | 4,096 | 8,192 | 8,192 | |
| Steps | 5,000 | 15,000 | 15,000 (≈ 22 epochs) | Same sample budget as Task 01, for a clean comparison. |
| Loss | CE | CE + LS 0.1 | CE + label smoothing 0.1; log `val_loss` as *unsmoothed* CE | Task 01 §3.4 |
| Eval every | 250 | 1,000 | 1,000 | |
| Precision | fp32 | fp32 | fp32 | No autocast: the interpolation weights need fp32. |
| Seed | 0 | 0 | 0 | |

Adam updates the whole 46M-row table every step, even though only the looked-up rows have a
nonzero gradient. On a GPU that is a few ms per step and fine. If step time is above ~50 ms,
measure before optimizing. `torch.optim.SparseAdam` with `nn.Embedding(sparse=True)` is the
fallback, but it changes the checkpoint keys, so only do it if needed.

**Checkpoint hash (AGENTS.md invariant 6):** add every new setting (`levels`, `features`,
`coarsest_deg`, `finest_deg`, `log2_table`, `sh_L`, `hidden`, `layers`, both learning rates,
`betas`, `eps`, `weight_decay`, `label_smoothing`, schedule) to the `settings` string, and keep
the `extra_repr` above. Use a filename prefix `multigrid_`.

### 3.4 Unit checks (in the notebook, before training)

1. **Node exactness:** with the table filled with `U(-1, 1)`, a coordinate exactly on a
   node of level 0 returns that node's row (`allclose`).
2. **Seam:** features at lon = 180 − 1e-5 and lon = −180 + 1e-5 (1,000 random lats) differ
   by < 1e-3. Note that lon = 180 must map to node 0.
3. **Continuity:** features just left and right of a finest-level cell boundary differ by
   < 1e-3.
4. **Poles:** lat = ±90 gives finite features, and indices stay in range (no Gather errors).
5. **Index range:** for 100k random coords, every index per level is in
   `[offset, offset + level_size)`.
6. **Memorisation sanity:** on 20k random points with *random* labels, train accuracy climbs
   clearly above 1/11 within a few hundred steps. If it doesn't, the grid isn't receiving
   gradients.
7. **ONNX round trip:** export a freshly initialised model as in the starter's export cell,
   then run it with `onnxruntime` on random coords plus the edge cases lon = ±180 and
   lat = ±90. Logits match PyTorch to < 1e-4. If `torch.remainder` exports badly, replace it
   with `x - torch.div(x, W, rounding_mode="floor") * W`. All operands are nonnegative, so
   this is equivalent.

### 3.5 Data loading

Use the GPU-resident batching from Task 01 §3.5. The checkpoint must still be a plain
`state_dict` of the model.

## 4. Evaluation and deliverables

1. Training curves (loss and accuracy, train/val) saved as in the starter.
2. Prediction map next to the ground truth. Check by eye for:
   - blockiness or visible cell edges, which means the grid is too coarse or the MLP ignores
     fine levels;
   - salt-and-pepper noise, which means overfitting of the finest levels and is the main risk
     of this model;
   - artefacts at ±180° or near the South Pole.
   Also zoom into one ~5° × 5° region with mixed land cover, at prediction resolution
   ~0.01°.
3. Local scores table with **all** rows:

   | Model | Test acc | Train acc | P | E |
   |---|--:|--:|--:|--:|
   | Wrap + MLP baseline | 0.640 | … | 1,001,435 | 1,983,927 |
   | 1-NN | 0.690 | 1.000 | – | – |
   | 15-NN weighted | 0.747 | – | – | – |
   | SH(40) + SIREN (Task 01) | … | … | … | … |
   | **Grid + SH(16) + MLP** | ? | ? | ? | ? |

   Report P with the starter's `stored_values` on the ONNX file, and also the ONNX file size
   in MB.
4. ONNX check: argmax agreement with PyTorch on 100k training points is ≥ 99.99%; the
   input/output names match the contract (`coords` → `logits`, `[batch, 11]`).
5. Record the wall-clock training time, the step time and peak GPU memory.
6. Submit as `grid12x2-t22-sh16-mlp256x2-ls0.1-15k` only if local test accuracy beats both
   the baseline and Task 01. Log the git commit hash in the notebook's `description`.

### Success criteria
- **Minimum:** test accuracy > 0.690 (beats 1-NN) and > Task 01.
- **Good:** ≥ 0.747 (matches weighted 15-NN).
- **Stretch:** ≥ 0.76.

Expect train accuracy far above test accuracy: this model can memorise. That is fine as long
as test accuracy holds. If train acc > 0.95 and test acc < 0.70, the finest levels are
fitting noise: run ablation 1 first.

The test set has only 2,655 points (±0.9 pp standard error), so treat differences under
~2 pp as noise. Rank ablations on the validation split, not on the test set.

## 5. Ablations, if time allows (one change at a time, same seed)

1. `finest_deg ∈ {0.03, 0.06, 0.12}`: the key knob. It plays the role of `k` in kNN
   (finer = less smoothing).
2. `log2_table ∈ {21, 22, 23}`: fewer vs more hash collisions (≈ 27M / 46M / 78M grid params).
3. `features ∈ {2, 4}`, `levels ∈ {12, 16}`.
4. Drop the SH branch (`sh_L = 0`, grid only) to measure what the coarse prior adds.
5. Coordinate jitter: add `U(±½ ring spacing)` noise to training coords each batch, so the
   model trains on off-grid points like the test set.
6. Soft-target distillation from the weighted 15-NN votes (`KL(student ‖ kNN_soft)` mixed
   50/50 with CE). Combined with 5, the labels become continuous and less noisy.
7. `label_smoothing ∈ {0, 0.1, 0.2}`.
