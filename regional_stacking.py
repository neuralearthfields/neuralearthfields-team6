"""Task 06 helpers (tasks/06-regional-prior-tree-stacking.md): base model, regional prior,
features and decision layers. Experiment only: nothing here is exported or submitted.

SphericalHarmonics, Siren and sh_siren are copied unchanged from starter_sh_siren.ipynb, so
checkpoints trained with that notebook's config load here (sh_siren_fa7d2f59.pt = full train).
Lookup features (set X) are diagnostic only (CLAUDE.md: no lookup tables in a submission).

GPU usage: uv run python regional_stacking.py base_fold | prior_fold
"""

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch import nn

import val_split as vs

OUT = Path("outputs/regional_stacking")
CKPT = Path("checkpoints")
CODES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype="uint8")
NUM_CLASSES = 11
R_FREQ, R_PRES = 100.0, 20.0  # km (split R: full-data values, no scaling)
N_PRIOR_POINTS = 1_000_000  # fold-train points with prior targets (ball queries are costly)

# starter_sh_siren.ipynb Config, unchanged
BASE = dict(sh_degree=40, hidden=512, layers=3, w0_initial=30.0, w0=1.0, batch_size=8192,
            train_steps=15000, learning_rate=5e-4, weight_decay=1e-4, warmup_steps=500,
            final_lr_ratio=1 / 50, label_smoothing=0.1, seed=0)
PRIOR = dict(sh_L=16, hidden=256, layers=2, batch_size=8192, train_steps=8000, learning_rate=1e-3,
             weight_decay=1e-4, warmup_steps=300, final_lr_ratio=1 / 50, seed=0)


# ------------------------------------------------------------------------------------------
# Models (SphericalHarmonics, Siren, sh_siren: copied from starter_sh_siren.ipynb)
# ------------------------------------------------------------------------------------------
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

    def extra_repr(self):
        return f"L={self.L}"

    def forward(self, coords):
        rad = coords * (torch.pi / 180)
        lon, lat = rad[:, :1], rad[:, 1:]
        x, s = lat.sin(), lat.cos()
        mphi = lon * self.m
        cos_m, sin_m = mphi.cos(), mphi.sin()
        pmm = self.diag * s**self.m
        prev2, prev1 = None, pmm[:, :1]
        feats = [pmm[:, :1]]
        for l in range(1, self.L):
            parts = []
            if l >= 2:
                parts.append(self.a[l, : l - 1] * (x * prev1[:, : l - 1] - self.b[l, : l - 1] * prev2[:, : l - 1]))
            parts.append(math.sqrt(2 * l + 1) * x * pmm[:, l - 1 : l])
            parts.append(pmm[:, l : l + 1])
            cur = torch.cat(parts, 1)
            feats += [cur[:, :1], math.sqrt(2) * cur[:, 1:] * cos_m[:, 1 : l + 1],
                      math.sqrt(2) * cur[:, 1:] * sin_m[:, 1 : l + 1]]
            prev2, prev1 = prev1, cur
        return torch.cat(feats, 1)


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
    blocks = [Siren(dims[i], dims[i + 1], w0_initial if i == 0 else w0, first=i == 0) for i in range(layers)]
    return nn.Sequential(SphericalHarmonics(L), *blocks, Siren(hidden, num_classes, activation=False))


def base_model():
    c = BASE
    return sh_siren(c["sh_degree"], c["hidden"], c["layers"], NUM_CLASSES, c["w0_initial"], c["w0"])


class RegionalPrior(nn.Module):
    """SH(16) -> ReLU MLP 256 x 2 -> 11 frequency logits + 11 presence logits."""

    def __init__(self, L=16, hidden=256, layers=2):
        super().__init__()
        self.sh = SphericalHarmonics(L)
        dims = [L * L] + [hidden] * layers
        blocks = []
        for i in range(layers):
            blocks += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU()]
        self.mlp = nn.Sequential(*blocks, nn.Linear(hidden, 2 * NUM_CLASSES))

    def forward(self, coords):
        return self.mlp(self.sh(coords))


# ------------------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------------------
def read(path):
    t = pq.read_table(path, columns=["worldcover", "geometry"])
    lon = pc.struct_field(t["geometry"], "x").to_numpy().astype("float64")
    lat = pc.struct_field(t["geometry"], "y").to_numpy().astype("float64")
    return lon, lat, np.searchsorted(CODES, t["worldcover"].to_numpy())


def stack_sets():
    """Index arrays: fold-train, stack-A, stack-B (R's 100k validation points halved, seed 0)."""
    s = vs.load_or_build()["R"]
    val = s["val_idx"].numpy()
    perm = np.random.default_rng(0).permutation(len(val))
    half = len(val) // 2
    return s["train_idx"].numpy(), np.sort(val[perm[:half]]), np.sort(val[perm[half:]])


def coords_tensor(lon, lat):
    return torch.from_numpy(np.column_stack((lon, lat)).astype("float32"))


def warmup_cosine(warmup, total, final):
    return lambda s: (s + 1) / warmup if s < warmup else \
        final + (1 - final) * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / (total - warmup))))


def ckpt_name(prefix, model, cfg, extra):
    settings = repr(model) + repr(sorted(cfg.items())) + extra
    return CKPT / f"{prefix}_{hashlib.sha1(settings.encode()).hexdigest()[:8]}.pt"


# ------------------------------------------------------------------------------------------
# Regional targets and lookup features (CPU, cKDTree on float64 unit vectors)
# ------------------------------------------------------------------------------------------
def class_trees(lon, lat, y):
    from scipy.spatial import cKDTree
    xyz = vs.unit_vectors(lon, lat)
    return [cKDTree(xyz[y == c]) for c in range(NUM_CLASSES)]


def km_to_chord(km):
    return 2 * np.sin(km / (2 * vs.EARTH_KM))


def class_counts(trees, q_lon, q_lat, radius_km):
    """[n, 11] number of points of each class within radius_km."""
    q = vs.unit_vectors(q_lon, q_lat)
    r = km_to_chord(radius_km)
    return np.stack([t.query_ball_point(q, r, return_length=True, workers=-1) for t in trees], 1)


def lookup_features(train_lon, train_lat, train_y, q_lon, q_lat, trees=None):
    """Set X (diagnostic only): kNN vote fractions k=5/15/50, km to nearest point of each class,
    class fractions within 20 km and 100 km. 66 columns."""
    from scipy.spatial import cKDTree
    tree = cKDTree(vs.unit_vectors(train_lon, train_lat))
    q = vs.unit_vectors(q_lon, q_lat)
    _, idx = tree.query(q, k=50, workers=-1)
    lab = train_y[idx]
    cols = []
    for k in (5, 15, 50):
        cols.append(np.stack([(lab[:, :k] == c).mean(1) for c in range(NUM_CLASSES)], 1))
    trees = trees or class_trees(train_lon, train_lat, train_y)
    dist = np.stack([vs.chord_to_km(t.query(q, k=1, workers=-1)[0]) for t in trees], 1)
    cols.append(np.minimum(dist, 5000.0))
    for r in (R_PRES, R_FREQ):
        n = class_counts(trees, q_lon, q_lat, r)
        cols.append(n / np.maximum(n.sum(1, keepdims=True), 1))
    names = [f"knn{k}_{c}" for k in (5, 15, 50) for c in range(NUM_CLASSES)] + \
            [f"dist_{c}" for c in range(NUM_CLASSES)] + \
            [f"frac{int(r)}_{c}" for r in (R_PRES, R_FREQ) for c in range(NUM_CLASSES)]
    return np.concatenate(cols, 1).astype("float32"), names


def prior_targets():
    """Soft regional frequency (100 km) and presence (20 km) for N_PRIOR_POINTS fold-train points."""
    path = OUT / "prior_targets.npz"
    if path.exists():
        return dict(np.load(path))
    lon, lat, y = read("data/worldcover_train.parquet")
    fold, _, _ = stack_sets()
    trees = class_trees(lon[fold], lat[fold], y[fold])
    pick = np.sort(np.random.default_rng(0).choice(fold, N_PRIOR_POINTS, replace=False))
    freq = class_counts(trees, lon[pick], lat[pick], R_FREQ).astype("float32")
    freq /= freq.sum(1, keepdims=True)
    pres = (class_counts(trees, lon[pick], lat[pick], R_PRES) > 0).astype("float32")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, idx=pick, freq=freq, pres=pres)
    return dict(np.load(path))


# ------------------------------------------------------------------------------------------
# GPU training
# ------------------------------------------------------------------------------------------
def train_base_fold():
    """SH-SIREN with starter_sh_siren's config on R's fold-train; softmax on stack + test points."""
    dev = torch.device("cuda")
    torch.manual_seed(BASE["seed"])
    torch.set_float32_matmul_precision("high")
    lon, lat, y = read("data/worldcover_train.parquet")
    tlon, tlat, ty = read("data/worldcover_test.parquet")
    fold, sa, sb = stack_sets()
    model = base_model().to(dev)
    ckpt = ckpt_name("stack_base", model, BASE, " split=R fold-train")
    xy, yy = coords_tensor(lon[fold], lat[fold]).to(dev), torch.from_numpy(y[fold]).to(dev)
    t0 = time.time()
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=dev))
    else:
        c = BASE
        params = list(model.parameters())
        opt = torch.optim.AdamW([{"params": [p for p in params if p.ndim >= 2], "weight_decay": c["weight_decay"]},
                                 {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}], lr=c["learning_rate"])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(c["warmup_steps"], c["train_steps"], c["final_lr_ratio"]))
        g = torch.Generator(device=dev).manual_seed(c["seed"])
        step, B, n = 0, c["batch_size"], len(yy)
        while step < c["train_steps"]:
            order = torch.randperm(n, device=dev, generator=g)
            for a in range(0, n - B + 1, B):
                i = order[a:a + B]
                loss = F.cross_entropy(model(xy[i]), yy[i], label_smoothing=c["label_smoothing"])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                step += 1
                if step % 1000 == 0:
                    print(f"base step {step} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
                if step >= c["train_steps"]:
                    break
        torch.save(model.state_dict(), ckpt)
    model.eval()
    out = {"ckpt": str(ckpt), "seconds": time.time() - t0}
    with torch.inference_mode():
        for name, (a, b) in {"stack": (lon[np.r_[sa, sb]], lat[np.r_[sa, sb]]), "test": (tlon, tlat)}.items():
            out[name] = torch.softmax(model(coords_tensor(a, b).to(dev)), 1).cpu().numpy()
    np.savez(OUT / "base_fold_probs.npz", stack_idx=np.r_[sa, sb], stack=out["stack"], test=out["test"])
    print(json.dumps({"ckpt": out["ckpt"], "seconds": out["seconds"],
                      "stack_acc": float((out["stack"].argmax(1) == y[np.r_[sa, sb]]).mean()),
                      "test_acc": float((out["test"].argmax(1) == ty).mean())}))


def train_prior_fold():
    """Regional prior on fold-train targets (frequency CE + presence BCE); outputs on stack + test."""
    dev = torch.device("cuda")
    torch.manual_seed(PRIOR["seed"])
    lon, lat, y = read("data/worldcover_train.parquet")
    tlon, tlat, _ = read("data/worldcover_test.parquet")
    _, sa, sb = stack_sets()
    tg = prior_targets()
    model = RegionalPrior(PRIOR["sh_L"], PRIOR["hidden"], PRIOR["layers"]).to(dev)
    ckpt = ckpt_name("stack_prior", model, PRIOR,
                     f" split=R fold-train r_freq={R_FREQ} r_pres={R_PRES} heads=freq+pres n={N_PRIOR_POINTS}")
    xy = coords_tensor(lon[tg["idx"]], lat[tg["idx"]]).to(dev)
    freq, pres = torch.from_numpy(tg["freq"]).to(dev), torch.from_numpy(tg["pres"]).to(dev)
    t0 = time.time()
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=dev))
    else:
        c = PRIOR
        opt = torch.optim.AdamW(model.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(c["warmup_steps"], c["train_steps"], c["final_lr_ratio"]))
        g = torch.Generator(device=dev).manual_seed(c["seed"])
        for step in range(c["train_steps"]):
            i = torch.randint(0, len(xy), (c["batch_size"],), device=dev, generator=g)
            out = model(xy[i])
            loss = F.cross_entropy(out[:, :NUM_CLASSES], freq[i]) + \
                F.binary_cross_entropy_with_logits(out[:, NUM_CLASSES:], pres[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if (step + 1) % 1000 == 0:
                print(f"prior step {step + 1} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        torch.save(model.state_dict(), ckpt)
    model.eval()

    def feats(a, b):
        with torch.inference_mode():
            o = model(coords_tensor(a, b).to(dev))
        return torch.cat([torch.softmax(o[:, :NUM_CLASSES], 1), torch.sigmoid(o[:, NUM_CLASSES:])], 1).cpu().numpy()

    st = np.r_[sa, sb]
    np.savez(OUT / "prior_fold_feats.npz", stack_idx=st, stack=feats(lon[st], lat[st]), test=feats(tlon, tlat))
    print(json.dumps({"ckpt": str(ckpt), "seconds": time.time() - t0}))




# ------------------------------------------------------------------------------------------
# Decision layers (CPU): M0-M6 on stack-A / stack-B, 2-fold
# ------------------------------------------------------------------------------------------
B_NAMES = [f"p_{c}" for c in range(NUM_CLASSES)] + ["pmax", "margin", "entropy", "sin_lat", "x", "y"]
P_NAMES = [f"freq_{c}" for c in range(NUM_CLASSES)] + [f"pres_{c}" for c in range(NUM_CLASSES)]


def base_features(probs, lon, lat):
    """Set B: 11 probabilities, max, margin, entropy, location on the unit sphere."""
    srt = np.sort(probs, 1)
    ent = -(probs * np.log(probs + 1e-12)).sum(1)
    xyz = vs.unit_vectors(lon, lat)
    return np.column_stack([probs, srt[:, -1], srt[:, -1] - srt[:, -2], ent, xyz[:, 2], xyz[:, 0], xyz[:, 1]]).astype("float32")


def fit_bias(logp, y, grid=np.linspace(-3, 3, 61), rounds=3):
    """M1: per-class additive bias on log-probabilities, coordinate search for accuracy."""
    b = np.zeros(NUM_CLASSES)
    for _ in range(rounds):
        for c in range(NUM_CLASSES):
            best = (-1, 0.0)
            for v in grid:
                b[c] = v
                acc = ((logp + b).argmax(1) == y).mean()
                if acc > best[0] + 1e-12:
                    best = (acc, v)
            b[c] = best[1]
    return b


def fit_tree(X, y, seed=0):
    """M2/M3: DecisionTreeClassifier, settings picked on an inner 20% split of the fitting half."""
    from sklearn.tree import DecisionTreeClassifier
    rng = np.random.default_rng(seed)
    inner = rng.random(len(y)) < 0.2
    best = None
    for d in (4, 6, 8, 12):
        for leaf in (50, 200, 1000):
            m = DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf, random_state=seed).fit(X[~inner], y[~inner])
            acc = (m.predict(X[inner]) == y[inner]).mean()
            if best is None or acc > best[0]:
                best = (acc, d, leaf)
    _, d, leaf = best
    return DecisionTreeClassifier(max_depth=d, min_samples_leaf=leaf, random_state=seed).fit(X, y), {"max_depth": d, "min_samples_leaf": leaf}


def fit_hgb(X, y, seed=0):
    """M4-M6: gradient-boosted trees, <= 300 iterations, depth <= 6, early stopping on an inner 10%."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=300, max_depth=6, learning_rate=0.1, min_samples_leaf=50,
                                       early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                                       random_state=seed)
    m.fit(X, y)
    return m, {"n_iter": int(m.n_iter_)}


def evaluate(feats, y, halves, test_feats=None, test_y=None):
    """feats: dict B/P/X -> [n_stack, d]; halves: (idxA, idxB) positions into the stack arrays.

    Returns per-layer correctness on all 100k (each half predicted by the layer fitted on the
    other half), chosen settings, fitted models of the A->B fold, and optional test accuracy of
    layers refitted on all stack points.
    """
    probs = feats["B"][:, :NUM_CLASSES]
    logp = np.log(probs + 1e-12)
    sets = {"M2": ["B"], "M3": ["B", "P"], "M4": ["B", "P"], "M5": ["B", "P", "X"], "M6": ["B", "X"]}
    correct = {m: np.zeros(len(y), bool) for m in ["M0", "M1", *sets]}
    info = {m: [] for m in correct}
    models = {}
    correct["M0"] = probs.argmax(1) == y
    for fit_idx, ev_idx in (halves, halves[::-1]):
        b = fit_bias(logp[fit_idx], y[fit_idx])
        correct["M1"][ev_idx] = (logp[ev_idx] + b).argmax(1) == y[ev_idx]
        info["M1"].append(np.round(b, 2).tolist())
        for m, keys in sets.items():
            X = np.concatenate([feats[k] for k in keys], 1)
            model, s = (fit_tree if m in ("M2", "M3") else fit_hgb)(X[fit_idx], y[fit_idx])
            correct[m][ev_idx] = model.predict(X[ev_idx]) == y[ev_idx]
            info[m].append(s)
            models.setdefault(m, model)
    test = None
    if test_feats is not None:
        test = {"M0": float((test_feats["B"][:, :NUM_CLASSES].argmax(1) == test_y).mean())}
        b = fit_bias(logp, y)
        test["M1"] = float(((np.log(test_feats["B"][:, :NUM_CLASSES] + 1e-12) + b).argmax(1) == test_y).mean())
        for m, keys in sets.items():
            X = np.concatenate([feats[k] for k in keys], 1)
            Xt = np.concatenate([test_feats[k] for k in keys], 1)
            model, _ = (fit_tree if m in ("M2", "M3") else fit_hgb)(X, y)
            test[m] = float((model.predict(Xt) == test_y).mean())
    return correct, info, models, test


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"base_fold": train_base_fold, "prior_fold": train_prior_fold}[sys.argv[1]]()
