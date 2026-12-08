"""Validation splits for Track 2 (tasks/05-thinned-grid-validation.md).

The training points lie on an equal-area ring grid: latitude rings, each with N points
evenly spaced in longitude (ocean points removed). `ring_slot` recovers each point's ring
index, slot index and N. `thinned_split` keeps even ring and even slot for training;
`random_holdout` holds out a random fraction.

Saved under data/splits/ (gitignored). `load_or_build` rebuilds the files if missing.
"""

from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

SPLITS = Path("data/splits")
EARTH_KM = 6371.0088


def read_lonlat(path="data/worldcover_train.parquet"):
    """float64 (lon, lat) in the parquet row order (same order as WorldCoverDataset)."""
    table = pq.read_table(path, columns=["geometry"])
    lon = pc.struct_field(table["geometry"], "x").to_numpy()
    lat = pc.struct_field(table["geometry"], "y").to_numpy()
    return lon.astype("float64"), lat.astype("float64")


def ring_slot(lon, lat, tol=1e-5, max_err=1e-4):
    """Recover ring index, slot index and N per point.

    Returns (ring, slot, n, ok, report): int32 arrays, a bool array marking points whose
    reconstruction passed (rebuilt lon within max_err degrees, unique slots in the ring),
    and a dict with the counts.
    """
    order = np.argsort(lat, kind="stable")
    lat_sorted = lat[order]
    starts = np.r_[0, np.nonzero(np.diff(lat_sorted) > tol)[0] + 1]
    ends = np.r_[starts[1:], len(lat)]
    n_rings = len(starts)

    ring = np.empty(len(lat), "int32")
    slot = np.full(len(lat), -1, "int32")
    n = np.zeros(len(lat), "int32")
    ok = np.zeros(len(lat), bool)

    # First pass: N from the most common longitude gap in each ring.
    n_mode = np.zeros(n_rings, "int64")
    ring_lat = np.empty(n_rings)
    for r, (a, b) in enumerate(zip(starts, ends)):
        idx = order[a:b]
        ring[idx] = r
        ring_lat[r] = lat[idx].mean()
        x = np.sort(lon[idx])
        if len(x) < 2:
            continue
        gaps = np.round(np.diff(x), 6)
        gaps = gaps[gaps > 0]
        if len(gaps) == 0:
            continue
        values, counts = np.unique(gaps, return_counts=True)
        n_mode[r] = round(360 / values[counts.argmax()])

    # Equal-area rule N ≈ N_eq·cos(lat), fitted on rings with many points.
    big = np.array([e - s for s, e in zip(starts, ends)]) > 200
    n_eq = np.median(n_mode[big] / np.cos(np.deg2rad(ring_lat[big])))
    n_cos = np.maximum(np.round(n_eq * np.cos(np.deg2rad(ring_lat))), 1).astype("int64")

    def fit(idx, N):
        spacing = 360 / N
        x = lon[idx]
        offset = x[0] % spacing
        s = np.round((x - offset) / spacing).astype("int64") % N
        rebuilt = offset + s * spacing
        err = np.abs((rebuilt - x + 180) % 360 - 180)
        good = err.max() < max_err and len(np.unique(s)) == len(s)
        return s, good

    report = {"rings": n_rings, "n_eq": float(n_eq), "cos_used": 0, "failed_rings": [], "failed_points": 0}
    for r, (a, b) in enumerate(zip(starts, ends)):
        idx = order[a:b]
        tried = [n_mode[r]] if n_mode[r] > 0 else []
        if n_cos[r] not in tried:
            tried.append(n_cos[r])
        for k, N in enumerate(tried):
            s, good = fit(idx, int(N))
            if good:
                slot[idx], n[idx], ok[idx] = s, N, True
                report["cos_used"] += int(k > 0)
                break
        else:
            report["failed_rings"].append(r)
            report["failed_points"] += len(idx)
    return ring, slot, n, ok, report


def thinned_split(ring, slot, ok=None, n_val=100_000, seed=0):
    """Train on even ring and even slot; validate on a random n_val of the rest.

    Points with ok=False (ring reconstruction failed) always stay in training.
    """
    ring, slot = np.asarray(ring), np.asarray(slot)
    ok = np.ones(len(ring), bool) if ok is None else np.asarray(ok)
    keep = (ring % 2 == 0) & (slot % 2 == 0)
    train = keep | ~ok
    held = np.nonzero(~train)[0]
    rng = np.random.default_rng(seed)
    val = np.sort(rng.choice(held, size=min(n_val, len(held)), replace=False))
    return torch.from_numpy(np.nonzero(train)[0]), torch.from_numpy(val)


def random_holdout(n_points, frac=0.02, n_val=100_000, seed=0):
    """Train on a random (1 - frac); validate on a random n_val of the held-out frac."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_points)
    n_held = int(round(frac * n_points))
    held, train = perm[:n_held], perm[n_held:]
    val = np.sort(rng.choice(held, size=min(n_val, n_held), replace=False))
    return torch.from_numpy(np.sort(train)), torch.from_numpy(val)


def load_or_build(path="data/worldcover_train.parquet"):
    """Return dict with ring/slot/n/ok and both splits, building and saving if missing."""
    SPLITS.mkdir(parents=True, exist_ok=True)
    files = {k: SPLITS / f for k, f in [("rs", "ring_slot.pt"), ("T", "thinned_seed0.pt"), ("R", "random2pct_seed0.pt")]}
    if not all(f.exists() for f in files.values()):
        lon, lat = read_lonlat(path)
        ring, slot, n, ok, report = ring_slot(lon, lat)
        torch.save({"ring": torch.from_numpy(ring), "slot": torch.from_numpy(slot),
                    "N": torch.from_numpy(n), "ok": torch.from_numpy(ok), "report": report}, files["rs"])
        t_train, t_val = thinned_split(ring, slot, ok)
        torch.save({"train_idx": t_train, "val_idx": t_val}, files["T"])
        r_train, r_val = random_holdout(len(ring))
        torch.save({"train_idx": r_train, "val_idx": r_val}, files["R"])
    rs = torch.load(files["rs"], weights_only=False)
    return {**rs, "T": torch.load(files["T"]), "R": torch.load(files["R"])}


def unit_vectors(lon, lat):
    """float64 unit vectors for (lon, lat) in degrees."""
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


def chord_to_km(chord):
    return 2 * EARTH_KM * np.arcsin(np.clip(chord / 2, 0, 1))
