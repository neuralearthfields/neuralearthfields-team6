"""kNN probe for comparing validation schemes (tasks/05-thinned-grid-validation.md §3.3-3.4).

A local measuring tool only: never exported, packed or submitted (CLAUDE.md: no lookup tables).
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from val_split import chord_to_km, unit_vectors

NUM_CLASSES = 11


def neighbours(train_lonlat, query_lonlat, k=50):
    """Distances (km) and indices of the k nearest training points, float64 cKDTree."""
    tree = cKDTree(unit_vectors(*train_lonlat))
    chord, idx = tree.query(unit_vectors(*query_lonlat), k=k, workers=-1)
    return chord_to_km(chord), idx


def knn_predict(dist_km, nbr_labels, k, kind="uniform", eps=0.5, sigma=1.0):
    """Class per query from the first k neighbours. Ties go to the nearer neighbours."""
    d = dist_km[:, :k]
    lab = nbr_labels[:, :k]
    if kind == "uniform":
        w = np.ones_like(d)
    elif kind == "inverse":
        w = 1 / (d + eps)
    elif kind == "gauss":
        d2 = d**2 - (d[:, :1] ** 2)  # per-row shift: same argmax, no underflow
        w = np.exp(-d2 / (2 * sigma**2))
    else:
        raise ValueError(kind)
    w = w + 1e-9 * np.linspace(1, 0, k)[None]  # tie-break toward nearer points
    scores = np.zeros((len(d), NUM_CLASSES))
    np.add.at(scores, (np.arange(len(d))[:, None], lab), w)
    return scores.argmax(1)


def panel():
    """(name, family, k, eps, sigma) in full-data units; 'extra' rows are for the scale ratio only."""
    rows = [(f"uniform k={k}", "uniform", k, None, None, False) for k in (1, 3, 5, 9, 15, 25, 50)]
    for e in (0.1, 0.2, 0.25, 0.5, 1, 2, 4):
        extra = e not in (0.1, 0.25, 0.5, 1, 2)
        rows.append((f"inverse k=15 eps={e}", "inverse", 15, e, None, extra))
    rows += [(f"inverse k={k} eps=0.5", "inverse", k, 0.5, None, False) for k in (5, 25, 50)]
    for s in (0.5, 1, 2, 4, 8, 16):
        rows.append((f"gauss k=50 sigma={s}", "gauss", 50, None, s, s == 16))
    return rows


def correct_matrix(dist_km, nbr_labels, targets, scale, configs):
    """Bool [n_query, n_config]: prediction correct, with distances multiplied by `scale`."""
    out = np.empty((len(targets), len(configs)), bool)
    for j, (_, kind, k, e, s, _) in enumerate(configs):
        pred = knn_predict(dist_km, nbr_labels, k, kind,
                           eps=(e or 0) * scale, sigma=(s or 1) * scale)
        out[:, j] = pred == targets
    return out


def best_log_param(values, acc):
    """Best value from a parabola in log(value) through the best point and its neighbours."""
    values, acc = np.asarray(values, float), np.asarray(acc, float)
    order = np.argsort(values)
    values, acc = values[order], acc[order]
    i = int(acc.argmax())
    if i == 0 or i == len(values) - 1:
        return float(values[i]), "edge"
    x = np.log(values[i - 1:i + 2])
    a, b, _ = np.polyfit(x, acc[i - 1:i + 2], 2)
    if a >= 0:
        return float(values[i]), "flat"
    return float(np.exp(np.clip(-b / (2 * a), x[0], x[2]))), "fit"


def noise_ceiling(test_correct, n_boot=1000, seed=0):
    """Median Spearman rho between bootstrap-resampled and original Test accuracies."""
    rng = np.random.default_rng(seed)
    base = test_correct.mean(0)
    n = len(test_correct)
    rhos = [spearmanr(test_correct[rng.integers(0, n, n)].mean(0), base).statistic
            for _ in range(n_boot)]
    return float(np.median(rhos)), np.asarray(rhos)
