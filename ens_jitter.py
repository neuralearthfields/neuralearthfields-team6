"""Task 07 helpers (tasks/07-jitter-ensemble.md): coordinate jitter in training, test-time
averaging (TTA) and an ensemble wrapper, all exportable to ONNX.

Members are learned functions only (CLAUDE.md: no lookup tables): the Task 02/05 grid model
(GridSHMLP from grid_small.py) and SH(40) + SIREN (sh_siren from regional_stacking.py, the
starter_sh_siren.ipynb config). Nothing here stores training points.

GPU usage (sweep on split R, no export, no submission):
    uv run python ens_jitter.py sweep <grid|siren> <sigma_km> <seed> [finest_deg]
    uv run python ens_jitter.py analyze
"""

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import val_split as vs
from grid_small import GridSHMLP, WandbLog
from regional_stacking import BASE, read, sh_siren, warmup_cosine

NUM_CLASSES = 11
KM_PER_DEG = math.pi * vs.EARTH_KM / 180
OUT = Path("outputs/ens_jitter")
CKPT = Path("checkpoints")
TTA_RADII = (0.0, 1.0, 2.0, 3.0)  # km, evaluated for every sweep run
LOG_EVERY, EVAL_EVERY = 50, 500  # steps: W&B train metrics / validation

# Task 05's grid config (val_neural.py CFG), finest_deg 0.24 = Task 05's best.
GRID = dict(levels=12, features=2, coarsest_deg=2.0, finest_deg=0.24, log2_table=22, sh_L=16,
            hidden=256, layers=2, batch_size=8192, train_steps=5000, grid_lr=1e-2, lr=1e-3,
            weight_decay=1e-6, betas=(0.9, 0.99), eps=1e-15, warmup=500, final_ratio=1 / 50,
            label_smoothing=0.1)
SIREN = dict(BASE)  # starter_sh_siren.ipynb Config (sh_degree 40, 3 x 512, 15k steps, AdamW)
SIREN.pop("seed")
# Optional longer training (step sweep): EJ_GRID_STEPS / EJ_SIREN_STEPS. Changes the checkpoint hash.
if os.environ.get("EJ_GRID_STEPS"):
    GRID["train_steps"] = int(os.environ["EJ_GRID_STEPS"])
    GRID["warmup"] = max(500, GRID["train_steps"] // 10)
if os.environ.get("EJ_SIREN_STEPS"):
    SIREN["train_steps"] = int(os.environ["EJ_SIREN_STEPS"])


def fp16_tables(src, dst, min_values=1_000_000):
    """Copy of ONNX file `src` with every fp32 initializer of >= min_values values (the grid
    tables) stored as fp16 + a Cast back to fp32. Inputs/outputs and the value count are unchanged.
    Returns the converted initializer names."""
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(src)
    graph = model.graph
    names = []
    for t in list(graph.initializer):
        if t.data_type != onnx.TensorProto.FLOAT or math.prod(t.dims) < min_values:
            continue
        values = numpy_helper.to_array(t).astype(np.float16)
        graph.initializer.remove(t)
        graph.initializer.append(numpy_helper.from_array(values, name=f"{t.name}__fp16"))
        graph.node.insert(0, helper.make_node("Cast", [f"{t.name}__fp16"], [t.name],
                                              to=onnx.TensorProto.FLOAT, name=f"{t.name}__cast"))
        names.append(t.name)
    onnx.checker.check_model(model)
    onnx.save(model, dst)
    return names


# ------------------------------------------------------------------------------------------
# Jitter and TTA
# ------------------------------------------------------------------------------------------
def offset(coords, east_km, north_km):
    """Move [lon, lat] degrees by (east, north) km; lon wraps, lat is clamped to the poles.
    east_km / north_km broadcast against coords[:, :1]."""
    lon, lat = coords[:, :1], coords[:, 1:]
    coslat = torch.cos(lat * (math.pi / 180)).clamp_min(0.01)
    new_lon = torch.remainder(lon + east_km / (KM_PER_DEG * coslat) + 180, 360) - 180
    new_lat = (lat + north_km / KM_PER_DEG).clamp(-90, 90)
    return new_lon, new_lat


def jitter(coords, sigma_km, generator):
    """Isotropic Gaussian offset with sigma_km per axis (training augmentation)."""
    if sigma_km <= 0:
        return coords
    d = torch.randn(coords.shape, device=coords.device, generator=generator) * sigma_km
    lon, lat = offset(coords, d[:, :1], d[:, 1:])
    return torch.cat((lon, lat), 1)


class TTA(nn.Module):
    """Mean softmax over the query and n points on a circle of radius_km around it. Returns probs."""

    def __init__(self, member, radius_km=0.0, n=8):
        super().__init__()
        self.member, self.radius_km = member, radius_km
        a = torch.arange(n) * (2 * math.pi / n)
        pts = [[0.0, 0.0]] + ([[radius_km * math.cos(t), radius_km * math.sin(t)] for t in a]
                              if radius_km > 0 else [])
        self.register_buffer("east", torch.tensor([p[0] for p in pts])[None])  # [1, K]
        self.register_buffer("north", torch.tensor([p[1] for p in pts])[None])

    def extra_repr(self):
        return f"radius_km={self.radius_km}"

    def forward(self, coords):
        k = self.east.shape[1]
        if k == 1:
            return F.softmax(self.member(coords), 1)
        lon, lat = offset(coords, self.east, self.north)  # [B, K] each
        pts = torch.stack((lon.reshape(-1), lat.reshape(-1)), 1)
        return F.softmax(self.member(pts), 1).reshape(-1, k, NUM_CLASSES).mean(1)


class Ensemble(nn.Module):
    """coords -> logits = log(mean of the members' (TTA) probabilities)."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, coords):
        p = torch.stack([m(coords) for m in self.members]).mean(0)
        return torch.log(p.clamp_min(1e-9))


# ------------------------------------------------------------------------------------------
# Models and training
# ------------------------------------------------------------------------------------------
def build(arch, finest_deg=None):
    if arch == "grid":
        c = GRID
        return GridSHMLP(NUM_CLASSES, sh_L=c["sh_L"], hidden=c["hidden"], layers=c["layers"],
                         levels=c["levels"], features=c["features"], coarsest_deg=c["coarsest_deg"],
                         finest_deg=finest_deg or c["finest_deg"], log2_table=c["log2_table"])
    if arch == "siren":
        c = SIREN
        return sh_siren(c["sh_degree"], c["hidden"], c["layers"], NUM_CLASSES, c["w0_initial"], c["w0"])
    raise ValueError(arch)


def optimizer(arch, model):
    if arch == "grid":
        c = GRID
        mlp = list(model.mlp.parameters()) + list(model.sh.parameters())
        opt = torch.optim.Adam([
            {"params": [model.grid.table], "lr": c["grid_lr"], "weight_decay": 0.0},
            {"params": [p for p in mlp if p.ndim >= 2], "lr": c["lr"], "weight_decay": c["weight_decay"]},
            {"params": [p for p in mlp if p.ndim < 2], "lr": c["lr"], "weight_decay": 0.0},
        ], betas=c["betas"], eps=c["eps"])
        return opt, warmup_cosine(c["warmup"], c["train_steps"], c["final_ratio"]), c
    c = SIREN
    params = list(model.parameters())
    opt = torch.optim.AdamW([
        {"params": [p for p in params if p.ndim >= 2], "weight_decay": c["weight_decay"]},
        {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
    ], lr=c["learning_rate"])
    return opt, warmup_cosine(c["warmup_steps"], c["train_steps"], c["final_lr_ratio"]), c


def checkpoint(arch, model, sigma_km, seed, data_tag):
    cfg = GRID if arch == "grid" else SIREN
    settings = repr(model) + repr(sorted(cfg.items())) + f" sigma_km={sigma_km} seed={seed} data={data_tag}"
    return CKPT / f"ensjit_{arch}_{hashlib.sha1(settings.encode()).hexdigest()[:8]}.pt"


def wandb_run(name, group, job_type, config):
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return WandbLog(entity=os.environ.get("WANDB_ENTITY", "f-schi-university-of-m-nster"),
                    project=os.environ.get("WANDB_PROJECT", "neural-earth-fields"),
                    dir=str(OUT), group=group, name=name, job_type=job_type,
                    config={**config, "commit": commit})


@torch.inference_mode()
def evaluate(model, xy, y, device, chunk=2**15):
    """(plain cross-entropy, accuracy) of model on (xy, y)."""
    was = model.training
    model.eval()
    logits = torch.cat([model(c.to(device)) for c in xy.split(chunk)])
    yd = y.to(device)
    model.train(was)
    return float(F.cross_entropy(logits, yd)), float((logits.argmax(1) == yd).float().mean())


def train(arch, xy, y, sigma_km, seed, data_tag, device, finest_deg=None, log=print, val=None, wb=None):
    """Train one member on (xy, y) with jitter sigma_km; cached in checkpoints/ensjit_*.pt.
    val = (coords, targets) is evaluated every EVAL_EVERY steps; wb = WandbLog or None."""
    torch.manual_seed(seed)
    model = build(arch, finest_deg).to(device)
    ckpt = checkpoint(arch, model, sigma_km, seed, data_tag)
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=device))
        log(f"loaded {ckpt}")
        return model.eval(), ckpt, 0.0
    opt, lam, c = optimizer(arch, model)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    xy, y = xy.to(device), y.to(device)
    g = torch.Generator(device=device).manual_seed(seed)
    B, n, S, step, t0 = c["batch_size"], len(y), c["train_steps"], 0, time.time()
    wb = wb or WandbLog(mode="disabled")
    run_loss, run_correct, run_count = 0.0, 0, 0
    model.train()
    while step < S:
        order = torch.randperm(n, device=device, generator=g)
        for a in range(0, n - B + 1, B):
            i = order[a:a + B]
            logits = model(jitter(xy[i], sigma_km, g))
            loss = F.cross_entropy(logits, y[i], label_smoothing=c["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            run_loss += loss.detach() * len(i)
            run_correct += (logits.detach().argmax(1) == y[i]).sum()
            run_count += len(i)
            if step % LOG_EVERY == 0 or step == S:
                metrics = {"train/loss": float(run_loss) / run_count, "train/acc": float(run_correct) / run_count,
                           "lr": opt.param_groups[-1]["lr"], "epoch": step * B / n,
                           "elapsed_s": time.time() - t0}
                if step % EVAL_EVERY == 0 or step == S:
                    if val is not None:
                        metrics["val/loss"], metrics["val/acc"] = evaluate(model, *val, device)
                    if device.type == "cuda":
                        metrics["gpu_mem_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
                wb.log(metrics, step=step)
                run_loss, run_correct, run_count = 0.0, 0, 0
            if step % 1000 == 0:
                log(f"{arch} sigma {sigma_km} seed {seed}: step {step} loss {loss.item():.4f} "
                    f"{time.time() - t0:.0f}s")
            if step >= S:
                break
    torch.save(model.state_dict(), ckpt)
    return model.eval(), ckpt, time.time() - t0


@torch.inference_mode()
def probs(module, xy, device, chunk=2**15):
    return torch.cat([module(c.to(device)).float().cpu() for c in xy.split(chunk)])


# ------------------------------------------------------------------------------------------
# Sweep on split R (no export, no submission)
# ------------------------------------------------------------------------------------------
def run_name(arch, sigma_km, seed, finest_deg):
    f = f"_f{finest_deg}" if arch == "grid" else ""
    steps = os.environ.get("EJ_GRID_STEPS" if arch == "grid" else "EJ_SIREN_STEPS")
    return f"{arch}{f}_s{sigma_km}{f'_n{steps}' if steps else ''}_seed{seed}"


def sweep(arch, sigma_km, seed, finest_deg=None):
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    lon, lat, y = read("data/worldcover_train.parquet")
    xy, y = torch.from_numpy(np.column_stack((lon, lat)).astype("float32")), torch.from_numpy(y)
    tlon, tlat, ty = read("data/worldcover_test.parquet")
    txy = torch.from_numpy(np.column_stack((tlon, tlat)).astype("float32"))
    s = vs.load_or_build()["R"]
    tr, va = s["train_idx"], s["val_idx"]
    if arch == "grid":
        finest_deg = finest_deg or GRID["finest_deg"]
    name = run_name(arch, sigma_km, seed, finest_deg)
    cfg = {**(GRID if arch == "grid" else SIREN), "arch": arch, "sigma_km": sigma_km, "seed": seed,
           "finest_deg": finest_deg, "split": "R", "n_train": len(tr), "n_val": len(va)}
    wb = wandb_run(name, "task07-sweep", "sweep", cfg)
    model, ckpt, secs = train(arch, xy[tr], y[tr], sigma_km, seed, "R", dev, finest_deg,
                              val=(xy[va], y[va]), wb=wb)
    out = {"arch": arch, "sigma_km": sigma_km, "seed": seed, "finest_deg": finest_deg,
           "train_seconds": round(secs, 1), "checkpoint": str(ckpt)}
    arrays = {}
    for r in TTA_RADII:
        m = TTA(model, r).to(dev)
        pv, pt = probs(m, xy[va], dev), probs(m, txy, dev)
        out[f"val_acc_tta{r}"] = float((pv.argmax(1) == y[va]).float().mean())
        out[f"test_acc_tta{r}"] = float((pt.argmax(1).numpy() == ty).mean())
        arrays[f"val_tta{r}"], arrays[f"test_tta{r}"] = pv.half().numpy(), pt.half().numpy()
    sub = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(1))[:200_000]]
    out["train_acc_200k"] = float((probs(TTA(model).to(dev), xy[sub], dev).argmax(1) == y[sub]).float().mean())
    wb.summary({k: v for k, v in out.items() if isinstance(v, (int, float))})
    wb.finish()
    d = OUT / "sweep"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"{name}.npz", **arrays)
    (d / f"{name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def analyze():
    """Per-run R accuracy (each TTA radius) and ensembles of saved val probabilities."""
    d = OUT / "sweep"
    s = vs.load_or_build()["R"]
    _, _, y = read("data/worldcover_train.parquet")
    yv = y[s["val_idx"].numpy()]
    _, _, yt = read("data/worldcover_test.parquet")
    runs = {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))}
    rows = ["| run | " + " | ".join(f"R tta{r}" for r in TTA_RADII) + " | test tta0 | train acc |",
            "|---|" + "--:|" * (len(TTA_RADII) + 2)]
    for n, o in runs.items():
        rows.append(f"| {n} | " + " | ".join(f"{o[f'val_acc_tta{r}']:.4f}" for r in TTA_RADII)
                    + f" | {o['test_acc_tta0.0']:.4f} | {o['train_acc_200k']:.4f} |")
    print("\n".join(rows))
    P = {n: np.load(d / f"{n}.npz") for n in runs}

    def acc(names, r, split="val"):
        p = sum(P[n][f"{split}_tta{r}"].astype("float32") for n in names) / len(names)
        return float((p.argmax(1) == (yv if split == "val" else yt)).mean())

    groups = {}
    for n, o in runs.items():
        key = n.rsplit("_seed", 1)[0]
        groups.setdefault(key, []).append(n)
    print("\nSeed ensembles (same config):")
    for key, names in groups.items():
        if len(names) > 1:
            for r in TTA_RADII:
                curve = [acc(names[:k], r) for k in range(1, len(names) + 1)]
                print(f"{key} tta{r}: " + " ".join(f"K={k}:{a:.4f}" for k, a in enumerate(curve, 1))
                      + f" | test K={len(names)}: {acc(names, r, 'test'):.4f}")
    print("\nGreedy ensemble over all runs (tta0, with replacement), R accuracy:")
    for r in TTA_RADII:
        chosen, best = [], 0.0
        for _ in range(12):
            cand = max(runs, key=lambda n: acc(chosen + [n], r))
            a = acc(chosen + [cand], r)
            if a <= best:
                break
            chosen.append(cand)
            best = a
        print(f"tta{r}: {best:.4f} test {acc(chosen, r, 'test'):.4f} <- {chosen}")


if __name__ == "__main__":
    if sys.argv[1] == "sweep":
        sweep(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]),
              float(sys.argv[5]) if len(sys.argv) > 5 else None)
    elif sys.argv[1] == "analyze":
        analyze()
