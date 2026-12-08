"""Neural confirmation for Task 05 (tasks/05-thinned-grid-validation.md §3.5).

Short tuning run of the Task 02 grid model (GridSHMLP from grid_small.py, multigrid.ipynb's
Config) on one split. No export, no submission. Usage:
    uv run python val_neural.py <split: full|T|R> <finest_deg in full-data units>
On T the finest_deg is doubled. Writes outputs/valscheme/neural/<split>_<deg>.json.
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

import val_split as vs
from grid_small import GridSHMLP

CODES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype="uint8")
CFG = dict(levels=12, features=2, coarsest_deg=2.0, log2_table=22, sh_L=16, hidden=256, layers=2,
           batch_size=8192, train_steps=5000, grid_lr=1e-2, lr=1e-3, weight_decay=1e-6,
           betas=(0.9, 0.99), eps=1e-15, warmup=500, final_ratio=1 / 50, label_smoothing=0.1, seed=0)


def read(path):
    t = pq.read_table(path, columns=["worldcover", "geometry"])
    lon = pc.struct_field(t["geometry"], "x").to_numpy()
    lat = pc.struct_field(t["geometry"], "y").to_numpy()
    xy = torch.from_numpy(np.column_stack((lon, lat)).astype("float32"))
    return xy, torch.from_numpy(np.searchsorted(CODES, t["worldcover"].to_numpy()))


@torch.inference_mode()
def accuracy(model, xy, y, chunk=2**17):
    pred = torch.cat([model(c).argmax(1) for c in xy.split(chunk)])
    return float((pred == y).float().mean())


def main(split, deg_full):
    torch.manual_seed(CFG["seed"])
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    xy, y = read("data/worldcover_train.parquet")
    if split == "full":
        tr = torch.arange(len(y))
        vxy, vy = read("data/worldcover_test.parquet")
    else:
        s = vs.load_or_build()[split]
        tr = s["train_idx"]
        vxy, vy = xy[s["val_idx"]], y[s["val_idx"]]
    finest = deg_full * (2 if split == "T" else 1)
    model = GridSHMLP(11, sh_L=CFG["sh_L"], hidden=CFG["hidden"], layers=CFG["layers"],
                      levels=CFG["levels"], features=CFG["features"], coarsest_deg=CFG["coarsest_deg"],
                      finest_deg=finest, log2_table=CFG["log2_table"]).to(dev)
    settings = repr(model) + repr(sorted(CFG.items())) + f" split={split} finest_deg={finest}"
    ckpt = Path("checkpoints") / f"valscheme_{hashlib.sha1(settings.encode()).hexdigest()[:8]}.pt"
    txy, ty = xy[tr].to(dev), y[tr].to(dev)
    vxy, vy = vxy.to(dev), vy.to(dev)
    t0 = time.time()
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=dev))
    else:
        mlp = [p for p in model.mlp.parameters()] + [p for p in model.sh.parameters()]
        opt = torch.optim.Adam([
            {"params": [model.grid.table], "lr": CFG["grid_lr"], "weight_decay": 0.0},
            {"params": [p for p in mlp if p.ndim >= 2], "lr": CFG["lr"], "weight_decay": CFG["weight_decay"]},
            {"params": [p for p in mlp if p.ndim < 2], "lr": CFG["lr"], "weight_decay": 0.0},
        ], betas=CFG["betas"], eps=CFG["eps"])
        W, S, fr = CFG["warmup"], CFG["train_steps"], CFG["final_ratio"]
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / W if s < W else
                                                  fr + (1 - fr) * 0.5 * (1 + math.cos(math.pi * (s - W) / (S - W))))
        g = torch.Generator(device=dev).manual_seed(CFG["seed"])
        B, n, step = CFG["batch_size"], len(ty), 0
        while step < S:
            order = torch.randperm(n, device=dev, generator=g)
            for a in range(0, n - B + 1, B):
                i = order[a:a + B]
                loss = F.cross_entropy(model(txy[i]), ty[i], label_smoothing=CFG["label_smoothing"])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                step += 1
                if step % 1000 == 0:
                    print(f"step {step} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
                if step >= S:
                    break
        torch.save(model.state_dict(), ckpt)
    model.eval()
    sub = torch.randperm(len(ty), device=dev, generator=torch.Generator(device=dev).manual_seed(1))[:200_000]
    out = {"split": split, "finest_deg_full": deg_full, "finest_deg_used": finest,
           "val_acc": accuracy(model, vxy, vy), "n_val": len(vy),
           "train_acc_200k": accuracy(model, txy[sub], ty[sub]),
           "seconds": round(time.time() - t0, 1), "checkpoint": str(ckpt)}
    d = Path("outputs/valscheme/neural")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{split}_{deg_full}.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]))
