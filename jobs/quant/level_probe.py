"""Track 1 probe: importance of each grid level of a trained model.
Per level: E with the level zeroed, E with the level in int4 (rest int8), and the gradient-based
importance sum |table * dLoss/dtable| over that level. Usage: python jobs/quant/level_probe.py <ckpt> [log2_table] [features]"""
import sys, torch, numpy as np, torch.nn.functional as F
sys.path.insert(0, ".")
from grid_small import GridSHMLP
from regional_stacking import read

ckpt = sys.argv[1]; lt = int(sys.argv[2]) if len(sys.argv) > 2 else 20; fe = int(sys.argv[3]) if len(sys.argv) > 3 else 2
dev = torch.device("cuda")
m = GridSHMLP(11, sh_L=16, hidden=256, layers=2, levels=12, features=fe, coarsest_deg=2.0, finest_deg=0.03, log2_table=lt).to(dev)
m.load_state_dict(torch.load(ckpt, map_location=dev)); m.eval()
lon, lat, y = read("data/worldcover_train.parquet")
xy = torch.from_numpy(np.column_stack((lon, lat)).astype("float32")); y = torch.as_tensor(y).long()

@torch.inference_mode()
def E():
    return sum(int((m(c.to(dev)).argmax(1) != t.to(dev)).sum()) for c, t in zip(xy.split(2**18), y.split(2**18)))

T = m.grid.table.data.clone()
offs = [s[3] for s in m.grid.specs] + [T.shape[0]]
def q(x, bits, scale_from):
    k = 2 ** (bits - 1) - 1
    s = scale_from.abs().amax(0, keepdim=True) / k
    return torch.round(x / s).clamp(-k, k) * s
base8 = q(T, 8, T)
m.grid.table.data = base8; print("all int8 (per-column) E", E(), flush=True)
# gradient importance (Fisher-like): sum over a 2M sample of |w * grad|
m.grid.table.data = T.clone(); m.grid.table.requires_grad_(True)
g = torch.zeros_like(T)
idx = torch.randperm(len(y))[:2_000_000]
for c in idx.split(2**17):
    m.zero_grad(); F.cross_entropy(m(xy[c].to(dev)), y[c].to(dev), reduction="sum").backward(); g += m.grid.table.grad.abs()
imp = (g * T.abs())
for i, (a, b) in enumerate(zip(offs[:-1], offs[1:])):
    W, H, hashed, _ = m.grid.specs[i]
    with torch.no_grad():
        t = base8.clone(); t[a:b] = 0; m.grid.table.data = t; e0 = E()
        t = base8.clone(); t[a:b] = q(T[a:b], 4, T[a:b]); m.grid.table.data = t; e4 = E()
    print(f"level {i:2d} rows {b-a:9,d} {'hashed' if hashed else 'dense '} importance {float(imp[a:b].sum()):.3e}  E(zeroed) {e0:9,d}  E(int4) {e4:7,d}", flush=True)
