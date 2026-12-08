"""Track 1 probe: how many extra training errors does int8 storage of the grid table cost?
Usage: python jobs/quant/quant_test.py <checkpoint.pt> [log2_table] [features]"""
import sys, torch
sys.path.insert(0, ".")
from grid_small import GridSHMLP
from regional_stacking import read

ckpt = sys.argv[1]
lt = int(sys.argv[2]) if len(sys.argv) > 2 else 20
fe = int(sys.argv[3]) if len(sys.argv) > 3 else 2
dev = torch.device("cuda")
m = GridSHMLP(11, sh_L=16, hidden=256, layers=2, levels=12, features=fe, coarsest_deg=2.0,
              finest_deg=0.03, log2_table=lt).to(dev)
sd = torch.load(ckpt, map_location=dev)
if "state_dict" in sd: sd = sd["state_dict"]
sd = {k.removeprefix("network."): v for k, v in sd.items()}
m.load_state_dict(sd)
m.eval()
import numpy as np
lon, lat, y = read("data/worldcover_train.parquet")
xy = torch.from_numpy(np.column_stack((lon, lat)).astype("float32")); y = torch.as_tensor(y).long()

@torch.inference_mode()
def E():
    return sum(int((m(c.to(dev)).argmax(1) != t.to(dev)).sum()) for c, t in zip(xy.split(2**18), y.split(2**18)))

T = m.grid.table.data.clone()
print("table", tuple(T.shape), "absmax", T.abs().max().item(), "std", T.std().item(), flush=True)
print("fp32 E", E(), flush=True)
m.grid.table.data = T.half().float(); print("fp16 E", E(), flush=True)
# int8 per level & feature (scale vector small): segment boundaries from specs
for bits in (8, 6):
    q = 2 ** (bits - 1) - 1
    out = T.clone()
    offs = [s[3] for s in m.grid.specs] + [T.shape[0]]
    for a, b in zip(offs[:-1], offs[1:]):
        seg = T[a:b]
        s = seg.abs().amax(0, keepdim=True) / q
        out[a:b] = torch.round(seg / s).clamp(-q, q) * s
    m.grid.table.data = out; print(f"int{bits} per-level absmax E", E(), flush=True)
    # percentile clipping scale (99.99%)
    out = T.clone()
    for a, b in zip(offs[:-1], offs[1:]):
        seg = T[a:b]
        s = torch.quantile(seg.abs().float()[torch.randperm(len(seg), device=dev)[:1_000_000]], 0.9999, dim=0, keepdim=True) / q
        out[a:b] = torch.round(seg / s).clamp(-q, q) * s
    m.grid.table.data = out; print(f"int{bits} per-level p99.99 E", E(), flush=True)
# int8 with one scale per feature column for the whole table (plain per-axis DequantizeLinear)
for pct in (1.0, 0.99999, 0.9999):
    q = 127
    samp = T.abs()[torch.randperm(len(T), device=dev)[:2_000_000]]
    s = (samp.amax(0, keepdim=True) if pct == 1.0 else torch.quantile(samp, pct, dim=0, keepdim=True)) / q
    m.grid.table.data = torch.round(T / s).clamp(-q, q) * s
    print(f"int8 per-column q{pct} E", E(), flush=True)
