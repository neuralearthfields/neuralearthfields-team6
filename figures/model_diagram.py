import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

fig, ax = plt.subplots(figsize=(13.33, 7.5), dpi=200)
fig.subplots_adjust(0, 0, 1, 1)
ax.set_xlim(0, 13.33); ax.set_ylim(0, 7.5); ax.axis("off")
INK, MUTED = "#1f2933", "#5f6b7a"
GRID, HASH, SH, MLP, OUT = "#dbeafe", "#fde2c8", "#e0f2e9", "#ede4fb", "#f3f4f6"

def box(x, y, w, h, fc, title, sub="", ec=INK, fs=13):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.4))
    ty = y + h / 2 + (0.17 if sub else 0)
    ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=fs, weight="bold", color=INK)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.22, sub, ha="center", va="center", fontsize=10, color=MUTED)

def arrow(x0, y0, x1, y1, label=""):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16,
                                 lw=1.5, color=INK, connectionstyle="arc3,rad=0"))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.16, label, ha="center", fontsize=9.5, color=MUTED)

ax.text(0.4, 7.0, "Grid + SH + MLP  (t20f2-long, int8 snapshot)", fontsize=19, weight="bold", color=INK)
ax.text(0.4, 6.6, "Learned function of (lon, lat) → 11 WorldCover classes; 15.47M parameters",
        fontsize=12, color=MUTED)

# Input
box(0.4, 3.1, 1.5, 1.0, OUT, "(lon, lat)", "degrees")

# Grid branch
gx, gy, gw, gh = 2.6, 3.7, 4.9, 2.6
ax.add_patch(FancyBboxPatch((gx, gy), gw, gh, boxstyle="round,pad=0.02,rounding_size=0.12",
                            fc="white", ec=INK, lw=1.4))
ax.text(gx + gw / 2, gy + gh - 0.3, "Multi-resolution feature grid", ha="center",
        fontsize=13, weight="bold", color=INK)
ax.text(gx + gw / 2, gy + gh - 0.6, "12 levels, 2.0° → 0.03°, 2 features/level, bilinear",
        ha="center", fontsize=9.5, color=MUTED)
# level icons
import numpy as np
n = 12
cell_w = (gw - 0.4) / n
for i in range(n):
    cx = gx + 0.2 + i * cell_w
    hashed = i >= 6
    s = cell_w * 0.86
    bx, by = cx + (cell_w - s) / 2, gy + 1.0
    ax.add_patch(Rectangle((bx, by), s, s, fc=HASH if hashed else GRID, ec=INK, lw=0.8))
    k = 2 + i  # denser lines for finer levels
    for j in range(1, k):
        ax.plot([bx + s * j / k] * 2, [by, by + s], color=INK, lw=0.25, alpha=0.6)
        ax.plot([bx, bx + s], [by + s * j / k] * 2, color=INK, lw=0.25, alpha=0.6)
ax.text(gx + 0.2 + 3 * cell_w, gy + 0.62, "levels 0–5: dense\n2.0° … 0.30°", ha="center",
        fontsize=9, color=MUTED)
ax.text(gx + 0.2 + 9 * cell_w, gy + 0.62, "levels 6–11: hashed (2²⁰ rows)\n0.20° … 0.03°", ha="center",
        fontsize=9, color=MUTED)
ax.text(gx + gw / 2, gy + 0.18, "one shared table: 7.66M rows × 2 = 15.33M values",
        ha="center", fontsize=9.5, color=INK)

# SH branch
box(2.6, 1.3, 4.9, 1.3, SH, "Spherical harmonics", "real orthonormal Y_lm, l < 16  (fixed, no weights)")

arrow(1.9, 3.75, 2.6, 5.0)
arrow(1.9, 3.45, 2.6, 1.95)

# concat
box(8.0, 3.0, 1.1, 1.2, OUT, "concat", "280", fs=12)
arrow(7.5, 5.0, 8.0, 3.9)
ax.text(7.95, 4.6, "24", fontsize=10, color=MUTED)
arrow(7.5, 1.95, 8.0, 3.3)
ax.text(7.95, 2.45, "256", fontsize=10, color=MUTED)

# MLP
mx = 9.5
box(mx, 2.1, 2.5, 3.0, MLP, "", "")
ax.text(mx + 1.25, 4.8, "MLP", ha="center", fontsize=13, weight="bold", color=INK)
for k, (t, yy) in enumerate([("280 → 256, ReLU", 3.9), ("256 → 256, ReLU", 3.25),
                             ("256 → 11", 2.6)]):
    ax.add_patch(FancyBboxPatch((mx + 0.2, yy - 0.25), 2.1, 0.5,
                                boxstyle="round,pad=0.01,rounding_size=0.08", fc="white", ec=INK, lw=0.9))
    ax.text(mx + 1.25, yy, t, ha="center", va="center", fontsize=10, color=INK)
arrow(9.1, 3.6, mx, 3.6)
ax.text(mx + 1.25, 4.42, "140,555 params", ha="center", fontsize=9.5, color=MUTED)

# output
box(12.35, 3.1, 0.8, 1.0, OUT, "logits", "11", fs=12)
arrow(mx + 2.5, 3.6, 12.35, 3.6)

# footer: training + export
ax.add_patch(FancyBboxPatch((0.4, 0.12), 12.55, 0.82, boxstyle="round,pad=0.02,rounding_size=0.1",
                            fc="#f8fafc", ec="#cbd5e1", lw=1))
ax.text(0.6, 0.72, "Training:", fontsize=10, weight="bold", color=INK, va="center")
ax.text(1.6, 0.72, "Adam (grid lr 1e-2, MLP lr 1e-3), batch 8192, warmup + cosine; replay of misclassified "
        "points (½ batch); snapshot at step ≈471k",
        fontsize=10, color=INK, va="center")
ax.text(0.6, 0.34, "Export:", fontsize=10, weight="bold", color=INK, va="center")
ax.text(1.6, 0.34, "grid table int8 (per-column scale, DequantizeLinear), MLP weights fp16  →  "
        "16.35 MB ONNX, 0 training errors, server S = 16.4",
        fontsize=10, color=INK, va="center")

fig.savefig("/home/msjoberg_ext/neuralearthfields-team6/figures/model_t20f2_long_int8.png",
            dpi=200, facecolor="white")
