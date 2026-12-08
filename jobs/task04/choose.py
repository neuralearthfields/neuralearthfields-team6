"""Task 04 sweep table from outputs/grid_small/*/result.json; --pick prints the best sweep run's
`log2_table features` (lowest server S = MB + E²) for the long run."""
import json
import sys
from pathlib import Path

results = [json.loads(p.read_text()) for p in sorted(Path("outputs/grid_small").glob("*/result.json"))]
sweep = [r for r in results if r["schedule"] == "steps"]
if "--pick" in sys.argv:
    if not sweep:
        sys.exit("no finished sweep run")
    best = min(sweep, key=lambda r: r["S_MB"])
    print(best["log2_table"], best["features"])
    sys.exit(0)
print("| Run | Grid values | P | MB | packed | best E step | ONNX E | S_values | S_MB | test acc | train min | GPU GB | ONNX s |")
print("|---|--:|--:|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|")
print("| run 4 | 46,266,058 | 46,406,957 | 186.30 | fp32 | 20,000 (last) | 1 | 46,406,958 | 187.30 | 0.6836 | 26.7 | 1.91 | 74.4 |")
for r in sorted(results, key=lambda r: r["S_MB"]):
    print(f"| {r['run_id']} | {r['grid_values']:,} | {r['P_values']:,} | {r['size_MB']:.2f} | {r['packed']} | "
          f"{r['best_E_step'] or 0:,} | {r['E_onnx']:,} | {r['S_values']:,} | {r['S_MB']:,.2f} | "
          f"{r.get('test_acc', float('nan')):.4f} | {r['train_minutes'] or 0:.1f} | {r['peak_gpu_memory_gb'] or 0:.2f} | "
          f"{r['onnx_seconds_all_points']:.1f} |")
