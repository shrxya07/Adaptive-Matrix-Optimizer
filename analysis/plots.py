"""Generate PNG charts from results/results.csv (real engine measurements). Usage: python analysis/plots.py"""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent.parent / "results"
rows = [{k: (float(v) if k not in ("label", "algo", "sched") else v) for k, v in r.items()} for r in csv.DictReader(open(R / "results.csv"))]
N = int(max(r["n"] for r in rows if r["n"] <= 1024)) if len(sys.argv) < 2 else int(sys.argv[1])
rn = [r for r in rows if r["n"] == N]

plt.figure(figsize=(6, 4))
for s in ("static", "dynamic", "guided"):
    p = sorted((r["threads"], r["speedup"]) for r in rn if r["algo"] == "omp" and r["sched"] == s)
    plt.plot(*zip(*p), marker="o", label=s)
plt.xlabel("threads"); plt.ylabel("speedup vs sequential"); plt.title(f"Thread scalability, N={N}"); plt.legend(); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(R / "scalability.png", dpi=130)

plt.figure(figsize=(6, 4))
tiles = sorted({int(r["tile"]) for r in rn if r["algo"] == "blocked_seq"})
plt.bar([str(t) for t in tiles], [next(r["gflops"] for r in rn if r["algo"] == "blocked_seq" and r["tile"] == t) for t in tiles])
plt.xlabel("tile size"); plt.ylabel("GFLOP/s"); plt.title(f"Sequential blocked, N={N}"); plt.tight_layout(); plt.savefig(R / "tile_performance.png", dpi=130)

plt.figure(figsize=(7, 4))
best = {}
for r in rn:
    if r["label"] not in best or r["median_ms"] < best[r["label"]]["median_ms"]:
        best[r["label"]] = r
plt.bar(best.keys(), [r["median_ms"] for r in best.values()]); plt.xticks(rotation=30, ha="right")
plt.ylabel("best median ms"); plt.title(f"Execution time, N={N}"); plt.tight_layout(); plt.savefig(R / "execution_time.png", dpi=130)
print("saved charts for N =", N)
