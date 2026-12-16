"""Plot GFLOPS per implementation from results/results.csv -> results/gflops.png"""
import csv, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data = collections.defaultdict(dict)
with open("results/results.csv") as f:
    for r in csv.DictReader(f):
        data[r["impl"]][int(r["n"])] = float(r["gflops"])

fig, ax = plt.subplots(figsize=(7, 4.5))
for impl, pts in data.items():
    xs = sorted(pts)
    ax.plot(xs, [pts[x] for x in xs], marker="o", label=impl)
ax.set_xlabel("Matrix size N (NxN)")
ax.set_ylabel("GFLOPS (higher is better)")
ax.set_title("SGEMM: naive -> optimized")
ax.set_yscale("log")
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig("results/gflops.png", dpi=150)
print("wrote results/gflops.png")
