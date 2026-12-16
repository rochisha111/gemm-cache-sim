"""Plot simulated L1 miss rate per implementation -> results/sim_l1_miss.png"""
import csv, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = collections.defaultdict(dict)
with open("results/sim_results.csv") as f:
    for r in csv.DictReader(f):
        d[r["impl"]][int(r["n"])] = 100 * float(r["l1_miss_rate"])
fig, ax = plt.subplots(figsize=(7, 4.5))
for impl, pts in d.items():
    xs = sorted(pts); ax.plot(xs, [pts[x] for x in xs], marker="o", label=impl)
ax.set_xlabel("Matrix size N"); ax.set_ylabel("Simulated L1 miss rate (%)")
ax.set_title("Cache simulator: GEMM access patterns"); ax.grid(True, alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig("results/sim_l1_miss.png", dpi=150); print("wrote results/sim_l1_miss.png")
