"""Plots for the simulator sweeps (run ./sim policy, ./sim assoc, ./sim tile first)."""
import csv, collections, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def rows(p):
    with open(p) as f: return list(csv.DictReader(f))

if os.path.exists("results/sim_policy.csv"):
    d = collections.defaultdict(dict)
    for r in rows("results/sim_policy.csv"): d[r["impl"]][r["policy"]] = 100 * float(r["l1_miss_rate"])
    pol = ["LRU", "FIFO", "RANDOM"]; w = 0.8 / len(pol)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, p in enumerate(pol):
        ax.bar([j + i * w for j in range(len(d))], [d[k][p] for k in d], w, label=p)
    ax.set_xticks([j + w for j in range(len(d))]); ax.set_xticklabels(list(d))
    ax.set_ylabel("L1 miss rate (%)"); ax.set_title("Replacement policy comparison"); ax.legend()
    fig.tight_layout(); fig.savefig("results/sim_policy.png", dpi=150); print("wrote results/sim_policy.png")

if os.path.exists("results/sim_assoc.csv"):
    d = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in rows("results/sim_assoc.csv"): d[r["sweep"]][r["impl"]][int(r["value"])] = 100 * float(r["l1_miss_rate"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, sweep, xl in zip(axs, ["ways", "line"], ["Associativity (ways)", "Line size (bytes)"]):
        for impl, pts in d[sweep].items():
            xs = sorted(pts); ax.plot(xs, [pts[x] for x in xs], marker="o", label=impl)
        ax.set_xscale("log", base=2); ax.set_xlabel(xl); ax.set_ylabel("L1 miss rate (%)"); ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig("results/sim_assoc.png", dpi=150); print("wrote results/sim_assoc.png")

if os.path.exists("results/sim_tile.csv"):
    r = rows("results/sim_tile.csv")
    labels = [f'{x["bm"]}x{x["bn"]}x{x["bk"]}' for x in r]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(labels, [int(x["total_misses"]) / 1e3 for x in r])
    ax.set_ylabel("L1 + L2 misses (thousands)"); ax.set_xlabel("Tile BMxBNxBK"); ax.set_title("Tile-size sweep (N=256)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout(); fig.savefig("results/sim_tile.png", dpi=150); print("wrote results/sim_tile.png")
