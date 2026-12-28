#!/usr/bin/env python3
"""Plot MPI runtime, speedup and parallel efficiency from experiments.csv."""
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt

path = Path("experiments.csv")
with path.open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))
if not rows:
    raise SystemExit("No experiment data.")

times = defaultdict(list)
for row in rows:
    if row["verification"] == "PASS":
        times[(int(row["size"]), int(row["processes"]))].append(float(row["time_seconds"]))

avg = {key: sum(values) / len(values) for key, values in times.items()}
sizes = sorted({key[0] for key in avg})
processes = sorted({key[1] for key in avg})

def save_plot(filename, ylabel, series):
    for p in processes:
        xs = [n for n in sizes if (n, p) in series]
        ys = [series[(n, p)] for n in xs]
        if xs:
            plt.plot(xs, ys, marker="o", label=f"{p} process(es)")
    plt.xlabel("Matrix size N")
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(filename, dpi=160)
    plt.close()

save_plot("performance.png", "Average time, seconds", avg)

baseline = {n: avg[(n, 1)] for n in sizes if (n, 1) in avg}
speedup = {(n, p): baseline[n] / t for (n, p), t in avg.items()
           if n in baseline and t > 0}
efficiency = {(n, p): speedup[(n, p)] / p * 100 for (n, p) in speedup if p > 0}
save_plot("speedup.png", "Speedup S(p)", speedup)
save_plot("efficiency.png", "Efficiency, %", efficiency)
print("Created performance.png, speedup.png and efficiency.png")
