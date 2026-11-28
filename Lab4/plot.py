import csv
from pathlib import Path
import matplotlib.pyplot as plt
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
with (ROOT / "experiments.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise SystemExit("experiments.csv is empty. Run CUDA experiments first.")

# 1. Kernel time by matrix size, one curve per block configuration.
by_config = defaultdict(list)
for r in rows:
    label = f'{r["block_x"]}x{r["block_y"]}'
    by_config[label].append((int(r["size"]), float(r["time_kernel_ms"])))

plt.figure(figsize=(9, 5.5))
for label, values in sorted(by_config.items()):
    values.sort()
    plt.plot([x for x, _ in values], [y for _, y in values], marker="o", label=label)
plt.xlabel("Размер матрицы N")
plt.ylabel("Время kernel, мс")
plt.title("CUDA: время вычисления для разных размеров и конфигураций блока")
plt.grid(True, alpha=0.3)
plt.legend(title="Блок XxY")
plt.tight_layout()
plt.savefig(ROOT / "performance.png", dpi=160)
plt.close()

# 2. Compare block configurations at each matrix size.
sizes = sorted({int(r["size"]) for r in rows})
configs = sorted({f'{r["block_x"]}x{r["block_y"]}' for r in rows})
for n in sizes:
    selected = [r for r in rows if int(r["size"]) == n]
    selected.sort(key=lambda r: (int(r["block_x"]), int(r["block_y"])))
    labels = [f'{r["block_x"]}x{r["block_y"]}' for r in selected]
    values = [float(r["time_kernel_ms"]) for r in selected]
    plt.figure(figsize=(8, 4.8))
    plt.bar(labels, values)
    plt.xlabel("Конфигурация блока XxY")
    plt.ylabel("Время kernel, мс")
    plt.title(f"Влияние конфигурации блока, матрица {n}x{n}")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(ROOT / f"blocks_{n}.png", dpi=160)
    plt.close()

print("Saved performance.png and blocks_N.png files.")
