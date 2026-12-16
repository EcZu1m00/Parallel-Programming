#!/usr/bin/env python3
"""Create report figures from the raw CSV produced by benchmark.py."""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def load(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/results.csv")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    rows = load(Path(args.input))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    view = min(int(r["view"]) for r in rows)
    selected = [r for r in rows if int(r["view"]) == view]
    sizes = sorted({int(r["size"]) for r in selected})
    max_size = max(sizes)
    schedules = sorted({r["schedule"] for r in selected})

    by_key = defaultdict(list)
    for r in selected:
        key = (int(r["size"]), int(r["threads"]), r["schedule"])
        by_key[key].append(float(r["median_ms"]))
    values = {k: statistics.median(v) for k, v in by_key.items()}

    plt.figure()
    for schedule in schedules:
        xs = sorted({t for (n, t, s) in values if n == max_size and s == schedule})
        ys = [values[(max_size, t, schedule)] for t in xs]
        plt.plot(xs, ys, marker="o", label=schedule)
    plt.xlabel("Количество потоков")
    plt.ylabel("Время выполнения, мс")
    plt.title(f"Время выполнения, размер {max_size}×{max_size}, область {view}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "time_vs_threads.png", dpi=160)
    plt.close()

    plt.figure()
    for schedule in schedules:
        xs = sorted({t for (n, t, s) in values if n == max_size and s == schedule})
        baseline = values.get((max_size, 1, schedule))
        if baseline is None:
            continue
        ys = [baseline / values[(max_size, t, schedule)] for t in xs]
        plt.plot(xs, ys, marker="o", label=schedule)
    plt.plot([1, max(1, max(int(r["threads"]) for r in selected))],
             [1, max(int(r["threads"]) for r in selected)], linestyle="--", label="идеальное ускорение")
    plt.xlabel("Количество потоков")
    plt.ylabel("Ускорение S(T)")
    plt.title(f"Ускорение, размер {max_size}×{max_size}, область {view}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "speedup_vs_threads.png", dpi=160)
    plt.close()

    plt.figure()
    thread_counts = sorted({int(r["threads"]) for r in selected})
    for schedule in schedules:
        for threads in (1, 4, 8, 16):
            if threads not in thread_counts:
                continue
            xs = [n for n in sizes if (n, threads, schedule) in values]
            ys = [values[(n, threads, schedule)] for n in xs]
            plt.plot(xs, ys, marker="o", label=f"{schedule}, {threads} поток(а/ов)")
    plt.xlabel("Размер изображения (ширина и высота)")
    plt.ylabel("Время выполнения, мс")
    plt.title(f"Зависимость времени от размера задачи, область {view}")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "time_vs_size.png", dpi=160)
    plt.close()
    print(f"Figures saved in {out.resolve()}")


if __name__ == "__main__":
    main()
