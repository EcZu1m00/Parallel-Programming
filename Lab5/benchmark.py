#!/usr/bin/env python3
"""Run repeatable Mandelbrot benchmarks and save raw observations to CSV."""
import argparse
import csv
import os
import platform
import re
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXECUTABLE = ROOT / ("mandelbrot.exe" if os.name == "nt" else "mandelbrot")


def parse_output(line):
    values = dict(re.findall(r"(\w+)=([^ ]+)", line))
    values["thread_times_ms"] = values.pop("thread_ms", "")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[512, 768, 1024, 1280, 1536, 1792, 2048])
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7, 8])
    parser.add_argument("--views", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--output", default=str(ROOT / "results" / "results.csv"))
    args = parser.parse_args()

    if not EXECUTABLE.exists():
        raise SystemExit("Executable not found. Run `make` first (or compile main.cpp with a C++17 compiler).")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    configs = [(v, n, t, s) for v in args.views for n in args.sizes
               for t in args.threads for s in ("block", "cyclic")]
    total = len(configs) * args.repeats
    run_index = 0
    for view, size, threads, schedule in configs:
        samples = []
        last = None
        for _ in range(args.repeats):
            run_index += 1
            command = [str(EXECUTABLE), str(size), str(threads), schedule,
                       str(view), str(args.iterations)]
            completed = subprocess.run(command, check=True, capture_output=True, text=True)
            last = parse_output(completed.stdout.strip())
            samples.append(float(last["elapsed_ms"]))
            print(f"[{run_index}/{total}] view={view} size={size} threads={threads} "
                  f"{schedule}: {samples[-1]:.3f} ms", flush=True)
        rows.append({
            "view": view, "size": size, "threads": threads, "schedule": schedule,
            "repeats": args.repeats, "median_ms": statistics.median(samples),
            "min_ms": min(samples), "max_ms": max(samples),
            "checksum": last["checksum"], "thread_times_ms": last["thread_times_ms"],
        })

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} benchmark rows to {output}")
    print(f"Platform: {platform.platform()} | Processor: {platform.processor() or 'not reported'}")
    print(f"Python: {platform.python_version()} | Repeats: {args.repeats}")


if __name__ == "__main__":
    main()
