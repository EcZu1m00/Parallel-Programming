#!/usr/bin/env bash
set -euo pipefail

SIZES=(200 400 800 1200 1600 2000)
PROCESSES=(1 2 4 8)
REPETITIONS="${REPETITIONS:-3}"

: > experiments.csv
echo "size,processes,repetitions,time_seconds,verification" >> experiments.csv

for n in "${SIZES[@]}"; do
  for p in "${PROCESSES[@]}"; do
    echo "Running N=${n}, processes=${p}"
    mpirun -np "$p" ./matrix_mpi "$n" "$REPETITIONS"
  done
done

python3 verify.py
python3 plot.py
