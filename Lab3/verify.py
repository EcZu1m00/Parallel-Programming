#!/usr/bin/env python3
"""Check experiment CSV integrity and report failed runs."""
import csv
from pathlib import Path

path = Path("experiments.csv")
if not path.exists():
    raise SystemExit("experiments.csv not found")

with path.open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise SystemExit("No experiment rows yet. Run the MPI program first.")

failed = [row for row in rows if row["verification"] != "PASS"]
print(f"Rows: {len(rows)}; passed: {len(rows) - len(failed)}; failed: {len(failed)}")
for row in failed:
    print("FAILED:", row)
if failed:
    raise SystemExit(1)
