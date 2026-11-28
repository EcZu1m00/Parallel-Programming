import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SIZES = [200, 400, 800, 1200, 1600, 2000]

def read_matrix(path, n):
    data = np.loadtxt(path, dtype=np.int64)
    if data.shape != (n, n):
        raise ValueError(f"{path}: expected {(n, n)}, got {data.shape}")
    return data

def main():
    csv_path = ROOT / "experiments.csv"
    if not csv_path.exists():
        raise SystemExit("experiments.csv not found. Run the CUDA program first.")

    total = passed = failed = 0
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        n = int(row["size"])
        bx, by = int(row["block_x"]), int(row["block_y"])
        a = read_matrix(ROOT / "data" / f"matrixA_{n}.txt", n)
        b = read_matrix(ROOT / "data" / f"matrixB_{n}.txt", n)
        actual = read_matrix(
            ROOT / "results" / f"result_{n}_block_{bx}x{by}.txt", n
        )
        expected = a @ b
        ok = np.array_equal(actual, expected)
        total += 1
        passed += int(ok)
        failed += int(not ok)
        print(f"N={n:4d}, block={bx:2d}x{by:<2d}: {'PASS' if ok else 'FAIL'}")

    print(f"\nTotal: {total}; passed: {passed}; failed: {failed}")
    print("VERIFICATION: " + ("PASSED" if failed == 0 else "FAILED"))
    if failed:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
