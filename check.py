"""Offline acceptance check. No downloads and no changes to existing results."""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-v"], cwd=root, check=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "smoke.csv"
        subprocess.run([sys.executable, "train.py", "--smoke", "--device", "cpu",
                        "--output", str(path)], cwd=root, check=True)
        with path.open(encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        expected = {(name, n) for name in ("softmax", "elu") for n in (4, 8)}
        if len(rows) != len(expected) or {(r["method"], int(r["test_pairs"])) for r in rows} != expected:
            raise ValueError("Missing or duplicate baseline measurements")
        for row in rows:
            hits, total = int(row["correct"]), int(row["queries"])
            if total != 64 * int(row["test_pairs"]) or not 0 <= hits <= total or float(row["accuracy"]) != hits / total:
                raise ValueError(f"Inconsistent measurement: {row}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
