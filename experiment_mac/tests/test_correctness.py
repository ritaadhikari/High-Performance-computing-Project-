#!/usr/bin/env python3
"""Small exact-result checks for all Part 2 methods."""
import json
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCALAR = ROOT / "build" / "parallel_search_scalar"
SIMD = ROOT / "build" / "parallel_search_simd"
METHODS = {
    "row": SCALAR,
    "dim_tile": SCALAR,
    "omp_query": SCALAR,
    "omp_database": SCALAR,
    "simd_tile": SIMD,
    "omp_query_simd": SIMD,
    "omp_database_simd": SIMD,
}

cases = [
    # odd dimension, non-divisible database length, and short last tile
    {"n": 1031, "d": 33, "q": 5, "b": 16, "fixture": "random"},
    {"n": 257, "d": 17, "q": 3, "b": 64, "fixture": "ties"},
    {"n": 129, "d": 65, "q": 4, "b": 16, "fixture": "signed"},
]
count = 0
for case in cases:
    for method, binary in METHODS.items():
        for threads in (1, 2, 4):
            cmd = [str(binary), "--method", method, "--n", str(case["n"]),
                   "--d", str(case["d"]), "--q", str(case["q"]), "--b", str(case["b"]),
                   "--threads", str(threads), "--seed", "42", "--reps", "3",
                   "--min-ms", "1", "--fixture", case["fixture"]]
            env = {"OMP_DYNAMIC": "FALSE", "OMP_NUM_THREADS": str(threads)}
            import os
            merged = os.environ.copy(); merged.update(env)
            result = subprocess.run(cmd, check=True, capture_output=True, text=True, env=merged)
            report = json.loads(result.stdout)
            assert report["status"] == "PASS", (case, method, threads, report)
            assert report["threads_actual"] >= 1
            count += 1
print(f"PASS: {count} method/case/thread exact top-10 checks")
