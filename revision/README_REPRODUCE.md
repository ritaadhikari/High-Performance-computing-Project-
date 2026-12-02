# Reproduce the new revision

The supplied results were measured on one Linux host. The paper distinguishes them from the original Mac evidence. This is a controlled prototype study, not a full vector database.

## Dependencies

- C++17 compiler with OpenMP; GCC on Linux or your existing Conda Clang/libomp on Mac.
- Python, NumPy, SciPy, Matplotlib, mpi4py, an MPI launcher/runtime, and Faiss CPU.
- The recorded package versions are in `requirements-recorded.txt`. They describe the measured Linux environment; they are not guaranteed to resolve unchanged on every operating system.

The SIFT prefix is already in `data/sift_prefix.npz`; no download is needed. `get_public_data.py` reproduces the fixed byte prefixes and their source metadata if needed.

## Build and test

From the full package root (`HOC_Final_Project`):

```bash
python3 revision/scripts/build.py
python3 revision/scripts/test_kernel.py
mpirun --bind-to none -n 1 python3 revision/scripts/test_mpi.py
mpirun --bind-to none -n 2 python3 revision/scripts/test_mpi.py
mpirun --bind-to none -n 4 python3 revision/scripts/test_mpi.py
```

Expected: 576 local checks and 288 checks at each MPI size. The MPI check has an independent NumPy reference, including empty partitions. On a managed Linux container, local transport options may be needed; `run_suite.py` sets the recorded local Open MPI options. On a normal user-owned computer, do not use root or administrator commands.

## Rerun performance without overwriting the supplied evidence

Use a new output name:

```bash
python3 revision/scripts/run_suite.py --quick --sessions 1 --output my_smoke
python3 revision/scripts/run_suite.py --sessions 3 --output my_controlled
python3 revision/scripts/weak_scaling.py --output my_weak
python3 revision/scripts/analyze.py --input my_controlled --output my_analysis
```

The full primary design is 468 launch blocks and 2,496 records (2,184 prototype + 312 Faiss). There are 26 workloads: 16 training and 10 held out. The weak run has 18 records. Do not run performance experiments concurrently. Use consistent power and quiet background conditions. Read `README_MAC_NEXT_STEPS.md` for the Mac-specific protocol before measuring on M4.

The runner preserves existing result files and skips them when resuming. A fresh experiment must use a fresh output name. Do not mix source versions or machines in one output directory. The sample binary shipped in `build/` is Linux-only.

## Use the calibrated selector

For the supplied Linux model:

```bash
python3 revision/scripts/selector.py --case test2 --reuse 8
python3 revision/scripts/selector.py --case test2 --reuse 8 --run
```

The second command launches the selected method and verifies it. It runs a benchmark with repeated timing windows, not an online request service. It prints launcher wall time separately from the phase-model prediction. Do not compare launcher wall time with one modeled batch.

For your recalibrated model:

```bash
python3 revision/scripts/selector.py --model revision/results/my_analysis/selector_model.json --case test2 --reuse 8
```

`--max-workers` and `--max-processes` restrict choices. The default budget is four workers. `--cached` means the candidate's prepared state is assumed already available; it does not model migration from another live process layout.

## Analyze the supplied measurements and verify the current paper

```bash
python3 revision/scripts/audit_revision.py
```

This checks completeness, exactness flags, source identity, phase sums, all six samples, the training/test split, and equivalence of the fast decision path to the full phase model. It does not rerun timing.

`analyze.py` regenerates numerical results from the raw records. It also measures decision overhead again, so those few microseconds can change. Preserve the supplied analysis as the submitted record. `make_paper_assets.py` builds the current paper tables/figures from `results/analysis/` and `results/linux_weak/`. To build a new paper from a rerun, deliberately update those input paths or copy the new analysis in a separate working copy; do not silently merge results.

## Timers and limits

- Three windows per configuration; each window averages repeated batches for at least 10 ms. Two seeds and three sessions give six job medians per setting.
- Setup is initial distribution plus construction. Layout is a measured part of construction.
- Search is the root path: broadcast, local work, gather/wait, merge, wrapper. Phase sums are checked per window.
- Gather includes waiting. Phase medians are computed separately and may not add exactly to the median total.
- Exact prototype verification means identical global IDs and score bits to the scalar order. Faiss's separate observed top-ten overlap is 100%; score-bit equality is not claimed.
- Reuse totals are arithmetic projections from measured setup and warm search, not separately timed streams of new queries.
- The model is fitted separately per configuration/metric. It is not a universal CPU or network model.
- All supplied MPI results are one-host results. The pending physical-node instructions are in `README_CLUSTER.md`.
