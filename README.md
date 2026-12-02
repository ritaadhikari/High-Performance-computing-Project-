# Adaptive Cross-Layer Optimization of Vector Similarity Search for AI Retrieval Workloads

**Rita Adhikari · CSCI 7585 · Augusta University**

This project studies exact top-10 vector search using data layouts, explicit SIMD,
OpenMP threads, MPI processes, and a measured cost model that selects an execution
configuration. It includes source code, fixed workloads, the public data subset,
recorded results, analysis scripts, and the current paper.

## Read the report

- [Final project report — 11 pages](HOC_Final_Project_Report.pdf)
- [Editable LaTeX](overleaf/main.tex)
- [Overleaf upload ZIP](Overleaf_Project.zip)
- [Measured scope and remaining work](docs/PROJECT_STATUS.md)
- [Files and evidence](docs/CONTENTS.md)

## Main code

| Path | Contents |
| --- | --- |
| `revision/src/kernel.cpp` | Row/tile layouts, scalar/SIMD kernels, OpenMP search |
| `revision/scripts/selector.py` | Cost-based choice of layout, SIMD, thread division, and MPI resources |
| `revision/scripts/design.py` | Fourteen candidates; sixteen training and ten held-out workloads |
| `revision/scripts/worker.py` | MPI execution and phase measurements |
| `revision/scripts/run_suite.py` | Repeated experiment schedule |
| `revision/scripts/analyze.py` | Model fitting and result analysis |
| `revision/scripts/test_kernel.py`, `test_mpi.py` | Correctness checks |
| `revision/results/analysis/` | Submitted tables, summary, prediction errors, and fitted model |
| `revision/data/` | SIFT prefix and source/hash metadata |
| `experiment_mac/` | Earlier Mac OpenMP implementation, tests, and controlled-rerun inputs |
| `mpi/` | Earlier MPI/checkpoint implementation and tests |
| `audit/` | Historical analysis scripts; see its README before using them |
| `evidence/recorded_evidence.zip` | Unchanged raw runs, launch logs, metadata, and historical build records |

## Verify and restore the submitted evidence

Run these commands from the repository root. They need Python 3.9 or newer and
only its standard library; they do not install anything or run benchmarks.

```bash
python3 check_package.py
python3 restore_evidence.py
```

`check_package.py` checks the files against `SHA256SUMS`. The evidence ZIP is included
in that check. `restore_evidence.py` also checks every archived file and restores
the original relative paths. It refuses to overwrite an existing different file.
Raw runs are archived to keep the GitHub browser upload below 100 files. They are
included in this repository, not omitted from the submission.

After restoring, a reader with NumPy available can check the recorded primary data:

```bash
python3 revision/scripts/audit_revision.py
```

This checks 2,184 prototype records, 312 Faiss records, exactness flags, source
identity, phase accounting, and selector consistency. It does not rerun timing.
The historical MPI evidence can be checked separately with:

```bash
python3 audit/check_recorded_evidence.py
```

Run evidence checks before rebuilding: rebuilding replaces recorded build files.
For new experiments, use a separate copy and new output names.

## Build and reproduce

Full requirements and commands are in
[revision/README_REPRODUCE.md](revision/README_REPRODUCE.md).
The adaptive suite needs a C++17/OpenMP compiler, Python, NumPy, SciPy, Matplotlib,
mpi4py, an MPI runtime, and Faiss CPU. Recorded package versions describe the measured
Linux environment, not a cross-platform lock file.

After restoring the evidence and providing the dependencies:

```bash
python3 revision/scripts/build.py
python3 revision/scripts/test_kernel.py
mpirun --bind-to none -n 1 python3 revision/scripts/test_mpi.py
mpirun --bind-to none -n 2 python3 revision/scripts/test_mpi.py
mpirun --bind-to none -n 4 python3 revision/scripts/test_mpi.py
python3 revision/scripts/run_suite.py --quick --sessions 1 --output my_smoke
```

The submitted Linux binaries are retained inside the evidence archive only as
historical records, including hash-check inputs. Rebuild for the target computer.
The measured Linux model is not calibrated for an Apple M4.

The separate Mac protocol is in
[revision/README_MAC_NEXT_STEPS.md](revision/README_MAC_NEXT_STEPS.md).
Its original folder name is an example; use the actual path of this repository.
It uses the existing user-space Conda compiler and Make. No administrator command
is needed by that runner.

## What the report supports

The primary measurements are from one Linux host: 2,184 prototype records, 312 Faiss
comparisons, and 18 additional weak-scaling records. All primary prototype records
pass the supplied exact top-10 checks. The paper reports the selector's successes
and prediction errors and compares it with a static choice and Faiss.

The older Mac results remain historical evidence. A controlled AC-power Mac rerun
and MPI runs across physical computers are still pending in the supplied report.
CUDA is not implemented. No measured cache-miss reduction is claimed.

## Rebuild the paper

Upload `Overleaf_Project.zip` to Overleaf as a new project. Choose `main.tex` and
pdfLaTeX. All five figure PDFs, twelve table/number include files, and IEEEtran are
included. The same files are visible under `overleaf/`. The submitted PDF is the
unchanged current report from the supplied project archive.

## Attribution

Course-pattern reuse comments remain in the original code. See
`experiment_mac/docs/REUSE_NOTES.md`. The included IEEEtran class retains its license
header. SIFT data sources and hashes are in `revision/data/sift_metadata.json`.
This packaging step does not add a new license for third-party materials.

Repository: https://github.com/ritaadhikari/High-Performance-computing-Project-
