# Submission contents

The source archive was `HOC_Final_Project_Complete (2).zip`.
The original 1,778-entry checksum manifest passed before filtering.

## Preserved

- The current 11-page PDF, its complete Overleaf ZIP, and visible LaTeX sources.
- All C++ kernels and Python scripts from `revision/`, `experiment_mac/`, `mpi/`, and `audit/`.
- Workload configuration, dependencies, tests, attribution comments, and public-data provenance.
- Submitted analysis summaries and model files as ordinary GitHub files.
- All raw measurement records, power/environment records, launch logs, historical
  audits, and original recorded build artifacts inside `evidence/recorded_evidence.zip`.

The evidence archive contains **1655 unchanged original files**. Use
`python3 restore_evidence.py` to recreate their original paths. The archive's own
manifest checks every file. Working build folders do not need to be uploaded separately.
Recorded binary artifacts are retained because an earlier provenance checker verifies
their hashes; rebuild before running on another machine.

## Left in the original archive only

- Earlier submitted proposal and Part 1/Part 2 PDFs.
- The pre-revision report, tables, figures, and annotated review source.
- Superseded Mac report/proposal templates and old submission/rubric guides.
- Old top-level guides and checksum lists replaced by this package's README and manifest.

Those files remain in the user's original ZIP. They are not needed to reproduce the
current paper. No measurement data were discarded. The current report was not rewritten.
The Overleaf ZIP is kept intentionally as a convenient import file; the editable
sources are also available as normal files.

## Integrity

`SHA256SUMS` describes this filtered repository, not the previous full package.
Run `python3 check_package.py` before editing. Changes from new runs can change hashes;
keep the submitted copy separate from new experimental work.
