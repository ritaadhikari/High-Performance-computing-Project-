# Recorded evidence

`recorded_evidence.zip` holds 1655 original files plus an internal checksum
manifest. It includes the primary raw runs, weak-scaling runs, smoke records,
historical Mac results and power records, earlier MPI/checkpoint results, compiler
records, and historical audit outputs. No numeric records were edited.

From the repository root:

```bash
python3 restore_evidence.py
```

The script needs only Python 3.9+ standard-library modules. It restores original
paths and stops rather than overwriting changed files. Its archive paths are relative
to the repository root. Do not extract the archive into this `evidence/` folder.

The source code and current analysis summaries are outside the ZIP so they can be
read on GitHub. Historical binaries are included for byte-provenance checks, not as
portable executables. Rebuild in a separate working copy for your computer.
