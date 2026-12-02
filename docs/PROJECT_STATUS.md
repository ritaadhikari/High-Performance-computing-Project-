# Scope of the submitted project

This note describes the supplied report and evidence. Packaging did not run new
performance experiments or change the paper's results.

## Implemented and included

- Exact top-10 search with row and tiled layouts.
- Scalar and explicit SIMD variants, OpenMP threads, and MPI processes.
- A measured phase-cost model and a selector over fourteen configurations.
- Sixteen training settings and ten held-out settings.
- Controlled layout/SIMD comparisons, preparation costs, phase timings, and variability.
- A public SIFT prefix and Faiss comparisons.
- Earlier application-checkpoint code and whole-job interruption/restart tests.
- Source code, configuration, data provenance, raw evidence, analysis, and LaTeX.

## Limits stated in the report

- The primary revised measurements are on one Linux host. Several MPI processes
  on that host are not measurements across physical computers.
- The supplied older Mac metadata have mixed power conditions. Those runs are
  preserved as historical evidence, not used as the report's headline results.
- The controlled AC-power Mac rerun and physical multi-node runs remain pending.
- No CUDA implementation or measured hardware cache-miss counts are supplied.
- The selector does not show a median improvement over the training-selected static
  choice at eight reuses; Faiss is faster in most held-out warm-search cases.

The code for the outstanding Mac and cluster experiments is included. Its presence
does not mean those measurements have been completed.
