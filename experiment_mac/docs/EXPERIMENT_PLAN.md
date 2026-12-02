# Part 2 experiment plan

## Question

When should exact vector search parallelize over queries, when should it divide the database among threads, and does SIMD over candidates improve the dimension-tiled method?

## Hypotheses to test

- With a large query batch, query parallelism can keep more threads busy because each query is independent.
- With one query, query parallelism has only one query to assign. Database parallelism can still divide the vector scan among threads, but it must merge thread-local top-10 lists.
- The dimension-tiled layout places values for multiple candidates next to each other for a fixed dimension. An explicit SIMD loop can calculate several candidate scores at once.
- Thread count, database size, dimension, query count, and block size may change which method is fastest. The experiment will report the results instead of assuming the hypotheses are true.

## Fixed comparison

The experiment reuses the same 16 settings, $k=10$, seeds 42 and 123, and block/query parameters as Part 1. It tests thread counts 1, 2, 4, 6, 8, and 10. The serial methods run with one thread. Every full session uses seven timing windows for each job. Three sessions give three independent reruns for each seed and setting.

A timing window targets at least 50 ms of repeated search work. Input generation, validation, memory allocation, and dimension-tile construction are outside search time. The tile-construction time is recorded separately. Every search method must return the same ordered top-10 IDs and scores as the scalar row reference before and after timing.

## Comparisons

- `omp_query` against `row`: OpenMP query parallelism without SIMD.
- `omp_database` against `row`: OpenMP database parallelism without SIMD.
- `simd_tile` against `dim_tile`: SIMD effect with one thread and the same dimension-tiled layout.
- `omp_query_simd` against `simd_tile`: added query parallelism for the SIMD layout.
- `omp_database_simd` against `simd_tile`: added database parallelism for the SIMD layout.
- Each OpenMP method at 2–10 threads against its own 1-thread result: scaling and parallel efficiency.

## Metrics

- Median search time per query batch.
- Interquartile range across six session-seed medians.
- Query throughput, $Q/T$.
- Speedup over the single-thread scalar row baseline.
- Scaling speedup over the same method at one thread.
- Parallel efficiency, scaling speedup divided by thread count.
- Layout construction time, reported separately from search time.
- Exact top-10 validation status.

Cache misses, cache hit rate, and DRAM bandwidth are not measured by this package. Do not explain a speedup by claiming fewer cache misses.

## Operating conditions

Run all three sessions on the same Mac, with power connected, the same compiler flags, no overlapping benchmark process, and no heavy background task. The operating system chooses core placement. The M4 has performance and efficiency cores; the report must state that placement was not pinned. If the context snapshots show a different power condition or setup, stop before combining the sessions.
