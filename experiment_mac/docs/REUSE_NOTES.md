# Course demo reuse notes

The instructor's OpenMP demos are used as teaching examples. The vector-search code is not copied from their PI or matrix-multiplication programs.

1. **OpenMP work sharing:** The `parallel` plus `for` structure in `omp_query` follows the loop work-sharing pattern in Week 5 Part 2, especially `03_pi_parallel_reduction.c`. Here, the loop iterations are independent query IDs.
2. **Thread-local partial results:** `omp_database` follows the course idea of one private partial result per worker followed by a merge, shown by manual PI in `01_pi_manual.c` and the reduction lessons. The search cannot use a scalar sum reduction. Each thread keeps its own top-10 list; the lists are merged with the same score and ID rule.
3. **SIMD:** The `omp simd` loop processes different candidate vectors in parallel within a dimension-tiled block. This SIMD loop is specific to the vector-search layout; the supplied demos do not contain this kernel.
4. **Scheduling:** The code uses `schedule(static)` for fixed-size scan work. The instructor's scheduling demo is acknowledged, but dynamic and guided schedules are not added because each vector receives the same dot-product work and dynamic scheduling would add another variable to the study.

Code comments containing **“Mamun reused - comment”** identify the reused OpenMP pattern. The package does not include the instructor ZIPs' virtual environment, prebuilt binaries, or unrelated demo executables.

## References to the provided class files

- `openmp-part-2.zip`: `01_pi_manual.c`, `03_pi_parallel_reduction.c`, and `04_scheduling.c`.
- `week5-openmp-part2.pdf`: thread work sharing, reduction, and scheduling lecture.
- `openmp_demo_part_1.zip`: basic parallel region and thread ID examples.
