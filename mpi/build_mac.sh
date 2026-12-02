#!/bin/bash
# Optional Mac build using an already working user-space Clang/OpenMP environment.
# This helper has not been validated on Apple hardware in the final Linux run.
set -euo pipefail
cd "$(dirname "$0")"
: "${CONDA_PREFIX:?Activate the existing hoc-openmp Conda environment first.}"
: "${SDKROOT:?Set SDKROOT to the existing Command Line Tools SDK.}"
: "${CXX:?Set CXX to the compiler that already passed the OpenMP test.}"
if [[ "$(uname -s)" != "Darwin" ]]; then
  printf '%s\n' 'This helper is for macOS. On Linux use make -B all.' >&2
  exit 1
fi
if [[ ! -x "$CXX" || ! -d "$SDKROOT" ]]; then
  printf '%s\n' 'Compiler or SDK path is missing. No build was attempted.' >&2
  exit 1
fi
mkdir -p build
flags=(-std=c++17 -O3 -Wall -Wextra -Wpedantic -ffp-contract=off -fopenmp -dynamiclib -fPIC -isysroot "$SDKROOT" -I"$CONDA_PREFIX/include" -L"$CONDA_PREFIX/lib" -Wl,-rpath,"$CONDA_PREFIX/lib")
"$CXX" "${flags[@]}" -fno-vectorize -fno-slp-vectorize -DSEARCH_ENABLE_SIMD=0 src/local_kernel.cpp -o build/libhoc_scalar.so
"$CXX" "${flags[@]}" -DSEARCH_ENABLE_SIMD=1 -Rpass=loop-vectorize -Rpass-missed=loop-vectorize src/local_kernel.cpp -o build/libhoc_simd.so 2>build/vectorization.txt
"$CXX" --version >build/compiler.txt
printf '%q ' "$CXX" "${flags[@]}" >build/mac_flags.txt
printf '\n%s\n' 'scalar: no automatic vectorization, SEARCH_ENABLE_SIMD=0' 'simd: automatic vectorization allowed, SEARCH_ENABLE_SIMD=1' >>build/mac_flags.txt
printf '%s\n' 'Built Mac libraries. Next verify MPI/Python dependencies and run the small direct test.'
