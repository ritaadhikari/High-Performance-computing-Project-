CXX = g++
BASE = -std=c++17 -O3 -Wall -Wextra -Wpedantic -ffp-contract=off -fopenmp -shared -fPIC
all: build/libhoc_scalar.so build/libhoc_simd.so
build/libhoc_scalar.so: src/local_kernel.cpp ../experiment_mac/src/parallel_search.cpp
	mkdir -p build
	$(CXX) $(BASE) -fno-tree-loop-vectorize -fno-tree-slp-vectorize -DSEARCH_ENABLE_SIMD=0 $< -o $@
build/libhoc_simd.so: src/local_kernel.cpp ../experiment_mac/src/parallel_search.cpp
	mkdir -p build
	$(CXX) $(BASE) -DSEARCH_ENABLE_SIMD=1 -fopt-info-vec-optimized=build/vectorization.txt $< -o $@
	$(CXX) --version > build/compiler.txt
	printf '%s\n' '$(CXX) $(BASE)' 'scalar: -fno-tree-loop-vectorize -fno-tree-slp-vectorize -DSEARCH_ENABLE_SIMD=0' 'simd: -DSEARCH_ENABLE_SIMD=1 (automatic vectorization allowed)' > build/flags.txt
check: all
	python3 scripts/validate.py
