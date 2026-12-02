CXX ?= g++
UNAME_S := $(shell uname -s)
BASE = -std=c++17 -O3 -Wall -Wextra -Wpedantic -ffp-contract=off
SCALAR_FLAGS = -fno-tree-loop-vectorize -fno-tree-slp-vectorize

ifeq ($(UNAME_S),Darwin)
OMP_FLAGS = -fopenmp -isysroot $(SDKROOT) -I$(CONDA_PREFIX)/include
OMP_LIBS = -L$(CONDA_PREFIX)/lib -Wl,-rpath,$(CONDA_PREFIX)/lib
SCALAR_FLAGS = -fno-vectorize -fno-slp-vectorize
else
OMP_FLAGS = -fopenmp
OMP_LIBS =
SCALAR_FLAGS = -fno-tree-loop-vectorize -fno-tree-slp-vectorize
endif

.PHONY: all test clean info
all: build/parallel_search_scalar build/parallel_search_simd

build:
	mkdir -p build

build/parallel_search_scalar: src/parallel_search.cpp Makefile | build
	$(CXX) $(BASE) $(OMP_FLAGS) $(SCALAR_FLAGS) -DSEARCH_ENABLE_SIMD=0 $< -o $@ $(OMP_LIBS)
	$(CXX) --version > build/compiler.txt
	printf '%s\n' '$(CXX) $(BASE) $(OMP_FLAGS) $(SCALAR_FLAGS) -DSEARCH_ENABLE_SIMD=0' > build/scalar_flags.txt

build/parallel_search_simd: src/parallel_search.cpp Makefile | build
	$(CXX) $(BASE) $(OMP_FLAGS) $(SCALAR_FLAGS) -DSEARCH_ENABLE_SIMD=1 $< -o $@ $(OMP_LIBS)
	printf '%s\n' '$(CXX) $(BASE) $(OMP_FLAGS) $(SCALAR_FLAGS) -DSEARCH_ENABLE_SIMD=1' > build/simd_flags.txt

info:
	@echo "System: $(UNAME_S)"
	@echo "C++ compiler: $(CXX)"
	@echo "OpenMP flags: $(OMP_FLAGS) $(OMP_LIBS)"

# FAST checks validate every method on random data, tied scores, signed scores, and a short final block.
test: all
	python3 tests/test_correctness.py

clean:
	python3 -c 'import pathlib,shutil; p=pathlib.Path("build"); shutil.rmtree(p) if p.exists() else None'
