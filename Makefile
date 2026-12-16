CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -mavx2 -mfma -fopenmp -Wall -Wextra
GEMM_SRC = src/gemm.cpp src/bench.cpp
SIM_SRC  = src/cache_sim.cpp src/sim_main.cpp

all: bench sim

bench: $(GEMM_SRC) src/gemm.hpp
	$(CXX) $(CXXFLAGS) $(GEMM_SRC) -o bench

sim: $(SIM_SRC) src/cache_sim.hpp src/gemm.hpp
	$(CXX) $(CXXFLAGS) $(SIM_SRC) -o sim

# Optional: needs libopenblas-dev
bench_blas: $(GEMM_SRC) src/gemm.hpp
	$(CXX) $(CXXFLAGS) -DUSE_OPENBLAS $(GEMM_SRC) -o bench -lopenblas

run: bench sim
	mkdir -p results
	./bench 256 512 1024
	./sim 64 128 256 512
	./sim policy
	./sim assoc
	./sim tile

plots:
	python3 scripts/plot.py
	python3 scripts/plot_sim.py
	python3 scripts/plot_sweeps.py

clean:
	rm -f bench sim
