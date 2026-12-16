# GEMM Optimization + Cache Simulator (C++, x86)

See `PROJECT_DESCRIPTION.md` for the full write-up.

Single-precision matrix multiply (`C = A * B`, row-major) implemented in five
progressively optimized versions in C++, with a benchmark harness that checks
correctness and reports GFLOPS.

| Version | File / function | Idea |
|---|---|---|
| v1 `naive` | `gemm_naive` | textbook ijk loops; B accessed down a column (cache-hostile) |
| v2 `reorder` | `gemm_reorder` | ikj order -> stride-1 inner loop, compiler auto-vectorises |
| v3 `blocked` | `gemm_blocked` | tiling so tiles stay in L1/L2 |
| v4 `avx2` | `gemm_avx2` | blocking + hand-written AVX2/FMA 4x16 register micro-kernel |
| v5 `avx2_omp` | `gemm_avx2_omp` | v4 + OpenMP over row blocks |

## Build and run
```bash
make            # needs g++ with AVX2/FMA + OpenMP
make run        # GEMM benchmark (256 512 1024) + cache simulator (64..512)
make plots      # -> results/gflops.png, results/sim_l1_miss.png
# optional: compare with OpenBLAS
sudo apt install libopenblas-dev && make bench_blas && ./bench 256 512 1024
# optional: hardware counters
scripts/perf_stat.sh 1024
```

## Results (my machine: FILL IN CPU model, cores, compiler)
AMD Ryzen 7 7445HS, WSL2 Ubuntu, g++ -O3 -mavx2 -mfma -fopenmp
Paste your own table from `./bench` here. Do not copy numbers from anyone else.

## What I learned / analysis  (TODO: write this yourself; it is the most valuable part)
- [ ] Why is naive so much slower than reorder? (cache lines, stride)
- [ ] Why does blocking help little at small N but more at large N?
- [ ] What limits the AVX2 kernel? (no packing of B, strided loads, tile size)
- [ ] How does OpenMP scale with cores?
- [ ] perf counters: L1/L2 miss rate for each version
- [ ] How close to OpenBLAS, and why the gap?

## Cache simulator
`./sim [N...]` replays naive/reorder/blocked access patterns through a simulated L1 (32KB, 8-way) + L2 (512KB, 8-way) LRU cache. Edit cache parameters in `src/sim_main.cpp` to match your CPU (`lscpu` shows cache sizes).

### Experiments
```
./sim policy   # LRU vs FIFO vs RANDOM         -> results/sim_policy.csv
./sim assoc    # associativity + line size     -> results/sim_assoc.csv
./sim tile     # blocking tile sizes           -> results/sim_tile.csv
make plots     # charts in results/
```
My own observations (write these yourself after running on your CPU):
- [ ] Which tile size minimised misses, and does it also run fastest in `./bench`?
- [ ] Why does RANDOM sometimes beat LRU?
- [ ] Simulated vs `perf` miss rates

## Roadmap
- [x] naive, reorder, blocked, AVX2 micro-kernel, OpenMP, correctness checks
- [x] cache simulator + GEMM traces, replacement-policy / associativity / tile sweeps
- [ ] compare simulated vs real (`perf`) miss rates
- [ ] perf counter analysis
- [ ] OpenBLAS/MKL comparison
- [ ] tune block sizes for my CPU's cache sizes
- [ ] pack A/B panels (the biggest missing optimization)
- [ ] roofline plot
- [ ] use GEMM inside a small MLP inference demo
