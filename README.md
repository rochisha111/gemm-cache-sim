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

## Results (AMD Ryzen 7 7445HS, WSL2 Ubuntu, g++ -O3 -mavx2 -mfma -fopenmp)
```
N      impl          time(s)     GFLOPS      max_err
256    naive          0.0117       2.87     7.63e-06
256    reorder        0.0009      36.32     0.00e+00
256    blocked        0.0009      35.76     0.00e+00
256    avx2           0.0003     109.91     0.00e+00
256    avx2_omp       0.0061       5.47     0.00e+00
512    naive          0.2991       0.90     1.14e-05
512    reorder        0.0076      35.21     0.00e+00
512    blocked        0.0079      34.18     0.00e+00
512    avx2           0.0033      82.28     4.77e-05
512    avx2_omp       0.0012     222.10     4.77e-05
1024   naive          6.2186       0.35     2.29e-05
1024   reorder        0.0559      38.43     0.00e+00
1024   blocked        0.0775      27.72     0.00e+00
1024   avx2           0.0575      37.32     8.39e-05
1024   avx2_omp       0.0162     132.20     8.39e-05
```

**Note:** `avx2_omp` at N=256 is unstable on my machine (roughly 5 to 200 GFLOPS across runs); cause not yet confirmed, investigating. Numbers also vary run to run with the laptop power state, so ratios within one run are more meaningful than absolute values.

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
