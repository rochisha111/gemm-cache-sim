# Project: Cache-Aware Matrix Multiplication Optimizer + Cache Simulator (C++, x86)

## One-line summary
Optimized single-precision matrix multiplication (SGEMM) from a naive baseline using cache blocking,
AVX2/FMA SIMD and OpenMP, and built a set-associative cache simulator to explain *why* each
optimization works by replaying the exact memory-access patterns through simulated L1/L2 caches.

## Problem
Matrix multiplication is the core operation of AI/ML and HPC. A textbook triple loop reaches
a tiny fraction of the CPU's peak because it ignores the memory hierarchy (caches) and SIMD hardware.
Goal: close that gap and understand the hardware reasons behind it.

## What I built
1. **GEMM library (C++17)** with five versions: naive (ijk), loop-reordered (ikj), cache-blocked,
   AVX2/FMA 4x16 register micro-kernel, and AVX2 + OpenMP multithreading.
2. **Benchmark harness** that verifies every version against a reference result and reports time and GFLOPS.
3. **Cache simulator** (configurable size / line size / associativity, true LRU, two-level L1+L2).
4. **Experiment modes:** `./sim policy` (LRU/FIFO/random), `./sim assoc` (associativity + line-size sweep), `./sim tile` (blocking tile-size sweep).
5. **Trace driver** that replays the memory accesses of naive, reorder and blocked GEMM through the simulator.
6. **Python scripts** for charts, and a `perf` script for real hardware counters to cross-check the simulator.

## Key technical ideas
- **Spatial locality:** naive ijk walks B down a column (stride N). Reordering to ikj makes the inner loop stride-1.
- **Temporal locality / tiling:** blocking reuses a tile while it is still in cache.
- **Register blocking + SIMD:** the micro-kernel holds a 4x16 tile of C in 8 YMM registers and does 8 FMAs per k-step.
- **Parallelism:** OpenMP splits independent row-blocks of C across cores.
- **Simulation:** LRU set-associative cache model (index = block mod sets, tag compare, evict LRU).

## Findings from the simulator (default 32 KB 8-way L1, 512 KB 8-way L2, 64 B lines)
- Naive: ~50% L1 miss rate once N >= 128 (every B access misses); reorder drops it to ~2%.
- At N = 512 reorder's L2 miss rate (of L1 misses) is ~100% because B (1 MB) exceeds L2;
  blocked cuts it to ~1.4%. Blocking helps once the working set exceeds a cache level.
- At N <= 256 blocked behaves like reorder because the tiles are as large as the matrix.
- **Replacement policy (8 KB L1, N=128, tiled 16x16x16 blocking):** RANDOM gave a lower L1 miss rate than LRU/FIFO
  here. This is a known effect: LRU is worst-case for cyclic access patterns larger than a set. Worth explaining
  in your own words and checking at other sizes.
- **Associativity / line size:** direct-mapped caches show clear conflict misses for reorder/blocked (6.6% vs 2.1%);
  doubling line size roughly halves the miss rate for stride-1 code (spatial locality), and does nothing for naive.
- **Tile sweep (N=256):** the best tile by total simulated misses was small (16x16x16), not the largest.
  The right tile depends on all three cache levels and the access pattern; use this to choose tiles and then
  verify with real runtime.
(Numbers are from a simulator with the above parameters; set your own CPU's values in `src/sim_main.cpp`.)

## Tech stack
C++17, AVX2/FMA intrinsics, OpenMP, Makefile, Python (matplotlib), Linux `perf`, OpenBLAS (comparison).

## Resume bullets (use ONLY what you have actually done, with YOUR numbers)
Stage 1 (after running and understanding the code):
- Implemented and benchmarked SGEMM in C++ in five versions (loop reordering, cache blocking, AVX2/FMA micro-kernel, OpenMP) with correctness checks; achieved __x__ speedup over naive at N=1024.
- Built a set-associative LRU cache simulator (L1/L2) and replayed GEMM access traces to show blocking reduces L2 miss rate from __%__ to __%__ at N=512.

- Extended the simulator with LRU/FIFO/random replacement and swept associativity, line size and blocking tile size to find where each optimisation pays off.

Add later, only when done:
- Cross-validated simulated miss rates against Linux `perf` hardware counters.
- Compared against OpenBLAS (reached __%__ of its throughput) and tuned tile sizes with an auto-tuning script.
- Added B-panel packing, improving throughput by __%__.
- Integrated the kernel into an MLP inference demo.

## Interview questions you must be able to answer
1. Why is naive ijk slow? (stride-N access to B, one new cache line per access.)
2. Why does ikj fix it? (stride-1, full use of each cache line, auto-vectorisation.)
3. What is cache blocking and how do you pick tile sizes? (fit tiles in L1/L2; tune.)
4. What does the AVX2 micro-kernel do each iteration? (2 loads of B, 4 broadcasts of A, 8 FMAs, 8 accumulator registers.)
5. How does a set-associative cache work? (block address -> set index + tag, LRU within set.)
6. Why did blocking not help at small N? (tiles larger than the matrix; working set already fits.)
7. Why can RANDOM replacement beat LRU in your policy sweep? (cyclic access larger than the set makes LRU evict exactly the line needed next.)
7b. How would you improve further? (pack A/B panels, larger micro-tile like 6x16, prefetching, tune per CPU.)
8. Simulator vs real hardware: what does the simulator ignore? (prefetchers, TLB, write-back/allocate details, out-of-order effects, shared caches.)

## Limitations (say these yourself in interviews)
- No packing of A/B panels; micro-kernel is 4x16 without prefetching, so far below vendor BLAS.
- Simulator models only loads/stores to a two-level LRU cache; no prefetcher, TLB or coherence.
- Simulated accesses are scalar; the AVX2 kernel is not traced.

## Provenance
The starter code was provided as a baseline. All extensions, measurements, tuning and analysis
(see the roadmap in README.md) are my own work.
