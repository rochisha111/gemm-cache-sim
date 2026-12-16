#pragma once
#include <cstddef>

// All kernels compute C = A * B for row-major float matrices.
// A: MxK, B: KxN, C: MxN. C is overwritten.
using GemmFn = void (*)(const float*, const float*, float*, int M, int N, int K);

void gemm_naive(const float* A, const float* B, float* C, int M, int N, int K);      // v1: ijk
void gemm_reorder(const float* A, const float* B, float* C, int M, int N, int K);    // v2: ikj (stride-1 inner loop)
void gemm_blocked(const float* A, const float* B, float* C, int M, int N, int K);    // v3: cache blocking
void gemm_avx2(const float* A, const float* B, float* C, int M, int N, int K);       // v4: blocking + AVX2/FMA 4x16 micro-kernel
void gemm_avx2_omp(const float* A, const float* B, float* C, int M, int N, int K);   // v5: v4 + OpenMP

// Cache-blocking tile sizes for gemm_blocked (shared with the cache simulator
// so the simulated access pattern is identical to the real code).
constexpr int BM = 64, BN = 256, BK = 128;
