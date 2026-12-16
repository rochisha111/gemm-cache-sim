#include "gemm.hpp"
#include <algorithm>
#include <cstring>
#include <immintrin.h>

// ---------------------------------------------------------------------------
// v1: naive ijk. The inner loop walks B down a column (stride N floats),
// so almost every access to B touches a new cache line -> cache-hostile.
// ---------------------------------------------------------------------------
void gemm_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            float s = 0.f;
            for (int k = 0; k < K; ++k) s += A[(size_t)i * K + k] * B[(size_t)k * N + j];
            C[(size_t)i * N + j] = s;
        }
}

// ---------------------------------------------------------------------------
// v2: ikj loop order. Inner loop now streams B and C rows with stride 1,
// so cache lines are fully used and the compiler can auto-vectorise.
// ---------------------------------------------------------------------------
void gemm_reorder(const float* A, const float* B, float* C, int M, int N, int K) {
    std::memset(C, 0, sizeof(float) * (size_t)M * N);
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k) {
            const float a = A[(size_t)i * K + k];
            for (int j = 0; j < N; ++j) C[(size_t)i * N + j] += a * B[(size_t)k * N + j];
        }
}

// ---------------------------------------------------------------------------
// v3: cache blocking (tiling). Work on BM x BK of A and BK x BN of B so that
// the tiles stay resident in L1/L2 while they are reused.
// Tune BM/BN/BK for your CPU's cache sizes (see README).
// ---------------------------------------------------------------------------

void gemm_blocked(const float* A, const float* B, float* C, int M, int N, int K) {
    std::memset(C, 0, sizeof(float) * (size_t)M * N);
    for (int jj = 0; jj < N; jj += BN)
        for (int kk = 0; kk < K; kk += BK)
            for (int ii = 0; ii < M; ii += BM) {
                const int iMax = std::min(ii + BM, M), kMax = std::min(kk + BK, K), jMax = std::min(jj + BN, N);
                for (int i = ii; i < iMax; ++i)
                    for (int k = kk; k < kMax; ++k) {
                        const float a = A[(size_t)i * K + k];
                        for (int j = jj; j < jMax; ++j) C[(size_t)i * N + j] += a * B[(size_t)k * N + j];
                    }
            }
}

// ---------------------------------------------------------------------------
// v4: AVX2 + FMA micro-kernel. Computes a 4x16 tile of C entirely in 8 YMM
// registers (4 rows x 2 vectors of 8 floats), looping over kc.
// Each iteration: 2 vector loads of B, 4 broadcasts of A, 8 FMAs.
// ---------------------------------------------------------------------------
static inline void micro_4x16(int kc, const float* A, int lda, const float* B, int ldb, float* C, int ldc) {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    for (int p = 0; p < kc; ++p) {
        const __m256 b0 = _mm256_loadu_ps(B + (size_t)p * ldb);
        const __m256 b1 = _mm256_loadu_ps(B + (size_t)p * ldb + 8);
        __m256 a;
        a = _mm256_broadcast_ss(A + 0 * (size_t)lda + p); c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
        a = _mm256_broadcast_ss(A + 1 * (size_t)lda + p); c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
        a = _mm256_broadcast_ss(A + 2 * (size_t)lda + p); c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
        a = _mm256_broadcast_ss(A + 3 * (size_t)lda + p); c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
    }
    auto acc = [&](float* c, __m256 v0, __m256 v1) {
        _mm256_storeu_ps(c,     _mm256_add_ps(_mm256_loadu_ps(c),     v0));
        _mm256_storeu_ps(c + 8, _mm256_add_ps(_mm256_loadu_ps(c + 8), v1));
    };
    acc(C + 0 * (size_t)ldc, c00, c01);
    acc(C + 1 * (size_t)ldc, c10, c11);
    acc(C + 2 * (size_t)ldc, c20, c21);
    acc(C + 3 * (size_t)ldc, c30, c31);
}

constexpr int MC = 64, NC = 256, KC = 256;

// Handles the (blocked) main region with the micro-kernel; ic range given so OpenMP can split it.
static void avx2_main(const float* A, const float* B, float* C, int N, int K, int Mmain, int Nmain, bool omp) {
    for (int jc = 0; jc < Nmain; jc += NC) {
        const int nc = std::min(NC, Nmain - jc);
        for (int pc = 0; pc < K; pc += KC) {
            const int kc = std::min(KC, K - pc);
            if (omp) {
                #pragma omp parallel for schedule(static)
                for (int ic = 0; ic < Mmain; ic += MC) {
                    const int mc = std::min(MC, Mmain - ic);
                    for (int jr = 0; jr < nc; jr += 16)
                        for (int ir = 0; ir < mc; ir += 4)
                            micro_4x16(kc, A + (size_t)(ic + ir) * K + pc, K, B + (size_t)pc * N + jc + jr, N,
                                       C + (size_t)(ic + ir) * N + jc + jr, N);
                }
            } else {
                for (int ic = 0; ic < Mmain; ic += MC) {
                    const int mc = std::min(MC, Mmain - ic);
                    for (int jr = 0; jr < nc; jr += 16)
                        for (int ir = 0; ir < mc; ir += 4)
                            micro_4x16(kc, A + (size_t)(ic + ir) * K + pc, K, B + (size_t)pc * N + jc + jr, N,
                                       C + (size_t)(ic + ir) * N + jc + jr, N);
                }
            }
        }
    }
}

// Scalar clean-up for rows/cols that don't fit the 4x16 micro-tile.
static void edges(const float* A, const float* B, float* C, int M, int N, int K, int Mmain, int Nmain) {
    for (int i = 0; i < M; ++i) {
        const int j0 = (i < Mmain) ? Nmain : 0;   // rows below Mmain: whole row; else only the right strip
        for (int k = 0; k < K; ++k) {
            const float a = A[(size_t)i * K + k];
            for (int j = j0; j < N; ++j) C[(size_t)i * N + j] += a * B[(size_t)k * N + j];
        }
    }
}

static void gemm_avx2_impl(const float* A, const float* B, float* C, int M, int N, int K, bool omp) {
    std::memset(C, 0, sizeof(float) * (size_t)M * N);
    const int Mmain = M / 4 * 4, Nmain = N / 16 * 16;
    avx2_main(A, B, C, N, K, Mmain, Nmain, omp);
    edges(A, B, C, M, N, K, Mmain, Nmain);
}

void gemm_avx2(const float* A, const float* B, float* C, int M, int N, int K)     { gemm_avx2_impl(A, B, C, M, N, K, false); }
void gemm_avx2_omp(const float* A, const float* B, float* C, int M, int N, int K) { gemm_avx2_impl(A, B, C, M, N, K, true); }
