// Benchmark + correctness check for all GEMM versions.
// Usage: ./bench [sizes...]   e.g.  ./bench 256 512 1024
// Output: human-readable table on stdout, CSV in results/results.csv
#include "gemm.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>
#ifdef USE_OPENBLAS
#include <cblas.h>
static void gemm_openblas(const float* A, const float* B, float* C, int M, int N, int K) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.f, A, K, B, N, 0.f, C, N);
}
#endif

struct Entry { const char* name; GemmFn fn; };

static double time_once(GemmFn fn, const float* A, const float* B, float* C, int n) {
    auto t0 = std::chrono::steady_clock::now();
    fn(A, B, C, n, n, n);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count();
}

int main(int argc, char** argv) {
    std::vector<int> sizes;
    for (int i = 1; i < argc; ++i) sizes.push_back(std::atoi(argv[i]));
    if (sizes.empty()) sizes = {256, 512, 1024};

    std::vector<Entry> impls = {
        {"naive", gemm_naive}, {"reorder", gemm_reorder}, {"blocked", gemm_blocked},
        {"avx2", gemm_avx2}, {"avx2_omp", gemm_avx2_omp},
#ifdef USE_OPENBLAS
        {"openblas", gemm_openblas},
#endif
    };

    FILE* csv = std::fopen("results/results.csv", "w");
    if (csv) std::fprintf(csv, "n,impl,seconds,gflops,max_abs_err\n");
    std::printf("%-6s %-10s %10s %10s %12s\n", "N", "impl", "time(s)", "GFLOPS", "max_err");

    for (int n : sizes) {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> d(-1.f, 1.f);
        std::vector<float> A((size_t)n * n), B((size_t)n * n), C((size_t)n * n), ref((size_t)n * n);
        for (auto& x : A) x = d(rng);
        for (auto& x : B) x = d(rng);
        gemm_reorder(A.data(), B.data(), ref.data(), n, n, n);   // reference result

        for (auto& e : impls) {
            // naive gets slow for big n: fewer repeats
            const int reps = (n >= 1024 && std::string(e.name) == "naive") ? 1 : 3;
            e.fn(A.data(), B.data(), C.data(), n, n, n);          // warm-up + correctness
            float err = 0.f;
            for (size_t i = 0; i < C.size(); ++i) err = std::max(err, std::fabs(C[i] - ref[i]));
            double best = 1e30;
            for (int r = 0; r < reps; ++r) best = std::min(best, time_once(e.fn, A.data(), B.data(), C.data(), n));
            const double gflops = 2.0 * n * n * (double)n / best / 1e9;
            std::printf("%-6d %-10s %10.4f %10.2f %12.2e\n", n, e.name, best, gflops, err);
            if (csv) std::fprintf(csv, "%d,%s,%.6f,%.3f,%.3e\n", n, e.name, best, gflops, err);
        }
    }
    if (csv) std::fclose(csv);
    return 0;
}
