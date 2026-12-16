// Cache simulator driver: replays the exact memory-access pattern of the
// naive / reorder / blocked GEMM loops through a simulated L1+L2 cache.
//
// Usage:
//   ./sim [N ...]          baseline comparison (default N = 64 128 256 512)   -> results/sim_results.csv
//   ./sim policy           LRU vs FIFO vs RANDOM replacement                    -> results/sim_policy.csv
//   ./sim assoc            sweep associativity and line size                    -> results/sim_assoc.csv
//   ./sim tile             sweep cache-blocking tile sizes (N = 256)            -> results/sim_tile.csv
#include "cache_sim.hpp"
#include "gemm.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Fake base addresses for A, B, C (far apart, line aligned). Floats are 4 bytes.
static const uint64_t BASE_A = 0x10000000ull, BASE_B = 0x20000000ull, BASE_C = 0x30000000ull;
static inline uint64_t addr(uint64_t base, int row, int col, int ld) { return base + ((uint64_t)row * ld + col) * 4; }

static void trace_naive(CacheHierarchy& c, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            for (int k = 0; k < n; ++k) { c.access(addr(BASE_A, i, k, n)); c.access(addr(BASE_B, k, j, n)); }
            c.access(addr(BASE_C, i, j, n));  // store result
        }
}
static void trace_reorder(CacheHierarchy& c, int n) {
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            c.access(addr(BASE_A, i, k, n));
            for (int j = 0; j < n; ++j) { c.access(addr(BASE_B, k, j, n)); c.access(addr(BASE_C, i, j, n)); /*load*/ c.access(addr(BASE_C, i, j, n)); /*store*/ }
        }
}
static void trace_blocked_t(CacheHierarchy& c, int n, int bm, int bn, int bk) {
    for (int jj = 0; jj < n; jj += bn)
        for (int kk = 0; kk < n; kk += bk)
            for (int ii = 0; ii < n; ii += bm) {
                const int iM = std::min(ii + bm, n), kM = std::min(kk + bk, n), jM = std::min(jj + bn, n);
                for (int i = ii; i < iM; ++i)
                    for (int k = kk; k < kM; ++k) {
                        c.access(addr(BASE_A, i, k, n));
                        for (int j = jj; j < jM; ++j) { c.access(addr(BASE_B, k, j, n)); c.access(addr(BASE_C, i, j, n)); c.access(addr(BASE_C, i, j, n)); }
                    }
            }
}
static void trace_blocked(CacheHierarchy& c, int n) { trace_blocked_t(c, n, BM, BN, BK); }
// Small tiles (16x16x16): tiles fit in L1 even for small N, so blocking is visible at N=128/256.
static void trace_blocked16(CacheHierarchy& c, int n) { trace_blocked_t(c, n, 16, 16, 16); }

// Typical desktop core. Edit to match YOUR CPU (see `lscpu`).
static const uint64_t L1 = 32 * 1024, L2 = 1024 * 1024, LINE = 64, WAYS = 8;

static CacheHierarchy make(uint64_t l1, uint64_t l2, uint64_t line, uint64_t ways, Policy p) {
    return CacheHierarchy(CacheLevel(l1, line, ways, p), CacheLevel(l2, line, ways, p));
}
static unsigned long long u(uint64_t x) { return (unsigned long long)x; }

struct Impl { const char* name; void (*fn)(CacheHierarchy&, int); };
static const Impl IMPLS[] = {{"naive", trace_naive}, {"reorder", trace_reorder}, {"blocked", trace_blocked}, {"blocked16", trace_blocked16}};

static void mode_baseline(const std::vector<int>& sizes) {
    FILE* csv = std::fopen("results/sim_results.csv", "w");
    if (csv) std::fprintf(csv, "n,impl,accesses,l1_miss_rate,l2_miss_rate,l1_misses,l2_misses\n");
    std::printf("Simulated: L1 %lluKB/%llu-way, L2 %lluKB/%llu-way, %lluB lines, LRU\n", u(L1 / 1024), u(WAYS), u(L2 / 1024), u(WAYS), u(LINE));
    std::printf("%-6s %-9s %12s %10s %10s\n", "N", "impl", "accesses", "L1 miss%", "L2 miss%");
    for (int n : sizes)
        for (auto& im : IMPLS) {
            CacheHierarchy c = make(L1, L2, LINE, WAYS, Policy::LRU);
            im.fn(c, n);
            std::printf("%-6d %-9s %12llu %9.2f%% %9.2f%%\n", n, im.name, u(c.l1.hits + c.l1.misses), 100 * c.l1.miss_rate(), 100 * c.l2.miss_rate());
            if (csv) std::fprintf(csv, "%d,%s,%llu,%.6f,%.6f,%llu,%llu\n", n, im.name, u(c.l1.hits + c.l1.misses), c.l1.miss_rate(), c.l2.miss_rate(), u(c.l1.misses), u(c.l2.misses));
        }
    if (csv) std::fclose(csv);
}

// Replacement policy comparison. Uses a small 8KB L1 so that even N=128 stresses the cache.
static void mode_policy() {
    const int n = 128; const uint64_t l1 = 8 * 1024, l2 = 64 * 1024;
    FILE* csv = std::fopen("results/sim_policy.csv", "w");
    if (csv) std::fprintf(csv, "n,impl,policy,l1_miss_rate,l2_miss_rate\n");
    std::printf("Policy sweep: N=%d, L1 %lluKB, L2 %lluKB, %llu-way\n", n, u(l1 / 1024), u(l2 / 1024), u(WAYS));
    std::printf("%-9s %-8s %10s %10s\n", "impl", "policy", "L1 miss%", "L2 miss%");
    for (auto& im : IMPLS)
        for (Policy p : {Policy::LRU, Policy::FIFO, Policy::RANDOM}) {
            CacheHierarchy c = make(l1, l2, LINE, WAYS, p);
            im.fn(c, n);
            std::printf("%-9s %-8s %9.2f%% %9.2f%%\n", im.name, policy_name(p), 100 * c.l1.miss_rate(), 100 * c.l2.miss_rate());
            if (csv) std::fprintf(csv, "%d,%s,%s,%.6f,%.6f\n", n, im.name, policy_name(p), c.l1.miss_rate(), c.l2.miss_rate());
        }
    if (csv) std::fclose(csv);
}

// Associativity (direct-mapped .. 16-way) and line size sweeps, 8KB L1 so conflicts are visible.
static void mode_assoc() {
    const int n = 128; const uint64_t l1 = 8 * 1024, l2 = 64 * 1024;
    FILE* csv = std::fopen("results/sim_assoc.csv", "w");
    if (csv) std::fprintf(csv, "n,impl,sweep,value,l1_miss_rate\n");
    std::printf("Associativity / line-size sweep: N=%d, L1 %lluKB, LRU\n", n, u(l1 / 1024));
    std::printf("%-9s %-6s %6s %10s\n", "impl", "sweep", "value", "L1 miss%");
    for (auto& im : IMPLS) {
        for (uint64_t ways : {1, 2, 4, 8, 16}) {
            CacheHierarchy c = make(l1, l2, LINE, ways, Policy::LRU); im.fn(c, n);
            std::printf("%-9s %-6s %6llu %9.2f%%\n", im.name, "ways", u(ways), 100 * c.l1.miss_rate());
            if (csv) std::fprintf(csv, "%d,%s,ways,%llu,%.6f\n", n, im.name, u(ways), c.l1.miss_rate());
        }
        for (uint64_t line : {16, 32, 64, 128}) {
            CacheHierarchy c = make(l1, l2, line, 4, Policy::LRU); im.fn(c, n);
            std::printf("%-9s %-6s %6llu %9.2f%%\n", im.name, "line", u(line), 100 * c.l1.miss_rate());
            if (csv) std::fprintf(csv, "%d,%s,line,%llu,%.6f\n", n, im.name, u(line), c.l1.miss_rate());
        }
    }
    if (csv) std::fclose(csv);
}

// Tile-size sweep: which (BM,BN,BK) minimises simulated misses on the default hierarchy?
static void mode_tile() {
    const int n = 256;
    struct T { int bm, bn, bk; };
    const T tiles[] = {{8, 8, 8}, {16, 16, 16}, {32, 32, 32}, {32, 64, 32}, {64, 64, 64}, {32, 128, 64}, {64, 128, 128}, {64, 256, 128}};
    FILE* csv = std::fopen("results/sim_tile.csv", "w");
    if (csv) std::fprintf(csv, "n,bm,bn,bk,tile_bytes,l1_miss_rate,l2_miss_rate,total_misses\n");
    std::printf("Tile sweep: N=%d, L1 %lluKB, L2 %lluKB (BM x BN x BK)\n", n, u(L1 / 1024), u(L2 / 1024));
    std::printf("%-14s %12s %10s %10s %14s\n", "tile", "B-tile bytes", "L1 miss%", "L2 miss%", "L1+L2 misses");
    for (auto t : tiles) {
        CacheHierarchy c = make(L1, L2, LINE, WAYS, Policy::LRU);
        trace_blocked_t(c, n, t.bm, t.bn, t.bk);
        const uint64_t bytes = (uint64_t)t.bk * t.bn * 4, tot = c.l1.misses + c.l2.misses;
        std::printf("%3dx%3dx%-5d %12llu %9.2f%% %9.2f%% %14llu\n", t.bm, t.bn, t.bk, u(bytes), 100 * c.l1.miss_rate(), 100 * c.l2.miss_rate(), u(tot));
        if (csv) std::fprintf(csv, "%d,%d,%d,%d,%llu,%.6f,%.6f,%llu\n", n, t.bm, t.bn, t.bk, u(bytes), c.l1.miss_rate(), c.l2.miss_rate(), u(tot));
    }
    if (csv) std::fclose(csv);
}

int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[1], "policy")) { mode_policy(); return 0; }
    if (argc > 1 && !std::strcmp(argv[1], "assoc"))  { mode_assoc();  return 0; }
    if (argc > 1 && !std::strcmp(argv[1], "tile"))   { mode_tile();   return 0; }
    std::vector<int> sizes;
    for (int i = 1; i < argc; ++i) sizes.push_back(std::atoi(argv[i]));
    if (sizes.empty()) sizes = {64, 128, 256, 512};
    mode_baseline(sizes);
    return 0;
}
