#pragma once
#include <cstdint>
#include <vector>

// A simple set-associative cache with selectable replacement policy (LRU / FIFO / random).
// Tracks hits/misses only (no data): enough to study access patterns.
enum class Policy { LRU, FIFO, RANDOM };
inline const char* policy_name(Policy p) { return p == Policy::LRU ? "LRU" : p == Policy::FIFO ? "FIFO" : "RANDOM"; }

struct CacheLevel {
    uint64_t size_bytes, line_bytes, ways, sets;
    Policy policy;
    uint64_t hits = 0, misses = 0, clock = 0, rng = 88172645463325252ull;
    // last_used: updated on every hit (LRU). installed: set only when the line is brought in (FIFO).
    struct Line { uint64_t tag = 0, last_used = 0, installed = 0; bool valid = false; };
    std::vector<Line> lines;  // sets * ways

    CacheLevel(uint64_t size_bytes, uint64_t line_bytes, uint64_t ways, Policy policy = Policy::LRU);
    // Returns true on hit. On miss, installs the line (evicting LRU).
    bool access(uint64_t addr);
    double miss_rate() const { uint64_t t = hits + misses; return t ? (double)misses / t : 0.0; }
};

// Two-level inclusive-ish hierarchy: L2 is consulted only on an L1 miss.
struct CacheHierarchy {
    CacheLevel l1, l2;
    CacheHierarchy(CacheLevel a, CacheLevel b) : l1(a), l2(b) {}
    void access(uint64_t addr) { if (!l1.access(addr)) l2.access(addr); }
};
