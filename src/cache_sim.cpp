#include "cache_sim.hpp"
#include <stdexcept>

CacheLevel::CacheLevel(uint64_t size, uint64_t line, uint64_t w, Policy pol)
    : size_bytes(size), line_bytes(line), ways(w), policy(pol) {
    if (line == 0 || w == 0 || size % (line * w) != 0)
        throw std::invalid_argument("cache size must be a multiple of line*ways");
    sets = size / (line * w);
    lines.resize(sets * ways);
}

bool CacheLevel::access(uint64_t addr) {
    ++clock;
    const uint64_t block = addr / line_bytes;
    const uint64_t set = block % sets;
    const uint64_t tag = block / sets;
    Line* base = &lines[set * ways];

    for (uint64_t w = 0; w < ways; ++w)
        if (base[w].valid && base[w].tag == tag) { base[w].last_used = clock; ++hits; return true; }

    ++misses;
    // Victim choice: an invalid way if any, otherwise by policy.
    uint64_t victim = ways;
    for (uint64_t w = 0; w < ways; ++w) if (!base[w].valid) { victim = w; break; }
    if (victim == ways) {
        if (policy == Policy::RANDOM) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;   // xorshift64
            victim = rng % ways;
        } else {
            victim = 0;
            for (uint64_t w = 1; w < ways; ++w) {
                const uint64_t a = (policy == Policy::LRU) ? base[w].last_used : base[w].installed;
                const uint64_t b = (policy == Policy::LRU) ? base[victim].last_used : base[victim].installed;
                if (a < b) victim = w;
            }
        }
    }
    base[victim] = {tag, clock, clock, true};
    return false;
}
