#!/usr/bin/env bash
# Collect cache/IPC counters for one size. Needs Linux `perf` (sudo apt install linux-tools-generic).
# Usage: scripts/perf_stat.sh 1024
N=${1:-1024}
perf stat -e cycles,instructions,cache-references,cache-misses,L1-dcache-load-misses ./bench "$N" 2>&1 | tee results/perf_$N.txt
