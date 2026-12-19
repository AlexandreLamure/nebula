#!/usr/bin/env bash
# The sliced light job with more and more lights: from which job size does each pool help?
# Usage: bench/run_lightcounts.sh <build dir with the bench binaries> <output dir> [rounds] [chunk size]
# 3,456 clusters with slice lists, back to back, chunks of N clusters (16 by default).
# Contenders (variant column):
#   sequential   plain loop, the reference of every speedup
#   chunksN      "chunks, wake all": wakes every worker, waits for each (static-chunks)
#   poolN        "chunks, smart wake/wait items": nebula's pool
#   openmpN      schedule(dynamic, N)
# Each one runs in its own process. The order is shuffled every round (seed = round).
set -euo pipefail

bin="$1"
out="$2"
rounds="${3:-3}"
chunk="${4:-16}"
mkdir -p "$out"

ext=""
[ -f "$bin/bench_threadpool.exe" ] && ext=".exe" # Windows

file="$out/lightcounts_sliced_gap0_chunk$chunk.csv"
echo "round,lights,variant,workload,mode,count,gap_us,hw_threads,workers,samples,median_ns,p10_ns,p90_ns,min_ns,cpu_ns,ctx_switches" > "$file"

# Runs one contender and checks that it printed exactly one row
run() {
    local round="$1" lights="$2" variant="$3" grain="" args=()
    case "$variant" in
        sequential) args=(--modes sequential) ;;
        chunks*)    args=(--modes static-chunks --grain "$chunk") ;;
        pool*)      args=(--modes pool); grain="$chunk" ;;
        openmp*)    args=(--modes openmp --grain "$chunk" --exact-grain 1) ;;
    esac
    local row
    row="$(NEBULA_POOL_GRAIN="$grain" "$bin/bench_threadpool$ext" --workload lights --counts 3456 --lights "$lights" \
        --slice-lists 1 --gap-us 0 "${args[@]}" 2>/dev/null | tail -n +2 | tr -d '\r')"
    if [ "$(echo "$row" | grep -c ,)" != 1 ]; then
        echo "$lights lights, $variant: expected one row, got: $row" >&2
        exit 1
    fi
    echo "$round,$lights,$variant,$row" >> "$file"
}

for round in $(seq 1 "$rounds"); do
    for lights in 16 32 64 128 256 512 1024 2048; do
        for variant in $(printf '%s\n' sequential "chunks$chunk" "pool$chunk" "openmp$chunk" \
            | awk -v seed="$round$lights" 'BEGIN { srand(seed) } { print rand(), $0 }' | sort -n | cut -d' ' -f2); do
            run "$round" "$lights" "$variant"
        done
    done
done
