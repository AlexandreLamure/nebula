#!/usr/bin/env bash
# Static split: one equal slice per thread (bench/static_pool.h) against nebula's pool.
# Usage: bench/run_static.sh <bench_threadpool binary> <output dir>
# 1. lightslices: one thread times each depth slice and each static slice of the light job.
# 2. lights: the light job, back to back and after a 1 ms busy gap, every contender.
# 3. synthetic: even and front-heavy jobs after a 1 ms busy gap; pool5us is the
#    candidate rule (chunks of ~5 us of work, no 4-chunks-per-thread floor).
# OpenMP runs in its own process: its threads spin after each loop.
set -euo pipefail

bench="$1"
out="$2"
mkdir -p "$out"

header="workload,mode,count,gap_us,hw_threads,workers,samples,median_ns,p10_ns,p90_ns,min_ns,cpu_ns,ctx_switches"

# 1. Is the light job uneven?
for lights in 32 128 512; do
    "$bench" --workload lightslices --counts 3456 --lights "$lights" --budget-ms 300 2>/dev/null \
        > "$out/lightslices_${lights}_static.csv"
done

# 2. The light job, every contender
for gap in 0 1000; do
    name="gap0"
    [ "$gap" = 0 ] || name="gapbusy$gap"
    file="$out/lights3456_${name}_static.csv"
    echo "lights,$header" > "$file"
    for lights in 32 128 512; do
        for modes in sequential,pool,static openmp openmp-static; do
            "$bench" --workload lights --counts 3456 --lights "$lights" --modes "$modes" --gap-us "$gap" --gap-busy 1 \
                2>/dev/null | tail -n +2 | sed "s/^/$lights,/" >> "$file"
        done
    done
done

# 3. Synthetic jobs: where does an equal split lose?
file="$out/synthetic_gapbusy1000_static.csv"
echo "shape,cost_ns,$header" > "$file"
for shape in even front; do
    for spec in "1000 1024,4096,16384" "10000 64,256,1024"; do
        set -- $spec
        args=(--workload synthetic --cost-ns "$1" --shape "$shape" --counts "$2" --gap-us 1000 --gap-busy 1 --budget-ms 1000)
        "$bench" "${args[@]}" --modes sequential,pool,static 2>/dev/null | tail -n +2 \
            | sed "s/^/$shape,$1,/" >> "$file"
        NEBULA_POOL_GRAIN=min "$bench" "${args[@]}" --modes pool --grain-ns 5000 2>/dev/null | tail -n +2 \
            | sed "s/,pool,/,pool5us,/; s/^/$shape,$1,/" >> "$file"
    done
done
