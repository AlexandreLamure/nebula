#!/usr/bin/env bash
# Experiment 3: nebula's pool against a typical pool and OpenMP.
# Usage: bench/run_experiment3.sh <bench_threadpool binary> <output dir>
# Each contender runs in its own process, so OpenMP's spinning threads
# cannot slow down the others.
set -euo pipefail

bench="$1"
out="$2"
mkdir -p "$out"

header="workload,mode,count,gap_us,hw_threads,workers,samples,median_ns,p10_ns,p90_ns,min_ns,cpu_ns,ctx_switches"

# Runs one contender; the passive OpenMP run is OpenMP with OMP_WAIT_POLICY=passive
run() {
    local mode="$1"; shift
    if [ "$mode" = "openmp-passive" ]; then
        OMP_WAIT_POLICY=passive "$bench" --modes openmp "$@" 2>/dev/null | tail -n +2
    else
        "$bench" --modes "$mode" "$@" 2>/dev/null | tail -n +2
    fi
}

modes="sequential pool typical openmp openmp-passive"

for gap in "0 0 gap0" "1000 1 gapbusy1000"; do
    read -r gapUs busy name <<< "$gap"

    # Light job: 3,456 clusters, more and more lights per call
    file="$out/lights3456_${name}_exp3.csv"
    echo "lights,$header" > "$file"
    for lights in 4 8 16 32 64 128 256 512 1024 2048; do
        for mode in $modes; do
            run "$mode" --workload lights --counts 3456 --lights "$lights" --gap-us "$gapUs" --gap-busy "$busy" \
                | sed "s/^/$lights,/" >> "$file"
        done
    done

    # Empty job: dispatch cost alone
    file="$out/empty_${name}_exp3.csv"
    echo "$header" > "$file"
    for mode in $modes; do
        run "$mode" --workload empty --gap-us "$gapUs" --gap-busy "$busy" >> "$file"
    done
done
