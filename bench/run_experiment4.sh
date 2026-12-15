#!/usr/bin/env bash
# Experiment 4: chunk size, and the shared counters on their own cache lines (alignas).
# Usage: bench/run_experiment4.sh <build dir with bench_threadpool[_aligned]> <output dir>
# NEBULA_POOL_GRAIN forces the chunk size; "auto" leaves the pool's own formula.
set -euo pipefail

bin="$1"
out="$2"
mkdir -p "$out"

header="workload,mode,count,gap_us,hw_threads,workers,samples,median_ns,p10_ns,p90_ns,min_ns,cpu_ns,ctx_switches"
grains="auto 1 2 4 8 16 32 64 128 216 432 864"

# Runs the pool once with a given layout and chunk size, prefixes the row with them
run() {
    local layout="$1" grain="$2" prefix="$3"; shift 3
    local exe="$bin/bench_threadpool"
    [ "$layout" = "aligned" ] && exe="$bin/bench_threadpool_aligned"
    local g="$grain"
    [ "$g" = "auto" ] && g=""
    NEBULA_POOL_GRAIN="$g" "$exe" --modes pool "$@" 2>/dev/null | tail -n +2 | sed "s/^/$layout,$grain,$prefix/"
}

for gap in "0 0 gap0" "1000 1 gapbusy1000"; do
    read -r gapUs busy name <<< "$gap"

    # Light job, a small and a large one
    file="$out/grain_lights3456_${name}_exp4.csv"
    echo "layout,grain,lights,$header" > "$file"
    for lights in 32 512; do
        "$bin/bench_threadpool" --modes sequential --workload lights --counts 3456 --lights "$lights" \
            --gap-us "$gapUs" --gap-busy "$busy" 2>/dev/null | tail -n +2 | sed "s/^/-,-,$lights,/" >> "$file"
        for layout in default aligned; do
            for grain in $grains; do
                run "$layout" "$grain" "$lights," --workload lights --counts 3456 --lights "$lights" \
                    --gap-us "$gapUs" --gap-busy "$busy" >> "$file"
            done
        done
    done

    # Empty job: what each chunk costs, with nothing else going on
    file="$out/grain_empty3456_${name}_exp4.csv"
    echo "layout,grain,$header" > "$file"
    for layout in default aligned; do
        for grain in $grains; do
            run "$layout" "$grain" "" --workload empty --counts 3456 --gap-us "$gapUs" --gap-busy "$busy" >> "$file"
        done
    done
done
