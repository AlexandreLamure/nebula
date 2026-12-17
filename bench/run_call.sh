#!/usr/bin/env bash
# How workers call the user's function, one binary per variant (CMake builds them):
#   bench_threadpool          thunk: function pointer + void*, once per chunk
#   bench_threadpool_stdfn    std::function, once per chunk
#   bench_threadpool_peritem  std::function, once per item
#   bench_threadpool_fnref    C++26 std::function_ref, once per chunk (only if the library has it)
# bench_threadpool also runs the equal-split pool, called per slice (static) and per item (static-peritem).
# Usage: bench/run_call.sh <folder with the bench binaries> <output dir>
# Calls run back to back. Rounds alternate the variants, so drift hits them all alike.
set -euo pipefail

bin="$1"
out="$2"
rounds=3
mkdir -p "$out"

# Finds a binary, with or without .exe (Windows)
find_bench() {
    for path in "$bin/$1" "$bin/$1.exe"; do
        if [ -f "$path" ]; then
            echo "$path"
            return
        fi
    done
}

file="$out/call_gap0.csv"
echo "variant,round,workload,mode,count,gap_us,hw_threads,workers,samples,median_ns,p10_ns,p90_ns,min_ns,cpu_ns,ctx_switches,lights" > "$file"

# Runs one job; the row gets the variant and round in front, the light count at the end
run() {
    local variant="$1" round="$2" bench="$3" lights="$4"
    shift 4
    "$bench" "$@" --gap-us 0 --lights "$lights" --budget-ms 1000 2>/dev/null | tail -n +2 \
        | sed "s/^/$variant,$round,/; s/\$/,$lights/" >> "$file"
}

for round in $(seq 1 $rounds); do
    for variant in thunk stdfn peritem fnref; do
        name=bench_threadpool
        [ "$variant" = thunk ] || name="bench_threadpool_$variant"
        bench="$(find_bench "$name")"
        if [ -z "$bench" ]; then
            [ "$round" = 1 ] && echo "No $name, skipping $variant" >&2
            continue
        fi

        # Same modes in every binary: what runs before the pool can change its timing
        run "$variant" "$round" "$bench" 0 --workload empty --counts 3456 --modes pool
        run "$variant" "$round" "$bench" 0 --workload cull --counts 187,1532,16384,262144 --modes sequential,pool
        for lights in 32 128; do
            run "$variant" "$round" "$bench" "$lights" --workload lights --counts 3456 --modes sequential,pool
        done

        # Equal-split pool, per slice and per item: its own process, after the variants
        if [ "$variant" = thunk ]; then
            run static "$round" "$bench" 0 --workload cull --counts 187,1532,16384,262144 --modes sequential,static,static-peritem
            for lights in 32 128; do
                run static "$round" "$bench" "$lights" --workload lights --counts 3456 --modes sequential,static,static-peritem
            done
        fi
    done
done
