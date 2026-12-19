#!/usr/bin/env bash
# Every section of the post on the same jobs, so they can be compared side by side.
# Usage: bench/run_post.sh <build dir with the bench binaries> <first-pool binary or -> <scene .glb> <output dir> [rounds]
# Jobs:
#   lights-all      512 lights, every cluster tests every light: even and heavy
#   lights-sliced   512 lights, each cluster tests only its depth slice's list: uneven
#   lights-bunched  the same, lights bunched at depth 20-30: very uneven
#   lights-short    32 lights with slice lists: a ~14 us job
#   meshes          bounding sphere of each mesh of the scene: uneven, few heavy items
# Contenders (variant column):
#   sequential, static (equal split), static-peritem (same, std::function per item)
#   first           the pool before experiment 2 (wakes every worker, waits for each), minGrain 32;
#                   compare it with grain32. Not built by CMake: pass - to skip it
#   default         today's pool, minGrain 64
#   grainN          chunks of exactly N items (NEBULA_POOL_GRAIN)
#   alignedN        the same with _next and _done on their own cache lines
#   stdfn, peritem  std::function per chunk / per item instead of the thunk
#   typical, openmp, openmp-passive
#   costN           chunks of ~N ns of estimated work, no 4-chunks-per-thread floor
#   cut50-costN     the same, plain loop below 50 us of estimated work
#   spin50          default with workers polling 50 us before sleeping
# Every call runs back to back (gap 0) and after a 1 ms busy gap.
# NS_PER_TEST and NS_PER_VERTEX set the cost estimates of the cost and cut50 contenders
# (defaults: 1.3 and 1.4 ns, measured on the i9); measure them with --modes sequential.
set -euo pipefail

bin="$1"
first="$2"
scene="$3"
out="$4"
rounds="${5:-1}"
costArgs=(--ns-per-test "${NS_PER_TEST:-1.3}" --ns-per-vertex "${NS_PER_VERTEX:-1.4}")
mkdir -p "$out"

ext=""
[ -f "$bin/bench_threadpool.exe" ] && ext=".exe" # Windows

file="$out/post_jobs.csv"
echo "round,job,variant,workload,mode,count,gap_us,hw_threads,workers,samples,median_ns,p10_ns,p90_ns,min_ns,cpu_ns,ctx_switches" > "$file"

jobArgs() {
    case "$1" in
        lights-all)     echo "--workload lights --counts 3456 --lights 512" ;;
        lights-sliced)  echo "--workload lights --counts 3456 --lights 512 --slice-lists 1" ;;
        lights-bunched) echo "--workload lights --counts 3456 --lights 512 --slice-lists 1 --light-depth 20,30" ;;
        lights-short)   echo "--workload lights --counts 3456 --lights 32 --slice-lists 1" ;;
        meshes)         echo "--workload meshes --gltf $scene" ;;
    esac
}

# Runs one contender: round, job, variant, binary, then env assignments and extra args
run() {
    local round="$1" job="$2" variant="$3" exe="$4" gap="$5"; shift 5
    local envs=() args=()
    for a in "$@"; do
        case "$a" in
            *=*) envs+=("$a") ;;
            *) args+=("$a") ;;
        esac
    done
    # shellcheck disable=SC2046
    env "${envs[@]}" "$exe" $(jobArgs "$job") --gap-us "$gap" --gap-busy 1 --budget-ms 1000 "${args[@]}" \
        2>/dev/null | tail -n +2 | sed "s/^/$round,$job,$variant,/" >> "$file"
}

for round in $(seq 1 "$rounds"); do
    for job in lights-all lights-sliced lights-bunched lights-short meshes; do
        for gap in 0 1000; do
            b="$bin/bench_threadpool$ext"
            run "$round" "$job" base "$b" "$gap" --modes sequential,static,static-peritem
            [ "$first" = "-" ] || run "$round" "$job" first "$first" "$gap" --modes pool
            run "$round" "$job" default "$b" "$gap" --modes pool --grain 64
            for g in 1 2 4 8 16 32 64 128; do
                run "$round" "$job" "grain$g" "$b" "$gap" NEBULA_POOL_GRAIN="$g" --modes pool
            done
            for g in 1 4 16 64; do
                run "$round" "$job" "aligned$g" "$bin/bench_threadpool_aligned$ext" "$gap" NEBULA_POOL_GRAIN="$g" --modes pool
            done
            run "$round" "$job" stdfn "$bin/bench_threadpool_stdfn$ext" "$gap" --modes pool --grain 64
            run "$round" "$job" peritem "$bin/bench_threadpool_peritem$ext" "$gap" --modes pool --grain 64
            run "$round" "$job" typical "$b" "$gap" --modes typical --grain 64
            run "$round" "$job" openmp "$b" "$gap" --modes openmp --grain 64
            run "$round" "$job" openmp-passive "$b" "$gap" OMP_WAIT_POLICY=passive --modes openmp --grain 64
            for c in 1000 5000; do
                run "$round" "$job" "cost$c" "$b" "$gap" NEBULA_POOL_GRAIN=min --modes pool --grain-ns "$c" "${costArgs[@]}"
                run "$round" "$job" "cut50-cost$c" "$b" "$gap" NEBULA_POOL_GRAIN=min --modes pool --grain-ns "$c" --cutoff-ns 50000 "${costArgs[@]}"
            done
            run "$round" "$job" spin50 "$b" "$gap" NEBULA_POOL_SPIN_US=50 --modes pool --grain 64
        done
    done
done
