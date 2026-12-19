#!/usr/bin/env bash
# The post's chapters, each changing one thing from the step before.
# Usage: bench/run_chapters.sh <build dir with the bench binaries> <output dir> [rounds]
# Jobs, back to back: lights-sliced and lights-bunched, as in run_post.sh.
# Steps (variant column):
#   sequential      plain loop, the reference of every speedup
#   baseline        equal split, std::function per item, wakes and waits for all workers
#   chunksN         baseline plus chunks of N clusters from a shared counter (chapters 1 and 1.5)
#   pool8-peritem   today's pool, chunks of 8, std::function per item:
#                   only the wake and wait change from chunks8 (chapter 2)
#   pool8-stdfn     the same, std::function called once per chunk
#   pool8           the same, thunk called once per chunk: today's pool as it ships
#   openmp8         schedule(dynamic, 8)
#   typical8        std::function task queue with futures, chunks of 8
# Each step runs in its own process. The order is shuffled every round (seed = round),
# so slow drifts of the machine do not always hit the same step.
set -euo pipefail

bin="$1"
out="$2"
rounds="${3:-3}"
mkdir -p "$out"

ext=""
[ -f "$bin/bench_threadpool.exe" ] && ext=".exe" # Windows

file="$out/chapters.csv"
echo "round,job,variant,workload,mode,count,gap_us,hw_threads,workers,samples,median_ns,p10_ns,p90_ns,min_ns,cpu_ns,ctx_switches" > "$file"

jobArgs() {
    case "$1" in
        lights-sliced)  echo "--workload lights --counts 3456 --lights 512 --slice-lists 1" ;;
        lights-bunched) echo "--workload lights --counts 3456 --lights 512 --slice-lists 1 --light-depth 20,30" ;;
    esac
}

# Runs one step and checks that it printed exactly one row
run() {
    local round="$1" job="$2" variant="$3" exe="bench_threadpool" grain="" args=()
    case "$variant" in
        sequential)    args=(--modes sequential) ;;
        baseline)      args=(--modes static-peritem) ;;
        chunks*)       args=(--modes static-chunks --grain "${variant#chunks}") ;;
        pool8)         args=(--modes pool); grain=8 ;;
        pool8-stdfn)   args=(--modes pool); grain=8; exe="bench_threadpool_stdfn" ;;
        pool8-peritem) args=(--modes pool); grain=8; exe="bench_threadpool_peritem" ;;
        openmp8)       args=(--modes openmp --grain 8 --exact-grain 1) ;;
        typical8)      args=(--modes typical --grain 8 --exact-grain 1) ;;
    esac
    local row
    # shellcheck disable=SC2046
    row="$(NEBULA_POOL_GRAIN="$grain" "$bin/$exe$ext" $(jobArgs "$job") --gap-us 0 "${args[@]}" 2>/dev/null \
        | tail -n +2 | tr -d '\r')"
    if [ "$(echo "$row" | grep -c ,)" != 1 ]; then
        echo "$job $variant: expected one row, got: $row" >&2
        exit 1
    fi
    echo "$round,$job,$variant,$row" >> "$file"
}

steps="sequential baseline chunks1 chunks2 chunks4 chunks8 chunks16 chunks32 chunks64 chunks128
    pool8-peritem pool8-stdfn pool8 openmp8 typical8"

for round in $(seq 1 "$rounds"); do
    for job in lights-sliced lights-bunched; do
        # shellcheck disable=SC2086
        for variant in $(printf '%s\n' $steps | awk -v seed="$round" 'BEGIN { srand(seed) } { print rand(), $0 }' | sort -n | cut -d' ' -f2); do
            run "$round" "$job" "$variant"
        done
    done
done
