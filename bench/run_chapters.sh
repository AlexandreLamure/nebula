#!/usr/bin/env bash
# The post's chapters, each changing one thing from the step before.
# Usage: bench/run_chapters.sh <build dir with the bench binaries> <output dir> [rounds] [chunk size]
# Set STEPS to a list of variants to run only those.
# Jobs, back to back: lights-sliced and lights-bunched, as in run_post.sh.
# Steps (variant column):
#   sequential      plain loop, the reference of every speedup
#   baseline        equal split, std::function per item, wakes and waits for all workers
#   chunksN         baseline plus chunks of N clusters from a shared counter (chapters 1 and 1.5)
#   poolN-peritem   today's pool, chunks of N, std::function per item:
#                   only the wake and wait change from chunksN (chapter 2)
#   poolN-stdfn     the same, std::function called once per chunk
#   poolN           the same, thunk called once per chunk: today's pool as it ships
#   openmpN         schedule(dynamic, N)
#   typicalN        std::function task queue with futures, chunks of N
# N is the chunk size argument, 16 by default. chapters_v1 and chapters_v2 used 8.
# Each step runs in its own process. The order is shuffled every round (seed = round),
# so slow drifts of the machine do not always hit the same step.
set -euo pipefail

bin="$1"
out="$2"
rounds="${3:-3}"
chunk="${4:-16}"
mkdir -p "$out"

ext=""
[ -f "$bin/bench_threadpool.exe" ] && ext=".exe" # Windows

file="$out/chapters_chunk$chunk.csv"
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
        pool*-stdfn)   args=(--modes pool); grain="$chunk"; exe="bench_threadpool_stdfn" ;;
        pool*-peritem) args=(--modes pool); grain="$chunk"; exe="bench_threadpool_peritem" ;;
        pool*)         args=(--modes pool); grain="$chunk" ;;
        openmp*)       args=(--modes openmp --grain "$chunk" --exact-grain 1) ;;
        typical*)      args=(--modes typical --grain "$chunk" --exact-grain 1) ;;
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

steps="${STEPS:-sequential baseline chunks1 chunks2 chunks4 chunks8 chunks16 chunks32 chunks64 chunks128
    pool$chunk-peritem pool$chunk-stdfn pool$chunk openmp$chunk typical$chunk}"

for round in $(seq 1 "$rounds"); do
    for job in lights-sliced lights-bunched; do
        # shellcheck disable=SC2086
        for variant in $(printf '%s\n' $steps | awk -v seed="$round" 'BEGIN { srand(seed) } { print rand(), $0 }' | sort -n | cut -d' ' -f2); do
            run "$round" "$job" "$variant"
        done
    done
done
