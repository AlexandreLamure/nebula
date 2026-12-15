#!/usr/bin/env bash
# Experiment 5: a synthetic job of adjustable cost per item and shape, and how the pool picks chunks.
# Usage: bench/run_experiment5.sh <bench_threadpool binary> <output dir>
# Every call follows a 1 ms busy gap, like the rest of a frame.
# Variants (how the pool's minGrain is chosen):
#   count64           today's default: at least 64 items per chunk
#   min1              minGrain 1: chunks only from the 4-chunks-per-thread formula
#   cost5us/cost20us  minGrain = items for 5 or 20 us of work, at the caller's average cost
#   *-nofloor         the same, with chunks of exactly minGrain (NEBULA_POOL_GRAIN=min)
#   cut50-cost5us-nofloor     plain loop below 50 us of work, else cost5us-nofloor
#   cut50-cost5us-nofloor-w1  the same with 1 worker: 2 threads, one per physical core on the i7
set -euo pipefail

bench="$1"
out="$2"
variants="count64 min1 cost5us cost20us cost5us-nofloor cost20us-nofloor cut50-cost5us-nofloor cut50-cost5us-nofloor-w1"
mkdir -p "$out"

header="workload,mode,count,gap_us,hw_threads,workers,samples,median_ns,p10_ns,p90_ns,min_ns,cpu_ns,ctx_switches"
allCounts="1 4 16 64 256 1024 4096 16384 65536"
maxWorkNs=30000000 # Skip cells whose plain loop would take over ~30 ms per call

# Counts for one cost, comma-separated, within the work limit
countsFor() {
    local cost="$1" list=""
    for n in $allCounts; do
        if [ $((n * cost)) -le $maxWorkNs ]; then
            list="${list:+$list,}$n"
        fi
    done
    echo "$list"
}

# Runs one variant; the row gets the variant, cost and shape in front
run() {
    local variant="$1" cost="$2" shape="$3" counts="$4"
    local args=(--workload synthetic --cost-ns "$cost" --shape "$shape" --counts "$counts" --gap-us 1000 --gap-busy 1)
    local env=()
    case "$variant" in
        sequential)       args+=(--modes sequential) ;;
        count64)          args+=(--modes pool --grain 64) ;;
        min1)             args+=(--modes pool --grain 1) ;;
        cost5us)          args+=(--modes pool --grain-ns 5000) ;;
        cost20us)         args+=(--modes pool --grain-ns 20000) ;;
        cost5us-nofloor)  args+=(--modes pool --grain-ns 5000); env=(NEBULA_POOL_GRAIN=min) ;;
        cost20us-nofloor) args+=(--modes pool --grain-ns 20000); env=(NEBULA_POOL_GRAIN=min) ;;
        cut50-cost5us-nofloor)
            args+=(--modes pool --grain-ns 5000 --cutoff-ns 50000); env=(NEBULA_POOL_GRAIN=min) ;;
        cut50-cost5us-nofloor-w1)
            args+=(--modes pool --grain-ns 5000 --cutoff-ns 50000); env=(NEBULA_POOL_GRAIN=min NEBULA_POOL_WORKERS=1) ;;
    esac
    env "${env[@]}" "$bench" "${args[@]}" 2>/dev/null | tail -n +2 | sed "s/^/$variant,$cost,$shape,/"
}

for shape in even front; do
    file="$out/synthetic_${shape}_gapbusy1000_exp5.csv"
    echo "variant,cost_ns,shape,$header" > "$file"
    for cost in 10 100 1000 10000 100000; do
        counts="$(countsFor "$cost")"
        for variant in sequential $variants; do
            run "$variant" "$cost" "$shape" "$counts" >> "$file"
        done
    done
done
