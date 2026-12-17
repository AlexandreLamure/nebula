#!/usr/bin/env bash
# Mesh bounding spheres: one item per mesh of a glTF scene, so the job is uneven.
# Usage: bench/run_meshes.sh <bench_threadpool binary> <scene .gltf or .glb> <output dir>
# Compares the plain loop, the equal split (static) and nebula's pool with forced chunk
# sizes (NEBULA_POOL_GRAIN), back to back and after a 1 ms busy gap.
# default = nebula's parallelFor default (minGrain 64): a scene under 64 meshes runs as a plain loop.
# The equal split's predicted limit is printed to stderr and saved to meshes_<scene>_info.txt.
set -euo pipefail

bench="$1"
scene="$2"
out="$3"
mkdir -p "$out"

name="$(basename "$scene")"
name="${name%.*}"
file="$out/meshes_${name}.csv"
header="workload,mode,count,gap_us,hw_threads,workers,samples,median_ns,p10_ns,p90_ns,min_ns,cpu_ns,ctx_switches"
echo "variant,$header" > "$file"

for gap in 0 1000; do
    args=(--workload meshes --gltf "$scene" --gap-us "$gap" --gap-busy 1)
    "$bench" "${args[@]}" --modes sequential,static 2>"$out/meshes_${name}_info.txt" | tail -n +2 \
        | sed "s/^/plain-or-static,/" >> "$file"
    "$bench" "${args[@]}" --modes pool --grain 64 2>/dev/null | tail -n +2 | sed "s/^/default,/" >> "$file"
    for grain in 1 2 4 8 16 32; do
        NEBULA_POOL_GRAIN="$grain" "$bench" "${args[@]}" --modes pool 2>/dev/null | tail -n +2 \
            | sed "s/^/grain$grain,/" >> "$file"
    done
done
cat "$out/meshes_${name}_info.txt" >&2
