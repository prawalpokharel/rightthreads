#!/bin/sh
# Times the programs in benchmarks/programs, plain and under rightthreads run, in the order
# plain, rightthreads, rightthreads, plain, and repeats that block. The grid search starts
# worker processes, so it also runs with --workers, and every condition of it comes once in
# each half of a block. Run from the repository root, with a name for the two files in
# benchmarks/results, on a machine that does nothing else:
#
#   benchmarks/run_programs.sh x86-64-quota [blocks]
#
# It uses the environment that is active, with rightthreads and the packages in
# benchmarks/programs/requirements.txt, and the CPU limit that the machine has already.
# GRID_SEARCH, FEATURE_PIPELINE and TRAIN_CNN hold options for the programs, such as
# TRAIN_CNN="--epochs 4".
set -eu
out="benchmarks/results/programs-$1"
blocks="${2:-4}"
workers="$(rightthreads count)"

timed() {
    label="$1"
    shift
    python benchmarks/time_program.py --label "$label" -- "$@" >> "$out.jsonl"
}

plain() {
    timed plain python "$@"
}

sized() {
    timed rightthreads rightthreads run -- python "$@"
}

shared() {
    timed "with --workers" rightthreads run --workers "$workers" -- python "$@"
}

: > "$out.jsonl"
block=0
while [ "$block" -lt "$blocks" ]; do
    for condition in plain sized shared shared sized plain; do
        "$condition" benchmarks/programs/grid_search.py ${GRID_SEARCH:-}
    done
    for condition in plain sized sized plain; do
        "$condition" benchmarks/programs/feature_pipeline.py ${FEATURE_PIPELINE:-}
    done
    for condition in plain sized sized plain; do
        "$condition" benchmarks/programs/train_cnn.py ${TRAIN_CNN:-}
    done
    block=$((block + 1))
done

versions='from importlib.metadata import version
print(", ".join(f"{name} {version(name)}" for name in ("numpy", "pandas", "scikit-learn", "joblib", "torch")))'
{
    echo "# Linux $(uname -r), $(uname -m), $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs), $(getconf _NPROCESSORS_CONF) CPUs"
    echo "# source $(python benchmarks/source_hash.py) (benchmarks/source_hash.py)"
    echo "# $(python -c "$versions")"
    echo
    python benchmarks/summarize_programs.py "$out.jsonl"
} > "$out.txt"
