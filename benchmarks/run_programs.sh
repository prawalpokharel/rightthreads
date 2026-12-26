#!/bin/sh
# Times the programs in benchmarks/programs, plain and under rightthreads run, in the order
# plain, rightthreads, rightthreads, plain, and repeats that block. The grid search starts
# worker processes, so it also runs with --workers, and every condition of it comes once in
# each half of a block. It takes a name for its two files in benchmarks/results, and the
# number of blocks. With 0 blocks it keeps the runs it finds and only summarises them again.
# Run it in a container with a CPU limit, from the repository root, on a machine that does
# nothing else. benchmarks/Dockerfile.programs builds the image:
#
#   docker run --rm --cpus=2 -v "$PWD:/work" -w /work rightthreads-programs \
#       benchmarks/run_programs.sh 2-cpus 4
#
# GRID_SEARCH, FEATURE_PIPELINE and TRAIN_CNN in the environment hold options for the
# programs, such as TRAIN_CNN="--epochs 4". With many CPUs the grid search takes very long
# under a plain rightthreads run. LIMIT=300 stops a run after so many seconds, and
# GRID_BLOCKS sets a smaller number of blocks for that program.
set -eu
out="benchmarks/results/programs-$1"
blocks="${2:-4}"
workers="$(rightthreads count)"

timed() {
    label="$1"
    shift
    python benchmarks/time_program.py --label "$label" ${LIMIT:+--limit "$LIMIT"} -- "$@" >> "$out.jsonl"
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

[ "$blocks" -eq 0 ] || : > "$out.jsonl"
block=0
while [ "$block" -lt "$blocks" ]; do
    if [ "$block" -lt "${GRID_BLOCKS:-$blocks}" ]; then
        for condition in plain sized shared shared sized plain; do
            "$condition" benchmarks/programs/grid_search.py ${GRID_SEARCH:-}
        done
    fi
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
    echo "# Without rightthreads:"
    python benchmarks/show_threads.py | sed 's/^/#   /'
    echo "#   joblib.cpu_count()     $(python -c 'import joblib; print(joblib.cpu_count())')"
    echo
    python benchmarks/summarize_programs.py "$out.jsonl"
} > "$out.txt"
