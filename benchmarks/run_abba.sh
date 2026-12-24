#!/bin/sh
# Runs the benchmark in fresh containers with a CPU limit, in the order
# plain, rightthreads, rightthreads, plain, and repeats that block.
#
#   benchmarks/run_abba.sh [blocks] [extra docker run options...] > results.jsonl
#
# IMAGE and CPUS choose the image and the limit. With IMAGE=none it runs without
# Docker, under the limit this machine has already, in the environment that is
# active. BENCH holds options for bench.py, such as BENCH="--pause 0.25". Each
# JSON line is one run.
set -eu
IMAGE="${IMAGE:-rightthreads-bench}"
CPUS="${CPUS:-2}"
BENCH="${BENCH:-}"
blocks="${1:-3}"
[ "$#" -gt 0 ] && shift

plain() {
    if [ "$IMAGE" = none ]; then
        python benchmarks/bench.py --label plain $BENCH
    else
        docker run --rm --cpus="$CPUS" "$@" "$IMAGE" python bench.py --label plain $BENCH
    fi
}

sized() {
    if [ "$IMAGE" = none ]; then
        rightthreads run -- python benchmarks/bench.py --label rightthreads $BENCH
    else
        docker run --rm --cpus="$CPUS" "$@" "$IMAGE" \
            rightthreads run -- python bench.py --label rightthreads $BENCH
    fi
}

block=0
while [ "$block" -lt "$blocks" ]; do
    plain "$@"
    sized "$@"
    sized "$@"
    plain "$@"
    block=$((block + 1))
done
