#!/bin/sh
# Runs the test suite in Linux containers and records it in
# benchmarks/results/linux-tests.txt: in the two benchmark images, which have
# the numeric libraries, and on plain Python 3.10 to 3.15. Needs Docker and the
# images that record.sh describes. Run from the repository root:
#
#   benchmarks/test_images.sh
#
# JOBS=2 runs two containers at a time. The default is one.
set -u
out=benchmarks/results/linux-tests.txt
mkdir -p benchmarks/results
parts="$(mktemp -d)"
trap 'rm -rf "$parts"' EXIT
number=100

# suite IMAGE [DOCKER RUN OPTIONS...]: run the tests in a fresh container, in
# the background, and keep what they print in a file of their own.
suite() {
    number=$((number + 1))
    { echo "=== $*"; tests_in "$@"; } > "$parts/$number" 2>&1 &
    [ $((number % ${JOBS:-1})) != 0 ] || wait
}

# tests_in IMAGE [DOCKER RUN OPTIONS...]: copy this tree into the container,
# install it there and run the tests.
tests_in() {
    image="$1"
    shift
    docker run --rm "$@" -v "$PWD:/host:ro" "$image" sh -c '
        mkdir /work && tar -C /host --exclude=.git --exclude=.venv -cf - . | tar -C /work -xf - && cd /work &&
        pip install --quiet --disable-pip-version-check --root-user-action=ignore -e . pytest &&
        python -c "import platform, sys; print(sys.version.split()[0], platform.machine())" &&
        rightthreads count &&
        python -m pytest -o addopts= -p no:cacheprovider -q -rs'
    echo "exit status $?"
}

echo "Running the suites. Each takes minutes." >&2
suite rightthreads-bench
suite rightthreads-bench --cpus=2
suite rightthreads-bench-tf --cpus=2
for version in 3.10 3.11 3.12 3.13 3.14 3.15; do
    suite "python:$version-slim"
done
suite python:3.13-slim --cpus=1.5
wait

{
    docker info --format 'Docker {{.ServerVersion}}, {{.OperatingSystem}}, kernel {{.KernelVersion}}, {{.Architecture}}, {{.NCPU}} CPUs, cgroup v{{.CgroupVersion}}'
    echo "source $(PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python3 benchmarks/source_hash.py) (benchmarks/source_hash.py)"
    echo
    cat "$parts"/*
} > "$out" 2>&1

runs="$(grep -c '^exit status ' "$out")"
failed="$(grep -c '^exit status [1-9]' "$out")"
echo "$failed of $runs runs failed, see $out"
[ "$failed" = 0 ]
