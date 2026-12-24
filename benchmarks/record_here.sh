#!/bin/bash
# Records what rightthreads does on the Linux machine it is started on, without
# Docker. Meant for a container that already has a CPU limit, such as a rented
# one. Needs uv, and builds its environments in a folder of its own. Run from
# the repository root, with a name for the file in benchmarks/results:
#
#   benchmarks/record_here.sh x86-64-quota
#
# BLOCKS=4 adds the timed runs of run_abba.sh, once without a pause between the
# calls and once with one, for a machine that does nothing else. PYTHONS="3.12"
# runs the tests on fewer versions. MKL_PYTHON names the Python of a conda
# environment that has NumPy with MKL, threadpoolctl and rightthreads:
#   conda create -n mkl -c conda-forge python=3.12 numpy "libblas=*=*mkl" threadpoolctl
set -eu
out="benchmarks/results/$1.txt"
envs="$(mktemp -d)"
trap 'rm -rf "$envs"' EXIT
export PYTHONDONTWRITEBYTECODE=1

# make NAME VERSION PACKAGES...: an environment with this tree, pytest and the packages.
make() {
    name="$1" version="$2"
    shift 2
    uv venv --quiet --python "$version" "$envs/$name"
    uv pip install --quiet --python "$envs/$name/bin/python" --index-strategy unsafe-best-match "$@" pytest -e .
}

# show FOLDER COMMAND: print the command line, then everything it prints with that folder first in PATH.
show() {
    echo "\$ $2"
    (export PATH="$1:$PATH" && cd benchmarks && eval "$2") 2>&1
    echo
}

# suite NAME: run the tests in an environment, and keep the last line of what they print.
suite() {
    python="$envs/$1/bin/python"
    status=0
    "$python" -m pytest -o addopts= -p no:cacheprovider -q > "$envs/$1.log" 2>&1 || status=$?
    [ "$status" = 0 ] || cat "$envs/$1.log" >&2
    echo "$1, Python $("$python" -c 'import platform; print(platform.python_version())'): $(tail -n 1 "$envs/$1.log"), exit status $status" > "$envs/$1.txt"
}

make libraries 3.12 -r benchmarks/requirements.txt
make tensorflow 3.12 tensorflow==2.22.0 threadpoolctl==3.8.0
make older 3.11 -r benchmarks/requirements-older.txt
make onnx-1.29 3.11 onnxruntime==1.29.0
suites="libraries tensorflow older"
gpus="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)"
if [ -n "$gpus" ]; then
    make gpu-builds 3.12 torch==2.16.0 onnxruntime-gpu==1.32.0 xgboost==3.5.0 threadpoolctl==3.8.0
    suites="$suites gpu-builds"
fi
for version in ${PYTHONS-3.10 3.11 3.12 3.13 3.14 3.15}; do
    make "plain-$version" "$version"
    suites="$suites plain-$version"
done

{
    echo "# Linux $(uname -r), $(uname -m), $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs), $(getconf _NPROCESSORS_CONF) CPUs"
    [ -z "$gpus" ] || echo "# GPUs: $(echo "$gpus" | sort | uniq -c | xargs)"
    echo "# source $("$envs/libraries/bin/python" benchmarks/source_hash.py) (benchmarks/source_hash.py)"
    echo
    echo "=== with benchmarks/requirements.txt"
    show "$envs/libraries/bin" "rightthreads report"
    echo "=== with TensorFlow"
    show "$envs/tensorflow/bin" "rightthreads report"
    echo "=== with benchmarks/requirements-older.txt"
    show "$envs/older/bin" "rightthreads report"
    echo "=== ONNX Runtime 1.28.0, and then 1.29.0"
    show "$envs/older/bin" "rightthreads run -- python ort_session.py"
    show "$envs/onnx-1.29/bin" "rightthreads run -- python ort_session.py"
    if [ -n "$gpus" ]; then
        echo "=== with GPU builds"
        show "$envs/gpu-builds/bin" "python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'"
        show "$envs/gpu-builds/bin" "rightthreads report"
    fi
    if [ -n "${MKL_PYTHON:-}" ]; then
        echo "=== NumPy with MKL"
        show "$(dirname "$MKL_PYTHON")" "python busy_threads.py"
        show "$(dirname "$MKL_PYTHON")" "MKL_NUM_THREADS=6 python busy_threads.py"
        show "$(dirname "$MKL_PYTHON")" "OMP_NUM_THREADS=6 python busy_threads.py"
        show "$(dirname "$MKL_PYTHON")" "rightthreads run -- python busy_threads.py"
    fi
    echo "=== the test suite"
    for name in $suites; do
        suite "$name" &
        [ -n "${TOGETHER:-}" ] || wait
    done
    wait
    for name in $suites; do cat "$envs/$name.txt"; done
} > "$out"

# timed NAME OPTIONS: time NumPy and PyTorch with these options of bench.py, and summarise it.
timed() {
    (export PATH="$envs/libraries/bin:$PATH" IMAGE=none BENCH="$2" && benchmarks/run_abba.sh "$BLOCKS") > "benchmarks/results/$1.jsonl"
    "$envs/libraries/bin/python" benchmarks/summarize.py "benchmarks/results/$1.jsonl" > "benchmarks/results/$1.txt"
}
if [ -n "${BLOCKS:-}" ]; then
    timed "abba-$1" ""
    timed "abba-$1-pauses" "--pause 0.25 --batch 64 --matmul-repeats 10 --conv-repeats 20"
fi
failed="$(grep -c 'exit status [1-9]' "$out" || true)"
echo "$failed test runs failed, see $out"
[ "$failed" = 0 ]
