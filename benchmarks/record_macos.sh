#!/bin/sh
# Records benchmarks/results/macos.txt: what rightthreads does on a Mac, which
# has no cgroups. Run from the repository root, with rightthreads installed in
# the Python that python3 starts:
#
#   benchmarks/record_macos.sh
set -eu
out=benchmarks/results
mkdir -p "$out"

# show COMMAND: print the command line, then everything it printed.
show() {
    echo "\$ $1"
    eval "$1" 2>&1
    echo
}

{
    echo "# $(sw_vers -productName) $(sw_vers -productVersion), $(uname -m), $(sysctl -n hw.ncpu) CPUs"
    echo
    show "rightthreads count"
    show "rightthreads run -- python3 -c 'import os; print(os.environ.get(\"OMP_NUM_THREADS\"))'"
    show "rightthreads run --cpus 2 -- python3 -c 'import os; print(os.environ.get(\"OMP_NUM_THREADS\"))'"
    show "PYTHON_CPU_COUNT=16 rightthreads run -- true"
    show "python3 -c 'import numpy, rightthreads; r = rightthreads.apply(cpus=2); print(r.summary()); print(*(c.detail for c in r.changes if c.action == \"failed\"))'"
    show "rightthreads report --cpus 2"
} > "$out/macos.txt"
