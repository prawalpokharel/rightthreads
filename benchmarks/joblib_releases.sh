#!/bin/sh
# Shows what each of two workers gets from several joblib releases, each on a Python of its time,
# in a container with 2 CPUs: without rightthreads, and with the variables of `rightthreads env`.
# rightthreads itself needs Python 3.10, so `rightthreads env` runs in a container of its own.
# Needs Docker. Run from the repository root:
#
#   benchmarks/joblib_releases.sh
set -eu

# in_python VERSION COMMAND: run a command line in a container with 2 CPUs and this source tree.
in_python() {
    docker run --rm --cpus=2 -v "$PWD:/src:ro" "python:$1-slim" sh -c "$2"
}

variables="$(in_python 3.13 'cd /src/src && python -m rightthreads env')"
share='python -W ignore /src/benchmarks/joblib_share.py'
echo "OMP_NUM_THREADS, MKL_NUM_THREADS and POLARS_MAX_THREADS in each of 2 workers"
echo "joblib   Python    without rightthreads   with it"
for pair in 0.14.1:3.6 0.17.0:3.8 1.0.1:3.8 1.1.1:3.9 1.2.0:3.10 1.3.2:3.10 1.4.2:3.11 1.5.3:3.13 1.6.0:3.15; do
    in_python "${pair#*:}" "
        pip install -q joblib==${pair%:*} 2> /dev/null
        version=\$(python -c 'import platform; print(platform.python_version())')
        plain=\$($share)
        $variables
        printf '%-8s %-9s %-22s %s\n' ${pair%:*} \"\$version\" \"\$plain\" \"\$($share)\""
done
