#!/bin/sh
# Records the container runs that the README and docs/ show, in benchmarks/results.
# Needs Docker. Run from the repository root after building the images:
#
#   docker build -f benchmarks/Dockerfile -t rightthreads-bench .
#   docker build -f benchmarks/Dockerfile.tensorflow -t rightthreads-bench-tf .
#   docker build -f benchmarks/Dockerfile.entrypoint -t rightthreads-entrypoint benchmarks
#   for numpy in fedora debian-openblas debian-blis debian-reference conda; do
#       docker build -f benchmarks/Dockerfile.blas --build-arg NUMPY=$numpy -t rightthreads-blas:$numpy .
#   done
#   benchmarks/record.sh
#
# With names, only those files are recorded: benchmarks/record.sh report.txt environment.txt
# The timed runs have a script of their own, record_timed.sh.
set -eu
out=benchmarks/results
mkdir -p "$out"
names=" $* "
known=" "

# wanted NAME: true when the command line gave this name, or no name at all.
wanted() {
    known="$known$1 "
    [ "$names" = "  " ] || case "$names" in *" $1 "*) ;; *) return 1 ;; esac
}

# record NAME COMMAND: run a command line, and keep it and everything it printed.
record() {
    {
        echo "\$ $2"
        eval "$2"
    } > "$out/$1" 2>&1
}

# save NAME COMMAND: record the command line when the file is wanted.
save() {
    if wanted "$1"; then record "$1" "$2"; fi
}

# save_all NAME COMMAND...: the same for several command lines in one file.
save_all() {
    if wanted "$1"; then
        file="$out/$1"
        shift
        for command in "$@"; do
            echo "\$ $command"
            eval "$command"
        done > "$file" 2>&1
    fi
}

limited='docker run --rm --cpus=2 rightthreads-bench'
save threads-plain.txt "$limited python show_threads.py"
save threads-rightthreads.txt "$limited rightthreads run -- python show_threads.py"
save report.txt "$limited rightthreads report"
save report-tensorflow.txt 'docker run --rm --cpus=2 rightthreads-bench-tf rightthreads report'
demo=no
if wanted report-python313.txt; then demo=yes; fi
if wanted demo-time.txt; then demo=yes; fi
if [ "$demo" = yes ]; then
    # The command a newcomer is given first, timed. It downloads NumPy and the build tools each time.
    docker pull -q python:3.13-slim > /dev/null
    started=$(date +%s)
    record report-python313.txt 'docker run --rm --cpus=2 -v "$PWD:/src:ro" python:3.13-slim sh -c "pip install -q --disable-pip-version-check --root-user-action=ignore /src numpy threadpoolctl && rightthreads report"'
    echo "$(($(date +%s) - started)) seconds for the command in report-python313.txt, with python:3.13-slim already pulled" > "$out/demo-time.txt"
fi
save entrypoint.txt 'docker run --rm --cpus=2 rightthreads-entrypoint'
save apply-first.txt "$limited python apply_first.py"
save apply-after-import.txt "$limited python apply_after_import.py"
save apply-new-thread.txt "$limited python new_thread.py"
save ort-session.txt "$limited python ort_session.py"
# PyTorch with both variables set to different numbers, to see which one it follows.
save torch-variables.txt "docker run --rm -e MKL_NUM_THREADS=3 -e OMP_NUM_THREADS=5 rightthreads-bench python -c 'import torch; print(torch.get_num_threads(), torch.backends.mkl.is_available())'"
# NumPy on other BLAS libraries, with the threads that a matrix product then really uses.
save_all numpy-blas.txt \
    'docker run --rm --cpus=2 rightthreads-blas:fedora python3 busy_threads.py' \
    'docker run --rm --cpus=2 -e OPENBLAS_NUM_THREADS=6 rightthreads-blas:fedora python3 busy_threads.py' \
    'docker run --rm --cpus=2 -e OMP_NUM_THREADS=6 rightthreads-blas:fedora python3 busy_threads.py' \
    'docker run --rm --cpus=2 rightthreads-blas:debian-openblas python3 busy_threads.py' \
    'docker run --rm --cpus=2 rightthreads-blas:debian-reference python3 busy_threads.py' \
    'docker run --rm --cpus=2 rightthreads-blas:debian-blis python3 busy_threads.py' \
    'docker run --rm --cpus=2 rightthreads-blas:debian-blis python3 -m rightthreads run -- python3 busy_threads.py' \
    'docker run --rm --cpus=2 rightthreads-blas:conda python3 busy_threads.py' \
    'docker run --rm --cpus=2 -e MKL_NUM_THREADS=6 rightthreads-blas:conda python3 busy_threads.py'
save joblib-plain.txt "$limited python joblib_workers.py"
save joblib-rightthreads.txt "$limited rightthreads run -- python joblib_workers.py"
save joblib-workers.txt "$limited rightthreads run --workers 2 -- python joblib_workers.py"
save joblib-releases.txt 'benchmarks/joblib_releases.sh'
save joblib-beside-tools.txt 'benchmarks/joblib_beside_tools.sh'
# torchrun writes a line with the time to standard error, which would differ on every run.
two='torchrun --nproc-per-node 2 torchrun_workers.py 2>/dev/null | sort'
save torchrun-plain.txt "$limited $two"
save torchrun-rightthreads.txt "$limited rightthreads run -- $two"
save torchrun-workers.txt "$limited rightthreads run --workers 2 -- $two"
save report-workers.txt "$limited rightthreads report --workers 2"
save report-fractional.txt 'docker run --rm --cpus=1.5 rightthreads-bench rightthreads report --no-libraries'
save report-cpuset.txt 'docker run --rm --cpuset-cpus=0-2 rightthreads-bench rightthreads report --no-libraries'
save report-no-limit.txt 'docker run --rm rightthreads-bench rightthreads report --no-libraries'
if wanted report.json; then
    $limited rightthreads report --json > "$out/report.json"
fi

if wanted environment.txt; then
    benchmarks/environment.sh > "$out/environment.txt" 2>&1
fi

for name in "$@"; do
    case "$known" in
        *" $name "*) ;;
        *) echo "record.sh: it records no file called $name" >&2; exit 2 ;;
    esac
done
