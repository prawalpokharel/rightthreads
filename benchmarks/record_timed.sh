#!/bin/sh
# Records the timed runs in benchmarks/results. Needs Docker, python3 and the
# rightthreads-bench image that record.sh describes. Run from the repository
# root, on a machine that does nothing else:
#
#   benchmarks/record_timed.sh
set -eu
out=benchmarks/results
mkdir -p "$out"

# The second set also pins the container to four CPUs, so the libraries start
# four threads by default instead of one per CPU.
benchmarks/run_abba.sh "${BLOCKS:-4}" > "$out/abba.jsonl" 2> "$out/abba.log"
benchmarks/run_abba.sh "${BLOCKS:-4}" --cpuset-cpus=0-3 > "$out/abba-of-4.jsonl" 2> "$out/abba-of-4.log"
python3 benchmarks/summarize.py "$out/abba.jsonl" > "$out/abba.txt"
python3 benchmarks/summarize.py "$out/abba-of-4.jsonl" > "$out/abba-of-4.txt"
benchmarks/environment.sh > "$out/abba-environment.txt" 2>&1
