#!/bin/sh
# Shows what each of two joblib workers gets when another tool starts the program too, one that
# reaches it like rightthreads, through a sitecustomize.py on PYTHONPATH. In containers with 2 CPUs:
# with the tool alone, with the tool below `rightthreads run`, and the other way round.
# "error" stands where the tool's sitecustomize.py stopped with one. The tools are told to send nothing.
# Needs Docker. Run from the repository root:
#
#   benchmarks/joblib_beside_tools.sh
set -eu

echo "OMP_NUM_THREADS, MKL_NUM_THREADS and POLARS_MAX_THREADS in each of 2 workers"
for python in 3.13 3.15; do
    docker run --rm --cpus=2 -v "$PWD:/src:ro" "python:$python-slim" sh -c '
pip install -q --disable-pip-version-check --root-user-action=ignore /src joblib \
    ddtrace newrelic opentelemetry-distro opentelemetry-instrumentation 2> /dev/null
export DD_TRACE_ENABLED=false DD_INSTRUMENTATION_TELEMETRY_ENABLED=false DD_REMOTE_CONFIGURATION_ENABLED=false
export NEW_RELIC_LICENSE_KEY=none NEW_RELIC_MONITOR_MODE=false
export OTEL_TRACES_EXPORTER=none OTEL_METRICS_EXPORTER=none OTEL_LOGS_EXPORTER=none

ours="rightthreads run -q --"
share() {
    "$@" python -W ignore /src/benchmarks/joblib_share.py 2> /tmp/messages
    if grep -q "Error in sitecustomize" /tmp/messages; then echo error; fi
}
row() { printf "%-36s %-7s %-23s %s\n" "$1" "$(echo $2)" "$(echo $3)" "$(echo $4)" | sed "s/ *\$//"; }
row "$(python --version)" alone "below rightthreads run" "around rightthreads run"
row "no other tool" "$(share env)" "$(share $ours)" ""
for pair in "ddtrace ddtrace-run" "newrelic newrelic-admin run-program" \
    "opentelemetry-distro opentelemetry-instrument"; do
    tool="${pair#* }"
    version="$(python -c "import importlib.metadata as m, sys; print(m.version(sys.argv[1]))" "${pair%% *}")"
    row "$tool $version" "$(share $tool)" "$(share $ours $tool)" "$(share $tool $ours)"
done'
done
