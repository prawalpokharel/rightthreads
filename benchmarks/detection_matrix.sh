#!/bin/sh
# Runs rightthreads under real kernel limits and checks the count it finds.
# Needs a Linux host with Docker, systemd, sudo, taskset and python3, and the
# rightthreads-bench image. Run from the repository root:
#
#   benchmarks/detection_matrix.sh
set -u
IMAGE="${IMAGE:-rightthreads-bench}"
all="$(nproc)"
failed=0
filesystem="$(stat -fc %T /sys/fs/cgroup)" # cgroup2fs on v2, tmpfs on v1 and hybrid
cpusets="$(docker info --format '{{.CPUSet}}')"
driver="$(docker info --format '{{.CgroupDriver}}')"

# check EXPECTED COMMAND...: the command prints a report, and its "Usable" line is compared.
# What the report notes below that line, such as a cgroup it could not see, is shown too.
check() {
    expected="$1"
    shift
    report="$("$@" 2>&1)"
    line="$(echo "$report" | grep '^Usable:' | head -n 1)"
    got="$(echo "$line" | sed -n 's/^Usable: \([0-9]*\) CPU.*/\1/p')"
    if [ "$got" = "$expected" ]; then status=ok; else status=WRONG; failed=1; fi
    echo "$status  expected $expected  $*"
    echo "      ${line:-no Usable line}"
    echo "$report" | sed -n 's/^Note:/      &/p'
}

in_docker() {
    expected="$1"
    shift
    check "$expected" docker run --rm "$@" "$IMAGE" rightthreads report --no-libraries
}

on_host() {
    expected="$1"
    shift
    check "$expected" "$@" env PYTHONPATH=src python3 -m rightthreads report --no-libraries
}

in_service() {
    expected="$1"
    shift
    on_host "$expected" sudo systemd-run --quiet --wait --pipe --same-dir "$@"
}

echo "kernel $(uname -sr), /sys/fs/cgroup is $filesystem, $all CPUs"
docker info --format 'docker {{.ServerVersion}}, cgroup v{{.CgroupVersion}}, {{.CgroupDriver}} driver, cpuset support {{.CPUSet}}'
echo "source in the image $(docker run --rm "$IMAGE" python source_hash.py)"
echo "source on the host  $(PYTHONPATH=src python3 benchmarks/source_hash.py)"
echo

echo "Docker containers"
in_docker "$all"
in_docker 2 --cpus=2
in_docker 2 --cpus=1.5
in_docker 1 --cpus=0.5
in_docker "$all" --cpus="$((all - 1)).5"
in_docker 3 --cpu-quota=150000 --cpu-period=50000
in_docker 2 --cpus=2 --cgroupns=host
in_docker 2 --cpus=2 --cgroupns=private
# The host's cgroup tree mounted beside the container's own, as monitoring agents do.
in_docker 2 --cpus=2 -v /sys/fs/cgroup:/host/sys/fs/cgroup:ro
in_docker 2 --cpus=2 --cgroupns=host -v /sys/fs/cgroup:/host/sys/fs/cgroup:ro
# The same tree mounted over the container's own, also as part of the host's /sys.
in_docker 2 --cpus=2 --cgroupns=host -v /sys/fs/cgroup:/sys/fs/cgroup:ro
in_docker 2 --cpus=2 --cgroupns=host -v /sys:/sys:ro
if [ "$filesystem" = cgroup2fs ]; then
    echo "In a private cgroup namespace such a mount hides the container's own quota, so all $all CPUs and a note are expected:"
    in_docker "$all" --cpus=2 --cgroupns=private -v /sys/fs/cgroup:/sys/fs/cgroup:ro
    in_docker "$all" --cpus=2 --cgroupns=private -v /sys:/sys:ro
fi
check 2 docker run --rm --cpus=2.5 "$IMAGE" rightthreads report --no-libraries --round down
check 3 docker run --rm --cpus=2 -e PYTHON_CPU_COUNT=3 "$IMAGE" rightthreads report --no-libraries
if [ "$cpusets" = true ]; then
    in_docker 3 --cpuset-cpus=0-2
    in_docker 2 --cpuset-cpus=0,2-4 --cpus=2
else
    echo "skipped  --cpuset-cpus: Docker reports no cpuset support on this kernel"
fi
echo

echo "On the host, in a systemd service"
on_host "$all"
in_service 2 -p CPUQuota=150%
in_service 1 -p CPUQuota=30%
on_host 2 taskset -c 0-1
if [ "$filesystem" = cgroup2fs ]; then
    in_service 2 -p AllowedCPUs=0-1
else
    echo "skipped  AllowedCPUs: systemd applies it on cgroup v2 only"
fi
echo

echo "A parent group with the tighter limit"
sudo systemctl set-property --runtime rightthreads-check.slice CPUQuota=100%
in_service 1 --slice=rightthreads-check.slice
if [ "$filesystem" = cgroup2fs ]; then
    in_service 1 --slice=rightthreads-check.slice -p CPUQuota=300%
    if [ "$driver" = systemd ]; then
        in_docker 1 --cgroup-parent=rightthreads-check.slice --cpus=4 --cgroupns=host
        echo "A private cgroup namespace hides the parent, so the container's own 4 is expected:"
        in_docker 4 --cgroup-parent=rightthreads-check.slice --cpus=4 --cgroupns=private
    fi
else
    echo "skipped  a child quota above its parent's: cgroup v1 refuses to set one"
fi
sudo systemctl stop rightthreads-check.slice 2>/dev/null
sudo systemctl revert rightthreads-check.slice 2>/dev/null
echo
if [ "$failed" = 0 ]; then echo "every case gave the expected count"; else echo "at least one case was WRONG"; fi
exit "$failed"
