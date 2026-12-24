#!/bin/sh
# Prints what the recorded runs ran on: Docker, the kernel, the image, a hash
# of the installed source and the packages. record.sh and record_timed.sh keep
# it next to their results. An image that has not been built is left out.
set -eu
docker info --format 'docker:  {{.ServerVersion}}, {{.OperatingSystem}}
kernel:  {{.KernelVersion}} {{.Architecture}}
CPUs:    {{.NCPU}}
memory:  {{.MemTotal}} bytes
cgroup:  v{{.CgroupVersion}}, {{.CgroupDriver}} driver'
echo "image:   $(docker image inspect rightthreads-bench --format '{{.Id}}')"
echo "source:  $(docker run --rm rightthreads-bench python source_hash.py) (benchmarks/source_hash.py)"

built() {
    docker image inspect "$1" > /dev/null 2>&1
}

for image in rightthreads-bench rightthreads-bench-tf; do
    built "$image" || continue
    echo
    echo "Packages in $image:"
    docker run --rm "$image" pip freeze --disable-pip-version-check
done
for numpy in fedora debian-openblas debian-blis debian-reference conda; do
    built "rightthreads-blas:$numpy" || continue
    echo
    echo "Numeric packages in rightthreads-blas:$numpy:"
    docker run --rm "rightthreads-blas:$numpy" sh -c '
        cd /opt/conda/envs/env/conda-meta 2> /dev/null && exec ls
        command -v dpkg-query > /dev/null && exec dpkg-query -W
        rpm -qa' | sort | grep -E "^(python3?-)?(numpy|pytorch|threadpoolctl|flexiblas|openblas|lib(open)?bl[ai]s|libgomp|llvm-openmp)"
done
