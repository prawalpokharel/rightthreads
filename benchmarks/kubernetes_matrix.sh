#!/bin/sh
# Runs rightthreads in Kubernetes pods with real CPU limits and checks the count it finds.
# Needs python3, and kubectl with access to a cluster that has a Linux node with four CPUs
# or more. Run from the repository root:
#
#   benchmarks/kubernetes_matrix.sh
#
# KUBECTL="k3s kubectl" names another kubectl, NODE another node than the first, and IMAGE
# another image with Python. The pods run in a namespace of their own, which is deleted at
# the end. The last pod installs rightthreads from PyPI, the others use the source in src.
set -u
KUBECTL="${KUBECTL:-kubectl}"
IMAGE="${IMAGE:-python:3.13-slim}"
NODE="${NODE:-$($KUBECTL get nodes -o jsonpath='{.items[0].metadata.name}')}"
space=rightthreads-check
report='python, -m, rightthreads, report, --no-libraries'
failed=0

node() {
    $KUBECTL get node "$NODE" -o jsonpath="$1"
}

here() {
    $KUBECTL -n "$space" "$@"
}

# container NAME COMMAND [FIELDS]: a container with the package from src, as one line of YAML.
container() {
    echo "{name: $1, image: \"$IMAGE\", command: [$2], workingDir: /src, volumeMounts: [" \
        "{name: package, mountPath: /src/rightthreads}, {name: tools, mountPath: /tools}]${3:+, $3}}"
}

# pod NAME FIELDS CONTAINERS: a pod on the chosen node.
pod() {
    cat <<YAML
---
apiVersion: v1
kind: Pod
metadata: {name: $1, namespace: $space}
spec:
  {restartPolicy: Never, terminationGracePeriodSeconds: 0, nodeSelector: {kubernetes.io/hostname: "$hostname"},
   volumes: [{name: package, configMap: {name: package}}, {name: tools, configMap: {name: tools}}],
   containers: [$3]${2:+, $2}}
YAML
}

create() {
    here apply -f - > /dev/null
}

ended() {
    here wait --for=jsonpath='{.status.phase}'=Succeeded "$@" --timeout=180s > /dev/null
}

ready() {
    here wait --for=condition=Ready "$1" --timeout=180s > /dev/null
}

# verdict EXPECTED TITLE REPORT: compare the "Usable" line of a report.
verdict() {
    line="$(echo "$3" | grep '^Usable:' | head -n 1)"
    got="$(echo "$line" | sed -n 's/^Usable: \([0-9]*\) CPU.*/\1/p')"
    if [ "$got" = "$1" ]; then status=ok; else status=WRONG; failed=1; fi
    echo "$status  expected $1  $2"
    echo "      ${line:-no Usable line}"
    echo "$3" | sed -n 's/^Note:/      &/p'
}

# The cases below are gone through twice. In the first round each prints its pod, so that
# they can be created together, and in the second round each prints what its pod found.
round=create

say() {
    [ "$round" = create ] || echo "$1"
}

# one EXPECTED FIELDS [POD FIELDS]: a pod with one container.
one() {
    number=$((number + 1))
    if [ "$round" = create ]; then
        pod "case-$number" "${3:-}" "$(container main "$report" "$2")"
    else
        verdict "$1" "${3:+pod $3, container }${2:-no resources}" "$(here logs "case-$number")"
    fi
}

# two EXPECTED FIELDS EXPECTED FIELDS [POD FIELDS]: a pod with two containers.
two() {
    number=$((number + 1))
    if [ "$round" = create ]; then
        pod "case-$number" "${5:-}" \
            "$(container first "$report" "$2"), $(container second "$report" "$4")"
    else
        verdict "$1" "${5:+pod $5, }first container ${2:-no resources}" "$(here logs "case-$number" -c first)"
        verdict "$3" "${5:+pod $5, }second container ${4:-no resources}" "$(here logs "case-$number" -c second)"
    fi
}

cases() {
    number=0
    say "One container"
    one "$all" ''
    one 2 'resources: {limits: {cpu: "2"}}'
    one 2 'resources: {limits: {cpu: 1500m}}'
    one 1 'resources: {limits: {cpu: 500m}}'
    one "$all" "resources: {limits: {cpu: \"$((all * 2))\"}, requests: {cpu: 100m}}"
    one 2 'securityContext: {privileged: true}, resources: {limits: {cpu: "2"}}'
    say "A request is no limit, so all $all CPUs are expected:"
    one "$all" 'resources: {requests: {cpu: "2"}}'
    say "The request handed over as the count:"
    one 2 'resources: {requests: {cpu: 1500m}}, env: [{name: RIGHTTHREADS_CPUS, valueFrom: {resourceFieldRef: {resource: requests.cpu}}}]'
    say ""
    say "Two containers in one pod"
    two 1 'resources: {limits: {cpu: "1"}}' 2 'resources: {limits: {cpu: "2"}}'
    say ""
    say "A limit for the whole pod"
    if [ "$pod_limits" = yes ]; then
        shared='resources: {limits: {cpu: "3"}, requests: {cpu: "1"}}'
        one 3 '' "$shared"
        one 1 'resources: {limits: {cpu: "1"}}' "$shared"
        say "Containers that share it each find the whole of it:"
        two 3 '' 3 '' "$shared"
    else
        say "skipped  this cluster takes no resources for a pod"
    fi
    say ""
}

all="$(node '{.status.capacity.cpu}')"
hostname="$(node '{.metadata.labels.kubernetes\.io/hostname}')"
if ! $KUBECTL create namespace "$space" > /dev/null; then
    echo "kubernetes_matrix.sh: no namespace $space could be made, see above" >&2
    exit 2
fi
trap '$KUBECTL delete namespace "$space" --wait=false > /dev/null' EXIT
trap 'exit 1' INT TERM
here create configmap package --from-file=src/rightthreads > /dev/null
here create configmap tools --from-file=benchmarks/source_hash.py > /dev/null

policy="$($KUBECTL get --raw "/api/v1/nodes/$NODE/proxy/configz" | sed -n 's/.*"cpuManagerPolicy":"\([a-z]*\)".*/\1/p')"
taken="$(pod taken 'resources: {limits: {cpu: "3"}}' "$(container main "$report")" |
    here apply --dry-run=server -f - -o jsonpath='{.spec.resources.limits.cpu}' 2> /dev/null)"
if [ "$taken" = 3 ]; then pod_limits=yes; else pod_limits=no; fi

{
    pod about '' "$(container main 'sh, -c, "stat -fc %T /sys/fs/cgroup; PYTHONPATH=/src python /tools/source_hash.py"')"
    cases
} | create
ended pod --all
round=check
about="$(here logs about)"
echo "Kubernetes $(node '{.status.nodeInfo.kubeletVersion}, {.status.nodeInfo.containerRuntimeVersion}')," \
    "kernel $(node '{.status.nodeInfo.kernelVersion}, {.status.nodeInfo.architecture}'), $all CPUs"
echo "/sys/fs/cgroup is $(echo "$about" | head -n 1), CPU manager policy ${policy:-unknown}, image $IMAGE"
echo "source in the pods    $(echo "$about" | tail -n 1)"
echo "source in this folder $(PYTHONPATH=src python3 benchmarks/source_hash.py)"
echo
cases

echo "A container that is already running, looked at with kubectl exec"
pod running '' "$(container main 'sleep, infinity' 'resources: {limits: {cpu: "2"}}')" | create
ready pod/running
verdict 2 'resources: {limits: {cpu: "2"}}' "$(here exec running -- python -m rightthreads report --no-libraries)"
larger='{"spec": {"containers": [{"name": "main", "resources": {"limits": {"cpu": "3"}}}]}}'
if here patch pod running --subresource resize --patch "$larger" > /dev/null 2>&1; then
    here wait --for=jsonpath='{.status.containerStatuses[0].resources.limits.cpu}'=3 pod/running --timeout=180s > /dev/null
    verdict 3 'after a resize to {limits: {cpu: "3"}}' "$(here exec running -- python -m rightthreads report --no-libraries)"
else
    echo "skipped  a resize: this cluster does not take one"
fi
here delete pod running > /dev/null
echo

echo "CPUs of its own, from the static CPU manager policy"
if [ "$policy" = static ]; then
    whole='resources: {limits: {cpu: "2", memory: 200Mi}}'
    pod whole '' "$(container main 'sleep, infinity' "$whole")" | create
    ready pod/whole
    pod beside '' "$(container main "$report")" | create
    ended pod/beside
    verdict 2 "$whole" "$(here exec whole -- python -m rightthreads report --no-libraries)"
    echo "Another pod has the CPUs that are left:"
    verdict "$((all - 2))" "no resources" "$(here logs beside)"
    here delete pod whole > /dev/null
else
    echo "skipped  the policy of this node is ${policy:-unknown}"
fi
echo

echo "The example in docs/details.md, with rightthreads from PyPI"
create < benchmarks/kubernetes_pod.yaml
ended pod/rightthreads-example
echo "$ kubectl logs rightthreads-example"
here logs rightthreads-example
echo
if [ "$failed" = 0 ]; then echo "every case gave the expected count"; else echo "at least one case was WRONG"; fi
exit "$failed"
