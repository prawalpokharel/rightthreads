"""Detection against fake cgroup trees.

The cgroup paths, mount lines and file contents marked "captured" were read
on a real system: Docker 26.1.5 on Debian 13, kernel 6.12. The cgroup v2
ones come from its normal boot. The cgroup v1 ones come from the same machine
booted with systemd.unified_cgroup_hierarchy=0, which gives systemd's hybrid
layout: v1 controllers plus a cgroup2 mount that has no CPU controller.
"""

from __future__ import annotations

import fractions
import json
import os
import sys
import time

import pytest

from rightthreads import Detection, _detect, cpu_count, detect
from rightthreads._detect import format_cpus

DOCKER_ID = "2ba506664a5a435130cfb3bf58a0bd79ab158a87255beeba28d9edc7b089bb8f"


def run(system, **kwargs) -> Detection:
    kwargs.setdefault("machine", 8)
    kwargs.setdefault("affinity", 8)
    kwargs.setdefault("environ", {})
    kwargs.setdefault("xoptions", {})
    own_folders = kwargs.pop("own_folders", True)
    return detect(root=system.done(own_folders=own_folders), **kwargs)


# --- cgroup v2 ---------------------------------------------------------------


def test_v2_docker_cpus_2(system):
    # Captured from `docker run --cpus=2`: the container has its own cgroup
    # namespace, so its cgroup is "/" and the files sit at the mount point.
    system.mount_v2(options="rw,nsdelegate,memory_recursiveprot")
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "200000 100000")
    system.write("/sys/fs/cgroup/cpuset.cpus.effective", "0-7")
    d = run(system)
    assert d.effective == 2
    assert d.decided_by == "quota"
    assert d.quota == 2.0
    assert d.quota_raw == "200000 100000"
    assert d.quota_source.endswith("/sys/fs/cgroup/cpu.max")
    assert d.cgroup_version == "v2"
    assert d.cpuset == 8
    assert d.limited
    assert d.explain() == "2 CPUs (cgroup v2 quota of 2 CPUs on a machine with 8)"


def test_v2_max_means_no_quota(system):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "max 100000")
    d = run(system)
    assert d.effective == 8
    assert d.quota is None
    assert d.decided_by == "machine"
    assert not d.limited
    assert d.cgroup_version == "v2"


@pytest.mark.parametrize(
    ("cpu_max", "quota", "up", "down"),
    [
        ("10000 100000", 0.1, 1, 1),
        ("50000 100000", 0.5, 1, 1),
        ("100000 100000", 1.0, 1, 1),
        ("150000 100000", 1.5, 2, 1),
        ("200000 100000", 2.0, 2, 2),
        ("250000 100000", 2.5, 3, 2),
        ("510000 100000", 5.1, 6, 5),
        ("75000 50000", 1.5, 2, 1),
        ("400000 200000", 2.0, 2, 2),
    ],
)
def test_v2_fractional_quota_rounding(system, cpu_max, quota, up, down):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", cpu_max)
    root = system.done()
    common = dict(root=root, machine=64, affinity=64, environ={}, xoptions={})
    assert detect(**common).quota == pytest.approx(quota)
    assert detect(**common).effective == up
    assert detect(rounding="up", **common).effective == up
    assert detect(rounding="down", **common).effective == down


def test_rounding_is_named_in_the_reason(system):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "150000 100000")
    assert run(system).explain() == "2 CPUs (cgroup v2 quota of 1.5 CPUs, rounded up, on a machine with 8)"
    assert run(system, rounding="down").explain() == (
        "1 CPU (cgroup v2 quota of 1.5 CPUs, rounded down, on a machine with 8)"
    )


def test_a_quota_below_one_cpu_is_rounded_up_also_when_rounding_down(system):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "50000 100000")
    for rounding in ("up", "down"):
        assert run(system, rounding=rounding).explain() == (
            "1 CPU (cgroup v2 quota of 0.5 CPUs, rounded up, on a machine with 8)"
        )


@pytest.mark.parametrize(
    ("given", "up", "down"),
    [
        (2, "2 CPUs (the count you gave)", "2 CPUs (the count you gave)"),
        (2.5, "3 CPUs (the 2.5 CPUs you gave, rounded up)", "2 CPUs (the 2.5 CPUs you gave, rounded down)"),
        (0.25, "1 CPU (the 0.25 CPUs you gave, rounded up)", "1 CPU (the 0.25 CPUs you gave, rounded up)"),
        # A whole number that a calculation missed by a little.
        (2.0000000001, "2 CPUs (the count you gave)", "2 CPUs (the count you gave)"),
        (1.9999999999, "2 CPUs (the count you gave)", "2 CPUs (the count you gave)"),
    ],
)
def test_a_count_you_gave_is_named_when_it_was_rounded(given, up, down):
    assert detect(given, rounding="up").explain() == up
    assert detect(given, rounding="down").explain() == down


@pytest.mark.parametrize(
    ("value", "text"),
    [
        ("3", "3 CPUs (RIGHTTHREADS_CPUS is set)"),
        ("2.5", "3 CPUs (RIGHTTHREADS_CPUS is set to 2.5 CPUs, rounded up)"),
    ],
)
def test_a_count_in_the_variable_is_named_when_it_was_rounded(value, text):
    assert detect(environ={"RIGHTTHREADS_CPUS": value}).explain() == text


def test_v2_quota_without_a_period_uses_the_kernel_default(system):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "300000")
    assert run(system).quota == 3


def test_v2_nested_limit_on_an_ancestor(system):
    # A Kubernetes-style chain where only the pod level has a quota.
    pod = "/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod1234.slice"
    leaf = f"{pod}/cri-containerd-abcd.scope"
    system.mount_v2()
    system.process_in(leaf)
    system.write(f"/sys/fs/cgroup{leaf}/cpu.max", "max 100000")
    system.write(f"/sys/fs/cgroup{pod}/cpu.max", "400000 100000")
    system.write("/sys/fs/cgroup/kubepods.slice/cpu.max", "max 100000")
    d = run(system, machine=96, affinity=96)
    assert d.effective == 4
    assert d.quota_source.endswith(f"{pod}/cpu.max")


@pytest.mark.parametrize(("leaf_quota", "parent_quota", "expected"), [(4, 2, 2), (1, 2, 1), (3, 3, 3)])
def test_v2_nested_tightest_level_wins(system, leaf_quota, parent_quota, expected):
    system.mount_v2()
    system.process_in("/parent.slice/leaf.scope")
    system.write("/sys/fs/cgroup/parent.slice/leaf.scope/cpu.max", f"{leaf_quota * 100000} 100000")
    system.write("/sys/fs/cgroup/parent.slice/cpu.max", f"{parent_quota * 100000} 100000")
    assert run(system).effective == expected


def test_v2_docker_with_host_cgroup_namespace(system):
    # Captured from `docker run --cpus=2 --cgroupns=host`.
    leaf = f"/system.slice/docker-{DOCKER_ID}.scope"
    system.mount_v2(options="rw")
    system.process_in(leaf)
    system.write(f"/sys/fs/cgroup{leaf}/cpu.max", "200000 100000")
    system.write("/sys/fs/cgroup/system.slice/cpu.max", "max 100000")
    d = run(system)
    assert d.effective == 2
    assert DOCKER_ID in d.quota_source


def test_v2_systemd_scope_with_cpu_quota(system):
    # Captured from `systemd-run --scope -p CPUQuota=150%`.
    leaf = "/system.slice/run-p2995-i3295.scope"
    system.mount_v2(options="rw")
    system.process_in(leaf)
    system.write(f"/sys/fs/cgroup{leaf}/cpu.max", "150000 100000")
    system.write("/sys/fs/cgroup/system.slice/cpu.max", "max 100000")
    assert run(system).effective == 2
    assert run(system, rounding="down").effective == 1


def test_v2_login_session_without_a_limit(system):
    # Captured from an SSH session. The root cgroup has no cpu.max file.
    leaf = "/user.slice/user-1000.slice/session-6.scope"
    system.mount_v2(options="rw")
    system.process_in(leaf)
    system.mkdir(f"/sys/fs/cgroup{leaf}")
    system.write("/sys/fs/cgroup/user.slice/user-1000.slice/cpu.max", "max 100000")
    system.write("/sys/fs/cgroup/user.slice/cpu.max", "max 100000")
    system.write("/sys/fs/cgroup/cpuset.cpus.effective", "0-7")
    d = run(system)
    assert d.effective == 8
    assert not d.limited
    assert d.quota is None
    assert d.cpuset == 8
    assert d.notes == ()


def test_v2_mount_shows_only_a_subtree(system):
    # The container's cgroup is bind-mounted as the whole cgroup filesystem,
    # while /proc/self/cgroup still gives the full path.
    full = "/kubepods/pod1/container1"
    system.mount_v2(root=full)
    system.process_in(full)
    system.write("/sys/fs/cgroup/cpu.max", "300000 100000")
    assert run(system).effective == 3


def test_v2_child_of_a_subtree_mount(system):
    system.mount_v2(root="/kubepods/pod1")
    system.process_in("/kubepods/pod1/container1")
    system.write("/sys/fs/cgroup/container1/cpu.max", "max 100000")
    system.write("/sys/fs/cgroup/cpu.max", "100000 100000")
    assert run(system).effective == 1


def test_v2_mount_of_another_part_of_the_tree_is_not_read(system):
    # The only mount shows a cgroup this process is not in. Its quota binds
    # other processes, so it is not read as this one's.
    system.mount_v2(root="/kubepods/pod1")
    system.process_in("/somewhere/else")
    system.write("/sys/fs/cgroup/cpu.max", "200000 100000")
    d = run(system)
    assert d.effective == 8
    assert d.quota is None
    assert not d.limited
    assert len(d.notes) == 1
    assert "No cgroup v2 mount shows this process's cgroup (/somewhere/else)" in d.notes[0]


def test_v2_parent_references_in_the_path_are_not_followed(system):
    # The process sits outside its cgroup namespace, so its path starts with
    # "..". Neither the mount point nor the directory the dots lead to is
    # its cgroup, and both hold a quota here.
    system.mount_v2()
    system.process_in("/../trap")
    system.write("/sys/fs/cgroup/cpu.max", "200000 100000")
    system.write("/sys/fs/trap/cpu.max", "100000 100000")
    d = run(system)
    assert d.effective == 8
    assert d.quota is None
    assert "No cgroup v2 mount shows this process's cgroup (/../trap)" in d.notes[0]


def test_v2_cgroup_name_with_a_colon(system):
    # containerd names it so when only the kubelet uses the systemd driver.
    name = "/kubepods-pod1.slice:cri-containerd:0123456789abcdef"
    system.mount_v2()
    system.process_in(name)
    system.write(f"/sys/fs/cgroup{name}/cpu.max", "100000 100000")
    assert run(system).effective == 1


def test_v2_deleted_cgroup_suffix_is_ignored(system):
    system.mount_v2()
    system.process_in("/job.scope (deleted)")
    system.write("/sys/fs/cgroup/job.scope/cpu.max", "100000 100000")
    assert run(system).effective == 1


def test_v2_picks_the_mount_that_shows_the_cgroup(system):
    # Two cgroup2 mounts, as with Docker in Docker. Only one has the directory.
    system.mount_v2(mount_point="/host/sys/fs/cgroup")
    system.mount_v2(mount_point="/sys/fs/cgroup", root="/docker/abc")
    system.process_in("/docker/abc/job")
    system.write("/sys/fs/cgroup/job/cpu.max", "100000 100000")
    system.write("/sys/fs/cgroup/job/cgroup.procs", "1")
    system.write("/host/sys/fs/cgroup/unrelated/cpu.max", "max 100000")
    d = run(system, own_folders=False)
    assert (d.effective, d.notes) == (1, ())


def host_tree_beside_the_own_mount(system, own_first: bool) -> None:
    # `docker run --cpus=2 -v /sys/fs/cgroup:/host/sys/fs/cgroup:ro`: the
    # container sees its own cgroup as "/" and the host's tree as a second
    # mount, whose root the kernel prints as "/../..".
    mounts = [("/sys/fs/cgroup", "/"), ("/host/sys/fs/cgroup", "/../..")]
    for mount_point, root in mounts if own_first else reversed(mounts):
        system.mount_v2(mount_point=mount_point, root=root)
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "200000 100000")
    system.write("/sys/fs/cgroup/cpuset.cpus.effective", "0-7")
    system.write("/host/sys/fs/cgroup/cpuset.cpus.effective", "0-7")
    system.write("/host/sys/fs/cgroup/system.slice/docker-abc.scope/cpu.max", "200000 100000")


@pytest.mark.parametrize("own_first", [True, False])
def test_v2_host_tree_mounted_beside_the_own_cgroup(system, own_first):
    host_tree_beside_the_own_mount(system, own_first)
    d = run(system)
    assert d.effective == 2
    assert d.decided_by == "quota"
    assert d.quota_source.endswith("/sys/fs/cgroup/cpu.max")
    assert "/host/" not in d.quota_source
    assert d.notes == ()


def test_v2_host_tree_mounted_over_the_own_cgroup(system):
    # `mount --bind /host/sys/fs/cgroup /sys/fs/cgroup` in a privileged
    # container. mountinfo still lists the container's own mount, but its
    # files cannot be reached any more.
    system.mount_v2(root="/")
    system.mount_v2(root="/../..")
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpuset.cpus.effective", "0-7")
    d = run(system)
    assert (d.effective, d.decided_by, d.quota) == (8, "machine", None)
    assert "starts above this process's cgroup" in d.notes[0]
    assert d.warnings == d.notes


def test_v2_own_cgroup_mounted_over_the_host_tree(system):
    # `unshare --cgroup --mount`, and then `mount -t cgroup2 none /sys/fs/cgroup`.
    system.mount_v2(root="/..")
    system.mount_v2(root="/")
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "200000 100000")
    d = run(system)
    assert (d.effective, d.decided_by, d.notes) == (2, "quota", ())


# Captured from `docker run --cpus=2 -v /sys:/sys:ro` and the same with /sys/fs.
# The first cgroup2 line is the container's own mount. The bind mount that is
# made later on a folder above it brings the host's tree along.
HOST_FOLDER_OVER_THE_OWN_CGROUP = {
    "/sys": """\
258 130 0:56 / / rw,relatime - overlay overlay rw
259 258 0:59 / /proc rw,nosuid,nodev,noexec,relatime - proc proc rw
262 258 0:29 / /sys/fs/cgroup ro,nosuid,nodev,noexec,relatime - cgroup2 cgroup rw
313 258 0:24 / /sys ro,nosuid,nodev,noexec,relatime - sysfs sysfs rw
320 313 0:7 / /sys/kernel/security ro,nosuid,nodev,noexec,relatime - securityfs securityfs rw
321 313 0:29 /../.. /sys/fs/cgroup ro,nosuid,nodev,noexec,relatime - cgroup2 cgroup2 rw
322 313 0:30 / /sys/fs/pstore ro,nosuid,nodev,noexec,relatime - pstore pstore rw
""",
    "/sys/fs": """\
258 130 0:56 / / rw,relatime - overlay overlay rw
259 258 0:59 / /proc rw,nosuid,nodev,noexec,relatime - proc proc rw
262 258 0:62 / /sys ro,nosuid,nodev,noexec,relatime - sysfs sysfs ro
263 262 0:29 / /sys/fs/cgroup ro,nosuid,nodev,noexec,relatime - cgroup2 cgroup rw
320 262 0:24 /fs /sys/fs ro,nosuid,nodev,noexec,relatime - sysfs sysfs rw
321 320 0:29 /../.. /sys/fs/cgroup ro,nosuid,nodev,noexec,relatime - cgroup2 cgroup2 rw
322 320 0:30 / /sys/fs/pstore ro,nosuid,nodev,noexec,relatime - pstore pstore rw
""",
}


@pytest.mark.parametrize("folder", HOST_FOLDER_OVER_THE_OWN_CGROUP)
def test_v2_a_folder_of_the_host_above_the_own_cgroup_hides_it(system, folder):
    # The host's tree shows no quota for this container under the name "/".
    system.write("/sys/fs/cgroup/cpuset.cpus.effective", "0-7")
    system.write("/sys/fs/cgroup/cgroup.procs", "1")
    d = captured(system, "0::/", HOST_FOLDER_OVER_THE_OWN_CGROUP[folder])
    assert (d.effective, d.decided_by, d.quota) == (8, "machine", None)
    assert d.notes == (
        "The cgroup v2 mount at /sys/fs/cgroup starts above this process's cgroup, and the levels between "
        "them cannot be seen. Only the level the mount shows was read.",
    )
    assert d.warnings == d.notes


@pytest.mark.parametrize("folder", HOST_FOLDER_OVER_THE_OWN_CGROUP)
def test_v2_in_the_hosts_cgroup_namespace_that_folder_hides_nothing(system, folder):
    # The same with --cgroupns=host: the tree starts at "/", and the path names the container's cgroup.
    leaf = f"/system.slice/docker-{DOCKER_ID}.scope"
    system.write(f"/sys/fs/cgroup{leaf}/cpu.max", "200000 100000")
    system.write(f"/sys/fs/cgroup{leaf}/cgroup.procs", "1")
    d = captured(system, f"0::{leaf}", HOST_FOLDER_OVER_THE_OWN_CGROUP[folder].replace("/../..", "/"))
    assert (d.effective, d.decided_by, d.notes) == (2, "quota", ())


@pytest.mark.parametrize("folder", ["/sys/fs/cgroup", "/sys/fs", "/sys", "/"])
def test_a_mount_made_later_on_a_folder_above_hides_the_cgroup(system, folder):
    system.mount_v2()
    system.mount(folder)
    system.process_in("/")
    d = run(system, own_folders=False)
    assert (d.effective, d.cgroup_version) == (8, None)
    assert d.warnings == ("No cgroup v2 mount shows this process's cgroup (/), so no limit was read there.",)
    # A cgroup mount made after that one is seen again.
    system.mount_v2()
    system.write("/sys/fs/cgroup/cpu.max", "200000 100000")
    d = run(system)
    assert (d.effective, d.notes) == (2, ())


def test_a_mount_on_another_folder_hides_nothing(system):
    system.mount_v2()
    for folder in ("/sys/fs/cgroup/child", "/sys/fs/cgroup2", "/sys/f", "/mnt", "/proc/sys"):
        system.mount(folder)
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "200000 100000")
    d = run(system)
    assert (d.effective, d.notes) == (2, ())


@pytest.mark.parametrize(
    "table",
    [
        # A chroot into a folder: the root of the process is no mount point, and no line is for "/".
        "40 30 0:22 / /proc rw - proc proc rw\n41 30 0:21 / /sys rw - sysfs sysfs rw\n"
        "42 41 0:29 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
        # The root mount is its own parent, as the kernel writes it for a mount that has none.
        "1 1 0:2 / / rw - rootfs rootfs rw\n2 1 0:21 / /sys rw - sysfs sysfs rw\n"
        "3 2 0:29 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n",
    ],
    ids=["chroot", "root-without-a-parent"],
)
def test_mount_tables_with_an_unusual_root(system, table):
    system.write("/sys/fs/cgroup/cpu.max", "200000 100000")
    system.write("/sys/fs/cgroup/cgroup.procs", "1")
    d = captured(system, "0::/", table)
    assert (d.effective, d.notes) == (2, ())


def test_a_mount_table_that_leads_in_a_circle_is_left_again(system):
    # The kernel hands out a long table in parts. A mount ID that is freed and
    # given to a new mount in between would be listed twice.
    system.write("/sys/fs/cgroup/cgroup.procs", "1")
    table = (
        "1 0 0:2 / / rw - rootfs rootfs rw\n2 1 0:3 / / rw - tmpfs tmpfs rw\n"
        "1 2 0:4 / / rw - tmpfs tmpfs rw\n3 1 0:29 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n"
    )
    assert captured(system, "0::/", table).effective == 8


def test_v2_limit_on_the_level_a_mount_shows_above_the_namespace(system):
    # The second mount starts one level above the cgroup namespace, at the
    # pod. The pod's quota binds this process too, and it is the tighter one.
    system.mount_v2(mount_point="/sys/fs/cgroup", root="/")
    system.mount_v2(mount_point="/pod", root="/..")
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "400000 100000")
    system.write("/pod/cpu.max", "200000 100000")
    system.write("/pod/sibling/cpu.max", "100000 100000")
    d = run(system)
    assert d.effective == 2
    assert d.quota_source.endswith("/pod/cpu.max")
    assert d.notes == ()


def test_v2_only_mount_starts_above_the_namespace(system):
    # `unshare --cgroup` without mounting cgroupfs again: the one mount shows
    # the parent of this process's cgroup. Its level is read, with a note
    # that the levels below it could not be.
    system.mount_v2(root="/..")
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "300000 100000")
    d = run(system)
    assert d.effective == 3
    assert len(d.notes) == 1
    assert "starts above this process's cgroup" in d.notes[0]
    # A tighter quota may sit on one of the levels in between.
    assert d.warnings == d.notes


def test_v2_mount_of_a_cgroup_whose_name_this_one_only_starts_with(system):
    # /kubepods/pod1 is not above /kubepods/pod12, although the text begins the same.
    system.mount_v2(root="/kubepods/pod1")
    system.process_in("/kubepods/pod12/container")
    system.write("/sys/fs/cgroup/cpu.max", "100000 100000")
    system.write("/sys/fs/cgroup/2/container/cpu.max", "100000 100000")
    d = run(system)
    assert d.effective == 8
    assert d.quota is None
    assert "No cgroup v2 mount shows this process's cgroup (/kubepods/pod12/container)" in d.notes[0]


def test_v2_mount_above_the_namespace_is_not_above_a_cgroup_outside_it(system):
    # The mount shows the parent of the namespace root. The process is two
    # levels up and down another branch, so that parent is not above it.
    system.mount_v2(root="/..")
    system.process_in("/../../elsewhere")
    system.write("/sys/fs/cgroup/cpu.max", "100000 100000")
    d = run(system)
    assert d.effective == 8
    assert d.quota is None
    assert "No cgroup v2 mount shows this process's cgroup (/../../elsewhere)" in d.notes[0]


def test_v2_cgroup_beside_the_namespace_root_under_a_mount_that_starts_above_it(system):
    # Here the mount's root is the parent of both, so the path can be followed.
    system.mount_v2(root="/..")
    system.process_in("/../sibling")
    system.write("/sys/fs/cgroup/cpu.max", "400000 100000")
    system.write("/sys/fs/cgroup/sibling/cpu.max", "200000 100000")
    d = run(system)
    assert d.effective == 2
    assert d.quota_source.endswith("/sys/fs/cgroup/sibling/cpu.max")
    assert d.notes == ()


def test_v2_mount_of_a_child_cgroup_is_ignored(system):
    # A second mount shows a child cgroup this process is not in.
    system.mount_v2(mount_point="/sys/fs/cgroup", root="/")
    system.mount_v2(mount_point="/mnt/child", root="/child")
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "400000 100000")
    system.write("/sys/fs/cgroup/child/cpu.max", "100000 100000")
    system.write("/mnt/child/cpu.max", "100000 100000")
    d = run(system)
    assert d.effective == 4
    assert d.notes == ()


@pytest.mark.parametrize("whole_tree_first", [True, False])
def test_v2_the_mount_that_shows_the_most_levels_is_used(system, whole_tree_first):
    # The whole tree is mounted, and so is the leaf alone. The pod level,
    # which only the whole tree shows, holds the tighter quota.
    leaf = "/kubepods/pod1/c1"
    mounts = [("/sys/fs/cgroup", "/"), ("/mnt/own", leaf)]
    for mount_point, root in mounts if whole_tree_first else reversed(mounts):
        system.mount_v2(mount_point=mount_point, root=root)
    system.process_in(leaf)
    system.write(f"/sys/fs/cgroup{leaf}/cpu.max", "400000 100000")
    system.write("/sys/fs/cgroup/kubepods/pod1/cpu.max", "200000 100000")
    system.write("/mnt/own/cpu.max", "400000 100000")
    d = run(system)
    assert d.effective == 2
    assert d.quota_source.endswith("/sys/fs/cgroup/kubepods/pod1/cpu.max")


def test_v2_ancestors_are_read_when_the_own_directory_is_missing(system):
    # The cgroup was removed while the process still runs. The levels above
    # it still bind the process.
    system.mount_v2()
    system.process_in("/pod/gone")
    system.write("/sys/fs/cgroup/pod/cpu.max", "200000 100000")
    assert run(system).effective == 2


def test_v2_mount_point_that_may_not_be_searched(system, tmp_path):
    # A second cgroup mount sits below a directory this user may not enter.
    system.mount_v2(mount_point="/locked/cgroup", root="/")
    system.mount_v2(mount_point="/sys/fs/cgroup", root="/")
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "200000 100000")
    system.write("/sys/fs/cgroup/cgroup.procs", "1")
    system.mkdir("/locked/cgroup")
    locked = tmp_path / "locked"
    locked.chmod(0o000)
    try:
        if os.access(locked, os.X_OK):
            pytest.skip("this user may enter any directory, as root may")
        d = run(system, own_folders=False)
    finally:
        locked.chmod(0o755)
    assert (d.effective, d.notes) == (2, ())


def test_v2_cgroup_name_too_long_for_the_filesystem(system):
    system.mount_v2()
    system.process_in("/" + "x" * 300)
    system.write("/sys/fs/cgroup/cpu.max", "200000 100000")
    d = run(system, own_folders=False)
    assert d.effective == 2
    assert "File name too long" in d.warnings[1]


def test_mount_point_with_an_escaped_space(system):
    system.mount_v2(mount_point="/sys/fs/my\\040cgroup")
    system.process_in("/")
    system.write("/sys/fs/my cgroup/cpu.max", "200000 100000")
    assert run(system).effective == 2


def test_mount_of_a_cgroup_with_an_escaped_space(system):
    # The kernel escapes a space in mountinfo, and not in /proc/self/cgroup.
    system.mount_v2(root="/my\\040job")
    system.process_in("/my job/step")
    system.write("/sys/fs/cgroup/cgroup.procs", "")
    system.write("/sys/fs/cgroup/step/cgroup.procs", "1")
    system.write("/sys/fs/cgroup/step/cpu.max", "200000 100000")
    d = run(system)
    assert (d.effective, d.notes) == (2, ())


# --- cgroup v1 ---------------------------------------------------------------


def v1_docker(system, quota: str, period: str = "100000") -> None:
    # Docker on cgroup v1 mounts the container's own cgroup at the mount
    # point, and /proc/self/cgroup keeps the host path.
    path = "/docker/0123456789abcdef"
    for controllers in ("cpu,cpuacct", "cpuset", "memory"):
        system.mount_v1(controllers, root=path)
        system.process_in(path, controllers)
    system.process_in("/docker/0123456789abcdef", "name=systemd", hierarchy=1)
    system.write("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", quota)
    system.write("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us", period)


def test_v1_docker_quota(system):
    v1_docker(system, "200000")
    d = run(system)
    assert d.effective == 2
    assert d.cgroup_version == "v1"
    assert d.quota_raw == "200000 100000"
    assert d.quota_source.endswith("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us")
    assert d.explain() == "2 CPUs (cgroup v1 quota of 2 CPUs on a machine with 8)"


def test_v1_minus_one_means_no_quota(system):
    v1_docker(system, "-1")
    d = run(system)
    assert d.effective == 8
    assert d.quota is None
    assert d.cgroup_version == "v1"
    assert d.notes == ()


@pytest.mark.parametrize(
    ("quota", "period", "up", "down"),
    [
        ("50000", "100000", 1, 1),
        ("250000", "100000", 3, 2),
        ("150000", "50000", 3, 3),
        ("50000", "20000", 3, 2),
    ],
)
def test_v1_quota_in_cpus_is_the_quota_over_the_period(system, quota, period, up, down):
    v1_docker(system, quota, period)
    assert run(system).effective == up
    assert run(system, rounding="down").effective == down


def test_v1_missing_period_uses_the_kernel_default(system):
    path = "/job"
    system.mount_v1("cpu,cpuacct")
    system.process_in(path, "cpu,cpuacct")
    system.write("/sys/fs/cgroup/cpu,cpuacct/job/cpu.cfs_quota_us", "300000")
    assert run(system).quota == 3


def test_v1_nested_host_view(system):
    # Kubernetes on cgroup v1 seen from a process whose mount shows the whole
    # hierarchy. The pod level holds the tighter quota.
    pod = "/kubepods/burstable/pod1234"
    leaf = f"{pod}/abcd"
    system.mount_v1("cpu,cpuacct")
    system.process_in(leaf, "cpu,cpuacct")
    base = "/sys/fs/cgroup/cpu,cpuacct"
    system.write(f"{base}{leaf}/cpu.cfs_quota_us", "400000")
    system.write(f"{base}{leaf}/cpu.cfs_period_us", "100000")
    system.write(f"{base}{pod}/cpu.cfs_quota_us", "200000")
    system.write(f"{base}{pod}/cpu.cfs_period_us", "100000")
    system.write(f"{base}/kubepods/cpu.cfs_quota_us", "-1")
    system.write(f"{base}/kubepods/cpu.cfs_period_us", "100000")
    d = run(system, machine=32, affinity=32)
    assert d.effective == 2
    assert d.quota_source.endswith(f"{pod}/cpu.cfs_quota_us")


@pytest.mark.parametrize("own_first", [True, False])
def test_v1_host_tree_mounted_beside_the_own_cgroup(system, own_first):
    mounts = [("/sys/fs/cgroup/cpu,cpuacct", "/"), ("/host/sys/fs/cgroup/cpu,cpuacct", "/../..")]
    for mount_point, root in mounts if own_first else reversed(mounts):
        system.mount_v1("cpu,cpuacct", mount_point=mount_point, root=root)
    system.process_in("/", "cpu,cpuacct")
    system.write("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "200000")
    system.write("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us", "100000")
    system.write("/host/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "-1")
    system.write("/host/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us", "100000")
    d = run(system)
    assert d.effective == 2
    assert d.cgroup_version == "v1"


def test_v1_mount_of_another_part_of_the_tree_is_not_read(system):
    system.mount_v1("cpu,cpuacct", root="/docker/other")
    system.process_in("/docker/mine", "cpu,cpuacct")
    system.write("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "100000")
    system.write("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us", "100000")
    d = run(system)
    assert d.effective == 8
    assert "No cgroup v1 cpu mount shows this process's cgroup (/docker/mine)" in d.notes[0]


def test_v1_cpu_controller_mounted_alone(system):
    system.mount_v1("cpu", mount_point="/sys/fs/cgroup/cpu")
    system.process_in("/", "cpu")
    system.write("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "100000")
    system.write("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "100000")
    assert run(system).effective == 1


def test_hybrid_reads_the_v1_cpu_controller(system):
    # systemd's hybrid layout: v1 controllers, plus a cgroup2 mount with none.
    system.mount_v2(mount_point="/sys/fs/cgroup/unified")
    system.mount_v1("cpu,cpuacct")
    system.process_in("/user.slice", "cpu,cpuacct")
    system.process_in("/user.slice/session-1.scope")
    system.mkdir("/sys/fs/cgroup/unified/user.slice/session-1.scope")
    system.write("/sys/fs/cgroup/cpu,cpuacct/user.slice/cpu.cfs_quota_us", "300000")
    system.write("/sys/fs/cgroup/cpu,cpuacct/user.slice/cpu.cfs_period_us", "100000")
    d = run(system)
    assert d.effective == 3
    assert d.cgroup_version == "v1"


def test_both_hierarchies_with_quotas_keep_the_tighter(system):
    system.mount_v2(mount_point="/sys/fs/cgroup/unified")
    system.mount_v1("cpu,cpuacct")
    system.process_in("/", "cpu,cpuacct")
    system.process_in("/")
    system.write("/sys/fs/cgroup/unified/cpu.max", "200000 100000")
    system.write("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "400000")
    system.write("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us", "100000")
    d = run(system)
    assert d.effective == 2
    assert d.cgroup_version == "v2"


V1_DOCKER_ID = "bb4638198719ddec63603d244906c2c712bfe2805026a3c34a82ebdb3b21cfe4"
V1_HIERARCHIES = (
    (11, "misc"),
    (10, "hugetlb"),
    (9, "freezer"),
    (8, "perf_event"),
    (7, "pids"),
    (6, "rdma"),
    (5, "devices"),
    (4, "cpu,cpuacct"),
    (3, "net_cls,net_prio"),
    (2, "blkio"),
    (1, "name=systemd"),
)


def captured(system, cgroup: str, mountinfo: str, **kwargs) -> Detection:
    """Detect against proc files written exactly as they were captured."""
    system.write("/proc/self/cgroup", cgroup)
    system.write("/proc/self/mountinfo", mountinfo)
    return detect(root=system.root, machine=8, affinity=8, environ={}, xoptions={}, **kwargs)


def test_v1_docker_container_captured(system):
    # docker run --cpus=1.5 with the cgroupfs driver. The container has no
    # cgroup2 mount, although /proc/self/cgroup still lists the "0::" line.
    path = f"/docker/{V1_DOCKER_ID}"
    cgroup = "".join(f"{number}:{name}:{path}\n" for number, name in V1_HIERARCHIES) + f"0::{path}\n"
    mounts = [
        (356, 34, "systemd", "xattr,name=systemd"),
        (357, 35, "blkio", "blkio"),
        (358, 36, "net_cls,net_prio", "net_cls,net_prio"),
        (359, 37, "cpu,cpuacct", "cpu,cpuacct"),
        (360, 38, "devices", "devices"),
        (361, 39, "rdma", "rdma"),
        (362, 40, "pids", "pids"),
        (363, 41, "perf_event", "perf_event"),
        (364, 42, "freezer", "freezer"),
        (365, 43, "hugetlb", "hugetlb"),
        (366, 44, "misc", "misc"),
    ]
    mountinfo = (
        "355 354 0:75 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime - tmpfs tmpfs rw,mode=755,inode64\n"
    )
    for number, device, directory, options in mounts:
        mountinfo += (
            f"{number} 355 0:{device} {path} /sys/fs/cgroup/{directory} ro,nosuid,nodev,noexec,relatime "
            f"master:{device - 20} - cgroup cgroup rw,{options}\n"
        )
    system.write("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "150000")
    system.write("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us", "100000")

    d = captured(system, cgroup, mountinfo)
    assert d.effective == 2
    assert d.quota == 1.5
    assert d.cgroup_version == "v1"
    assert d.quota_source.endswith("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us")
    assert d.explain() == "2 CPUs (cgroup v1 quota of 1.5 CPUs, rounded up, on a machine with 8)"
    assert captured(system, cgroup, mountinfo, rounding="down").effective == 1


def test_v1_systemd_service_in_a_limited_slice_captured(system):
    # systemd-run --slice=rightthreads-check.slice on the host, with
    # CPUQuota=100% on the slice. The service has no cgroup of its own in the
    # CPU hierarchy, so the quota sits on the slice, one level up from the
    # path the unified hierarchy gives.
    slice_path = "/rightthreads.slice/rightthreads-check.slice"
    service = f"{slice_path}/run-p3618-i3918.service"
    paths = {
        "pids": service,
        "name=systemd": service,
        "devices": "/rightthreads.slice",
        "cpu,cpuacct": slice_path,
    }
    cgroup = "".join(f"{number}:{name}:{paths.get(name, '/')}\n" for number, name in V1_HIERARCHIES)
    cgroup += f"0::{service}\n"
    mountinfo = (
        "37 26 0:32 / /sys/fs/cgroup ro,nosuid,nodev,noexec shared:12 - tmpfs tmpfs "
        "ro,size=4096k,nr_inodes=1024,mode=755,inode64\n"
        "38 37 0:33 / /sys/fs/cgroup/unified rw,nosuid,nodev,noexec,relatime shared:13 - cgroup2 cgroup2 "
        "rw,nsdelegate\n"
        "39 37 0:34 / /sys/fs/cgroup/systemd rw,nosuid,nodev,noexec,relatime shared:14 - cgroup cgroup "
        "rw,xattr,name=systemd\n"
        "42 37 0:37 / /sys/fs/cgroup/cpu,cpuacct rw,nosuid,nodev,noexec,relatime shared:17 - cgroup cgroup "
        "rw,cpu,cpuacct\n"
        "45 37 0:40 / /sys/fs/cgroup/pids rw,nosuid,nodev,noexec,relatime shared:20 - cgroup cgroup rw,pids\n"
    )
    base = "/sys/fs/cgroup/cpu,cpuacct"
    for directory, quota in ((slice_path, "100000"), ("/rightthreads.slice", "-1"), ("", "-1")):
        system.write(f"{base}{directory}/cpu.cfs_quota_us", quota)
        system.write(f"{base}{directory}/cpu.cfs_period_us", "100000")
    system.write(f"{base}{slice_path}/cgroup.procs", "3618")
    system.write(f"/sys/fs/cgroup/unified{service}/cgroup.procs", "3618")
    system.write("/sys/fs/cgroup/unified/cgroup.controllers", "cpuset memory")

    d = captured(system, cgroup, mountinfo)
    assert d.effective == 1
    assert d.quota == 1.0
    assert d.cgroup_version == "v1"
    assert d.quota_source.endswith(f"{base}{slice_path}/cpu.cfs_quota_us")
    assert d.notes == ()


# --- cpusets -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("cpus", "count"),
    [("0-3", 4), ("0", 1), ("0,2,4-7", 6), ("0-1,0-1", 2), ("3,1,2", 3), ("0-63", 64)],
)
def test_v2_cpuset(system, cpus, count):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "max 100000")
    system.write("/sys/fs/cgroup/cpuset.cpus.effective", cpus)
    d = run(system, machine=128, affinity=128)
    assert d.cpuset == count
    assert d.effective == count
    assert d.decided_by == "cpuset"
    assert d.explain().endswith("(cgroup v2 cpuset on a machine with 128)")


def test_v2_cpuset_and_quota_together(system):
    # Captured from `docker run --cpuset-cpus=0-1 --cpus=1.5`.
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "150000 100000")
    system.write("/sys/fs/cgroup/cpuset.cpus.effective", "0-1")
    d = run(system, affinity=2)
    assert d.effective == 2
    assert run(system, affinity=2, rounding="down").effective == 1


def test_v2_cpuset_read_from_the_nearest_level_that_has_one(system):
    system.mount_v2()
    system.process_in("/a/b")
    system.mkdir("/sys/fs/cgroup/a/b")
    system.write("/sys/fs/cgroup/a/cpuset.cpus.effective", "0-2")
    system.write("/sys/fs/cgroup/cpuset.cpus.effective", "0-7")
    assert run(system).cpuset == 3


def test_v2_empty_cpuset_file_is_skipped(system):
    system.mount_v2()
    system.process_in("/a")
    system.write("/sys/fs/cgroup/a/cpuset.cpus.effective", "")
    system.write("/sys/fs/cgroup/cpuset.cpus.effective", "0-3")
    assert run(system).cpuset == 4


def test_v1_cpuset_effective(system):
    system.mount_v1("cpuset")
    system.process_in("/job", "cpuset")
    system.write("/sys/fs/cgroup/cpuset/job/cpuset.effective_cpus", "4-5")
    system.write("/sys/fs/cgroup/cpuset/job/cpuset.cpus", "0-7")
    d = run(system)
    assert d.cpuset == 2
    assert d.effective == 2
    assert d.cgroup_version == "v1"
    assert d.explain() == "2 CPUs (cgroup v1 cpuset on a machine with 8)"


def test_v1_cpuset_falls_back_to_cpuset_cpus(system):
    system.mount_v1("cpuset")
    system.process_in("/job", "cpuset")
    system.write("/sys/fs/cgroup/cpuset/job/cpuset.cpus", "0-2")
    d = run(system)
    assert d.cpuset == 3
    assert d.explain() == "3 CPUs (cgroup v1 cpuset on a machine with 8)"


def test_hybrid_cpuset_in_the_unified_hierarchy_is_named_v2(system):
    # systemd's hybrid layout on a kernel without the v1 cpuset controller:
    # the CPU controller is v1, the cpuset is in the cgroup2 mount.
    system.mount_v1("cpu,cpuacct")
    system.mount_v2("/sys/fs/cgroup/unified")
    system.process_in("/job", "cpu,cpuacct")
    system.process_in("/job")
    system.write("/sys/fs/cgroup/cpu,cpuacct/job/cpu.cfs_quota_us", "-1")
    system.write("/sys/fs/cgroup/cpu,cpuacct/job/cpu.cfs_period_us", "100000")
    system.write("/sys/fs/cgroup/unified/job/cpuset.cpus.effective", "0-2")
    d = run(system)
    assert d.cgroup_version == "v1"
    assert d.decided_by == "cpuset"
    assert d.explain() == "3 CPUs (cgroup v2 cpuset on a machine with 8)"


# --- affinity and the machine ------------------------------------------------


def test_affinity_is_the_tightest_limit(system):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "400000 100000")
    d = run(system, machine=16, affinity=2)
    assert d.effective == 2
    assert d.decided_by == "affinity"
    assert d.explain() == "2 CPUs (scheduler affinity on a machine with 16)"


def test_quota_beats_a_looser_affinity(system):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "200000 100000")
    d = run(system, machine=16, affinity=4)
    assert d.effective == 2
    assert d.decided_by == "quota"


def test_no_affinity_on_this_platform(system):
    d = run(system, affinity=None)
    assert d.affinity is None
    assert d.effective == 8


@pytest.mark.parametrize("cpu_max", ["1600000 100000", "800000 100000"])
def test_quota_at_or_above_the_machine_is_not_a_limit(system, cpu_max):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", cpu_max)
    d = run(system)
    assert d.effective == 8
    assert d.decided_by == "machine"
    assert not d.limited


def test_a_quota_that_rounds_up_to_the_machine_is_shown_but_is_no_limit(system):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "750000 100000")
    d = run(system)
    assert d.quota == 7.5
    assert not d.limited
    assert d.explain() == "8 CPUs (cgroup v2 quota of 7.5 CPUs, rounded up, on a machine with 8)"
    assert run(system, rounding="down").explain() == (
        "7 CPUs (cgroup v2 quota of 7.5 CPUs, rounded down, on a machine with 8)"
    )


def test_machine_count_below_the_affinity_mask_is_a_limit(system):
    # Where lxcfs rewrites the CPU count, the machine reports the container's
    # share while the affinity mask still holds every CPU of the host. A
    # library that reads the mask would start one thread per host CPU.
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "200000 100000")
    d = run(system, machine=2, affinity=64)
    assert d.effective == 2
    assert d.decided_by == "machine"
    assert d.limited
    assert d.explain() == "2 CPUs (the machine reports 2, fewer than the 64 in the affinity mask)"


def test_no_cgroup_files_at_all(tmp_path):
    # As with a kernel that was built without cgroups.
    (tmp_path / "proc" / "self").mkdir(parents=True)
    d = detect(root=tmp_path, machine=12, affinity=None, environ={}, xoptions={})
    assert d.effective == 12
    assert d.cgroup_version is None
    assert d.quota is None
    assert d.cpuset is None
    assert d.notes == ()
    assert d.explain() == "12 CPUs (the whole machine, no lower limit found)"


def test_one_cpu_machine(tmp_path):
    d = detect(root=tmp_path, machine=1, affinity=1, environ={}, xoptions={})
    assert d.effective == 1
    assert d.explain() == "1 CPU (the whole machine, no lower limit found)"


def test_missing_mountinfo_tries_the_usual_mount_points(system):
    system.process_in("/")
    system.write("/sys/fs/cgroup/cgroup.controllers", "cpuset cpu io memory pids")
    system.write("/sys/fs/cgroup/cpu.max", "200000 100000")
    d = detect(root=system.done(mountinfo=False), machine=8, affinity=8, environ={}, xoptions={})
    assert d.effective == 2
    assert any("mountinfo" in note for note in d.notes)


def test_missing_mountinfo_v1(system):
    system.process_in("/", "cpu,cpuacct")
    system.write("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_quota_us", "100000")
    system.write("/sys/fs/cgroup/cpu,cpuacct/cpu.cfs_period_us", "100000")
    d = detect(root=system.done(mountinfo=False), machine=8, affinity=8, environ={}, xoptions={})
    assert d.effective == 1
    assert d.cgroup_version == "v1"


# --- files that cannot be used -----------------------------------------------


@pytest.mark.parametrize(
    "content", ["garbage", "200000 zero", "200000 0", "200000 -5", "1e5 100000", "\x00\x01"]
)
def test_unusable_cpu_max_is_skipped_with_a_note(system, content):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", content)
    d = run(system)
    assert d.effective == 8
    assert d.quota is None
    assert len(d.notes) == 1
    assert "cpu.max" in d.notes[0]


@pytest.mark.parametrize("content", ["0 100000", "-1 100000"])
def test_zero_or_negative_quota_is_no_quota(system, content):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", content)
    d = run(system)
    assert d.quota is None
    assert d.effective == 8


def test_empty_cpu_max_is_skipped(system):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "")
    d = run(system)
    assert d.effective == 8
    assert len(d.notes) == 1


@pytest.mark.parametrize("content", ["not a quota", "", "200000 0", "9" * 400])
def test_unusable_file_on_one_level_does_not_hide_another(system, content):
    system.mount_v2()
    system.process_in("/a/b")
    system.write("/sys/fs/cgroup/a/b/cpu.max", content)
    system.write("/sys/fs/cgroup/a/cpu.max", "200000 100000")
    d = run(system)
    assert d.effective == 2
    assert len(d.notes) == 1


@pytest.mark.parametrize("content", ["a-b", "3-1", "0-", "x"])
def test_unusable_cpuset_is_skipped_with_a_note(system, content):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpuset.cpus.effective", content)
    d = run(system)
    assert d.cpuset is None
    assert d.effective == 8
    assert len(d.notes) == 1


def test_unusable_v1_quota_is_skipped_with_a_note(system):
    v1_docker(system, "lots")
    d = run(system)
    assert d.effective == 8
    assert len(d.notes) == 1


@pytest.mark.parametrize("content", ["9" * 400 + " 100000", "200000 " + "9" * 400, "9" * 5000])
def test_absurdly_long_quota_numbers_are_skipped_with_a_note(system, content):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", content)
    d = run(system)
    assert d.effective == 8
    assert d.quota is None
    assert not d.limited
    assert len(d.notes) == 1
    # The note names the file and shows the start of what it holds.
    assert "cpu.max holds '" in d.notes[0]
    assert "9" * 60 not in d.notes[0]


def test_absurdly_long_v1_quota_is_skipped_with_a_note(system):
    v1_docker(system, "9" * 400, period="1")
    d = run(system)
    assert d.effective == 8
    assert len(d.notes) == 1


def test_a_huge_cpuset_range_is_counted_without_listing_it(system):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpuset.cpus.effective", "0-3000000000")
    start = time.monotonic()
    d = run(system)
    assert time.monotonic() - start < 2
    assert d.cpuset == 3_000_000_001
    assert d.effective == 8


@pytest.mark.parametrize(
    ("cpus", "count"), [("0-3,2-5", 6), ("0-10,2-3", 11), ("4,4,4", 1), ("7,0-1", 3), ("0-1,1-2,2-3", 4)]
)
def test_overlapping_cpuset_ranges_count_each_cpu_once(system, cpus, count):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpuset.cpus.effective", cpus)
    assert run(system).cpuset == count


def test_an_error_while_reading_cgroups_becomes_a_note(system, monkeypatch):
    def broken(root, notes, cpuset_notes):
        raise RuntimeError("the disk is on fire")

    monkeypatch.setattr(_detect, "_read_cgroup", broken)
    d = run(limited_system(system))
    assert d.effective == 8
    assert d.notes == ("The cgroup files could not be read (RuntimeError: the disk is on fire).",)


def test_unreadable_proc_cgroup_lines_are_ignored(system):
    system.mount_v2()
    system.write("/sys/fs/cgroup/cpu.max", "200000 100000")
    system._cgroups.extend(["nonsense", "", "0::/"])
    assert run(system).effective == 2


def test_unreadable_mountinfo_lines_are_ignored(system):
    # The second and third lack the separator, or what comes after it.
    system._mounts += [
        "nonsense",
        "40 28 0:40 / /mnt rw,relatime cgroup2 cgroup rw",
        "41 28 0:41 / /mnt rw - ",
    ]
    d = run(limited_system(system))
    assert (d.effective, d.notes) == (2, ())


# --- overrides ---------------------------------------------------------------


def limited_system(system):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", "200000 100000")
    return system


def test_python_cpu_count_replaces_detection(system):
    d = run(limited_system(system), environ={"PYTHON_CPU_COUNT": "1"})
    assert d.effective == 1
    assert d.decided_by == "PYTHON_CPU_COUNT"
    assert d.python_cpu_count == 1
    assert d.limited
    assert d.notes == ()
    assert d.explain() == "1 CPU (PYTHON_CPU_COUNT is set)"


def test_python_cpu_count_above_the_limit_is_used_and_noted(system):
    d = run(limited_system(system), environ={"PYTHON_CPU_COUNT": "6"})
    assert d.effective == 6
    assert d.detected_limit == 2
    assert d.notes == (
        "PYTHON_CPU_COUNT=6 is above the 2 CPUs of the cgroup quota, and is used because you set it.",
    )
    assert d.warnings == d.notes


@pytest.mark.parametrize(
    ("machine", "affinity", "cpuset", "found"),
    [
        (4, 4, None, "4 CPUs of the machine"),
        (4, 3, None, "3 CPUs of the scheduler affinity mask"),
        (4, 4, "0-1", "2 CPUs of the cgroup cpuset"),
        (1, 1, None, "1 CPU of the machine"),
    ],
)
def test_the_note_names_the_limit_python_cpu_count_is_above(system, machine, affinity, cpuset, found):
    system.mount_v2()
    system.process_in("/")
    if cpuset:
        system.write("/sys/fs/cgroup/cpuset.cpus.effective", cpuset)
    d = run(system, environ={"PYTHON_CPU_COUNT": "6"}, machine=machine, affinity=affinity)
    assert d.notes == (f"PYTHON_CPU_COUNT=6 is above the {found}, and is used because you set it.",)


def test_a_warning_is_a_note_that_may_make_the_count_wrong(system):
    # The process's own cgroup is not in the mount, so a quota there cannot be seen.
    system.mount_v2()
    system.process_in("/../..")
    unseen = run(system)
    assert (unseen.effective, len(unseen.notes), unseen.warnings) == (8, 1, unseen.notes)
    assert "No cgroup v2 mount shows this process's cgroup (/../..)" in unseen.warnings[0]
    assert unseen.as_dict()["warnings"] == list(unseen.warnings)
    # It does not matter to a count that was given.
    for environ in ({"RIGHTTHREADS_CPUS": "2"}, {"PYTHON_CPU_COUNT": "2"}):
        given = run(system, environ=environ)
        assert (given.effective, given.notes, given.warnings) == (2, unseen.notes, ())
    asked = detect(2, root=system.root, machine=8, affinity=8, environ={}, xoptions={})
    assert (asked.effective, asked.notes, asked.warnings) == (2, unseen.notes, ())


def test_an_ignored_value_is_a_warning_unless_something_stronger_was_given(system):
    bad = {"RIGHTTHREADS_CPUS": "500m", "PYTHON_CPU_COUNT": "two"}
    both = run(limited_system(system), environ=bad)
    assert (both.effective, len(both.notes)) == (2, 2)
    assert sorted(both.warnings) == sorted(both.notes)
    # RIGHTTHREADS_CPUS goes before PYTHON_CPU_COUNT, and cpus= before both.
    first = run(system, environ=dict(bad, RIGHTTHREADS_CPUS="3"))
    assert (first.effective, len(first.notes), first.warnings) == (3, 1, ())
    asked = detect(3, root=system.root, machine=8, affinity=8, environ=bad, xoptions={})
    assert asked.warnings == ()
    # A bad RIGHTTHREADS_CPUS is worth a warning also where PYTHON_CPU_COUNT gives the count.
    second = run(system, environ=dict(bad, PYTHON_CPU_COUNT="2"))
    assert (second.effective, len(second.warnings)) == (2, 1)
    assert second.warnings[0].startswith("RIGHTTHREADS_CPUS='500m' is not a number")


@pytest.mark.parametrize("mountinfo", [True, False])
def test_v2_without_a_cgroup_mount_the_missing_limit_is_a_warning(system, mountinfo):
    # `docker run --cpus=2 --tmpfs /sys/fs/cgroup`, and a chroot with a /sys of its own.
    system.process_in("/")
    system.mkdir("/sys/fs/cgroup")
    d = detect(root=system.done(mountinfo=mountinfo), machine=8, affinity=8, environ={}, xoptions={})
    assert (d.effective, d.cgroup_version) == (8, None)
    assert d.notes == ("No cgroup v2 mount shows this process's cgroup (/), so no limit was read there.",)
    assert d.warnings == d.notes


def test_v1_without_a_mount_for_the_cpu_controller_the_missing_limit_is_a_warning(system):
    system.process_in("/docker/abc", "cpu,cpuacct")
    system.process_in("/docker/abc", "cpuset")
    system.process_in("/docker/abc", "memory")
    system.mount_v1("memory", root="/docker/abc")
    d = run(system)
    assert d.effective == 8
    # Nothing is said of the cpuset. The affinity mask holds it too.
    assert d.notes == (
        "No cgroup v1 cpu mount shows this process's cgroup (/docker/abc), so no limit was read there.",
    )
    assert d.warnings == d.notes


@pytest.mark.parametrize("cgroup", ["", "3:memory:/docker/abc"])
def test_a_process_in_no_cgroup_with_the_cpu_controller_has_no_quota_to_miss(system, cgroup):
    # The file is empty, or names only a hierarchy that has no CPU quota.
    system._cgroups.append(cgroup)
    d = run(system)
    assert (d.effective, d.notes) == (8, ())


def test_a_hybrid_systems_v2_hierarchy_holds_no_quota_to_miss(system):
    system.process_in("/job", "cpu,cpuacct")
    system.process_in("/job")
    system.mount_v1("cpu,cpuacct")
    system.write("/sys/fs/cgroup/cpu,cpuacct/job/cpu.cfs_quota_us", "200000")
    d = run(system)
    assert (d.effective, d.notes) == (2, ())
    # A v2 mount of another part of the tree is noted, but the count does not rest on it.
    system.mount_v2("/sys/fs/cgroup/unified", root="/other")
    d = run(system)
    assert (d.effective, len(d.notes), d.warnings) == (2, 1, ())


def test_a_cpuset_that_cannot_be_read_is_no_warning(system):
    v1_docker(system, "-1")
    system.write("/sys/fs/cgroup/cpuset/cpuset.cpus", "a few")
    d = run(system)
    assert (d.effective, len(d.notes), d.warnings) == (8, 1, ())
    assert "could not be read as a CPU list" in d.notes[0]


def test_the_own_cgroup_missing_under_the_mount_is_a_warning(system):
    # As when another mount covers /sys and has an empty folder in this place.
    system.mount_v2()
    system.process_in("/")
    d = run(system, own_folders=False)
    assert (d.effective, d.quota) == (8, None)
    assert d.notes == (
        "This process's cgroup (/) was not found under the cgroup v2 mount at /sys/fs/cgroup, "
        "so a limit set on it was not read.",
    )
    assert d.warnings == d.notes


def unreadable(system, path):
    # Reading a folder as a file fails for every user. Taking the permission
    # away would not stop root.
    system.mkdir(path)


def test_v2_quota_file_that_cannot_be_read_is_a_warning(system):
    system.mount_v2()
    system.process_in("/pod/container")
    unreadable(system, "/sys/fs/cgroup/pod/container/cpu.max")
    d = run(system)
    assert (d.effective, len(d.notes)) == (8, 1)
    assert d.notes[0].endswith("/sys/fs/cgroup/pod/container/cpu.max could not be read (Is a directory).")
    assert d.warnings == d.notes
    # The level above it has a quota that can be read. The other may still be tighter.
    system.write("/sys/fs/cgroup/pod/cpu.max", "300000 100000")
    d = run(system)
    assert (d.effective, len(d.notes)) == (3, 1)
    assert d.warnings == d.notes


@pytest.mark.parametrize(("name", "effective"), [("cpu.cfs_quota_us", 8), ("cpu.cfs_period_us", 2)])
def test_v1_quota_file_that_cannot_be_read_is_a_warning(system, name, effective):
    system.mount_v1("cpu,cpuacct")
    system.process_in("/job", "cpu,cpuacct")
    folder = "/sys/fs/cgroup/cpu,cpuacct/job"
    unreadable(system, f"{folder}/{name}")
    if name != "cpu.cfs_quota_us":
        system.write(f"{folder}/cpu.cfs_quota_us", "200000")
    d = run(system)
    assert (d.effective, len(d.notes)) == (effective, 1)
    assert d.notes[0].endswith(f"{folder}/{name} could not be read (Is a directory).")
    assert d.warnings == d.notes


def test_a_quota_file_this_user_may_not_read_is_a_warning(system):
    source = limited_system(system).root / "sys/fs/cgroup/cpu.max"
    source.chmod(0o000)
    if os.access(source, os.R_OK):
        pytest.skip("this user may read any file, as root may")
    d = run(system)
    assert (d.effective, d.notes) == (8, (f"{source} could not be read (Permission denied).",))
    assert d.warnings == d.notes


@pytest.mark.parametrize(
    ("platform", "proc", "note"),
    [
        ("linux", "", "/proc is not mounted, so a CPU quota could not be looked for."),
        ("linux", "status", ""),  # A kernel without cgroups.
        ("linux", "cgroup/x", "/proc/self/cgroup could not be read (Is a directory)."),
        ("darwin", "", ""),
    ],
)
def test_the_file_that_names_the_cgroup_is_missing(system, monkeypatch, platform, proc, note):
    monkeypatch.setattr(sys, "platform", platform)
    if proc:
        system.write(f"/proc/self/{proc}", "")
    d = detect(root=system.root, machine=8, affinity=8, environ={}, xoptions={})
    assert (d.effective, d.cgroup_version, len(d.notes)) == (8, None, 1 if note else 0)
    assert "".join(d.notes).endswith(note)
    assert d.warnings == d.notes


def test_a_quota_of_0_is_no_quota():
    assert _detect._cpus_of(0, 100_000) is None
    assert _detect._cpus_of(200_000, 100_000) == 2


@pytest.mark.parametrize(("online", "machine"), [("0-7", 8), ("0-3,8-11", 8), ("0", 1)])
def test_the_machines_cpus_are_the_ones_the_kernel_lists_as_online(system, monkeypatch, online, machine):
    # musl and glibc 2.34 count the affinity mask when they are asked for the CPUs online.
    monkeypatch.setattr(os, "sysconf", lambda name: 3, raising=False)
    system.write("/sys/devices/system/cpu/online", online)
    d = detect(root=system.done(), affinity=3, environ={}, xoptions={})
    assert d.machine == machine
    assert d.effective == min(machine, 3)
    assert d.limited


@pytest.mark.parametrize("online", ["", "none", "7-0", "0-x"])
def test_without_a_readable_list_the_c_library_is_asked_for_the_cpus(system, monkeypatch, online):
    monkeypatch.setattr(os, "sysconf", lambda name: 6, raising=False)
    system.write("/sys/devices/system/cpu/online", online)
    assert detect(root=system.done(), affinity=6, environ={}, xoptions={}).machine == 6


@pytest.mark.parametrize("answer", [ValueError, OSError, -1])
def test_without_an_answer_from_the_c_library_either_python_is_asked(system, monkeypatch, answer):
    def sysconf(name):
        if answer == -1:
            return answer
        raise answer("no such name")

    monkeypatch.setattr(os, "sysconf", sysconf, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 5)
    assert detect(root=system.done(), affinity=5, environ={}, xoptions={}).machine == 5
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert detect(root=system.done(), affinity=None, environ={}, xoptions={}).machine == 1


def test_the_affinity_mask_is_counted(system, monkeypatch):
    seen = []

    def mask(process):
        seen.append(process)
        return {0, 2, 5}

    monkeypatch.setattr(os, "sched_getaffinity", mask, raising=False)
    d = detect(root=system.done(), machine=8, environ={}, xoptions={})
    assert (d.affinity, d.effective, d.decided_by, seen) == (3, 3, "affinity", [0])


@pytest.mark.parametrize("answer", ["missing", "refused", "empty"])
def test_without_an_affinity_mask_the_other_limits_count(system, monkeypatch, answer):
    def mask(process):
        if answer == "refused":
            raise PermissionError("not allowed")
        return set()

    if answer == "missing":  # As on macOS and Windows.
        monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    else:
        monkeypatch.setattr(os, "sched_getaffinity", mask, raising=False)
    d = detect(root=limited_system(system).done(), machine=8, environ={}, xoptions={})
    assert (d.affinity, d.effective, d.decided_by) == (None, 2, "quota")


def test_an_unreadable_level_is_a_warning_also_where_a_quota_was_found(system):
    system.mount_v2()
    system.process_in("/pod/container")
    system.write("/sys/fs/cgroup/pod/cpu.max", "200000 100000")
    system.write("/sys/fs/cgroup/pod/container/cpu.max", "a few")
    found = run(system)
    assert (found.effective, len(found.warnings)) == (2, 1)
    assert found.warnings == found.notes


@pytest.mark.parametrize(
    ("quota", "machine", "reason"),
    [
        ("750000", 8, "cgroup v2 quota of 7.5 CPUs, rounded up, on a machine with 8"),
        ("50000", 1, "cgroup v2 quota of 0.5 CPUs, rounded up, on a machine with 1"),
        ("800000", 8, "the whole machine, no lower limit found"),
        ("1600000", 8, "the whole machine, no lower limit found"),
    ],
)
def test_a_quota_that_rounds_up_to_the_machine_is_named_as_the_reason(system, quota, machine, reason):
    system.mount_v2()
    system.process_in("/")
    system.write("/sys/fs/cgroup/cpu.max", f"{quota} 100000")
    d = run(system, machine=machine, affinity=machine)
    assert (d.effective, d.decided_by, d.limited, d.reason) == (machine, "machine", False, reason)


@pytest.mark.parametrize("value", ["default", "", "  "])
def test_python_cpu_count_default_or_empty_is_no_override(system, value):
    d = run(limited_system(system), environ={"PYTHON_CPU_COUNT": value})
    assert d.effective == 2
    assert d.python_cpu_count is None
    assert d.notes == ()


# Python 3.13 and newer do not start with any of these.
@pytest.mark.parametrize("value", ["0", "-2", "two", "2.5", "4,2", "٤", "\uff14", "1_0"])
@pytest.mark.parametrize("option", [False, True], ids=["variable", "option"])
def test_python_cpu_count_invalid_is_ignored_with_a_note(system, value, option):
    given = {"xoptions": {"cpu_count": value}} if option else {"environ": {"PYTHON_CPU_COUNT": value}}
    d = run(limited_system(system), **given)
    assert d.effective == 2
    assert d.python_cpu_count is None
    assert len(d.notes) == 1


@pytest.mark.parametrize("value", ["+4", " 4", "04"])
def test_python_cpu_count_is_read_as_python_reads_it(system, value):
    d = run(limited_system(system), environ={"PYTHON_CPU_COUNT": value})
    assert (d.effective, d.decided_by) == (4, "PYTHON_CPU_COUNT")


def test_x_option_wins_over_the_environment_variable(system):
    d = run(limited_system(system), environ={"PYTHON_CPU_COUNT": "6"}, xoptions={"cpu_count": "3"})
    assert d.effective == 3
    assert d.decided_by == "-X cpu_count"


@pytest.mark.parametrize("value", [True, "", " "])
def test_x_option_without_a_value_is_passed_over(system, value):
    # Python 3.12 and older start with it, because they do not know the option.
    d = run(limited_system(system), environ={"PYTHON_CPU_COUNT": "6"}, xoptions={"cpu_count": value})
    assert (d.effective, d.decided_by, d.notes) == (6, "PYTHON_CPU_COUNT", d.warnings)
    d = run(system, xoptions={"cpu_count": value})
    assert (d.effective, d.notes) == (2, ())


def test_x_option_default_turns_the_override_off(system):
    d = run(limited_system(system), environ={"PYTHON_CPU_COUNT": "6"}, xoptions={"cpu_count": "default"})
    assert d.effective == 2
    assert d.python_cpu_count is None


def test_python_cpu_count_set_by_rightthreads_is_not_an_override(system):
    # An outer `rightthreads run` set it, as the marker says. Detect afresh.
    environ = {"PYTHON_CPU_COUNT": "4", "RIGHTTHREADS_MANAGED": "4:OMP_NUM_THREADS,PYTHON_CPU_COUNT"}
    d = run(limited_system(system), environ=environ)
    assert d.effective == 2
    assert d.decided_by == "quota"
    assert d.python_cpu_count is None


def test_python_cpu_count_changed_after_rightthreads_set_it_is_an_override(system):
    environ = {"PYTHON_CPU_COUNT": "3", "RIGHTTHREADS_MANAGED": "4:OMP_NUM_THREADS,PYTHON_CPU_COUNT"}
    d = run(limited_system(system), environ=environ)
    assert d.effective == 3
    assert d.decided_by == "PYTHON_CPU_COUNT"


def test_rightthreads_cpus_wins_over_python_cpu_count(system):
    d = run(limited_system(system), environ={"RIGHTTHREADS_CPUS": "5", "PYTHON_CPU_COUNT": "3"})
    assert d.effective == 5
    assert d.decided_by == "RIGHTTHREADS_CPUS"
    assert d.limited


@pytest.mark.parametrize(("value", "up", "down"), [("2.5", 3, 2), ("0.25", 1, 1), ("4", 4, 4)])
def test_rightthreads_cpus_is_rounded_like_a_quota(system, value, up, down):
    assert run(limited_system(system), environ={"RIGHTTHREADS_CPUS": value}).effective == up
    assert run(system, environ={"RIGHTTHREADS_CPUS": value}, rounding="down").effective == down


@pytest.mark.parametrize("value", ["zero", "0", "-1", "nan", "inf"])
def test_rightthreads_cpus_invalid_is_ignored_with_a_note(system, value):
    d = run(limited_system(system), environ={"RIGHTTHREADS_CPUS": value})
    assert d.effective == 2
    assert len(d.notes) == 1
    assert "RIGHTTHREADS_CPUS" in d.notes[0]


def test_cpus_argument_wins_over_everything(system):
    environ = {"RIGHTTHREADS_CPUS": "5", "PYTHON_CPU_COUNT": "3"}
    d = detect(7, root=limited_system(system).done(), machine=8, affinity=8, environ=environ, xoptions={})
    assert d.effective == 7
    assert d.decided_by == "cpus"
    assert d.limited
    assert d.explain() == "7 CPUs (the count you gave)"


def test_cpus_argument_may_exceed_the_machine(tmp_path):
    d = detect(16, root=tmp_path, machine=4, affinity=4, environ={}, xoptions={})
    assert d.effective == 16
    assert d.detected_limit == 4


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), "2", True, 10**400, 2**21, [2]])
def test_cpus_argument_must_be_a_positive_number(tmp_path, bad):
    with pytest.raises(ValueError, match="cpus must be a number above 0"):
        detect(bad, root=tmp_path, machine=4, affinity=4, environ={}, xoptions={})


def test_cpus_argument_error_does_not_print_a_huge_number(tmp_path):
    with pytest.raises(ValueError) as caught:
        detect(10**400, root=tmp_path, machine=4, affinity=4, environ={}, xoptions={})
    assert len(str(caught.value)) < 120


def test_cpus_argument_may_be_any_real_number_type(tmp_path):
    d = detect(fractions.Fraction(5, 2), root=tmp_path, machine=4, affinity=4, environ={}, xoptions={})
    assert d.effective == 3
    assert d.requested == 2.5


def test_cpus_argument_may_be_a_numpy_number(tmp_path):
    numpy = pytest.importorskip("numpy")
    for value, expected in ((numpy.int64(2), 2), (numpy.float32(2.5), 3), (numpy.int32(5), 5)):
        d = detect(value, root=tmp_path, machine=4, affinity=4, environ={}, xoptions={})
        assert d.effective == expected
        assert type(d.effective) is int
        assert type(d.requested) is float
    assert cpu_count(numpy.int32(2)) == 2


@pytest.mark.parametrize("value", ["1e308", "9" * 400, "2000000"])
def test_rightthreads_cpus_above_any_machine_is_ignored_with_a_note(system, value):
    d = run(limited_system(system), environ={"RIGHTTHREADS_CPUS": value})
    assert d.effective == 2
    assert d.decided_by == "quota"
    assert len(d.notes) == 1
    assert "9" * 60 not in d.notes[0]


def test_python_cpu_count_above_any_machine_is_ignored_with_a_note(system):
    d = run(limited_system(system), environ={"PYTHON_CPU_COUNT": "9" * 30})
    assert d.effective == 2
    assert len(d.notes) == 1


@pytest.mark.parametrize(
    ("count", "text"),
    [
        (2.0, "2 CPUs"),
        (1.0, "1 CPU"),
        (1, "1 CPU"),
        (2.5, "2.5 CPUs"),
        (0.5, "0.5 CPUs"),
        (0.999, "0.999 CPUs"),
        (0.004, "0.004 CPUs"),
        (1.3333333, "1.333 CPUs"),
        (100 / 3, "33.33 CPUs"),
        (0.012309, "0.0123 CPUs"),
        (0.00012345, "0.000123 CPUs"),
        (7.5, "7.5 CPUs"),
        (100.0, "100 CPUs"),
        (None, "none"),
    ],
)
def test_cpu_counts_are_written_without_misstating_them(count, text):
    assert format_cpus(count) == text


def test_the_largest_count_is_accepted_everywhere(system):
    most = _detect.MAX_CPUS
    assert run(system, cpus=most).effective == most
    assert run(system, environ={"RIGHTTHREADS_CPUS": str(most)}).effective == most
    assert run(system, environ={"PYTHON_CPU_COUNT": str(most)}).effective == most


def test_unknown_rounding_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        detect(root=tmp_path, rounding="nearest")


# --- the result object and the real system -----------------------------------


def test_detection_is_json_serialisable(system):
    d = run(limited_system(system), environ={"RIGHTTHREADS_CPUS": "many"})
    data = d.as_dict()
    assert json.loads(json.dumps(data)) == data
    assert data["effective"] == 2
    assert data["limited"] is True
    assert data["quota_raw"] == "200000 100000"
    assert data["notes"] == data["warnings"] == list(d.notes) != []


def test_real_system_gives_a_sane_count():
    d = detect()
    assert d.effective >= 1
    assert d.machine >= 1
    assert cpu_count() == d.effective
    assert cpu_count(3) == 3
    assert cpu_count(2.5) == 3
    assert cpu_count(2.5, rounding="down") == 2
