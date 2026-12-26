"""The report: library readings and the text they turn into."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import signal
import subprocess
import sys
import time
import types

import pytest

import rightthreads
from rightthreads import _apply, _probe, _report
from rightthreads._detect import Detection, detect
from rightthreads._env import CALLING_THREAD, SIZED_BY_PROGRAM, Change, apply_plan, plan_env
from rightthreads._probe import Reading
from rightthreads._report import LibraryRow, Report, format_detection, summary_line
from rightthreads._stderr import say

# Seconds before a test gives up on a process. Only a guard, so a busy machine has all the time it needs.
PATIENCE = 600


@pytest.fixture(autouse=True)
def no_default_limit(monkeypatch):
    """Let a test that relies on the default of two minutes fail everywhere, not only on a busy machine."""
    for function in (_probe.read_libraries, _probe.installed):
        monkeypatch.setitem(function.__kwdefaults__, "timeout", 0.001)


QUOTA = Detection(
    effective=2,
    decided_by="quota",
    machine=8,
    affinity=8,
    cpuset=8,
    cpuset_source="/sys/fs/cgroup/cpuset.cpus.effective",
    quota=2.0,
    quota_source="/sys/fs/cgroup/cpu.max",
    quota_raw="200000 100000",
    cgroup_version="v2",
)
NO_LIMIT = Detection(effective=8, decided_by="machine", machine=8)


def test_format_detection_with_a_quota():
    assert format_detection(QUOTA) == (
        "Detected\n"
        "  machine             8 CPUs\n"
        "  scheduler affinity  8 CPUs\n"
        "  cgroup v2 cpuset    8 CPUs  /sys/fs/cgroup/cpuset.cpus.effective\n"
        '  cgroup v2 quota     2 CPUs  /sys/fs/cgroup/cpu.max holds "200000 100000"\n'
        "\n"
        "Usable: 2 CPUs (cgroup v2 quota of 2 CPUs on a machine with 8)"
    )


def test_format_detection_without_cgroups():
    assert format_detection(NO_LIMIT) == (
        "Detected\n"
        "  machine             8 CPUs\n"
        "  scheduler affinity  not available on this platform\n"
        "  cgroup              none found\n"
        "\n"
        "Usable: 8 CPUs (the whole machine, no lower limit found)"
    )


def test_format_detection_in_a_cgroup_without_a_limit():
    in_v2 = Detection(effective=8, decided_by="machine", machine=8, affinity=8, cgroup_version="v2")
    assert format_detection(in_v2) == (
        "Detected\n"
        "  machine             8 CPUs\n"
        "  scheduler affinity  8 CPUs\n"
        "  cgroup v2 cpuset    none\n"
        "  cgroup v2 quota     none\n"
        "\n"
        "Usable: 8 CPUs (the whole machine, no lower limit found)"
    )


def test_format_detection_names_the_hierarchy_each_number_came_from():
    # A hybrid system: the quota is read from cgroup v1, the cpuset from v2.
    hybrid = Detection(
        effective=2,
        decided_by="cpuset",
        machine=8,
        affinity=8,
        cpuset=2,
        cpuset_source="/sys/fs/cgroup/unified/docker/abc/cpuset.cpus.effective",
        quota=4.0,
        quota_source="/sys/fs/cgroup/cpu/docker/abc/cpu.cfs_quota_us",
        quota_raw="400000",
        cgroup_version="v1",
    )
    text = format_detection(hybrid)
    assert "  cgroup v2 cpuset    2 CPUs  /sys/fs/cgroup/unified/docker/abc/cpuset.cpus.effective\n" in text
    assert (
        '  cgroup v1 quota     4 CPUs  /sys/fs/cgroup/cpu/docker/abc/cpu.cfs_quota_us holds "400000"' in text
    )
    assert text.endswith("Usable: 2 CPUs (cgroup v2 cpuset on a machine with 8)")
    for name, version in (("cpuset.effective_cpus", "v1"), ("cpuset.cpus", "v1")):
        v1 = Detection(
            effective=2,
            decided_by="cpuset",
            machine=8,
            cpuset=2,
            cpuset_source=f"/x/{name}",
            cgroup_version="v1",
        )
        assert v1.cpuset_version == version
        assert f"cgroup {version} cpuset" in format_detection(v1)


def test_format_detection_says_when_an_earlier_call_holds_the_pools():
    assert format_detection(QUOTA, 1, 1).endswith(
        "Usable: 2 CPUs (cgroup v2 quota of 2 CPUs on a machine with 8)\n"
        "Pools held to 1 thread by an earlier rightthreads call. --force, or force=True, ignores that."
    )
    eight = Detection(effective=8, decided_by="cpus", machine=8, requested=8.0)
    assert format_detection(eight, 2, 2).endswith(
        "Pools held to 2 threads by an earlier rightthreads call. --force, or force=True, ignores that.\n"
        "Shared by 2 worker processes: 2 threads for each pool"
    )


def test_format_detection_shows_overrides_and_notes():
    d = Detection(
        effective=6,
        decided_by="PYTHON_CPU_COUNT",
        machine=8,
        affinity=8,
        python_cpu_count=6,
        python_cpu_count_source="PYTHON_CPU_COUNT",
        notes=(
            "PYTHON_CPU_COUNT=6 is above the 2 CPUs of the cgroup quota, and is used because you set it.",
        ),
    )
    text = format_detection(d)
    assert "  PYTHON_CPU_COUNT    6\n" in text
    assert "Usable: 6 CPUs (PYTHON_CPU_COUNT is set)" in text
    assert text.endswith(
        "Note: PYTHON_CPU_COUNT=6 is above the 2 CPUs of the cgroup quota, and is used because you set it."
    )

    option = Detection(3, "-X cpu_count", 8, python_cpu_count=3, python_cpu_count_source="-X cpu_count")
    assert "  -X cpu_count        3\n" in format_detection(option)
    asked = Detection(effective=3, decided_by="cpus", machine=8, requested=2.5)
    assert "  --cpus / cpus=      2.5 CPUs\n" in format_detection(asked)
    from_env = Detection(effective=1, decided_by="RIGHTTHREADS_CPUS", machine=8, requested=1.0)
    assert "  RIGHTTHREADS_CPUS   1 CPU\n" in format_detection(from_env)


def test_summary_line():
    changes = plan_env(2, {"MKL_NUM_THREADS": "9"})
    assert summary_line(QUOTA, changes) == (
        "rightthreads: 2 CPUs (cgroup v2 quota of 2 CPUs on a machine with 8). "
        "Set 8 variables to 2. Kept MKL_NUM_THREADS=9 (set by you)."
    )
    assert (
        summary_line(NO_LIMIT, [])
        == "rightthreads: 8 CPUs (the whole machine, no lower limit found). Nothing changed."
    )
    one = plan_env(2, {var.name: "5" for var in rightthreads.VARIABLES[1:]})
    assert "Set OMP_NUM_THREADS to 2." in summary_line(QUOTA, one)


@pytest.mark.parametrize(("pools", "words"), [(1, "1 loaded pool"), (2, "2 loaded pools")])
def test_summary_line_counts_the_pools_the_program_sized(pools, words):
    kept = [Change(f"pool {n}", "runtime", "kept", "6", "6", SIZED_BY_PROGRAM) for n in range(pools)]
    assert summary_line(QUOTA, kept).endswith(f" Kept {words} that your program sized.")


def test_summary_line_calls_no_variable_already_set_that_you_have_set():
    environ = {name: "3" for name in (change.name for change in plan_env(2, {}))}
    assert "already set" not in summary_line(QUOTA, plan_env(2, environ))


def test_summary_line_with_workers():
    eight = Detection(effective=8, decided_by="quota", machine=64, quota=8.0, cgroup_version="v2")
    changes = plan_env(8, {}, threads=2)
    assert summary_line(eight, changes, workers=4) == (
        "rightthreads: 8 CPUs (cgroup v2 quota of 8 CPUs on a machine with 64), shared by 4 workers. "
        "Set 7 variables to 2 and PYTHON_CPU_COUNT to 8."
    )
    assert summary_line(eight, changes, applied=False, workers=4).endswith(
        "Would set 7 variables to 2 and PYTHON_CPU_COUNT to 8."
    )
    unlimited = plan_env(8, {}, threads=2, limited=False)
    assert summary_line(NO_LIMIT, unlimited, workers=4) == (
        "rightthreads: 8 CPUs (the whole machine, no lower limit found), shared by 4 workers. "
        "Set 7 variables to 2."
    )


def test_summary_line_says_what_was_removed_and_what_reached_one_thread_only():
    environ: dict[str, str] = {}
    apply_plan(plan_env(2, environ, skip="OMP_NUM_THREADS"), environ)
    environ["OMP_NUM_THREADS"] = "6"
    plan = plan_env(2, environ)
    assert summary_line(QUOTA, plan) == (
        "rightthreads: 2 CPUs (cgroup v2 quota of 2 CPUs on a machine with 8). "
        "The variables were already set. Removed 4 variables to follow another variable. "
        "Kept OMP_NUM_THREADS=6 (set by you)."
    )
    assert "Would remove 4 variables to follow another variable." in summary_line(QUOTA, plan, applied=False)
    one = [change for change in plan if change.name != "MKL_NUM_THREADS" or change.action != "unset"]
    one = [change for change in one if change.name not in ("BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")]
    assert "Removed OPENBLAS_NUM_THREADS to follow another variable." in summary_line(QUOTA, one)

    def pool(name, detail=""):
        return Change(name, "runtime", "set", "8", "2", detail)

    ending = summary_line(QUOTA, [pool("torch intra-op"), pool("numba", CALLING_THREAD)])
    assert ending.endswith("Resized 2 loaded pools, 1 of them for the calling thread only.")
    assert summary_line(QUOTA, [pool("numba", CALLING_THREAD)]).endswith(
        "Resized 1 loaded pool, for the calling thread only."
    )
    assert summary_line(QUOTA, [pool("torch intra-op")]).endswith("Resized 1 loaded pool.")


def test_summary_line_repeats_the_warnings(system):
    # PYTHON_CPU_COUNT=16 on a machine with 8 CPUs sets every pool to 16.
    def found(environ, cpus=None):
        root = system.done()
        return detect(cpus, root=root, machine=8, affinity=8, environ=environ, xoptions={})

    environ = {"PYTHON_CPU_COUNT": "16"}
    assert summary_line(found(environ), plan_env(16, environ)) == (
        "rightthreads: 16 CPUs (PYTHON_CPU_COUNT is set). "
        "Warning: PYTHON_CPU_COUNT=16 is above the 8 CPUs of the machine, and is used because you set it. "
        "Set 7 variables to 16. Kept PYTHON_CPU_COUNT=16 (set by you)."
    )
    ignored = "is not a number above 0 and at most 1048576, and was ignored."
    assert summary_line(found({"RIGHTTHREADS_CPUS": "2cpus"}), []) == (
        "rightthreads: 8 CPUs (the whole machine, no lower limit found). "
        f"Warning: RIGHTTHREADS_CPUS='2cpus' {ignored} Nothing changed."
    )
    # At or below the CPUs found, and for a count given to rightthreads itself, there is no warning.
    assert "Warning" not in summary_line(found({"PYTHON_CPU_COUNT": "2"}), [])
    assert "Warning" not in summary_line(found({"RIGHTTHREADS_CPUS": "16"}), [])
    assert "Warning" not in summary_line(found({}, cpus=16), [])


def test_summary_line_keeps_a_hostile_value_on_one_line():
    changes = plan_env(2, {"OMP_NUM_THREADS": "6\nrm -rf /", "MKL_NUM_THREADS": "9" * 300})
    line = summary_line(QUOTA, changes)
    assert "\n" not in line
    assert "Kept OMP_NUM_THREADS=6?rm -rf /, MKL_NUM_THREADS=" + "9" * 37 + "... (set by you)." in line


def test_summary_line_with_an_earlier_call():
    eight = Detection(effective=8, decided_by="cpus", machine=8, requested=8.0)
    environ: dict[str, str] = {}
    apply_plan(plan_env(8, environ, threads=2), environ)
    assert summary_line(eight, plan_env(8, environ, threads=2), workers=2, earlier=2) == (
        "rightthreads: 8 CPUs (the count you gave), shared by 2 workers, "
        "pools held to 2 by an earlier rightthreads call. The variables were already set."
    )


def test_summary_line_names_each_value_that_was_set():
    big = Detection(effective=96, decided_by="quota", machine=256, quota=96.0, cgroup_version="v2")
    assert summary_line(big, plan_env(96, {})).endswith(
        "Set 8 variables to 96 and NUMEXPR_NUM_THREADS to 64."
    )
    shared = summary_line(big, plan_env(96, {}, threads=1), workers=96)
    assert shared.endswith("shared by 96 workers. Set 7 variables to 1 and PYTHON_CPU_COUNT to 96.")
    huge = Detection(effective=256, decided_by="quota", machine=512, quota=256.0, cgroup_version="v2")
    assert summary_line(huge, plan_env(256, {}, threads=128), workers=2).endswith(
        "Set 7 variables to 128, NUMEXPR_NUM_THREADS to 64 and PYTHON_CPU_COUNT to 256."
    )


def test_format_detection_names_the_share_of_each_worker():
    assert format_detection(QUOTA, 2).endswith(
        "Usable: 2 CPUs (cgroup v2 quota of 2 CPUs on a machine with 8)\n"
        "Shared by 2 worker processes: 1 thread for each pool"
    )
    assert "Shared by" not in format_detection(QUOTA)
    assert "Shared by 3 worker processes: 2 threads for each pool" in format_detection(NO_LIMIT, 3)


def test_report_with_workers_acts_without_a_limit():
    changes = tuple(plan_env(8, {}, threads=2, limited=False))
    result = Report(NO_LIMIT, changes, (), libraries_read=False, workers=4)
    text = str(result)
    assert "No limit found, so rightthreads would change nothing here." not in text
    assert "OMP_NUM_THREADS           2  set" in text
    assert "PYTHON_CPU_COUNT          -  left: the count is the whole machine" in text
    data = result.as_dict()
    assert (data["cpus"], data["workers"], data["threads"]) == (8, 4, 2)


def test_report_text_without_a_limit():
    text = str(
        Report(NO_LIMIT, (), (LibraryRow("numexpr", "2.14", "threads", 8, None),), libraries_read=True)
    )
    assert "No limit found, so rightthreads would change nothing here." in text
    assert "library       pool     threads now\n  numexpr 2.14  threads  8" in text
    assert "with rightthreads" not in text


def test_report_text_with_a_limit():
    rows = (
        LibraryRow("numpy", "2.5.5", "openblas 0.3.34", 8, 2),
        LibraryRow("torch", "2.15.0", "intra-op", 8, 2),
        LibraryRow(
            "torch", "2.15.0", "inter-op", 8, 8, "no variable for this pool. apply() sizes it after import."
        ),
        LibraryRow("scipy", "1.18", "", None, None, "shares NumPy's BLAS pool"),
    )
    text = str(Report(QUOTA, tuple(plan_env(2, {})), rows, libraries_read=True))
    assert "Environment variables that `rightthreads run` would give the command\n  OMP_NUM_THREADS" in text
    assert "  library       pool             threads now  with rightthreads\n" in text
    assert "  numpy 2.5.5   openblas 0.3.34  8            2\n" in text
    assert "  torch 2.15.0  intra-op         8            2\n" in text
    assert (
        "                inter-op         8            8                  no variable for this pool." in text
    )
    assert text.endswith("  scipy 1.18  shares NumPy's BLAS pool")
    assert all(line == line.rstrip() for line in text.splitlines())


def test_report_text_when_no_library_is_installed():
    text = str(Report(QUOTA, (), (), libraries_read=True))
    assert "None of the libraries rightthreads can read are installed here." in text
    # No heading of a table that has no rows.
    unread = LibraryRow("scipy", "1.18", "", None, None, "shares NumPy's BLAS pool")
    assert "threads now" not in str(Report(QUOTA, (), (unread,), libraries_read=True))
    # Without a word about it, no library was asked.
    assert "Libraries" not in str(Report(QUOTA, ()))


def test_library_rows_pair_the_two_readings():
    readings = {
        "torch": {
            "now": Reading("torch", "2.15", (("intra-op", 8), ("inter-op", 8))),
            "planned": Reading("torch", "2.15", (("intra-op", 2), ("inter-op", 8))),
        },
        "polars": {
            "now": Reading("polars", "2.2", (("thread pool", 2),)),
            "planned": Reading("polars", "2.2", (("thread pool", 2),)),
        },
        "numpy": {
            "now": Reading("numpy", "2.5", (), "threadpoolctl cannot read accelerate"),
            "planned": Reading("numpy"),
        },
        "numba": {"now": Reading("numba", error="ImportError: broken"), "planned": Reading("numba")},
        "pyarrow": {
            "now": Reading("pyarrow", "26", (("CPU pool", 8),)),
            "planned": Reading("pyarrow", error="boom"),
        },
    }
    rows = _report._library_rows(readings, True, threads=2, cpus=2)
    assert rows[0] == LibraryRow("torch", "2.15", "intra-op", 8, 2)
    assert rows[1].planned == 8
    assert rows[1].note.startswith("no variable for this pool")
    assert rows[2] == LibraryRow("polars", "2.2", "thread pool", 2, 2)
    assert rows[3] == LibraryRow("numpy", "2.5", "", None, None, "threadpoolctl cannot read accelerate")
    assert rows[4] == LibraryRow("numba", None, "", None, None, "could not be read: ImportError: broken")
    # A reading that failed under the plan is a missing number with its reason.
    assert rows[5] == LibraryRow("pyarrow", "26", "CPU pool", 8, None, "not read with rightthreads: boom")
    # A pool that already fits is not explained as if it should have changed.
    assert _report._library_rows(readings, True, threads=8, cpus=8)[1].note == ""

    unlimited = _report._library_rows(readings, False)
    assert unlimited[0] == LibraryRow("torch", "2.15", "intra-op", 8, None)
    assert unlimited[1].note == ""


def test_library_rows_say_why_a_count_stays_the_same():
    def readings(version, now, planned):
        return {
            "python": {
                "now": Reading("python", version, (("os.cpu_count()", now),)),
                "planned": Reading("python", version, (("os.cpu_count()", planned),)),
            }
        }

    rows = _report._library_rows
    old = rows(readings("3.12.16", 8, 8), True, threads=2, cpus=2)
    assert old[0].note == "PYTHON_CPU_COUNT is read by Python 3.13 and newer"
    assert rows(readings("3.13.1", 8, 2), True, threads=2, cpus=2)[0].note == ""
    # The CPU count is compared with the CPUs, not with the threads of each worker.
    assert rows(readings("3.12.16", 8, 8), True, threads=1, cpus=2)[0].note != ""
    assert rows(readings("3.12.16", 2, 2), True, threads=1, cpus=2)[0].note == ""
    # Nothing to explain when no limit was found, or when nothing would be set.
    assert rows(readings("3.12.16", 8, 8), True, threads=2, cpus=None)[0].note == ""
    assert rows(readings("3.12.16", 8, 8), True, threads=2, cpus=8)[0].note == ""
    assert rows(readings("3.12.16", 8, 8), False)[0].note == ""
    assert rows(readings("not a version", 8, 8), True, threads=2, cpus=2)[0].note == ""
    # Python 3.13 reads the variable, so there the count stayed for another reason.
    assert rows(readings("3.13.18", 8, 8), True, threads=2, cpus=2)[0].note == ""


def test_only_torchs_inter_op_pool_is_said_to_have_no_variable():
    pools = (("intra-op", 8), ("inter-op", 8))
    same = {"now": Reading("torch", "2.15", pools), "planned": Reading("torch", "2.15", pools)}
    rows = _report._library_rows({"torch": same, "tensorflow": same}, True, threads=2, cpus=2)
    reason = "no variable for this pool. apply() sizes it after import."
    assert [(row.library, row.pool) for row in rows if row.note == reason] == [("torch", "inter-op")]


@pytest.mark.parametrize(
    ("version", "reads"), [("1.28.0", False), ("1.29.0", True), ("2.0.0", True), ("?", True)]
)
def test_an_onnxruntime_that_reads_no_variable_is_pointed_out(version, reads):
    same = {name: Reading("onnxruntime", version, (("default session", 8),)) for name in ("now", "planned")}
    (row,) = _report._library_rows({"onnxruntime": same}, True, threads=2, cpus=2)
    reason = "its variables are read by version 1.29 and newer. Use ort_session_options()."
    assert row.note == ("" if reads else reason)


def test_joblibs_own_count_is_compared_with_the_cpus():
    # An older joblib does not read a cgroup v2 quota.
    pools = (("workers for n_jobs=-1", 8), ("OMP_NUM_THREADS in each of 2 workers", 1))
    same = {name: Reading("joblib", "1.1.1", pools) for name in ("now", "planned")}
    rows = _report._library_rows({"joblib": same}, True, threads=1, cpus=2)
    assert [row.note for row in rows] == ["joblib counts the CPUs itself. LOKY_MAX_CPU_COUNT limits it.", ""]
    # Eight CPUs shared by eight workers is one worker for each CPU.
    assert [row.note for row in _report._library_rows({"joblib": same}, True, threads=1, cpus=8)] == ["", ""]


def test_library_rows_flag_joblib_workers_that_get_more_threads():
    def readings(now, planned):
        pool = "OMP_NUM_THREADS in each of 2 workers"
        return {
            "joblib": {
                "now": Reading("joblib", "1.6.0", (("workers for n_jobs=-1", 2), (pool, now))),
                "planned": Reading("joblib", "1.6.0", (("workers for n_jobs=-1", 2), (pool, planned))),
            }
        }

    rows = _report._library_rows(readings(1, 2), True, threads=2, cpus=2)
    assert [row.note for row in rows] == ["", "above joblib's own share. See --workers."]
    # With --workers 2 the variable is 1, which is what joblib picks itself.
    assert [row.note for row in _report._library_rows(readings(1, 1), True, threads=1, cpus=2)] == ["", ""]
    # Fewer threads than joblib's own share needs no warning.
    assert [row.note for row in _report._library_rows(readings(4, 2), True, threads=2, cpus=2)] == ["", ""]
    assert [row.note for row in _report._library_rows(readings(1, 2), False)] == ["", ""]


def test_real_joblib_workers_inherit_a_variable_that_is_set():
    pytest.importorskip("joblib")
    env = {k: v for k, v in os.environ.items() if not k.endswith("_THREADS")}
    environments = {"unset": env, **{value: dict(env, OMP_NUM_THREADS=value) for value in ("3", "٤")}}
    out = _probe.read_libraries(environments, names=["joblib"], timeout=PATIENCE)
    pool = "OMP_NUM_THREADS in each of 2 workers"
    unset, given, junk = (dict(reading.pools) for reading in out["joblib"].values())
    assert given[pool] == 3
    assert pool not in junk  # No library takes a count from it.
    # joblib's own share: the CPUs it counts, divided by the two workers.
    assert unset[pool] == max(1, unset["workers for n_jobs=-1"] // 2)


def test_the_python_reading_is_the_interpreters_own_count():
    out = _probe.read_libraries({"now": dict(os.environ)}, names=["python"], timeout=PATIENCE)
    reading = out["python"]["now"]
    assert reading.version == sys.version.split()[0]
    assert dict(reading.pools)["os.cpu_count()"] == os.cpu_count()


def test_report_as_dict():
    rows = (LibraryRow("numexpr", "2.14", "threads", 8, 2),)
    data = Report(QUOTA, tuple(plan_env(2, {})), rows, libraries_read=True).as_dict()
    assert data["cpus"] == 2
    assert data["libraries"] == [
        {
            "library": "numexpr",
            "version": "2.14",
            "pool": "threads",
            "threads_now": 8,
            "threads_with_rightthreads": 2,
            "note": "",
        }
    ]


# --- the probe that produces the readings ------------------------------------


def test_installed_lists_only_what_can_be_imported(monkeypatch):
    libraries = (("a", "json", ""), ("b", "no_such_module_for_rightthreads", ""), ("c", "os", ""))
    monkeypatch.setattr(_probe, "LIBRARIES", libraries)
    assert _probe.installed(timeout=PATIENCE) == ["a", "c"]
    assert _probe.installed(["c", "b", "unknown"], timeout=PATIENCE) == ["c"]


def test_python_itself_is_always_in_the_list():
    found = _probe.installed(timeout=PATIENCE)
    assert "python" in found
    assert set(found) <= {name for name, _, _ in _probe.LIBRARIES}


def test_a_reading_is_parsed_from_the_last_json_line():
    snippet = "print('noise before'); _emit('1.2.3', [['threads', 4], ['other', None]], 'a note')"
    reading = _probe._read_one("demo", snippet, dict(os.environ), timeout=PATIENCE)
    assert reading == Reading("demo", "1.2.3", (("threads", 4), ("other", None)), "a note")


def test_a_reading_sees_the_environment_it_is_given():
    snippet = "_emit('0', [['threads', int(os.environ['DEMO_THREADS'])]])"
    env = dict(os.environ, DEMO_THREADS="3")
    assert _probe._read_one("demo", snippet, env, timeout=PATIENCE).pools == (("threads", 3),)


def test_a_failing_library_gives_an_error_not_an_exception():
    reading = _probe._read_one("demo", "raise ImportError('libfoo.so missing')", dict(os.environ), PATIENCE)
    assert reading.pools == ()
    assert reading.error == "ImportError: libfoo.so missing"


def test_a_reading_never_imports_a_module_from_the_current_folder(tmp_path, monkeypatch):
    # `python -c` puts the current folder first on the module path, and the
    # readings import json before anything else.
    checkout, marker = tmp_path / "checkout", tmp_path / "planted-ran.txt"
    checkout.mkdir()
    (checkout / "json.py").write_text(f"open({str(marker)!r}, 'a').write('ran\\n')\n")
    (checkout / "numpy.py").write_text(f"open({str(marker)!r}, 'a').write('ran\\n')\n")
    monkeypatch.chdir(checkout)
    out = _probe.read_libraries({"now": dict(os.environ)}, names=["python", "numpy"], timeout=PATIENCE)
    assert not marker.exists()
    assert dict(out["python"]["now"].pools)["os.cpu_count()"] == os.cpu_count()


def test_a_reading_runs_in_an_empty_folder_that_is_removed_afterwards(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    snippet = "_emit('0', [[os.getcwd(), len(os.listdir('.'))]])"
    ((folder, entries),) = _probe._read_one("demo", snippet, dict(os.environ), timeout=PATIENCE).pools
    assert entries == 0
    assert os.path.realpath(folder) != os.path.realpath(tmp_path)
    assert not os.path.exists(folder)


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """The current folder, with modules named like libraries that note when they run."""
    folder, log = tmp_path / "checkout", tmp_path / "planted-ran.txt"
    folder.mkdir()
    for name in ("json", "numpy", "torch", "rightthreads_demo_module"):
        (folder / f"{name}.py").write_text(f"open({str(log)!r}, 'a').write('{name}\\n')\nN = 7\n")
    monkeypatch.chdir(folder)
    return folder, log


@pytest.mark.parametrize("entry", [".", "", "../checkout", os.pathsep.join(["", ".", "../checkout"])])
def test_a_relative_pythonpath_entry_reaches_no_reading(checkout, monkeypatch, entry):
    libraries = [row for row in _probe.LIBRARIES if row[0] in ("python", "torch")]
    libraries.append(("demo", "rightthreads_demo_module", "import rightthreads_demo_module"))
    monkeypatch.setattr(_probe, "LIBRARIES", tuple(libraries))
    _, log = checkout
    # An absolute entry beside it is still used.
    path = os.pathsep.join([entry, os.path.dirname(os.path.dirname(rightthreads.__file__))])
    out = _probe.read_libraries({"now": dict(os.environ, PYTHONPATH=path)}, timeout=PATIENCE)
    assert not log.exists()
    assert dict(out["python"]["now"].pools)["os.cpu_count()"] == os.cpu_count()
    # Found only in the current folder, so it counts as not installed.
    assert "demo" not in out
    assert ("torch" in out) == (importlib.util.find_spec("torch") is not None)


def test_an_absolute_pythonpath_entry_reaches_the_readings(tmp_path, monkeypatch):
    (tmp_path / "rightthreads_demo_module.py").write_text("N = 7\n")
    snippet = "import rightthreads_demo_module as m\n_emit('0', [['n', m.N]])"
    monkeypatch.setattr(_probe, "LIBRARIES", (("demo", "rightthreads_demo_module", snippet),))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(["", str(tmp_path)]))
    assert _probe.installed(env=env, timeout=PATIENCE) == ["demo"]
    assert _probe.read_libraries({"now": env}, timeout=PATIENCE)["demo"]["now"].pools == (("n", 7),)
    assert _probe.installed(env=dict(os.environ, PYTHONPATH=""), timeout=PATIENCE) == []


def test_only_absolute_pythonpath_entries_are_kept():
    elsewhere, other = os.path.abspath("elsewhere"), os.path.abspath("other")
    path = os.pathsep.join(["src", elsewhere, "", ".", other, "../lib/python"])
    made = _probe._reading_env({"PYTHONPATH": path, "OTHER": "src"})
    assert made == {"PYTHONPATH": os.pathsep.join([elsewhere, other]), "OTHER": "src"}
    for nothing_absolute in ({}, {"PYTHONPATH": ""}, {"PYTHONPATH": "src"}, {"PYTHONPATH": os.pathsep}):
        assert _probe._reading_env(dict(nothing_absolute, OTHER="src")) == {"OTHER": "src"}


@pytest.mark.parametrize("failure", ["cannot start", "exit status 1", "too slow"])
def test_libraries_are_looked_for_here_when_no_interpreter_can_look(checkout, monkeypatch, tmp_path, failure):
    def run(command, **options):
        if failure == "cannot start":
            raise OSError("no more processes")
        if failure == "too slow":
            raise subprocess.TimeoutExpired(command, options["timeout"])
        if options.get("check"):
            raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 1, "", "")

    monkeypatch.setattr(_probe.subprocess, "run", run)
    # It looks where a reading would. The program's own folder is not among these, nor the current one.
    folder, log = checkout
    monkeypatch.syspath_prepend(folder)
    added = tmp_path / "added"
    added.mkdir()
    (added / "rightthreads_added_module.py").write_text("")
    path = [".", "", "../checkout", str(added), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(path))
    monkeypatch.setitem(sys.modules, "put_there_by_hand", types.ModuleType("put_there_by_hand"))
    here = ("rightthreads_demo_module", "no_such_module_for_rightthreads", "put_there_by_hand")
    there = ("json", "pytest", "rightthreads_added_module")
    monkeypatch.setattr(_probe, "LIBRARIES", tuple((name, name, "") for name in (*here, *there)))
    assert _probe.installed(timeout=PATIENCE) == list(there)
    assert not log.exists()


@pytest.mark.parametrize("used", [True, False, None])
def test_the_packages_of_the_user_are_looked_for_where_python_uses_them(tmp_path, monkeypatch, used):
    monkeypatch.setattr(_probe.site, "ENABLE_USER_SITE", used)
    monkeypatch.setattr(_probe.site, "getusersitepackages", lambda: str(tmp_path))
    folders = _probe._searched_folders({})
    assert (str(tmp_path) in folders) is bool(used)
    assert all(map(os.path.isabs, folders))  # An empty one would be the current folder.


def test_a_finder_without_an_answer_does_not_open_the_current_folder(checkout):
    # At its start Python makes an absolute entry of sys.path out of the ".".
    folder, _ = checkout
    (folder / "json.py").unlink()  # This program imports the one of Python.
    package = os.path.dirname(os.path.dirname(rightthreads.__file__))
    code = """
import sys
from rightthreads import _probe
_probe.LIBRARIES += (("demo", "rightthreads_demo_module", ""),)
print(sys.path, *_probe.installed(["python", "demo"], timeout=0.001), sep="|")
"""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([".", package]))
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=PATIENCE
    )
    path, *found = done.stdout.strip().split("|")
    assert repr(os.path.realpath(folder)) in path or repr(str(folder)) in path
    assert found == ["python"]


@pytest.mark.parametrize(
    "printed",
    [
        '{"version": "1", "pools": "threads"}',
        '{"version": "1", "pools": [["threads"]]}',
        '{"version": "1", "pools": [1, 2]}',
        '{"version": "1", "pools": null}',
        '{"version": broken',
    ],
)
def test_a_reading_that_cannot_be_parsed_is_an_error_not_an_exception(printed):
    snippet = f"print({printed!r})"
    reading = _probe._read_one("demo", snippet, dict(os.environ), timeout=PATIENCE)
    assert reading.pools == ()
    assert reading.error == "exit status 0"


def test_a_count_that_is_not_a_whole_number_is_shown_as_unknown():
    snippet = """print('{"version": "1", "pools": [["a", "8"], ["b", 2.5], ["c", true], ["d", 4]]}')"""
    reading = _probe._read_one("demo", snippet, dict(os.environ), timeout=PATIENCE)
    assert reading.pools == (("a", None), ("b", None), ("c", None), ("d", 4))


@pytest.mark.skipif(sys.platform == "win32", reason="sends SIGINT to one process")
def test_an_interrupt_stops_the_readings_that_are_running(tmp_path):
    # Six libraries that each record their process id and then sleep. Four
    # run at a time, so two are still waiting when the interrupt arrives.
    # The child gets Python's own handling of the signal back, because a
    # shell starts a background job, such as `pytest &`, with it ignored.
    script = f"""
import os, signal, sys
from rightthreads import _probe
signal.signal(signal.SIGINT, signal.default_int_handler)
sleeper = "open(os.path.join({str(tmp_path)!r}, str(os.getpid())), 'w').close(); import time; time.sleep(900)"
_probe.LIBRARIES = tuple((f"lib{{i}}", "os", sleeper) for i in range(6))
try:
    _probe.read_libraries({{"now": dict(os.environ)}}, timeout={PATIENCE})
except KeyboardInterrupt:
    sys.exit(42)
"""
    process = subprocess.Popen([sys.executable, "-c", script])
    try:
        deadline = time.monotonic() + PATIENCE
        while len(list(tmp_path.iterdir())) < 4 and time.monotonic() < deadline:
            time.sleep(0.05)
        started = [int(path.name) for path in tmp_path.iterdir()]
        assert len(started) == 4
        process.send_signal(signal.SIGINT)
        # It does not wait for the sleepers to end by themselves.
        assert process.wait(timeout=300) == 42
    except BaseException:
        for path in tmp_path.iterdir():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(path.name), signal.SIGKILL)
        raise
    finally:
        process.kill()
    # The interrupt reached only the parent. It stopped the four sleepers and
    # never started the two that were waiting.
    assert len(list(tmp_path.iterdir())) == 4
    for pid in started:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_a_reading_that_starts_after_the_interrupt_is_stopped_too(monkeypatch):
    killed = []
    monkeypatch.setattr(_probe, "_kill", killed.append)
    children = _probe._Children()
    children.add("finished")
    children.discard("finished")
    children.add("running")
    children.stop()
    children.add("late")
    assert killed == ["running", "late"]


def test_a_reading_that_has_ended_is_not_stopped_any_more():
    # By then another process may have its number.
    children = _probe._Children()
    reading = _probe._read_one("demo", "_emit('1.0', [])", dict(os.environ), PATIENCE, children)
    assert (reading.version, children._running) == ("1.0", set())


def test_a_reading_is_stopped_by_itself_where_there_are_no_process_groups(monkeypatch):
    def gone():
        raise ProcessLookupError

    stopped = []
    monkeypatch.delattr(os, "killpg", raising=False)
    _probe._kill(types.SimpleNamespace(pid=None, kill=lambda: stopped.append("it")))
    assert stopped == ["it"]
    _probe._kill(types.SimpleNamespace(pid=None, kill=gone))


@pytest.mark.parametrize("why", ["no folder", "no interpreter"])
def test_a_reading_that_cannot_start_says_why(tmp_path, monkeypatch, why):
    def no_folder():
        raise OSError("No space left on device")

    if why == "no folder":
        monkeypatch.setattr(_probe, "_empty_folder", no_folder)
        expected = "no empty folder to run it in: No space left on device"
    else:
        monkeypatch.setattr(sys, "executable", str(tmp_path / "gone"))
        expected = "No such file or directory"
    reading = _probe._read_one("demo", "_emit('1.0', [])", dict(os.environ), timeout=PATIENCE)
    assert (reading.name, reading.pools) == ("demo", ())
    assert expected in reading.error


def test_a_library_that_hangs_times_out():
    reading = _probe._read_one("demo", "import time; time.sleep(30)", dict(os.environ), timeout=0.5)
    assert "no answer within" in reading.error


def read_a_library_that_hangs(tmp_path, before):
    """The reading of a library that runs ``before``, writes a file called ready, and then hangs.

    It has 5 seconds. A busy machine may need more than that to start Python,
    so without the file the library is read again, with a minute.
    """
    ready = tmp_path / "ready"
    snippet = f"import subprocess, time\n{before}\nopen({str(ready)!r}, 'w').close()\ntime.sleep(600)"
    for timeout in (5, 60):
        started = time.monotonic()
        reading = _probe._read_one("demo", snippet, dict(os.environ), timeout=timeout)
        assert time.monotonic() - started < 300
        if ready.exists():
            break
    return reading


def test_an_answer_given_before_a_library_hangs_is_kept(tmp_path):
    # Some libraries answer and then never finish shutting down.
    reading = read_a_library_that_hangs(tmp_path, "_emit('1.0', [['threads', 4]])")
    assert reading == Reading("demo", "1.0", (("threads", 4),))


@pytest.mark.skipif(sys.platform == "win32", reason="needs os.abort to end the process with a signal")
def test_an_answer_given_before_a_library_dies_is_kept():
    snippet = "_emit('1.0', [['threads', 4]]); os.abort()"
    reading = _probe._read_one("demo", snippet, dict(os.environ), timeout=PATIENCE)
    assert reading == Reading("demo", "1.0", (("threads", 4),))


@pytest.mark.skipif(sys.platform == "win32", reason="needs sessions and signals")
@pytest.mark.parametrize("answers", [True, False])
def test_a_timeout_ends_although_a_stray_process_still_holds_the_pipes(tmp_path, monkeypatch, answers):
    # A library started a helper in a session of its own. It survives the
    # kill and keeps standard output open, so waiting for the end of the
    # output would never return.
    monkeypatch.setattr(_probe, "_GRACE", 1.0)
    pids = tmp_path / "pids"
    answer = "_emit('1.0', [['threads', 4]])" if answers else ""
    before = f"""
{answer}
helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"], start_new_session=True)
print(helper.pid, file=open({str(pids)!r}, "a"))
"""
    try:
        reading = read_a_library_that_hangs(tmp_path, before)
    finally:
        for pid in pids.read_text().split() if pids.exists() else ():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid), signal.SIGKILL)
    if answers:
        assert reading == Reading("demo", "1.0", (("threads", 4),))
    else:
        assert reading.pools == ()
        assert reading.error.startswith("no answer within ")


@pytest.mark.skipif(sys.platform == "win32", reason="needs process groups")
def test_a_timeout_stops_the_workers_a_library_started(tmp_path):
    # joblib and others start worker processes. They belong to the reading's
    # process group and go with it.
    pid_file = tmp_path / "pid"
    before = f"""
worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
print(worker.pid, file=open({str(pid_file)!r}, "w"))
"""
    reading = read_a_library_that_hangs(tmp_path, before)
    assert "no answer within" in reading.error
    worker = int(pid_file.read_text())
    deadline = time.monotonic() + 300  # below the 600 s after which it ends by itself
    while time.monotonic() < deadline:
        try:
            os.kill(worker, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        os.kill(worker, signal.SIGKILL)
        pytest.fail("the worker outlived the reading")


def test_output_that_is_not_utf8_does_not_break_a_reading():
    snippet = (
        "sys.stdout.buffer.write(b'caf\\xe9 \\xff\\xfe\\n'); sys.stdout.flush(); "
        "_emit('1.0', [['threads', 4]])"
    )
    assert _probe._read_one("demo", snippet, dict(os.environ), timeout=PATIENCE).pools == (("threads", 4),)

    failing = "sys.stderr.buffer.write(b'\\xff\\x1b[31mlibfoo: caf\\xe9\\n'); sys.exit(3)"
    reading = _probe._read_one("demo", failing, dict(os.environ), timeout=PATIENCE)
    assert reading.pools == ()
    assert reading.error.endswith("libfoo: caf\ufffd")
    assert reading.error.isprintable()


def test_a_long_error_line_is_cut():
    reading = _probe._read_one("demo", "raise RuntimeError('x' * 5000)", dict(os.environ), timeout=PATIENCE)
    assert len(reading.error) == 200
    assert reading.error.endswith("...")


def _fake_blas_modules(tmp_path):
    """NumPy, SciPy and threadpoolctl stand-ins that report the pools named in FAKE_POOLS."""
    (tmp_path / "numpy.py").write_text("__version__ = '0.0'\n")
    (tmp_path / "scipy").mkdir()
    (tmp_path / "scipy" / "__init__.py").write_text("__version__ = '9.9'\n")
    (tmp_path / "scipy" / "linalg.py").write_text("")
    (tmp_path / "threadpoolctl.py").write_text(
        "import json, os, sys\n"
        "def threadpool_info():\n"
        "    stage = 'with_scipy' if 'scipy' in sys.modules else 'numpy_only'\n"
        "    return json.loads(os.environ['FAKE_POOLS'])[stage]\n"
    )


def blas_info(filepath, api, version=None, threads=8):
    """What threadpoolctl says about one library."""
    user_api = "openmp" if api == "openmp" else "blas"
    return {
        "filepath": filepath,
        "user_api": user_api,
        "internal_api": api,
        "version": version,
        "num_threads": threads,
    }


def numpy_reading(tmp_path, infos):
    """The reading of a NumPy for which threadpoolctl lists these libraries."""
    _fake_blas_modules(tmp_path)
    env = dict(os.environ, PYTHONPATH=str(tmp_path), FAKE_POOLS=json.dumps({"numpy_only": infos}))
    reading = _probe._read_one("numpy", _probe._NUMPY, env, timeout=PATIENCE)
    assert reading.error == ""
    return reading


@pytest.mark.parametrize(
    ("numpy_only", "with_scipy", "pools", "note"),
    [
        (["numpy"], ["numpy", "scipy"], (("openblas 0.3.31", 8),), ""),
        (["numpy"], ["numpy"], (), "shares NumPy's BLAS pool"),
        ([], [], (), "threadpoolctl cannot read its BLAS"),
        ([], ["scipy"], (("openblas 0.3.31", 8),), ""),
    ],
)
def test_the_scipy_reading_says_whose_pool_it_is(tmp_path, numpy_only, with_scipy, pools, note):
    _fake_blas_modules(tmp_path)
    known = {
        "numpy": blas_info("/n/libscipy_openblas64_.so", "openblas", "0.3.34"),
        "scipy": blas_info("/s/libscipy_openblas.so", "openblas", "0.3.31"),
    }
    stages = {
        "numpy_only": [known[name] for name in numpy_only],
        "with_scipy": [known[name] for name in with_scipy],
    }
    env = dict(os.environ, PYTHONPATH=str(tmp_path), FAKE_POOLS=json.dumps(stages))
    reading = _probe._read_one("scipy", _probe._SCIPY, env, timeout=PATIENCE)
    assert reading == Reading("scipy", "9.9", pools, note)


@pytest.mark.parametrize("turned", [False, True])
def test_a_reading_lists_its_pools_in_one_order(tmp_path, turned):
    # threadpoolctl 3.8 lists them in the order of a set.
    infos = [
        blas_info("/n/libmkl_rt.so", "mkl", "2025.0", threads=4),
        blas_info("/n/libscipy_openblas64_.so", "openblas", "0.3.34"),
        blas_info("/n/libgomp.so.1", "openmp", threads=2),
    ]
    reading = numpy_reading(tmp_path, infos[::-1] if turned else infos)
    assert reading.pools == (("mkl 2025.0", 4), ("openblas 0.3.34", 8), ("openmp", 2))
    assert reading.note == ""


@pytest.mark.parametrize("backend", ["openblas", "reference"])
def test_the_numpy_reading_goes_by_the_blas_behind_flexiblas(tmp_path, backend):
    # As on Fedora. FlexiBLAS hands each call on to another library.
    infos = [
        blas_info("/l/libflexiblas.so.3.5", "flexiblas", "3.5.0"),
        blas_info("/l/libflexiblas_fallback_lapack.so", "flexiblas"),
    ]
    if backend == "openblas":
        infos.append(blas_info("/l/libopenblaso-r0.3.29.so", "openblas", "0.3.29"))
    reading = numpy_reading(tmp_path, infos)
    if backend == "openblas":
        assert (reading.pools, reading.note) == ((("openblas 0.3.29", 8),), "")
    else:
        assert (reading.pools, reading.note) == ((), "threadpoolctl cannot read its BLAS")


def test_the_numpy_reading_says_when_only_its_openmp_runtime_could_be_read(tmp_path):
    # As with BLIS on Debian. BLIS runs one thread there, whatever OpenMP says.
    reading = numpy_reading(tmp_path, [blas_info("/l/libgomp.so.1.0.0", "openmp")])
    assert reading.pools == (("openmp", 8),)
    assert reading.note == "threadpoolctl cannot read its BLAS"
    (row,) = _report._library_rows({"numpy": {"now": reading, "planned": reading}}, True, threads=8, cpus=8)
    assert (row.pool, row.now, row.note) == ("openmp", 8, "threadpoolctl cannot read its BLAS")


def test_read_libraries_runs_each_library_in_each_environment(monkeypatch):
    snippet = "_emit('1', [['threads', int(os.environ['N'])]])"
    monkeypatch.setattr(_probe, "LIBRARIES", (("json", "json", snippet),))
    base = dict(os.environ)
    environments = {"now": dict(base, N="8"), "planned": dict(base, N="2")}
    out = _probe.read_libraries(environments, timeout=PATIENCE)
    assert out == {
        "json": {
            "now": Reading("json", "1", (("threads", 8),)),
            "planned": Reading("json", "1", (("threads", 2),)),
        }
    }
    assert _probe.read_libraries({"now": base}, names=[]) == {}


def test_report_reads_libraries_once_per_environment(monkeypatch, clean_env):
    calls = []

    def fake_read(environments, *, timeout):
        calls.append((sorted(environments), timeout))
        assert environments["planned"]["OMP_NUM_THREADS"] == "2"
        assert "OMP_NUM_THREADS" not in environments["now"]
        return {
            "numexpr": {
                "now": Reading("numexpr", "2", (("threads", 8),)),
                "planned": Reading("numexpr", "2", (("threads", 2),)),
            }
        }

    monkeypatch.setattr(_probe, "read_libraries", fake_read)
    result = rightthreads.report(cpus=2, timeout=7)
    assert calls == [(["now", "planned"], 7)]
    assert result.libraries == (LibraryRow("numexpr", "2", "threads", 8, 2),)
    assert "OMP_NUM_THREADS" not in clean_env


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2"])
def test_report_refuses_workers_that_are_no_whole_number(clean_env, bad):
    with pytest.raises(ValueError, match="workers must be a whole number"):
        rightthreads.report(workers=bad, libraries=False)


def test_report_keeps_the_number_of_workers_as_a_plain_int(clean_env):
    class Two(int):
        """As NumPy's whole numbers are, this is one, and not an int by its type."""

    result = rightthreads.report(workers=Two(2), libraries=False)
    assert (result.workers, type(result.workers)) == (2, int)


def test_report_plans_as_the_run_command_does(clean_env, monkeypatch):
    # Without a word about it, a variable of the user's stays and each library has two minutes.
    limits = []
    monkeypatch.setattr(
        _probe, "read_libraries", lambda environments, *, timeout: limits.append(timeout) or {}
    )
    clean_env["OMP_NUM_THREADS"] = "5"
    kept, forced = rightthreads.report(cpus=2), rightthreads.report(cpus=2, force=True)
    assert (kept.changes[0].action, kept.changes[0].after) == ("kept", "5")
    assert (forced.changes[0].action, forced.changes[0].after) == ("set", "2")
    assert limits == [120, 120]


def test_report_without_a_limit_plans_for_workers_only(clean_env, monkeypatch):
    monkeypatch.setattr(_report, "detect", lambda cpus=None, *, rounding="up": NO_LIMIT)
    alone, shared = rightthreads.report(libraries=False), rightthreads.report(workers=2, libraries=False)
    assert (alone.acts, alone.changes) == (False, ())
    assert (shared.acts, shared.changes[0].after) == (True, "4")


def test_report_does_not_change_the_environment(clean_env):
    before = dict(clean_env)
    result = rightthreads.report(cpus=2, libraries=False)
    assert dict(clean_env) == before
    assert result.libraries == ()
    assert [change.name for change in result.changes] == [
        *(variable.name for variable in rightthreads.VARIABLES),
        "PYTHONPATH",
    ]


# Starts two threads, one of them with the name NVIDIA's driver gives its first one.
_NAMED_THREADS = """
import threading
before, started, done = _task_names(), threading.Barrier(3), threading.Event()
def run(name):
    with open("/proc/self/task/%d/comm" % threading.get_native_id(), "w") as handle:
        handle.write(name)
    started.wait()
    done.wait()
for name in ("cuda00001400006", "worker"):
    threading.Thread(target=run, args=(name,)).start()
started.wait()
count = _started(before, _task_names())
done.set()
_emit("1.0", [["threads", count]], "GPUs: " + repr(os.environ["CUDA_VISIBLE_DEVICES"]))
"""


@pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="needs Linux's list of threads")
def test_threads_of_the_gpu_driver_are_not_counted():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    reading = _probe._read_one("numpy", _NAMED_THREADS, env, timeout=600)
    # The worker and the calling thread.
    assert (reading.pools, reading.note, reading.error) == ((("threads", 2),), "GPUs: ''", "")


# A TensorFlow that starts two pools at its first operation, with the names in FAKE_NAMES.
_FAKE_TENSORFLOW = """
import json, os, threading, types
__version__ = "2.0"
def run(name, started):
    with open("/proc/self/task/%d/comm" % threading.get_native_id(), "w") as handle:
        handle.write(name)
    started.wait()
    threading.Event().wait()
def reduce_sum(value):
    names = json.loads(os.environ["FAKE_NAMES"])
    started = threading.Barrier(len(names) + 1)
    for name in names:
        threading.Thread(target=run, args=(name, started), daemon=True).start()
    started.wait()
    return types.SimpleNamespace(numpy=lambda: 0)
ones = lambda shape: None
linalg = types.SimpleNamespace(matmul=lambda a, b: None)
"""


@pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="needs Linux's list of threads")
@pytest.mark.parametrize(
    ("names", "pools"),
    [
        (["python"] * 3 + ["tf_Compute"] * 2 + ["tf_graph_runner"], (("intra-op", 3), ("inter-op", 2))),
        # TensorFlow 2.20 and older. The 3 of one pool and the 2 of the other look the same.
        (["python"] * 5, (("both pools together", 5),)),
    ],
)
def test_tensorflows_pools_are_told_apart_only_where_the_threads_have_names(tmp_path, names, pools):
    (tmp_path / "tensorflow.py").write_text(_FAKE_TENSORFLOW)
    env = dict(os.environ, PYTHONPATH=str(tmp_path), FAKE_NAMES=json.dumps(names))
    reading = _probe._read_one("tensorflow", _probe._TENSORFLOW, env, timeout=PATIENCE)
    assert (reading.pools, reading.error) == (pools, "")


def test_real_tensorflow_reading_counts_the_threads_of_each_pool():
    # TensorFlow answers 0 for a pool it sizes itself, so the reading counts
    # threads by name. Sizes chosen here have to come back as they are.
    if importlib.util.find_spec("tensorflow") is None:
        pytest.skip("tensorflow is not installed")
    env = {k: v for k, v in os.environ.items() if not k.endswith("_THREADS")}
    env.update(TF_NUM_INTRAOP_THREADS="3", TF_NUM_INTEROP_THREADS="5")
    reading = _probe.read_libraries({"now": env}, names=["tensorflow"], timeout=1800)["tensorflow"]["now"]
    if reading.note:
        pytest.skip(reading.note)
    if [name for name, _ in reading.pools] == ["both pools together"]:
        pytest.skip(f"TensorFlow {reading.version} does not name its threads")
    assert dict(reading.pools) == {"intra-op": 3, "inter-op": 5}


# A session in parallel execution mode, which is where ONNX Runtime uses its inter-op pool.
_ORT_PARALLEL = """
options = onnxruntime.SessionOptions()
options.execution_mode = onnxruntime.ExecutionMode.ORT_PARALLEL
before = _task_names()
session = onnxruntime.InferenceSession(_model, options, providers=["CPUExecutionProvider"])
count = _started(before, _task_names())
_emit(onnxruntime.__version__, [["parallel session", count]] if count else [], "" if count else _UNCOUNTED)
"""


def test_real_onnxruntime_reads_both_of_its_variables():
    # Neither variable is in ONNX Runtime's threading documentation, so the
    # claim that it reads them, from 1.29 on, rests on this run.
    onnxruntime = pytest.importorskip("onnxruntime")
    base = {k: v for k, v in os.environ.items() if not k.endswith("_THREADS")}
    model = _probe._ONNXRUNTIME.split("before = _task_names()")[0]

    def threads(snippet, **variables):
        reading = _probe._read_one("onnxruntime", snippet, dict(base, **variables), timeout=600)
        assert not reading.error, reading.error
        if reading.note:
            pytest.skip(reading.note)
        return reading.pools[0][1]

    three, five = (threads(_probe._ONNXRUNTIME, ORT_INTRA_OP_NUM_THREADS=count) for count in ("3", "5"))
    if _report._older_than((1, 29), onnxruntime.__version__):
        assert three == five
        return
    assert (three, five) == (3, 5)
    # OMP_NUM_THREADS does not size a session.
    assert threads(_probe._ONNXRUNTIME, ORT_INTRA_OP_NUM_THREADS="3", OMP_NUM_THREADS="1") == 3

    def parallel(inter):
        variables = {"ORT_INTRA_OP_NUM_THREADS": "3", "ORT_INTER_OP_NUM_THREADS": str(inter)}
        return threads(model + _ORT_PARALLEL, **variables)

    assert parallel(4) - parallel(2) == 2


def test_real_numexpr_reading():
    pytest.importorskip("numexpr")
    env = {k: v for k, v in os.environ.items() if not k.endswith("_THREADS")}
    env["NUMEXPR_NUM_THREADS"] = "3"
    out = _probe.read_libraries({"now": env}, names=["numexpr"], timeout=PATIENCE)
    assert out["numexpr"]["now"].pools == (("threads", 3),)


def test_importing_auto_does_not_raise_when_sizing_fails(clean_env, monkeypatch, capsys):
    def broken():
        raise RuntimeError("a library in a state nobody expected")

    monkeypatch.setattr(_apply, "apply", broken)
    monkeypatch.delitem(sys.modules, "rightthreads.auto", raising=False)
    import rightthreads.auto as auto

    assert auto.result is None
    assert capsys.readouterr().err == (
        "rightthreads: could not size the thread pools (RuntimeError: a library in a state nobody expected)\n"
    )
    monkeypatch.delitem(sys.modules, "rightthreads.auto")


def test_importing_auto_applies_and_can_say_so(clean_env, monkeypatch, capsys):
    monkeypatch.setenv("RIGHTTHREADS_CPUS", "2")
    monkeypatch.setenv("RIGHTTHREADS_VERBOSE", "1")
    for name in ("torch", "numexpr", "numba", "pyarrow", "tensorflow", "polars"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)
    monkeypatch.delitem(sys.modules, "rightthreads.auto", raising=False)
    import rightthreads.auto as auto

    assert auto.result.cpus == 2
    assert clean_env["OMP_NUM_THREADS"] == "2"
    assert "rightthreads: 2 CPUs (RIGHTTHREADS_CPUS is set). Set 8 variables to 2." in capsys.readouterr().err


def test_auto_is_quiet_unless_asked(clean_env):
    code = "import rightthreads.auto as auto; print(auto.result.cpus)"
    env = dict(clean_env, RIGHTTHREADS_CPUS="3")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert (done.stdout.strip(), done.stderr) == ("3", "")


@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
@pytest.mark.parametrize("redirect", ["2>&-", "2>/dev/full", "2>&1 >/dev/null | true"])
def test_auto_does_not_stop_the_program_when_standard_error_cannot_be_written(clean_env, tmp_path, redirect):
    if "/dev/full" in redirect and not os.path.exists("/dev/full"):
        pytest.skip("this system has no /dev/full")
    # The reader of the pipe has ended by the time the line is printed.
    prelude = "import time; time.sleep(0.5); " if "|" in redirect else ""
    status = tmp_path / "status"
    code = prelude + "import rightthreads.auto as auto; print('ran with', auto.result.cpus)"
    out = tmp_path / "out"
    script = f'{{ "$PYTHON" -c "$CODE" >"$OUT"; echo $? >"$STATUS"; }} {redirect}'
    env = dict(
        clean_env,
        RIGHTTHREADS_CPUS="3",
        RIGHTTHREADS_VERBOSE="1",
        PYTHON=sys.executable,
        CODE=code,
        OUT=str(out),
        STATUS=str(status),
    )
    subprocess.run(["sh", "-c", script], env=env, timeout=PATIENCE, check=True)
    # The line is lost, and it does not turn up in standard output.
    assert (status.read_text(), out.read_text()) == ("0\n", "ran with 3\n")


def test_say_writes_to_a_stream_put_in_the_place_of_standard_error(monkeypatch, capsys):
    # A notebook replaces the stream, which then has no file descriptor.
    written = io.BytesIO()
    stream = io.TextIOWrapper(written, encoding="utf-8", newline="")
    monkeypatch.setattr(sys, "stderr", stream)
    say("rightthreads: 2 CPUs")
    assert written.getvalue() == b"rightthreads: 2 CPUs\n"  # Not left in a buffer.
    stream.close()
    say("nothing is raised for a closed one")
    monkeypatch.setattr(sys, "stderr", None)
    say("nor for a missing one")
    assert capsys.readouterr().out == ""


def test_say_keeps_the_order_and_can_write_any_text():
    code = (
        "import sys; from rightthreads._stderr import say; "
        "sys.stderr.write('first '); say('caf\\xe9 \\udcff'); sys.stderr.write('last')"
    )
    env = dict(os.environ, PYTHONIOENCODING="ascii", PYTHONUNBUFFERED="")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, env=env, timeout=PATIENCE)
    assert (done.returncode, done.stdout) == (0, b"")
    assert done.stderr.split(b"\n")[0].rstrip() == b"first caf\\xe9 \\udcff"
    assert done.stderr.endswith(b"last")


def test_importing_the_package_does_not_load_the_library_readings(clean_env):
    # The module that starts fresh processes is only needed for a report.
    # Importing the package, applying and printing a summary must not load it.
    code = (
        "import sys, rightthreads, rightthreads.auto\n"
        "str(rightthreads.apply(cpus=2)), rightthreads.auto.result.summary()\n"
        "print('rightthreads._probe' in sys.modules)"
    )
    env = dict(clean_env, RIGHTTHREADS_CPUS="2", RIGHTTHREADS_VERBOSE="1")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert done.stdout.strip() == "False"
    assert done.stderr.startswith("rightthreads: 2 CPUs (RIGHTTHREADS_CPUS is set).")
