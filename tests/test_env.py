"""The plan for the environment variables."""

from __future__ import annotations

import dataclasses
import fractions
import os

import pytest

from rightthreads import VARIABLES, Change, Detection, Report, Result, plan_env
from rightthreads._env import (
    JOBLIB_HOOK,
    MARKER,
    SEARCH_PATH,
    apply_plan,
    cpus_to_divide,
    earlier_share,
    holds_count,
    parse_marker,
    pool_size,
    set_by_user,
    shown,
    skip_names,
    threads_per_worker,
    whole_number,
)
from rightthreads._probe import Reading
from rightthreads._report import LibraryRow

NAMES = [var.name for var in VARIABLES]
# Their libraries read OMP_NUM_THREADS while these are unset, so they are left that way.
FOLLOWERS = ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]
SET = [name for name in NAMES if name not in FOLLOWERS]


def by_name(changes):
    return {change.name: change for change in changes}


def with_followers_set(count):
    """An environment in which an earlier call had to set the followers too."""
    environ: dict[str, str] = {}
    apply_plan(plan_env(count, environ, skip=["OMP_NUM_THREADS"]), environ)
    assert all(environ[name] == str(count) for name in FOLLOWERS)
    return environ


def test_an_empty_environment_gets_one_variable_for_each_library():
    *changes, last = plan_env(2, {})
    assert (last.name, last.action, last.before, last.after) == (SEARCH_PATH, "set", None, JOBLIB_HOOK)
    assert [c.name for c in changes] == NAMES
    assert all(c.kind == "env" and c.before is None for c in changes)
    assert [(c.name, c.after) for c in changes if c.changed] == [(name, "2") for name in SET]
    left = [c for c in changes if not c.changed]
    assert [(c.name, c.action, c.after) for c in left] == [(name, "left", None) for name in FOLLOWERS]
    assert {c.detail for c in left} == {"unset, so it follows OMP_NUM_THREADS"}


def test_a_program_that_sets_openmps_variable_itself_reaches_every_library_that_reads_it():
    # A script, a launcher or a test runner may set OMP_NUM_THREADS=1 after
    # rightthreads has acted. OpenBLAS, MKL, BLIS and numexpr read their own
    # variable first, so one left there would win over the program's choice.
    environ: dict[str, str] = {}
    apply_plan(plan_env(8, environ), environ)
    environ["OMP_NUM_THREADS"] = "1"
    assert not any(name in environ for name in FOLLOWERS)


def test_the_table_has_the_variables_the_readme_names():
    assert NAMES == [
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "POLARS_MAX_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
        "ORT_INTRA_OP_NUM_THREADS",
        "ORT_INTER_OP_NUM_THREADS",
        "PYTHON_CPU_COUNT",
    ]
    assert [var.name for var in VARIABLES if "OMP_NUM_THREADS" in var.follows] == FOLLOWERS
    assert [var.name for var in VARIABLES if var.counts == "cpus"] == ["PYTHON_CPU_COUNT"]


def test_plan_changes_nothing():
    environ = {"MKL_NUM_THREADS": "4"}
    plan_env(2, environ)
    assert environ == {"MKL_NUM_THREADS": "4"}


def test_a_variable_the_user_set_is_kept():
    changes = by_name(plan_env(2, {"MKL_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "2"}))
    assert changes["MKL_NUM_THREADS"].action == "kept"
    assert changes["MKL_NUM_THREADS"].after == "1"
    assert changes["MKL_NUM_THREADS"].detail == "set by you"
    assert changes["NUMBA_NUM_THREADS"].action == "kept"
    assert changes["OMP_NUM_THREADS"].action == "set"
    assert not changes["MKL_NUM_THREADS"].changed


def test_a_kept_value_above_the_count_says_so():
    changes = by_name(plan_env(2, {"POLARS_MAX_THREADS": "16"}))
    assert changes["POLARS_MAX_THREADS"].detail == "set by you, above the 2 CPUs available"
    changes = by_name(plan_env(1, {"POLARS_MAX_THREADS": "16"}))
    assert changes["POLARS_MAX_THREADS"].detail == "set by you, above the 1 CPU available"


def test_nested_openmp_list_is_compared_by_its_first_number():
    changes = by_name(plan_env(2, {"OMP_NUM_THREADS": "4,2"}))
    assert changes["OMP_NUM_THREADS"].action == "kept"
    assert "above the 2 CPUs" in changes["OMP_NUM_THREADS"].detail
    changes = by_name(plan_env(2, {"OMP_NUM_THREADS": "2,1"}))
    assert changes["OMP_NUM_THREADS"].detail == "set by you"


def test_libraries_that_follow_openmp_are_left_when_the_user_set_it():
    changes = by_name(plan_env(2, {"OMP_NUM_THREADS": "6"}))
    assert changes["OMP_NUM_THREADS"].action == "kept"
    for name in FOLLOWERS:
        assert changes[name].action == "left", name
        assert changes[name].after is None
        assert "follows OMP_NUM_THREADS=6" in changes[name].detail
    for name in set(NAMES) - set(FOLLOWERS) - {"OMP_NUM_THREADS"}:
        assert changes[name].action == "set", name


@pytest.mark.parametrize("value", ["abc", "0", "-1", "many threads", "٤", "\uff14", "1_0"])
def test_nothing_follows_a_leader_that_holds_no_count(value):
    # OpenBLAS passes over all but the last and starts one thread per CPU. Of the last it reads
    # the 1, and numexpr reads 10, as Python's int() does. int() also reads the two before it.
    changes = by_name(plan_env(2, {"OMP_NUM_THREADS": value}))
    assert changes["OMP_NUM_THREADS"].action == "kept"
    for name in FOLLOWERS:
        assert (changes[name].action, changes[name].after) == ("set", "2"), name
        assert changes[name].detail == f"it cannot follow OMP_NUM_THREADS={value}, which you set"


def test_numexpr_does_not_follow_a_list():
    # OpenMP allows a list, one number for each level of nesting. numexpr
    # cannot be imported when it finds one there and its own variable is unset.
    changes = by_name(plan_env(2, {"OMP_NUM_THREADS": "4,2"}))
    for name in set(FOLLOWERS) - {"NUMEXPR_NUM_THREADS"}:
        assert changes[name].action == "left", name
    numexpr = changes["NUMEXPR_NUM_THREADS"]
    assert (numexpr.action, numexpr.after) == ("set", "2")
    assert numexpr.detail == "it cannot follow OMP_NUM_THREADS=4,2, which you set"


def test_the_first_leader_that_holds_a_count_is_followed():
    # OpenBLAS reads OPENBLAS_DEFAULT_NUM_THREADS, then GOTO_NUM_THREADS, then OMP_NUM_THREADS.
    all_three = {"OMP_NUM_THREADS": "3", "GOTO_NUM_THREADS": "4", "OPENBLAS_DEFAULT_NUM_THREADS": "5"}
    for name, count in (("OPENBLAS_DEFAULT_NUM_THREADS", 5), ("GOTO_NUM_THREADS", 4), ("OMP_NUM_THREADS", 3)):
        change = by_name(plan_env(2, all_three))["OPENBLAS_NUM_THREADS"]
        assert change.detail == f"unset, so it follows {name}={count}, which you set"
        del all_three[name]
    passed_over = {"GOTO_NUM_THREADS": "abc", "OMP_NUM_THREADS": "3"}
    change = by_name(plan_env(2, passed_over))["OPENBLAS_NUM_THREADS"]
    assert (change.action, change.detail) == ("left", "unset, so it follows OMP_NUM_THREADS=3, which you set")
    neither = {"GOTO_NUM_THREADS": "abc", "OMP_NUM_THREADS": "0"}
    change = by_name(plan_env(2, neither))["OPENBLAS_NUM_THREADS"]
    assert (change.action, change.after) == ("set", "2")
    assert change.detail == "it cannot follow GOTO_NUM_THREADS=abc or OMP_NUM_THREADS=0, which you set"


def test_force_does_not_explain_a_leader_it_replaces():
    changes = by_name(plan_env(2, {"OMP_NUM_THREADS": "abc"}, force=True))
    assert (changes["OMP_NUM_THREADS"].after, changes["OMP_NUM_THREADS"].detail) == ("2", "replaced your abc")
    follower = changes["OPENBLAS_NUM_THREADS"]
    assert (follower.action, follower.detail) == ("left", "unset, so it follows OMP_NUM_THREADS")
    # Of a name that rightthreads does not set, force leaves the user's value.
    # OpenBLAS would read it before OMP_NUM_THREADS.
    change = by_name(plan_env(2, {"GOTO_NUM_THREADS": "8"}, force=True))["OPENBLAS_NUM_THREADS"]
    assert (change.action, change.after, change.detail) == ("set", "2", "")


def test_a_value_rightthreads_set_stays_when_the_leader_holds_no_count():
    environ = {}
    apply_plan(plan_env(2, environ), environ)
    environ["OMP_NUM_THREADS"] = "abc"
    plan = plan_env(2, environ)
    assert by_name(plan)["OPENBLAS_NUM_THREADS"].action == "set"
    apply_plan(plan, environ)
    change = by_name(plan_env(2, environ))["OPENBLAS_NUM_THREADS"]
    assert (change.action, change.after) == ("same", "2")


@pytest.mark.parametrize(
    ("value", "lists", "expected"),
    [
        ("4", True, True),
        (" 4 ", True, True),
        ("4,2", True, True),
        ("4,2", False, False),
        ("4", False, True),
        ("0,4", True, False),
        ("0", True, False),
        ("-1", True, False),
        ("abc", True, False),
        ("", True, False),
        (None, True, False),
        ("+4", True, True),
        ("04", True, True),
        # Digits of other scripts, and what else int() reads and OpenBLAS does not, or not in full.
        ("٤", True, False),
        ("\uff14", True, False),
        ("٤,2", True, False),
        ("1_0", True, False),
        ("\u00a04", True, False),
        ("9" * 5000, True, False),
    ],
)
def test_holds_count(value, lists, expected):
    assert holds_count(value, lists) is expected


def test_a_follower_the_user_set_is_kept_on_its_own_terms():
    changes = by_name(plan_env(2, {"OMP_NUM_THREADS": "6", "OPENBLAS_NUM_THREADS": "1"}))
    assert changes["OPENBLAS_NUM_THREADS"].action == "kept"
    assert changes["MKL_NUM_THREADS"].action == "left"


@pytest.mark.parametrize("empty", ["", " ", "\t"])
def test_an_empty_value_counts_as_unset(empty):
    changes = by_name(plan_env(2, {"OMP_NUM_THREADS": empty, "NUMBA_NUM_THREADS": empty}))
    assert changes["OMP_NUM_THREADS"].action == "set"
    assert changes["OMP_NUM_THREADS"].before is None
    assert changes["OPENBLAS_NUM_THREADS"].detail == "unset, so it follows OMP_NUM_THREADS"
    assert changes["NUMBA_NUM_THREADS"].action == "set"


def test_force_replaces_what_the_user_set():
    theirs = {"OMP_NUM_THREADS": "6", "MKL_NUM_THREADS": "4", "NUMBA_NUM_THREADS": "2"}
    changes = by_name(plan_env(2, theirs, force=True))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        assert (changes[name].action, changes[name].before, changes[name].after) == ("set", theirs[name], "2")
        assert changes[name].detail == f"replaced your {theirs[name]}"
    assert changes["OPENBLAS_NUM_THREADS"].action == "left"
    assert changes["NUMBA_NUM_THREADS"].action == "same"


def test_skip_leaves_a_variable_alone():
    changes = by_name(plan_env(2, {"PYTHON_CPU_COUNT": "9"}, skip=["PYTHON_CPU_COUNT", "MKL_NUM_THREADS"]))
    assert changes["PYTHON_CPU_COUNT"].action == "skipped"
    assert changes["PYTHON_CPU_COUNT"].after == "9"
    assert changes["MKL_NUM_THREADS"].action == "skipped"
    assert changes["MKL_NUM_THREADS"].after is None
    assert changes["OMP_NUM_THREADS"].action == "set"


def test_skipping_openmp_does_not_make_the_others_follow_it():
    for environ in ({"OMP_NUM_THREADS": "6"}, {}):
        changes = by_name(plan_env(2, environ, skip=["OMP_NUM_THREADS"]))
        assert changes["OMP_NUM_THREADS"].action == "skipped"
        assert {(changes[name].action, changes[name].after) for name in FOLLOWERS} == {("set", "2")}


def test_unknown_skip_name_is_rejected():
    with pytest.raises(ValueError, match="NOT_A_VARIABLE"):
        plan_env(2, {}, skip=["NOT_A_VARIABLE"])


@pytest.mark.parametrize("count", [0, -1, 2.5, 2.0, True, "2", None, fractions.Fraction(2)])
def test_count_must_be_a_whole_number_of_one_or_more(count):
    with pytest.raises(ValueError, match="count must be a whole number, 1 or more"):
        plan_env(count, {})


def test_whole_number_takes_any_integer_type_and_names_the_argument():
    class Index(int):
        pass

    assert whole_number(3, "workers") == 3
    assert type(whole_number(Index(3), "workers")) is int
    with pytest.raises(ValueError, match=r"sessions must be a whole number, 1 or more, got 1\.5"):
        whole_number(1.5, "sessions")


def test_a_numpy_integer_is_a_whole_number():
    numpy = pytest.importorskip("numpy")
    assert whole_number(numpy.int64(4), "workers") == 4
    assert [c.after for c in plan_env(numpy.int32(8), {}, threads=numpy.int64(2))][:1] == ["2"]
    with pytest.raises(ValueError):
        whole_number(numpy.float64(4.0), "workers")


def test_skip_takes_one_name_or_several():
    assert skip_names("OMP_NUM_THREADS") == {"OMP_NUM_THREADS"}
    assert skip_names(["OMP_NUM_THREADS", "MKL_NUM_THREADS"]) == {"OMP_NUM_THREADS", "MKL_NUM_THREADS"}
    assert skip_names(()) == set()
    assert by_name(plan_env(2, {}, skip="PYTHON_CPU_COUNT"))["PYTHON_CPU_COUNT"].action == "skipped"
    with pytest.raises(ValueError, match=r"cannot skip unknown variable\(s\): A_TYPO, OMP$"):
        skip_names(["OMP", "OMP_NUM_THREADS", "A_TYPO"])
    # One wrong name given as a string is not split into letters.
    with pytest.raises(ValueError, match=r"cannot skip unknown variable\(s\): omp_num_threads$"):
        skip_names("omp_num_threads")


def test_a_value_is_shown_on_one_line_and_cut_when_long():
    assert shown("6") == "6"
    assert shown(None) == ""
    assert shown("6\necho INJECTED\x1b[0m\t#") == "6?echo INJECTED?[0m?#"
    assert shown("9" * 60) == "9" * 37 + "..."
    assert shown("9" * 40) == "9" * 40
    assert shown("abcdef", limit=5) == "ab..."


def test_apply_plan_writes_the_values_and_the_marker():
    environ = {"HOME": "/root", "MKL_NUM_THREADS": "4"}
    apply_plan(plan_env(2, environ), environ)
    assert environ["HOME"] == "/root"
    assert environ["MKL_NUM_THREADS"] == "4"
    assert environ["OMP_NUM_THREADS"] == "2"
    assert environ["PYTHON_CPU_COUNT"] == "2"
    managed = parse_marker(environ[MARKER])
    assert "MKL_NUM_THREADS" not in managed
    assert managed["OMP_NUM_THREADS"] == "2"
    assert environ[MARKER].startswith("2:OMP_NUM_THREADS,")
    assert set_by_user(environ, "MKL_NUM_THREADS")
    assert not set_by_user(environ, "OMP_NUM_THREADS")


def test_left_variables_stay_unset():
    environ = {"OMP_NUM_THREADS": "6"}
    apply_plan(plan_env(2, environ), environ)
    assert "OPENBLAS_NUM_THREADS" not in environ
    assert environ["OMP_NUM_THREADS"] == "6"
    assert environ["NUMBA_NUM_THREADS"] == "2"


def test_a_second_plan_sees_its_own_values_as_its_own():
    environ: dict[str, str] = {}
    apply_plan(plan_env(2, environ), environ)
    again = plan_env(2, environ)
    assert [c.name for c in again if c.action == "same"] == [*SET, SEARCH_PATH]
    assert {c.detail for c in again if c.name in SET} == {"already set by rightthreads"}
    assert [c.name for c in again if c.action == "left"] == FOLLOWERS
    before = dict(environ)
    apply_plan(again, environ)
    assert environ == before


def test_a_nested_call_with_another_count_replaces_its_own_values():
    environ: dict[str, str] = {}
    apply_plan(plan_env(4, environ), environ)
    inner = plan_env(1, environ)
    changed = [c for c in inner if c.changed]
    assert [(c.name, c.action, c.before, c.after, c.detail) for c in changed] == [
        (name, "set", "4", "1", "") for name in SET
    ]
    apply_plan(inner, environ)
    assert environ["OMP_NUM_THREADS"] == "1"
    assert environ[MARKER].startswith("1:")


def test_a_value_the_user_changed_afterwards_is_theirs_again():
    environ: dict[str, str] = {}
    apply_plan(plan_env(4, environ), environ)
    environ["OMP_NUM_THREADS"] = "3"
    changes = by_name(plan_env(1, environ))
    assert changes["OMP_NUM_THREADS"].action == "kept"
    assert changes["NUMBA_NUM_THREADS"].action == "set"
    apply_plan(list(changes.values()), environ)
    assert environ["OMP_NUM_THREADS"] == "3"
    assert "OMP_NUM_THREADS" not in parse_marker(environ[MARKER])


def test_a_follower_rightthreads_set_is_removed_once_the_user_sets_its_leader():
    # An earlier call set OPENBLAS_NUM_THREADS=4. The user then chose
    # OMP_NUM_THREADS=3. Left in place, the 4 would win inside OpenBLAS.
    environ = with_followers_set(4)
    environ["OMP_NUM_THREADS"] = "3"
    plan = plan_env(4, environ)
    changes = by_name(plan)
    for name in FOLLOWERS:
        assert (changes[name].action, changes[name].before, changes[name].after) == ("unset", "4", None)
        assert changes[name].changed
        assert changes[name].detail == (
            "an earlier rightthreads call set it. Removed so that it follows OMP_NUM_THREADS=3, which you set"
        )
    assert changes["NUMBA_NUM_THREADS"].action == "same"
    apply_plan(plan, environ)
    managed = parse_marker(environ[MARKER])
    for name in FOLLOWERS:
        assert name not in environ
        assert name not in managed
    # The next plan finds them unset and leaves them so.
    again = by_name(plan_env(4, environ))
    assert all(again[name].action == "left" for name in FOLLOWERS)
    # force puts rightthreads' own count in the leader, and they still follow it.
    forced = by_name(plan_env(4, environ, force=True))
    assert forced["OMP_NUM_THREADS"].after == "4"
    assert {forced[name].detail for name in FOLLOWERS} == {"unset, so it follows OMP_NUM_THREADS"}


@pytest.mark.parametrize("force", [False, True])
def test_a_follower_rightthreads_set_stays_set_beside_rightthreads_own_count(force):
    # An earlier call had a reason to set them, such as several workers.
    environ = with_followers_set(4)
    plan = plan_env(3, environ, force=force)
    for name in ("OMP_NUM_THREADS", *FOLLOWERS):
        change = by_name(plan)[name]
        assert (change.action, change.after, change.detail) == ("set", "3", "")
    apply_plan(plan, environ)
    assert {environ[name] for name in FOLLOWERS} == {"3"}
    assert all(name in parse_marker(environ[MARKER]) for name in FOLLOWERS)


def test_following_never_gives_a_library_more_than_it_may_have():
    # An earlier call gave these four 2 threads and left OMP_NUM_THREADS alone.
    changes = by_name(plan_env(4, with_followers_set(2)))
    assert changes["OMP_NUM_THREADS"].after == "4"
    for name in FOLLOWERS:
        assert (changes[name].action, changes[name].after) == ("left", "2")
        assert changes[name].detail == "already set lower by rightthreads"
    # force raises them with the rest.
    forced = by_name(plan_env(4, with_followers_set(2), force=True))
    assert {(forced[name].action, forced[name].after) for name in FOLLOWERS} == {("set", "4")}
    # Where OMP_NUM_THREADS is the smaller one, they go on following it.
    environ: dict[str, str] = {}
    apply_plan(plan_env(4, environ, threads=1), environ)
    later = by_name(plan_env(4, environ))
    assert later["OMP_NUM_THREADS"].after == "1"
    assert {later[name].detail for name in FOLLOWERS} == {"unset, so it follows OMP_NUM_THREADS"}


def test_a_follower_is_not_removed_for_a_leader_that_is_skipped():
    environ = with_followers_set(4)
    environ["OMP_NUM_THREADS"] = "3"
    changes = by_name(plan_env(4, environ, skip=["OMP_NUM_THREADS"]))
    assert all(changes[name].action == "same" for name in FOLLOWERS)


def test_marker_keeps_a_skipped_variable_with_its_older_value():
    environ: dict[str, str] = {}
    apply_plan(plan_env(2, environ), environ)
    apply_plan(plan_env(1, environ, skip=["PYTHON_CPU_COUNT"]), environ)
    managed = parse_marker(environ[MARKER])
    assert managed["OMP_NUM_THREADS"] == "1"
    assert managed["PYTHON_CPU_COUNT"] == "2"
    assert environ["PYTHON_CPU_COUNT"] == "2"
    assert environ[MARKER].endswith(";2:PYTHON_CPU_COUNT,cpus")
    # It is still rightthreads' own value, so a later call may lower it.
    assert by_name(plan_env(1, environ))["PYTHON_CPU_COUNT"].action == "set"


# --- CPUs shared by several worker processes ---------------------------------


def test_threads_and_cpus_can_differ():
    environ: dict[str, str] = {}
    changes = by_name(plan_env(8, environ, threads=2))
    assert changes["PYTHON_CPU_COUNT"].after == "8"
    for name in SET[:-1]:
        assert changes[name].after == "2", name
    apply_plan(list(changes.values()), environ)
    assert environ["OMP_NUM_THREADS"] == "2"
    assert environ["PYTHON_CPU_COUNT"] == "8"
    assert environ[MARKER] == "2:" + ",".join(SET[:-1]) + ";8:PYTHON_CPU_COUNT,cpus"
    assert parse_marker(environ[MARKER]) == {**dict.fromkeys(SET[:-1], "2"), "PYTHON_CPU_COUNT": "8"}
    assert not any(c.changed for c in plan_env(8, environ, threads=2))


def test_with_several_workers_every_variable_is_set():
    # joblib gives its workers a count of its own in each variable that is unset.
    environ: dict[str, str] = {}
    changes = by_name(plan_env(8, environ, threads=2, shared=True))
    assert {(c.action, c.after, c.detail) for c in changes.values() if c.name != "PYTHON_CPU_COUNT"} == {
        ("set", "2", "")
    }
    apply_plan(list(changes.values()), environ)
    assert parse_marker(environ[MARKER]) == {**dict.fromkeys(NAMES[:-1], "2"), "PYTHON_CPU_COUNT": "8"}
    # A later call finds them set, and does not take them away.
    for shared in (True, False):
        later = plan_env(8, environ, threads=2, shared=shared)
        assert {c.action for c in later if c.name != SEARCH_PATH} == {"same"}
    # One thread each is a share too.
    one = by_name(plan_env(1, {}, threads=1, shared=True))
    assert {one[name].after for name in FOLLOWERS} == {"1"}


def test_with_several_workers_your_own_count_is_still_followed():
    changes = by_name(plan_env(8, {"OMP_NUM_THREADS": "3"}, threads=2, shared=True))
    for name in FOLLOWERS:
        assert changes[name].detail == "unset, so it follows OMP_NUM_THREADS=3, which you set"
    skipped = by_name(plan_env(8, {}, threads=2, shared=True, skip=["OMP_NUM_THREADS"]))
    assert {(skipped[name].action, skipped[name].after) for name in FOLLOWERS} == {("set", "2")}


def test_a_kept_value_is_compared_with_the_cpus_not_the_threads():
    changes = by_name(plan_env(8, {"OMP_NUM_THREADS": "4"}, threads=2))
    assert changes["OMP_NUM_THREADS"].detail == "set by you"
    changes = by_name(plan_env(8, {"OMP_NUM_THREADS": "16"}, threads=2))
    assert changes["OMP_NUM_THREADS"].detail == "set by you, above the 8 CPUs available"


def test_threads_must_be_positive():
    with pytest.raises(ValueError, match="threads"):
        plan_env(2, {}, threads=0)


def test_without_a_limit_the_cpu_count_variable_is_left_alone():
    changes = by_name(plan_env(8, {}, threads=2, limited=False))
    assert changes["PYTHON_CPU_COUNT"].action == "left"
    assert changes["PYTHON_CPU_COUNT"].detail == "the count is the whole machine"
    assert changes["OMP_NUM_THREADS"].after == "2"
    environ: dict[str, str] = {}
    apply_plan(list(changes.values()), environ)
    assert "PYTHON_CPU_COUNT" not in environ
    assert "PYTHON_CPU_COUNT" not in environ[MARKER]


# --- the folder on PYTHONPATH, through which joblib divides the counts --------


@pytest.mark.parametrize("before", ["/a", "/a::/b", os.pathsep, "."])
def test_the_folder_goes_in_front_of_your_own_search_path(before):
    environ = {SEARCH_PATH: before}
    change = by_name(plan_env(2, environ))[SEARCH_PATH]
    assert (change.kind, change.action, change.before) == ("env", "set", before)
    # An empty entry stands for the current folder, so the rest stays as it was.
    assert change.after == JOBLIB_HOOK + os.pathsep + before
    apply_plan([change], environ)
    assert environ == {SEARCH_PATH: change.after}


def test_an_empty_search_path_is_unset_to_python():
    # "folder:" would add the current folder, which an empty PYTHONPATH does not.
    change = by_name(plan_env(2, {SEARCH_PATH: ""}))[SEARCH_PATH]
    assert (change.before, change.after) == (None, JOBLIB_HOOK)


def test_the_folder_is_added_once():
    environ = {SEARCH_PATH: os.pathsep.join(["/a", JOBLIB_HOOK, "/b"])}
    before = dict(environ)
    change = by_name(plan_env(2, environ))[SEARCH_PATH]
    assert (change.action, change.changed) == ("same", False)
    apply_plan([change], environ)
    assert environ == before


def test_the_search_path_is_left_alone_when_there_is_nothing_to_divide():
    # Each count is one worker's share already.
    assert SEARCH_PATH not in by_name(plan_env(8, {}, threads=2, shared=True))
    # Every thread count is yours, and joblib hands those on.
    assert SEARCH_PATH not in by_name(plan_env(2, dict.fromkeys(NAMES[:-1], "3")))
    assert SEARCH_PATH not in by_name(plan_env(2, {}, skip=NAMES[:-1]))
    # An earlier call set a count, and this one leaves it.
    lower = {"NUMBA_NUM_THREADS": "1", MARKER: "1:NUMBA_NUM_THREADS"}
    assert SEARCH_PATH in by_name(plan_env(2, lower, skip=[n for n in NAMES if n != "NUMBA_NUM_THREADS"]))


@pytest.mark.parametrize("environ", [{}, {SEARCH_PATH: "/a"}])
def test_the_search_path_can_be_skipped(environ):
    before = dict(environ)
    change = by_name(plan_env(2, environ, skip=[SEARCH_PATH], force=True))[SEARCH_PATH]
    assert (change.action, change.before, change.after) == (
        "skipped",
        environ.get(SEARCH_PATH),
        environ.get(SEARCH_PATH),
    )
    apply_plan([change], environ)
    assert environ == before


# --- a later call only lowers what an earlier call set -----------------------


def test_a_later_call_does_not_raise_what_rightthreads_set():
    environ: dict[str, str] = {}
    apply_plan(plan_env(4, environ, threads=1), environ)
    later = plan_env(4, environ)
    changes = by_name(later)
    assert changes["OMP_NUM_THREADS"].action == "left"
    assert changes["OMP_NUM_THREADS"].after == "1"
    assert changes["OMP_NUM_THREADS"].detail == "already set lower by rightthreads"
    assert changes["PYTHON_CPU_COUNT"].action == "same"
    before = dict(environ)
    apply_plan(later, environ)
    assert environ == before


def test_force_raises_what_rightthreads_set():
    environ: dict[str, str] = {}
    apply_plan(plan_env(1, environ), environ)
    forced = plan_env(4, environ, force=True)
    changed = [(c.name, c.action, c.before, c.after) for c in forced if c.changed]
    assert changed == [(name, "set", "1", "4") for name in SET]
    apply_plan(forced, environ)
    assert environ[MARKER].startswith("4:OMP_NUM_THREADS,")


# --- other names a library reads before OMP_NUM_THREADS ----------------------


@pytest.mark.parametrize(
    ("alias", "variable"),
    [
        ("OPENBLAS_DEFAULT_NUM_THREADS", "OPENBLAS_NUM_THREADS"),
        ("GOTO_NUM_THREADS", "OPENBLAS_NUM_THREADS"),
        ("BLIS_NT", "BLIS_NUM_THREADS"),
    ],
)
def test_an_older_name_the_user_set_is_respected(alias, variable):
    changes = by_name(plan_env(2, {alias: "3"}))
    assert changes[variable].action == "left"
    assert changes[variable].after is None
    assert changes[variable].detail == f"unset, so it follows {alias}=3, which you set"
    assert changes["OMP_NUM_THREADS"].action == "set"
    assert changes["MKL_NUM_THREADS"].detail == "unset, so it follows OMP_NUM_THREADS"
    assert by_name(plan_env(2, {alias: "3"}, force=True))[variable].action == "set"


def test_a_value_that_is_not_a_number_is_still_the_users():
    changes = by_name(plan_env(2, {"OMP_NUM_THREADS": "many"}))
    assert changes["OMP_NUM_THREADS"].action == "kept"
    assert changes["OMP_NUM_THREADS"].detail == "set by you"


def test_a_variable_the_user_removed_leaves_the_marker():
    environ: dict[str, str] = {}
    apply_plan(plan_env(4, environ), environ)
    del environ["NUMBA_NUM_THREADS"]
    apply_plan(plan_env(4, environ, skip=["NUMBA_NUM_THREADS"]), environ)
    assert "NUMBA_NUM_THREADS" not in environ
    assert "NUMBA_NUM_THREADS" not in parse_marker(environ[MARKER])
    # What the user puts there afterwards is theirs, also when it is the same count.
    environ["NUMBA_NUM_THREADS"] = "4"
    assert by_name(plan_env(4, environ))["NUMBA_NUM_THREADS"].action == "kept"


def test_marker_is_removed_when_nothing_is_managed():
    environ: dict[str, str] = {}
    apply_plan(plan_env(2, environ), environ)
    assert MARKER in environ
    environ.update({name: "3" for name in NAMES})
    apply_plan(plan_env(2, environ), environ)
    assert MARKER not in environ


def test_a_plan_with_rows_on_loaded_pools_writes_the_variables_alone():
    # The changes of an apply() call have both.
    environ: dict[str, str] = {}
    pool = Change("torch intra-op", "runtime", "set", "8", "2")
    apply_plan([pool, Change("OMP_NUM_THREADS", "env", "set", None, "2"), pool], environ)
    assert environ == {"OMP_NUM_THREADS": "2", MARKER: "2:OMP_NUM_THREADS"}


def test_nothing_follows_a_variable_the_user_removed_again():
    environ: dict[str, str] = {}
    apply_plan(plan_env(4, environ), environ)
    environ["OMP_NUM_THREADS"] = "3"
    apply_plan(plan_env(4, environ), environ)
    del environ["OMP_NUM_THREADS"]
    changes = by_name(plan_env(2, environ))
    assert (changes["OMP_NUM_THREADS"].action, changes["OMP_NUM_THREADS"].after) == ("set", "2")
    assert {changes[name].detail for name in FOLLOWERS} == {"unset, so it follows OMP_NUM_THREADS"}


@pytest.mark.parametrize(
    "text", [None, "", "garbage", ":OMP_NUM_THREADS", "2:", "2:UNKNOWN_NAME", ";;", ";:;"]
)
def test_a_broken_marker_means_nothing_is_managed(text):
    assert parse_marker(text) == {}


def test_a_partly_broken_marker_keeps_the_readable_part():
    assert parse_marker("2:OMP_NUM_THREADS,NOPE;junk;:x; 8 :PYTHON_CPU_COUNT") == {
        "OMP_NUM_THREADS": "2",
        "PYTHON_CPU_COUNT": "8",
    }


# --- the CPUs that joblib divides, which the marker names --------------------


def test_the_marker_names_the_cpus_beside_a_share_of_them():
    environ: dict[str, str] = {}
    apply_plan(plan_env(8, environ, threads=2, limited=False), environ, 8)
    assert environ[MARKER] == "2:" + ",".join(SET[:-1]) + ";8:cpus"
    # It is no variable, and a version that does not know it passes it over.
    assert parse_marker(environ[MARKER]) == dict.fromkeys(SET[:-1], "2")
    assert "cpus" not in environ
    # Without a new number the marker keeps the one it has.
    apply_plan(plan_env(8, environ, threads=2, limited=False), environ)
    assert environ[MARKER].endswith(";8:cpus")
    # There is nothing to divide where rightthreads set nothing.
    nothing: dict[str, str] = {}
    apply_plan([], nothing, 8)
    assert nothing == {}


def test_a_later_call_lowers_the_cpus_to_divide_and_does_not_raise_them():
    environ = {"OMP_NUM_THREADS": "2", MARKER: "2:OMP_NUM_THREADS;4:cpus"}
    assert [cpus_to_divide(cpus, environ) for cpus in (2, 4, 8)] == [2, 4, 4]
    assert cpus_to_divide(8, environ, force=True) == 8
    assert cpus_to_divide(8, {}) == 8
    # The entry is void once nothing that rightthreads set is in force.
    for count in ({}, {"OMP_NUM_THREADS": "3"}):
        assert cpus_to_divide(8, {MARKER: environ[MARKER], **count}) == 8


def test_python_cpu_count_says_how_many_cpus_there_are_to_divide():
    environ: dict[str, str] = {}
    for count in (4, 2):
        apply_plan(plan_env(count, environ), environ)
        assert environ[MARKER] == f"{count}:{','.join(SET)},cpus"
    # Version 0.1.0 left no other word of it, and a call inside may find more CPUs.
    environ = {**dict.fromkeys(SET, "4"), MARKER: f"4:{','.join(SET)}"}
    apply_plan(plan_env(8, environ, threads=4), environ, 8)
    assert environ[MARKER] == f"4:{','.join(SET)},cpus"
    # One that is yours, or skipped, is not about the counts of rightthreads.
    environ = {"PYTHON_CPU_COUNT": "2"}
    apply_plan(plan_env(4, environ), environ)
    assert environ[MARKER] == f"4:{','.join(SET[:-1])}"
    environ = {"PYTHON_CPU_COUNT": "2", MARKER: "2:PYTHON_CPU_COUNT"}
    apply_plan(plan_env(4, environ, skip=["PYTHON_CPU_COUNT"], force=True), environ, 4)
    assert environ[MARKER] == f"4:{','.join(SET[:-1])},cpus;2:PYTHON_CPU_COUNT"


@pytest.mark.parametrize("entry", ["0:cpus", "-1:cpus", "x:cpus", ":cpus", "cpus", f"{'9' * 5000}:cpus"])
def test_a_broken_number_of_cpus_is_passed_over(entry):
    environ = {"OMP_NUM_THREADS": "2", MARKER: f"2:OMP_NUM_THREADS;{entry}"}
    assert cpus_to_divide(8, environ) == 8
    apply_plan([], environ)
    assert environ[MARKER] == "2:OMP_NUM_THREADS"


@pytest.mark.parametrize("cpus", [0, -1, 1.5, True])
def test_apply_plan_refuses_a_number_of_cpus_that_is_no_whole_number(cpus):
    with pytest.raises(ValueError, match="cpus must be a whole number, 1 or more"):
        apply_plan([], {}, cpus)


# --- a library that refuses large counts -------------------------------------


def test_numexpr_is_never_given_more_than_its_maximum():
    # numexpr 2.14.2 prints an error and runs on one thread when its variable
    # is above 64, so 64 is the most it is given.
    changes = by_name(plan_env(96, {}))
    assert changes["OMP_NUM_THREADS"].after == "96"
    assert changes["NUMEXPR_NUM_THREADS"].after == "64"
    assert changes["NUMEXPR_NUM_THREADS"].action == "set"
    assert changes["NUMEXPR_NUM_THREADS"].detail == "numexpr takes at most 64 threads"
    # Up to there it follows OMP_NUM_THREADS like the others.
    assert by_name(plan_env(64, {}))["NUMEXPR_NUM_THREADS"].action == "left"
    assert by_name(plan_env(65, {}))["NUMEXPR_NUM_THREADS"].after == "64"
    # A count of exactly 64 is given as it is, with nothing to say about it.
    alone = by_name(plan_env(64, {}, skip=["OMP_NUM_THREADS"]))["NUMEXPR_NUM_THREADS"]
    assert (alone.action, alone.after, alone.detail) == ("set", "64", "")


def test_numexpr_maximum_follows_the_variable_that_moves_it():
    changes = by_name(plan_env(96, {"NUMEXPR_MAX_THREADS": "128"}))
    assert changes["NUMEXPR_NUM_THREADS"].detail == "unset, so it follows OMP_NUM_THREADS"
    for most in ("32", "1"):
        lower = by_name(plan_env(96, {"NUMEXPR_MAX_THREADS": most}))["NUMEXPR_NUM_THREADS"]
        assert (lower.after, lower.detail) == (most, f"NUMEXPR_MAX_THREADS allows at most {most}")
    for junk in ("", "many", "0", "-4"):
        assert by_name(plan_env(96, {"NUMEXPR_MAX_THREADS": junk}))["NUMEXPR_NUM_THREADS"].after == "64"


def test_the_numexpr_maximum_applies_to_each_workers_share():
    changes = by_name(plan_env(256, {}, threads=128))
    assert changes["OMP_NUM_THREADS"].after == "128"
    assert changes["NUMEXPR_NUM_THREADS"].after == "64"
    assert changes["PYTHON_CPU_COUNT"].after == "256"
    assert by_name(plan_env(256, {}, threads=32))["NUMEXPR_NUM_THREADS"].action == "left"


def test_a_capped_plan_is_stable_and_marked():
    environ = {}
    apply_plan(plan_env(96, environ), environ)
    assert environ["NUMEXPR_NUM_THREADS"] == "64"
    assert parse_marker(environ[MARKER])["NUMEXPR_NUM_THREADS"] == "64"
    again = by_name(plan_env(96, environ))
    assert again["NUMEXPR_NUM_THREADS"].action == "same"
    # The capped variable is not mistaken for a smaller share from an outer call.
    assert earlier_share(environ) == 96


def test_forcing_over_a_user_value_still_respects_the_maximum():
    change = by_name(plan_env(96, {"NUMEXPR_NUM_THREADS": "80"}, force=True))["NUMEXPR_NUM_THREADS"]
    assert change.after == "64"
    assert change.detail == "replaced your 80, numexpr takes at most 64 threads"
    kept = by_name(plan_env(96, {"NUMEXPR_NUM_THREADS": "80"}))["NUMEXPR_NUM_THREADS"]
    assert (kept.action, kept.after) == ("kept", "80")


def test_threads_per_worker_gives_every_worker_at_least_one():
    assert [threads_per_worker(8, n) for n in (1, 2, 3, 4, 8, 9, 64)] == [8, 4, 2, 2, 1, 1, 1]
    assert threads_per_worker(1, 1) == 1
    for bad in (0, -1, 1.5, True, "2"):
        with pytest.raises(ValueError, match="workers must be a whole number"):
            threads_per_worker(8, bad)


def test_pool_size_treats_an_earlier_size_as_a_ceiling():
    assert pool_size(8, 1, {}) == (8, None)
    assert pool_size(8, 4, {}) == (2, None)

    outer: dict[str, str] = {}
    apply_plan(plan_env(8, outer, threads=2), outer)  # as `rightthreads run --workers 4` leaves it
    # A plain call inside keeps the share. The second value says the size came from there.
    assert pool_size(8, 1, outer) == (2, 2)
    # The same call again is not a second division.
    assert pool_size(8, 4, outer) == (2, None)
    # A smaller size of its own is taken, a larger one is not.
    assert pool_size(8, 8, outer) == (1, None)
    assert pool_size(8, 2, outer) == (2, 2)
    assert pool_size(1, 1, outer) == (1, None)
    assert pool_size(8, 1, outer, force=True) == (8, None)
    # Values the user has changed since are not a size rightthreads left.
    theirs = {name: "5" for name in outer if name != MARKER} | {MARKER: outer[MARKER]}
    assert pool_size(8, 1, theirs) == (8, None)


def test_earlier_share_is_the_smallest_pool_size_rightthreads_left():
    assert earlier_share({}) is None
    # A number the user chose is not a share rightthreads gave.
    assert earlier_share({"OMP_NUM_THREADS": "1"}) is None

    environ = {}
    apply_plan(plan_env(8, environ, threads=2), environ)
    # PYTHON_CPU_COUNT=8 states the CPUs, not a pool size.
    assert earlier_share(environ) == 2

    environ["OMP_NUM_THREADS"] = "16"  # changed by the user since
    assert earlier_share(environ) == 2
    environ["MKL_NUM_THREADS"] = "1"  # also the user's, so it does not count
    assert earlier_share(environ) == 2
    assert earlier_share({MARKER: "2:OMP_NUM_THREADS"}) is None
    assert earlier_share({MARKER: "x:OMP_NUM_THREADS", "OMP_NUM_THREADS": "x"}) is None


def test_what_a_call_returns_cannot_be_changed_afterwards():
    detection = Detection(2, "quota", 8)
    change = Change("OMP_NUM_THREADS", "env", "set", None, "2")
    for thing, field in (
        (detection, "effective"),
        (change, "after"),
        (VARIABLES[0], "name"),
        (Result(detection, (change,)), "workers"),
        (Report(detection, (change,)), "workers"),
        (LibraryRow("numpy", None, "", None, None), "note"),
        (Reading("numpy"), "note"),
    ):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(thing, field, 1)


def test_change_as_dict():
    change = plan_env(2, {})[0]
    assert change.as_dict() == {
        "name": "OMP_NUM_THREADS",
        "kind": "env",
        "action": "set",
        "before": None,
        "after": "2",
        "detail": "",
    }
