"""The thread-count environment variables, and the plan for setting them.

``plan_env`` decides what to do with each variable and changes nothing.
``apply_plan`` writes a plan into an environment mapping.
"""

from __future__ import annotations

import numbers
import os
import re
from collections.abc import Iterable, Mapping, MutableMapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = ["VARIABLES", "Change", "EnvVar", "apply_plan", "plan_env"]

# Records which variables rightthreads itself set and to what, so that a later
# call can tell its own values from ones the user chose.
MARKER = "RIGHTTHREADS_MANAGED"

# An entry of the marker that is no variable: the CPUs that a process and its
# workers have together. The counts can be smaller, as with ``--workers``.
MARKED_CPUS = "cpus"

# The one variable without a count that rightthreads changes. A Python program
# finds the sitecustomize.py in the folder below through it, and runs that file
# at its start. The file has joblib give each worker its share of the CPUs.
SEARCH_PATH = "PYTHONPATH"
JOBLIB_HOOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_joblib_hook")

# Said of a setter that changes the count for the thread it is called from.
# Threads the program starts later, or already has, keep the size they had.
CALLING_THREAD = "for the calling thread only"
# Why apply() keeps a loaded pool that is larger than the count: its size
# is none of those the library picks by itself.
SIZED_BY_PROGRAM = "sized by your program, not by the library"


# A whole number as OpenBLAS, the OpenMP runtimes and Polars read one. int()
# also takes "1_0" and the digits of other scripts.
_WHOLE_NUMBER = re.compile(r"\s*\+?[0-9]+\s*", re.ASCII)

# Variables that apply() gave to child processes without a place in os.environ.
UNLISTED: dict[str, str] = {}


def environment() -> dict[str, str]:
    """What a child process gets: os.environ, and the variables that are not in it."""
    unlisted = {name: value for name, value in UNLISTED.items() if _value(os.environ, name) is None}
    return {**os.environ, **unlisted}


def shown(value: str | None, limit: int = 40) -> str:
    """A value from the environment, made safe to print on one line."""
    text = "".join(ch if ch.isprintable() else "?" for ch in value or "")
    return text if len(text) <= limit else text[: limit - 3] + "..."


@dataclass(frozen=True)
class EnvVar:
    """One variable that rightthreads sets.

    ``follows`` names the variables the library falls back to when this one
    is unset, in the order the library reads them. This variable is left
    unset while one of those gives the library its count, so that a program
    that sets OMP_NUM_THREADS itself later still reaches the library.
    ``reads_lists`` is false for a library that cannot read a list such as
    ``"4,2"`` there, which OpenMP allows in OMP_NUM_THREADS.

    ``counts`` is ``"threads"`` for the size of a thread pool and ``"cpus"``
    for a count of CPUs. The two differ when the CPUs are shared by several
    worker processes.

    ``ceiling`` is the largest value the library accepts, when it has one.
    ``ceiling_from`` names a variable through which the user can move it.
    """

    name: str
    used_by: str
    follows: tuple[str, ...] = ()
    docs: str = ""
    counts: str = "threads"
    ceiling: int | None = None
    ceiling_from: str = ""
    reads_lists: bool = True


VARIABLES: tuple[EnvVar, ...] = (
    EnvVar(
        "OMP_NUM_THREADS",
        "OpenMP runtimes, and the libraries built on them",
        docs="https://www.openmp.org/spec-html/5.0/openmpse50.html",
    ),
    EnvVar(
        "OPENBLAS_NUM_THREADS",
        "OpenBLAS (NumPy and SciPy wheels)",
        follows=("OPENBLAS_DEFAULT_NUM_THREADS", "GOTO_NUM_THREADS", "OMP_NUM_THREADS"),
        docs="https://github.com/OpenMathLib/OpenBLAS/blob/develop/docs/runtime_variables.md",
    ),
    EnvVar(
        "MKL_NUM_THREADS",
        "Intel MKL",
        follows=("OMP_NUM_THREADS",),
        docs="https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-linux/2025-0/onemkl-specific-env-vars-for-openmp-thread-ctrl.html",
    ),
    EnvVar(
        "BLIS_NUM_THREADS",
        "BLIS",
        follows=("BLIS_NT", "OMP_NUM_THREADS"),
        docs="https://github.com/flame/blis/blob/master/docs/Multithreading.md",
    ),
    # numexpr drops to one thread, with an error message, when it is asked for
    # more threads than its maximum. The maximum is 64 unless
    # NUMEXPR_MAX_THREADS gives another. It cannot be imported when
    # OMP_NUM_THREADS holds a list and its own variable is unset.
    EnvVar(
        "NUMEXPR_NUM_THREADS",
        "numexpr",
        follows=("OMP_NUM_THREADS",),
        docs="https://numexpr.readthedocs.io/en/latest/user_guide.html#threadpool-configuration",
        ceiling=64,
        ceiling_from="NUMEXPR_MAX_THREADS",
        reads_lists=False,
    ),
    EnvVar(
        "NUMBA_NUM_THREADS",
        "Numba",
        docs="https://numba.readthedocs.io/en/stable/reference/envvars.html#envvar-NUMBA_NUM_THREADS",
    ),
    EnvVar(
        "POLARS_MAX_THREADS",
        "Polars",
        docs="https://docs.polars.io/api/python/stable/reference/api/polars.thread_pool_size.html",
    ),
    EnvVar(
        "TF_NUM_INTRAOP_THREADS",
        "TensorFlow, threads inside one operation",
        docs="https://github.com/tensorflow/tensorflow/blob/master/tensorflow/core/common_runtime/process_util.cc",
    ),
    EnvVar(
        "TF_NUM_INTEROP_THREADS",
        "TensorFlow, operations run side by side",
        docs="https://github.com/tensorflow/tensorflow/blob/master/tensorflow/core/common_runtime/process_util.cc",
    ),
    EnvVar(
        "ORT_INTRA_OP_NUM_THREADS",
        "ONNX Runtime, sessions that leave the count unset",
    ),
    EnvVar(
        "ORT_INTER_OP_NUM_THREADS",
        "ONNX Runtime, parallel execution mode",
    ),
    EnvVar(
        "PYTHON_CPU_COUNT",
        "Python 3.13 and newer: os.cpu_count() in child interpreters",
        docs="https://docs.python.org/3/using/cmdline.html#envvar-PYTHON_CPU_COUNT",
        counts="cpus",
    ),
)

_BY_NAME = {var.name: var for var in VARIABLES}
# The first of the variables, which OpenBLAS, MKL, BLIS and numexpr follow.
_OPENMP = VARIABLES[0].name
_CPU_COUNT = VARIABLES[-1].name


@dataclass(frozen=True)
class Change:
    """What happened, or would happen, to one variable or one thread pool.

    ``action`` is one of:

    - ``"set"``: given the new count.
    - ``"kept"``: the user set it, so it was not touched.
    - ``"left"``: left as it was because nothing needed doing. An unset
      variable whose library follows another variable is one case. A pool or
      a value that is already small enough is another.
    - ``"same"``: it already held this value. An earlier call of rightthreads
      set it, or the user did and ``force`` was given.
    - ``"unset"``: an earlier call of rightthreads set it, and it was removed
      so that its library follows another variable.
    - ``"skipped"``: the caller asked for it to be skipped.
    - ``"failed"``: the library refused the change.
    """

    name: str
    kind: str
    action: str
    before: str | None
    after: str | None
    detail: str = ""

    @property
    def changed(self) -> bool:
        return self.action in ("set", "unset")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_marker(text: str | None) -> dict[str, str]:
    """Read the marker as name to value.

    The marker lists the names under each value, for example
    ``"2:OMP_NUM_THREADS,MKL_NUM_THREADS;8:PYTHON_CPU_COUNT,cpus"``. The
    last entry is no variable and is left out here. See ``cpus_to_divide``.
    """
    managed: dict[str, str] = {}
    for group in (text or "").split(";"):
        value, sep, names = group.partition(":")
        value = value.strip()
        if not sep or not value:
            continue
        for name in names.split(","):
            if name in _BY_NAME:
                managed[name] = value
    return managed


def format_marker(managed: Mapping[str, str], cpus: int | None = None) -> str | None:
    """Write the marker, or return None when nothing is managed."""
    groups: dict[str, list[str]] = {}
    for var in VARIABLES:
        if var.name in managed:
            groups.setdefault(managed[var.name], []).append(var.name)
    if not groups:
        return None
    if cpus is not None:
        groups.setdefault(str(cpus), []).append(MARKED_CPUS)
    return ";".join(f"{value}:{','.join(names)}" for value, names in groups.items())


def _marked_cpus(environ: Mapping[str, str]) -> int | None:
    """The CPUs that the marker names, while a count from it is still in force."""
    text = environ.get(MARKER) or ""
    if any(environ.get(name) == value for name, value in parse_marker(text).items()):
        for group in text.split(";"):
            value, _, names = group.partition(":")
            if MARKED_CPUS in names.split(",") and holds_count(value, lists=False):
                return int(value)
    return None


def cpus_to_divide(cpus: int, environ: Mapping[str, str], force: bool = False) -> int:
    """The CPUs that this process and its workers have together, for the marker.

    That is ``cpus``, or the smaller number an earlier call of rightthreads
    left there. ``force`` ignores the earlier call.
    """
    earlier = None if force else _marked_cpus(environ)
    return cpus if earlier is None else min(cpus, earlier)


def _value(environ: Mapping[str, str], name: str) -> str | None:
    """The variable's value, with empty and blank treated as unset."""
    value = environ.get(name)
    if value is None or not value.strip():
        return None
    return value


def set_by_user(environ: Mapping[str, str], name: str) -> bool:
    """True when the variable holds a value rightthreads did not put there."""
    value = _value(environ, name)
    return value is not None and parse_marker(environ.get(MARKER)).get(name) != value


def _number(value: str | None) -> int | None:
    """The leading whole number of a value such as ``"4"`` or ``"4,2"``."""
    first = (value or "").split(",")[0]
    try:
        return int(first) if _WHOLE_NUMBER.fullmatch(first) else None
    except ValueError:  # It has more digits than int() converts.
        return None


def holds_count(value: str | None, lists: bool = True) -> bool:
    """True when a library can take a thread count from this value.

    ``"abc"`` and ``"0"`` are no counts, and neither is a number in other
    digits than 0 to 9. A library that finds one there does not get its size
    from it. Of a list such as ``"4,2"`` the first number counts, unless
    ``lists`` is false.
    """
    number = _number(value) if lists or "," not in (value or "") else None
    return number is not None and number >= 1


def earlier_share(environ: Mapping[str, str]) -> int | None:
    """The smallest pool size an earlier call of rightthreads left behind.

    A wrapper started with ``--workers`` gives each worker a share of the
    CPUs. A later call inside a worker reads that share here, so it can keep
    pools that have no variable of their own within it.
    """
    sizes = []
    for name, value in parse_marker(environ.get(MARKER)).items():
        var, number = _BY_NAME[name], _number(value)
        # A variable with a ceiling may hold less than the share.
        if var.counts != "threads" or var.ceiling is not None:
            continue
        if environ.get(name) == value and number is not None:
            sizes.append(number)
    return min(sizes) if sizes else None


def _ceiling(var: EnvVar, environ: Mapping[str, str]) -> tuple[int | None, str]:
    """The largest value the library accepts, and where that number is from."""
    if var.ceiling is None:
        return None, ""
    moved = _number(_value(environ, var.ceiling_from)) if var.ceiling_from else None
    if moved is not None and moved >= 1:
        return moved, f"{var.ceiling_from} allows at most {moved}"
    return var.ceiling, f"{var.used_by} takes at most {var.ceiling} threads"


def whole_number(value: object, name: str) -> int:
    """``value`` as an int of 1 or more. A ValueError names the argument otherwise."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
        raise ValueError(f"{name} must be a whole number, 1 or more, got {value!r}")
    return int(value)


def skip_names(skip: Iterable[str] | str) -> set[str]:
    """The variables to leave alone. A single name may be given as a string."""
    names = {skip} if isinstance(skip, str) else set(skip)
    unknown = sorted(str(name) for name in names if name not in _BY_NAME and name != SEARCH_PATH)
    if unknown:
        raise ValueError(f"cannot skip unknown variable(s): {', '.join(unknown)}")
    return names


def threads_per_worker(cpus: int, workers: int) -> int:
    """The CPUs divided among worker processes, at least one thread each."""
    return max(1, cpus // whole_number(workers, "workers"))


def pool_size(
    cpus: int, workers: int, environ: Mapping[str, str], force: bool = False
) -> tuple[int, int | None]:
    """The size for each thread pool, and the earlier size when that is what set it.

    An earlier call of rightthreads, such as the wrapper that started this
    process, left its pool size in the environment. That size is a ceiling:
    a later call goes below it but not above. It is not divided again by
    ``workers``, because a program that calls ``apply(workers=4)`` at import
    runs that line once more in every worker process it spawns. ``force``
    ignores the earlier call.
    """
    threads = threads_per_worker(cpus, workers)
    earlier = None if force else earlier_share(environ)
    if earlier is not None and earlier < threads:
        return earlier, earlier
    return threads, None


def plan_env(
    count: int,
    environ: Mapping[str, str],
    *,
    threads: int | None = None,
    shared: bool = False,
    force: bool = False,
    skip: Iterable[str] = (),
    limited: bool = True,
) -> list[Change]:
    """Decide what to do with every variable in ``VARIABLES``, and with PYTHONPATH.

    ``count`` is the number of usable CPUs. ``threads`` is the size to give
    each thread pool, which is ``count`` unless the CPUs are shared by
    several worker processes. ``shared=True`` says that they are.
    ``limited=False`` says that ``count`` is simply the whole machine, so a
    variable that only states the CPU count is left alone.

    A variable the user set is kept unless ``force`` is true. A variable
    whose library falls back to another one is left unset when that one
    gives it the count, whether the user set it or this plan does. With
    ``shared`` it follows only one the user set, because joblib gives its
    workers a count of its own in every variable that is unset. A value an
    earlier call of rightthreads set is lowered, and raised only when
    ``force`` is true. It is removed when its library should follow one the
    user has set since.

    joblib hands a variable that is set on to each of its workers as it is.
    So the last change adds a folder to PYTHONPATH, through which joblib gives
    each worker its share of the CPUs. There is none with ``shared``, whose
    counts are for one worker already, nor when the plan leaves no count of
    its own.
    Nothing is written. Pass the result to ``apply_plan``.
    """
    count = whole_number(count, "count")
    threads = count if threads is None else whole_number(threads, "threads")
    skipped = skip_names(skip)

    cpus = "CPU" if count == 1 else "CPUs"
    changes: list[Change] = []
    # The count this plan leaves in OMP_NUM_THREADS, unless that is the user's.
    openmp: int | None = None
    for var in VARIABLES:
        wanted = threads if var.counts == "threads" else count
        ceiling, ceiling_text = _ceiling(var, environ)
        capped = ceiling is not None and wanted > ceiling
        target = str(ceiling if capped else wanted)
        before = _value(environ, var.name)
        mine = not set_by_user(environ, var.name)
        held = _number(before)
        leaders = [n for n in var.follows if n not in skipped and set_by_user(environ, n)]
        if force:  # The plan replaces every variable of the user's that it knows.
            leaders = [n for n in leaders if n not in _BY_NAME]
        followed = next((n for n in leaders if holds_count(_value(environ, n), var.reads_lists)), None)
        leader = None
        if followed is not None and not force:
            leader = f"{followed}={shown(_value(environ, followed))}, which you set"
        elif openmp is not None and openmp <= int(target) and _OPENMP in var.follows:
            # The target is lower where numexpr's maximum is.
            leader = _OPENMP if before is None and not leaders and not shared else None

        if var.name in skipped:
            changes.append(Change(var.name, "env", "skipped", before, before, "skipped on request"))
        elif before is not None and not mine and not force:
            detail = "set by you"
            if held is not None and held > count:
                detail += f", above the {count} {cpus} available"
            changes.append(Change(var.name, "env", "kept", before, before, detail))
        elif leader is not None:
            if before is None:
                changes.append(Change(var.name, "env", "left", None, None, f"unset, so it follows {leader}"))
            else:
                # An earlier call set this one, when it could not follow the other.
                detail = f"an earlier rightthreads call set it. Removed so that it follows {leader}"
                changes.append(Change(var.name, "env", "unset", before, None, detail))
        elif before is None and var.counts == "cpus" and not limited:
            changes.append(Change(var.name, "env", "left", None, None, "the count is the whole machine"))
        elif before == target:
            detail = "already set by rightthreads" if mine else "already this value"
            changes.append(Change(var.name, "env", "same", before, target, detail))
        elif held is not None and held < int(target) and not force:
            detail = "already set lower by rightthreads"
            changes.append(Change(var.name, "env", "left", before, before, detail))
        else:
            details = [f"replaced your {shown(before)}"] if before is not None and not mine else []
            if capped:
                details.append(ceiling_text)
            if leaders and not force:
                values = " or ".join(f"{n}={shown(_value(environ, n))}" for n in leaders)
                details.append(f"it cannot follow {values}, which you set")
            changes.append(Change(var.name, "env", "set", before, target, ", ".join(details)))
        if var.name == _OPENMP and changes[-1].action in ("set", "same", "left"):
            openmp = _number(changes[-1].after)
    if not shared and any(map(_leaves_own_threads, changes)):
        changes.append(_plan_joblib_hook(environ, skipped))
    return changes


def _leaves_own_threads(change: Change) -> bool:
    """True when the variable ends up with a thread count that rightthreads chose."""
    own = change.after is not None and change.action in ("set", "same", "left")
    return own and _BY_NAME[change.name].counts == "threads"


def _plan_joblib_hook(environ: Mapping[str, str], skipped: set[str]) -> Change:
    """What to do with PYTHONPATH, so that joblib's workers share the CPUs."""
    before = environ.get(SEARCH_PATH) or None  # Python takes an empty one for unset.
    if SEARCH_PATH in skipped:
        return Change(SEARCH_PATH, "env", "skipped", before, before, "skipped on request")
    if before is not None and JOBLIB_HOOK in before.split(os.pathsep):
        detail = "has the folder already, so that joblib's workers share the CPUs"
        return Change(SEARCH_PATH, "env", "same", before, before, detail)
    after = JOBLIB_HOOK if before is None else JOBLIB_HOOK + os.pathsep + before
    detail = "one folder added, so that joblib's workers share the CPUs"
    return Change(SEARCH_PATH, "env", "set", before, after, detail)


def apply_plan(changes: Iterable[Change], environ: MutableMapping[str, str], cpus: int | None = None) -> None:
    """Write a plan from ``plan_env`` into ``environ`` and update the marker.

    ``cpus`` is the number of CPUs that joblib divides among its workers. The
    default is the number that an earlier call left. A lower one in
    PYTHON_CPU_COUNT wins when rightthreads set that. With none of these,
    joblib divides the largest count that rightthreads set.
    """
    managed = parse_marker(environ.get(MARKER))
    cpus = _marked_cpus(environ) if cpus is None else whole_number(cpus, "cpus")
    for change in changes:
        if change.kind != "env":
            continue
        if change.name == _CPU_COUNT and change.action in ("set", "same", "left"):
            stated = _number(change.after)
            cpus = min((n for n in (cpus, stated) if n is not None), default=None)
        if change.action in ("set", "same") and change.after is not None:
            environ[change.name] = change.after
            if change.name in _BY_NAME:
                managed[change.name] = change.after
        elif change.action == "unset":
            environ.pop(change.name, None)
    # Drop the entries whose variable was removed, or holds a value of the user's.
    managed = {name: value for name, value in managed.items() if environ.get(name) == value}
    marker = format_marker(managed, cpus)
    if marker is None:
        environ.pop(MARKER, None)
    else:
        environ[MARKER] = marker
