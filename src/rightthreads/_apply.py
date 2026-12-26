"""Size the thread pools of the running process."""

from __future__ import annotations

import contextlib
import ctypes
import importlib.util
import math
import os
import re
import sys
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from ._detect import Detection, detect
from ._env import (
    CALLING_THREAD,
    MARKER,
    SEARCH_PATH,
    SIZED_BY_PROGRAM,
    UNLISTED,
    VARIABLES,
    Change,
    _number,
    _value,
    apply_plan,
    cpus_to_divide,
    environment,
    holds_count,
    parse_marker,
    plan_env,
    pool_size,
    set_by_user,
    skip_names,
    threads_per_worker,
    whole_number,
)
from ._joblib_hook.sitecustomize import install

__all__ = ["Result", "apply", "ort_session_options"]

# The variables that decide the size of each BLAS threadpoolctl reports, in the
# order the library reads them. For an OpenBLAS built on OpenMP, and an OpenMP
# runtime itself, see _openmp_variables.
_GOVERNED_BY = {
    "openblas": (
        "OPENBLAS_NUM_THREADS",
        "OPENBLAS_DEFAULT_NUM_THREADS",
        "GOTO_NUM_THREADS",
        "OMP_NUM_THREADS",
    ),
    "mkl": ("MKL_NUM_THREADS", "OMP_NUM_THREADS"),
    "blis": ("BLIS_NUM_THREADS", "BLIS_NT", "OMP_NUM_THREADS"),
}
# PyTorch lets MKL_NUM_THREADS override OMP_NUM_THREADS, also in a build
# without MKL.
_TORCH_INTRA_OP = ("MKL_NUM_THREADS", "OMP_NUM_THREADS")
# Every variable a library may size its pool by.
_POOL_VARIABLES = sorted({name for var in VARIABLES for name in (var.name, *var.follows)})

# The pool sizes that calls of apply() asked for in this process. A pool that
# cannot be resized twice may still have an earlier one.
_asked_for: set[int] = set()

# The counts each variable is known to have held: when the process started,
# when this module was imported, and at each call of apply(). A library may
# have sized its pool by one of them, or been given it, before it changed.
_held: dict[str, set[int]] = {}

# The variables that apply() set in this process while TensorFlow was loaded.
# TensorFlow may have started by then, and then it did not read them.
_set_late: set[str] = set()

_START_ENVIRONMENT = os.path.join(os.sep, "proc", "self", "environ")


def _start_environment() -> dict[str, str]:
    """The variables this process was started with. Empty where the system does not show them."""
    try:
        with open(_START_ENVIRONMENT, "rb") as handle:
            entries = os.fsdecode(handle.read()).split("\0")
    except OSError:
        return {}
    return {name: value for name, _, value in (entry.partition("=") for entry in entries)}


def _note_counts(environ: Mapping[str, str]) -> None:
    """Remember the counts that the variables of the thread pools hold."""
    for name in _POOL_VARIABLES:
        number = _number(_value(environ, name))
        if number is not None:
            _held.setdefault(name, set()).add(number)


# The program may change a variable before its first call of apply().
_note_counts(_start_environment())
_note_counts(os.environ)


@dataclass(frozen=True)
class Result:
    """What ``apply`` found and what it did."""

    detection: Detection
    changes: tuple[Change, ...]
    applied: bool = True
    workers: int = 1
    earlier: int | None = None

    @property
    def cpus(self) -> int:
        """The CPUs this process may use."""
        return self.detection.effective

    @property
    def threads(self) -> int:
        """The size given to each thread pool: the CPUs divided by the workers.

        ``earlier`` is the pool size an earlier call of rightthreads left in
        the environment. It is set when it is the smaller number, and is
        then the size.
        """
        return self.earlier if self.earlier is not None else threads_per_worker(self.cpus, self.workers)

    @property
    def changed(self) -> tuple[Change, ...]:
        """Only the variables and pools that were given a new value."""
        return tuple(change for change in self.changes if change.changed)

    def as_dict(self) -> dict[str, Any]:
        return {
            "cpus": self.cpus,
            "workers": self.workers,
            "earlier": self.earlier,
            "threads": self.threads,
            "applied": self.applied,
            "detection": self.detection.as_dict(),
            "changes": [change.as_dict() for change in self.changes],
        }

    def summary(self) -> str:
        """One line, suitable for a log."""
        from ._report import summary_line

        return summary_line(self.detection, self.changes, workers=self.workers, earlier=self.earlier)

    def __str__(self) -> str:
        from ._report import format_changes, format_detection, why_nothing_changes

        parts = [format_detection(self.detection, self.workers, self.earlier)]
        if self.changes:
            parts.append(format_changes(self.changes))
        else:
            parts.append(f"{why_nothing_changes(self.detection)}, so nothing was changed.")
        return "\n\n".join(parts)


def apply(
    cpus: float | None = None,
    *,
    workers: int = 1,
    force: bool = False,
    rounding: str = "up",
    skip: Iterable[str] = (),
    runtime: bool = True,
) -> Result:
    """Detect the CPU limit and size this process's thread pools to it.

    Environment variables are set for libraries that have not been imported
    yet and for child processes. A library that is already imported has its
    own setter called, and only to make a pool smaller unless ``force`` is
    true. Call ``apply`` before the imports where you can, because the
    setters reach less:

    - An OpenMP pool, an OpenBLAS built on OpenMP and Intel MKL are resized
      for the calling thread only. PyTorch's intra-op pool is resized for
      that thread and for threads that have not used PyTorch yet.
    - PyTorch accepts one call that sizes its inter-op pool, so a
      ``torch.set_num_interop_threads`` of your own has to come before
      ``apply``, which then leaves that pool alone if it is small enough.
    - Numba takes the count for the whole process until its threads start,
      which its first parallel function does. After that it is resized for
      the calling thread only, and refuses a new ``NUMBA_NUM_THREADS``. The
      variable is then left as it was, so child processes do not inherit a
      count through it.
    - numexpr can hang when it is resized while another thread computes with
      it, so it is resized only when no other Python thread is alive.
    - Where ``OMP_NUM_THREADS`` in ``os.environ`` would let a loaded
      scikit-learn pass the quota, it is given to child processes and to
      libraries loaded later without a place in ``os.environ``. A child
      that is started with a copy of ``os.environ`` does not get it.

    joblib hands a variable that is set on to each of its worker processes as
    it is. So that they do not all get the full count, one method of joblib
    is wrapped, now or when the program imports it, and gives each worker its
    share of the CPUs. A folder that is added to PYTHONPATH does the same in
    child processes. With ``skip="PYTHONPATH"`` the call does neither, nor
    with ``workers`` above 1, because the CPUs are then divided already.

    The setters known are those of PyTorch, numexpr, Numba, PyArrow and
    TensorFlow, and threadpoolctl covers BLAS and OpenMP pools when it is
    installed. A pool of any other library keeps its size. Polars has no
    setter. It is reported once its threads run.

    Nothing is changed when no limit is found. Pass ``cpus`` to choose the
    count yourself. A fractional quota or count is rounded up, or down with
    ``rounding="down"``, and never below 1. ``workers`` is the number of
    worker processes that share the CPUs: each pool then gets the CPUs
    divided by the workers, at least one thread, and this also applies when
    no limit is found.

    A variable you set is kept unless ``force`` is true, and so is the pool
    it controls. A loaded pool that is larger than the count in it, because
    you set the variable after the import, is given that count. A pool your
    program sized itself is kept too, for example with
    ``torch.set_num_threads(6)``. That is told from the size: a pool larger
    than the count, at a size the library does not pick by itself, is
    taken to be yours. A count that an earlier call of rightthreads set, such as
    the wrapper that started this process, is a ceiling: this call goes
    below it but not above. ``workers`` always divides the CPUs that were
    found, so calling ``apply`` again with the same arguments changes
    nothing. ``skip`` names variables to leave alone, together with the
    pools they control, also when ``force`` is true. ``runtime=False``
    leaves every loaded pool at its size.
    """
    skipped = skip_names(skip)
    workers = whole_number(workers, "workers")
    detection = detect(cpus, rounding=rounding)
    environ = environment()
    _note_counts(os.environ)
    threads, earlier = pool_size(detection.effective, workers, environ, force)
    if not detection.limited and workers == 1 and earlier is None:
        return Result(detection, (), applied=False)

    changes = plan_env(
        detection.effective,
        environ,
        threads=threads,
        shared=workers > 1,
        force=force,
        skip=skipped,
        limited=detection.limited,
    )
    # The loaded pools come first. Some libraries pick their size on first
    # use, and would otherwise pick it from the variables set just below.
    pools, notes = _find_pools() if runtime else ([], [])
    _note_own_sizes(pools, detection)
    planned = {change.name: change for change in changes}
    resized = [_resize(pool, threads, planned, force) for pool in pools]
    to_divide = cpus_to_divide(detection.effective, environ, force)
    changes = _set_variables([_spare_numba(change) for change in changes], to_divide)
    if any(change.name == SEARCH_PATH and change.action in ("set", "same") for change in changes):
        with contextlib.suppress(Exception):  # A broken library must not break the caller.
            install()
    _asked_for.add(threads)
    return Result(detection, (*changes, *resized, *notes), workers=workers, earlier=earlier)


def _set_variables(changes: list[Change], cpus: int) -> list[Change]:
    """Write the plan into the environment, and the CPUs there are to divide.

    Where OMP_NUM_THREADS in os.environ would harm scikit-learn, only the
    process's C environment gets it. Child processes and libraries loaded
    later read it there. numexpr reads os.environ, so it gets its own
    variable then. The changes are returned with a remark on that.
    """
    environ = environment()
    apply_plan(changes, environ, cpus)
    omp = "OMP_NUM_THREADS"
    past = omp in environ and _value(os.environ, omp) is None and _sklearn_would_pass_the_quota()
    if past:
        changes = [_give_numexpr(change, environ[omp]) for change in changes]
        apply_plan(changes, environ, cpus)
    for name in (*(var.name for var in VARIABLES), SEARCH_PATH, MARKER):
        value = environ.get(name)
        if value is None:
            os.environ.pop(name, None)
        elif name == omp and past:
            os.putenv(name, value)
            UNLISTED[name] = value
        elif os.environ.get(name) != value:
            os.environ[name] = value
        if _value(os.environ, name) is not None:
            # This is the value from now on, also if the program deletes it later.
            UNLISTED.pop(name, None)
    if sys.modules.get("tensorflow") is not None:
        _set_late.update(change.name for change in changes if change.action == "set")
    if not past:
        return changes
    detail = "for child processes and later imports. In os.environ it would let scikit-learn pass the quota"
    return [
        replace(change, detail=detail) if change.name == omp and change.action == "set" else change
        for change in changes
    ]


def _give_numexpr(change: Change, count: str) -> Change:
    """Set NUMEXPR_NUM_THREADS where it was left unset to follow OMP_NUM_THREADS."""
    if change.name != "NUMEXPR_NUM_THREADS" or change.action != "left" or change.after is not None:
        return change
    detail = "numexpr does not see an OMP_NUM_THREADS that is not in os.environ"
    return Change(change.name, "env", "set", None, count, detail)


_MAPPED_FILES = os.path.join(os.sep, "proc", "self", "maps")
_OPENMP_RUNTIME = re.compile(r"/lib(?:g|i)?omp5?[-.]")


def _sklearn_would_pass_the_quota() -> bool:
    """True when OMP_NUM_THREADS in os.environ would give scikit-learn more threads than it has now.

    scikit-learn uses OpenMP's thread count, but at most the CPUs the quota
    allows. Once os.environ has the variable, it uses OpenMP's count alone.
    An OpenMP runtime that is loaded already was started without the variable.
    Its count is one thread for each CPU of the machine, in every thread but
    the one that calls apply().
    """
    if sys.modules.get("sklearn") is not None:
        return True
    try:
        # scikit-learn may be imported later, and then use a runtime that
        # another library has loaded.
        if importlib.util.find_spec("sklearn") is None:
            return False
        with open(_MAPPED_FILES, encoding="utf-8", errors="replace") as handle:
            return any(_OPENMP_RUNTIME.search(line) for line in handle)
    except (ImportError, OSError, ValueError):
        return False


def _spare_numba(change: Change) -> Change:
    """Withdraw a value for NUMBA_NUM_THREADS that a loaded Numba does not have.

    Numba reads the variable again each time it compiles a function. Once its
    threads run it raises when the number is not the one they started with.
    """
    numba = sys.modules.get("numba")
    if numba is None or change.name != "NUMBA_NUM_THREADS" or change.action != "set":
        return change
    if str(getattr(getattr(numba, "config", None), "NUMBA_NUM_THREADS", None)) == change.after:
        return change
    if getattr(sys.modules.get(_NUMBA_PARALLEL), "_is_initialized", False):
        detail = "Numba's threads are running, and it refuses a new value at its next compile"
    else:
        detail = "Numba is already imported and keeps the count it has"
    return Change(change.name, "env", "left", change.before, change.before, detail)


# ---------------------------------------------------------------------------
# Pools of libraries that are already imported
# ---------------------------------------------------------------------------


def _same(counts: set[int]) -> set[int]:
    """One thread for each CPU the library counts, as most libraries start."""
    return set(counts)


@dataclass
class _Pool:
    """One resizable thread pool of a loaded library."""

    name: str
    governed_by: tuple[str, ...]
    read: Callable[[], int | None]
    resize: Callable[[int], Any]
    refusal: str = ""
    ceiling: int | None = None
    before: int | None = None
    unset_text: str = "?"
    scope: str = ""
    # The sizes the library picks by itself, from the CPU counts it may go by.
    # None for a pool that no call in a program can size.
    own_sizes: Callable[[set[int]], set[int]] | None = _same
    own: set[int] | None = None


def _text(value: int | None, unset: str = "?") -> str:
    return unset if value is None else str(value)


def _size(pool: _Pool) -> int | None:
    """The size the library gives, as a whole number.

    A stand-in for a library, such as the mock a documentation build puts in
    its place, may answer with anything. Raises when that is no number.
    """
    value = pool.read()
    return None if value is None else int(value)


def _users_choice(names: Iterable[str], env_changes: dict[str, Change]) -> tuple[str, int | None] | None:
    """The variable through which the user fixed a pool's size, and the count in it.

    Variables are given in the order the library reads them. The first one
    that holds a count decides, and it counts when the user set it or asked
    for it to be skipped. The count is then None. The library passes over a
    value such as "abc" or "0", so such a value fixed nothing. A name
    rightthreads never sets, such as GOTO_NUM_THREADS, is the user's whenever
    it holds a count.
    """
    for name in names:
        change = env_changes.get(name)
        if change is not None and change.action == "skipped":
            return name, None
        if change is None or change.action == "kept":
            value = _value(os.environ, name)
            if holds_count(value):
                return name, _number(value)
        elif change.after is not None:
            return None
    return None


def _resize(pool: _Pool, count: int, env_changes: dict[str, Change], force: bool) -> Change:
    before = _text(pool.before, pool.unset_text)
    detail = pool.scope

    # With force, the plan replaces every variable but the skipped ones.
    choice = _users_choice(pool.governed_by, env_changes)
    if choice is not None:
        name, wanted = choice
        if wanted is None:
            return Change(pool.name, "runtime", "kept", before, before, f"{name} was skipped on request")
        if pool.before is None or pool.before <= wanted:
            return Change(pool.name, "runtime", "kept", before, before, f"{name} was set by you")
        # The library read its variables before the user set this one. It gets
        # the size it would have had, unless the program has sized it since.
        count = wanted
        detail = ", ".join(filter(None, (f"the count in {name}, which you set", detail)))
    target = count if pool.ceiling is None else min(count, pool.ceiling)
    if pool.before is not None and pool.before <= target and not force:
        return Change(pool.name, "runtime", "left", before, before, "already small enough")
    if not force and pool.before is not None and pool.own is not None and pool.before not in pool.own:
        return Change(pool.name, "runtime", "kept", before, before, SIZED_BY_PROGRAM)
    if pool.before == target:
        return Change(pool.name, "runtime", "left", before, before, "already this size")

    try:
        # An earlier pool may share threads with this one and have resized it.
        if _size(pool) != target:
            pool.resize(target)
        after = _size(pool)
    except RuntimeError as error:
        given = _sized_at_start(pool, target, force)
        if given:
            return Change(pool.name, "runtime", "left", before, before, f"it started with {given}")
        return Change(pool.name, "runtime", "failed", before, before, pool.refusal or str(error))
    except Exception as error:  # A broken library must not break the caller.
        return Change(pool.name, "runtime", "failed", before, before, f"{type(error).__name__}: {error}")
    if after is not None and after != target:
        detail = f"asked for {target}, the library reports {after}"
        return Change(pool.name, "runtime", "failed", before, str(after), detail)
    return Change(pool.name, "runtime", "set", before, str(target), detail)


def _sized_at_start(pool: _Pool, target: int, force: bool) -> str | None:
    """The variable that sized a pool which has started and cannot say its size.

    It counts when an earlier rightthreads call set it before the library was
    imported, as ``rightthreads run`` does.
    """
    if pool.before is not None:
        return None
    for name in pool.governed_by:
        number = _number(_value(os.environ, name))
        if number is None or name in _set_late or set_by_user(os.environ, name):
            continue
        if number == target or (1 <= number < target and not force):
            return f"{name}={number}"
    return None


def _note_own_sizes(pools: list[_Pool], detection: Detection) -> None:
    """Note the sizes each pool may have without a call from the program.

    A library sizes its pool when it loads, by one of the counts from
    ``_cpu_counts`` or by a variable it reads, which may have changed since.
    An earlier call of rightthreads may have sized it too.
    """
    if not any(pool.own_sizes is not None for pool in pools):
        return
    # Where the sizes cannot be worked out, a pool is resized as it would
    # be without this rule. A broken library must not break the caller.
    try:
        counts = _cpu_counts(detection)
        earlier = {_number(value) for value in parse_marker(os.environ.get(MARKER)).values()} | _asked_for
    except Exception:
        return
    for pool in pools:
        if pool.own_sizes is None:
            continue
        held = {number for name in pool.governed_by for number in _held.get(name, ())}
        try:
            sizes = pool.own_sizes(counts) | earlier | held
        except Exception:
            continue
        pool.own = {size for size in sizes if isinstance(size, int) and size >= 1}


def _cpu_counts(detection: Detection) -> set[int]:
    """The CPU counts a library may size its pool by when it loads.

    One thread for each CPU of the machine, online or configured, of the
    affinity mask or of the cpuset, or for each physical core, as MKL starts
    on a machine with two hardware threads per core. On Apple silicon PyTorch
    starts one for each fast core. A library that reads the quota may round
    it either way, and CPython reports PYTHON_CPU_COUNT.
    """
    counts = {detection.machine, detection.affinity, detection.cpuset, detection.python_cpu_count}
    if detection.quota is not None:
        counts |= {math.floor(detection.quota), math.ceil(detection.quota)}
    counts |= _physical_cores() | _mac_cores()
    counts.add(_configured_cpus())
    return {count for count in counts if count is not None and count >= 1}


def _configured_cpus() -> int | None:
    """The CPUs the system was set up with, online or not. OpenBLAS starts by this count."""
    try:
        return int(os.sysconf("SC_NPROCESSORS_CONF"))
    except (AttributeError, ValueError, OSError):  # Windows has no sysconf.
        return None


_CPU_FOLDER = os.path.join(os.sep, "sys", "devices", "system", "cpu")


def _physical_cores(folder: str = _CPU_FOLDER) -> set[int]:
    """Physical cores in the machine, and among the CPUs this process may use.

    Read from the topology Linux keeps for each CPU. Empty where there is
    none, as on macOS and Windows.
    """
    try:
        names = os.listdir(folder)
    except OSError:
        return set()
    core_of: dict[int, str] = {}
    for name in names:
        if not (name.startswith("cpu") and name[3:].isdecimal()):
            continue
        for leaf in ("core_cpus_list", "thread_siblings_list"):
            try:
                with open(os.path.join(folder, name, "topology", leaf), encoding="ascii") as handle:
                    core_of[int(name[3:])] = handle.read().strip()
                break
            except (OSError, ValueError):
                continue
    if not core_of:
        return set()
    counts = {len(set(core_of.values()))}
    getter = getattr(os, "sched_getaffinity", None)
    try:
        usable = getter(0) if getter is not None else set()
    except OSError:
        usable = set()
    cores = {core_of[cpu] for cpu in usable if cpu in core_of}
    if cores:
        counts.add(len(cores))
    return counts


def _mac_cores() -> set[int]:
    """Physical cores of a Mac, and the fast ones among them. Empty on other systems."""
    counts: set[int] = set()
    if sys.platform == "darwin":
        for name in (b"hw.physicalcpu", b"hw.perflevel0.physicalcpu"):
            value, length = ctypes.c_int(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
            # The second name is there on Apple silicon only.
            missing = ctypes.CDLL(None).sysctlbyname(
                name, ctypes.byref(value), ctypes.byref(length), None, ctypes.c_size_t(0)
            )
            if not missing:
                counts.add(value.value)
    return counts


def _find_pools() -> tuple[list[_Pool], list[Change]]:
    """Find the pools of every library already imported, and read their sizes."""
    pools: list[_Pool] = []
    notes: list[Change] = []
    # The libraries with a setter of their own go first, so the result shows
    # "torch intra-op 8 -> 2" and not only the OpenMP pool beneath it.
    for finder in (_torch, _numexpr, _numba, _pyarrow, _tensorflow, _polars, _threadpoolctl):
        try:
            found_pools, found_notes = finder()
        except Exception as error:  # A broken library must not break the caller.
            name = finder.__name__.lstrip("_")
            detail = f"{type(error).__name__}: {error}"
            notes.append(Change(name, "runtime", "failed", None, None, detail))
            continue
        pools.extend(found_pools)
        notes.extend(found_notes)
    for pool in pools:
        try:
            pool.before = _size(pool)
        except Exception:
            pool.before = None
    return pools, notes


_Found = tuple[list[_Pool], list[Change]]


def _other_threads() -> bool:
    """True when another Python thread is alive, or is about to start."""
    return threading.active_count() > 1 or len(sys._current_frames()) > 1


def _torch() -> _Found:
    torch = sys.modules.get("torch")
    if torch is None:
        return [], []
    # PyTorch accepts one call that sizes this pool, and none once parallel
    # work has started.
    refusal = "PyTorch sizes this pool only once, and that has already happened. Call apply() earlier."
    intra = _Pool("torch intra-op", _TORCH_INTRA_OP, torch.get_num_threads, torch.set_num_threads)
    if _other_threads():
        intra.scope = "other threads that have used PyTorch already keep their count"
    inter = _Pool("torch inter-op", (), torch.get_num_interop_threads, torch.set_num_interop_threads, refusal)
    return [intra, inter], []


def _numexpr() -> _Found:
    numexpr = sys.modules.get("numexpr")
    if numexpr is None:
        return [], []
    governed_by = ("NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS")
    # numexpr refuses a count above its maximum and prints an error.
    maximum = getattr(numexpr, "MAX_THREADS", None)
    ceiling = maximum if isinstance(maximum, int) else None
    # By itself numexpr starts one thread per CPU, but at most 16 (8 in
    # older releases) and at most its maximum. With NUMEXPR_MAX_THREADS set
    # and no count, it starts its maximum, which that variable gives.
    limits = (16, 8) if ceiling is None else (16, 8, ceiling)

    def own_sizes(counts: set[int]) -> set[int]:
        own = counts | {min(count, limit) for count in counts for limit in limits}
        return own if ceiling is None else own | {ceiling}

    # Older releases only say the size when it is set.
    state = {"size": getattr(numexpr, "nthreads", None)}

    def read() -> int | None:
        return state["size"]

    def resize(count: int) -> None:
        # numexpr ends its threads to change their number, and does not wait
        # for an expression that another thread computes. Both then hang, or
        # the process crashes. No call says whether one is being computed.
        if _other_threads():
            raise RuntimeError(
                "numexpr can hang when it is resized while other threads run. "
                "Call apply() before importing numexpr."
            )
        numexpr.set_num_threads(count)
        state["size"] = count

    getter = getattr(getattr(numexpr, "utils", None), "get_num_threads", None)
    return [_Pool("numexpr", governed_by, getter or read, resize, ceiling=ceiling, own_sizes=own_sizes)], []


_NUMBA_PARALLEL = "numba.np.ufunc.parallel"


def _numba() -> _Found:
    numba = sys.modules.get("numba")
    if numba is None:
        return [], []
    governed_by = ("NUMBA_NUM_THREADS",)
    size = int(numba.config.NUMBA_NUM_THREADS)
    parallel = sys.modules.get(_NUMBA_PARALLEL)
    if getattr(parallel, "_is_initialized", False):
        # Numba masks threads out of a pool whose size is fixed once it runs,
        # so the count can go down to 1 and up to that size.
        pool = _Pool("numba", governed_by, numba.get_num_threads, numba.set_num_threads, ceiling=size)
        pool.scope = CALLING_THREAD
        return [pool], []

    # Both of those functions would start the threads.
    def read() -> int:
        return int(getattr(parallel, "NUM_THREADS", size))

    def resize(count: int) -> None:
        _size_idle_numba(numba, parallel, count)

    return [_Pool("numba", governed_by, read, resize)], []


def _size_idle_numba(numba: Any, parallel: Any, count: int) -> None:
    """Size a Numba whose threads have not started, as its variable does before the import.

    Numba's own setter starts the threads first, and all of them. Where they
    run on GNU OpenMP that harms the program in two ways. Numba stops a worker
    process that is forked later, at its first parallel call. And the count of
    every other library on that OpenMP runtime goes up to Numba's. So the
    number is changed in the places where Numba keeps it: its settings, the
    size it starts with and the check in its setter.
    """
    try:
        config, extending = numba.config, numba.extending
        make_check, _, before = parallel.gen_snt_check, parallel.snt_check, parallel.NUM_THREADS
        known_environ = config._env_reloader.old_environ
    except AttributeError:
        raise RuntimeError(
            "This version of Numba cannot be resized before its threads start. "
            "Call apply() before importing numba."
        ) from None
    config.NUMBA_NUM_THREADS = count
    try:
        check = make_check()
        # Registered the way Numba registers its own, for calls from compiled code.
        extending.overload(check)(lambda n: check)
    except Exception:
        config.NUMBA_NUM_THREADS = before
        raise
    parallel.snt_check = check
    parallel.NUM_THREADS = count
    # At its next compile Numba looks for a changed variable, and where it
    # finds one it reads all of them again. That would undo a setting the
    # program made on numba.config, so Numba is told of this one here.
    known_environ["NUMBA_NUM_THREADS"] = str(count)


def _pyarrow() -> _Found:
    pyarrow = sys.modules.get("pyarrow")
    if pyarrow is None:
        return [], []
    # This is the pool PyArrow computes in. Its input and output threads wait
    # for files most of the time and have a pool of their own, left alone here.
    pool = _Pool("pyarrow", ("OMP_NUM_THREADS",), pyarrow.cpu_count, pyarrow.set_cpu_count)
    limit = _number(_value(os.environ, "OMP_THREAD_LIMIT"))
    if limit is not None:
        # PyArrow goes by OpenMP's variables and starts at most this many.
        pool.own_sizes = _capped(limit)
    return [pool], []


def _tensorflow() -> _Found:
    tf = sys.modules.get("tensorflow")
    if tf is None:
        return [], []
    refusal = "TensorFlow fixes this pool once it has run an operation. Call apply() earlier."
    pools = []
    for kind, variable in (("intra", "TF_NUM_INTRAOP_THREADS"), ("inter", "TF_NUM_INTEROP_THREADS")):
        setting = f"{kind}_op_parallelism_threads"
        read = _tensorflow_reader(setting, getattr(tf.config.threading, f"get_{setting}"))
        resize = getattr(tf.config.threading, f"set_{setting}")
        pools.append(_Pool(f"tensorflow {kind}-op", (variable,), read, resize, refusal, unset_text="auto"))
    return pools, []


def _tensorflow_reader(setting: str, getter: Callable[[], int]) -> Callable[[], int | None]:
    """A function that returns the thread count TensorFlow was given.

    None means that TensorFlow picks the count itself when it starts. Its own
    getter also makes it look for GPUs. A program may want to do that later,
    in a process it forks for one, so the count is taken from where
    TensorFlow keeps it for as long as that has not happened.
    """

    def read() -> int | None:
        try:
            context = sys.modules["tensorflow.python.eager.context"].context()
            if context._physical_devices is None:
                given = getattr(context, f"_{setting}")
                if given is None and context._config is not None:
                    given = getattr(context._config, setting)
                return given or None
        except (AttributeError, KeyError):  # Another release may keep it elsewhere.
            pass
        return getter() or None

    return read


def _polars() -> _Found:
    polars = sys.modules.get("polars")
    size = getattr(polars, "thread_pool_size", None) or getattr(polars, "threadpool_size", None)
    if size is None:  # Polars is not loaded.
        return [], []

    if not _polars_runs():
        # Asking for the size starts the threads, and a process that is
        # forked after that hangs at its first query.
        detail = "size not read, because asking starts its threads. Call apply() before importing polars"
        return [], [Change("polars", "runtime", "left", None, None, detail)]

    def refuse(count: int) -> None:
        raise RuntimeError("Polars cannot be resized. Call apply() before importing polars.")

    # Polars has no setter, so no program can have sized its pool.
    return [_Pool("polars", ("POLARS_MAX_THREADS",), size, refuse, own_sizes=None)], []


_TASKS = os.path.join(os.sep, "proc", "self", "task")


def _polars_runs() -> bool:
    """True when this process has the first thread of Polars' pool, by its name.

    False also where threads cannot be listed, as on macOS and Windows.
    """
    # Linux keeps 15 characters of a name.
    first = f"{os.environ.get('POLARS_THREAD_NAME', 'polars')}-0"[:15]
    try:
        tasks = os.listdir(_TASKS)
    except OSError:
        return False
    for task in tasks:
        with (
            contextlib.suppress(OSError),  # The thread has ended.
            open(os.path.join(_TASKS, task, "comm"), encoding="utf-8", errors="replace") as handle,
        ):
            if handle.read().rstrip("\n") == first:
                return True
    return False


def _threadpoolctl() -> _Found:
    """BLAS and OpenMP pools of every shared library already loaded."""
    try:
        import threadpoolctl
    except ImportError:
        loaded = [name for name in ("numpy", "scipy", "sklearn") if sys.modules.get(name) is not None]
        if not loaded:
            return [], []
        detail = (
            "threadpoolctl is not installed, so BLAS and OpenMP pools that are already loaded keep their size"
        )
        return [], [Change(" and ".join(loaded), "runtime", "failed", None, None, detail)]

    listed = [(lib, lib.info()) for lib in threadpoolctl.ThreadpoolController().lib_controllers]
    infos = [info for _, info in listed]
    torch_package = _torch_package()
    openmp_variables = _openmp_variables(infos, torch_package)
    # threadpoolctl 3.8 lets one thread at a time resize an OpenBLAS that has
    # its own threads. Hand that role back after each call, so the program
    # can still use threadpool_limits from any thread.
    openblas = getattr(threadpoolctl, "OpenBLASController", None)
    hand_back = getattr(openblas, "clear_controlling_thread", None)
    found: list[tuple[str, str, _Pool]] = []
    for lib, info in listed:
        api = info.get("internal_api") or info.get("user_api") or "pool"
        if api == "flexiblas":
            # It hands each call on to another BLAS, which has a row of its own.
            continue
        name, file = _listed_name(api, info, torch_package), _real_file(info)
        pool = _Pool(name, _GOVERNED_BY.get(api, ()), lib.get_num_threads, _resizer(lib, hand_back))
        # threadpoolctl sets an OpenMP runtime and MKL for the calling thread.
        # An OpenBLAS with threads of its own is set for the whole process.
        if _on_openmp(info):
            pool.governed_by = openmp_variables[file]
            pool.scope = CALLING_THREAD
        elif api == "mkl":
            pool.scope = CALLING_THREAD
        cap = _openblas_cap(lib) if api == "openblas" else None
        if cap is not None:
            pool.own_sizes = _capped(cap)
        found.append((name, file, pool))
    # threadpoolctl 3.8 lists the libraries in the order of a set, which
    # changes from one process to the next.
    pools = [pool for _, _, pool in sorted(found, key=lambda row: row[:2])]
    number = getattr(threadpoolctl, "__version__", None)
    who = f"threadpoolctl {number}" if number else "threadpoolctl"
    return pools, _numpy_note(who, [_real_file(info) for info in infos if info.get("user_api") == "blas"])


def _resizer(lib: Any, hand_back: Callable[[], Any] | None) -> Callable[[int], None]:
    def resize(count: int) -> None:
        lib.set_num_threads(count)
        if hand_back is not None:
            hand_back()

    return resize


def _real_file(info: dict[str, Any]) -> str:
    """The file of a library threadpoolctl lists, with links resolved. Empty when it gives none."""
    return os.path.realpath(info["filepath"]) if info.get("filepath") else ""


def _listed_name(api: str, info: dict[str, Any], torch_package: str | None) -> str:
    """Such as ``openblas 0.3.34 (libopenblas.so.0)``, with the path of a library in PyTorch's wheel."""
    name = f"{api} {info['version']}" if info.get("version") else api
    filename = os.path.basename(info.get("filepath") or "")
    if torch_package and _real_file(info).startswith(_package_folders(torch_package)):
        filename = os.path.relpath(_real_file(info), os.path.dirname(torch_package))
    return f"{name} ({filename})" if filename else name


def _on_openmp(info: dict[str, Any]) -> bool:
    """True for an OpenMP runtime and for an OpenBLAS that computes on one."""
    api = info.get("internal_api")
    return api == "openmp" or (api == "openblas" and info.get("threading_layer") == "openmp")


def _openmp_variables(infos: list[dict[str, Any]], torch_package: str | None) -> dict[str, tuple[str, ...]]:
    """The variables that decide the size of each pool on OpenMP, by its file.

    PyTorch sizes the OpenMP runtime it computes on, and an OpenBLAS built on
    OpenMP follows that runtime's size. Both are PyTorch's intra-op pool, so
    PyTorch's variables decide. That goes for the runtime in PyTorch's wheel.
    A PyTorch that has none there, as from conda, shares one that no other
    wheel brought along.
    """
    files = {_real_file(info) for info in infos if _on_openmp(info)}
    if torch_package is None:
        torchs = set()
    else:
        torchs = {file for file in files if file.startswith(_package_folders(torch_package))}
        if not torchs:
            torchs = {file for file in files if not os.path.dirname(file).endswith((".libs", ".dylibs"))}
    return {file: _TORCH_INTRA_OP if file in torchs else ("OMP_NUM_THREADS",) for file in files}


def _numpy_note(who: str, blas_files: list[str]) -> list[Change]:
    """A row on NumPy's BLAS, when NumPy is loaded and threadpoolctl does not list its BLAS."""
    name = _unlisted_numpy_blas(blas_files)
    if name is None:
        return []
    plain = _loaded_reference_blas() if name == "blas" else None
    if plain is not None:
        detail = f"its BLAS ({plain}) is the reference BLAS, which has no threads"
        return [Change("numpy", "runtime", "left", None, None, detail)]
    what = f"NumPy's BLAS ({name})" if name else "NumPy's BLAS"
    detail = f"{who} does not list {what}, so it keeps its size"
    return [Change("numpy", "runtime", "failed", None, None, detail)]


_REFERENCE_BLAS = re.compile(r"/(libblas\.so\.\d+\.\d[\d.]*)$")


def _loaded_reference_blas() -> str | None:
    """The file name of a loaded reference BLAS. None when there is none, or /proc does not tell.

    A NumPy built against the plain BLAS interface runs on any library that
    has it, and Debian gives each of them the name libblas.so.3. The
    reference BLAS alone has the LAPACK release in its name, as in
    libblas.so.3.12.1.
    """
    try:
        with open(_MAPPED_FILES, encoding="utf-8", errors="replace") as handle:
            found = (_REFERENCE_BLAS.search(line.rstrip()) for line in handle)
            return next((match.group(1) for match in found if match), None)
    except OSError:
        return None


def _package_folders(package: str | None) -> tuple[str, ...]:
    """Where a wheel keeps a package's libraries: inside it, or in a .libs folder beside it."""
    return (package + os.sep, package + ".libs" + os.sep) if package else ()


def _capped(cap: int) -> Callable[[set[int]], set[int]]:
    def own_sizes(counts: set[int]) -> set[int]:
        return counts | {min(count, cap) for count in counts}

    return own_sizes


_MAX_THREADS = re.compile(rb"MAX_THREADS=(\d+)")


def _openblas_cap(lib: Any) -> int | None:
    """The most threads an OpenBLAS starts by itself, from the build it reports.

    The OpenBLAS in NumPy's wheels is built for at most 64 threads, so on a
    larger machine 64 is its own size.
    """
    dynlib = getattr(lib, "dynlib", None)
    # threadpoolctl 3.5 and newer know the affixes of builds such as scipy-openblas64.
    own = f"{getattr(lib, '_symbol_prefix', '')}openblas_get_config{getattr(lib, '_symbol_suffix', '')}"
    for name in dict.fromkeys((own, "openblas_get_config", "scipy_openblas_get_config64_")):
        function = getattr(dynlib, name, None)
        if function is None:
            continue
        try:
            function.restype = ctypes.c_char_p
            text = function()
        except Exception:  # A broken library must not break the caller.
            return None
        found = _MAX_THREADS.search(text) if isinstance(text, bytes) else None
        return int(found.group(1)) if found else None
    return None


def _unlisted_numpy_blas(blas_files: list[str]) -> str | None:
    """Name NumPy's BLAS when NumPy is loaded and threadpoolctl does not list it.

    threadpoolctl before 3.5 does not find the OpenBLAS in NumPy 2 wheels.
    A wheel keeps its BLAS in a folder of its own, so a BLAS listed there is
    NumPy's. A NumPy without one, such as one on Apple's Accelerate or from
    conda, counts any listed BLAS but those of PyTorch and SciPy.
    """
    numpy = sys.modules.get("numpy")
    if numpy is None:
        return None
    try:
        blas = numpy.__config__.CONFIG["Build Dependencies"]["blas"]
    except Exception:
        blas = {}
    if not isinstance(blas, dict) or blas.get("found") is False:
        return None
    name = str(blas.get("name") or "")
    package = _package_dir(numpy)
    own = (package + os.sep + ".dylibs" + os.sep, package + ".libs" + os.sep) if package else ()
    if own and any(os.path.isdir(folder) for folder in own):
        listed = any(path.startswith(own) for path in blas_files)
    else:
        others = _package_folders(_torch_package())
        others += _package_folders(_package_dir(sys.modules.get("scipy")))
        listed = any(not path.startswith(others) for path in blas_files)
    return None if listed else name


def _package_dir(module: Any) -> str | None:
    location = getattr(module, "__file__", None)
    if not isinstance(location, str):
        return None
    return os.path.dirname(os.path.realpath(location))


def _torch_package() -> str | None:
    """The folder of a loaded PyTorch package, with links resolved."""
    return _package_dir(sys.modules.get("torch"))


# ---------------------------------------------------------------------------
# ONNX Runtime
# ---------------------------------------------------------------------------


_ORT_OPTIONS = (
    ("intra_op_num_threads", "ORT_INTRA_OP_NUM_THREADS"),
    ("inter_op_num_threads", "ORT_INTER_OP_NUM_THREADS"),
)


def ort_session_options(
    options: Any = None,
    *,
    cpus: float | None = None,
    sessions: int = 1,
    force: bool = False,
    rounding: str = "up",
) -> Any:
    """Return ONNX Runtime ``SessionOptions`` with thread counts that fit.

    ONNX Runtime sizes its pools per session, so there is no process-wide
    setter to call. Pass the result to ``onnxruntime.InferenceSession``.

    ``options`` is an existing ``SessionOptions`` to fill in. ``sessions`` is
    how many sessions run at the same time in this process. The CPUs are
    divided among them, with at least one thread each.

    A count you already chose is kept unless ``force`` is true. That covers
    a count set on ``options`` and a number you put in
    ``ORT_INTRA_OP_NUM_THREADS`` or ``ORT_INTER_OP_NUM_THREADS``, which is
    copied onto the options. A pool size that an earlier call of
    rightthreads left in the environment is a ceiling for each session.
    ``cpus`` and ``rounding`` mean what they do for ``apply``.

    The options are returned unchanged when no limit is found, ``cpus`` is
    not given, ``sessions`` is 1 and neither variable holds a number.
    """
    import onnxruntime

    sessions = whole_number(sessions, "sessions")
    if options is None:
        options = onnxruntime.SessionOptions()
    detection = detect(cpus, rounding=rounding)
    # A pool size an earlier call left in the environment is a ceiling.
    threads, earlier = pool_size(detection.effective, sessions, os.environ, force)
    acts = detection.limited or sessions > 1 or earlier is not None
    for attribute, variable in _ORT_OPTIONS:
        if force:
            if acts:
                setattr(options, attribute, threads)
            continue
        if getattr(options, attribute) != 0:
            continue
        held = _number(_value(os.environ, variable))
        if held is not None and held >= 1 and (set_by_user(os.environ, variable) or not acts):
            setattr(options, attribute, held)
        elif acts:
            setattr(options, attribute, threads)
    return options
