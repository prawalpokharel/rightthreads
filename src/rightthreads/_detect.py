"""Work out how many CPUs the current process may really use.

The count is the smallest of four limits: the CPUs the machine has, the
scheduler affinity mask, the cgroup cpuset and the cgroup CPU quota. A count
given by the caller, by ``RIGHTTHREADS_CPUS`` or by ``PYTHON_CPU_COUNT``
replaces all four.

Nothing here raises on a strange or unreadable file. A file that cannot be
used is skipped and named in ``Detection.notes``, and in ``Detection.warnings``
when the count may be wrong because of it.
"""

from __future__ import annotations

import contextlib
import math
import numbers
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ._env import set_by_user

__all__ = ["Detection", "cpu_count", "detect"]

ROUNDINGS = ("up", "down")

# No machine has this many CPUs. A larger count from the caller is a mistake.
MAX_CPUS = 1 << 20

# The kernel's default CFS period, used when a file gives a quota alone.
_DEFAULT_PERIOD_US = 100_000

# A quota is compared against whole CPUs. This keeps 2.0000000001 from
# rounding up to 3 when the number came from a float.
_EPSILON = 1e-9

# Marks an argument the caller left out, where None already has a meaning.
_UNSET: Any = object()

_LIMIT_NAMES = {
    "machine": "the machine",
    "affinity": "the scheduler affinity mask",
    "cpuset": "the cgroup cpuset",
    "quota": "the cgroup quota",
}


@dataclass(frozen=True)
class Detection:
    """What was found, and the CPU count that follows from it.

    ``effective`` is the number to size a thread pool with. ``decided_by``
    names the input that set it: ``"cpus"``, ``"RIGHTTHREADS_CPUS"``,
    ``"-X cpu_count"``, ``"PYTHON_CPU_COUNT"``, ``"quota"``, ``"cpuset"``,
    ``"affinity"`` or ``"machine"``.

    ``notes`` says what was ignored and what could not be read. ``warnings``
    are those of the notes that may make the count wrong. The one-line
    summary repeats them.
    """

    effective: int
    decided_by: str
    machine: int
    affinity: int | None = None
    cpuset: int | None = None
    cpuset_source: str | None = None
    quota: float | None = None
    quota_source: str | None = None
    quota_raw: str | None = None
    cgroup_version: str | None = None
    python_cpu_count: int | None = None
    python_cpu_count_source: str | None = None
    requested: float | None = None
    rounding: str = "up"
    notes: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def limited(self) -> bool:
        """True when the count is below what a library may find on its own.

        That is so when anything other than the machine size set the count.
        It is also so when the machine reports fewer CPUs than the scheduler
        affinity mask holds, as it does where lxcfs rewrites the CPU count.
        """
        return self.decided_by != "machine" or self._machine_is_hidden

    @property
    def _machine_is_hidden(self) -> bool:
        return self.affinity is not None and self.affinity > self.effective

    @property
    def cpuset_version(self) -> str | None:
        """``"v1"`` or ``"v2"``, told from the file the cpuset was read from.

        On a hybrid system the cpuset can be in the other hierarchy than the
        quota, so ``cgroup_version`` does not answer this.
        """
        name = (self.cpuset_source or "").rsplit("/", 1)[-1]
        return {"cpuset.cpus.effective": "v2", "cpuset.effective_cpus": "v1", "cpuset.cpus": "v1"}.get(name)

    @property
    def detected_limit(self) -> int:
        """The count from the machine, affinity, cpuset and quota alone."""
        return _tightest(self.machine, self.affinity, self.cpuset, self.quota, self.rounding)[0]

    @property
    def quota_covers_the_machine(self) -> bool:
        """True when there is a quota below the machine that rounds to all of it, as 7.5 of 8 CPUs does."""
        return self.decided_by == "machine" and self.quota is not None and self.quota < self.machine

    @property
    def reason(self) -> str:
        """A short phrase that says where ``effective`` came from."""
        rounded = self._rounded(self.requested)
        if self.decided_by == "cpus":
            return (
                f"the {format_cpus(self.requested)} you gave, {rounded}" if rounded else "the count you gave"
            )
        if self.decided_by in ("RIGHTTHREADS_CPUS", "PYTHON_CPU_COUNT", "-X cpu_count"):
            is_set = f"{self.decided_by} is set"
            return f"{is_set} to {format_cpus(self.requested)}, {rounded}" if rounded else is_set
        machine = f"on a machine with {self.machine}"
        rounded = self._rounded(self.quota)
        quota = f"cgroup {self.cgroup_version} quota of {format_cpus(self.quota)}"
        quota += f", {rounded}, {machine}" if rounded else f" {machine}"
        if self.decided_by == "quota":
            return quota
        if self.decided_by == "cpuset":
            version = f"{self.cpuset_version} " if self.cpuset_version else ""
            return f"cgroup {version}cpuset {machine}"
        if self.decided_by == "affinity":
            return f"scheduler affinity {machine}"
        if self._machine_is_hidden:
            return f"the machine reports {self.machine}, fewer than the {self.affinity} in the affinity mask"
        return quota if self.quota_covers_the_machine else "the whole machine, no lower limit found"

    def _rounded(self, count: float | None) -> str:
        """``"rounded up"`` or ``"rounded down"``, or nothing when ``count`` is a whole number.

        Told from the two numbers, because a count below 1 is raised to 1
        also with ``rounding="down"``.
        """
        if count is None or abs(self.effective - count) <= _EPSILON:
            return ""
        return "rounded up" if self.effective > count else "rounded down"

    def explain(self) -> str:
        """The count and its reason, such as ``2 CPUs (cgroup v2 quota ...)``."""
        cpus = "CPU" if self.effective == 1 else "CPUs"
        return f"{self.effective} {cpus} ({self.reason})"

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["notes"] = list(self.notes)
        data["warnings"] = list(self.warnings)
        data["limited"] = self.limited
        return data


def cpu_count(
    cpus: float | None = None,
    *,
    rounding: str = "up",
) -> int:
    """Return the number of CPUs this process may use, as a whole number.

    A fractional quota is rounded up by default, so 2.5 CPUs gives 3 and
    0.5 gives 1. ``rounding="down"`` gives 2 and 1. The result is never
    below 1.
    """
    return detect(cpus, rounding=rounding).effective


def detect(
    cpus: float | None = None,
    *,
    rounding: str = "up",
    root: str | os.PathLike[str] = "/",
    environ: Mapping[str, str] | None = None,
    machine: int | None = None,
    affinity: int | None = _UNSET,
    xoptions: Mapping[str, Any] | None = None,
) -> Detection:
    """Read every CPU limit that applies to this process.

    ``cpus`` skips detection and uses the given count, rounded the same way
    as a quota. The remaining arguments exist for tests: ``root`` points at
    a directory that holds ``proc/self/cgroup``, ``proc/self/mountinfo`` and
    the cgroup mounts, and ``environ``, ``machine``, ``affinity`` and
    ``xoptions`` replace what would be read from the running system.
    """
    if rounding not in ROUNDINGS:
        raise ValueError(f"rounding must be one of {ROUNDINGS}, got {rounding!r}")
    requested: float | None = None
    if cpus is not None:
        requested = _as_count(cpus)
        if requested is None:
            shown = repr(cpus) if len(repr(cpus)) <= 40 else repr(cpus)[:37] + "..."
            raise ValueError(f"cpus must be a number above 0 and at most {MAX_CPUS}, got {shown}")

    env = os.environ if environ is None else environ
    xopts = getattr(sys, "_xoptions", {}) if xoptions is None else xoptions
    quota_notes: list[str] = []
    cpuset_notes: list[str] = []
    python_notes: list[str] = []
    own_notes: list[str] = []

    machine_count = _machine_cpus(Path(root)) if machine is None else machine
    affinity_count = _affinity_cpus() if affinity is _UNSET else affinity
    try:
        cgroup = _read_cgroup(Path(root), quota_notes, cpuset_notes)
    except Exception as error:  # Detection must not stop the program it runs in.
        quota_notes.append(f"The cgroup files could not be read ({type(error).__name__}: {error}).")
        cgroup = _Cgroup()

    python_count, python_source = _python_cpu_count(env, xopts, python_notes)
    requested_source = "cpus"
    if requested is None:
        requested = _positive_number(env.get("RIGHTTHREADS_CPUS"), "RIGHTTHREADS_CPUS", own_notes)
        requested_source = "RIGHTTHREADS_CPUS"

    limit, limit_source = _tightest(machine_count, affinity_count, cgroup.cpuset, cgroup.quota, rounding)

    if requested is not None:
        effective, decided_by = _round(requested, rounding), requested_source
    elif python_count is not None:
        effective, decided_by = python_count, python_source or "PYTHON_CPU_COUNT"
        if python_count > limit:
            # It is copied into every pool, so a value meant for Python alone
            # can start more threads than there are CPUs.
            found = f"{format_cpus(limit)} of {_LIMIT_NAMES[limit_source]}"
            python_notes.append(
                f"{decided_by}={python_count} is above the {found}, and is used because you set it."
            )
    else:
        effective, decided_by = limit, limit_source

    # A note is a warning when the count rests on what it is about. A quota
    # that could not be read does not matter to a count that was given. A
    # cpuset does not either, because the affinity mask holds it too.
    warnings = list(own_notes)
    if requested is None:
        warnings += python_notes
        if python_count is None:
            warnings += quota_notes

    return Detection(
        effective=effective,
        decided_by=decided_by,
        machine=machine_count,
        affinity=affinity_count,
        cpuset=cgroup.cpuset,
        cpuset_source=cgroup.cpuset_source,
        quota=cgroup.quota,
        quota_source=cgroup.quota_source,
        quota_raw=cgroup.quota_raw,
        cgroup_version=cgroup.version,
        python_cpu_count=python_count,
        python_cpu_count_source=python_source,
        requested=requested,
        rounding=rounding,
        notes=(*quota_notes, *cpuset_notes, *python_notes, *own_notes),
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# Rounding and the tightest limit
# ---------------------------------------------------------------------------


def _round(value: float, rounding: str) -> int:
    if rounding == "down":
        return max(1, math.floor(value + _EPSILON))
    return max(1, math.ceil(value - _EPSILON))


def _tightest(
    machine: int,
    affinity: int | None,
    cpuset: int | None,
    quota: float | None,
    rounding: str,
) -> tuple[int, str]:
    """Return the smallest limit and its name. Ties go to the machine."""
    best, name = max(1, machine), "machine"
    candidates = (
        ("quota", None if quota is None else _round(quota, rounding)),
        ("cpuset", cpuset),
        ("affinity", affinity),
    )
    for candidate_name, value in candidates:
        if value is not None and 1 <= value < best:
            best, name = value, candidate_name
    return best, name


def format_cpus(count: float | None) -> str:
    """A CPU count as text, such as ``"2 CPUs"``, ``"1 CPU"`` or ``"0.5 CPUs"``.

    Two decimals are used unless they would misstate the number, as "1" does
    for 0.999 and "0" for 0.004.
    """
    if count is None:
        return "none"
    text = ""
    for digits in (2, 3, 4, 6):
        text = f"{count:.{digits}f}".rstrip("0").rstrip(".")
        if abs(float(text) - count) <= abs(count) * 1e-3:
            break
    return f"{text} CPU" if text == "1" else f"{text} CPUs"


def _as_count(value: object) -> float | None:
    """A CPU count from the caller as a float, or None when it cannot be one."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    try:
        number = float(value)
    except (ArithmeticError, ValueError, TypeError):
        return None
    return number if math.isfinite(number) and 0 < number <= MAX_CPUS else None


# ---------------------------------------------------------------------------
# The machine, the affinity mask and the Python overrides
# ---------------------------------------------------------------------------


def _machine_cpus(root: Path) -> int:
    """CPUs online in the machine.

    The kernel's own list goes first. The C library may count the affinity
    mask for ``sysconf``, as musl and glibc 2.34 do. ``os.cpu_count()`` returns
    ``PYTHON_CPU_COUNT`` when that is set on Python 3.13 or newer, so it goes
    last.
    """
    with contextlib.suppress(ValueError, ArithmeticError):
        listed = _count_cpu_list(_read_text(root / "sys/devices/system/cpu/online") or "")
        if listed:
            return listed
    try:
        online = os.sysconf("SC_NPROCESSORS_ONLN")
    except (AttributeError, ValueError, OSError):
        online = -1
    return online if online > 0 else os.cpu_count() or 1


def _affinity_cpus() -> int | None:
    getter = getattr(os, "sched_getaffinity", None)
    if getter is None:
        return None
    try:
        return len(getter(0)) or None
    except OSError:
        return None


def _positive_number(text: str | None, name: str, notes: list[str]) -> float | None:
    if text is None or not text.strip():
        return None
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and 0 < value <= MAX_CPUS):
        notes.append(f"{name}={text[:40]!r} is not a number above 0 and at most {MAX_CPUS}, and was ignored.")
        return None
    return value


def _python_cpu_count(
    env: Mapping[str, str], xoptions: Mapping[str, Any], notes: list[str]
) -> tuple[int | None, str | None]:
    """Read ``-X cpu_count`` and ``PYTHON_CPU_COUNT`` the way CPython does.

    The command-line option wins over the environment variable, and the
    word ``default`` in either means no override.
    """
    from_env = env.get("PYTHON_CPU_COUNT")
    if from_env is not None and not set_by_user(env, "PYTHON_CPU_COUNT"):
        # An outer `rightthreads run` put it there. Detect again from scratch.
        from_env = None
    sources = (("-X cpu_count", xoptions.get("cpu_count")), ("PYTHON_CPU_COUNT", from_env))
    for name, raw in sources:
        # Python keeps True for an option that was given without a value.
        text = "" if raw is None or raw is True else str(raw).strip()
        if not text:
            continue
        if text == "default":
            return None, None
        try:
            value = int(text)
        except ValueError:
            value = 0
        if 1 <= value <= MAX_CPUS:
            return value, name
        notes.append(f"{name}={text[:40]!r} is not a whole number from 1 to {MAX_CPUS} and was ignored.")
    return None, None


# ---------------------------------------------------------------------------
# cgroups
# ---------------------------------------------------------------------------


@dataclass
class _Cgroup:
    version: str | None = None
    quota: float | None = None
    quota_source: str | None = None
    quota_raw: str | None = None
    cpuset: int | None = None
    cpuset_source: str | None = None


@dataclass(frozen=True)
class _Mount:
    root: str
    mount_point: str
    fstype: str
    options: frozenset[str]


def _shown(text: str) -> str:
    """File content for a note, cut short when it is long."""
    shown = repr(text)
    return shown if len(shown) <= 60 else shown[:57] + "..."


def _read_text(path: Path, notes: list[str] | None = None) -> str | None:
    """The text of a file, or None. A file that is there but cannot be read is named in ``notes``."""
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except (FileNotFoundError, NotADirectoryError):
        return None
    except (OSError, ValueError) as error:
        if notes is not None:
            why = getattr(error, "strerror", None) or type(error).__name__
            notes.append(f"{path} could not be read ({why}).")
        return None


def _unescape(field: str) -> str:
    """Undo the octal escapes the kernel uses in mountinfo paths."""
    if "\\" not in field:
        return field
    out, i = [], 0
    while i < len(field):
        chunk = field[i + 1 : i + 4]
        if field[i] == "\\" and len(chunk) == 3 and all(c in "01234567" for c in chunk):
            out.append(chr(int(chunk, 8)))
            i += 4
        else:
            out.append(field[i])
            i += 1
    return "".join(out)


def _parse_mountinfo(text: str) -> list[_Mount]:
    """The cgroup mounts whose files can be reached."""
    rows = []
    for line in text.splitlines():
        left, sep, right = line.partition(" - ")
        fields, tail = left.split(), right.split()
        if sep and len(fields) >= 5 and tail:
            rows.append((fields, tail))
    # A line gives the mount's ID, its parent's ID and the mount point. The
    # parent of the root mount is not listed, or is that mount itself.
    listed = {fields[0] for fields, _ in rows}
    made_on = {
        (fields[1] if fields[1] in listed and fields[1] != fields[0] else "", fields[4]): fields[0]
        for fields, _ in rows
    }
    mounts = []
    for fields, tail in rows:
        fstype = tail[0]
        if fstype not in ("cgroup", "cgroup2") or _mount_at(fields[4], made_on) != fields[0]:
            continue
        options = frozenset(tail[2].split(",")) if len(tail) > 2 else frozenset()
        mounts.append(_Mount(_unescape(fields[3]), _unescape(fields[4]), fstype, options))
    return mounts


def _mount_at(path: str, made_on: Mapping[tuple[str, str], str]) -> str:
    """The ID of the mount that a path leads to.

    A later mount on the same folder, or on one above it such as /sys, hides
    a mount that mountinfo goes on listing. So the path is followed the way
    the kernel does it: from the root, and on every folder along the way into
    the mount made there. ``made_on`` gives that mount for the current one
    and the folder.
    """
    folders = ["/", *(path[:end] for end in range(1, len(path)) if path[end] == "/"), path]
    mount, passed = "", set()
    for folder in dict.fromkeys(folders):
        # A table that changed while it was read may lead in a circle.
        while (mount, folder) in made_on and (mount, folder) not in passed:
            passed.add((mount, folder))
            mount = made_on[mount, folder]
    return mount


def _parse_proc_cgroup(text: str) -> tuple[str | None, dict[str, str]]:
    """Return the cgroup v2 path and a map of v1 controller to path."""
    unified: str | None = None
    v1: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, path = parts
        path = path.removesuffix(" (deleted)") or "/"
        if hierarchy == "0":  # The kernel's number for cgroup v2.
            unified = path
        else:
            v1.update(dict.fromkeys(controllers.split(","), path))
    return unified, v1


def _under(root: Path, absolute: str) -> Path:
    """Place an absolute path from the system inside ``root``."""
    return root / absolute.lstrip("/")


def _is_dir(path: Path) -> bool:
    """``Path.is_dir`` that also answers False where the path may not be searched."""
    try:
        return path.is_dir()
    except (OSError, ValueError):
        return False


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except (OSError, ValueError):
        return False


def _levels(mount: _Mount, cgroup_path: str) -> list[str] | None:
    """The directory names from the mount's root down to the process's cgroup.

    None when the mount does not show that cgroup. The kernel gives both
    paths relative to the root of the cgroup namespace and writes ``..`` for
    a level above it, whose name it does not tell. A path that needs such a
    level cannot be followed.
    """
    mount_root = mount.root.rstrip("/")
    if cgroup_path != mount_root and not cgroup_path.startswith(mount_root + "/"):
        return None
    parts = [part for part in cgroup_path[len(mount_root) :].split("/") if part and part != "."]
    return None if ".." in parts else parts


def _levels_above(mount: _Mount, cgroup_path: str) -> int:
    """How many levels above the cgroup namespace the mount starts, or 0.

    Such a mount shows an ancestor of the process's cgroup. A limit there
    binds the process too, but the levels in between cannot be found.
    """
    parts = [part for part in mount.root.split("/") if part]
    if parts and all(part == ".." for part in parts) and ".." not in cgroup_path.split("/"):
        return len(parts)
    return 0


def _cgroup_dirs(
    root: Path, mounts: Sequence[_Mount], cgroup_path: str, what: str, notes: list[str]
) -> list[Path]:
    """Directories to read, from the process's own cgroup upwards.

    Of the mounts that show the cgroup, the one that shows the most levels
    above it is used. A mount that starts above the cgroup namespace adds
    the one level it shows. A mount of another part of the tree is ignored,
    because a limit found there does not apply to this process. A note says
    so when none of them shows the process's own cgroup.
    """
    best: tuple[tuple[bool, int], str, list[str]] | None = None
    for mount in mounts:
        levels = _levels(mount, cgroup_path)
        top = _under(root, mount.mount_point)
        if levels is None or not _is_dir(top):
            continue
        # A mount where the cgroup's own directory is present goes first,
        # then the one whose root is highest in the tree.
        rank = (not _is_dir(top.joinpath(*levels)), len(mount.root.rstrip("/")))
        if best is None or rank < best[0]:
            best = (rank, mount.mount_point, levels)

    dirs: list[Path] = []
    if best is not None:
        _, mount_point, levels = best
        top = _under(root, mount_point)
        dirs = [top.joinpath(*levels[:depth]) for depth in range(len(levels), -1, -1)]
        # The kernel puts this file into the folder of every cgroup.
        if not _is_file(dirs[0] / "cgroup.procs"):
            notes.append(
                f"This process's cgroup ({cgroup_path}) was not found under the {what} mount at "
                f"{mount_point}, so a limit set on it was not read."
            )

    # Mounts that start above the namespace, nearest level first.
    tops: list[Path] = []
    first = ""
    for count, mount_point in sorted((_levels_above(m, cgroup_path), m.mount_point) for m in mounts):
        top = _under(root, mount_point)
        if count and _is_dir(top):
            tops.append(top)
            first = first or mount_point
    if best is None and tops:
        notes.append(
            f"The {what} mount at {first} starts above this process's cgroup, and the levels between "
            "them cannot be seen. Only the level the mount shows was read."
        )
    elif best is None:
        notes.append(
            f"No {what} mount shows this process's cgroup ({cgroup_path}), so no limit was read there."
        )
    return dirs + tops


def _cpus_of(quota: int, period: int) -> float | None:
    """A quota as a number of CPUs. None for no quota, which the kernel writes as 0 or below."""
    if quota <= 0:
        return None
    # ZeroDivisionError for a period of 0, and OverflowError when the quota is absurdly long.
    cpus = quota / period
    if cpus <= 0:
        raise ValueError("period is negative or absurdly long")
    return cpus


def _quota_v2(text: str) -> float | None:
    """Parse ``cpu.max``: ``"max 100000"`` or ``"200000 100000"``."""
    fields = text.split()
    if not fields:
        raise ValueError("empty")
    if fields[0] == "max":
        return None
    return _cpus_of(int(fields[0]), int(fields[1]) if len(fields) > 1 else _DEFAULT_PERIOD_US)


def _quota_v1(quota_text: str, period_text: str | None) -> float | None:
    """Parse ``cpu.cfs_quota_us`` and ``cpu.cfs_period_us``. -1 means no quota."""
    return _cpus_of(int(quota_text), int(period_text) if period_text else _DEFAULT_PERIOD_US)


def _count_cpu_list(text: str) -> int | None:
    """Count the CPUs in a list such as ``"0-3,8,10-11"``."""
    ranges: list[tuple[int, int]] = []
    for part in filter(str.strip, text.replace("\n", ",").split(",")):
        first, dash, last = part.partition("-")
        low = int(first)
        high = int(last) if dash else low
        if high < low:
            raise ValueError("range runs backwards")
        ranges.append((low, high))
    # Counted by arithmetic, so a huge range costs nothing. Ranges in a file
    # written by hand may overlap, and each CPU is counted once.
    total, reach = 0, -1
    for low, high in sorted(ranges):
        low = max(low, reach + 1)
        if high >= low:
            total += high - low + 1
            reach = high
    return total or None


def _walk_quota(dirs: list[Path], version: str, result: _Cgroup, notes: list[str]) -> None:
    """Keep the tightest quota found on any level of the chain."""
    for directory in dirs:
        if version == "v2":
            source = directory / "cpu.max"
            raw = _read_text(source, notes)
            if raw is None:
                continue
            try:
                quota = _quota_v2(raw)
            except (ValueError, ArithmeticError):
                notes.append(f"{source} holds {_shown(raw)}, which could not be read as a quota.")
                continue
        else:
            source = directory / "cpu.cfs_quota_us"
            quota_text = _read_text(source, notes)
            if quota_text is None:
                continue
            period_text = _read_text(directory / "cpu.cfs_period_us", notes)
            raw = f"{quota_text} {period_text}" if period_text else quota_text
            try:
                quota = _quota_v1(quota_text, period_text)
            except (ValueError, ArithmeticError):
                notes.append(f"{source} holds {_shown(raw)}, which could not be read as a quota.")
                continue
        if quota is not None and (result.quota is None or quota < result.quota):
            result.quota = quota
            result.quota_source = str(source)
            result.quota_raw = raw
            result.version = version


def _walk_cpuset(dirs: list[Path], names: tuple[str, ...], result: _Cgroup, notes: list[str]) -> None:
    """Read the cpuset from the nearest level that has one.

    The effective files already account for every level above them, so the
    first one found is the answer.
    """
    for directory in dirs:
        for name in names:
            source = directory / name
            raw = _read_text(source, notes)
            if not raw:
                continue
            try:
                count = _count_cpu_list(raw)
            except (ValueError, ArithmeticError):
                notes.append(f"{source} holds {_shown(raw)}, which could not be read as a CPU list.")
                continue
            if count is not None and (result.cpuset is None or count < result.cpuset):
                result.cpuset = count
                result.cpuset_source = str(source)
            return


def _read_cgroup(root: Path, notes: list[str], cpuset_notes: list[str]) -> _Cgroup:
    """The quota and the cpuset. ``notes`` gets what may hide a quota."""
    result = _Cgroup()
    process = root / "proc" / "self"
    proc_cgroup = _read_text(process / "cgroup", notes)
    mountinfo = _read_text(process / "mountinfo")
    if proc_cgroup is None:
        # A kernel without cgroups has no such file, and then there is no limit.
        if sys.platform.startswith("linux") and not _is_dir(process):
            notes.append("/proc is not mounted, so a CPU quota could not be looked for.")
        return result

    unified_path, v1_paths = _parse_proc_cgroup(proc_cgroup)
    mounts = _parse_mountinfo(mountinfo) if mountinfo else []
    if not mounts:
        mounts = _guess_mounts(root)
        if mounts and mountinfo is None:
            notes.append("/proc/self/mountinfo could not be read. The usual cgroup mount points were tried.")

    v2_mounts = [m for m in mounts if m.fstype == "cgroup2"]
    v1_mounts = [m for m in mounts if m.fstype == "cgroup"]

    found_v1 = found_v2 = False

    # A hybrid system has both. The v1 hierarchy is the one that holds the
    # CPU controller there, so no quota is missed where the v2 one cannot be
    # read. The tighter of the two readings is kept.
    if unified_path is not None and (v2_mounts or "cpu" not in v1_paths):
        v2_notes = cpuset_notes if "cpu" in v1_paths else notes
        dirs = _cgroup_dirs(root, v2_mounts, unified_path, "cgroup v2", v2_notes)
        if dirs:
            found_v2 = True
            _walk_quota(dirs, "v2", result, v2_notes)
            _walk_cpuset(dirs, ("cpuset.cpus.effective",), result, cpuset_notes)

    if "cpu" in v1_paths:
        candidates = [m for m in v1_mounts if "cpu" in m.options]
        dirs = _cgroup_dirs(root, candidates, v1_paths["cpu"], "cgroup v1 cpu", notes)
        if dirs:
            found_v1 = True
            _walk_quota(dirs, "v1", result, notes)

    candidates = [m for m in v1_mounts if "cpuset" in m.options]
    if "cpuset" in v1_paths and candidates:
        dirs = _cgroup_dirs(root, candidates, v1_paths["cpuset"], "cgroup v1 cpuset", cpuset_notes)
        if dirs:
            found_v1 = True
            _walk_cpuset(dirs, ("cpuset.effective_cpus", "cpuset.cpus"), result, cpuset_notes)

    if result.version is None:
        result.version = "v1" if found_v1 else "v2" if found_v2 else None
    return result


def _guess_mounts(root: Path) -> list[_Mount]:
    """Fall back to the conventional mount points when mountinfo is missing."""
    base = "/sys/fs/cgroup"
    mounts: list[_Mount] = []
    if _is_file(_under(root, base) / "cgroup.controllers"):
        mounts.append(_Mount("/", base, "cgroup2", frozenset()))
    for name, options in (("cpu,cpuacct", ("cpu", "cpuacct")), ("cpu", ("cpu",)), ("cpuset", ("cpuset",))):
        if _is_dir(_under(root, f"{base}/{name}")):
            mounts.append(_Mount("/", f"{base}/{name}", "cgroup", frozenset(options)))
    return mounts
