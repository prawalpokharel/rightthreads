"""Turn a detection, a plan and library readings into text or JSON."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ._detect import Detection, detect, format_cpus
from ._env import (
    CALLING_THREAD,
    SEARCH_PATH,
    SIZED_BY_PROGRAM,
    Change,
    apply_plan,
    cpus_to_divide,
    environment,
    plan_env,
    pool_size,
    shown,
    skip_names,
    threads_per_worker,
    whole_number,
)
from ._version import __version__

if TYPE_CHECKING:
    from ._probe import Reading

__all__ = ["LibraryRow", "Report", "report"]


def read_libraries(
    environments: Mapping[str, Mapping[str, str]], *, timeout: float
) -> dict[str, dict[str, Reading]]:
    """Ask the installed libraries for their thread counts.

    The module that starts the fresh processes is imported here, so that a
    plain ``import rightthreads`` does not pay for it.
    """
    from ._probe import read_libraries as read

    return read(environments, timeout=timeout)


def _table(rows: Sequence[tuple[str, ...]], indent: str = "  ") -> str:
    """Left-aligned columns with no trailing spaces."""
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    padded = [row + ("",) * (width - len(row)) for row in rows]
    widths = [max(len(row[i]) for row in padded) for i in range(width)]
    lines = []
    for row in padded:
        cells = [cell.ljust(widths[i]) for i, cell in enumerate(row)]
        lines.append((indent + "  ".join(cells)).rstrip())
    return "\n".join(lines)


def format_sharing(cpus: int, workers: int, earlier: int | None = None) -> str:
    """One line on how the CPUs are divided among worker processes."""
    threads = earlier if earlier is not None else threads_per_worker(cpus, workers)
    noun = "thread" if threads == 1 else "threads"
    return f"Shared by {workers} worker processes: {threads} {noun} for each pool"


def format_detection(detection: Detection, workers: int = 1, earlier: int | None = None) -> str:
    """The inputs that were read, then the count that follows from them.

    ``earlier`` is the pool size an earlier call of rightthreads left in the
    environment, given when it is what sets the size now.
    """
    d = detection
    rows: list[tuple[str, ...]] = [("machine", format_cpus(d.machine))]
    if d.affinity is None:
        rows.append(("scheduler affinity", "not available on this platform"))
    else:
        rows.append(("scheduler affinity", format_cpus(d.affinity)))

    if d.cgroup_version is None:
        rows.append(("cgroup", "none found"))
    else:
        if d.cpuset is None:
            rows.append((f"cgroup {d.cgroup_version} cpuset", "none"))
        else:
            # On a hybrid system the cpuset can be in the other hierarchy.
            version = d.cpuset_version or d.cgroup_version
            rows.append((f"cgroup {version} cpuset", format_cpus(d.cpuset), str(d.cpuset_source)))
        if d.quota is None:
            rows.append((f"cgroup {d.cgroup_version} quota", "none"))
        else:
            source = f'{d.quota_source} holds "{d.quota_raw}"'
            rows.append((f"cgroup {d.cgroup_version} quota", format_cpus(d.quota), source))

    if d.python_cpu_count is not None:
        rows.append((d.python_cpu_count_source or "PYTHON_CPU_COUNT", str(d.python_cpu_count)))
    if d.requested is not None:
        name = "RIGHTTHREADS_CPUS" if d.decided_by == "RIGHTTHREADS_CPUS" else "--cpus / cpus="
        rows.append((name, format_cpus(d.requested)))

    text = "Detected\n" + _table(rows)
    text += f"\n\nUsable: {d.explain()}"
    if earlier is not None:
        noun = "thread" if earlier == 1 else "threads"
        text += (
            f"\nPools held to {earlier} {noun} by an earlier rightthreads call. "
            "--force, or force=True, ignores that."
        )
    if workers > 1:
        text += "\n" + format_sharing(d.effective, workers, earlier)
    for note in d.notes:
        text += f"\nNote: {note}"
    return text


def why_nothing_changes(detection: Detection) -> str:
    """The first half of the sentence that says nothing was, or would be, changed."""
    if detection.quota_covers_the_machine:
        return "The quota rounds up to the whole machine"
    return "No limit found"


def _status(change: Change) -> str:
    return change.action if not change.detail else f"{change.action}: {change.detail}"


def _value_cell(change: Change) -> str:
    if change.name == SEARCH_PATH:  # A list of folders, which would widen the table.
        return "+" if change.action in ("set", "same") else "-"
    return shown(change.after) if change.after is not None else "-"


def format_env(changes: Iterable[Change]) -> str:
    """One row per environment variable: name, value, what happened."""
    return _table([(c.name, _value_cell(c), _status(c)) for c in changes if c.kind == "env"])


def format_pools(changes: Iterable[Change]) -> str:
    """One row per loaded thread pool: name, size, what happened."""
    rows = []
    for c in changes:
        if c.kind != "runtime":
            continue
        if c.before is None:  # A row on a library whose pools could not be read.
            size = "-"
        elif c.before == c.after:
            size = c.before
        else:
            size = f"{c.before} -> {c.after}"
        rows.append((c.name, size, _status(c)))
    return _table(rows)


def format_changes(changes: Sequence[Change]) -> str:
    parts = []
    env, pools = format_env(changes), format_pools(changes)
    if env:
        parts.append("Environment variables\n" + env)
    if pools:
        parts.append("Thread pools already loaded\n" + pools)
    return "\n\n".join(parts)


def _set_phrase(changes: list[Change]) -> str:
    """ "8 variables to 2", or "7 variables to 1 and PYTHON_CPU_COUNT to 2".

    The variables are grouped by the value they get, in the order they are
    planned.
    """
    groups: dict[str, list[str]] = {}
    for change in changes:
        groups.setdefault(str(change.after), []).append(change.name)
    parts = []
    for value, names in groups.items():
        what = names[0] if len(names) == 1 else f"{len(names)} variables"
        parts.append(f"{what} to {value}")
    if len(parts) > 2:
        return ", ".join(parts[:-1]) + " and " + parts[-1]
    return " and ".join(parts)


def summary_line(
    detection: Detection,
    changes: Sequence[Change],
    *,
    applied: bool = True,
    workers: int = 1,
    earlier: int | None = None,
) -> str:
    """One line for a log: the count, where it came from and what changed.

    PYTHONPATH holds no count, so only the tables show it.
    """
    text = f"rightthreads: {detection.explain()}"
    if workers > 1:
        text += f", shared by {workers} workers"
    if earlier is not None:
        text += f", pools held to {earlier} by an earlier rightthreads call"
    text += "."
    for warning in detection.warnings:
        text += f" Warning: {warning}"
    if not changes:
        return text + " Nothing changed."

    set_env = [c for c in changes if c.kind == "env" and c.action == "set" and c.name != SEARCH_PATH]
    same_env = [c for c in changes if c.kind == "env" and c.action == "same"]
    unset_env = [c for c in changes if c.kind == "env" and c.action == "unset"]
    set_pools = [c for c in changes if c.kind == "runtime" and c.action == "set"]
    kept = [c for c in changes if c.kind == "env" and c.action == "kept"]
    sized = [c for c in changes if c.kind == "runtime" and c.detail == SIZED_BY_PROGRAM]
    failed = [c for c in changes if c.action == "failed"]

    if set_env:
        text += f" {'Set' if applied else 'Would set'} {_set_phrase(set_env)}."
    elif same_env:
        text += " The variables were already set."
    if unset_env:
        what = unset_env[0].name if len(unset_env) == 1 else f"{len(unset_env)} variables"
        text += f" {'Removed' if applied else 'Would remove'} {what} to follow another variable."
    if set_pools:
        noun = "pool" if len(set_pools) == 1 else "pools"
        text += f" Resized {len(set_pools)} loaded {noun}"
        local = sum(1 for c in set_pools if c.detail.endswith(CALLING_THREAD))
        if local == len(set_pools):
            text += f", {CALLING_THREAD}"
        elif local:
            text += f", {local} of them {CALLING_THREAD}"
        text += "."
    if kept:
        names = ", ".join(f"{c.name}={shown(c.before)}" for c in kept)
        text += f" Kept {names} (set by you)."
    if sized:
        noun = "pool" if len(sized) == 1 else "pools"
        text += f" Kept {len(sized)} loaded {noun} that your program sized."
    if failed:
        names = ", ".join(c.name for c in failed)
        text += f" Could not resize {names}."
    return text


@dataclass(frozen=True)
class LibraryRow:
    """One thread pool of one library, read with and without the plan.

    ``pool`` is empty when the library could be found but its threads could
    not be read. ``note`` then says why.
    """

    library: str
    version: str | None
    pool: str
    now: int | None
    planned: int | None
    note: str = ""


@dataclass(frozen=True)
class Report:
    """Everything ``rightthreads report`` prints."""

    detection: Detection
    changes: tuple[Change, ...]
    libraries: tuple[LibraryRow, ...] = ()
    libraries_read: bool = False
    workers: int = 1
    earlier: int | None = None

    @property
    def acts(self) -> bool:
        """True when ``rightthreads run`` has a size to give, or one from an earlier call to keep to."""
        return self.detection.limited or self.workers > 1 or self.earlier is not None

    def as_dict(self) -> dict[str, Any]:
        cpus = self.detection.effective
        return {
            "version": __version__,
            "cpus": cpus,
            "workers": self.workers,
            "earlier": self.earlier,
            "threads": self.earlier if self.earlier is not None else threads_per_worker(cpus, self.workers),
            "detection": self.detection.as_dict(),
            "environment": [c.as_dict() for c in self.changes],
            "libraries": [
                {
                    "library": row.library,
                    "version": row.version,
                    "pool": row.pool,
                    "threads_now": row.now,
                    "threads_with_rightthreads": row.planned,
                    "note": row.note,
                }
                for row in self.libraries
            ],
        }

    def __str__(self) -> str:
        parts = [f"rightthreads {__version__}", format_detection(self.detection, self.workers, self.earlier)]
        if self.acts:
            heading = "Environment variables that `rightthreads run` would give the command\n"
            parts.append(heading + format_env(self.changes))
        else:
            parts.append(f"{why_nothing_changes(self.detection)}, so rightthreads would change nothing here.")
        if self.libraries_read:
            parts.append(self._format_libraries(self.acts))
        return "\n\n".join(parts)

    def _format_libraries(self, limited: bool) -> str:
        if not self.libraries:
            return "Libraries\n  None of the libraries rightthreads can read are installed here."
        header: tuple[str, ...] = ("library", "pool", "threads now")
        if limited:
            header += ("with rightthreads",)
        rows: list[tuple[str, ...]] = [header]
        unread: list[tuple[str, ...]] = []
        previous = None
        for row in self.libraries:
            label = f"{row.library} {row.version}" if row.version else row.library
            if not row.pool:
                unread.append((label, row.note))
                continue
            cells: tuple[str, ...] = (label if row.library != previous else "", row.pool, _threads(row.now))
            previous = row.library
            if limited:
                cells += (_threads(row.planned),)
            if row.note:
                cells += (row.note,)
            rows.append(cells)
        text = (
            "Libraries found here, each started in a fresh process. A count is the library's own answer,\n"
            "or the threads it started for a small job where it has no way to ask."
        )
        if len(rows) > 1:
            text += "\n" + _table(rows)
        if unread:
            text += "\n" + _table(unread)
        return text


def _threads(value: int | None) -> str:
    return "?" if value is None else str(value)


def _older_than(release: tuple[int, int], version: str | None) -> bool:
    try:
        major, minor = (int(part) for part in (version or "").split(".")[:2])
    except ValueError:
        return False
    return (major, minor) < release


def _unchanged_note(library: str, pool: str, version: str | None) -> str:
    """Why a count stays the same although a limit was found."""
    if library == "torch" and pool == "inter-op":
        return "no variable for this pool. apply() sizes it after import."
    if library == "python" and _older_than((3, 13), version):
        return "PYTHON_CPU_COUNT is read by Python 3.13 and newer"
    if library == "onnxruntime" and _older_than((1, 29), version):
        return "its variables are read by version 1.29 and newer. Use ort_session_options()."
    if library == "joblib" and pool.startswith("workers"):
        return "joblib counts the CPUs itself. LOKY_MAX_CPU_COUNT limits it."
    return ""


def _library_rows(
    readings: Mapping[str, Mapping[str, Reading]],
    acts: bool,
    threads: int | None = None,
    cpus: int | None = None,
) -> list[LibraryRow]:
    """Pair each library's reading now with its reading under the plan.

    ``threads`` and ``cpus`` are the planned pool size and CPU count. A
    count that stays above them gets a note saying why. So does a joblib
    worker that would get more threads than joblib gives it on its own.
    """
    rows: list[LibraryRow] = []
    for library, by_env in readings.items():
        now = by_env.get("now")
        planned = by_env.get("planned") if acts else None
        if now is None or now.error:
            error = now.error if now is not None else "no reading"
            rows.append(LibraryRow(library, None, "", None, None, f"could not be read: {error}"))
            continue
        if not now.pools:
            rows.append(LibraryRow(library, now.version, "", None, None, now.note))
            continue
        planned_error = planned.error if planned is not None else ""
        planned_pools = dict(planned.pools) if planned is not None and not planned.error else {}
        for index, (pool, count) in enumerate(now.pools):
            # A count is only called unchanged against a number that was
            # planned. Python's and joblib's own are counts of CPUs.
            wanted = cpus if library == "python" or pool.startswith("workers") else threads
            note = now.note if index == 0 else ""
            after = planned_pools.get(pool) if acts else None
            above = wanted is not None and count is not None and count > wanted
            if planned_error:
                note = f"not read with rightthreads: {planned_error}" if index == 0 else ""
            elif acts and after == count and above:
                note = _unchanged_note(library, pool, now.version) or note
            elif library == "joblib" and count is not None and after is not None and after > count:
                note = "above joblib's own share. See --workers."
            rows.append(LibraryRow(library, now.version, pool, count, after, note))
    return rows


def report(
    cpus: float | None = None,
    *,
    workers: int = 1,
    force: bool = False,
    rounding: str = "up",
    skip: Iterable[str] = (),
    libraries: bool = True,
    timeout: float = 120.0,
) -> Report:
    """Describe the limit, the plan and each installed library. Changes nothing.

    ``cpus``, ``workers``, ``force``, ``rounding`` and ``skip`` mean what
    they do for ``apply``.

    With ``libraries=True`` every supported library that is installed is
    started in a fresh process and its thread counts are read, once in the
    current environment and once with the planned variables set. A process
    that gives no answer within ``timeout`` seconds is stopped.
    """
    skipped = skip_names(skip)
    workers = whole_number(workers, "workers")
    detection = detect(cpus, rounding=rounding)
    count = detection.effective
    environ = environment()
    threads, earlier = pool_size(count, workers, environ, force)
    acts = detection.limited or workers > 1 or earlier is not None
    changes: list[Change] = []
    planned_env = dict(environ)
    if acts:
        changes = plan_env(
            count,
            environ,
            threads=threads,
            shared=workers > 1,
            force=force,
            skip=skipped,
            limited=detection.limited,
        )
        apply_plan(changes, planned_env, cpus_to_divide(count, environ, force))

    rows: list[LibraryRow] = []
    if libraries:
        environments: dict[str, Mapping[str, str]] = {"now": environ}
        if acts:
            environments["planned"] = planned_env
        rows = _library_rows(read_libraries(environments, timeout=timeout), acts, threads, count)
    return Report(
        detection, tuple(changes), tuple(rows), libraries_read=libraries, workers=workers, earlier=earlier
    )
