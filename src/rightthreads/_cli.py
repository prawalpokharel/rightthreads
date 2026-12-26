"""The ``rightthreads`` command."""

from __future__ import annotations

import argparse
import contextlib
import errno
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
from collections.abc import Iterator, Sequence

from ._detect import MAX_CPUS, ROUNDINGS, Detection, detect
from ._env import (
    MARKER,
    SEARCH_PATH,
    VARIABLES,
    Change,
    apply_plan,
    cpus_to_divide,
    plan_env,
    pool_size,
    shown,
)
from ._report import format_changes, format_detection, report, summary_line, why_nothing_changes
from ._stderr import say
from ._version import __version__

# Windows has no exec that keeps the exit status, so the command is waited for.
_WINDOWS = os.name == "nt"

_EPILOG = """\
examples:
  rightthreads run -- python train.py     start a command with the pools sized
  rightthreads report                     show the limit and each library's threads
  rightthreads count                      print the usable CPU count
  eval "$(rightthreads env)"              set the variables in the current shell
"""


def _positive(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not 0 < value <= MAX_CPUS:
        raise argparse.ArgumentTypeError(f"expected a number above 0 and at most {MAX_CPUS}, got {text!r}")
    return value


def _whole(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a whole number, 1 or more, got {text!r}")
    return value


def _variable(text: str) -> str:
    names = [*(var.name for var in VARIABLES), SEARCH_PATH]
    if text not in names:
        raise argparse.ArgumentTypeError(f"unknown variable {text!r}. Known: {', '.join(names)}")
    return text


def _add_count_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cpus",
        type=_positive,
        metavar="N",
        help="use this CPU count and skip detection (also read from RIGHTTHREADS_CPUS)",
    )
    parser.add_argument(
        "--round",
        dest="rounding",
        choices=ROUNDINGS,
        default="up",
        help="how to round a fractional quota such as 2.5 CPUs (default: up)",
    )


def _add_plan_options(parser: argparse.ArgumentParser) -> None:
    _add_count_options(parser)
    parser.add_argument(
        "--workers",
        type=_whole,
        default=1,
        metavar="N",
        help="the CPUs are shared by N worker processes, so give each pool CPUs / N threads",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="also replace variables that are already set",
    )
    parser.add_argument(
        "--skip",
        action="append",
        default=[],
        type=_variable,
        metavar="VAR",
        help="leave this variable alone (may be given more than once)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rightthreads",
        description="Size numeric thread pools to the CPUs a container may really use.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"rightthreads {__version__}")
    commands = parser.add_subparsers(dest="action", metavar="{run,report,count,env}")

    run = commands.add_parser(
        "run",
        help="start a command with the thread variables set",
        usage=(
            "rightthreads run [-h] [--cpus N] [--round {up,down}] [--workers N] [--force] "
            "[--skip VAR] [-q | -v] -- command ..."
        ),
        description=(
            "Detect the CPU limit, set the thread-count variables that you have not "
            "set yourself, and replace this process with the command. A folder added to "
            "PYTHONPATH has joblib give each of its workers a share of the CPUs."
        ),
    )
    _add_plan_options(run)
    volume = run.add_mutually_exclusive_group()
    volume.add_argument("-q", "--quiet", action="store_true", help="print nothing before the command starts")
    volume.add_argument(
        "-v", "--verbose", action="store_true", help="print the full tables to standard error"
    )
    run.add_argument("command", nargs=argparse.REMAINDER, metavar="-- command ...", help="the command to run")

    rep = commands.add_parser(
        "report",
        help="show the limit, the plan and each library's thread counts",
        description=(
            "Print what was detected, what would be set, and how many threads each "
            "installed library starts now and with the variables set. Changes nothing."
        ),
    )
    _add_plan_options(rep)
    rep.add_argument("--json", action="store_true", help="print JSON")
    rep.add_argument(
        "--no-libraries",
        action="store_true",
        help="do not start the installed libraries to read their thread counts",
    )

    count = commands.add_parser(
        "count",
        help="print the usable CPU count",
        description="Print the number of CPUs this process may use, as one whole number.",
    )
    _add_count_options(count)

    env = commands.add_parser(
        "env",
        help="print export lines for the current shell",
        description='Print "export NAME=VALUE" lines. Use it as: eval "$(rightthreads env)"',
    )
    _add_plan_options(env)
    return parser


def _plan(args: argparse.Namespace, env: dict[str, str]) -> tuple[Detection, list[Change], int | None]:
    """Detect, and plan the variables when there is a reason to set them.

    The third value is the pool size an earlier call left in ``env``, when
    that is what sets the size now.
    """
    detection = detect(args.cpus, rounding=args.rounding)
    threads, earlier = pool_size(detection.effective, args.workers, env, args.force)
    changes: list[Change] = []
    if detection.limited or args.workers > 1 or earlier is not None:
        changes = plan_env(
            detection.effective,
            env,
            threads=threads,
            shared=args.workers > 1,
            force=args.force,
            skip=args.skip,
            limited=detection.limited,
        )
        apply_plan(changes, env, cpus_to_divide(detection.effective, env, args.force))
    return detection, changes, earlier


def _restore_signals() -> None:
    """Give the command the default handling of the signals Python ignores.

    Python ignores SIGPIPE, SIGXFZ and SIGXFSZ when it starts, and an ignored
    signal stays ignored across exec. A shell pipeline such as
    ``producer | head`` relies on SIGPIPE stopping the producer.
    """
    for name in ("SIGPIPE", "SIGXFZ", "SIGXFSZ"):
        number = getattr(signal, name, None)
        if number is not None:
            with contextlib.suppress(OSError, ValueError):
                signal.signal(number, signal.SIG_DFL)


def _warn(detection: Detection) -> None:
    """Say on standard error what may make the count wrong.

    For the subcommands whose standard output is read by a program.
    """
    for warning in detection.warnings:
        say(f"rightthreads: Warning: {warning}")


def _run(args: argparse.Namespace) -> int:
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command or not command[0]:
        say("rightthreads run: no command given. Usage: rightthreads run -- command ...")
        return 2

    env = dict(os.environ)
    detection, changes, earlier = _plan(args, env)

    # The command starts whatever becomes of these lines.
    if args.verbose:
        nothing = f"{why_nothing_changes(detection)}, so nothing was changed."
        text = format_detection(detection, args.workers, earlier)
        say(f"{text}\n\n{format_changes(changes) if changes else nothing}\n")
    elif not args.quiet:
        say(summary_line(detection, changes, workers=args.workers, earlier=earlier))
    with contextlib.suppress(OSError, ValueError):
        _flush_stdout()

    if _WINDOWS:
        try:
            return subprocess.call(command, env=env)
        except FileNotFoundError:
            say(f"rightthreads run: command not found: {command[0]}")
            return 127
        except (OSError, ValueError) as error:
            say(f"rightthreads run: cannot start {command[0]}: {error}")
            return 126
    _restore_signals()
    try:
        os.execvpe(command[0], command, env)
    except FileNotFoundError:
        # The system says the same of a script whose first line names an
        # interpreter that is not there, and of a program without its loader.
        found = shutil.which(command[0], path=env.get("PATH"))
        if found is not None:
            say(f"rightthreads run: cannot start {found}: the interpreter it needs was not found")
            return 126
        say(f"rightthreads run: command not found: {command[0]}")
        return 127
    except PermissionError:
        say(f"rightthreads run: permission denied: {command[0]}")
        return 126
    except (OSError, ValueError) as error:
        script = getattr(error, "errno", None) == errno.ENOEXEC
        hint = ". A script needs a first line such as #!/bin/sh" if script else ""
        say(f"rightthreads run: cannot start {command[0]}: {error}{hint}")
        return 126
    return 0  # pragma: no cover - exec does not return


class _Stopped(BaseException):
    """A signal asked this process to end."""

    def __init__(self, number: int) -> None:
        super().__init__(number)
        self.number = number


@contextlib.contextmanager
def _stopped_by_an_exception() -> Iterator[None]:
    """Let SIGTERM and SIGHUP end the block as Ctrl-C does, so that it cleans up.

    Python ends at once for those two. The readings of `report` would then go
    on without it, and their folders would be left behind.
    """

    def stop(number: int, frame: object) -> None:
        signal.signal(number, signal.SIG_DFL)
        raise _Stopped(number)

    changed = []
    for name in ("SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        # A signal that is ignored stays so, such as SIGHUP under nohup.
        if number is not None and signal.getsignal(number) is signal.SIG_DFL:
            with contextlib.suppress(ValueError):  # Not in the main thread.
                signal.signal(number, stop)
                changed.append(number)
    try:
        yield
    finally:
        for number in changed:
            signal.signal(number, signal.SIG_DFL)


def _report(args: argparse.Namespace) -> int:
    with _stopped_by_an_exception():
        result = report(
            args.cpus,
            workers=args.workers,
            force=args.force,
            rounding=args.rounding,
            skip=args.skip,
            libraries=not args.no_libraries,
        )
    _print(json.dumps(result.as_dict(), indent=2) if args.json else str(result))
    return 0


def _count(args: argparse.Namespace) -> int:
    detection = detect(args.cpus, rounding=args.rounding)
    _warn(detection)
    print(detection.effective)
    return 0


def _env(args: argparse.Namespace) -> int:
    env = dict(os.environ)
    detection, changes, earlier = _plan(args, env)
    _warn(detection)
    summary = summary_line(detection, changes, applied=False, workers=args.workers, earlier=earlier)
    # The output is meant for eval, so the comment has to stay one line
    # whatever the variables hold.
    _print(f"# {shown(summary, limit=2000)}")
    lines = []
    for change in changes:
        if change.action in ("set", "same") and change.after is not None:
            lines.append(f"export {change.name}={shlex.quote(change.after)}")
        elif change.action == "unset":
            lines.append(f"unset {change.name}")
    if changes and MARKER in env:
        lines.append(f"export {MARKER}={shlex.quote(env[MARKER])}")
    elif changes and MARKER in os.environ:
        lines.append(f"unset {MARKER}")
    if sys.stdout is not None:
        # A folder on PYTHONPATH can have any name. The shell needs the bytes
        # it has there, and standard output may have others for it, or none.
        sys.stdout.flush()
        sys.stdout.buffer.write(os.fsencode("".join(f"{line}\n" for line in lines)))
    return 0


def _dispatch(argv: Sequence[str] | None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {"run": _run, "report": _report, "count": _count, "env": _env}
    handler = handlers.get(args.action)
    if handler is None:
        parser.print_help()
        return 2
    return handler(args)


def _print(text: str) -> None:
    """Print, with an escape for each letter that standard output has no code for."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(text.encode(encoding, "backslashreplace").decode(encoding))


def _flush_stdout() -> None:
    if sys.stdout is not None:
        sys.stdout.flush()


def main(argv: Sequence[str] | None = None) -> int:
    try:
        try:
            status = _dispatch(argv)
        except SystemExit:  # argparse, after --help, --version or a usage error
            _flush_stdout()
            raise
        # Flushed here, so that a reader that has gone is noticed now and
        # not as a traceback while the interpreter shuts down.
        _flush_stdout()
        return status
    except OSError as error:
        # Standard output is a pipe that nobody reads any more, as in
        # `rightthreads report | head -n 3`, or a file on a full disk. Point it
        # at nothing, so that the flush at exit stays quiet.
        with contextlib.suppress(OSError, ValueError, AttributeError):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        if not isinstance(error, BrokenPipeError):
            say(f"rightthreads: {error}")
        return 1
    except (KeyboardInterrupt, _Stopped) as stop:
        # As while `report` reads the libraries. Python would print a
        # traceback. End by the signal, which is what a shell looks for.
        number = stop.number if isinstance(stop, _Stopped) else signal.SIGINT
        if not _WINDOWS:
            signal.signal(number, signal.SIG_DFL)
            os.kill(os.getpid(), number)
        return 128 + number
