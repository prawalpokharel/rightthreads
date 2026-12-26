"""The command line, run as a real subprocess."""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import signal
import subprocess
import sys
import time

import pytest

from rightthreads import VARIABLES, Detection, __version__, _apply, _cli, _detect, _report
from rightthreads._cli import main
from rightthreads._env import JOBLIB_HOOK, MARKER, SEARCH_PATH

# Seconds before a test gives up on a process. Only a guard, so a busy machine has all the time it needs.
PATIENCE = 600

NAMES = [var.name for var in VARIABLES]
# Their libraries read OMP_NUM_THREADS while these are unset, so they are left that way.
FOLLOWERS = [var.name for var in VARIABLES if "OMP_NUM_THREADS" in var.follows]
SET = [name for name in NAMES if name not in FOLLOWERS]


def cli(*args: str, env: dict[str, str] | None = None, **kwargs) -> subprocess.CompletedProcess:
    base = base_env()
    base.update(env or {})
    command = [sys.executable, "-m", "rightthreads", *args]
    return subprocess.run(command, capture_output=True, text=True, env=base, timeout=PATIENCE, **kwargs)


def child(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def base_env() -> dict[str, str]:
    """The environment of the tests, without the variables rightthreads reads or sets."""
    return {k: v for k, v in os.environ.items() if k not in NAMES and not k.startswith("RIGHTTHREADS_")}


def limit_found() -> bool:
    """True when detection finds a CPU limit on the machine the tests run on."""
    return json.loads(cli("report", "--no-libraries", "--json").stdout)["detection"]["limited"]


RIGHTTHREADS = f"{shlex.quote(sys.executable)} -m rightthreads"


PRINT_ENV = """
import json, os
wanted = lambda k: k.endswith("_THREADS") or k.startswith(("PYTHON_CPU", "RIGHTTHREADS"))
print(json.dumps({k: v for k, v in os.environ.items() if wanted(k)}))
"""


def test_version():
    done = cli("--version")
    assert done.returncode == 0
    assert done.stdout.strip() == f"rightthreads {__version__}"


def test_no_arguments_prints_help():
    done = cli()
    assert done.returncode == 2
    assert "rightthreads run -- python train.py" in done.stdout


def test_count():
    assert cli("count", "--cpus", "3").stdout.strip() == "3"
    assert cli("count", "--cpus", "2.5").stdout.strip() == "3"
    assert cli("count", "--cpus", "2.5", "--round", "down").stdout.strip() == "2"
    assert cli("count", env={"RIGHTTHREADS_CPUS": "5"}).stdout.strip() == "5"
    assert cli("count", "--cpus", "1048576").stdout.strip() == "1048576"
    assert int(cli("count").stdout) >= 1


@pytest.mark.parametrize("bad", ["0", "-1", "many", "nan", "inf", "1e308", "2000000", ""])
def test_bad_cpus_is_a_usage_error(bad):
    done = cli("count", "--cpus", bad)
    assert done.returncode == 2
    assert "expected a number above 0 and at most 1048576" in done.stderr
    assert "Traceback" not in done.stderr


def test_run_sets_the_variables_for_the_command():
    done = cli("run", "--cpus", "2", "--", *child(PRINT_ENV))
    assert done.returncode == 0
    seen = json.loads(done.stdout)
    assert {name: seen.get(name) for name in NAMES} == {**dict.fromkeys(SET, "2"), **dict.fromkeys(FOLLOWERS)}
    assert seen[MARKER].startswith("2:OMP_NUM_THREADS,")
    assert done.stderr.strip() == "rightthreads: 2 CPUs (the count you gave). Set 8 variables to 2."


@pytest.mark.parametrize("own", ["", "import os; os.environ['OMP_NUM_THREADS'] = '1'"])
def test_real_numpy_goes_by_the_count_the_program_itself_puts_in_openmps_variable(own):
    # A program that starts one process for each CPU asks for one thread in
    # each this way. With 3 in every one of them it would run far slower.
    pytest.importorskip("numpy")
    pytest.importorskip("threadpoolctl")
    ask = "import numpy, threadpoolctl; print([p['num_threads'] for p in threadpoolctl.threadpool_info()])"
    done = cli("run", "--cpus", "3", "-q", "--", *child(f"{own}\n{ask}"))
    sizes = json.loads(done.stdout)
    if not sizes:
        pytest.skip("threadpoolctl does not list this NumPy's BLAS")
    # OpenBLAS starts no more threads than there are CPUs it may run on.
    allowed = _detect._affinity_cpus() or os.cpu_count() or 1
    assert set(sizes) == {1 if own else min(3, allowed)}


def test_run_works_without_the_double_dash():
    done = cli("run", "--cpus", "2", *child("import os; print(os.environ['OMP_NUM_THREADS'])"))
    assert done.stdout.strip() == "2"


def test_run_passes_arguments_that_look_like_options():
    done = cli(
        "run", "--cpus", "2", "-q", "--", *child("import sys; print(sys.argv[1:])"), "--cpus", "9", "-q"
    )
    assert done.stdout.strip() == "['--cpus', '9', '-q']"


def test_run_keeps_what_the_user_set():
    env = {"OMP_NUM_THREADS": "6", "NUMBA_NUM_THREADS": "1"}
    done = cli("run", "--cpus", "2", "--", *child(PRINT_ENV), env=env)
    seen = json.loads(done.stdout)
    assert seen["OMP_NUM_THREADS"] == "6"
    assert seen["NUMBA_NUM_THREADS"] == "1"
    assert "OPENBLAS_NUM_THREADS" not in seen
    assert seen["POLARS_MAX_THREADS"] == "2"
    assert "Kept OMP_NUM_THREADS=6, NUMBA_NUM_THREADS=1 (set by you)." in done.stderr


def test_run_force_replaces_what_the_user_set():
    env = {"OMP_NUM_THREADS": "6", "OPENBLAS_NUM_THREADS": "4"}
    done = cli("run", "--cpus", "2", "--force", "--", *child(PRINT_ENV), env=env)
    seen = json.loads(done.stdout)
    assert seen["OMP_NUM_THREADS"] == "2"
    assert seen["OPENBLAS_NUM_THREADS"] == "2"


def test_run_skip():
    done = cli(
        "run",
        "--cpus",
        "2",
        "--skip",
        "PYTHON_CPU_COUNT",
        "--skip",
        "MKL_NUM_THREADS",
        "--",
        *child(PRINT_ENV),
    )
    seen = json.loads(done.stdout)
    assert "PYTHON_CPU_COUNT" not in seen
    assert "MKL_NUM_THREADS" not in seen
    assert seen["OMP_NUM_THREADS"] == "2"


def test_run_unknown_skip_is_a_usage_error():
    done = cli("run", "--skip", "NOPE", "--", "true")
    assert done.returncode == 2
    assert "unknown variable" in done.stderr


def test_run_workers_divides_the_threads_and_keeps_the_cpu_count():
    done = cli("run", "--cpus", "8", "--workers", "4", "--", *child(PRINT_ENV))
    seen = json.loads(done.stdout)
    assert seen["OMP_NUM_THREADS"] == "2"
    assert seen["POLARS_MAX_THREADS"] == "2"
    assert seen["PYTHON_CPU_COUNT"] == "8"
    assert seen[MARKER].endswith(";8:PYTHON_CPU_COUNT,cpus")
    assert done.stderr.strip() == (
        "rightthreads: 8 CPUs (the count you gave), shared by 4 workers. "
        "Set 11 variables to 2 and PYTHON_CPU_COUNT to 8."
    )


JOBLIB = """
import os
from joblib import Parallel, delayed

def ask(names):
    return [os.environ.get(name) for name in names]

print(Parallel(n_jobs=2)([delayed(ask)({names})])[0])
"""


@pytest.mark.parametrize("inner", [[], ["-m", "rightthreads", "run", "-q", "--"]])
def test_real_joblib_workers_get_the_share_in_every_variable(inner):
    # joblib gives its workers a count of its own in each variable that is
    # unset: the CPUs it sees, divided by the 2 jobs. It does not know of the
    # 3 CPUs here, nor of the 3 workers. A rightthreads call inside of the
    # first one leaves its variables in place.
    pytest.importorskip("joblib")
    names = ["OMP_NUM_THREADS", *FOLLOWERS]
    program = child(JOBLIB.format(names=names))
    if inner:
        program = [sys.executable, *inner, *program]
    done = cli("run", "--cpus", "3", "--workers", "3", "-q", "--", *program)
    assert done.stdout.strip() == str(["1"] * len(names))


def test_run_workers_acts_on_the_whole_machine_too():
    cpus = int(cli("count").stdout)
    done = cli("run", "--workers", "2", "--", *child(PRINT_ENV))
    seen = json.loads(done.stdout)
    assert seen["OMP_NUM_THREADS"] == str(max(1, cpus // 2))
    assert ("PYTHON_CPU_COUNT" in seen) is limit_found()


@pytest.mark.parametrize("bad", ["0", "-1", "1.5", "two"])
def test_bad_workers_is_a_usage_error(bad):
    done = cli("run", "--workers", bad, "--", "true")
    assert done.returncode == 2
    assert "whole number" in done.stderr


def test_a_worker_started_by_the_wrapper_keeps_its_share():
    # The outer call divides 8 CPUs among 4 workers. A plain inner call in a
    # worker must not put the count back up.
    inner = [sys.executable, "-m", "rightthreads", "run", "-q", "--", *child(PRINT_ENV)]
    done = cli("run", "--cpus", "8", "--workers", "4", "-q", "--", *inner, env={"RIGHTTHREADS_CPUS": "8"})
    seen = json.loads(done.stdout)
    assert seen["OMP_NUM_THREADS"] == "2"
    assert seen["PYTHON_CPU_COUNT"] == "8"


def test_run_quiet_prints_nothing_of_its_own():
    done = cli("run", "--cpus", "2", "-q", "--", *child("print('out')"))
    assert done.stdout == "out\n"
    assert done.stderr == ""


def test_run_verbose_prints_the_tables():
    done = cli("run", "--cpus", "2", "-v", "--", *child("pass"))
    assert "Usable: 2 CPUs (the count you gave)" in done.stderr
    assert "OMP_NUM_THREADS           2  set" in done.stderr


def test_run_verbose_names_the_folder_on_pythonpath():
    done = cli("run", "--cpus", "2", "-v", "--", *child("pass"))
    rows = [line for line in done.stderr.splitlines() if line.startswith("  PYTHONPATH ")]
    detail = "one folder added, so that joblib's workers share the CPUs"
    assert rows == [f"  PYTHONPATH                +  set: {detail}"]
    skipped = cli("run", "--cpus", "2", "-v", "--skip", SEARCH_PATH, "--", *child("pass")).stderr
    assert "\n  PYTHONPATH                -  skipped: skipped on request\n" in skipped


def test_the_folder_on_pythonpath_is_added_once_and_your_own_are_kept():
    show = child("import os; print(os.environ['PYTHONPATH'])")
    inner = [sys.executable, "-m", "rightthreads", "run", "--cpus", "2", "-q", "--"]
    # With an empty entry at the end, which stands for the current folder.
    own = os.pathsep.join([*filter(None, [os.environ.get(SEARCH_PATH)]), "/somewhere", ""])
    for command in (show, [*inner, *show]):
        done = cli("run", "--cpus", "4", "-q", "--", *command, env={SEARCH_PATH: own})
        assert done.stdout == f"{JOBLIB_HOOK}{os.pathsep}{own}\n"


def test_run_verbose_says_when_there_is_nothing_to_change():
    if limit_found():
        pytest.skip("this machine has a CPU limit")
    done = cli("run", "-v", "--", *child("print('started')"))
    assert done.stdout.strip() == "started"
    assert done.stderr.startswith("Detected\n  machine")
    assert done.stderr.endswith(", so nothing was changed.\n\n")


def test_run_loses_nothing_that_was_printed_before_the_command_takes_over():
    code = "from rightthreads._cli import main; print('first'); main(['run', '-q', '--', 'echo', 'second'])"
    done = subprocess.run(child(code), capture_output=True, text=True, env=base_env(), timeout=PATIENCE)
    assert done.stdout.split() == ["first", "second"]


def test_run_passes_the_exit_status_through():
    assert cli("run", "--cpus", "2", "-q", "--", *child("raise SystemExit(7)")).returncode == 7


def test_run_passes_standard_input_through():
    done = cli(
        "run", "--cpus", "2", "-q", "--", *child("import sys; print(sys.stdin.read().upper())"), input="hello"
    )
    assert done.stdout.strip() == "HELLO"


def test_run_without_a_command():
    done = cli("run", "--cpus", "2")
    assert done.returncode == 2
    assert "no command given" in done.stderr
    assert cli("run", "--").returncode == 2


@pytest.mark.parametrize("command", [[""], ["--", ""]])
def test_run_with_an_empty_command_name(command):
    done = cli("run", "--cpus", "2", *command)
    assert done.returncode == 2
    assert done.stderr.strip() == "rightthreads run: no command given. Usage: rightthreads run -- command ..."


def test_run_help_shows_where_the_command_goes():
    done = cli("run", "--help")
    assert done.returncode == 0
    usage = " ".join(done.stdout.split("\n\n")[0].split())
    assert usage == (
        "usage: rightthreads run [-h] [--cpus N] [--round {up,down}] [--workers N] [--force] "
        "[--skip VAR] [-q | -v] -- command ..."
    )
    assert "set the thread-count variables that you have not set yourself" in " ".join(done.stdout.split())


@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
@pytest.mark.parametrize(
    ("redirect", "flags"),
    [("2>&-", "--cpus 2"), ("2>&-", "--cpus 2 -v"), (">&-", "--cpus 2 -q"), (">&- 2>&-", "--cpus 2")],
)
def test_run_starts_the_command_when_it_has_nowhere_to_print(tmp_path, redirect, flags):
    # A closed standard error must not stop the command, which may not need it.
    marker = tmp_path / "started"
    command = f"exec {RIGHTTHREADS} run {flags} -- touch {shlex.quote(str(marker))} {redirect}"
    done = subprocess.run(
        ["sh", "-c", command], capture_output=True, text=True, env=base_env(), timeout=PATIENCE
    )
    assert marker.exists()
    assert done.returncode == 0
    assert "Traceback" not in done.stderr


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX pipes")
def test_run_starts_the_command_when_nobody_reads_standard_error():
    reader, writer = os.pipe()
    os.close(reader)
    try:
        command = [sys.executable, "-m", "rightthreads", "run", "--cpus", "2", "-v", "--", *child("print(1)")]
        done = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=writer, env=base_env(), timeout=PATIENCE
        )
    finally:
        os.close(writer)
    assert (done.returncode, done.stdout) == (0, b"1\n")


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="this system has no /dev/full")
@pytest.mark.parametrize("flags", ["", " -v"])
def test_run_starts_the_command_when_standard_error_is_full(flags):
    command = f"exec {RIGHTTHREADS} run --cpus 2{flags} -- echo started 2>/dev/full"
    done = subprocess.run(
        ["sh", "-c", command], capture_output=True, text=True, env=base_env(), timeout=PATIENCE
    )
    assert (done.returncode, done.stdout) == (0, "started\n")


IGNORED = "rightthreads: Warning: RIGHTTHREADS_CPUS='2cpus' is not a number above 0 and at most 1048576, "
IGNORED += "and was ignored."


def test_a_value_that_is_ignored_is_not_passed_over_in_silence():
    env = {"RIGHTTHREADS_CPUS": "2cpus"}
    # Standard output is for the program that reads it.
    count = cli("count", env=env)
    assert (count.stdout, count.stderr) == (cli("count").stdout, IGNORED + "\n")
    exports = cli("env", env=env)
    assert exports.stderr == IGNORED + "\n"
    assert all(line.startswith(("# ", "export ")) for line in exports.stdout.splitlines())
    started = cli("run", "--", *child("print('started')"), env=env)
    assert started.stdout == "started\n"
    assert " Warning: RIGHTTHREADS_CPUS='2cpus' is not a number above 0" in started.stderr
    assert len(started.stderr.splitlines()) == 1
    # -q asks for silence, and a count given to the command makes the variable moot.
    assert cli("run", "-q", "--", *child("pass"), env=env).stderr == ""
    assert cli("count", "--cpus", "2", env=env).stderr == ""
    text = cli("report", "--no-libraries", env=env)
    assert "Note: RIGHTTHREADS_CPUS='2cpus' is not a number above 0" in text.stdout
    assert text.stderr == ""


def _running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_until(condition) -> bool:
    deadline = time.monotonic() + PATIENCE
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX signals")
@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM", "SIGHUP"])
def test_a_signal_ends_the_report_and_its_readings_without_a_trace(tmp_path, name):
    # As with Ctrl-C, `kill` or a closed terminal while `rightthreads report`
    # reads the libraries. A shell stops a script when a command in it was
    # ended by the signal.
    number = getattr(signal, name)
    pids, folders = tmp_path / "pids", tmp_path / "folders"
    pids.mkdir()
    folders.mkdir()
    reading = (
        f"open(os.path.join({str(pids)!r}, str(os.getpid())), 'w').close()\nimport time\ntime.sleep(600)"
    )
    code = (
        "import signal, sys\n"
        "from rightthreads import _cli, _probe\n"
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        # The tests may run under nohup.
        "signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
        f"_probe.LIBRARIES = (('python', 'os', {reading!r}),)\n"
        "sys.exit(_cli.main(['report', '--cpus', '2']))\n"
    )
    env = dict(base_env(), TMPDIR=str(folders))
    process = subprocess.Popen(
        child(code), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env
    )
    try:
        # One reading as it is now and one with the planned variables.
        assert _wait_until(lambda: len(list(pids.iterdir())) == 2 or process.poll() is not None)
        process.send_signal(number)
        out, err = process.communicate(timeout=PATIENCE)
    finally:
        process.kill()
    assert (process.returncode, out, err) == (-number, "", "")
    assert list(folders.iterdir()) == []
    started = [int(path.name) for path in pids.iterdir()]
    assert len(started) == 2
    assert _wait_until(lambda: not any(_running(pid) for pid in started))


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX signals")
@pytest.mark.skipif(sys.platform == "win32", reason="needs signals")
def test_a_second_signal_ends_the_process_at_once():
    # The first one lets the report clean up. Python's own handling is back by then.
    before = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        with _cli._stopped_by_an_exception():
            with pytest.raises(_cli._Stopped):
                signal.raise_signal(signal.SIGTERM)
            assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
    finally:
        signal.signal(signal.SIGTERM, before)


def test_a_signal_that_is_ignored_stays_ignored():
    # As SIGHUP is under nohup.
    before = signal.signal(signal.SIGHUP, signal.SIG_IGN), signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        with _cli._stopped_by_an_exception():
            assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
            assert callable(signal.getsignal(signal.SIGTERM))
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
    finally:
        signal.signal(signal.SIGHUP, before[0])
        signal.signal(signal.SIGTERM, before[1])


@pytest.mark.parametrize(
    ("raised", "status"), [(KeyboardInterrupt(), 130), (_cli._Stopped(signal.SIGTERM), 143)]
)
def test_an_interrupt_gives_the_status_of_one_where_there_are_no_signals(monkeypatch, raised, status):
    def interrupted(*args, **kwargs):
        raise raised

    monkeypatch.setattr(_cli, "_WINDOWS", True)
    monkeypatch.setattr(_cli, "report", interrupted)
    assert main(["report"]) == status


@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
@pytest.mark.parametrize(
    "arguments", ["env --cpus 2", "count --cpus 2", "report --cpus 2 --no-libraries", "--help", "--version"]
)
def test_output_that_cannot_be_written_gives_one_line_and_a_status(tmp_path, arguments):
    # As on a full disk. Here no file may get any bytes.
    command = f"ulimit -f 0; exec {RIGHTTHREADS} {arguments} > {shlex.quote(str(tmp_path / 'out'))}"
    done = subprocess.run(
        ["sh", "-c", command], capture_output=True, text=True, env=base_env(), timeout=PATIENCE
    )
    assert (done.returncode, done.stderr) == (1, "rightthreads: [Errno 27] File too large\n")


def test_run_where_the_command_is_waited_for(monkeypatch, capfd, clean_env):
    # Windows has no exec that keeps the exit status. The same branch is run here.
    monkeypatch.setattr(_cli, "_WINDOWS", True)
    code = "import os; print(os.environ['OMP_NUM_THREADS']); raise SystemExit(7)"
    assert main(["run", "--cpus", "2", "-q", "--", *child(code)]) == 7
    assert capfd.readouterr().out.strip() == "2"
    # The variables went to the command only.
    assert "OMP_NUM_THREADS" not in clean_env
    assert main(["run", "--cpus", "2", "-q", "--", "rightthreads-no-such-command"]) == 127
    missing = "rightthreads run: command not found: rightthreads-no-such-command"
    assert capfd.readouterr().err.splitlines() == [missing]
    assert main(["run", "--cpus", "2", "-q", "--", "bad\0name"]) == 126
    (line,) = capfd.readouterr().err.splitlines()
    assert line.startswith("rightthreads run: cannot start bad")


def test_run_command_not_found():
    done = cli("run", "--cpus", "2", "--", "rightthreads-no-such-command")
    assert done.returncode == 127
    assert "command not found: rightthreads-no-such-command" in done.stderr


@pytest.mark.skipif(os.name == "nt", reason="needs files that are marked as executable")
@pytest.mark.parametrize(
    ("mode", "why", "hint"),
    [
        (0o644, "permission denied: {}\n", ""),
        (0o755, "cannot start {}: [", ". A script needs a first line such as #!/bin/sh\n"),
    ],
)
def test_run_says_why_a_file_cannot_be_started(tmp_path, mode, why, hint):
    # The second one may be started, but is neither a program nor a script.
    data = tmp_path / "data.bin"
    data.write_bytes(bytes(range(64)))
    data.chmod(mode)
    done = cli("run", "-q", "--", str(data))
    assert done.returncode == 126
    assert done.stderr.startswith("rightthreads run: " + why.format(data))
    assert done.stderr.endswith(hint)
    assert done.stderr.count("\n") == 1


@pytest.mark.skipif(os.name == "nt", reason="needs scripts that name their interpreter")
@pytest.mark.parametrize("on_the_path", [True, False])
def test_run_names_a_script_whose_interpreter_is_missing(tmp_path, on_the_path):
    script = tmp_path / "script.sh"
    script.write_text("#!/no/such/interpreter\n")
    script.chmod(0o755)
    path = os.pathsep.join([str(tmp_path), os.environ["PATH"]])
    done = cli("run", "-q", "--", script.name if on_the_path else str(script), env={"PATH": path})
    assert (done.returncode, done.stderr) == (
        126,
        f"rightthreads run: cannot start {script}: the interpreter it needs was not found\n",
    )


@pytest.mark.skipif(os.name == "nt", reason="exec replaces the process on POSIX only")
def test_run_replaces_itself_with_the_command():
    # The command sees the wrapper's own process id, so there is no extra
    # process in between to forward signals.
    command = [sys.executable, "-m", "rightthreads", "run", "--cpus", "2", "-q", "--"]
    command += child("import os; print(os.getpid())")
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        out, _ = process.communicate(timeout=PATIENCE)
    assert int(out) == process.pid


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX signals and a shell")
def test_run_gives_the_command_the_default_sigpipe():
    # Python ignores SIGPIPE, and an ignored signal stays ignored across
    # exec. The command must get the default back, as it has without the
    # wrapper: a shell that sends itself SIGPIPE ends there.
    done = cli("run", "-q", "--cpus", "2", "--", "sh", "-c", "kill -PIPE $$; echo survived")
    assert "survived" not in done.stdout
    assert done.returncode == -13


@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
def test_a_pipeline_under_run_ends_the_way_it_does_without_it():
    script = "yes | head -n 1"
    plain = subprocess.run(["sh", "-c", script], capture_output=True, text=True, timeout=PATIENCE)
    wrapped = cli("run", "-q", "--cpus", "2", "--", "sh", "-c", script)
    assert wrapped.stdout == plain.stdout == "y\n"
    assert wrapped.stderr == plain.stderr == ""
    assert wrapped.returncode == plain.returncode


@pytest.mark.skipif(os.name == "nt", reason="needs the env command")
@pytest.mark.parametrize("locale", [{}, {"LC_ALL": "C.UTF-8"}], ids=["no-locale", "a-locale"])
def test_run_adds_only_the_variables_it_names(locale):
    given = {name: value for name, value in os.environ.items() if name == "PATH" or name.startswith("PYTHON")}
    given.pop("PYTHON_CPU_COUNT", None)
    given.update(locale)

    def names(command):
        done = subprocess.run(
            command, env=given, capture_output=True, text=True, timeout=PATIENCE, check=True
        )
        return {line.split("=", 1)[0] for line in done.stdout.splitlines()}

    # What Python itself adds shows in a program that only starts another one.
    by_python = names(child("import os; os.execvp('env', ['env'])"))
    by_run = names([sys.executable, "-m", "rightthreads", "run", "-q", "--cpus", "2", "--", "env"])
    assert by_run - by_python == {*SET, MARKER, SEARCH_PATH} - set(given)
    assert by_python - set(given) <= {"LC_CTYPE", "__CF_USER_TEXT_ENCODING"}
    if sys.platform.startswith("linux"):
        assert ("LC_CTYPE" in by_python) is (not locale)


def test_run_inside_run_shrinks_its_own_values():
    inner = [sys.executable, "-m", "rightthreads", "run", "--cpus", "1", "-q", "--", *child(PRINT_ENV)]
    done = cli("run", "--cpus", "4", "-q", "--", *inner)
    seen = json.loads(done.stdout)
    assert seen["OMP_NUM_THREADS"] == "1"
    assert seen["PYTHON_CPU_COUNT"] == "1"
    assert seen[MARKER].startswith("1:")


def test_run_inside_run_detects_again_instead_of_trusting_its_own_python_cpu_count():
    # The outer call sets PYTHON_CPU_COUNT. The inner call must not read that
    # back as a count the user chose.
    inner = [sys.executable, "-m", "rightthreads", "count"]
    found_here = int(cli("count").stdout)
    given = found_here + 3  # never the count this machine has
    done = cli("run", "--cpus", str(given), "-q", "--", *inner)
    assert done.stdout.strip() == str(found_here)
    # A PYTHON_CPU_COUNT the user set is still theirs.
    assert cli("count", env={"PYTHON_CPU_COUNT": str(given)}).stdout.strip() == str(given)


def test_a_call_after_an_earlier_one_acts_the_same_way_without_a_limit(clean_env, monkeypatch, capsys):
    # The outer call gave 2 threads, and then the user chose 4 for OpenMP. The
    # variables that call set have to go where a library should follow the 4.
    def whole_machine(cpus=None, *, rounding="up"):
        return Detection(effective=8, decided_by="machine", machine=8)

    for module in (_apply, _cli, _report):
        monkeypatch.setattr(module, "detect", whole_machine)
    names = [name for name in NAMES if name != "PYTHON_CPU_COUNT"]
    clean_env.update(dict.fromkeys(names, "2") | {MARKER: f"2:{','.join(names)}", "OMP_NUM_THREADS": "4"})

    assert main(["env"]) == 0
    comment, *lines = capsys.readouterr().out.splitlines()
    assert comment == (
        "# rightthreads: 8 CPUs (the whole machine, no lower limit found), pools held to 2 by an earlier "
        "rightthreads call. The variables were already set. Would remove 4 variables to follow another "
        "variable. Kept OMP_NUM_THREADS=4 (set by you)."
    )
    assert [line for line in lines if line.startswith("unset ")] == [f"unset {name}" for name in FOLLOWERS]

    assert main(["report", "--json", "--no-libraries"]) == 0
    planned = {row["name"]: row["action"] for row in json.loads(capsys.readouterr().out)["environment"]}
    assert [name for name, action in planned.items() if action == "unset"] == FOLLOWERS

    applied = {change.name: change.action for change in _apply.apply(runtime=False).changes}
    assert applied == planned
    assert not set(FOLLOWERS) & set(os.environ)
    assert os.environ["NUMBA_NUM_THREADS"] == "2"


def test_run_inside_run_says_what_holds_the_pools():
    inner = [sys.executable, "-m", "rightthreads", "run", "--cpus", "8", "--", *child("pass")]
    done = cli("run", "--cpus", "8", "--workers", "4", "-q", "--", *inner)
    assert done.stderr.strip() == (
        "rightthreads: 8 CPUs (the count you gave), pools held to 2 by an earlier rightthreads call. "
        "The variables were already set."
    )
    verbose = [sys.executable, "-m", "rightthreads", "run", "--cpus", "8", "-v", "--", *child("pass")]
    done = cli("run", "--cpus", "8", "--workers", "4", "-q", "--", *verbose)
    assert "Pools held to 2 threads by an earlier rightthreads call. --force, or force=True, ignores" in (
        done.stderr
    )
    # --force is this call's own count again.
    forced = [sys.executable, "-m", "rightthreads", "run", "--cpus", "8", "--force", "--", *child(PRINT_ENV)]
    done = cli("run", "--cpus", "8", "--workers", "4", "-q", "--", *forced)
    assert json.loads(done.stdout)["OMP_NUM_THREADS"] == "8"
    assert done.stderr.strip() == "rightthreads: 8 CPUs (the count you gave). Set 11 variables to 8."


def test_the_same_workers_option_again_inside_is_not_a_second_division():
    inner = [sys.executable, "-m", "rightthreads", "run", "--cpus", "8", "--workers", "4", "-q", "--"]
    done = cli("run", "--cpus", "8", "--workers", "4", "-q", "--", *inner, *child(PRINT_ENV))
    assert json.loads(done.stdout)["OMP_NUM_THREADS"] == "2"


def test_env_prints_export_lines_a_shell_can_eval():
    done = cli("env", "--cpus", "2")
    lines = done.stdout.strip().splitlines()
    assert lines[0] == "# rightthreads: 2 CPUs (the count you gave). Would set 8 variables to 2."
    assert "export OMP_NUM_THREADS=2" in lines
    assert any(line.startswith(f"export {MARKER}=") for line in lines)


@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
def test_env_output_works_in_sh():
    command = f'eval "$({RIGHTTHREADS} env --cpus 3)"; '
    command += 'echo "$OMP_NUM_THREADS $POLARS_MAX_THREADS $MKL_NUM_THREADS"'
    env = dict(base_env(), MKL_NUM_THREADS="7")
    done = subprocess.run(["sh", "-c", command], capture_output=True, text=True, env=env, timeout=PATIENCE)
    assert done.stdout.strip() == "3 3 7"


HOSTILE = "6\necho INJECTED #"


@pytest.mark.skipif(sys.platform == "win32", reason="names are not bytes there")
@pytest.mark.parametrize("name", [b"/caf\xc3\xa9", b"/caf\xe9"], ids=["UTF-8", "not UTF-8"])
@pytest.mark.parametrize("output", ["ascii:strict", "latin-1:strict", "utf-8:strict"])
def test_env_gives_the_shell_a_folder_name_as_it_was(name, output):
    # Standard output has no code for some of these, and another code for others.
    command = f'eval "$({RIGHTTHREADS} env --cpus 2)" && printf "%s\\n" "$PYTHONPATH" "$POLARS_MAX_THREADS"'
    package = base_env().get("PYTHONPATH", "").encode()
    before = os.pathsep.encode().join(filter(None, [package, name]))
    env = {key.encode(): value.encode() for key, value in base_env().items()}
    env.update({b"PYTHONPATH": before, b"PYTHONIOENCODING": output.encode(), b"OMP_NUM_THREADS": b"\xc3\xa9"})
    done = subprocess.run(["sh", "-c", command], capture_output=True, env=env, timeout=PATIENCE)
    assert done.stdout == os.fsencode(JOBLIB_HOOK) + os.pathsep.encode() + before + b"\n2\n"
    assert done.stderr == b""


def test_env_and_report_escape_what_standard_output_has_no_code_for():
    env = {"PYTHONIOENCODING": "ascii", "OMP_NUM_THREADS": "\u0664"}
    exports, text = (
        cli("env", "--cpus", "2", env=env),
        cli("report", "--cpus", "2", "--no-libraries", env=env),
    )
    assert "Kept OMP_NUM_THREADS=\\u0664 (set by you)" in exports.stdout.splitlines()[0]
    assert "OMP_NUM_THREADS           \\u0664  kept: set by you" in text.stdout
    assert (exports.returncode, text.returncode) == (0, 0)


def test_env_output_is_one_comment_then_export_and_unset_lines_whatever_a_variable_holds():
    done = cli("env", "--cpus", "2", env={"OMP_NUM_THREADS": HOSTILE, "MKL_NUM_THREADS": "$(echo INJECTED)"})
    lines = done.stdout.splitlines()
    assert lines[0] == (
        "# rightthreads: 2 CPUs (the count you gave). Would set 10 variables to 2. "
        "Kept OMP_NUM_THREADS=6?echo INJECTED #, MKL_NUM_THREADS=$(echo INJECTED) (set by you)."
    )
    assert all(line.startswith("export ") for line in lines[1:])
    # Ten variables, PYTHONPATH and the marker. No library can take a count from
    # the value of OMP_NUM_THREADS, so none is left to follow it.
    assert len(lines) == 1 + 10 + 1 + 1


@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
def test_env_output_cannot_carry_a_command_into_eval():
    command = f'eval "$({RIGHTTHREADS} env --cpus 2)"; echo "threads=$POLARS_MAX_THREADS"'
    env = dict(base_env(), OMP_NUM_THREADS=HOSTILE, MKL_NUM_THREADS="$(echo INJECTED)")
    done = subprocess.run(["sh", "-c", command], capture_output=True, text=True, env=env, timeout=PATIENCE)
    assert done.stdout == "threads=2\n"
    assert done.stderr == ""


def test_env_output_stays_one_comment_whatever_a_warning_holds(monkeypatch, capsys, clean_env):
    # A mount point is part of some warnings, and its name may hold a line break.
    found = Detection(effective=2, decided_by="quota", machine=8, quota=2.0, warnings=("a\necho INJECTED",))
    monkeypatch.setattr(_cli, "detect", lambda *args, **kwargs: found)
    assert main(["env"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "Warning: a?echo INJECTED" in lines[0]
    assert all(line.startswith("export ") for line in lines[1:])


@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
def test_env_removes_a_variable_that_should_now_follow_one_you_set():
    command = (
        f'eval "$({RIGHTTHREADS} env --cpus 4)"; export OMP_NUM_THREADS=3; '
        f'eval "$({RIGHTTHREADS} env --cpus 4)"; '
        'echo "${OPENBLAS_NUM_THREADS-unset} ${MKL_NUM_THREADS-unset} $OMP_NUM_THREADS $NUMBA_NUM_THREADS"'
    )
    done = subprocess.run(
        ["sh", "-c", command], capture_output=True, text=True, env=base_env(), timeout=PATIENCE
    )
    assert done.stdout.strip() == "unset unset 3 4"


def test_env_removes_the_marker_when_nothing_is_managed_any_more():
    # Everything is the user's now, apart from one follower an earlier call set.
    env = dict.fromkeys(NAMES, "3") | {"OPENBLAS_NUM_THREADS": "4", MARKER: "4:OPENBLAS_NUM_THREADS"}
    lines = cli("env", "--cpus", "4", env=env).stdout.splitlines()
    assert lines[0].startswith(
        "# rightthreads: 4 CPUs (the count you gave). Would remove OPENBLAS_NUM_THREADS"
    )
    assert lines[1:] == ["unset OPENBLAS_NUM_THREADS", f"unset {MARKER}"]


@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
@pytest.mark.parametrize("arguments", ["env --cpus 2", "count --cpus 2", "report --cpus 2 --no-libraries"])
def test_a_command_with_its_standard_output_closed_says_nothing(arguments):
    command = ["sh", "-c", f"{RIGHTTHREADS} {arguments} >&-"]
    done = subprocess.run(command, capture_output=True, text=True, env=base_env(), timeout=PATIENCE)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")


@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX shell")
@pytest.mark.parametrize(
    "arguments", ["env --cpus 2", "count --cpus 2", "report --cpus 2 --no-libraries", "--help", "--version"]
)
def test_a_reader_that_has_gone_ends_the_command_quietly(arguments):
    # As in `rightthreads report | head -n 1`: no traceback, and a status that says so.
    command = f'{{ sleep 0.5; {RIGHTTHREADS} {arguments}; echo "status=$?" >&2; }} | true'
    done = subprocess.run(
        ["sh", "-c", command], capture_output=True, text=True, env=base_env(), timeout=PATIENCE
    )
    assert done.stderr == "status=1\n"


def test_env_has_no_line_for_a_variable_you_set():
    lines = cli("env", "--cpus", "2", env=dict.fromkeys(NAMES, "3")).stdout.splitlines()
    assert [line[:2] for line in lines] == ["# "]


def test_env_and_report_take_workers():
    alone = cli("env", "--cpus", "4", "--workers", "1").stdout.strip().splitlines()
    assert "export OMP_NUM_THREADS=4" in alone
    lines = cli("env", "--cpus", "4", "--workers", "2").stdout.strip().splitlines()
    assert lines[0].endswith("shared by 2 workers. Would set 11 variables to 2 and PYTHON_CPU_COUNT to 4.")
    assert "export OMP_NUM_THREADS=2" in lines
    assert "export PYTHON_CPU_COUNT=4" in lines
    data = json.loads(cli("report", "--cpus", "4", "--workers", "2", "--json", "--no-libraries").stdout)
    assert (data["cpus"], data["workers"], data["threads"]) == (4, 2, 2)
    assert {row["after"] for row in data["environment"]} == {"2", "4"}  # none is left unset
    text = cli("report", "--cpus", "4", "--workers", "2", "--no-libraries").stdout
    assert "Shared by 2 worker processes: 2 threads for each pool" in text


def test_env_prints_only_a_comment_when_there_is_nothing_to_set():
    if limit_found():
        pytest.skip("this machine has a CPU limit")
    lines = cli("env").stdout.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("# rightthreads: ")
    assert lines[0].endswith("Nothing changed.")


def test_report_json_without_libraries():
    done = cli("report", "--cpus", "2", "--json", "--no-libraries", env={"MKL_NUM_THREADS": "9"})
    data = json.loads(done.stdout)
    assert data["version"] == __version__
    assert data["cpus"] == 2
    assert data["detection"]["decided_by"] == "cpus"
    actions = {item["name"]: item["action"] for item in data["environment"]}
    assert actions["MKL_NUM_THREADS"] == "kept"
    assert actions["OMP_NUM_THREADS"] == "set"
    assert data["libraries"] == []


def test_report_text():
    done = cli("report", "--cpus", "2", "--no-libraries")
    assert done.returncode == 0
    assert done.stdout.startswith(f"rightthreads {__version__}\n\nDetected\n  machine")
    assert "Usable: 2 CPUs (the count you gave)" in done.stdout
    assert "OMP_NUM_THREADS           2  set" in done.stdout
    assert "Libraries" not in done.stdout


def test_report_reads_real_libraries():
    pytest.importorskip("numexpr")
    # The command gives each library two minutes. On a busy machine that can be too little.
    code = f"""
import functools
from rightthreads import _cli
_cli.report = functools.partial(_cli.report, timeout={PATIENCE})
_cli.main(["report", "--cpus", "2", "--json"])
"""
    done = subprocess.run(child(code), capture_output=True, text=True, env=base_env(), timeout=PATIENCE)
    data = json.loads(done.stdout)
    rows = {(row["library"], row["pool"]): row for row in data["libraries"]}
    numexpr = rows[("numexpr", "threads")]
    assert numexpr["threads_with_rightthreads"] == 2
    assert numexpr["threads_now"] >= 1


def test_real_numexpr_is_given_a_count_it_accepts():
    # Asked for more than its maximum of 64, numexpr 2.14 prints an error and
    # runs on one thread. Under a larger limit it must get 64 and say nothing.
    pytest.importorskip("numexpr")
    code = "import numexpr; print(numexpr.utils.get_num_threads())"
    done = cli("run", "-q", "--cpus", "96", "--", *child(code))
    assert done.stdout.strip() == "64"
    assert done.stderr == ""
    # What numexpr does when it is handed the same count without the cap.
    env = dict(base_env(), NUMEXPR_NUM_THREADS="96")
    alone = subprocess.run(child(code), capture_output=True, text=True, env=env, timeout=PATIENCE)
    assert alone.stdout.strip() == "1"
    assert "NUMEXPR_MAX_THREADS" in alone.stderr


def test_real_numbas_count_is_also_the_most_it_accepts():
    # The README names this, with --skip as the way around it.
    if importlib.util.find_spec("numba") is None:
        pytest.skip("numba is not installed")
    if len(os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else range(os.cpu_count() or 1)) < 3:
        pytest.skip("numba starts fewer than 3 threads here")
    code = "import numba; numba.set_num_threads(3); print(numba.get_num_threads())"
    done = cli("run", "-q", "--cpus", "2", "--", *child(code))
    assert "ValueError: The number of threads must be between 1 and 2" in done.stderr
    skipped = cli("run", "-q", "--cpus", "2", "--skip", "NUMBA_NUM_THREADS", "--", *child(code))
    assert (skipped.stdout, skipped.returncode) == ("3\n", 0)


def test_main_can_be_called_directly(capsys):
    assert main(["count", "--cpus", "4"]) == 0
    assert capsys.readouterr().out.strip() == "4"
    assert main([]) == 2
