"""joblib gives each of its workers a share of the CPUs when rightthreads has set the counts.

Most tests use a stand-in for joblib, so they know how many CPUs it counts and
run where joblib is not installed. The last ones use the real library.
"""

from __future__ import annotations

import ast
import io
import json
import os
import shutil
import subprocess
import sys
import tokenize
import types
from pathlib import Path

import pytest

from rightthreads import VARIABLES
from rightthreads._env import JOBLIB_HOOK, MARKER, SEARCH_PATH
from rightthreads._joblib_hook import sitecustomize

# Seconds before a test gives up on a process. Only a guard, so a busy machine has all the time it needs.
PATIENCE = 600

NAMES = [var.name for var in VARIABLES]
# joblib gives its workers these, and the hook the other ones.
JOBLIBS = [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
]
THREADS = [name for name in dict.fromkeys([*NAMES, *JOBLIBS]) if name != "PYTHON_CPU_COUNT"]
# Those that a plain call sets.
OWN = [var.name for var in VARIABLES if "OMP_NUM_THREADS" not in var.follows and var.counts == "threads"]

# The contract of joblib 0.14 to 1.6 that the hook relies on, on a machine with 8 CPUs.
STAND_IN = f'''
import os

def cpu_count():
    return int(os.environ.get("LOKY_MAX_CPU_COUNT", 8))

class ParallelBackendBase:
    MAX_NUM_THREADS_VARS = {JOBLIBS}

    def __init__(self, inner_max_num_threads=None):
        self.inner_max_num_threads = inner_max_num_threads

    def _prepare_worker_env(self, n_jobs):
        """What the workers get."""
        share = max(cpu_count() // n_jobs, 1)
        env = {{}}
        for name in self.MAX_NUM_THREADS_VARS:
            told = self.inner_max_num_threads
            env[name] = str(os.environ.get(name, share) if told is None else told)
        env["ENABLE_IPC"] = "1"
        return env

class LokyBackend(ParallelBackendBase):
    pass
'''

IMPORT = "from joblib._parallel_backends import LokyBackend\n"
PREPARE = "import json; print(json.dumps(LokyBackend({told})._prepare_worker_env(n_jobs={jobs})))\n"


@pytest.fixture
def library(tmp_path) -> Path:
    """A folder with the stand-in for joblib."""
    package = tmp_path / "library" / "joblib"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "_parallel_backends.py").write_text(STAND_IN)
    return package.parent


def python(*args: str, path=(), env=None) -> subprocess.CompletedProcess:
    """Start Python with these folders on PYTHONPATH, and none of the thread variables but the given ones."""
    base = {k: v for k, v in os.environ.items() if k not in THREADS and not k.startswith("RIGHTTHREADS_")}
    base.pop("PYTHON_CPU_COUNT", None)
    folders = [*map(str, path), *filter(None, [base.pop(SEARCH_PATH, None)])]
    if folders:
        base[SEARCH_PATH] = os.pathsep.join(folders)
    base.update(env or {})
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, env=base, timeout=PATIENCE)


def run(library, code, *options, env=None) -> dict[str, str]:
    """What the last line of the program holds, when `rightthreads run` starts it."""
    command = ["-m", "rightthreads", "run", "-q", *(options or ["--cpus", "4"]), "--", sys.executable]
    done = python(*command, "-c", code, path=[library], env=env)
    assert (done.returncode, done.stderr) == (0, "")
    return json.loads(done.stdout.splitlines()[-1])


def thread_counts(prepared) -> dict[str, str]:
    return {name: value for name, value in prepared.items() if name in THREADS}


# --- the counts a worker gets ------------------------------------------------


@pytest.mark.parametrize(("jobs", "share"), [(1, "4"), (2, "2"), (3, "1"), (4, "1"), (50, "1")])
def test_a_worker_gets_its_share_in_every_variable(library, jobs, share):
    prepared = run(library, IMPORT + PREPARE.format(told="", jobs=jobs))
    # joblib counts 8 CPUs, and rightthreads was told of 4.
    assert thread_counts(prepared) == dict.fromkeys(THREADS, share)
    assert prepared["ENABLE_IPC"] == "1"
    # A worker can use as many CPUs as before.
    assert "PYTHON_CPU_COUNT" not in prepared


def test_a_worker_gets_what_joblib_gives_it_alone(library):
    code = IMPORT + PREPARE.format(told="", jobs=3)
    alone = json.loads(python("-c", code, path=[library]).stdout)
    assert alone["OMP_NUM_THREADS"] == "2"
    with_it = run(library, code, "--cpus", "8")
    assert {name: with_it[name] for name in alone} == alone


def test_joblib_may_count_fewer_cpus(library):
    # LOKY_MAX_CPU_COUNT is joblib's own limit.
    prepared = run(library, IMPORT + PREPARE.format(told="", jobs=2), env={"LOKY_MAX_CPU_COUNT": "2"})
    assert thread_counts(prepared) == dict.fromkeys(THREADS, "1")


def test_a_count_of_yours_is_handed_on_as_it_is(library):
    mine = {"OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "7"}
    code = IMPORT + PREPARE.format(told="", jobs=2)
    prepared = run(library, code, env=mine)
    assert {name: prepared[name] for name in mine} == mine
    assert {prepared[name] for name in THREADS if name not in mine} == {"2"}
    # Also one that the program sets itself.
    prepared = run(library, "import os; os.environ['OMP_NUM_THREADS'] = '3'\n" + code)
    assert (prepared["OMP_NUM_THREADS"], prepared["NUMBA_NUM_THREADS"]) == ("3", "2")


@pytest.mark.parametrize(("told", "others"), [(1, "1"), (3, "3"), (6, "4")])
def test_a_number_given_to_joblib_is_used(library, told, others):
    prepared = run(library, IMPORT + PREPARE.format(told=told, jobs=2))
    assert {prepared[name] for name in JOBLIBS} == {str(told)}
    # In the variables that joblib does not know it only lowers the count.
    assert {prepared[name] for name in OWN if name not in JOBLIBS} == {others}
    # joblib in the worker divides no more CPUs than there are.
    groups = [group.split(":") for group in prepared[MARKER].split(";")]
    assert [count for count, names in groups if "cpus" in names.split(",")] == [others]
    # The number is the user's, so a later call must not take it for one of its own.
    assert not any(name in prepared[MARKER] for name in JOBLIBS)


def test_with_workers_given_the_counts_are_not_divided_again(library):
    code = IMPORT + PREPARE.format(told="", jobs=4)
    options = ["--cpus", "8", "--workers", "4"]
    assert run(library, code, *options)["OMP_NUM_THREADS"] == "2"
    # The hook is there when a plain call came first.
    inner = f"import sys, os; os.execv(sys.executable, [sys.executable, '-m', 'rightthreads', 'run', '-q', \
{', '.join(map(repr, options))}, '--', sys.executable, '-c', {code!r}])"
    prepared = run(library, inner, "--cpus", "8")
    assert thread_counts(prepared) == dict.fromkeys(THREADS, "2")


# PYTHON_CPU_COUNT is not among the counts of rightthreads when you have set it, and not where
# the count is the whole machine.
@pytest.mark.parametrize("mine", [{}, {"PYTHON_CPU_COUNT": "8"}], ids=["set-by-rightthreads", "set-by-you"])
def test_a_plain_call_after_one_with_workers_divides_the_cpus(library, mine):
    # The counts are one worker's share already, and the marker says of how many CPUs.
    code = "import rightthreads; rightthreads.apply(cpus=8)\n" + IMPORT + PREPARE
    first = "import rightthreads; rightthreads.apply(cpus=8, workers=4)\n"
    for jobs, share in ((4, "2"), (8, "1")):
        program = code.format(told="", jobs=jobs)
        prepared = run(library, program, "--cpus", "8", "--workers", "4", env=mine)
        assert thread_counts(prepared) == dict.fromkeys(THREADS, share)
        done = python("-c", first + program, path=[library], env=mine)
        assert thread_counts(json.loads(done.stdout)) == dict.fromkeys(THREADS, share)


@pytest.mark.parametrize("broken", ["", "junk;x:cpus;:;-1:MKL_NUM_THREADS;"])
def test_a_marker_without_the_cpus_has_the_largest_count_divided(library, broken):
    # As version 0.1.0 wrote it, and as plan_env and apply_plan do on their own.
    marker = f"{broken}2:{','.join(OWN)};8:PYTHON_CPU_COUNT"
    env = {**dict.fromkeys(OWN, "2"), "PYTHON_CPU_COUNT": "8", MARKER: marker}
    for jobs, share in ((4, "2"), (8, "1")):
        code = IMPORT + PREPARE.format(told="", jobs=jobs)
        done = python("-c", code, path=[JOBLIB_HOOK, library], env=env)
        assert thread_counts(json.loads(done.stdout)) == dict.fromkeys(THREADS, share)


def test_a_call_in_a_worker_keeps_its_share(library):
    code = f"""{IMPORT}
import os, subprocess, sys
env = {{**os.environ, **LokyBackend()._prepare_worker_env(n_jobs=2)}}
call = "import json, rightthreads; print(json.dumps(rightthreads.apply(cpus=4).as_dict()))"
subprocess.run([sys.executable, "-c", call], env=env, check=True)
"""
    result = run(library, code)
    assert (result["threads"], result["earlier"]) == (2, 2)
    rows = {row["name"]: (row["action"], row["after"]) for row in result["changes"]}
    assert {rows[name] for name in OWN} == {("same", "2")}
    assert rows["PYTHON_CPU_COUNT"] == ("same", "4")


@pytest.mark.parametrize(("jobs", "share"), [(1, "2"), (2, "1")])
def test_a_worker_divides_no_more_than_its_share(library, jobs, share):
    again = f"import os; os.environ.update(LokyBackend()._prepare_worker_env(n_jobs=4))\n{PREPARE}"
    prepared = run(library, IMPORT + again.format(told="", jobs=jobs), "--cpus", "8")
    assert {prepared[name] for name in OWN} == {share}
    # joblib filled in the others for the worker, and hands them on as they are.
    assert {prepared[name] for name in THREADS if name not in OWN} == {"2"}


# --- where the hook acts, and where it does not ------------------------------


def test_skipping_the_search_path_leaves_joblib_as_it_is(library):
    code = IMPORT + PREPARE.format(told="", jobs=4)
    prepared = run(library, code, "--cpus", "4", "--skip", SEARCH_PATH)
    assert (prepared["OMP_NUM_THREADS"], prepared["MKL_NUM_THREADS"]) == ("4", "2")
    assert MARKER not in prepared
    code = f"import rightthreads; rightthreads.apply(cpus=4, skip={SEARCH_PATH!r})\n{code}"
    prepared = json.loads(python("-c", code, path=[library]).stdout)
    assert (prepared["OMP_NUM_THREADS"], prepared["MKL_NUM_THREADS"]) == ("4", "2")


@pytest.mark.parametrize("flag", ["-I", "-E", "-S"])
def test_a_python_that_does_not_run_the_hook_starts_as_usual(library, flag):
    find = f"import sys; sys.path.insert(0, {str(library)!r})\n"
    command = [sys.executable, flag, "-c", find + IMPORT + PREPARE.format(told="", jobs=4)]
    done = python("-m", "rightthreads", "run", "-q", "--cpus", "4", "--", *command)
    assert (done.returncode, done.stderr) == (0, "")
    assert json.loads(done.stdout)["OMP_NUM_THREADS"] == "4"


APPLY = "import rightthreads; rightthreads.apply(cpus=4)\n"
# What the hook left behind in the program.
LOOK = """
import json, sys
module = sys.modules.get("sitecustomize")
print(json.dumps({
    "hidden": getattr(sys, "hidden_ones", []),
    "module": getattr(module, "__file__", None),
    "path": sys.path,
    "finders": sum(type(finder).__name__ == "_JoblibFinder" for finder in sys.meta_path),
}))
"""


@pytest.mark.parametrize(
    ("code", "finders"),
    [(APPLY + IMPORT, 1), (IMPORT + APPLY, 0), (APPLY + IMPORT + APPLY, 1), (2 * (IMPORT + APPLY), 0)],
)
def test_apply_reaches_joblib_before_and_after_its_import(library, code, finders):
    done = python("-c", code + PREPARE.format(told="", jobs=2) + LOOK, path=[library])
    assert (done.returncode, done.stderr) == (0, "")
    prepared, look = map(json.loads, done.stdout.splitlines())
    assert thread_counts(prepared) == dict.fromkeys(THREADS, "2")
    assert look["finders"] == finders


def test_calling_apply_again_adds_nothing():
    done = python("-c", APPLY + APPLY + LOOK)
    assert json.loads(done.stdout)["finders"] == 1
    joblib = types.ModuleType("joblib._parallel_backends")
    exec(STAND_IN, joblib.__dict__)
    sitecustomize._wrap(joblib)
    wrapped = joblib.LokyBackend._prepare_worker_env
    sitecustomize._wrap(joblib)
    assert joblib.LokyBackend._prepare_worker_env is wrapped
    assert wrapped.__doc__ == "What the workers get."


def test_apply_reaches_a_python_program_it_starts(library):
    code = IMPORT + PREPARE.format(told="", jobs=2)
    start = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {code!r}], check=True)"
    done = python("-c", APPLY + start, path=[library])
    assert thread_counts(json.loads(done.stdout)) == dict.fromkeys(THREADS, "2")


def test_apply_leaves_joblib_alone_with_workers_given_and_without_a_count(library):
    for call in ("cpus=8, workers=2", "cpus=4, skip='PYTHONPATH'"):
        done = python("-c", f"import rightthreads; rightthreads.apply({call})\n{LOOK}")
        assert json.loads(done.stdout)["finders"] == 0


def test_apply_survives_a_stand_in_that_answers_anything():
    # As the mocks that a documentation build puts in the place of a library.
    code = """
import sys
from unittest.mock import MagicMock
sys.modules["joblib"] = sys.modules["joblib._parallel_backends"] = MagicMock()
import rightthreads
print(rightthreads.apply(cpus=4).applied)
"""
    done = python("-c", code)
    assert (done.stdout.strip(), done.stderr) == ("True", "")


@pytest.mark.parametrize(
    ("other", "expected"),
    [
        ("class LokyBackend:\n    def _prepare_worker_env(self, n_jobs): return 'as it was'", "as it was"),
        (STAND_IN.replace("return env", "return None"), None),
        (STAND_IN.replace("def cpu_count", "def another_name").replace("cpu_count()", "8"), "as it was"),
        (STAND_IN.replace("MAX_NUM_THREADS_VARS", "OTHER_NAME"), "as it was"),
        (STAND_IN.replace("self.inner_max_num_threads", "self.another"), "as it was"),
    ],
    ids=["no-such-class", "another-result", "no-cpu-count", "no-list", "no-number"],
)
def test_a_joblib_that_works_in_another_way_is_not_disturbed(library, other, expected):
    (library / "joblib" / "_parallel_backends.py").write_text(other)
    prepared = run(library, IMPORT + PREPARE.format(told="", jobs=2))
    if isinstance(prepared, dict):
        assert (prepared["OMP_NUM_THREADS"], prepared["MKL_NUM_THREADS"], expected) == ("4", "4", "as it was")
    else:
        assert prepared == expected


def test_a_later_joblib_may_give_the_method_more_arguments(library):
    module = library / "joblib" / "_parallel_backends.py"
    module.write_text(STAND_IN.replace("(self, n_jobs):", "(self, n_jobs, more=None, *, extra=None):"))
    call = "import json; print(json.dumps(LokyBackend()._prepare_worker_env(2, 'more', extra='extra')))"
    assert run(library, IMPORT + call)["OMP_NUM_THREADS"] == "2"


def test_the_import_of_joblib_can_fail_and_be_tried_again(library):
    module = library / "joblib" / "_parallel_backends.py"
    module.write_text("import os\nif os.environ.pop('FAIL', None): raise ImportError('not yet')\n" + STAND_IN)
    code = """
import importlib.util
try:
    import joblib._parallel_backends
except ImportError as error:
    assert str(error) == "not yet"
assert importlib.util.find_spec("joblib._parallel_backends") is not None
"""
    prepared = run(library, code + IMPORT + PREPARE.format(told="", jobs=2), env={"FAIL": "1"})
    assert prepared["OMP_NUM_THREADS"] == "2"


def test_joblib_in_a_zip_file_is_reached(library, tmp_path):
    # There one loader serves every module of a folder.
    for name in ("before", "after"):
        (library / "joblib" / f"{name}.py").write_text(f"name = {name!r}\n")
    archive = shutil.make_archive(str(tmp_path / "archive"), "zip", library)
    shutil.rmtree(library)
    code = """
import importlib.util
assert importlib.util.find_spec("joblib._parallel_backends") is not None
import joblib.before
"""
    last = PREPARE.format(told="", jobs=2) + "import joblib.after; assert joblib.after.name == 'after'\n"
    prepared = run(archive, code + IMPORT + last)
    assert thread_counts(prepared) == dict.fromkeys(THREADS, "2")


# An import hook of another tool, which puts its own loader around the one that was found.
OTHER_TOOL = """
import importlib.util, sys

class Loader:
    {loader}
    def exec_module(self, module):
        self.loader.exec_module(module)
        done.append(module.__name__)

class Finder:
    asking = False
    def find_spec(self, name, path=None, target=None):
        if name != "joblib._parallel_backends" or self.asking:
            return None
        {ask}
        spec.loader = Loader(spec.loader)
        return spec

done = []
sys.meta_path.insert({place}, Finder())
"""
# It has Python search again and keeps out of that, or asks the others itself.
ASKS = {
    "python": "self.asking = True; spec = importlib.util.find_spec(name); self.asking = False",
    "others": "others = (finder.find_spec(name, path) for finder in sys.meta_path if finder is not self); "
    "spec = next(filter(None, others))",
}
# One that nobody can change, and one that hands on what is assigned to it, as a proxy of wrapt does.
LOADERS = {
    "fixed": """
    __slots__ = ("loader",)
    def __init__(self, loader): self.loader = loader
    def create_module(self, spec): return None
""",
    "proxy": """
    def __init__(self, loader): self.__dict__["loader"] = loader
    def __getattr__(self, name): return getattr(self.loader, name)
    def __setattr__(self, name, value): setattr(self.loader, name, value)
""",
    # And one that changes a method of the loader it found, as ddtrace does.
    "meddler": """
    def __init__(self, loader):
        self.loader, get_code = loader, loader.get_code
        loader.get_code = lambda name: done.append("code of " + name) or get_code(name)
    def create_module(self, spec): return None
""",
}


@pytest.mark.parametrize("place", [0, 1], ids=["in-front", "behind"])
@pytest.mark.parametrize("loader", LOADERS.values(), ids=LOADERS)
@pytest.mark.parametrize("ask", ASKS.values(), ids=ASKS)
def test_the_hook_works_beside_the_import_hook_of_another_tool(library, ask, loader, place):
    tool = OTHER_TOOL.format(ask=ask, loader=loader, place=place)
    prepared = run(library, tool + IMPORT + PREPARE.format(told="", jobs=2))
    assert thread_counts(prepared) == dict.fromkeys(THREADS, "2")
    # The other tool runs once, and the module has the loader it has without the hook.
    look = """
import json, joblib._parallel_backends as module
names = [type(loader).__name__ for loader in (module.__loader__, module.__spec__.loader)]
print(json.dumps([done, *names]))
"""
    alone = run(library, tool + look, "--cpus", "4", "--skip", SEARCH_PATH)
    code = ["code of joblib._parallel_backends"] if "get_code" in loader else []
    assert alone == [[*code, "joblib._parallel_backends"], "Loader", "Loader"]
    assert run(library, tool + look) == alone


def test_the_module_keeps_the_loader_it_was_found_with(library):
    # inspect and importlib.resources look at it.
    code = """
import importlib.util, inspect, json
import joblib._parallel_backends as module
names = [type(loader).__name__ for loader in (module.__loader__, module.__spec__.loader)]
print(json.dumps([*names, inspect.getsource(module.LokyBackend)]))
"""
    source = "class LokyBackend(ParallelBackendBase):\n    pass\n"
    assert run(library, code) == ["SourceFileLoader", "SourceFileLoader", source]


def test_a_program_can_use_the_loader_that_it_finds(library):
    code = """
import copy, importlib.util, json, types
spec = importlib.util.find_spec("joblib._parallel_backends")
assert copy.copy(spec.loader).get_filename(spec.name) == spec.origin
run, ran = spec.loader.exec_module, []
spec.loader.exec_module = lambda module: ran.append(module) or run(module)
module = types.ModuleType(spec.name)
spec.loader.exec_module(module)
assert ran == [module]
LokyBackend = module.LokyBackend
"""
    prepared = run(library, code + PREPARE.format(told="", jobs=2))
    assert thread_counts(prepared) == dict.fromkeys(THREADS, "2")


def test_a_loader_in_the_way_of_python_2_is_left_alone(monkeypatch):
    finder, loader = sitecustomize._JoblibFinder(), types.SimpleNamespace(load_module=None)
    other = types.SimpleNamespace(find_spec=lambda *args: types.SimpleNamespace(loader=loader))
    monkeypatch.setattr(sys, "meta_path", [finder, other])
    assert finder.find_spec("joblib._parallel_backends").loader is loader


@pytest.mark.parametrize("served", ["joblib._parallel_backends", "another_module"])
def test_an_import_hook_without_find_spec_is_asked_as_python_does(library, served):
    # Python 3.11 and older ask such a finder in the way of Python 2, and later ones pass it over.
    code = f"""
import sys, types

class LokyBackend:
    def _prepare_worker_env(self, n_jobs): return "its own"

class Old:
    def find_module(self, name, path=None):
        return self if name == {served!r} else None
    def load_module(self, name):
        sys.modules[name] = types.SimpleNamespace(LokyBackend=LokyBackend)
        return sys.modules[name]

sys.meta_path.insert(1, Old())
"""
    prepared = run(library, code + IMPORT + PREPARE.format(told="", jobs=2))
    if served == "joblib._parallel_backends" and sys.version_info < (3, 12):
        assert prepared == "its own"
    else:
        assert thread_counts(prepared) == dict.fromkeys(THREADS, "2")


@pytest.mark.parametrize("again", ["del sys.modules[name]", "importlib.reload(sys.modules[name])"])
def test_joblib_can_be_imported_a_second_time(library, again):
    code = f"import importlib, sys; name = 'joblib._parallel_backends'\n{again}\n"
    prepared = run(library, IMPORT + code + IMPORT + PREPARE.format(told="", jobs=2))
    assert prepared["OMP_NUM_THREADS"] == "2"


def test_a_missing_joblib_gives_the_usual_error(tmp_path):
    (tmp_path / "joblib").mkdir()
    (tmp_path / "joblib" / "__init__.py").write_text("")
    code = """
import json
try:
    import joblib._parallel_backends
except ModuleNotFoundError as error:
    print(json.dumps([error.name, str(error)]))
"""
    name = "joblib._parallel_backends"
    assert run(tmp_path, code) == [name, f"No module named {name!r}"]


# --- beside a sitecustomize of the user's ------------------------------------

HIDDEN = "import sys\nsys.hidden_ones = getattr(sys, 'hidden_ones', []) + [__file__]\n"
MARKED = {MARKER: "2:OMP_NUM_THREADS", "OMP_NUM_THREADS": "2"}


@pytest.fixture
def hidden(tmp_path) -> Path:
    """A folder with a sitecustomize.py that the hook's own one hides."""
    folder = tmp_path / "hidden"
    folder.mkdir()
    (folder / "sitecustomize.py").write_text(HIDDEN)
    return folder


def test_a_hidden_sitecustomize_still_runs_once(hidden):
    alone = json.loads(python("-c", LOOK, path=[hidden]).stdout)
    done = python("-c", LOOK, path=[JOBLIB_HOOK, hidden], env=MARKED)
    assert done.stderr == ""
    # The program sees what it would see without rightthreads, sys.path included.
    file = str(hidden / "sitecustomize.py")
    assert (alone["hidden"], alone["module"], alone["finders"]) == ([file], file, 0)
    assert json.loads(done.stdout) == {**alone, "finders": 1}


def test_without_a_count_of_rightthreads_the_hook_only_hands_on(hidden):
    alone, behind = (python("-c", LOOK, path=path).stdout for path in ([hidden], [JOBLIB_HOOK, hidden]))
    assert json.loads(behind) == json.loads(alone)


@pytest.mark.parametrize(
    "trouble",
    [
        "raise RuntimeError('broken')",
        "import a_module_that_is_missing",
        "raise SystemExit(3)",
        "this is no Python",
    ],
)
def test_an_error_in_a_hidden_sitecustomize_shows_as_it_does_alone(hidden, trouble):
    (hidden / "sitecustomize.py").write_text(HIDDEN + trouble + "\n")
    alone = python("-c", "print('started')", path=[hidden])
    behind = python("-c", "print('started')", path=[JOBLIB_HOOK, hidden], env=MARKED)
    assert (behind.returncode, behind.stdout) == (alone.returncode, alone.stdout)
    # A traceback has the lines of the hook in it too.
    assert behind.stderr.splitlines()[-1:] == alone.stderr.splitlines()[-1:]


def test_two_copies_of_the_hook_hand_on_to_each_other(library, hidden, tmp_path):
    # As with one rightthreads in an environment of its own and one beside the program.
    copy = tmp_path / "copy"
    shutil.copytree(JOBLIB_HOOK, copy, ignore=shutil.ignore_patterns("__pycache__"))
    alone, behind = (
        json.loads(python("-c", LOOK, path=path, env=MARKED).stdout)
        for path in ([hidden], [JOBLIB_HOOK, copy, hidden])
    )
    assert behind == {**alone, "finders": 2}
    code = IMPORT + PREPARE.format(told="", jobs=2)
    env = {**dict.fromkeys(OWN, "4"), MARKER: f"4:{','.join(OWN)}"}
    done = python("-c", code, path=[copy, JOBLIB_HOOK, library], env=env)
    assert thread_counts(json.loads(done.stdout)) == dict.fromkeys(THREADS, "2")


# How start-up files of other tools hand on to the next one.
WRAPPERS = {
    # The way of ddtrace-run.
    "imports-it": """
index = sys.path.index(folder)
del sys.path[index]
own = sys.modules.pop("sitecustomize")
try:
    import sitecustomize
except ImportError:
    sys.modules["sitecustomize"] = own
sys.path.insert(index, folder)
""",
    # The way of PDM for a project with __pypackages__. The next one has no entry in sys.modules.
    "runs-it-without-an-entry": """
sys.path.remove(folder)
own = sys.modules.pop("sitecustomize")
spec = importlib.util.find_spec("sitecustomize")
if spec is not None:
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
assert sys.modules.get("sitecustomize", own) is not None
sys.modules["sitecustomize"] = own
""",
    # The folder stays on sys.path, where a search from its start finds this file again.
    "searches-a-copy-of-the-path": """
spec = PathFinder.find_spec("sitecustomize", [entry for entry in sys.path if entry != folder])
if spec is not None:
    sys.modules["sitecustomize"] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
""",
}


@pytest.fixture
def wrapper(tmp_path, request) -> Path:
    """A folder with a sitecustomize.py that hands on in one of these ways."""
    folder = tmp_path / "wrapper"
    folder.mkdir()
    start = "import importlib.util, os\nfrom importlib.machinery import PathFinder\n"
    code = f"{HIDDEN}{start}folder = os.path.dirname(__file__)\n{WRAPPERS[request.param]}"
    (folder / "sitecustomize.py").write_text(code)
    return folder


@pytest.mark.parametrize("wrapper", WRAPPERS, indirect=True)
@pytest.mark.parametrize("last", [True, False], ids=["with-a-hidden-one", "without"])
def test_a_wrapper_in_front_of_the_hook_hands_on_to_it(library, hidden, wrapper, last):
    behind = [hidden] if last else []
    alone = python("-c", LOOK, path=[wrapper, *behind], env=MARKED)
    done = python("-c", LOOK, path=[wrapper, JOBLIB_HOOK, *behind], env=MARKED)
    assert (alone.stderr, done.stderr) == ("", "")
    seen, with_it = json.loads(alone.stdout), json.loads(done.stdout)
    assert seen["hidden"] == [str(folder / "sitecustomize.py") for folder in (wrapper, *behind)]
    if not last:  # The hook itself can be the module of this name then.
        seen["module"] = with_it["module"]
    assert with_it == {**seen, "finders": 1}

    env = {**dict.fromkeys(OWN, "4"), MARKER: f"4:{','.join(OWN)}"}
    code = IMPORT + PREPARE.format(told="", jobs=2)
    done = python("-c", code, path=[wrapper, JOBLIB_HOOK, *behind, library], env=env)
    assert thread_counts(json.loads(done.stdout)) == dict.fromkeys(THREADS, "2")


@pytest.mark.parametrize("wrapper", ["searches-a-copy-of-the-path"], indirect=True)
@pytest.mark.parametrize("wrapped", [False, True], ids=["alone", "with-a-wrapper"])
def test_a_hidden_sitecustomize_finds_what_is_in_front(hidden, wrapper, tmp_path, wrapped):
    # As after PYTHONPATH=/app:$PYTHONPATH in a script below the command.
    app = tmp_path / "app"
    app.mkdir()
    (app / "settings.py").write_text("")
    (hidden / "sitecustomize.py").write_text(f"import settings\n{HIDDEN}")
    front = [wrapper, app] if wrapped else [app]
    alone = python("-c", LOOK, path=[*front, hidden], env=MARKED)
    done = python("-c", LOOK, path=[*front, JOBLIB_HOOK, hidden], env=MARKED)
    assert (alone.stderr, done.stderr) == ("", "")
    assert json.loads(done.stdout) == {**json.loads(alone.stdout), "finders": 1}


def test_the_hook_does_not_find_itself_again(monkeypatch):
    # With its folder on sys.path in another spelling it would import itself without end.
    monkeypatch.setattr(sitecustomize, "__file__", os.path.join(os.sep, "elsewhere", "sitecustomize.py"))
    before = (list(sys.path), dict(sys.modules))
    sitecustomize._run_the_hidden_one()
    assert (sys.path, sys.modules) == before


def _is_newer(node) -> bool:
    """True for syntax that Python 2.7 or 3.4 cannot read."""
    if isinstance(node, ast.FunctionDef):
        arguments = node.args
        annotated = any(argument.annotation for argument in arguments.args)
        return bool(node.returns or annotated or arguments.kwonlyargs or arguments.posonlyargs)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return any(isinstance(item, ast.Starred) for item in node.elts)
    if isinstance(node, ast.Dict):
        return None in node.keys
    if isinstance(node, ast.Raise):
        return node.cause is not None
    newer = (ast.JoinedStr, ast.AnnAssign, ast.NamedExpr, ast.Nonlocal, ast.AsyncFunctionDef, ast.Match)
    return isinstance(node, (*newer, ast.YieldFrom))


def test_an_old_python_can_read_the_hook():
    # Every Python below the command runs the file, whichever version it is.
    source = Path(sitecustomize.__file__).read_text(encoding="utf-8")
    assert source.isascii()  # Python 2 wants other letters declared.
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    assert not [token.string for token in tokens if token.type == tokenize.NUMBER and "_" in token.string]
    tree = ast.parse(source)
    assert [ast.unparse(node) for node in ast.walk(tree) if _is_newer(node)] == []
    imported = [name.name for node in ast.walk(tree) if isinstance(node, ast.Import) for name in node.names]
    assert (sorted(imported), [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]) == (
        ["os", "sitecustomize", "sys"],
        [],
    )


# --- the real joblib ---------------------------------------------------------

REAL = """
import json, os, sys
import joblib

def given(names):
    import os
    return [os.environ.get(name) for name in names]

jobs, names = int(sys.argv[1]), sys.argv[2].split(",")
seen = joblib.Parallel(n_jobs=jobs)(joblib.delayed(given)(names) for _ in range(2 * jobs))
assert all(row == seen[0] for row in seen)
print(json.dumps([joblib.cpu_count(), dict(zip(names, seen[0]))]))
"""


def test_real_joblib_gives_its_workers_the_same_as_without_rightthreads():
    pytest.importorskip("joblib")
    program = ["-c", REAL, "2", ",".join(THREADS)]
    cpus, alone = json.loads(python(*program).stdout)
    assert {alone[name] for name in JOBLIBS} == {str(max(cpus // 2, 1))}
    done = python("-m", "rightthreads", "run", "-q", "--cpus", str(cpus), "--", sys.executable, *program)
    assert (done.returncode, done.stderr) == (0, "")
    _, with_it = json.loads(done.stdout)
    assert {name: with_it[name] for name in JOBLIBS} == {name: alone[name] for name in JOBLIBS}
    assert set(with_it.values()) == {str(max(cpus // 2, 1))}


def test_real_joblib_divides_the_count_you_give():
    pytest.importorskip("joblib")
    program = ["-c", REAL, "3", ",".join([*THREADS, "PYTHON_CPU_COUNT"])]
    done = python("-m", "rightthreads", "run", "-q", "--cpus", "3", "--", sys.executable, *program)
    assert (done.returncode, done.stderr) == (0, "")
    _, seen = json.loads(done.stdout)
    assert seen == {**dict.fromkeys(THREADS, "1"), "PYTHON_CPU_COUNT": "3"}
