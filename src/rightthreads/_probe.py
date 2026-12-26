"""Find out how many threads each installed library starts, in a fresh process.

Every reading comes from the library itself, in a new interpreter that was
given a chosen environment. A library with a way to ask is asked. XGBoost,
LightGBM, TensorFlow and ONNX Runtime have none that answers, so they are
given a small job and the threads they start are counted. Nothing is taken
from a table of known defaults, so a library that learns to read the CPU
quota shows up as such.

Each reading runs in a new empty folder and gets only the absolute entries of
PYTHONPATH. So a reading does not import a module from the folder the command
was started in, such as a json.py in a checkout, unless PYTHONPATH names that
folder by its full path. A library found only through ".", an empty entry or a
relative one counts as not installed.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import site
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.machinery import PathFinder

from ._env import shown

__all__ = ["LIBRARIES", "Reading", "installed", "read_libraries"]

# Shared by every snippet. `_emit` prints the one JSON line the parent reads.
_PRELUDE = r"""
import json, os, sys

# A reading is about CPU threads. When a library finds an NVIDIA GPU, the driver
# starts threads too, and they would be counted as the library's.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

def _emit(version, pools, note=""):
    sys.stdout.write("\n" + json.dumps({"version": str(version), "pools": pools, "note": note}) + "\n")
    # Flushed at once, so the answer survives a library that dies on exit.
    sys.stdout.flush()

def _pool_infos():
    # Pools threadpoolctl can see. None when it is not installed.
    try:
        import threadpoolctl
    except Exception:
        return None
    return threadpoolctl.threadpool_info()

def _pool_name(info):
    name = info.get("internal_api") or info.get("user_api") or "pool"
    if info.get("version"):
        name += " " + str(info["version"])
    return name

def _rows(infos):
    # In the same order on every run. threadpoolctl 3.8 lists the pools in
    # the order of a set, which changes from one process to the next.
    ordered = sorted(infos, key=lambda info: (_pool_name(info), str(info.get("filepath"))))
    return [[_pool_name(info), info.get("num_threads")] for info in ordered]

def _task_names():
    # Names of this process's native threads. None when /proc is not there. The
    # driver's first thread is left out: it starts even when no GPU is visible.
    names = []
    try:
        for task in os.listdir("/proc/self/task"):
            try:
                with open("/proc/self/task/" + task + "/comm") as handle:
                    names.append(handle.read().strip())
            except OSError:
                names.append("")
    except OSError:
        return None
    return [name for name in names if not name.startswith("cuda")]

def _started(before, after):
    # Threads a call started, plus the calling thread, which also works.
    if before is None or after is None:
        return None
    return len(after) - len(before) + 1

_UNCOUNTED = "threads cannot be counted on this platform"
"""

_PYTHON = r"""
pools = [["os.cpu_count()", os.cpu_count()]]
if hasattr(os, "process_cpu_count"):
    pools.append(["os.process_cpu_count()", os.process_cpu_count()])
_emit(sys.version.split()[0], pools)
"""

_NUMPY = r"""
import numpy
infos = _pool_infos()
if infos is None:
    _emit(numpy.__version__, [], "install threadpoolctl to read its BLAS pool")
else:
    # FlexiBLAS hands each call on to another BLAS, which is listed too if it has threads.
    infos = [info for info in infos if info.get("internal_api") != "flexiblas"]
    note = ""
    if not any(info.get("user_api") == "blas" for info in infos):
        try:
            blas = numpy.__config__.CONFIG["Build Dependencies"]["blas"]["name"]
        except Exception:
            blas = "its BLAS"
        note = "threadpoolctl cannot read " + str(blas)
    _emit(numpy.__version__, _rows(infos), note)
"""

_SCIPY = r"""
import numpy
seen = {i.get("filepath") for i in (_pool_infos() or [])}
import scipy, scipy.linalg
infos = _pool_infos()
if infos is None:
    _emit(scipy.__version__, [], "install threadpoolctl to read its BLAS pool")
else:
    own = [i for i in infos if i.get("filepath") not in seen]
    if own:
        note = ""
    elif seen:
        note = "shares NumPy's BLAS pool"
    else:
        note = "threadpoolctl cannot read its BLAS"
    _emit(scipy.__version__, _rows(own), note)
"""

_TORCH = r"""
import torch
_emit(
    torch.__version__,
    [["intra-op", torch.get_num_threads()], ["inter-op", torch.get_num_interop_threads()]],
)
"""

_NUMEXPR = r"""
import numexpr
getter = getattr(numexpr.utils, "get_num_threads", None)
_emit(numexpr.__version__, [["threads", getter() if getter else numexpr.nthreads]])
"""

_NUMBA = r"""
import numba
_emit(numba.__version__, [["threads", numba.config.NUMBA_NUM_THREADS]])
"""

_POLARS = r"""
import polars
size = getattr(polars, "thread_pool_size", None) or polars.threadpool_size
_emit(polars.__version__, [["thread pool", size()]])
"""

_PYARROW = r"""
import pyarrow
_emit(pyarrow.__version__, [["CPU pool", pyarrow.cpu_count()]])
"""

# joblib hands each worker process its share of the CPUs through variables
# such as OMP_NUM_THREADS, but passes on a variable that is already set, unless
# the folder on PYTHONPATH has it divide the count. Two workers are started and
# asked what they were given.
_JOBLIB = r"""
import joblib

def _given():
    import os
    return os.environ.get("OMP_NUM_THREADS")

pools = [["workers for n_jobs=-1", joblib.cpu_count()]]
try:
    seen = joblib.Parallel(n_jobs=2)(joblib.delayed(_given)() for _ in range(4))
    given = [int(value) for value in seen if value and value.isascii() and value.isdigit()]
except Exception:
    given = []
if given:
    pools.append(["OMP_NUM_THREADS in each of 2 workers", max(given)])
_emit(joblib.__version__, pools)
"""

# scikit-learn's own Cython code asks this helper before it starts threads.
_SKLEARN = r"""
import sklearn
from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
_emit(sklearn.__version__, [["OpenMP threads", _openmp_effective_n_threads()]])
"""

# XGBoost and LightGBM have no getter, so a very small model is trained and
# the threads that training starts are counted.
_XGBOOST = r"""
import numpy, xgboost
rows = numpy.random.default_rng(0).normal(size=(2000, 4))
labels = (rows[:, 0] > 0).astype("float32")
before = _task_names()
data = xgboost.DMatrix(rows, label=labels)
xgboost.train({"max_depth": 2, "verbosity": 0}, data, num_boost_round=1)
count = _started(before, _task_names())
_emit(xgboost.__version__, [["training threads", count]] if count else [], "" if count else _UNCOUNTED)
"""

_LIGHTGBM = r"""
import numpy, lightgbm
rows = numpy.random.default_rng(0).normal(size=(2000, 4))
labels = (rows[:, 0] > 0).astype("float32")
before = _task_names()
data = lightgbm.Dataset(rows, label=labels)
lightgbm.train({"objective": "binary", "verbose": -1}, data, num_boost_round=1)
count = _started(before, _task_names())
_emit(lightgbm.__version__, [["training threads", count]] if count else [], "" if count else _UNCOUNTED)
"""

# TensorFlow reports 0 for a pool it sizes itself, so the threads are counted
# after one operation has run. Inter-op threads are named tf_Compute. The
# intra-op threads keep the name of the process. TensorFlow 2.20 and older
# names neither, so there the two pools are counted together.
_TENSORFLOW = r"""
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf
before = _task_names()
tf.reduce_sum(tf.linalg.matmul(tf.ones((64, 64)), tf.ones((64, 64)))).numpy()
after = _task_names()
if before is None or after is None:
    intra = tf.config.threading.get_intra_op_parallelism_threads()
    inter = tf.config.threading.get_inter_op_parallelism_threads()
    pools = [["intra-op", intra or None], ["inter-op", inter or None]]
    _emit(tf.__version__, pools, _UNCOUNTED)
else:
    new = list(after)
    for name in before:
        if name in new:
            new.remove(name)
    inter = sum(1 for name in new if name.startswith("tf_Compute"))
    intra = sum(1 for name in new if not name.startswith("tf_"))
    both = [["intra-op", intra or None], ["inter-op", inter]]
    _emit(tf.__version__, both if inter else [["both pools together", intra or None]])
"""

# ONNX Runtime has no process-wide count. A session is created on a one-node
# model with default options and its new threads are counted. The calling
# thread also works, so the pool is one more than the threads created.
_ONNXRUNTIME = r"""
import onnxruntime

def _varint(n):
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)

def _bytes(field, data):
    return _varint(field << 3 | 2) + _varint(len(data)) + data

def _int(field, n):
    return _varint(field << 3) + _varint(n)

_tensor = _bytes(1, _int(1, 1) + _bytes(2, _bytes(1, _int(1, 1))))
_value = lambda name: _bytes(1, name) + _bytes(2, _tensor)
_node = _bytes(1, b"x") + _bytes(2, b"y") + _bytes(4, b"Identity")
_graph = _bytes(1, _node) + _bytes(2, b"g") + _bytes(11, _value(b"x")) + _bytes(12, _value(b"y"))
_model = _int(1, 7) + _bytes(8, _int(2, 13)) + _bytes(7, _graph)

before = _task_names()
session = onnxruntime.InferenceSession(_model, providers=["CPUExecutionProvider"])
count = _started(before, _task_names())
_emit(onnxruntime.__version__, [["default session", count]] if count else [], "" if count else _UNCOUNTED)
"""

# name shown in the report, module that must be importable, snippet
LIBRARIES: tuple[tuple[str, str, str], ...] = (
    ("python", "os", _PYTHON),
    ("numpy", "numpy", _NUMPY),
    ("scipy", "scipy", _SCIPY),
    ("torch", "torch", _TORCH),
    ("numexpr", "numexpr", _NUMEXPR),
    ("numba", "numba", _NUMBA),
    ("polars", "polars", _POLARS),
    ("pyarrow", "pyarrow", _PYARROW),
    ("joblib", "joblib", _JOBLIB),
    ("scikit-learn", "sklearn", _SKLEARN),
    ("xgboost", "xgboost", _XGBOOST),
    ("lightgbm", "lightgbm", _LIGHTGBM),
    ("tensorflow", "tensorflow", _TENSORFLOW),
    ("onnxruntime", "onnxruntime", _ONNXRUNTIME),
)


@dataclass(frozen=True)
class Reading:
    """Thread counts one library reported in one fresh process."""

    name: str
    version: str | None = None
    pools: tuple[tuple[str, int | None], ...] = ()
    note: str = ""
    error: str = ""


# Prints those of the modules named on the command line that can be imported.
# It only looks for them.
_FIND = r"""
import importlib.util, sys
for module in sys.argv[1:]:
    try:
        if importlib.util.find_spec(module) is not None:
            print(module)
    except (ImportError, ValueError):
        pass
"""


def installed(
    names: Iterable[str] | None = None, env: Mapping[str, str] | None = None, *, timeout: float = 120.0
) -> list[str]:
    """Names from ``LIBRARIES`` that a reading started with ``env`` can import.

    A new interpreter looks for them, and imports none. It gets the folder
    and the environment of a reading, which can find less than this process
    does. When it gives no answer, this process looks in the same places.
    ``env`` is ``os.environ`` unless given.
    """
    modules = {name: module for name, module, _ in LIBRARIES}
    wanted = list(modules) if names is None else [name for name in names if name in modules]
    if not wanted:
        return []
    command = [sys.executable, "-c", _FIND, *(modules[name] for name in wanted)]
    env = _reading_env(os.environ if env is None else env)
    try:
        with _empty_folder() as folder:
            answer = subprocess.run(
                command,
                cwd=folder,
                env=env,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=True,
            )
    except (OSError, subprocess.SubprocessError):
        # What stopped it stops the readings too, and each of them says why.
        folders = _searched_folders(env)
        return [name for name in wanted if PathFinder.find_spec(modules[name], folders) is not None]
    found = set(answer.stdout.split())
    return [name for name in wanted if modules[name] in found]


def _searched_folders(env: Mapping[str, str]) -> list[str]:
    """Where a reading with the environment ``env`` looks for installed modules.

    ``sys.path`` would not do. It also has the folder of the running program,
    and a relative entry of PYTHONPATH is an absolute one there. A folder
    that only a .pth file names is not among these.
    """
    folders = env.get("PYTHONPATH", "").split(os.pathsep)
    folders += [os.path.dirname(os.__file__), *site.getsitepackages()]
    if site.ENABLE_USER_SITE:
        folders.append(site.getusersitepackages())
    return [folder for folder in folders if folder]  # An empty one stands for the current folder.


def _count(value: object) -> int | None:
    """A thread count as a whole number, or None for anything else."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _kill(process: subprocess.Popen[str]) -> None:
    """Stop a reading and every process it started.

    Each reading runs in a session of its own, so its process group holds
    the workers a library such as joblib starts.
    """
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (AttributeError, OSError):  # no process groups here, or already gone
        with contextlib.suppress(OSError):
            process.kill()


class _Children:
    """The reading processes still running, so that an interrupt can stop them."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running: set[subprocess.Popen[str]] = set()
        self._stopped = False

    def add(self, process: subprocess.Popen[str]) -> None:
        with self._lock:
            self._running.add(process)
            if self._stopped:
                _kill(process)

    def discard(self, process: subprocess.Popen[str]) -> None:
        with self._lock:
            self._running.discard(process)

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            for process in self._running:
                _kill(process)


def _as_text(output: str | bytes | None) -> str:
    """Output from a reading. A timeout hands it over as bytes."""
    if isinstance(output, bytes):
        return output.decode("utf-8", "replace")
    return output or ""


def _answer(name: str, stdout: str) -> Reading | None:
    """The reading in the last line a snippet's ``_emit`` wrote, if there is one."""
    for line in reversed(stdout.splitlines()):
        if line.startswith('{"version"'):
            try:
                data = json.loads(line)
                pools = tuple((str(pool), _count(threads)) for pool, threads in data.get("pools", []))
                return Reading(name, data.get("version"), pools, str(data.get("note", "")))
            except (ValueError, TypeError, AttributeError):
                continue
    return None


# How long a stopped reading is given to hand over what it had written.
_GRACE = 5.0


def _empty_folder() -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory(prefix="rightthreads-", ignore_cleanup_errors=True)


def _reading_env(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` with only the absolute entries of PYTHONPATH.

    An empty entry, "." and a relative one lead to the folder the command
    was started in, or to one near it. That may be a checkout whose modules
    have nothing to do with the libraries, so the readings do not look there.
    """
    result = dict(env)
    entries = [entry for entry in result.pop("PYTHONPATH", "").split(os.pathsep) if os.path.isabs(entry)]
    if entries:
        result["PYTHONPATH"] = os.pathsep.join(entries)
    return result


def _read_one(
    name: str, snippet: str, env: Mapping[str, str], timeout: float, children: _Children | None = None
) -> Reading:
    """Run one snippet in a new interpreter, in a new empty folder.

    ``python -c`` puts the current folder first on the module path, and so
    do the worker processes some libraries start. An empty folder there
    keeps a planted module from being imported.
    """
    try:
        empty = _empty_folder()
    except OSError as error:
        return Reading(name, error=f"no empty folder to run it in: {error}")
    with empty as folder:
        return _read_in(folder, name, snippet, _reading_env(env), timeout, children)


def _read_in(
    folder: str,
    name: str,
    snippet: str,
    env: Mapping[str, str],
    timeout: float,
    children: _Children | None,
) -> Reading:
    command = [sys.executable, "-c", _PRELUDE + snippet]
    try:
        process = subprocess.Popen(
            command,
            cwd=folder,
            env=dict(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
    except OSError as error:
        return Reading(name, error=str(error))
    if children is not None:
        children.add(process)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill(process)
        try:
            stdout, _ = process.communicate(timeout=_GRACE)
        except subprocess.TimeoutExpired as still:
            # A process outside the group still holds the pipes. Stop
            # waiting, and keep what was written so far.
            stdout = _as_text(still.stdout)
            for pipe in (process.stdout, process.stderr):
                if pipe is not None:
                    with contextlib.suppress(OSError):
                        pipe.close()
        # The answer may have been written before the reading got stuck.
        return _answer(name, stdout) or Reading(name, error=f"no answer within {timeout:.0f} s")
    finally:
        if children is not None:
            children.discard(process)

    reading = _answer(name, stdout)
    if reading is not None:
        return reading
    lines = stderr.strip().splitlines()
    return Reading(name, error=shown(lines[-1], limit=200) if lines else f"exit status {process.returncode}")


def read_libraries(
    environments: Mapping[str, Mapping[str, str]],
    names: Iterable[str] | None = None,
    *,
    timeout: float = 120.0,
) -> dict[str, dict[str, Reading]]:
    """Read every installed library once per named environment.

    Returns ``{library name: {environment name: Reading}}``. Each reading
    runs in its own interpreter, a few at a time. An interrupt stops the
    readings that are still running.
    """
    snippets = {name: snippet for name, _, snippet in LIBRARIES}
    # The environments differ in thread counts, so any of them finds the same libraries.
    found = installed(names, next(iter(environments.values()), None), timeout=timeout)
    jobs = [(name, label) for name in found for label in environments]
    results: dict[str, dict[str, Reading]] = {name: {} for name in found}
    if not jobs:
        return results
    children = _Children()
    executor = ThreadPoolExecutor(max_workers=min(4, len(jobs)))
    try:
        futures = {
            job: executor.submit(_read_one, job[0], snippets[job[0]], environments[job[1]], timeout, children)
            for job in jobs
        }
        for (name, label), future in futures.items():
            results[name][label] = future.result()
    except BaseException:
        executor.shutdown(wait=False, cancel_futures=True)
        children.stop()
        raise
    finally:
        executor.shutdown(wait=True)
    return results
