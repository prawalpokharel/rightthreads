"""apply(), the runtime setters and the ONNX Runtime helper."""

from __future__ import annotations

import _thread
import ctypes
import importlib.util
import json
import os
import subprocess
import sys
import threading
import types

import pytest

import rightthreads
from rightthreads import _apply
from rightthreads._detect import Detection
from rightthreads._env import CALLING_THREAD, JOBLIB_HOOK, MARKER, SEARCH_PATH, SIZED_BY_PROGRAM

NAMES = [var.name for var in rightthreads.VARIABLES]
# Their libraries read OMP_NUM_THREADS while these are unset, so they are left that way.
FOLLOWERS = [var.name for var in rightthreads.VARIABLES if "OMP_NUM_THREADS" in var.follows]
SET = [name for name in NAMES if name not in FOLLOWERS]

OTHER_THREADS = _apply._other_threads
TF_CONTEXT = "tensorflow.python.eager.context"


def by_name(result):
    return {change.name: change for change in result.changes}


@pytest.fixture(autouse=True)
def mishaps(monkeypatch):
    """The rows that hold an error which wrong code gives.

    apply() turns every exception of a library into a row, so a mistake in
    rightthreads itself would pass for a library's fault. A test that breaks
    a library on purpose clears the list.
    """
    rows = []
    wrong_code = ("TypeError", "AttributeError", "NameError", "UnboundLocalError", "KeyError", "IndexError")
    resize, find_pools = _apply._resize, _apply._find_pools

    def note(changes):
        rows.extend(change for change in changes if change.detail.startswith(wrong_code))

    def resize_and_note(*args):
        change = resize(*args)
        note([change])
        return change

    def find_and_note():
        pools, notes = find_pools()
        note(notes)
        return pools, notes

    monkeypatch.setattr(_apply, "_resize", resize_and_note)
    monkeypatch.setattr(_apply, "_find_pools", find_and_note)
    yield rows
    assert rows == []


@pytest.fixture
def no_own_counts(monkeypatch):
    """Keep the CPU counts of this machine, earlier calls of apply(), and other threads out of a test."""
    monkeypatch.setattr(_apply, "_physical_cores", lambda folder=None: set())
    monkeypatch.setattr(_apply, "_mac_cores", lambda: set())
    monkeypatch.setattr(_apply, "_configured_cpus", lambda: None)
    monkeypatch.setattr(_apply, "_asked_for", set())
    monkeypatch.setattr(_apply, "_held", {})
    monkeypatch.setattr(_apply, "_set_late", set())
    monkeypatch.setattr(_apply, "_other_threads", lambda: False)


@pytest.fixture(params=["threading", "_thread"])
def another_thread(monkeypatch, request):
    """A second Python thread, alive for the length of the test, and an apply() that looks for one."""
    monkeypatch.setattr(_apply, "_other_threads", OTHER_THREADS)
    started, stop, ended = threading.Event(), threading.Event(), threading.Event()

    def wait():
        started.set()
        stop.wait()
        ended.set()

    if request.param == "threading":
        threading.Thread(target=wait).start()
    else:
        _thread.start_new_thread(wait, ())
    started.wait()
    yield
    stop.set()
    ended.wait()


@pytest.fixture
def unlimited(monkeypatch, no_own_counts):
    """Make detection report a machine with no limit, whatever the host is."""

    def fake_detect(cpus=None, *, rounding="up"):
        if cpus is not None:
            return Detection(effective=int(cpus), decided_by="cpus", machine=8, requested=cpus)
        return Detection(effective=8, decided_by="machine", machine=8)

    monkeypatch.setattr(_apply, "detect", fake_detect)


@pytest.fixture
def limited(monkeypatch, no_own_counts):
    """Make detection report a 2-CPU quota on an 8-CPU machine."""

    def fake_detect(cpus=None, *, rounding="up"):
        if cpus is not None:
            return Detection(effective=int(cpus), decided_by="cpus", machine=8, requested=cpus)
        return Detection(effective=2, decided_by="quota", machine=8, quota=2.0, cgroup_version="v2")

    monkeypatch.setattr(_apply, "detect", fake_detect)


@pytest.fixture
def no_libraries(monkeypatch):
    """Hide the numeric libraries and threadpoolctl from the runtime step."""
    names = ("torch", "numexpr", "numba", "pyarrow", "tensorflow", "polars", "numpy", "scipy", "sklearn")
    for name in (*names, _apply._NUMBA_PARALLEL, TF_CONTEXT):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)


# --- environment -------------------------------------------------------------


def test_nothing_changes_without_a_limit(clean_env, unlimited, no_libraries):
    before = dict(os.environ)
    result = rightthreads.apply()
    assert dict(os.environ) == before
    assert result.changes == ()
    assert result.applied is False
    assert result.cpus == 8
    assert result.changed == ()
    assert "Nothing changed" in result.summary()
    assert "No limit found, so nothing was changed." in str(result)


def test_a_quota_that_rounds_up_to_the_whole_machine_is_named(clean_env, no_libraries, monkeypatch):
    # --cpus=7.5 on a machine with 8 CPUs.
    detection = Detection(effective=8, decided_by="machine", machine=8, quota=7.5, cgroup_version="v2")
    monkeypatch.setattr(_apply, "detect", lambda cpus=None, *, rounding="up": detection)
    before = dict(os.environ)
    result = rightthreads.apply()
    assert (dict(os.environ), result.applied) == (before, False)
    reason = "cgroup v2 quota of 7.5 CPUs, rounded up, on a machine with 8"
    assert result.summary() == f"rightthreads: 8 CPUs ({reason}). Nothing changed."
    assert "The quota rounds up to the whole machine, so nothing was changed." in str(result)


def test_force_alone_does_not_act_without_a_limit(clean_env, unlimited, no_libraries):
    before = dict(os.environ)
    assert rightthreads.apply(force=True).changes == ()
    assert dict(os.environ) == before


def test_a_limit_sets_the_environment(clean_env, limited, no_libraries):
    result = rightthreads.apply()
    assert result.cpus == 2
    assert result.applied is True
    assert {name: os.environ[name] for name in SET} == dict.fromkeys(SET, "2")
    assert not any(name in os.environ for name in FOLLOWERS)
    assert os.environ[MARKER].startswith("2:")
    assert os.environ[SEARCH_PATH].split(os.pathsep)[0] == JOBLIB_HOOK
    assert [change.name for change in result.changed] == [*SET, SEARCH_PATH]
    assert result.summary().endswith("Set 8 variables to 2.")


def test_cpus_argument_acts_on_an_unlimited_machine(clean_env, unlimited, no_libraries):
    result = rightthreads.apply(cpus=3)
    assert os.environ["OMP_NUM_THREADS"] == "3"
    assert result.cpus == 3


def test_user_values_are_kept_and_reported(clean_env, limited, no_libraries):
    clean_env["OMP_NUM_THREADS"] = "6"
    clean_env["NUMBA_NUM_THREADS"] = "1"
    result = rightthreads.apply()
    assert os.environ["OMP_NUM_THREADS"] == "6"
    assert os.environ["NUMBA_NUM_THREADS"] == "1"
    assert "OPENBLAS_NUM_THREADS" not in os.environ
    assert os.environ["POLARS_MAX_THREADS"] == "2"
    changes = by_name(result)
    assert changes["OMP_NUM_THREADS"].action == "kept"
    assert changes["OPENBLAS_NUM_THREADS"].action == "left"
    assert "Kept OMP_NUM_THREADS=6, NUMBA_NUM_THREADS=1 (set by you)." in result.summary()


def test_force_replaces_user_values(clean_env, limited, no_libraries):
    clean_env["OMP_NUM_THREADS"] = "6"
    clean_env["OPENBLAS_NUM_THREADS"] = "4"
    rightthreads.apply(force=True)
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "2"
    assert "MKL_NUM_THREADS" not in os.environ


def test_skip(clean_env, limited, no_libraries):
    rightthreads.apply(skip=["PYTHON_CPU_COUNT"])
    assert "PYTHON_CPU_COUNT" not in os.environ
    assert os.environ["OMP_NUM_THREADS"] == "2"


def test_skip_takes_a_single_name(clean_env, limited, no_libraries):
    result = rightthreads.apply(skip="OMP_NUM_THREADS")
    assert by_name(result)["OMP_NUM_THREADS"].action == "skipped"
    assert "OMP_NUM_THREADS" not in os.environ
    assert os.environ["MKL_NUM_THREADS"] == "2"


@pytest.mark.parametrize("skip", [["OMP_NUM_THREADS", "A_TYPO"], "omp_num_threads"])
def test_a_wrong_skip_name_is_rejected_with_or_without_a_limit(clean_env, no_libraries, monkeypatch, skip):
    # The mistake has to show on the developer's machine, where there is no limit.
    for effective, decided_by in ((8, "machine"), (2, "quota")):
        detection = Detection(effective=effective, decided_by=decided_by, machine=8)
        monkeypatch.setattr(_apply, "detect", lambda cpus=None, *, rounding="up", found=detection: found)
        before = dict(os.environ)
        with pytest.raises(ValueError, match="cannot skip unknown variable"):
            rightthreads.apply(skip=skip)
        assert dict(os.environ) == before


def test_apply_twice_is_stable(clean_env, limited, no_libraries):
    rightthreads.apply()
    snapshot = dict(os.environ)
    second = rightthreads.apply()
    assert dict(os.environ) == snapshot
    assert second.changed == ()
    assert "The variables were already set." in second.summary()


def test_a_worker_can_shrink_what_an_outer_call_set(clean_env, limited, no_libraries):
    rightthreads.apply(cpus=4)
    result = rightthreads.apply(cpus=1)
    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert [change.name for change in result.changed] == SET


def test_a_later_call_does_not_raise_what_an_outer_call_set(clean_env, limited, no_libraries):
    rightthreads.apply(cpus=1)
    result = rightthreads.apply(cpus=4)
    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert os.environ["PYTHON_CPU_COUNT"] == "1"
    assert result.changed == ()
    assert (result.cpus, result.earlier, result.threads) == (4, 1, 1)
    assert by_name(result)["OMP_NUM_THREADS"].detail == "already set by rightthreads"
    assert by_name(result)["PYTHON_CPU_COUNT"].detail == "already set lower by rightthreads"
    assert result.summary() == (
        "rightthreads: 4 CPUs (the count you gave), pools held to 1 by an earlier rightthreads call. "
        "The variables were already set."
    )
    assert "\nPools held to 1 thread by an earlier rightthreads call. --force, or force=True, ignores" in str(
        result
    )
    assert result.as_dict()["earlier"] == 1
    forced = rightthreads.apply(cpus=4, force=True)
    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert (forced.earlier, forced.threads) == (None, 4)


def test_a_variable_from_an_earlier_call_gives_way_to_one_the_user_sets_later(
    clean_env, limited, no_libraries, monkeypatch
):
    # An earlier call set OPENBLAS_NUM_THREADS=2. The user then chose
    # OMP_NUM_THREADS=6, which OpenBLAS only reads while its own is unset.
    rightthreads.apply(skip="OMP_NUM_THREADS")
    assert os.environ["OPENBLAS_NUM_THREADS"] == "2"
    os.environ["OMP_NUM_THREADS"] = "6"
    blas = FakeLib("openblas", 6, "/x/libopenblas.so", layer="pthreads")
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([blas]))
    result = rightthreads.apply()
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert name not in os.environ, name
        assert name not in os.environ[MARKER]
        assert by_name(result)[name].action == "unset"
    assert os.environ["OMP_NUM_THREADS"] == "6"
    assert os.environ["NUMBA_NUM_THREADS"] == "2"
    assert "Removed 4 variables to follow another variable. Kept OMP_NUM_THREADS=6 (set by you)." in (
        result.summary()
    )
    # The pool that follows the user's variable is theirs as well.
    pool = by_name(result)["openblas 1.0 (libopenblas.so)"]
    assert (pool.action, pool.detail, blas.threads) == ("kept", "OMP_NUM_THREADS was set by you", 6)
    assert "OPENBLAS_NUM_THREADS      -  unset: an earlier rightthreads call set it." in str(result)


# --- CPUs shared by several worker processes ---------------------------------


def test_workers_divide_the_cpus(clean_env, unlimited, no_libraries):
    result = rightthreads.apply(cpus=6, workers=2)
    assert (result.cpus, result.workers, result.threads) == (6, 2, 3)
    for name in NAMES[:-1]:
        assert os.environ[name] == "3", name
    assert os.environ["PYTHON_CPU_COUNT"] == "6"
    assert os.environ[MARKER].endswith(";6:PYTHON_CPU_COUNT,cpus")
    assert result.summary() == (
        "rightthreads: 6 CPUs (the count you gave), shared by 2 workers. "
        "Set 11 variables to 3 and PYTHON_CPU_COUNT to 6."
    )
    assert "Shared by 2 worker processes: 3 threads for each pool" in str(result)
    data = result.as_dict()
    assert (data["cpus"], data["workers"], data["threads"]) == (6, 2, 3)


@pytest.mark.parametrize(("workers", "threads"), [(1, 2), (2, 1), (3, 1), (64, 1)])
def test_every_worker_gets_at_least_one_thread(clean_env, limited, no_libraries, workers, threads):
    result = rightthreads.apply(workers=workers)
    assert result.threads == threads
    assert os.environ["OMP_NUM_THREADS"] == str(threads)
    assert os.environ["PYTHON_CPU_COUNT"] == "2"


def test_workers_act_even_without_a_limit(clean_env, unlimited, no_libraries):
    result = rightthreads.apply(workers=4)
    assert result.applied is True
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert "PYTHON_CPU_COUNT" not in os.environ
    assert by_name(result)["PYTHON_CPU_COUNT"].detail == "the count is the whole machine"
    assert result.summary() == (
        "rightthreads: 8 CPUs (the whole machine, no lower limit found), shared by 4 workers. "
        "Set 11 variables to 2."
    )


def test_counts_may_be_numpy_numbers(clean_env):
    # Real detection here, so that what it stores is checked too.
    numpy = pytest.importorskip("numpy")
    result = rightthreads.apply(cpus=numpy.int64(8), workers=numpy.int64(4), runtime=False)
    assert (result.cpus, result.workers, result.threads) == (8, 4, 2)
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert json.loads(json.dumps(result.as_dict()))["workers"] == 4
    assert rightthreads.apply(cpus=numpy.float32(2.5), runtime=False, force=True).cpus == 3


@pytest.mark.parametrize("bad", [0, -1, 1.5, "2", True, None])
def test_workers_must_be_a_positive_whole_number(clean_env, limited, no_libraries, bad):
    before = dict(os.environ)
    with pytest.raises(ValueError, match="workers"):
        rightthreads.apply(workers=bad)
    assert dict(os.environ) == before


def test_loaded_pools_get_the_per_worker_size(clean_env, unlimited, no_libraries, monkeypatch):
    torch = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    rightthreads.apply(cpus=8, workers=4)
    assert (torch.intra, torch.inter) == (2, 2)


def test_apply_inside_a_worker_keeps_the_share_the_wrapper_gave(
    clean_env, limited, no_libraries, monkeypatch
):
    # `rightthreads run --workers 2` outside, a plain apply() in each worker.
    rightthreads.apply(workers=2)
    torch = FakeTorch(intra=1, inter=1)
    monkeypatch.setitem(sys.modules, "torch", torch)
    result = rightthreads.apply()
    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert os.environ["PYTHON_CPU_COUNT"] == "2"
    assert (torch.intra, torch.inter) == (1, 1)
    # This call has not been told of the workers. joblib gives none of its own more than the share.
    assert [change.name for change in result.changed] == [SEARCH_PATH]


def test_a_pool_without_a_variable_keeps_within_the_outer_share(
    clean_env, limited, no_libraries, monkeypatch
):
    # The wrapper cannot size PyTorch's inter-op pool, which has no variable.
    # A later apply() in the worker sizes it to the worker's share, not to
    # all the CPUs.
    rightthreads.apply(workers=2)
    torch = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    result = rightthreads.apply()
    assert (torch.intra, torch.inter) == (1, 1)
    assert by_name(result)["torch inter-op"].after == "1"
    # force asks for this call's own count.
    rightthreads.apply(force=True)
    assert os.environ["OMP_NUM_THREADS"] == "2"


def test_the_same_call_again_in_a_worker_is_not_a_second_division(clean_env, unlimited, no_libraries):
    # A program that calls apply(workers=4) at import runs that line again in
    # every worker process it spawns. The workers must keep their 2 threads.
    first = rightthreads.apply(cpus=8, workers=4)
    snapshot = dict(os.environ)
    second = rightthreads.apply(cpus=8, workers=4)
    assert (first.threads, second.threads, second.earlier) == (2, 2, None)
    assert second.changed == ()
    assert dict(os.environ) == snapshot


def test_an_earlier_size_is_a_ceiling_for_a_later_call(clean_env, unlimited, no_libraries, monkeypatch):
    rightthreads.apply(cpus=8, workers=4)
    torch = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    # Fewer workers in the later call would mean larger pools. They stay at 2.
    wider = rightthreads.apply(cpus=8, workers=2)
    assert (wider.threads, wider.earlier) == (2, 2)
    assert (torch.intra, torch.inter) == (2, 2)
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert wider.summary() == (
        "rightthreads: 8 CPUs (the count you gave), shared by 2 workers, "
        "pools held to 2 by an earlier rightthreads call. "
        "The variables were already set. Resized 2 loaded pools."
    )
    assert "Shared by 2 worker processes: 2 threads for each pool" in str(wider)
    # More workers means smaller pools, which is always allowed.
    narrower = rightthreads.apply(cpus=8, workers=8)
    assert (narrower.threads, narrower.earlier) == (1, None)
    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert (torch.intra, torch.inter) == (1, 1)


def test_an_outer_share_is_used_when_no_limit_is_found(clean_env, unlimited, no_libraries, monkeypatch):
    # `rightthreads run --workers 4` on a machine without a limit, then a
    # plain apply() in the worker. No variable sizes PyTorch's inter-op pool.
    rightthreads.apply(workers=4)
    torch = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    result = rightthreads.apply()
    assert result.applied is True
    assert (result.cpus, result.earlier, result.threads) == (8, 2, 2)
    assert (torch.intra, torch.inter) == (2, 2)
    assert "PYTHON_CPU_COUNT" not in os.environ


def test_children_inherit_the_variables(clean_env, limited, no_libraries, monkeypatch):
    monkeypatch.setattr(_apply, "_sklearn_would_pass_the_quota", lambda: False)
    result = rightthreads.apply(skip=SEARCH_PATH)
    assert {(change.action, change.detail) for change in result.changed} == {("set", "")}
    code = "import os; print(os.environ['OMP_NUM_THREADS'], os.environ['ORT_INTRA_OP_NUM_THREADS'])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["2", "2"]


def test_the_number_of_workers_is_kept_as_a_plain_int(clean_env, limited, no_libraries):
    class Two(int):
        """As NumPy's whole numbers are, this is one, and not an int by its type."""

    result = rightthreads.apply(workers=Two(2))
    assert (result.workers, type(result.workers)) == (2, int)


def test_result_as_dict(clean_env, limited, no_libraries):
    data = rightthreads.apply().as_dict()
    assert data["cpus"] == 2
    assert data["applied"] is True
    assert data["detection"]["decided_by"] == "quota"
    assert data["changes"][0]["name"] == "OMP_NUM_THREADS"


# --- fake libraries ----------------------------------------------------------


class FakeTorch(types.ModuleType):
    def __init__(self, intra=8, inter=8, interop_frozen=False):
        super().__init__("torch")
        self.intra, self.inter, self.interop_frozen = intra, inter, interop_frozen

    def get_num_threads(self):
        return self.intra

    def set_num_threads(self, n):
        self.intra = n

    def get_num_interop_threads(self):
        return self.inter

    def set_num_interop_threads(self, n):
        if self.interop_frozen:
            raise RuntimeError("Error: cannot set number of interop threads after parallel work has started")
        self.inter = n


class FakeNumexpr(types.ModuleType):
    def __init__(self, threads=8, with_getter=True):
        super().__init__("numexpr")
        self.threads = self.nthreads = threads
        self.utils = types.SimpleNamespace()
        if with_getter:
            self.utils.get_num_threads = lambda: self.threads

    def set_num_threads(self, n):
        old, self.threads = self.threads, n
        return old


class FakeNumba(types.ModuleType):
    """Numba's thread controls, with the settings and private names apply() goes by.

    Like Numba, both of its functions start the threads, and all of them.
    """

    def __init__(self, monkeypatch, pool=8, mask=None, started=True):
        super().__init__("numba")
        self.config = types.SimpleNamespace(
            NUMBA_NUM_THREADS=pool, THREADING_LAYER="default", _env_reloader=types.SimpleNamespace()
        )
        self.config._env_reloader.old_environ = self.numba_environ()
        self.launched_with = pool if started else None
        self.mask = pool if mask is None else mask
        self.overloads = {}
        self.extending = types.SimpleNamespace(overload=self._overload)
        self.parallel = types.ModuleType(_apply._NUMBA_PARALLEL)
        self.parallel._is_initialized = started
        self.parallel.NUM_THREADS = pool
        self.parallel.gen_snt_check = self._gen_snt_check
        self.parallel.snt_check = self._gen_snt_check()
        monkeypatch.setitem(sys.modules, "numba", self)
        monkeypatch.setitem(sys.modules, _apply._NUMBA_PARALLEL, self.parallel)

    @staticmethod
    def numba_environ():
        return {name: value for name, value in os.environ.items() if name.startswith("NUMBA_")}

    def _overload(self, function):
        def register(implementation):
            self.overloads[function] = implementation(1)

        return register

    def _gen_snt_check(self):
        most = self.config.NUMBA_NUM_THREADS

        def snt_check(n):
            if n > most or n < 1:
                raise ValueError(f"The number of threads must be between 1 and {most}")

        return snt_check

    def _launch(self):
        if not self.parallel._is_initialized:
            self.parallel._is_initialized = True
            self.launched_with = self.mask = self.parallel.NUM_THREADS

    def get_num_threads(self):
        self._launch()
        return self.mask

    def set_num_threads(self, n):
        self._launch()
        self.parallel.snt_check(n)
        self.mask = n

    def compile(self):
        """What Numba does before each compile: read the settings again if a variable changed."""
        environ = self.numba_environ()
        if environ == self.config._env_reloader.old_environ:
            return
        count = int(environ.get("NUMBA_NUM_THREADS", 8))
        if self.parallel._is_initialized and count != self.config.NUMBA_NUM_THREADS:
            raise RuntimeError("Cannot set NUMBA_NUM_THREADS to a different value once the threads run")
        self.config.NUMBA_NUM_THREADS = count
        self.config.THREADING_LAYER = environ.get("NUMBA_THREADING_LAYER", "default")
        self.config._env_reloader.old_environ = environ


class FakeTensorFlow(types.ModuleType):
    def __init__(self, intra=0, inter=0, started=False):
        super().__init__("tensorflow")
        self.intra, self.inter, self.started = intra, inter, started
        self.config = types.SimpleNamespace(
            threading=types.SimpleNamespace(
                get_intra_op_parallelism_threads=lambda: self.intra,
                get_inter_op_parallelism_threads=lambda: self.inter,
                set_intra_op_parallelism_threads=self._set_intra,
                set_inter_op_parallelism_threads=self._set_inter,
            )
        )

    def _set_intra(self, n):
        if self.started:
            raise RuntimeError("Intra op parallelism cannot be modified after initialization.")
        self.intra = n

    def _set_inter(self, n):
        if self.started:
            raise RuntimeError("Inter op parallelism cannot be modified after initialization.")
        self.inter = n


class FakeLib:
    def __init__(self, api, threads, filepath, version="1.0", stuck=False, layer=None, config=None):
        self.api, self.threads, self.filepath, self.version, self.stuck, self.layer = (
            api,
            threads,
            filepath,
            version,
            stuck,
            layer,
        )
        if config is not None:
            # The string OpenBLAS's openblas_get_config returns, as threadpoolctl
            # reaches it through ctypes.
            def get_config():
                return config

            self.dynlib = types.SimpleNamespace(openblas_get_config=get_config)

    def info(self):
        info = {
            "user_api": "openmp" if self.api == "openmp" else "blas",
            "internal_api": self.api,
            "version": self.version,
            "filepath": self.filepath,
            "num_threads": self.threads,
        }
        if self.layer is not None:
            info["threading_layer"] = self.layer
        return info

    def get_num_threads(self):
        return self.threads

    def set_num_threads(self, n):
        if not self.stuck:
            self.threads = n


def fake_threadpoolctl(libs, with_release=True):
    module = types.ModuleType("threadpoolctl")
    module.released = 0

    class ThreadpoolController:
        def __init__(self):
            self.lib_controllers = libs

    module.ThreadpoolController = ThreadpoolController
    if with_release:

        def clear_controlling_thread():
            module.released += 1

        module.OpenBLASController = types.SimpleNamespace(clear_controlling_thread=clear_controlling_thread)
    return module


def test_loaded_torch_is_resized(clean_env, limited, no_libraries, monkeypatch):
    torch = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    changes = by_name(rightthreads.apply())
    assert (torch.intra, torch.inter) == (2, 2)
    assert changes["torch intra-op"].action == "set"
    assert (changes["torch intra-op"].before, changes["torch intra-op"].after) == ("8", "2")
    assert changes["torch inter-op"].action == "set"
    assert changes["torch intra-op"].kind == "runtime"


def test_pool_sizes_are_read_before_the_environment_changes(clean_env, limited, no_libraries, monkeypatch):
    # PyTorch picks its size on first use from OMP_NUM_THREADS. The size
    # reported as "before" has to be the one from before apply() set it.
    class LazyTorch(FakeTorch):
        def get_num_threads(self):
            if self.intra is None:
                self.intra = int(os.environ.get("OMP_NUM_THREADS", 8))
            return self.intra

    torch = LazyTorch(intra=None)
    monkeypatch.setitem(sys.modules, "torch", torch)
    change = by_name(rightthreads.apply())["torch intra-op"]
    assert (change.before, change.after, change.action) == ("8", "2", "set")


def test_a_small_pool_is_never_raised(clean_env, limited, no_libraries, monkeypatch):
    torch = FakeTorch(intra=1, inter=2)
    monkeypatch.setitem(sys.modules, "torch", torch)
    changes = by_name(rightthreads.apply())
    assert (torch.intra, torch.inter) == (1, 2)
    assert changes["torch intra-op"].action == "left"
    assert changes["torch intra-op"].detail == "already small enough"
    assert changes["torch inter-op"].action == "left"


def test_force_sets_the_exact_count(clean_env, limited, no_libraries, monkeypatch):
    # The only case in which apply() makes a running pool larger.
    torch, numexpr = FakeTorch(intra=1, inter=2), FakeNumexpr(threads=1)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "numexpr", numexpr)
    changes = by_name(rightthreads.apply(force=True))
    assert (torch.intra, torch.inter, numexpr.threads) == (2, 2, 2)
    assert changes["torch intra-op"].action == "set"
    assert changes["torch inter-op"].action == "left"
    assert changes["torch inter-op"].detail == "already this size"


def test_a_pool_the_user_sized_through_the_environment_is_kept(clean_env, limited, no_libraries, monkeypatch):
    clean_env["OMP_NUM_THREADS"] = "6"
    torch = FakeTorch(intra=6)
    monkeypatch.setitem(sys.modules, "torch", torch)
    changes = by_name(rightthreads.apply())
    assert torch.intra == 6
    assert changes["torch intra-op"].action == "kept"
    assert changes["torch intra-op"].detail == "OMP_NUM_THREADS was set by you"
    # Nothing governs the inter-op pool, so it is still resized.
    assert torch.inter == 2


@pytest.mark.parametrize("value", ["abc", "0"])
def test_a_value_that_is_no_count_fixes_no_pool(clean_env, limited, no_libraries, monkeypatch, value):
    # PyTorch and OpenBLAS pass over such a value and start one thread per
    # CPU, so the user has not chosen the size.
    clean_env["OMP_NUM_THREADS"] = value
    torch, numexpr = FakeTorch(), FakeNumexpr()
    blas = FakeLib("openblas", 8, "/n/libscipy_openblas64_.so")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "numexpr", numexpr)
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([blas]))
    changes = by_name(rightthreads.apply())
    assert os.environ["OMP_NUM_THREADS"] == value
    assert os.environ["OPENBLAS_NUM_THREADS"] == "2"
    assert (torch.intra, numexpr.threads, blas.threads) == (2, 2, 2)
    assert changes["torch intra-op"].action == "set"


def test_a_pool_is_kept_for_a_skipped_variable_whatever_it_holds(
    clean_env, limited, no_libraries, monkeypatch
):
    clean_env["OMP_NUM_THREADS"] = "abc"
    torch = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    change = by_name(rightthreads.apply(skip=["MKL_NUM_THREADS", "OMP_NUM_THREADS"]))["torch intra-op"]
    assert (change.action, torch.intra) == ("kept", 8)
    assert change.detail == "MKL_NUM_THREADS was skipped on request"


def test_a_torch_pool_the_user_sized_through_the_mkl_variable_is_kept(
    clean_env, limited, no_libraries, monkeypatch
):
    # PyTorch reads MKL_NUM_THREADS before OMP_NUM_THREADS. The real library
    # is checked in test_real_torch_reads_the_mkl_variable_first.
    clean_env["MKL_NUM_THREADS"] = "6"
    torch = FakeTorch(intra=6)
    monkeypatch.setitem(sys.modules, "torch", torch)
    change = by_name(rightthreads.apply())["torch intra-op"]
    assert (change.action, change.detail) == ("kept", "MKL_NUM_THREADS was set by you")
    assert torch.intra == 6
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert torch.inter == 2


def torch_with_its_own_libraries(tmp_path, monkeypatch, folder, intra):
    """A loaded PyTorch whose wheel ships an OpenMP runtime and an OpenBLAS on it."""
    site = tmp_path / "site-packages"
    (site / "torch").mkdir(parents=True)
    torch = FakeTorch(intra=intra)
    torch.__file__ = str(site / "torch" / "__init__.py")
    monkeypatch.setitem(sys.modules, "torch", torch)
    runtime = FakeLib("openmp", intra, str(site / folder / "libgomp.so.1"), None)
    blas = FakeLib("openblas", intra, str(site / folder / "libopenblas.so.0"), "0.3.34", layer="openmp")
    # The OpenMP runtime of another package, such as scikit-learn.
    other = FakeLib("openmp", 8, str(site / "scikit_learn.libs" / "libgomp-1a2b.so.1.0.0"), None)
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([runtime, blas, other]))
    return torch, runtime, blas, other


@pytest.mark.parametrize("folder", ["torch/lib", "torch.libs"])
def test_the_openmp_runtime_and_blas_shipped_with_torch_follow_torchs_variables(
    clean_env, limited, no_libraries, monkeypatch, tmp_path, folder
):
    # PyTorch sizes the OpenMP runtime it ships with from MKL_NUM_THREADS
    # first, and its OpenBLAS on OpenMP follows that runtime. Resizing either
    # would change PyTorch's pool. The real library is checked in
    # test_real_torch_reads_the_mkl_variable_first.
    clean_env["MKL_NUM_THREADS"] = "6"
    torch, runtime, blas, other = torch_with_its_own_libraries(tmp_path, monkeypatch, folder, intra=6)
    changes = by_name(rightthreads.apply())
    assert (torch.intra, runtime.threads, blas.threads) == (6, 6, 6)
    for name in (f"openmp ({folder}/libgomp.so.1)", f"openblas 0.3.34 ({folder}/libopenblas.so.0)"):
        assert (changes[name].action, changes[name].detail) == ("kept", "MKL_NUM_THREADS was set by you")
    # Another package's OpenMP runtime still follows OMP_NUM_THREADS alone.
    assert other.threads == 2
    assert changes["openmp (libgomp-1a2b.so.1.0.0)"].action == "set"


def test_the_libraries_shipped_with_torch_are_resized_with_it(
    clean_env, limited, no_libraries, monkeypatch, tmp_path
):
    torch, runtime, blas, other = torch_with_its_own_libraries(tmp_path, monkeypatch, "torch/lib", intra=8)
    changes = by_name(rightthreads.apply())
    assert (torch.intra, runtime.threads, blas.threads, other.threads) == (2, 2, 2, 2)
    assert changes["openmp (torch/lib/libgomp.so.1)"].action == "set"
    assert changes["openmp (torch/lib/libgomp.so.1)"].detail == CALLING_THREAD


@pytest.mark.parametrize(
    "wheel", ["scikit_learn.libs/libgomp-1a2b.so.1", "sklearn/.dylibs/libgomp-1a2b.so.1"]
)
def test_an_openmp_runtime_that_torch_shares_follows_torchs_variables(
    clean_env, limited, no_libraries, monkeypatch, wheel
):
    # PyTorch from conda or a distribution ships no OpenMP runtime. It sizes
    # the one of the environment, by its own variables.
    clean_env["MKL_NUM_THREADS"] = "6"
    torch = FakeTorch(intra=6)
    torch.__file__ = "/opt/env/lib/python3.12/site-packages/torch/__init__.py"
    monkeypatch.setitem(sys.modules, "torch", torch)
    runtime = FakeLib("openmp", 6, "/opt/env/lib/libomp.so", None)
    blas = FakeLib("openblas", 6, "/opt/env/lib/libopenblas.so.0", "0.3.34", layer="openmp")
    # A wheel in the same environment brought this one along.
    other = FakeLib("openmp", 8, f"/opt/env/lib/python3.12/site-packages/{wheel}", None)
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([runtime, blas, other]))
    changes = by_name(rightthreads.apply())
    assert (torch.intra, runtime.threads, blas.threads, other.threads) == (6, 6, 6, 2)
    for name in ("openmp (libomp.so)", "openblas 0.3.34 (libopenblas.so.0)"):
        assert (changes[name].action, changes[name].detail) == ("kept", "MKL_NUM_THREADS was set by you")
    assert changes["openmp (libgomp-1a2b.so.1)"].action == "set"


def test_without_torch_an_openmp_runtime_does_not_follow_the_mkl_variable(
    clean_env, limited, no_libraries, monkeypatch
):
    clean_env["MKL_NUM_THREADS"] = "6"
    runtime = FakeLib("openmp", 8, "/opt/env/lib/libomp.so", None)
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([runtime]))
    assert by_name(rightthreads.apply())["openmp (libomp.so)"].action == "set"
    assert runtime.threads == 2


@pytest.mark.parametrize("force", [False, True])
def test_a_skipped_variable_keeps_its_pool(clean_env, limited, no_libraries, monkeypatch, force):
    numexpr = FakeNumexpr()
    monkeypatch.setitem(sys.modules, "numexpr", numexpr)
    change = by_name(rightthreads.apply(skip=["NUMEXPR_NUM_THREADS"], force=force))["numexpr"]
    assert numexpr.threads == 8
    assert change.action == "kept"
    assert change.detail == "NUMEXPR_NUM_THREADS was skipped on request"


def test_torch_interop_refusal_is_reported(clean_env, limited, no_libraries, monkeypatch):
    torch = FakeTorch(interop_frozen=True)
    monkeypatch.setitem(sys.modules, "torch", torch)
    result = rightthreads.apply()
    change = by_name(result)["torch inter-op"]
    assert change.action == "failed"
    assert "Call apply() earlier" in change.detail
    assert torch.inter == 8
    assert torch.intra == 2
    assert "Could not resize torch inter-op." in result.summary()


@pytest.mark.parametrize("with_getter", [True, False])
def test_loaded_numexpr_is_resized(clean_env, limited, no_libraries, monkeypatch, with_getter):
    numexpr = FakeNumexpr(with_getter=with_getter)
    monkeypatch.setitem(sys.modules, "numexpr", numexpr)
    change = by_name(rightthreads.apply())["numexpr"]
    assert numexpr.threads == 2
    assert (change.before, change.after, change.action) == ("8", "2", "set")


@pytest.mark.parametrize("with_getter", [True, False])
@pytest.mark.parametrize("force", [True, False])
def test_numexpr_is_not_resized_while_other_threads_run(
    clean_env, limited, no_libraries, monkeypatch, another_thread, with_getter, force
):
    # Its setter does not wait for an expression another thread computes, and
    # both then hang. test_real_numexpr_in_use_by_other_threads runs that.
    numexpr = FakeNumexpr(with_getter=with_getter)
    monkeypatch.setitem(sys.modules, "numexpr", numexpr)
    result = rightthreads.apply(force=force)
    change = by_name(result)["numexpr"]
    assert (change.action, change.before, change.after, numexpr.threads) == ("failed", "8", "8", 8)
    assert change.detail == (
        "numexpr can hang when it is resized while other threads run. Call apply() before importing numexpr."
    )
    assert result.summary().endswith("Could not resize numexpr.")
    assert os.environ["OMP_NUM_THREADS"] == "2"


def test_a_small_enough_numexpr_needs_no_resize_while_other_threads_run(
    clean_env, limited, no_libraries, monkeypatch, another_thread
):
    monkeypatch.setitem(sys.modules, "numexpr", FakeNumexpr(threads=2))
    change = by_name(rightthreads.apply())["numexpr"]
    assert (change.action, change.detail) == ("left", "already small enough")


def test_torch_says_what_a_resize_does_not_reach_while_other_threads_run(
    clean_env, limited, no_libraries, monkeypatch, another_thread
):
    torch = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    result = rightthreads.apply()
    change = by_name(result)["torch intra-op"]
    assert (change.action, torch.intra) == ("set", 2)
    assert change.detail == "other threads that have used PyTorch already keep their count"
    assert result.summary().endswith("Resized 2 loaded pools.")


def test_a_program_with_one_thread_is_told_nothing_of_other_threads(monkeypatch):
    monkeypatch.setattr(threading, "active_count", lambda: 1)
    monkeypatch.setattr(sys, "_current_frames", lambda: {1: None})
    assert OTHER_THREADS() is False
    # A thread that is about to start is counted before it runs.
    monkeypatch.setattr(threading, "active_count", lambda: 2)
    assert OTHER_THREADS() is True


def test_numexpr_follows_a_user_set_openmp_count(clean_env, limited, no_libraries, monkeypatch):
    clean_env["OMP_NUM_THREADS"] = "6"
    numexpr = FakeNumexpr(threads=6)
    monkeypatch.setitem(sys.modules, "numexpr", numexpr)
    change = by_name(rightthreads.apply())["numexpr"]
    assert numexpr.threads == 6
    assert change.action == "kept"
    assert change.detail == "OMP_NUM_THREADS was set by you"


@pytest.mark.parametrize("maximum", [None, "64"])
def test_a_numexpr_maximum_that_is_no_number_is_ignored(
    clean_env, limited, no_libraries, monkeypatch, maximum
):
    numexpr = FakeNumexpr()
    numexpr.MAX_THREADS = maximum
    monkeypatch.setitem(sys.modules, "numexpr", numexpr)
    change = by_name(rightthreads.apply())["numexpr"]
    assert (change.action, numexpr.threads) == ("set", 2)


@pytest.mark.parametrize("started", [True, False])
def test_a_numba_count_given_as_text_is_read_as_a_number(
    clean_env, limited, no_libraries, monkeypatch, started
):
    numba = FakeNumba(monkeypatch, started=started)
    numba.config.NUMBA_NUM_THREADS = numba.parallel.NUM_THREADS = "8"
    change = by_name(rightthreads.apply())["numba"]
    assert (change.before, change.after, change.action) == ("8", "2", "set")


@pytest.mark.parametrize(("count", "error"), [("eight", "ValueError"), (None, "TypeError")])
def test_an_unreadable_numba_count_is_a_failed_row_and_not_an_exception(
    clean_env, limited, no_libraries, monkeypatch, mishaps, count, error
):
    numba, torch = FakeNumba(monkeypatch), FakeTorch()
    numba.config.NUMBA_NUM_THREADS = count
    monkeypatch.setitem(sys.modules, "torch", torch)
    changes = by_name(rightthreads.apply())
    assert changes["numba"].action == "failed"
    assert changes["numba"].detail.startswith(f"{error}: ")
    assert (torch.intra, os.environ["OMP_NUM_THREADS"]) == (2, "2")
    mishaps.clear()


def test_a_numba_that_has_started_is_masked_down(clean_env, limited, no_libraries, monkeypatch):
    numba = FakeNumba(monkeypatch, pool=8)
    result = rightthreads.apply()
    change = by_name(result)["numba"]
    assert numba.mask == 2
    assert (change.before, change.after, change.action) == ("8", "2", "set")
    # The mask belongs to the thread that set it.
    assert change.detail == CALLING_THREAD
    assert result.summary().endswith("Resized 1 loaded pool, for the calling thread only.")


def test_numbas_variable_is_left_alone_once_its_threads_run(clean_env, limited, no_libraries, monkeypatch):
    # Numba reads NUMBA_NUM_THREADS again at its next compile and raises when
    # the number is not the one its threads started with.
    numba = FakeNumba(monkeypatch, pool=8)
    result = rightthreads.apply()
    variable = by_name(result)["NUMBA_NUM_THREADS"]
    assert "NUMBA_NUM_THREADS" not in os.environ
    assert "NUMBA_NUM_THREADS" not in os.environ[MARKER]
    assert (variable.action, variable.before, variable.after) == ("left", None, None)
    assert variable.detail == "Numba's threads are running, and it refuses a new value at its next compile"
    assert result.summary().startswith(
        "rightthreads: 2 CPUs (cgroup v2 quota of 2 CPUs on a machine with 8). Set 7 variables to 2."
    )
    assert os.environ["OMP_NUM_THREADS"] == "2"
    numba.compile()


def test_numbas_variable_is_set_when_it_is_what_numba_started_with(
    clean_env, limited, no_libraries, monkeypatch
):
    FakeNumba(monkeypatch, pool=2)
    result = rightthreads.apply()
    assert os.environ["NUMBA_NUM_THREADS"] == "2"
    assert by_name(result)["NUMBA_NUM_THREADS"].action == "set"
    assert by_name(result)["numba"].action == "left"


def test_numbas_variable_from_an_outer_call_is_not_changed_once_its_threads_run(
    clean_env, limited, no_libraries, monkeypatch
):
    rightthreads.apply(cpus=8)
    FakeNumba(monkeypatch, pool=8)
    result = rightthreads.apply(cpus=2)
    assert os.environ["NUMBA_NUM_THREADS"] == "8"
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert (by_name(result)["NUMBA_NUM_THREADS"].action, by_name(result)["numba"].after) == ("left", "2")


@pytest.mark.parametrize("started", [True, False])
def test_numbas_variable_set_by_the_user_is_still_kept(
    clean_env, limited, no_libraries, monkeypatch, started
):
    clean_env["NUMBA_NUM_THREADS"] = "8"
    numba = FakeNumba(monkeypatch, pool=8, started=started)
    changes = by_name(rightthreads.apply())
    assert changes["NUMBA_NUM_THREADS"].action == "kept"
    assert (changes["numba"].action, numba.get_num_threads()) == ("kept", 8)


def test_a_numba_that_has_not_started_takes_the_count_as_it_does_before_its_import(
    clean_env, limited, no_libraries, monkeypatch
):
    # Numba's own setter would start 8 threads here. Worker processes forked
    # after that are stopped at their first parallel call.
    numba = FakeNumba(monkeypatch, pool=8, started=False)
    result = rightthreads.apply()
    assert numba.launched_with is None
    change, variable = by_name(result)["numba"], by_name(result)["NUMBA_NUM_THREADS"]
    assert (change.before, change.after, change.action, change.detail) == ("8", "2", "set", "")
    assert (variable.action, os.environ["NUMBA_NUM_THREADS"]) == ("set", "2")
    assert "NUMBA_NUM_THREADS" in os.environ[MARKER]
    assert result.summary().endswith("Set 8 variables to 2. Resized 1 loaded pool.")

    numba.compile()
    assert (numba.get_num_threads(), numba.launched_with, numba.config.NUMBA_NUM_THREADS) == (2, 2, 2)
    # Its setter knows the new maximum, also when it is called from compiled code.
    numba.set_num_threads(1)
    with pytest.raises(ValueError, match="between 1 and 2"):
        numba.set_num_threads(3)
    assert numba.overloads[numba.parallel.snt_check] is numba.parallel.snt_check


def test_a_numba_that_has_not_started_can_be_sized_again_and_made_larger(
    clean_env, unlimited, no_libraries, monkeypatch
):
    numba = FakeNumba(monkeypatch, pool=8, started=False)
    for count in (4, 2):
        change = by_name(rightthreads.apply(cpus=count))["numba"]
        assert (change.action, numba.parallel.NUM_THREADS) == ("set", count)
        numba.compile()
    rightthreads.apply(cpus=12, force=True)
    assert (numba.get_num_threads(), numba.launched_with, os.environ["NUMBA_NUM_THREADS"]) == (12, 12, "12")


def test_settings_the_program_made_on_numbas_config_survive(clean_env, limited, no_libraries, monkeypatch):
    # Numba reads every setting from the environment again when it finds one
    # of its variables changed. The change here must not count as one.
    numba = FakeNumba(monkeypatch, pool=8, started=False)
    numba.config.THREADING_LAYER = "workqueue"
    rightthreads.apply()
    numba.compile()
    assert (numba.config.THREADING_LAYER, numba.config.NUMBA_NUM_THREADS) == ("workqueue", 2)


@pytest.mark.parametrize(("pool", "action"), [(1, "left"), (4, "kept")])
def test_a_numba_that_keeps_its_count_does_not_get_the_variable(
    clean_env, limited, no_libraries, monkeypatch, pool, action
):
    # 4 on 8 CPUs is a count from Numba's own file, .numba_config.yaml.
    numba = FakeNumba(monkeypatch, pool=pool, started=False)
    changes = by_name(rightthreads.apply())
    assert changes["numba"].action == action
    assert changes["NUMBA_NUM_THREADS"].detail == "Numba is already imported and keeps the count it has"
    assert "NUMBA_NUM_THREADS" not in os.environ
    numba.compile()
    assert (numba.get_num_threads(), numba.config.NUMBA_NUM_THREADS) == (pool, pool)


def test_numba_and_its_variable_are_left_alone_with_runtime_false(
    clean_env, limited, no_libraries, monkeypatch
):
    numba = FakeNumba(monkeypatch, pool=8, started=False)
    variable = by_name(rightthreads.apply(runtime=False))["NUMBA_NUM_THREADS"]
    assert (variable.action, numba.launched_with, numba.parallel.NUM_THREADS) == ("left", None, 8)
    assert "NUMBA_NUM_THREADS" not in os.environ


def test_a_numba_with_other_private_names_is_not_started(clean_env, limited, no_libraries, monkeypatch):
    numba = FakeNumba(monkeypatch, pool=8, started=False)
    del numba.parallel.gen_snt_check
    changes = by_name(rightthreads.apply())
    assert changes["numba"].action == "failed"
    assert changes["numba"].detail == (
        "This version of Numba cannot be resized before its threads start. "
        "Call apply() before importing numba."
    )
    assert changes["NUMBA_NUM_THREADS"].action == "left"
    assert (numba.launched_with, numba.config.NUMBA_NUM_THREADS) == (None, 8)
    # Nor is one that does not say whether its threads run.
    monkeypatch.delitem(sys.modules, _apply._NUMBA_PARALLEL)
    changes = by_name(rightthreads.apply())
    assert (changes["numba"].action, numba.launched_with) == ("failed", None)
    assert changes["NUMBA_NUM_THREADS"].detail == "Numba is already imported and keeps the count it has"


def test_a_numba_that_refuses_the_new_check_keeps_its_count(
    clean_env, limited, no_libraries, monkeypatch, mishaps
):
    numba = FakeNumba(monkeypatch, pool=8, started=False)

    def overload(function):
        raise TypeError("overload() takes 2 arguments")

    numba.extending.overload = overload
    changes = by_name(rightthreads.apply())
    assert changes["numba"].detail == "TypeError: overload() takes 2 arguments"
    mishaps.clear()
    assert (numba.config.NUMBA_NUM_THREADS, numba.parallel.NUM_THREADS) == (8, 8)
    assert "NUMBA_NUM_THREADS" not in os.environ
    numba.compile()


def test_numba_is_not_pushed_past_its_pool(clean_env, limited, no_libraries, monkeypatch):
    numba = FakeNumba(monkeypatch, pool=2, mask=1)
    change = by_name(rightthreads.apply(cpus=4, force=True))["numba"]
    assert numba.mask == 2
    assert change.after == "2"


class FakePyArrow(types.ModuleType):
    def __init__(self, threads=8):
        super().__init__("pyarrow")
        self.threads = threads

    def cpu_count(self):
        return self.threads

    def set_cpu_count(self, n):
        self.threads = n


def test_loaded_pyarrow_is_resized(clean_env, limited, no_libraries, monkeypatch):
    pyarrow = FakePyArrow()
    monkeypatch.setitem(sys.modules, "pyarrow", pyarrow)
    change = by_name(rightthreads.apply())["pyarrow"]
    assert (change.before, change.after, change.action, change.detail) == ("8", "2", "set", "")
    assert pyarrow.threads == 2


def test_a_pyarrow_pool_the_user_or_the_program_sized_is_kept(clean_env, limited, no_libraries, monkeypatch):
    pyarrow = FakePyArrow(threads=6)
    monkeypatch.setitem(sys.modules, "pyarrow", pyarrow)
    change = by_name(rightthreads.apply())["pyarrow"]
    assert (change.action, change.detail, pyarrow.threads) == ("kept", SIZED_BY_PROGRAM, 6)
    clean_env["OMP_NUM_THREADS"] = "6"
    change = by_name(rightthreads.apply())["pyarrow"]
    assert (change.action, change.detail, pyarrow.threads) == ("kept", "OMP_NUM_THREADS was set by you", 6)
    rightthreads.apply(force=True)
    assert pyarrow.threads == 2


@pytest.mark.parametrize(("limit", "action"), [("6", "set"), ("0", "kept"), ("many", "kept")])
def test_pyarrow_at_openmps_thread_limit_is_resized(
    clean_env, limited, no_libraries, monkeypatch, limit, action
):
    # PyArrow starts at most OMP_THREAD_LIMIT threads, and passes over a value that is no count.
    monkeypatch.setenv("OMP_THREAD_LIMIT", limit)
    monkeypatch.setitem(sys.modules, "pyarrow", FakePyArrow(threads=6))
    assert by_name(rightthreads.apply())["pyarrow"].action == action


def test_tensorflow_before_it_starts(clean_env, limited, no_libraries, monkeypatch):
    tf = FakeTensorFlow()
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    changes = by_name(rightthreads.apply())
    assert (tf.intra, tf.inter) == (2, 2)
    assert changes["tensorflow intra-op"].before == "auto"
    assert changes["tensorflow intra-op"].after == "2"
    assert changes["tensorflow inter-op"].action == "set"


def test_tensorflow_after_it_started(clean_env, limited, no_libraries, monkeypatch):
    tf = FakeTensorFlow(started=True)
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    change = by_name(rightthreads.apply())["tensorflow intra-op"]
    assert change.action == "failed"
    assert "Call apply() earlier" in change.detail
    assert tf.intra == 0


def tensorflow_with_context(monkeypatch, looked_for_devices=False, config=None, **sizes):
    """TensorFlow and the module that keeps its settings. Its getters may not be called."""
    context = types.SimpleNamespace(
        _physical_devices=[] if looked_for_devices else None,
        _config=config,
        _intra_op_parallelism_threads=sizes.get("intra"),
        _inter_op_parallelism_threads=sizes.get("inter"),
    )

    def getter():
        raise AssertionError("this makes TensorFlow look for GPUs")

    def setter(name):
        return lambda count: setattr(context, name, count)

    tf = FakeTensorFlow()
    for kind in ("intra", "inter"):
        name = f"{kind}_op_parallelism_threads"
        setattr(tf.config.threading, f"get_{name}", getter)
        setattr(tf.config.threading, f"set_{name}", setter(f"_{name}"))
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    monkeypatch.setitem(sys.modules, TF_CONTEXT, types.SimpleNamespace(context=lambda: context))
    return tf, context


def test_tensorflow_is_sized_without_making_it_look_for_gpus(clean_env, limited, no_libraries, monkeypatch):
    # A process forked after TensorFlow has looked for them cannot use them.
    _, context = tensorflow_with_context(monkeypatch, inter=1)
    changes = by_name(rightthreads.apply())
    intra, inter = changes["tensorflow intra-op"], changes["tensorflow inter-op"]
    assert (intra.before, intra.after, intra.action) == ("auto", "2", "set")
    assert (inter.before, inter.action) == ("1", "left")
    assert context._physical_devices is None
    assert (context._intra_op_parallelism_threads, context._inter_op_parallelism_threads) == (2, 1)


def test_tensorflow_sizes_the_program_gave_it_are_seen_without_its_getters(
    clean_env, limited, no_libraries, monkeypatch
):
    # Through the setter, and through a ConfigProto.
    config = types.SimpleNamespace(intra_op_parallelism_threads=7, inter_op_parallelism_threads=7)
    tensorflow_with_context(monkeypatch, config=config, intra=6)
    changes = by_name(rightthreads.apply())
    for name, size in (("tensorflow intra-op", "6"), ("tensorflow inter-op", "7")):
        assert (changes[name].before, changes[name].action) == (size, "kept")
        assert changes[name].detail == SIZED_BY_PROGRAM


@pytest.mark.parametrize("why", ["it has looked for devices", "it keeps its settings elsewhere"])
def test_tensorflows_getters_are_asked_where_that_is_the_way(
    clean_env, limited, no_libraries, monkeypatch, why
):
    tf, context = tensorflow_with_context(monkeypatch, looked_for_devices=why == "it has looked for devices")
    if why != "it has looked for devices":
        del context._physical_devices
    sizes = tf.config.threading
    sizes.get_intra_op_parallelism_threads = lambda: context._intra_op_parallelism_threads or 0
    sizes.get_inter_op_parallelism_threads = lambda: 6
    changes = by_name(rightthreads.apply())
    assert (changes["tensorflow intra-op"].before, changes["tensorflow intra-op"].after) == ("auto", "2")
    assert (changes["tensorflow inter-op"].before, changes["tensorflow inter-op"].action) == ("6", "kept")


def test_a_tensorflow_that_started_with_our_variables_is_no_failure(
    clean_env, limited, no_libraries, monkeypatch
):
    # Under `rightthreads run`, or with a first call before the import.
    rightthreads.apply()
    monkeypatch.setitem(sys.modules, "tensorflow", FakeTensorFlow(started=True))
    result = rightthreads.apply()
    changes = by_name(result)
    for kind, variable in (("intra", "TF_NUM_INTRAOP_THREADS"), ("inter", "TF_NUM_INTEROP_THREADS")):
        change = changes[f"tensorflow {kind}-op"]
        assert (change.before, change.action, change.detail) == (
            "auto",
            "left",
            f"it started with {variable}=2",
        )
    assert "Could not" not in result.summary()
    # A smaller count does not reach it any more.
    assert by_name(rightthreads.apply(cpus=1))["tensorflow intra-op"].action == "failed"


def test_a_tensorflow_that_may_have_started_before_our_variables_is_a_failure_each_time(
    clean_env, limited, no_libraries, monkeypatch
):
    monkeypatch.setitem(sys.modules, "tensorflow", FakeTensorFlow(started=True))
    for _ in range(2):
        assert by_name(rightthreads.apply())["tensorflow intra-op"].action == "failed"


def test_a_started_tensorflow_the_program_made_larger_is_a_failure(
    clean_env, limited, no_libraries, monkeypatch
):
    # It started with our variables, but it says itself that this is not its size any more.
    rightthreads.apply()
    monkeypatch.setitem(sys.modules, "tensorflow", FakeTensorFlow(started=True, intra=8, inter=8))
    change = by_name(rightthreads.apply())["tensorflow intra-op"]
    assert (change.before, change.after, change.action) == ("8", "8", "failed")


@pytest.mark.parametrize(
    ("held", "force", "enough"),
    [("1", False, True), ("2", False, True), ("3", False, False), ("1", True, False), ("2", True, True)],
)
def test_the_count_a_library_started_with_is_enough_or_not(clean_env, held, force, enough):
    clean_env.update({"TF_NUM_INTRAOP_THREADS": held, MARKER: f"{held}:TF_NUM_INTRAOP_THREADS"})
    pool = _apply._Pool("tensorflow", ("TF_NUM_INTRAOP_THREADS",), lambda: None, lambda count: None)
    given = _apply._sized_at_start(pool, 2, force)
    assert given == (f"TF_NUM_INTRAOP_THREADS={held}" if enough else None)


def test_force_takes_only_the_exact_size_tensorflow_started_with(
    clean_env, unlimited, no_libraries, monkeypatch
):
    rightthreads.apply(cpus=2)
    monkeypatch.setitem(sys.modules, "tensorflow", FakeTensorFlow(started=True))
    assert by_name(rightthreads.apply(cpus=2, force=True))["tensorflow intra-op"].action == "left"
    assert by_name(rightthreads.apply(cpus=4, force=True))["tensorflow intra-op"].action == "failed"


def test_tensorflow_pool_the_user_already_made_small(clean_env, limited, no_libraries, monkeypatch):
    tf = FakeTensorFlow(intra=1, inter=1)
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    assert by_name(rightthreads.apply())["tensorflow intra-op"].action == "left"
    assert tf.intra == 1


def loaded_polars(monkeypatch, size, runs=True):
    """A loaded Polars. None for a size that may not be asked for."""

    def thread_pool_size():
        assert size is not None, "this starts the threads of Polars"
        return size

    polars = types.ModuleType("polars")
    polars.thread_pool_size = thread_pool_size
    monkeypatch.setitem(sys.modules, "polars", polars)
    monkeypatch.setattr(_apply, "_polars_runs", lambda: runs)


def test_a_polars_that_runs_cannot_be_resized(clean_env, limited, no_libraries, monkeypatch):
    loaded_polars(monkeypatch, 8)
    result = rightthreads.apply()
    change = by_name(result)["polars"]
    assert (change.before, change.after, change.action) == ("8", "8", "failed")
    assert change.detail == "Polars cannot be resized. Call apply() before importing polars."
    assert result.summary().endswith("Could not resize polars.")


def test_a_polars_that_runs_and_already_fits_is_left(clean_env, limited, no_libraries, monkeypatch):
    loaded_polars(monkeypatch, 2)
    change = by_name(rightthreads.apply())["polars"]
    assert (change.action, change.detail) == ("left", "already small enough")


@pytest.mark.parametrize("force", [True, False])
def test_a_polars_that_does_not_run_is_not_asked_for_its_size(
    clean_env, limited, no_libraries, monkeypatch, force
):
    # Asking starts its threads, and a process forked after that hangs at its
    # first query. test_real_worker_processes_forked_after_apply_still_run has it.
    loaded_polars(monkeypatch, None, runs=False)
    result = rightthreads.apply(force=force)
    change = by_name(result)["polars"]
    assert (change.kind, change.before, change.after, change.action) == ("runtime", None, None, "left")
    assert change.detail == (
        "size not read, because asking starts its threads. Call apply() before importing polars"
    )
    assert "polars" not in result.summary()
    assert "  polars  -  left: size not read" in str(result)
    assert os.environ["POLARS_MAX_THREADS"] == "2"


@pytest.mark.parametrize(
    ("names", "variable", "runs"),
    [
        (["python", "polars-3", "polars-0"], None, True),
        (["python", "jemalloc_bg_thd", "polars-ooc-clea"], None, False),
        (["python", "polars-0"], "frames", False),
        (["python", "frames-0"], "frames", True),
        # Linux keeps 15 characters of a name.
        (["python", "quite-a-long-na"], "quite-a-long-name", True),
    ],
)
def test_a_running_polars_is_known_by_the_name_of_its_first_thread(
    monkeypatch, tmp_path, names, variable, runs
):
    monkeypatch.delenv("POLARS_THREAD_NAME", raising=False)
    if variable:
        monkeypatch.setenv("POLARS_THREAD_NAME", variable)
    for number, name in enumerate(names):
        (tmp_path / str(number)).mkdir()
        (tmp_path / str(number) / "comm").write_text(name + "\n")
    (tmp_path / "99").mkdir()  # A thread that has just ended.
    monkeypatch.setattr(_apply, "_TASKS", str(tmp_path))
    assert _apply._polars_runs() is runs


def test_polars_counts_as_not_running_where_threads_cannot_be_listed(monkeypatch, tmp_path):
    monkeypatch.setattr(_apply, "_TASKS", str(tmp_path / "missing"))
    assert _apply._polars_runs() is False


def test_threadpoolctl_pools_are_resized_and_control_is_released(
    clean_env, limited, no_libraries, monkeypatch
):
    blas = FakeLib("openblas", 8, "/site-packages/numpy.libs/libscipy_openblas64_.so", "0.3.30")
    omp = FakeLib("openmp", 8, "/usr/lib/libgomp.so.1", None)
    small = FakeLib("mkl", 1, "/opt/libmkl_rt.so", "2025.0")
    module = fake_threadpoolctl([blas, omp, small])
    monkeypatch.setitem(sys.modules, "threadpoolctl", module)
    changes = by_name(rightthreads.apply())
    assert (blas.threads, omp.threads, small.threads) == (2, 2, 1)
    assert changes["openblas 0.3.30 (libscipy_openblas64_.so)"].action == "set"
    assert changes["openmp (libgomp.so.1)"].action == "set"
    assert changes["mkl 2025.0 (libmkl_rt.so)"].action == "left"
    assert module.released == 2


def test_threadpoolctl_pools_come_in_one_order_on_every_run(clean_env, limited, no_libraries, monkeypatch):
    # threadpoolctl 3.8 lists the libraries in the order of a set, which
    # changes from one process to the next.
    names = []
    for turn in range(3):
        libs = [
            FakeLib("openmp", 8, "/x/libgomp.so.1", None),
            FakeLib("openblas", 8, "/x/libscipy_openblas64_.so"),
            FakeLib("mkl", 8, "/x/libmkl_rt.so"),
        ]
        libs = libs[turn:] + libs[:turn]
        monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl(libs))
        changes = rightthreads.apply(force=True).changes
        names.append([change.name for change in changes if change.kind == "runtime"])
    assert names[0] == [
        "mkl 1.0 (libmkl_rt.so)",
        "openblas 1.0 (libscipy_openblas64_.so)",
        "openmp (libgomp.so.1)",
    ]
    assert names[1] == names[2] == names[0]


def test_two_pools_with_nothing_to_tell_them_apart_are_both_resized(
    clean_env, limited, no_libraries, monkeypatch
):
    libs = [FakeLib("openmp", 8, None, None), FakeLib("openmp", 8, None, None)]
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl(libs))
    rows = [change for change in rightthreads.apply().changes if change.kind == "runtime"]
    assert [(row.name, row.action) for row in rows] == [("openmp", "set")] * 2
    assert [lib.threads for lib in libs] == [2, 2]


def test_a_resize_that_reaches_only_the_calling_thread_says_so(clean_env, limited, no_libraries, monkeypatch):
    # threadpoolctl resizes an OpenBLAS with threads of its own for the whole
    # process. An OpenMP runtime, MKL and an OpenBLAS built on OpenMP are
    # resized for the thread that asks.
    libs = [
        FakeLib("openblas", 8, "/x/libscipy_openblas64_.so", layer="pthreads"),
        FakeLib("openblas", 8, "/x/libopenblas.so.0", layer="openmp"),
        FakeLib("openmp", 8, "/x/libgomp.so.1", None),
        FakeLib("mkl", 8, "/x/libmkl_rt.so", layer="intel"),
        FakeLib("blis", 8, "/x/libblis.so", layer="pthreads"),
    ]
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl(libs))
    monkeypatch.setitem(sys.modules, "torch", FakeTorch())
    result = rightthreads.apply()
    details = {change.name: change.detail for change in result.changes if change.kind == "runtime"}
    assert details == {
        "torch intra-op": "",
        "torch inter-op": "",
        "openblas 1.0 (libscipy_openblas64_.so)": "",
        "openblas 1.0 (libopenblas.so.0)": CALLING_THREAD,
        "openmp (libgomp.so.1)": CALLING_THREAD,
        "mkl 1.0 (libmkl_rt.so)": CALLING_THREAD,
        "blis 1.0 (libblis.so)": "",
    }
    assert result.summary().endswith("Resized 7 loaded pools, 3 of them for the calling thread only.")
    text = str(result)
    assert "  openmp (libgomp.so.1)                   8 -> 2  set: for the calling thread only" in text
    assert "  torch intra-op                          8 -> 2  set\n" in text


@pytest.mark.parametrize(
    "variable", ["OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS", "GOTO_NUM_THREADS"]
)
def test_an_openblas_built_on_openmp_does_not_read_its_own_variables(
    clean_env, limited, no_libraries, monkeypatch, variable
):
    # As the OpenBLAS of Fedora, and of Debian's libopenblas0-openmp. It
    # started with one thread for each CPU, whatever these variables hold.
    monkeypatch.setenv(variable, "6")
    on_openmp = FakeLib("openblas", 8, "/usr/lib64/libopenblaso-r0.3.29.so", "0.3.29", layer="openmp")
    with_threads = FakeLib("openblas", 6, "/usr/lib64/libopenblasp-r0.3.29.so", "0.3.29", layer="pthreads")
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([on_openmp, with_threads]))
    changes = by_name(rightthreads.apply())
    assert (on_openmp.threads, with_threads.threads) == (2, 6)
    assert changes["openblas 0.3.29 (libopenblaso-r0.3.29.so)"].action == "set"
    assert changes["openblas 0.3.29 (libopenblasp-r0.3.29.so)"].detail == f"{variable} was set by you"


def test_an_openblas_built_on_openmp_follows_openmps_variable(clean_env, limited, no_libraries, monkeypatch):
    clean_env["OMP_NUM_THREADS"] = "6"
    clean_env["OPENBLAS_NUM_THREADS"] = "1"
    blas = FakeLib("openblas", 6, "/usr/lib64/libopenblaso-r0.3.29.so", "0.3.29", layer="openmp")
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([blas]))
    change = by_name(rightthreads.apply())["openblas 0.3.29 (libopenblaso-r0.3.29.so)"]
    assert (change.action, change.detail, blas.threads) == ("kept", "OMP_NUM_THREADS was set by you", 6)


def test_the_first_number_of_a_list_fixes_a_pools_size(clean_env, limited, no_libraries, monkeypatch):
    # "4,2" gives 4 threads, and 2 to a parallel region inside of a region.
    clean_env["OMP_NUM_THREADS"] = "4,2"
    openmp = FakeLib("openmp", 4, "/usr/lib/libgomp.so.1", None)
    late = FakeLib("openmp", 8, "/usr/lib/libomp.so.5", None)
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([openmp, late]))
    changes = by_name(rightthreads.apply())
    kept, resized = changes["openmp (libgomp.so.1)"], changes["openmp (libomp.so.5)"]
    assert (kept.action, kept.after, openmp.threads) == ("kept", "4", 4)
    assert (resized.action, resized.after, late.threads) == ("set", "4", 4)


@pytest.mark.parametrize("backend", ["openblas", "reference"])
def test_flexiblas_has_no_row_because_it_hands_each_call_on(
    clean_env, limited, no_libraries, monkeypatch, tmp_path, backend
):
    # Fedora's NumPy uses FlexiBLAS. The BLAS behind it has the threads, and
    # has a row when threadpoolctl knows its kind.
    numpy_wheel(tmp_path, monkeypatch, blas="flexiblas", bundled=False)
    front = FakeLib("flexiblas", 8, "/usr/lib64/libflexiblas.so.3.5", "3.5.0")
    fallback = FakeLib("flexiblas", 8, "/usr/lib64/flexiblas/libflexiblas_fallback_lapack.so", "3.5.0")
    blas = FakeLib("openblas", 8, "/usr/lib64/libopenblaso-r0.3.29.so", "0.3.29", layer="openmp")
    libs = [front, fallback, blas] if backend == "openblas" else [front, fallback]
    threadpoolctl_listing(monkeypatch, libs)
    rows = [change for change in rightthreads.apply().changes if change.kind == "runtime"]
    if backend == "openblas":
        assert [(row.name, row.action) for row in rows] == [
            ("openblas 0.3.29 (libopenblaso-r0.3.29.so)", "set")
        ]
        assert blas.threads == 2
    else:
        assert rows == []


def test_threadpoolctl_without_the_release_call(clean_env, limited, no_libraries, monkeypatch):
    blas = FakeLib("openblas", 8, "/x/libopenblas.so")
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([blas], with_release=False))
    rightthreads.apply()
    assert blas.threads == 2


@pytest.mark.parametrize(
    ("variable", "api", "kept"),
    [
        ("OPENBLAS_NUM_THREADS", "openblas", True),
        ("OMP_NUM_THREADS", "openblas", True),
        ("OMP_NUM_THREADS", "mkl", True),
        ("OMP_NUM_THREADS", "blis", True),
        ("OMP_NUM_THREADS", "openmp", True),
        ("MKL_NUM_THREADS", "openblas", False),
        ("OPENBLAS_NUM_THREADS", "openmp", False),
    ],
)
def test_threadpoolctl_pool_follows_the_variable_that_governs_it(
    clean_env, limited, no_libraries, monkeypatch, variable, api, kept
):
    clean_env[variable] = "6"
    # A variable that governs the pool sized it. One that does not left it at
    # the library's own size, one thread per CPU.
    lib = FakeLib(api, 6 if kept else 8, f"/x/lib{api}.so")
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([lib]))
    change = by_name(rightthreads.apply())[f"{api} 1.0 (lib{api}.so)"]
    assert (change.action == "kept") is kept
    assert lib.threads == (6 if kept else 2)


@pytest.mark.parametrize(
    ("alias", "api"),
    [("OPENBLAS_DEFAULT_NUM_THREADS", "openblas"), ("GOTO_NUM_THREADS", "openblas"), ("BLIS_NT", "blis")],
)
def test_a_pool_sized_through_an_older_variable_name_is_kept(
    clean_env, limited, no_libraries, monkeypatch, alias, api
):
    monkeypatch.setenv(alias, "6")
    lib = FakeLib(api, 6, f"/x/lib{api}.so")
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([lib]))
    change = by_name(rightthreads.apply())[f"{api} 1.0 (lib{api}.so)"]
    assert change.action == "kept"
    assert change.detail == f"{alias} was set by you"
    assert lib.threads == 6
    assert rightthreads.apply(force=True).changed
    assert lib.threads == 2


def test_shared_pool_resized_by_an_earlier_setter_is_reported_as_set(
    clean_env, limited, no_libraries, monkeypatch
):
    # torch.set_num_threads also shrinks the OpenMP pool that threadpoolctl sees.
    omp = FakeLib("openmp", 8, "/x/libgomp.so.1", None)

    class SharedTorch(FakeTorch):
        def set_num_threads(self, n):
            self.intra = n
            omp.threads = n

    monkeypatch.setitem(sys.modules, "torch", SharedTorch())
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([omp]))
    change = by_name(rightthreads.apply())["openmp (libgomp.so.1)"]
    assert (change.before, change.after, change.action) == ("8", "2", "set")


def test_a_library_that_ignores_the_setter_is_reported(clean_env, limited, no_libraries, monkeypatch):
    stuck = FakeLib("openblas", 8, "/x/libopenblas.so", stuck=True)
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([stuck]))
    change = by_name(rightthreads.apply())["openblas 1.0 (libopenblas.so)"]
    assert change.action == "failed"
    assert change.detail == "asked for 2, the library reports 8"


def test_missing_threadpoolctl_is_reported_when_numpy_is_loaded(
    clean_env, limited, no_libraries, monkeypatch
):
    monkeypatch.setitem(sys.modules, "numpy", types.ModuleType("numpy"))
    result = rightthreads.apply()
    change = by_name(result)["numpy"]
    assert change.action == "failed"
    assert "threadpoolctl is not installed" in change.detail


def test_missing_threadpoolctl_is_silent_when_nothing_is_loaded(clean_env, limited, no_libraries):
    assert all(change.kind == "env" for change in rightthreads.apply().changes)


def test_a_module_whose_import_is_blocked_is_not_loaded(clean_env, limited, no_libraries, monkeypatch):
    # None in sys.modules makes an import fail.
    for name in ("numpy", "scipy", "sklearn", "torch", "numexpr", "numba", "pyarrow", "tensorflow", "polars"):
        monkeypatch.setitem(sys.modules, name, None)
    result = rightthreads.apply()
    assert all(change.kind == "env" for change in result.changes)
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert not _apply._set_late
    threadpoolctl_listing(monkeypatch, [])
    assert all(change.kind == "env" for change in rightthreads.apply().changes)


# --- NumPy's BLAS when threadpoolctl does not list it --------------------------

NOT_LISTED = "threadpoolctl 3.8.0 does not list NumPy's BLAS ({}), so it keeps its size"


def numpy_wheel(tmp_path, monkeypatch, blas="scipy-openblas", found=True, bundled=True):
    """A loaded NumPy laid out as its wheel installs it, with its BLAS in numpy.libs."""
    site = tmp_path / "site-packages"
    (site / "numpy").mkdir(parents=True)
    if bundled:
        (site / "numpy.libs").mkdir()
    numpy = types.ModuleType("numpy")
    numpy.__file__ = str(site / "numpy" / "__init__.py")
    numpy.__config__ = types.SimpleNamespace(
        CONFIG={"Build Dependencies": {"blas": {"name": blas, "found": found}}}
    )
    monkeypatch.setitem(sys.modules, "numpy", numpy)
    return site


def threadpoolctl_listing(monkeypatch, libs, version="3.8.0"):
    module = fake_threadpoolctl(libs)
    module.__version__ = version
    monkeypatch.setitem(sys.modules, "threadpoolctl", module)
    return module


def test_numpys_blas_missing_from_threadpoolctl_is_reported(
    clean_env, limited, no_libraries, monkeypatch, tmp_path
):
    # threadpoolctl 3.4 and older do not find the OpenBLAS in NumPy 2 wheels.
    numpy_wheel(tmp_path, monkeypatch)
    threadpoolctl_listing(monkeypatch, [], version="3.4.0")
    result = rightthreads.apply()
    change = by_name(result)["numpy"]
    assert change.action == "failed"
    assert (
        change.detail
        == "threadpoolctl 3.4.0 does not list NumPy's BLAS (scipy-openblas), so it keeps its size"
    )
    assert result.summary().endswith("Set 8 variables to 2. Could not resize numpy.")


def test_numpys_blas_listed_by_threadpoolctl_is_resized(
    clean_env, limited, no_libraries, monkeypatch, tmp_path
):
    site = numpy_wheel(tmp_path, monkeypatch)
    blas = FakeLib("openblas", 8, str(site / "numpy.libs" / "libscipy_openblas64_-1b71.so"))
    threadpoolctl_listing(monkeypatch, [blas])
    changes = by_name(rightthreads.apply())
    assert "numpy" not in changes
    assert blas.threads == 2


def test_a_blas_that_came_with_torch_is_not_numpys(clean_env, limited, no_libraries, monkeypatch, tmp_path):
    site = numpy_wheel(tmp_path, monkeypatch)
    (site / "torch").mkdir()
    torch = FakeTorch()
    torch.__file__ = str(site / "torch" / "__init__.py")
    monkeypatch.setitem(sys.modules, "torch", torch)
    blas = FakeLib("openblas", 8, str(site / "torch" / "lib" / "libopenblas.so.0"))
    module = threadpoolctl_listing(monkeypatch, [blas])
    changes = by_name(rightthreads.apply())
    assert changes["numpy"].action == "failed"
    # What threadpoolctl does list is resized all the same.
    change = changes["openblas 1.0 (torch/lib/libopenblas.so.0)"]
    assert (change.action, change.before, change.after, blas.threads) == ("set", "8", "2", 2)
    assert module.released == 1


def test_a_blas_from_elsewhere_is_not_the_one_of_a_numpy_wheel(
    clean_env, limited, no_libraries, monkeypatch, tmp_path
):
    # The wheel brings its own BLAS. Another package has loaded the one of the system.
    numpy_wheel(tmp_path, monkeypatch)
    threadpoolctl_listing(monkeypatch, [FakeLib("openblas", 8, "/usr/lib/libopenblas.so.0")])
    changes = by_name(rightthreads.apply())
    assert (changes["numpy"].action, changes["numpy"].detail) == (
        "failed",
        NOT_LISTED.format("scipy-openblas"),
    )
    assert changes["openblas 1.0 (libopenblas.so.0)"].action == "set"


@pytest.mark.parametrize("folder", ["scipy/.dylibs", "scipy.libs"])
def test_a_blas_that_came_with_scipy_is_not_numpys(
    clean_env, limited, no_libraries, monkeypatch, tmp_path, folder
):
    # NumPy's wheels for macOS 14 run on Accelerate, and SciPy's may bring an OpenBLAS.
    site = numpy_wheel(tmp_path, monkeypatch, blas="accelerate", bundled=False)
    (site / "scipy").mkdir()
    scipy = types.ModuleType("scipy")
    scipy.__file__ = str(site / "scipy" / "__init__.py")
    monkeypatch.setitem(sys.modules, "scipy", scipy)
    blas = FakeLib("openblas", 8, str(site / folder / "libscipy_openblas.dylib"))
    threadpoolctl_listing(monkeypatch, [blas])
    change = by_name(rightthreads.apply())["numpy"]
    assert (change.action, change.detail) == ("failed", NOT_LISTED.format("accelerate"))
    assert blas.threads == 2


def test_a_numpy_without_a_blas_folder_counts_any_blas_listed(
    clean_env, limited, no_libraries, monkeypatch, tmp_path
):
    # A NumPy from conda or a distribution uses a BLAS from elsewhere.
    numpy_wheel(tmp_path, monkeypatch, blas="openblas", bundled=False)
    threadpoolctl_listing(monkeypatch, [FakeLib("openblas", 8, "/opt/env/lib/libopenblas.so.0")])
    assert "numpy" not in by_name(rightthreads.apply())


def test_a_numpy_on_accelerate_is_reported(clean_env, limited, no_libraries, monkeypatch, tmp_path):
    # threadpoolctl cannot resize Apple's Accelerate, which NumPy wheels for macOS 14 use.
    numpy_wheel(tmp_path, monkeypatch, blas="accelerate", bundled=False)
    threadpoolctl_listing(monkeypatch, [])
    change = by_name(rightthreads.apply(cpus=2))["numpy"]
    assert (change.action, change.detail) == ("failed", NOT_LISTED.format("accelerate"))


REFERENCE_BLAS = "/usr/lib/aarch64-linux-gnu/blas/libblas.so.3.12.1"


@pytest.mark.parametrize(
    ("blas", "mapped", "action", "detail"),
    [
        (
            "blas",
            REFERENCE_BLAS,
            "left",
            "its BLAS (libblas.so.3.12.1) is the reference BLAS, which has no threads",
        ),
        # BLIS, which has threads. threadpoolctl does not know it by this name.
        (
            "blas",
            "/usr/lib/aarch64-linux-gnu/blis-openmp/libblas.so.3",
            "failed",
            NOT_LISTED.format("blas"),
        ),
        ("blas", None, "failed", NOT_LISTED.format("blas")),
        # Another library may have loaded the reference BLAS.
        ("scipy-openblas", REFERENCE_BLAS, "failed", NOT_LISTED.format("scipy-openblas")),
    ],
)
def test_a_numpy_on_the_reference_blas_is_no_failure(
    clean_env, limited, no_libraries, monkeypatch, tmp_path, blas, mapped, action, detail
):
    # Debian's NumPy names its BLAS "blas" and runs on the one the system has.
    maps = tmp_path / "maps"
    if mapped:
        maps.write_text(
            "7f0000000000-7f0000010000 r-xp 00000000 fe:01 1234   /usr/lib/libc.so.6\n"
            f"7f0000020000-7f0000030000 r-xp 00000000 fe:01 1235   {mapped}\n"
        )
    monkeypatch.setattr(_apply, "_MAPPED_FILES", str(maps))
    numpy_wheel(tmp_path, monkeypatch, blas=blas, bundled=False)
    threadpoolctl_listing(monkeypatch, [])
    result = rightthreads.apply()
    change = by_name(result)["numpy"]
    assert (change.action, change.before, change.after, change.detail) == (action, None, None, detail)
    assert ("Could not resize" in result.summary()) is (action == "failed")


def test_a_numpy_that_does_not_name_its_blas_is_reported(
    clean_env, limited, no_libraries, monkeypatch, tmp_path
):
    # NumPy 1.25 and older keep another record of their build.
    numpy_wheel(tmp_path, monkeypatch)
    del sys.modules["numpy"].__config__.CONFIG
    threadpoolctl_listing(monkeypatch, [])
    change = by_name(rightthreads.apply())["numpy"]
    detail = "threadpoolctl 3.8.0 does not list NumPy's BLAS, so it keeps its size"
    assert (change.action, change.detail) == ("failed", detail)


def test_a_numpy_built_without_blas_gives_no_failure(clean_env, limited, no_libraries, monkeypatch, tmp_path):
    numpy_wheel(tmp_path, monkeypatch, found=False, bundled=False)
    threadpoolctl_listing(monkeypatch, [])
    assert "numpy" not in by_name(rightthreads.apply())


# --- variables the user set after the library was imported -------------------


def library_with_threads(monkeypatch, name, threads):
    """A loaded library of 8 threads or fewer, the name of its row, and a way to read its size."""
    if name == "torch":
        torch = FakeTorch(intra=threads, inter=1)
        monkeypatch.setitem(sys.modules, "torch", torch)
        return "torch intra-op", lambda: torch.intra
    if name == "numexpr":
        numexpr = FakeNumexpr(threads=threads)
        monkeypatch.setitem(sys.modules, "numexpr", numexpr)
        return "numexpr", lambda: numexpr.threads
    if name.startswith("numba"):
        numba = FakeNumba(monkeypatch, pool=threads, started=name == "numba, started")
        # Asking Numba itself would start its threads.
        parallel = numba.parallel
        return "numba", lambda: numba.mask if parallel._is_initialized else parallel.NUM_THREADS
    if name == "pyarrow":
        pyarrow = types.ModuleType("pyarrow")
        pyarrow.size = threads
        pyarrow.cpu_count = lambda: pyarrow.size
        pyarrow.set_cpu_count = lambda n: setattr(pyarrow, "size", n)
        monkeypatch.setitem(sys.modules, "pyarrow", pyarrow)
        return "pyarrow", lambda: pyarrow.size
    lib = FakeLib(name, threads, f"/x/lib{name}.so")
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([lib]))
    return f"{name} 1.0 (lib{name}.so)", lambda: lib.threads


LATE = [
    ("torch", "MKL_NUM_THREADS"),
    ("torch", "OMP_NUM_THREADS"),
    ("numexpr", "NUMEXPR_NUM_THREADS"),
    ("numexpr", "OMP_NUM_THREADS"),
    ("numba", "NUMBA_NUM_THREADS"),
    ("numba, started", "NUMBA_NUM_THREADS"),
    ("pyarrow", "OMP_NUM_THREADS"),
    ("openblas", "OPENBLAS_NUM_THREADS"),
    ("openblas", "GOTO_NUM_THREADS"),
    ("mkl", "MKL_NUM_THREADS"),
    ("blis", "BLIS_NT"),
    ("openmp", "OMP_NUM_THREADS"),
]


@pytest.mark.parametrize("count", [1, 5])
@pytest.mark.parametrize(("library", "variable"), LATE)
def test_a_count_you_set_after_the_import_is_given_to_the_pool(
    clean_env, limited, no_libraries, monkeypatch, library, variable, count
):
    # The library started one thread for each of the 8 CPUs, so it has not
    # read the variable. Your count goes before the 2 CPUs of the quota.
    row, size = library_with_threads(monkeypatch, library, 8)
    monkeypatch.setenv(variable, str(count))
    change = by_name(rightthreads.apply())[row]
    assert (change.action, change.before, change.after) == ("set", "8", str(count))
    assert change.detail.startswith(f"the count in {variable}, which you set")
    assert size() == count
    assert os.environ[variable] == str(count)
    # The next call finds the pool as the variable wants it.
    again = by_name(rightthreads.apply())[row]
    assert (again.action, again.detail, size()) == ("kept", f"{variable} was set by you", count)
    # force means the count, here as everywhere.
    rightthreads.apply(force=True)
    assert size() == 2


@pytest.mark.parametrize("started_with", [8, 5])
@pytest.mark.parametrize(("library", "variable"), LATE)
def test_a_count_you_change_between_two_calls_is_given_to_the_pool(
    clean_env, limited, no_libraries, monkeypatch, library, variable, started_with
):
    # Trying one count after another. The library started before the first
    # count was there (8), or read it (5). The program never sized the pool.
    row, size = library_with_threads(monkeypatch, library, started_with)
    monkeypatch.setenv(variable, "5")
    rightthreads.apply()
    assert size() == 5
    monkeypatch.setenv(variable, "3")
    change = by_name(rightthreads.apply())[row]
    assert (change.action, change.before, change.after, size()) == ("set", "5", "3", 3)
    # Without a count of yours, the one of the quota is back.
    monkeypatch.delenv(variable)
    change = by_name(rightthreads.apply())[row]
    assert (change.action, change.before, change.after, size()) == ("set", "3", "2", 2)


def test_a_count_that_was_there_before_the_import_is_known_too(clean_env, limited, no_libraries, monkeypatch):
    clean_env["OMP_NUM_THREADS"] = "5"
    rightthreads.apply()
    row, size = library_with_threads(monkeypatch, "openblas", 5)
    clean_env["OMP_NUM_THREADS"] = "3"
    assert by_name(rightthreads.apply())[row].action == "set"
    assert size() == 3


# A PyTorch that was imported while the variable held the count the process was started with.
STARTED = """
import os, sys, types
size = [int(os.environ["OMP_NUM_THREADS"])]
torch = sys.modules["torch"] = types.ModuleType("torch")
torch.get_num_threads = lambda: size[0]
torch.set_num_threads = lambda count: size.__setitem__(0, count)
torch.get_num_interop_threads = lambda: 1
torch.set_num_interop_threads = None
def change():
    {change}
{order}
result = rightthreads.apply(cpus=2, skip={skip})
print(size[0], [(c.action, c.before) for c in result.changes if c.name == "torch intra-op"])
"""


@pytest.mark.parametrize("order", ["import rightthreads; change()", "change(); import rightthreads"])
@pytest.mark.parametrize(
    ("change", "threads"),
    [("os.environ['OMP_NUM_THREADS'] = '3'", 3), ("del os.environ['OMP_NUM_THREADS']", 2)],
)
def test_a_count_the_process_started_with_is_not_taken_for_the_programs_size(change, threads, order):
    if order.startswith("change") and not os.path.exists(_apply._START_ENVIRONMENT):
        pytest.skip("this system does not show the environment a process was started with")
    # 61 is no count of CPUs, so without its history it would look like a size of the program's.
    code = STARTED.format(change=change, order=order, skip=[])
    env = {**os.environ, "OMP_NUM_THREADS": "61"}
    if order.startswith("import"):
        # Set by the program itself, so only the import of rightthreads can see it.
        del env["OMP_NUM_THREADS"]
        code = "import os; os.environ['OMP_NUM_THREADS'] = '61'" + code
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert done.stdout.strip() == f"{threads} [('set', '61')]"


def test_the_environment_the_process_started_with_is_read(tmp_path, monkeypatch):
    shown = tmp_path / "environ"
    shown.write_bytes(b"OMP_NUM_THREADS=8\0EMPTY=\0NO_SIGN\0X=a=b\0\xff=1\0")
    monkeypatch.setattr(_apply, "_START_ENVIRONMENT", str(shown))
    start = _apply._start_environment()
    assert (start["OMP_NUM_THREADS"], start["EMPTY"], start["X"]) == ("8", "", "a=b")
    monkeypatch.setattr(_apply, "_START_ENVIRONMENT", str(tmp_path / "missing"))
    assert _apply._start_environment() == {}


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize(("library", "variable"), LATE)
def test_a_pool_within_the_count_you_set_is_kept(
    clean_env, limited, no_libraries, monkeypatch, library, variable, threads
):
    row, size = library_with_threads(monkeypatch, library, threads)
    monkeypatch.setenv(variable, "4")
    change = by_name(rightthreads.apply())[row]
    assert (change.action, change.detail) == ("kept", f"{variable} was set by you")
    assert size() == threads


def test_a_pool_the_program_sized_is_not_given_a_count_set_later(
    clean_env, limited, no_libraries, monkeypatch
):
    # 6 is no size that OpenBLAS picks by itself on this machine.
    row, size = library_with_threads(monkeypatch, "openblas", 6)
    clean_env["OPENBLAS_NUM_THREADS"] = "1"
    change = by_name(rightthreads.apply())[row]
    assert (change.action, change.detail, size()) == ("kept", SIZED_BY_PROGRAM, 6)


def test_a_late_count_is_in_the_summary_and_the_table(clean_env, limited, no_libraries, monkeypatch):
    libs = [
        FakeLib("openblas", 8, "/x/libscipy_openblas64_.so", layer="pthreads"),
        FakeLib("openmp", 8, "/x/libgomp.so.1", None),
    ]
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl(libs))
    clean_env["OMP_NUM_THREADS"] = "1"
    result = rightthreads.apply()
    assert result.summary().endswith(
        "Set 7 variables to 2. Resized 2 loaded pools, 1 of them for the calling thread only. "
        "Kept OMP_NUM_THREADS=1 (set by you)."
    )
    text = str(result)
    assert "8 -> 1  set: the count in OMP_NUM_THREADS, which you set\n" in text
    assert text.endswith(
        "8 -> 1  set: the count in OMP_NUM_THREADS, which you set, for the calling thread only"
    )


def test_a_polars_that_runs_cannot_take_a_count_set_later(clean_env, limited, no_libraries, monkeypatch):
    loaded_polars(monkeypatch, 8)
    clean_env["POLARS_MAX_THREADS"] = "1"
    change = by_name(rightthreads.apply())["polars"]
    assert (change.action, change.before, change.after) == ("failed", "8", "8")
    assert change.detail == "Polars cannot be resized. Call apply() before importing polars."


# --- pools the program sized through the library's own setter ----------------


def test_pools_the_program_sized_through_their_setters_are_kept(
    clean_env, limited, no_libraries, monkeypatch
):
    # As after torch.set_num_threads(6), numexpr.set_num_threads(6) and
    # threadpool_limits(6, user_api="blas") on a machine with 8 CPUs.
    torch, numexpr = FakeTorch(intra=6), FakeNumexpr(threads=6)
    blas = FakeLib("openblas", 6, "/x/libscipy_openblas64_.so")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "numexpr", numexpr)
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([blas]))
    result = rightthreads.apply()
    changes = by_name(result)
    for name in ("torch intra-op", "numexpr", "openblas 1.0 (libscipy_openblas64_.so)"):
        assert (changes[name].action, changes[name].before, changes[name].detail) == (
            "kept",
            "6",
            SIZED_BY_PROGRAM,
        )
    assert (torch.intra, numexpr.threads, blas.threads) == (6, 6, 6)
    # The inter-op pool still has PyTorch's own size, so it is resized.
    assert (changes["torch inter-op"].action, torch.inter) == ("set", 2)
    assert result.summary().endswith("Resized 1 loaded pool. Kept 3 loaded pools that your program sized.")
    line = next(line for line in str(result).splitlines() if line.startswith("  torch intra-op "))
    assert line.endswith(" 6       kept: " + SIZED_BY_PROGRAM)
    rightthreads.apply(force=True)
    assert (torch.intra, numexpr.threads, blas.threads) == (2, 2, 2)


@pytest.mark.parametrize(
    ("detection", "size"),
    [
        (Detection(effective=2, decided_by="quota", machine=8, quota=2.0), 8),
        (Detection(effective=2, decided_by="quota", machine=8, affinity=6, quota=2.0), 6),
        (Detection(effective=2, decided_by="cpuset", machine=8, cpuset=4), 4),
        (Detection(effective=2, decided_by="quota", machine=8, quota=2.5, rounding="down"), 3),
        (Detection(effective=2, decided_by="PYTHON_CPU_COUNT", machine=8, python_cpu_count=2), 8),
    ],
    ids=["machine", "affinity", "cpuset", "quota-rounded-up", "machine-with-python-cpu-count"],
)
def test_a_pool_at_a_size_the_library_picks_by_itself_is_resized(
    clean_env, no_own_counts, no_libraries, monkeypatch, detection, size
):
    monkeypatch.setattr(_apply, "detect", lambda cpus=None, *, rounding="up": detection)
    torch = FakeTorch(intra=size, inter=size)
    monkeypatch.setitem(sys.modules, "torch", torch)
    changes = by_name(rightthreads.apply())
    assert (torch.intra, torch.inter) == (2, 2)
    assert changes["torch intra-op"].action == "set"


def test_one_thread_per_physical_core_is_a_size_the_library_picks(
    clean_env, limited, no_libraries, monkeypatch
):
    # PyTorch and MKL start one thread per physical core: 4 on 8 CPUs with
    # two hardware threads per core.
    monkeypatch.setattr(_apply, "_physical_cores", lambda folder=None: {4})
    torch = FakeTorch(intra=4, inter=4)
    monkeypatch.setitem(sys.modules, "torch", torch)
    rightthreads.apply()
    assert (torch.intra, torch.inter) == (2, 2)


@pytest.mark.parametrize("maximum", [None, 64])
@pytest.mark.parametrize("size", [16, 8])
def test_numexpr_at_its_own_limit_is_resized(
    clean_env, no_own_counts, no_libraries, monkeypatch, size, maximum
):
    # On 32 CPUs numexpr starts 16 threads by itself, and older releases 8.
    machine = Detection(effective=4, decided_by="quota", machine=32, quota=4.0)
    monkeypatch.setattr(_apply, "detect", lambda cpus=None, *, rounding="up": machine)
    numexpr = FakeNumexpr(threads=size)
    numexpr.MAX_THREADS = maximum
    monkeypatch.setitem(sys.modules, "numexpr", numexpr)
    assert by_name(rightthreads.apply())["numexpr"].action == "set"
    assert numexpr.threads == 4
    numexpr.threads = 12
    assert by_name(rightthreads.apply())["numexpr"].action == "kept"


def test_numexpr_at_the_maximum_its_variable_gives_is_resized(clean_env, limited, no_libraries, monkeypatch):
    # With NUMEXPR_MAX_THREADS=32 and no count, numexpr 2.14.2 starts 32
    # threads by itself, also on a machine with 8 CPUs.
    numexpr = FakeNumexpr(threads=32)
    numexpr.MAX_THREADS = 32
    monkeypatch.setitem(sys.modules, "numexpr", numexpr)
    assert by_name(rightthreads.apply())["numexpr"].action == "set"
    assert numexpr.threads == 2


def test_openblas_at_the_limit_it_was_built_with_is_resized(
    clean_env, no_own_counts, no_libraries, monkeypatch
):
    # NumPy's OpenBLAS is built for at most 64 threads, so 64 is its own size on 128 CPUs.
    machine = Detection(effective=4, decided_by="quota", machine=128, quota=4.0)
    monkeypatch.setattr(_apply, "detect", lambda cpus=None, *, rounding="up": machine)
    config = b"OpenBLAS 0.3.34.237.2  USE64BITINT DYNAMIC_ARCH NO_AFFINITY neoversen1 MAX_THREADS=64"
    built = FakeLib("openblas", 64, "/x/libscipy_openblas64_.so", config=config)
    # Without the build string 64 is not a size it is known to pick.
    unknown = FakeLib("openblas", 64, "/x/libopenblas.so.0")
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([built, unknown]))
    changes = by_name(rightthreads.apply())
    assert (changes["openblas 1.0 (libscipy_openblas64_.so)"].action, built.threads) == ("set", 4)
    assert (changes["openblas 1.0 (libopenblas.so.0)"].action, unknown.threads) == ("kept", 64)


def test_the_build_limit_is_read_with_the_affixes_threadpoolctl_found(monkeypatch):
    def config():
        return b"OpenBLAS 0.3.34 MAX_THREADS=256"

    lib = types.SimpleNamespace(
        _symbol_prefix="scipy_",
        _symbol_suffix="64_",
        dynlib=types.SimpleNamespace(scipy_openblas_get_config64_=config),
    )
    assert _apply._openblas_cap(lib) == 256
    # Without it ctypes would cut the address of the text to 32 bits.
    assert config.restype is ctypes.c_char_p
    # threadpoolctl before 3.5 has found none, and the wheels' own names are tried.
    del lib._symbol_prefix, lib._symbol_suffix
    assert _apply._openblas_cap(lib) == 256
    assert _apply._openblas_cap(types.SimpleNamespace(dynlib=types.SimpleNamespace())) is None
    assert _apply._openblas_cap(types.SimpleNamespace()) is None
    single = types.SimpleNamespace(
        dynlib=types.SimpleNamespace(openblas_get_config=lambda: b"OpenBLAS SINGLE_THREADED")
    )
    assert _apply._openblas_cap(single) is None

    def broken():
        raise OSError("no such symbol")

    unusable = types.SimpleNamespace(dynlib=types.SimpleNamespace(openblas_get_config=broken))
    assert _apply._openblas_cap(unusable) is None


def test_a_size_an_earlier_rightthreads_call_set_is_lowered_again(
    clean_env, unlimited, no_libraries, monkeypatch
):
    rightthreads.apply(cpus=6)
    torch = FakeTorch(intra=6, inter=6)
    monkeypatch.setitem(sys.modules, "torch", torch)
    rightthreads.apply(cpus=2)
    assert (torch.intra, torch.inter) == (2, 2)


def test_a_numba_mask_the_program_set_is_kept(clean_env, limited, no_libraries, monkeypatch):
    numba = FakeNumba(monkeypatch, pool=8, mask=3)
    change = by_name(rightthreads.apply())["numba"]
    assert (change.action, change.detail, numba.mask) == ("kept", SIZED_BY_PROGRAM, 3)


def test_a_pool_that_kept_an_earlier_calls_size_is_not_called_the_programs(
    clean_env, unlimited, no_libraries, monkeypatch
):
    # PyTorch accepts one size for its inter-op pool, so it keeps the first.
    torch = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    rightthreads.apply(cpus=6)
    torch.interop_frozen = True
    for _ in range(2):
        change = by_name(rightthreads.apply(cpus=2))["torch inter-op"]
        assert (change.before, change.action) == ("6", "failed")
        assert "PyTorch sizes this pool only once" in change.detail


def test_a_pool_at_the_size_of_a_skipped_variable_is_not_called_the_programs(
    clean_env, limited, no_libraries, monkeypatch
):
    # OpenBLAS started with 6 threads, from OMP_NUM_THREADS. That variable is
    # skipped, but OpenBLAS has one of its own, which is set to 2.
    clean_env["OMP_NUM_THREADS"] = "6"
    blas = FakeLib("openblas", 6, "/x/libscipy_openblas64_.so")
    omp = FakeLib("openmp", 6, "/x/libgomp.so.1", None)
    monkeypatch.setitem(sys.modules, "threadpoolctl", fake_threadpoolctl([blas, omp]))
    changes = by_name(rightthreads.apply(skip=["OMP_NUM_THREADS"]))
    assert os.environ["OPENBLAS_NUM_THREADS"] == "2"
    assert (changes["openblas 1.0 (libscipy_openblas64_.so)"].action, blas.threads) == ("set", 2)
    assert changes["openmp (libgomp.so.1)"].detail == "OMP_NUM_THREADS was skipped on request"
    assert omp.threads == 6


def test_one_thread_per_fast_core_of_a_mac_is_a_size_the_library_picks(
    clean_env, limited, no_libraries, monkeypatch
):
    # PyTorch starts 4 threads on a Mac with 4 fast and 4 slow cores.
    monkeypatch.setattr(_apply, "_mac_cores", lambda: {8, 4})
    torch = FakeTorch(intra=4)
    monkeypatch.setitem(sys.modules, "torch", torch)
    change = by_name(rightthreads.apply())["torch intra-op"]
    assert (change.before, change.action, torch.intra) == ("4", "set", 2)


def test_a_tensorflow_pool_the_program_set_is_kept(clean_env, limited, no_libraries, monkeypatch):
    tf = FakeTensorFlow(intra=6, inter=0)
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    changes = by_name(rightthreads.apply())
    assert (changes["tensorflow intra-op"].action, tf.intra) == ("kept", 6)
    assert (changes["tensorflow inter-op"].action, tf.inter) == ("set", 2)


def test_polars_has_no_setter_so_its_pool_is_never_the_programs(
    clean_env, limited, no_libraries, monkeypatch
):
    loaded_polars(monkeypatch, 6)
    assert by_name(rightthreads.apply())["polars"].action == "failed"


def cpu_topology(folder, cores):
    """A /sys/devices/system/cpu tree. ``cores`` gives each CPU's core."""
    for cpu, core in enumerate(cores):
        topology = folder / f"cpu{cpu}" / "topology"
        topology.mkdir(parents=True)
        siblings = ",".join(str(other) for other, same in enumerate(cores) if same == core)
        (topology / "core_cpus_list").write_text(siblings + "\n")
    (folder / "cpufreq").mkdir()
    (folder / "online").write_text(f"0-{len(cores) - 1}\n")


def test_a_pool_whose_own_sizes_cannot_be_worked_out_is_resized(
    clean_env, limited, no_libraries, monkeypatch
):
    # Without its own sizes the rule is left out, and the pool is resized as
    # before. apply() itself must not fail.
    torch = FakeTorch(intra=6)
    monkeypatch.setitem(sys.modules, "torch", torch)
    found = _apply._torch

    def torch_with_broken_sizes():
        pools, notes = found()
        for pool in pools:
            pool.own_sizes = lambda counts: {int("six")}
        return pools, notes

    monkeypatch.setattr(_apply, "_torch", torch_with_broken_sizes)
    assert (by_name(rightthreads.apply())["torch intra-op"].action, torch.intra) == ("set", 2)


def test_no_pool_is_kept_when_the_cpu_counts_cannot_be_read(clean_env, limited, no_libraries, monkeypatch):
    def broken(folder=None):
        raise RuntimeError("no topology")

    monkeypatch.setattr(_apply, "_physical_cores", broken)
    torch = FakeTorch(intra=6)
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert (by_name(rightthreads.apply())["torch intra-op"].action, torch.intra) == ("set", 2)


def test_the_counts_a_library_may_start_with(monkeypatch):
    monkeypatch.setattr(_apply, "_physical_cores", lambda folder=None: {4})
    monkeypatch.setattr(_apply, "_mac_cores", lambda: {10})
    monkeypatch.setattr(_apply, "_configured_cpus", lambda: 12)
    detection = Detection(
        effective=3, decided_by="quota", machine=8, affinity=6, cpuset=7, quota=2.5, python_cpu_count=5
    )
    assert _apply._cpu_counts(detection) == {8, 6, 7, 2, 3, 5, 4, 10, 12}
    monkeypatch.setattr(_apply, "_mac_cores", lambda: set())
    monkeypatch.setattr(_apply, "_configured_cpus", lambda: None)
    assert _apply._cpu_counts(Detection(effective=8, decided_by="machine", machine=8)) == {8, 4}


def test_the_configured_cpus_are_at_least_the_online_ones():
    if not hasattr(os, "sysconf"):
        pytest.skip("no sysconf here")
    configured = _apply._configured_cpus()
    assert configured is not None
    assert configured >= os.sysconf("SC_NPROCESSORS_ONLN")


@pytest.mark.parametrize("error", [ValueError, OSError])
def test_a_system_without_a_number_of_configured_cpus(monkeypatch, error):
    def sysconf(name):
        raise error("unrecognized configuration name")

    monkeypatch.setattr(os, "sysconf", sysconf, raising=False)
    assert _apply._configured_cpus() is None
    monkeypatch.delattr(os, "sysconf")
    assert _apply._configured_cpus() is None


def test_the_cores_of_a_mac():
    cores = _apply._mac_cores()
    if sys.platform != "darwin":
        assert cores == set()
        return

    def ask(name):
        done = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=60)
        return {int(done.stdout)} if done.returncode == 0 else set()

    assert cores == ask("hw.physicalcpu") | ask("hw.perflevel0.physicalcpu")
    assert cores


def test_physical_cores_are_read_from_the_cpu_topology(tmp_path, monkeypatch):
    # 8 CPUs, two to a core: CPU 0 and CPU 4 share core 0, and so on.
    cpu_topology(tmp_path, [0, 1, 2, 3, 0, 1, 2, 3])
    masks = {0: {0, 1, 4}}  # 0 is the process that asks.
    monkeypatch.setattr(os, "sched_getaffinity", masks.__getitem__, raising=False)
    assert _apply._physical_cores(str(tmp_path)) == {4, 2}


def test_the_physical_cores_of_the_machine_are_known_without_an_affinity_mask(tmp_path, monkeypatch):
    def refused(pid):
        raise OSError("not permitted here")

    cpu_topology(tmp_path, [0, 1, 2, 3, 0, 1, 2, 3])
    monkeypatch.setattr(os, "sched_getaffinity", refused, raising=False)
    assert _apply._physical_cores(str(tmp_path)) == {4}


def test_an_older_kernel_names_the_siblings_differently(tmp_path, monkeypatch):
    cpu_topology(tmp_path, [0, 0, 1, 1])
    for cpu in range(4):
        topology = tmp_path / f"cpu{cpu}" / "topology"
        (topology / "core_cpus_list").rename(topology / "thread_siblings_list")
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    assert _apply._physical_cores(str(tmp_path)) == {2}


def test_no_topology_gives_no_physical_core_count(tmp_path):
    assert _apply._physical_cores(str(tmp_path / "missing")) == set()
    (tmp_path / "cpu0").mkdir()
    assert _apply._physical_cores(str(tmp_path)) == set()


def test_a_broken_library_does_not_break_apply(clean_env, limited, no_libraries, monkeypatch, mishaps):
    broken = types.ModuleType("torch")  # has none of the functions
    monkeypatch.setitem(sys.modules, "torch", broken)
    monkeypatch.setitem(sys.modules, "numexpr", FakeNumexpr())
    result = rightthreads.apply()
    changes = by_name(result)
    assert changes["torch"].action == "failed"
    assert "AttributeError" in changes["torch"].detail
    assert changes["numexpr"].action == "set"
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert [change.name for change in mishaps] == ["torch"]
    mishaps.clear()


def test_a_pool_size_that_is_no_number_does_not_break_apply(
    clean_env, limited, no_libraries, monkeypatch, mishaps
):
    # A documentation build puts a mock in the place of a library, and a mock
    # answers every call with another mock.
    class Mock:
        def __getattr__(self, name):
            return self

        def __call__(self, *args):
            return self

    for name in ("torch", "numba", "pyarrow", "tensorflow", TF_CONTEXT, "polars"):
        monkeypatch.setitem(sys.modules, name, Mock())
    monkeypatch.setattr(_apply, "_polars_runs", lambda: True)
    numexpr = FakeNumexpr()
    numexpr.utils.get_num_threads = lambda: str(numexpr.threads)
    monkeypatch.setitem(sys.modules, "numexpr", numexpr)
    changes = by_name(rightthreads.apply())
    for name in ("torch intra-op", "numba", "pyarrow", "tensorflow intra-op", "polars"):
        assert changes[name].action == "failed", name
    # Text that holds a number is a number.
    assert (changes["numexpr"].before, changes["numexpr"].action, numexpr.threads) == ("8", "set", 2)
    assert os.environ["OMP_NUM_THREADS"] == "2"
    mishaps.clear()


def test_runtime_false_sets_only_the_environment(clean_env, limited, no_libraries, monkeypatch):
    torch = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", torch)
    result = rightthreads.apply(runtime=False)
    assert torch.intra == 8
    assert all(change.kind == "env" for change in result.changes)


def test_str_of_a_result_lists_variables_and_pools(clean_env, limited, no_libraries, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", FakeTorch())
    text = str(rightthreads.apply())
    assert "Usable: 2 CPUs (cgroup v2 quota of 2 CPUs on a machine with 8)" in text
    assert "Environment variables\n  OMP_NUM_THREADS           2  set" in text
    assert "Thread pools already loaded\n  torch intra-op  8 -> 2  set" in text


# --- OMP_NUM_THREADS beside scikit-learn --------------------------------------


GIVEN = "import os; print(os.environ.get('OMP_NUM_THREADS'), os.environ.get('RIGHTTHREADS_MANAGED'))"


def child_gets(**kwargs):
    """OMP_NUM_THREADS and the marker as a child process finds them."""
    done = subprocess.run([sys.executable, "-c", GIVEN], capture_output=True, text=True, check=True, **kwargs)
    return done.stdout.split()


def test_with_scikit_learn_loaded_openmps_variable_reaches_only_child_processes(
    clean_env, limited, no_libraries, monkeypatch
):
    # scikit-learn follows the quota until it finds OMP_NUM_THREADS in
    # os.environ. test_real_scikit_learn_still_follows_the_quota runs that.
    monkeypatch.setitem(sys.modules, "sklearn", types.ModuleType("sklearn"))
    result = rightthreads.apply(runtime=False)
    # numexpr looks for OMP_NUM_THREADS in os.environ, so it gets its own.
    given = [*SET[1:], "NUMEXPR_NUM_THREADS"]
    assert {name: os.environ.get(name) for name in NAMES} == {
        **dict.fromkeys(NAMES),
        **dict.fromkeys(given, "2"),
    }
    numexpr = by_name(result)["NUMEXPR_NUM_THREADS"]
    assert (numexpr.before, numexpr.after, numexpr.action) == (None, "2", "set")
    assert numexpr.detail == "numexpr does not see an OMP_NUM_THREADS that is not in os.environ"
    change = by_name(result)["OMP_NUM_THREADS"]
    assert (change.before, change.after, change.action) == (None, "2", "set")
    assert change.detail == (
        "for child processes and later imports. In os.environ it would let scikit-learn pass the quota"
    )
    assert result.summary().endswith("Set 9 variables to 2.")
    assert child_gets() == ["2", os.environ[MARKER]]
    assert os.environ[MARKER].startswith("2:OMP_NUM_THREADS,NUMEXPR_NUM_THREADS")
    # A copy of os.environ does not have it.
    assert child_gets(env=os.environ.copy())[0] == "None"


def test_a_second_call_finds_the_variable_that_is_not_in_os_environ(
    clean_env, limited, no_libraries, monkeypatch
):
    monkeypatch.setitem(sys.modules, "sklearn", types.ModuleType("sklearn"))
    rightthreads.apply()
    first = dict(os.environ)
    again = rightthreads.apply()
    assert (again.changed, dict(os.environ)) == ((), first)
    for name in ("OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert (by_name(again)[name].action, by_name(again)[name].detail) == (
            "same",
            "already set by rightthreads",
        )
    assert child_gets()[0] == "2"


def test_numexprs_own_variable_is_not_raised_beside_a_loaded_scikit_learn(
    clean_env, limited, no_libraries, monkeypatch
):
    # numexpr was held to 1 by its maximum, which the program raised later.
    monkeypatch.setitem(sys.modules, "sklearn", types.ModuleType("sklearn"))
    clean_env["NUMEXPR_MAX_THREADS"] = "1"
    rightthreads.apply()
    clean_env["NUMEXPR_MAX_THREADS"] = "64"
    change = by_name(rightthreads.apply())["NUMEXPR_NUM_THREADS"]
    assert (change.action, change.detail) == ("left", "already set lower by rightthreads")
    assert os.environ["NUMEXPR_NUM_THREADS"] == "1"
    planned = {change.name: change for change in rightthreads.report(2, libraries=False).changes}
    assert planned["OMP_NUM_THREADS"].action == "same"
    # Lower, and then the exact count.
    rightthreads.apply(cpus=1)
    assert child_gets()[0] == "1"
    rightthreads.apply(cpus=4, force=True)
    assert child_gets()[0] == "4"
    assert "OMP_NUM_THREADS" not in os.environ


def test_a_count_the_program_sets_later_goes_before_the_one_not_in_os_environ(
    clean_env, limited, no_libraries, monkeypatch
):
    monkeypatch.setitem(sys.modules, "sklearn", types.ModuleType("sklearn"))
    rightthreads.apply()
    os.environ["OMP_NUM_THREADS"] = "3"
    changes = by_name(rightthreads.apply())
    assert (changes["OMP_NUM_THREADS"].action, os.environ["OMP_NUM_THREADS"]) == ("kept", "3")
    assert changes["NUMEXPR_NUM_THREADS"].action == "unset"
    assert child_gets()[0] == "3"
    # Deleted again, it is gone. The count of the first call does not come back.
    del os.environ["OMP_NUM_THREADS"]
    change = by_name(rightthreads.apply(cpus=1))["OMP_NUM_THREADS"]
    assert (change.action, change.before, change.after) == ("set", None, "1")
    assert child_gets()[0] == "1"


@pytest.mark.parametrize("value", ["6", "abc", " "])
def test_a_value_scikit_learn_already_sees_is_replaced_where_it_is(
    clean_env, limited, no_libraries, monkeypatch, value
):
    monkeypatch.setitem(sys.modules, "sklearn", types.ModuleType("sklearn"))
    os.environ["OMP_NUM_THREADS"] = value
    rightthreads.apply(force=True)
    if value.strip():
        assert os.environ["OMP_NUM_THREADS"] == "2"
    assert child_gets()[0] == "2"


RUNTIMES = (
    "libgomp.so.1.0.0",
    "libgomp-a49a47f9.so.1.0.0",
    "libomp.so.5",
    "libomp-0b0c2a9e.so.5",
    "libiomp5.so",
)


@pytest.mark.parametrize(
    ("installed", "mapped", "listed"),
    [
        *((True, name, False) for name in RUNTIMES),
        *((True, name, True) for name in ("libompl.so.17", "libomptarget.so.18", "libcomp.so.1", "")),
        (False, "libgomp.so.1.0.0", True),
    ],
)
def test_scikit_learn_may_come_later_and_share_a_loaded_openmp_runtime(
    clean_env, limited, no_libraries, monkeypatch, tmp_path, installed, mapped, listed
):
    # A runtime that is loaded now has its count already. One that is loaded
    # later reads the variable.
    maps = tmp_path / "maps"
    maps.write_text(
        "7f0000000000-7f0000010000 r-xp 00000000 fe:01 1234   /usr/lib/libc.so.6\n"
        "7f0000010000-7f0000020000 rw-p 00000000 00:00 0\n"
        f"7f0000020000-7f0000030000 r-xp 00000000 fe:01 1235   /site-packages/x.libs/{mapped}\n"
    )
    monkeypatch.setattr(_apply, "_MAPPED_FILES", str(maps))
    find_spec = importlib.util.find_spec
    spec = types.SimpleNamespace(name="sklearn") if installed else None
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *more: spec if name == "sklearn" else find_spec(name, *more)
    )
    rightthreads.apply()
    assert (os.environ.get("OMP_NUM_THREADS") == "2") is listed
    assert child_gets()[0] == "2"


@pytest.mark.parametrize("trouble", ["no list of mapped files", "a module without a spec"])
def test_openmps_variable_goes_into_os_environ_where_nothing_can_be_found_out(
    clean_env, limited, no_libraries, monkeypatch, tmp_path, trouble
):
    def find_spec(name, *more):
        if trouble == "a module without a spec":
            raise ValueError("sklearn.__spec__ is None")
        return types.SimpleNamespace(name=name)

    monkeypatch.setattr(_apply, "_MAPPED_FILES", str(tmp_path / "missing"))
    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    rightthreads.apply()
    assert os.environ["OMP_NUM_THREADS"] == "2"


# --- real libraries, when they are installed ---------------------------------


def test_real_numexpr(clean_env, unlimited):
    numexpr = pytest.importorskip("numexpr")
    before = numexpr.utils.get_num_threads()
    try:
        # At its own size numexpr is resized. That is 8 on the machine of this test.
        numexpr.set_num_threads(8)
        change = by_name(rightthreads.apply(cpus=2))["numexpr"]
        assert numexpr.utils.get_num_threads() == 2
        assert (change.before, change.after, change.action) == ("8", "2", "set")
        # At a size the program gave it, it is kept unless force is given.
        numexpr.set_num_threads(3)
        change = by_name(rightthreads.apply(cpus=2))["numexpr"]
        assert (numexpr.utils.get_num_threads(), change.action) == (3, "kept")
        rightthreads.apply(cpus=2, force=True)
        assert numexpr.utils.get_num_threads() == 2
    finally:
        numexpr.set_num_threads(before)


REAL_BUSY_NUMEXPR = """
import json
import sys
import threading
import time

import numexpr
import numpy

import rightthreads

values = numpy.ones(200_000)
stop = threading.Event()
done = [0, 0]


def compute(number):
    while not stop.is_set():
        numexpr.evaluate("values * 2 + 1")
        done[number] += 1


threads = [threading.Thread(target=compute, args=(number,), daemon=True) for number in range(len(done))]
for thread in threads:
    thread.start()
while min(done) == 0:
    time.sleep(0.01)
seen = set()
for number in range(20):
    changes = rightthreads.apply(cpus=1 + number % 2, force=True).changes
    seen |= {change.action for change in changes if change.name == "numexpr"}
before = list(done)
while min(now - then for now, then in zip(done, before)) < 3:
    time.sleep(0.01)
stop.set()
for thread in threads:
    thread.join()
print(json.dumps(sorted(seen)))
"""


def test_real_numexpr_in_use_by_other_threads(clean_env):
    # numexpr's setter hangs, or crashes, when another thread computes an
    # expression. The threads here have to get on with theirs after apply().
    if importlib.util.find_spec("numexpr") is None:
        pytest.skip("numexpr is not installed")
    assert set(_real(REAL_BUSY_NUMEXPR, "-", timeout=300)) <= {"failed", "left"}


def test_real_threadpoolctl_stays_usable_from_another_thread(clean_env, unlimited):
    threadpoolctl = pytest.importorskip("threadpoolctl")
    pytest.importorskip("numpy")
    before = threadpoolctl.threadpool_info()
    if not before or max(info["num_threads"] for info in before) < 2:
        pytest.skip("no resizable BLAS or OpenMP pool with more than one thread here")
    try:
        # An earlier test in this process may have resized these pools, and
        # clean_env removed the record of it, so apply() would keep them as
        # sizes the program chose. force=True resizes them all.
        rightthreads.apply(cpus=1, force=True)
        assert all(info["num_threads"] == 1 for info in threadpoolctl.threadpool_info())
        seen = []

        def worker():
            with threadpoolctl.threadpool_limits(1):
                seen.append([info["num_threads"] for info in threadpoolctl.threadpool_info()])

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        assert seen and all(count == 1 for count in seen[0])
    finally:
        threadpoolctl.threadpool_limits(limits=before)


REAL_ROWS = """
import importlib
import json
import os
import sys

for name in sys.argv[1].split(","):
    importlib.import_module(name)
import threadpoolctl

import rightthreads

result = rightthreads.apply(cpus=1)
rows = [[c.name, c.action, c.before, c.after, c.detail] for c in result.changes if c.kind == "runtime"]
sizes = {}
for info in threadpoolctl.threadpool_info():
    if info["internal_api"] != "flexiblas":
        sizes[os.path.realpath(info["filepath"])] = str(info["num_threads"])
print(json.dumps({"rows": rows, "sizes": sizes}))
"""


@pytest.mark.parametrize(
    "libraries",
    ["numpy", "numpy,sklearn.cluster", "scipy.linalg", "torch", "numpy,torch", "numpy,numexpr,pyarrow,numba"],
)
def test_real_rows_say_what_the_libraries_report(clean_env, libraries):
    # On macOS NumPy's BLAS is not listed and scikit-learn's OpenMP runtime
    # is. With PyTorch on Linux there is a second runtime.
    for module in ("threadpoolctl", *libraries.split(",")):
        if importlib.util.find_spec(module.partition(".")[0]) is None:
            pytest.skip(f"{module} is not installed")
    seen = _real(REAL_ROWS, libraries)
    # threadpoolctl's rows end with the file in brackets.
    listed = [row for row in seen["rows"] if row[0].endswith(")")]
    assert len(listed) == len(seen["sizes"])
    for file, size in seen["sizes"].items():
        rows = [row for row in listed if row[0].endswith(f"{os.path.basename(file)})")]
        assert rows, file
        assert [(row[1], row[3], size) for row in rows] in (
            [("set", "1", "1")],
            [("left", "1", "1")],
        )
    for name, action, _, after, detail in seen["rows"]:
        assert "Error" not in detail, name
        assert action in ("set", "left") or (name, action) == ("numpy", "failed")
        assert after == "1" or name == "numpy"


REAL_LATE = """
import json
import os
import sys

import numpy  # noqa: F401
import threadpoolctl

import rightthreads


def blas():
    return [info["num_threads"] for info in threadpoolctl.threadpool_info() if info["user_api"] == "blas"]


before = blas()
os.environ[sys.argv[1]] = "1"
result = rightthreads.apply(cpus=2)
rows = [[c.action, c.detail] for c in result.changes if c.name.startswith("openblas")]
print(json.dumps({"before": before, "after": blas(), "rows": rows}))
"""


@pytest.mark.parametrize("variable", ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"])
def test_real_openblas_is_given_a_count_set_after_numpys_import(clean_env, variable):
    for module in ("numpy", "threadpoolctl"):
        if importlib.util.find_spec(module) is None:
            pytest.skip(f"{module} is not installed")
    seen = _real(REAL_LATE, variable)
    if len(seen["before"]) != 1 or seen["before"][0] < 3:
        pytest.skip("no OpenBLAS with 3 threads or more here")
    assert seen["after"] == [1]
    assert seen["rows"] == [["set", f"the count in {variable}, which you set"]]


REAL_FIRST_IMPORT = """
import json
import sys

import rightthreads

rightthreads.apply(cpus=1)
if sys.argv[1] == "numexpr":
    import numexpr

    print(json.dumps([numexpr.utils.get_num_threads()]))
else:
    import numpy  # noqa: F401
    import threadpoolctl

    print(json.dumps([i["num_threads"] for i in threadpoolctl.threadpool_info() if i["user_api"] == "blas"]))
"""


@pytest.mark.parametrize("value", ["abc", "0", "٤"])
def test_real_blas_is_sized_when_openmps_variable_holds_no_count(clean_env, value):
    for module in ("numpy", "threadpoolctl"):
        if importlib.util.find_spec(module) is None:
            pytest.skip(f"{module} is not installed")
    clean_env["OMP_NUM_THREADS"] = value
    pools = _real(REAL_FIRST_IMPORT, "numpy")
    if not pools:
        pytest.skip("threadpoolctl cannot read NumPy's BLAS here")
    assert set(pools) == {1}


REAL_BLAS_SIZE = """
import json

import numpy  # noqa: F401
import threadpoolctl

print(json.dumps([i["num_threads"] for i in threadpoolctl.threadpool_info() if i["user_api"] == "blas"]))
"""


def test_real_blas_reads_no_count_in_digits_of_another_script(clean_env):
    # Python's int() reads a 1 in the last value. The BLAS starts as many threads as without it.
    for module in ("numpy", "threadpoolctl"):
        if importlib.util.find_spec(module) is None:
            pytest.skip(f"{module} is not installed")
    unset = _real(REAL_BLAS_SIZE, "")
    clean_env["OMP_NUM_THREADS"] = "+1"
    if set(_real(REAL_BLAS_SIZE, "")) != {1}:
        pytest.skip("threadpoolctl cannot read NumPy's BLAS here")
    clean_env["OMP_NUM_THREADS"] = "\u0661"
    assert _real(REAL_BLAS_SIZE, "") == unset


def test_real_openblas_follows_the_users_default_count(clean_env):
    # OpenBLAS reads this name after OPENBLAS_NUM_THREADS and before OMP_NUM_THREADS.
    for module in ("numpy", "threadpoolctl"):
        if importlib.util.find_spec(module) is None:
            pytest.skip(f"{module} is not installed")
    clean_env["OPENBLAS_DEFAULT_NUM_THREADS"] = "1"
    pools = _real(REAL_FIRST_IMPORT.replace("cpus=1", "cpus=2"), "numpy")
    if not pools:
        pytest.skip("threadpoolctl cannot read NumPy's BLAS here")
    assert set(pools) == {1}


@pytest.mark.parametrize("value", ["abc", "0", "4,2", "٤"])
def test_real_numexpr_can_be_imported_when_openmps_variable_holds_no_plain_count(clean_env, value):
    if importlib.util.find_spec("numexpr") is None:
        pytest.skip("numexpr is not installed")
    clean_env["OMP_NUM_THREADS"] = value
    assert _real(REAL_FIRST_IMPORT, "numexpr") == [1]


REAL_TORCH = """
import json
import torch
import rightthreads

before = [torch.get_num_threads(), torch.get_num_interop_threads()]
result = rightthreads.apply(cpus=1)
after = [torch.get_num_threads(), torch.get_num_interop_threads()]
try:
    torch.set_num_interop_threads(2)
    later_call = "accepted"
except RuntimeError:
    later_call = "refused"
actions = {change.name: change.action for change in result.changes if change.kind == "runtime"}
print(json.dumps({"before": before, "after": after, "later_call": later_call, "actions": actions}))
"""


def test_real_torch_pools_and_its_single_inter_op_call(clean_env):
    # Runs in its own process: PyTorch accepts one call that sizes the
    # inter-op pool, so this cannot share a process with other tests.
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed")
    done = subprocess.run(
        [sys.executable, "-c", REAL_TORCH], capture_output=True, text=True, timeout=600, check=True
    )
    seen = json.loads(done.stdout.strip().splitlines()[-1])
    assert seen["after"] == [1, 1]
    if seen["before"][0] > 1:
        assert seen["actions"]["torch intra-op"] == "set"
    if seen["before"][1] > 1:
        assert seen["actions"]["torch inter-op"] == "set"
        # apply() used the one call PyTorch allows, so a later one is refused.
        assert seen["later_call"] == "refused"


REAL_TORCH_THREADS = """
import json
import queue
import threading

import torch

import rightthreads

questions, answers = queue.Queue(), queue.Queue()


def worker():
    while questions.get():
        answers.put(torch.get_num_threads())


def ask():
    questions.put(True)
    return answers.get()


used = threading.Thread(target=worker)
used.start()
before = ask()
changes = rightthreads.apply(cpus=1).changes
after = [torch.get_num_threads(), ask()]
new = threading.Thread(target=lambda: answers.put(torch.get_num_threads()))
new.start()
after.append(answers.get())
questions.put(False)
detail = next(change.detail for change in changes if change.name == "torch intra-op")
print(json.dumps({"before": before, "after": after, "detail": detail}))
"""


def test_real_torch_keeps_its_count_in_a_thread_that_has_used_it(clean_env):
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed")
    seen = _real(REAL_TORCH_THREADS, "-")
    if seen["before"] < 2:
        pytest.skip("torch starts one thread here")
    this, used, new = seen["after"]
    assert (this, new) == (1, 1)
    # Its remark on the other threads is there because of this one.
    assert used == seen["before"]
    assert seen["detail"] == "other threads that have used PyTorch already keep their count"


REAL_TORCH_VARIABLES = """
import json
import torch
import rightthreads

before = torch.get_num_threads()
result = rightthreads.apply(cpus=2)
change = next(change for change in result.changes if change.name == "torch intra-op")
seen = {"before": before, "after": torch.get_num_threads(), "action": change.action, "detail": change.detail}
print(json.dumps(seen))
"""


def test_real_torch_reads_the_mkl_variable_first(clean_env):
    # The rule that MKL_NUM_THREADS governs PyTorch's intra-op pool, ahead of
    # OMP_NUM_THREADS, rests on what PyTorch itself does. This asks it.
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed")

    def run(**variables):
        done = subprocess.run(
            [sys.executable, "-c", REAL_TORCH_VARIABLES],
            capture_output=True,
            text=True,
            timeout=600,
            check=True,
            env=dict(clean_env, **variables),
        )
        return json.loads(done.stdout.strip().splitlines()[-1])

    openmp_only = run(OMP_NUM_THREADS="5")
    if openmp_only["before"] != 5:
        pytest.skip("this PyTorch build does not size its pool from OMP_NUM_THREADS")
    assert (openmp_only["after"], openmp_only["action"]) == (5, "kept")
    assert openmp_only["detail"] == "OMP_NUM_THREADS was set by you"

    both = run(OMP_NUM_THREADS="5", MKL_NUM_THREADS="3")
    assert both["before"] == 3
    assert (both["after"], both["action"], both["detail"]) == (3, "kept", "MKL_NUM_THREADS was set by you")

    mkl_only = run(MKL_NUM_THREADS="3")
    assert (mkl_only["before"], mkl_only["after"], mkl_only["action"]) == (3, 3, "kept")


REAL_NUMBA = """
import json
import os
import sys
import threading

import numba
import numpy

import rightthreads


@numba.njit(parallel=True)
def first(values):
    total = 0.0
    for i in numba.prange(values.shape[0]):
        total += values[i]
    return total


def attempt(function, count):
    try:
        function(count)
    except ValueError as error:
        return str(error)
    return numba.get_num_threads()


@numba.njit
def set_from_compiled_code(count):
    numba.set_num_threads(count)


numba.config.THREADING_LAYER = "workqueue"
values = numpy.ones(1000)
if sys.argv[1] == "after-a-parallel-call":
    first(values)
started_with = numba.config.NUMBA_NUM_THREADS
result = rightthreads.apply(cpus=2)
idle = not numba.np.ufunc.parallel._is_initialized


@numba.njit(parallel=True)
def second(values):
    total = 0.0
    for i in numba.prange(values.shape[0]):
        total += 2 * values[i]
    return total


answers = [first(values), second(values)]
threads = [numba.get_num_threads()]
thread = threading.Thread(target=lambda: threads.append(numba.get_num_threads()))
thread.start()
thread.join()
wanted = ("numba", "NUMBA_NUM_THREADS")
setters = (numba.set_num_threads, set_from_compiled_code)
seen = {
    "started_with": started_with,
    "idle": idle,
    "answers": answers,
    "threads": threads,
    "layer": numba.threading_layer(),
    "variable": os.environ.get("NUMBA_NUM_THREADS"),
    "changes": {c.name: [c.action, c.detail] for c in result.changes if c.name in wanted},
    "asked_for": [[attempt(setter, count) for count in (1, 2, 3)] for setter in setters],
}
print(json.dumps(seen))
"""


def test_real_numba_takes_the_count_for_the_whole_process_before_its_threads_start(clean_env):
    if importlib.util.find_spec("numba") is None:
        pytest.skip("numba is not installed")
    seen = _real(REAL_NUMBA, "before-any-parallel-call")
    if seen["started_with"] <= 2:
        pytest.skip("numba starts no more than 2 threads here")
    # apply() did not start its threads, and left the program's own setting alone.
    assert (seen["idle"], seen["layer"]) == (True, "workqueue")
    assert (seen["answers"], seen["threads"]) == ([1000.0, 2000.0], [2, 2])
    assert seen["variable"] == "2"
    assert seen["changes"] == {"NUMBA_NUM_THREADS": ["set", ""], "numba": ["set", ""]}
    # The count is Numba's maximum from then on, as it is when the variable is set before the import.
    most = "The number of threads must be between 1 and 2"
    assert seen["asked_for"] == [[1, 2, most], [1, 2, most]]


def test_real_numba_still_compiles_and_runs_when_its_threads_ran_before_apply(clean_env):
    # Numba raises at its next compile when NUMBA_NUM_THREADS no longer holds
    # the number its threads started with.
    if importlib.util.find_spec("numba") is None:
        pytest.skip("numba is not installed")
    seen = _real(REAL_NUMBA, "after-a-parallel-call")
    started_with = seen["started_with"]
    if started_with <= 2:
        pytest.skip("numba starts no more than 2 threads here")
    assert (seen["answers"], seen["threads"]) == ([1000.0, 2000.0], [2, started_with])
    assert seen["variable"] is None
    assert seen["changes"]["NUMBA_NUM_THREADS"][0] == "left"
    assert seen["changes"]["numba"] == ["set", CALLING_THREAD]
    assert seen["asked_for"] == [[1, 2, 3], [1, 2, 3]]


REAL_FORK = """
import json
import multiprocessing
import sys

import numpy

import rightthreads

name = sys.argv[1]
library = __import__(name)
ones = numpy.ones((200, 200))


def count():
    if name == "numba":
        return library.get_num_threads()
    if name == "torch":
        return library.get_num_threads()
    if name == "numexpr":
        return library.utils.get_num_threads()
    if name == "pyarrow":
        return library.cpu_count()
    return 0


def work():
    # One parallel operation of the library. Every answer is 400.0.
    if name == "numba":
        return float(double_sum(ones[0]))
    if name == "torch":
        return float((library.ones(200, 200) @ library.ones(200, 200))[0, 0]) * 2
    if name == "numexpr":
        return float(library.evaluate("ones * 2")[0].sum())
    if name == "polars":
        frame = library.DataFrame({"x": ones[0], "key": [1, 2] * 100})
        return float(frame.lazy().group_by("key").agg(library.col("x").sum()).collect()["x"].sum()) * 2
    if name == "pyarrow":
        tables = library.table({"x": numpy.full(100_000, 2.0)})
        return float(tables.group_by("x").aggregate([("x", "sum")])["x_sum"][0].as_py()) / 500
    return float((ones @ ones)[0, 0]) * 2


if name == "numba":

    @library.njit(parallel=True)
    def double_sum(values):
        total = 0.0
        for i in library.prange(values.shape[0]):
            total += 2 * values[i]
        return total


def child(results):
    results.put([work(), count()])


result = rightthreads.apply(cpus=2)
fork = multiprocessing.get_context("fork")
results = fork.SimpleQueue()
process = fork.Process(target=child, args=(results,))
process.start()
process.join(300)
status = process.exitcode
if status is None:
    process.kill()
seen = {"status": status, "child": results.get() if status == 0 else None, "here": [work(), count()]}
print(json.dumps(seen))
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="macOS and Windows do not fork by default")
@pytest.mark.parametrize("name", ["numpy", "numba", "torch", "numexpr", "pyarrow", "polars"])
def test_real_worker_processes_forked_after_apply_still_run(clean_env, name):
    # Numba on GNU OpenMP stops a forked worker when its threads started in
    # the parent, and Polars hangs in one, so apply() must not start them.
    for module in ("numpy", name):
        if importlib.util.find_spec(module) is None:
            pytest.skip(f"{module} is not installed")
    seen = _real(REAL_FORK, name)
    assert seen["status"] == 0
    assert seen["child"] == seen["here"]
    assert seen["here"][0] == 400.0
    assert seen["here"][1] <= 2


REAL_OPENMP_COUNT = """
import ctypes
import json

import lightgbm  # noqa: F401
import numba  # noqa: F401

import rightthreads

runtime = ctypes.CDLL("libgomp.so.1")
before = runtime.omp_get_max_threads()
rightthreads.apply(cpus=2)
print(json.dumps([before, runtime.omp_get_max_threads()]))
"""


def test_real_numba_does_not_raise_the_openmp_count_of_another_library(clean_env):
    # LightGBM and Numba share the OpenMP runtime of the system. Numba sets
    # the count of that runtime to its own when its threads start.
    for module in ("lightgbm", "numba"):
        if importlib.util.find_spec(module) is None:
            pytest.skip(f"{module} is not installed")
    if not sys.platform.startswith("linux"):
        pytest.skip("asks the GNU OpenMP runtime of Linux")
    clean_env["OMP_NUM_THREADS"] = "1"
    assert _real(REAL_OPENMP_COUNT, "-") == [1, 1]


REAL_SKLEARN = """
import ctypes
import glob
import importlib.util
import json
import os
import subprocess
import sys
import threading

import rightthreads

loaded = sys.argv[1]
if loaded == "its OpenMP runtime":
    folder = os.path.dirname(os.path.dirname(importlib.util.find_spec("sklearn").origin))
    found = glob.glob(os.path.join(folder, "scikit_learn.libs", "libgomp*"))
    if not found:
        print("null")
        raise SystemExit
    ctypes.CDLL(found[0])
elif loaded != "nothing":
    __import__(loaded)
rightthreads.apply(cpus=2)

from sklearn.utils._openmp_helpers import _openmp_effective_n_threads  # noqa: E402

counts = [_openmp_effective_n_threads()]
thread = threading.Thread(target=lambda: counts.append(_openmp_effective_n_threads()))
thread.start()
thread.join()
code = "import os; print(os.environ.get('OMP_NUM_THREADS'))"
child = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
print(json.dumps([*counts, int(child.stdout)]))
"""


@pytest.mark.parametrize("loaded", ["sklearn", "xgboost", "its OpenMP runtime", "nothing"])
def test_real_scikit_learn_still_follows_the_quota(clean_env, loaded):
    # Once OMP_NUM_THREADS is in os.environ, scikit-learn goes by the count
    # its OpenMP runtime has. A runtime that was loaded before apply() has one
    # thread for each CPU of the machine, in every thread but the calling one.
    for module in ("sklearn", "xgboost"):
        if module in ("sklearn", loaded) and importlib.util.find_spec(module) is None:
            pytest.skip(f"{module} is not installed")
    # loky counts the CPUs for scikit-learn, and takes this like a quota of 2.
    clean_env["LOKY_MAX_CPU_COUNT"] = "2"
    counts = _real(REAL_SKLEARN, loaded)
    if counts is None:
        pytest.skip("scikit-learn has no OpenMP runtime of its own here")
    assert counts == [2, 2, 2]


REAL_PYARROW = """
import json
import sys

import pyarrow

import rightthreads

started_with, reading_with = pyarrow.cpu_count(), pyarrow.io_thread_count()
if sys.argv[1] == "sized-by-the-program":
    pyarrow.set_cpu_count(started_with + 1)
pyarrow.table({"x": list(range(100))}).group_by("x").aggregate([("x", "sum")])
result = rightthreads.apply(cpus=1)
actions = [change.action for change in result.changes if change.name == "pyarrow"]
seen = {"started_with": started_with, "after": pyarrow.cpu_count(), "actions": actions}
rightthreads.apply(cpus=1, force=True)
same = pyarrow.io_thread_count() == reading_with
print(json.dumps({**seen, "forced": pyarrow.cpu_count(), "io_pool_is_the_same": same}))
"""


def test_real_pyarrow_pool_is_resized_after_it_was_used(clean_env):
    if importlib.util.find_spec("pyarrow") is None:
        pytest.skip("pyarrow is not installed")
    seen = _real(REAL_PYARROW, "at-its-own-size")
    if seen["started_with"] == 1:
        pytest.skip("pyarrow starts one thread here")
    assert (seen["after"], seen["actions"]) == (1, ["set"])
    seen = _real(REAL_PYARROW, "sized-by-the-program")
    assert (seen["after"], seen["actions"], seen["forced"]) == (seen["started_with"] + 1, ["kept"], 1)
    assert seen["io_pool_is_the_same"]


REAL_NUMBA_ALONE = """
import json
import os

import numba
import numpy


@numba.njit(parallel=True)
def first(values):
    total = 0.0
    for i in numba.prange(values.shape[0]):
        total += values[i]
    return total


values = numpy.ones(1000)
first(values)
os.environ["NUMBA_NUM_THREADS"] = str(numba.config.NUMBA_NUM_THREADS + 1)


@numba.njit(parallel=True)
def second(values):
    total = 0.0
    for i in numba.prange(values.shape[0]):
        total += 2 * values[i]
    return total


try:
    second(values)
    outcome = "compiled"
except Exception as error:
    outcome = f"{type(error).__name__}: {error}"
print(json.dumps({"outcome": outcome}))
"""


def test_real_numba_refuses_a_changed_variable_once_its_threads_run(clean_env):
    # The reason apply() leaves NUMBA_NUM_THREADS alone under a loaded Numba.
    # If Numba stops raising here, that rule can go.
    if importlib.util.find_spec("numba") is None:
        pytest.skip("numba is not installed")
    outcome = _real(REAL_NUMBA_ALONE, "-")["outcome"]
    assert outcome.startswith("RuntimeError")
    assert "NUMBA_NUM_THREADS" in outcome


REAL_SCOPES = """
import json
import os
import threading

import numpy
import threadpoolctl

for name in ("scipy.linalg", "torch", "sklearn"):
    try:
        __import__(name)
    except ImportError:
        pass
import rightthreads


def sizes():
    found = {}
    for info in threadpoolctl.threadpool_info():
        found.setdefault(os.path.basename(info["filepath"]), []).append(info["num_threads"])
    return found


before = sizes()
result = rightthreads.apply(cpus=1)
here = sizes()
elsewhere = {}
thread = threading.Thread(target=lambda: elsewhere.update(sizes()))
thread.start()
thread.join()
pools = [[c.name, c.action, c.detail] for c in result.changes if c.kind == "runtime"]
print(json.dumps({"before": before, "here": here, "elsewhere": elsewhere, "pools": pools}))
"""


def test_real_pools_resized_for_the_whole_process_are_seen_so_from_a_new_thread(clean_env):
    # A resize is reported without a remark only where it reaches every
    # thread. A pool marked "for the calling thread only" may or may not.
    for module in ("numpy", "threadpoolctl"):
        if importlib.util.find_spec(module) is None:
            pytest.skip(f"{module} is not installed")
    seen = _real(REAL_SCOPES, "-")
    resized = [(name, detail) for name, action, detail in seen["pools"] if action == "set" and "(" in name]
    if not resized:
        pytest.skip("no BLAS or OpenMP pool was resized here")
    for name, detail in resized:
        filename = os.path.basename(name.rsplit("(", 1)[1].rstrip(")"))
        assert set(seen["here"][filename]) == {1}, name
        if detail == "":
            assert set(seen["elsewhere"][filename]) == {1}, name
        else:
            assert detail == CALLING_THREAD


REAL_POLARS = """
import json
import sys

import rightthreads
from rightthreads import _apply

mode = sys.argv[1]
if mode == "apply first":
    result = rightthreads.apply(cpus=1)
import polars

if mode == "import and query first":
    polars.DataFrame({"x": [1, 2]}).lazy().select(polars.col("x").sum()).collect()
runs = [_apply._polars_runs()]
if mode != "apply first":
    result = rightthreads.apply(cpus=1)
runs.append(_apply._polars_runs())
size = getattr(polars, "thread_pool_size", None) or polars.threadpool_size
changes = [[change.action, change.detail] for change in result.changes if change.name == "polars"]
print(json.dumps({"runs": runs, "changes": changes, "size": size()}))
"""


def _real(code: str, mode: str, timeout: int = 600) -> dict:
    done = subprocess.run(
        [sys.executable, "-c", code, mode], capture_output=True, text=True, timeout=timeout, check=True
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


REAL_SIZED_BY_PROGRAM = """
import json
import sys

import numexpr
import numpy  # noqa: F401
import threadpoolctl
import torch

import rightthreads

size = int(sys.argv[1])
torch.set_num_threads(size)
numexpr.set_num_threads(size)
threadpoolctl.threadpool_limits(size, user_api="blas")


def sizes():
    blas = [info["num_threads"] for info in threadpoolctl.threadpool_info() if info["user_api"] == "blas"]
    return [torch.get_num_threads(), numexpr.utils.get_num_threads(), *blas]


result = rightthreads.apply(cpus=2)
kept = sizes()
rightthreads.apply(cpus=2, force=True)
actions = {change.name: change.action for change in result.changes if change.kind == "runtime"}
print(json.dumps({"kept": kept, "forced": sizes(), "actions": actions}))
"""


def test_real_pools_the_program_sized_are_kept_until_force(clean_env):
    for module in ("torch", "numexpr", "numpy", "threadpoolctl"):
        if importlib.util.find_spec(module) is None:
            pytest.skip(f"{module} is not installed")
    own = _apply._cpu_counts(rightthreads.detect())
    size = next((n for n in range(3, 64) if n not in own and all(n != min(c, 16) for c in own)), None)
    if size is None:
        pytest.skip("no pool size here that the libraries would not pick by themselves")
    seen = _real(REAL_SIZED_BY_PROGRAM, str(size))
    assert set(seen["kept"]) == {size}
    assert set(seen["forced"]) == {2}
    assert seen["actions"]["torch intra-op"] == "kept"
    assert seen["actions"]["numexpr"] == "kept"


REAL_PYTHON_CPU_COUNT = """
import json
import os
import subprocess
import sys

import rightthreads

COUNTS = "import os; print(os.cpu_count(), os.process_cpu_count())"
before = [os.cpu_count(), os.process_cpu_count()]
fresh = dict(os.environ, RIGHTTHREADS_CPUS="1")
rightthreads.apply(cpus=1)
after = [os.cpu_count(), os.process_cpu_count()]
child = subprocess.run([sys.executable, "-c", COUNTS], capture_output=True, text=True, check=True)
auto = "import rightthreads.auto; " + COUNTS
by_auto = subprocess.run([sys.executable, "-c", auto], env=fresh, capture_output=True, text=True, check=True)
seen = {"before": before, "after": after, "child": child.stdout.split(), "auto": by_auto.stdout.split()}
print(json.dumps(seen))
"""


@pytest.mark.skipif(sys.version_info < (3, 13), reason="Python 3.12 and older ignore PYTHON_CPU_COUNT")
def test_real_python_cpu_count_reaches_only_processes_started_later(clean_env):
    # CPython reads PYTHON_CPU_COUNT once, when the interpreter starts.
    seen = _real(REAL_PYTHON_CPU_COUNT, "-")
    assert seen["after"] == seen["before"]
    assert seen["child"] == ["1", "1"]
    assert seen["auto"] == [str(count) for count in seen["before"]]


def test_real_polars_is_sized_before_its_import_and_not_started_after_it(clean_env):
    if importlib.util.find_spec("polars") is None:
        pytest.skip("polars is not installed")
    early = _real(REAL_POLARS, "apply first")
    assert (early["size"], early["changes"]) == (1, [])

    # Asking a Polars that does not run for its size would start it.
    idle = _real(REAL_POLARS, "import first")
    assert idle["runs"] == [False, False]
    unread = "size not read, because asking starts its threads. Call apply() before importing polars"
    assert idle["changes"] == [["left", unread]]

    running = _real(REAL_POLARS, "import and query first")
    if not sys.platform.startswith("linux"):
        assert running["changes"] == [["left", unread]]
        return
    assert running["runs"] == [True, True]
    if running["size"] > 1:
        refused = "Polars cannot be resized. Call apply() before importing polars."
        assert running["changes"] == [["failed", refused]]
    else:
        assert running["changes"] == [["left", "already small enough"]]


REAL_TENSORFLOW = """
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf
import rightthreads


def operation():
    return float(tf.reduce_sum(tf.linalg.matmul(tf.ones((8, 8)), tf.ones((8, 8)))).numpy())


if sys.argv[1] == "after-an-operation":
    operation()
result = rightthreads.apply(cpus=1)
looked = sys.modules["tensorflow.python.eager.context"].context()._physical_devices is not None
operation()
threading = tf.config.threading
sizes = [threading.get_intra_op_parallelism_threads(), threading.get_inter_op_parallelism_threads()]
rows = [change for change in result.changes if change.name.startswith("tensorflow")]
actions = {change.name: change.action for change in rows}
details = [change.detail for change in rows]
print(json.dumps({"sizes": sizes, "actions": actions, "details": details, "looked for devices": looked}))
"""


def test_real_tensorflow_takes_the_count_only_before_its_first_operation(clean_env):
    if importlib.util.find_spec("tensorflow") is None:
        pytest.skip("tensorflow is not installed")
    early = _real(REAL_TENSORFLOW, "before-any-operation", timeout=1800)
    assert early["sizes"] == [1, 1]
    assert early["actions"] == {"tensorflow intra-op": "set", "tensorflow inter-op": "set"}
    # A process forked after TensorFlow has looked for GPUs cannot use them.
    assert early["looked for devices"] is False

    # 0 is TensorFlow's word for "pick the size yourself".
    late = _real(REAL_TENSORFLOW, "after-an-operation", timeout=1800)
    assert late["sizes"] == [0, 0]
    assert late["actions"] == {"tensorflow intra-op": "failed", "tensorflow inter-op": "failed"}

    # Under `rightthreads run` it started with the variables.
    clean_env.update({"TF_NUM_INTRAOP_THREADS": "1", "TF_NUM_INTEROP_THREADS": "1"})
    clean_env[MARKER] = "1:TF_NUM_INTRAOP_THREADS,TF_NUM_INTEROP_THREADS"
    wrapped = _real(REAL_TENSORFLOW, "after-an-operation", timeout=1800)
    assert wrapped["actions"] == {"tensorflow intra-op": "left", "tensorflow inter-op": "left"}
    assert wrapped["details"] == [
        "it started with TF_NUM_INTRAOP_THREADS=1",
        "it started with TF_NUM_INTEROP_THREADS=1",
    ]


# --- ONNX Runtime ------------------------------------------------------------


class FakeSessionOptions:
    def __init__(self):
        self.intra_op_num_threads = 0
        self.inter_op_num_threads = 0


@pytest.fixture
def fake_ort(monkeypatch):
    module = types.ModuleType("onnxruntime")
    module.SessionOptions = FakeSessionOptions
    monkeypatch.setitem(sys.modules, "onnxruntime", module)
    return module


def test_ort_options_get_the_count(clean_env, limited, fake_ort):
    options = rightthreads.ort_session_options()
    assert isinstance(options, FakeSessionOptions)
    assert (options.intra_op_num_threads, options.inter_op_num_threads) == (2, 2)


def test_ort_options_are_untouched_without_a_limit(clean_env, unlimited, fake_ort):
    options = rightthreads.ort_session_options()
    assert (options.intra_op_num_threads, options.inter_op_num_threads) == (0, 0)


def test_ort_keeps_a_count_the_user_set(clean_env, limited, fake_ort):
    mine = FakeSessionOptions()
    mine.intra_op_num_threads = 5
    options = rightthreads.ort_session_options(mine)
    assert options is mine
    assert (options.intra_op_num_threads, options.inter_op_num_threads) == (5, 2)
    forced = rightthreads.ort_session_options(mine, force=True)
    assert (forced.intra_op_num_threads, forced.inter_op_num_threads) == (2, 2)


@pytest.mark.parametrize(
    ("cpus", "sessions", "threads"), [(8, 1, 8), (8, 4, 2), (8, 3, 2), (2, 4, 1), (1, 1, 1)]
)
def test_ort_divides_the_cpus_among_sessions(clean_env, unlimited, fake_ort, cpus, sessions, threads):
    options = rightthreads.ort_session_options(cpus=cpus, sessions=sessions)
    assert options.intra_op_num_threads == threads


@pytest.mark.parametrize(("sessions", "threads"), [(2, 4), (4, 2)])
def test_ort_sessions_divide_the_machine_when_there_is_no_limit(
    clean_env, unlimited, fake_ort, sessions, threads
):
    options = rightthreads.ort_session_options(sessions=sessions)
    assert (options.intra_op_num_threads, options.inter_op_num_threads) == (threads, threads)


@pytest.mark.parametrize("bad", [0, -2, 1.5, True])
def test_ort_sessions_must_be_a_positive_whole_number(clean_env, limited, fake_ort, bad):
    with pytest.raises(ValueError, match="sessions"):
        rightthreads.ort_session_options(sessions=bad)


def test_ort_copies_a_number_the_user_put_in_the_variable(clean_env, limited, fake_ort, monkeypatch):
    monkeypatch.setenv("ORT_INTRA_OP_NUM_THREADS", "5")
    options = rightthreads.ort_session_options()
    assert (options.intra_op_num_threads, options.inter_op_num_threads) == (5, 2)
    forced = rightthreads.ort_session_options(force=True)
    assert (forced.intra_op_num_threads, forced.inter_op_num_threads) == (2, 2)


@pytest.mark.parametrize("count", [1, 3])
def test_ort_copies_the_users_variable_without_a_limit_too(
    clean_env, unlimited, fake_ort, monkeypatch, count
):
    monkeypatch.setenv("ORT_INTRA_OP_NUM_THREADS", str(count))
    options = rightthreads.ort_session_options()
    assert (options.intra_op_num_threads, options.inter_op_num_threads) == (count, 0)
    # force has no count to force when nothing limits the process.
    forced = rightthreads.ort_session_options(force=True)
    assert (forced.intra_op_num_threads, forced.inter_op_num_threads) == (0, 0)


@pytest.mark.parametrize("junk", ["", " ", "many", "0", "-3"])
def test_ort_ignores_a_variable_that_holds_no_count(clean_env, limited, fake_ort, monkeypatch, junk):
    monkeypatch.setenv("ORT_INTRA_OP_NUM_THREADS", junk)
    assert rightthreads.ort_session_options().intra_op_num_threads == 2


def test_ort_keeps_the_share_an_outer_call_gave(clean_env, limited, fake_ort, no_libraries):
    # `rightthreads run --workers 2` outside: each worker's variables say 1.
    rightthreads.apply(workers=2)
    assert os.environ["ORT_INTRA_OP_NUM_THREADS"] == "1"
    options = rightthreads.ort_session_options()
    assert (options.intra_op_num_threads, options.inter_op_num_threads) == (1, 1)
    # A larger count of its own does not lift the share. force does.
    assert rightthreads.ort_session_options(cpus=8).intra_op_num_threads == 1
    assert rightthreads.ort_session_options(cpus=8, force=True).intra_op_num_threads == 8


def test_ort_sessions_inside_an_outer_share(clean_env, unlimited, fake_ort, no_libraries):
    rightthreads.apply(cpus=8, workers=2)  # each worker has 4 threads
    assert rightthreads.ort_session_options(cpus=8).intra_op_num_threads == 4
    # Four sessions in a worker: 8 // 4 is below the share, so it is taken.
    assert rightthreads.ort_session_options(cpus=8, sessions=4).intra_op_num_threads == 2
    # The share is not divided by the sessions, as it is not divided by workers.
    assert rightthreads.ort_session_options(cpus=8, sessions=2).intra_op_num_threads == 4


def test_ort_sessions_may_be_a_numpy_integer(clean_env, unlimited, fake_ort):
    numpy = pytest.importorskip("numpy")
    options = rightthreads.ort_session_options(cpus=numpy.float64(8), sessions=numpy.int64(4))
    assert options.intra_op_num_threads == 2
    assert type(options.intra_op_num_threads) is int


def test_ort_goes_below_what_an_outer_call_set(clean_env, limited, fake_ort, no_libraries):
    rightthreads.apply(cpus=8)
    assert os.environ["ORT_INTRA_OP_NUM_THREADS"] == "8"
    assert rightthreads.ort_session_options().intra_op_num_threads == 2
    assert rightthreads.ort_session_options(cpus=8, sessions=4).intra_op_num_threads == 2


def test_ort_uses_an_outer_share_when_no_limit_is_found(clean_env, unlimited, fake_ort, no_libraries):
    rightthreads.apply(workers=4)
    assert os.environ["ORT_INTRA_OP_NUM_THREADS"] == "2"
    options = rightthreads.ort_session_options()
    assert (options.intra_op_num_threads, options.inter_op_num_threads) == (2, 2)


def test_ort_keeps_an_earlier_count_above_the_machine(clean_env, unlimited, fake_ort, no_libraries):
    # Nothing limits the process, so the count this machine has decides
    # nothing. The 16 that an earlier call asked for stays.
    rightthreads.apply(cpus=16)
    options = rightthreads.ort_session_options()
    assert (options.intra_op_num_threads, options.inter_op_num_threads) == (16, 16)


def test_real_onnxruntime_options(clean_env, unlimited):
    onnxruntime = pytest.importorskip("onnxruntime")
    options = rightthreads.ort_session_options(cpus=2)
    assert isinstance(options, onnxruntime.SessionOptions)
    assert (options.intra_op_num_threads, options.inter_op_num_threads) == (2, 2)
