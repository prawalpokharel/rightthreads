"""Lets joblib divide the thread counts that rightthreads set among its worker processes.

joblib starts each worker with its share of the CPUs in OMP_NUM_THREADS and
six more variables. It does so only for a variable that is unset. One that is
set it hands on as it is, because it takes the value for the user's choice.
rightthreads sets the variables to the count for one process, so every worker
would start that many threads.

Python runs a module of this name at its start. ``rightthreads run`` puts the
folder of this file on PYTHONPATH, so the file runs in the Python programs
below the command, whichever version that is and whatever is installed there.
It therefore uses nothing else of rightthreads, and no syntax that an old
Python cannot read. In a program that does not import joblib it only waits.
``apply()`` imports the file from the package.
"""

import os
import sys

_BACKENDS = "joblib._parallel_backends"
_MARKER = "RIGHTTHREADS_MANAGED"
_CPUS = "cpus"


def _own_counts():
    """The variables that still hold the count rightthreads gave them, and the CPUs to divide.

    The marker names the CPUs too, because the counts may be one worker's
    share already, as after ``--workers``. Version 0.1.0 did not name them.
    """
    counts = {}
    cpus = 0
    for group in os.environ.get(_MARKER, "").split(";"):
        value, _, names = group.partition(":")
        if not value.isdigit():
            continue
        for name in names.split(","):
            if name == _CPUS:
                cpus = int(value)
            elif os.environ.get(name) == value:
                counts[name] = int(value)
    return counts, cpus or max(counts.values() or [1])


def _divided(backend, workers, env, cpus):
    """The variables joblib prepared for its workers, with the counts divided.

    A worker gets what joblib gives it where rightthreads is not used: the
    CPUs divided by the workers. ``cpus`` is the number of CPUs that joblib
    counts. The one of rightthreads is used where it is smaller, as under
    ``--cpus``. A program can also tell joblib the number of threads for each
    worker, in ``inner_max_num_threads``. That number then also lowers the
    counts in the variables joblib does not know.
    """
    counts, own_cpus = _own_counts()
    if not counts:
        return env
    told = backend.inner_max_num_threads
    share = max(min(own_cpus, cpus) // workers, 1) if told is None else told
    result = dict(env)
    for name in backend.MAX_NUM_THREADS_VARS:
        if told is not None:  # joblib has put that number in the place of ours.
            counts.pop(name, None)
        elif name not in os.environ:  # joblib has filled it in.
            result[name] = str(min(int(env[name]), share))
    groups = {}  # type: dict[str, list[str]]
    for name, count in counts.items():
        if name != "PYTHON_CPU_COUNT":
            count = min(count, share)
            result[name] = str(count)
        groups.setdefault(str(count), []).append(name)
    # A later call of rightthreads in the worker then knows these for its own,
    # and joblib in the worker divides no more than the worker's share.
    groups.setdefault(str(min(share, own_cpus)), []).append(_CPUS)
    result[_MARKER] = ";".join(count + ":" + ",".join(names) for count, names in groups.items())
    return result


def _wrap(backends):
    """Make joblib pass its workers' variables through ``_divided``."""
    base = getattr(backends, "ParallelBackendBase", None)
    prepare = getattr(base, "_prepare_worker_env", None)
    if base is None or prepare is None or hasattr(prepare, "by_rightthreads"):
        return

    def _prepare_worker_env(self, n_jobs, *args, **kwargs):
        env = prepare(self, n_jobs, *args, **kwargs)
        try:
            return _divided(self, n_jobs, env, backends.cpu_count())
        except Exception:  # A joblib that works in another way gets what it had.
            return env

    _prepare_worker_env.__doc__ = prepare.__doc__
    _prepare_worker_env.__dict__["by_rightthreads"] = True
    base._prepare_worker_env = _prepare_worker_env


class _JoblibFinder:
    """Waits in sys.meta_path for the program to import joblib.

    It stays there. Taking it out while another thread imports a module can
    make Python pass over the next finder.
    """

    def __init__(self):
        self.asking = False

    def find_spec(self, name, path=None, target=None):
        if name != _BACKENDS or self.asking:
            return None
        self.asking = True
        try:
            for finder in self.behind():
                if hasattr(finder, "find_spec"):
                    spec = finder.find_spec(name, path, target)
                    if spec is not None:
                        if hasattr(spec.loader, "exec_module"):
                            spec.loader = _JoblibLoader(spec.loader)
                        return spec
                elif sys.version_info < (3, 12) and finder.find_module(name, path) is not None:
                    return None  # Python asks it once more, and loads in the way of that time.
        finally:
            self.asking = False
        return None

    def behind(self):
        """The finders after this one, or all of them when another object stands in its place."""
        finders = list(sys.meta_path)
        return finders[finders.index(self) + 1 :] if self in finders else finders


class _JoblibLoader:
    """Runs the module with the loader that was found, and then wraps joblib's method.

    In all else it stands for that loader. A tool that changes another method
    of it, as ddtrace does, changes the one that was found.
    """

    def __init__(self, loader):
        self.loader = loader

    def __getattr__(self, name):
        if name == "loader":  # Not set yet, as while a copy is made.
            raise AttributeError(name)
        return getattr(self.loader, name)

    def __setattr__(self, name, value):
        if name in ("loader", "exec_module"):
            self.__dict__[name] = value
        else:
            setattr(self.loader, name, value)

    def exec_module(self, module):
        for holder, name in ((module, "__loader__"), (getattr(module, "__spec__", None), "loader")):
            if getattr(holder, name, None) is self:  # The program looks for the one that was found.
                setattr(holder, name, self.loader)
        self.loader.exec_module(module)
        _wrap(module)


def install():
    # type: () -> None
    """Wrap joblib's method, now or as soon as the program imports joblib."""
    if sys.modules.get(_BACKENDS) is not None:
        _wrap(sys.modules[_BACKENDS])
    elif not any(isinstance(finder, _JoblibFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _JoblibFinder())


def _run_the_hidden_one():
    """Run the sitecustomize that Python would have found without this one.

    A folder in front of this one can have such a file too. That is one of
    another tool, which has run already and then ran this one. The import
    would run it a second time, so its folder is left out of the search.
    """
    folder = os.path.dirname(os.path.abspath(__file__))
    if folder not in sys.path:  # It is there in another spelling, and the import would find this file.
        return
    path = [entry for entry in sys.path if entry != folder]
    front = path[: sys.path.index(folder)]
    ran = [entry for entry in front if os.path.exists(os.path.join(entry, "sitecustomize.py"))]
    sys.path[:] = [entry for entry in path if entry not in ran]
    this = sys.modules.pop(__name__, None)  # Some tools run this file without an entry there.
    try:
        import sitecustomize  # type: ignore[import-not-found]  # noqa: F401
    except ImportError as error:
        if getattr(error, "name", __name__) != __name__:
            raise
    finally:
        for entry in ran:
            sys.path.insert(path.index(entry), entry)
        if this is not None:
            sys.modules.setdefault(__name__, this)


if __name__ == "sitecustomize":
    if sys.version_info >= (3, 4) and os.environ.get(_MARKER):
        install()
    _run_the_hidden_one()
