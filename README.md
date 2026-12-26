# rightthreads

rightthreads reads the CPU limit of the container it runs in and sizes the thread pools of numeric
libraries to match. It sets the thread-count variables before a command starts, resizes pools that are
already running, and reports every change.

```
rightthreads run -- python train.py
```

A container limited to 2 CPUs on an 8-CPU host still shows 8 CPUs to the programs inside it. NumPy,
PyTorch, ONNX Runtime and others size their thread pools for the whole machine. The kernel enforces the
limit by pausing the whole container once its threads have used the quota for the current 100 ms period.

How much time that costs depends on the program. In a container limited to 2 CPUs on a machine with 64, a
short PyTorch training run took 242 s, and 12 s under `rightthreads run`. A pandas and NumPy pipeline took
134 s and 23 s. With a limit of 16 CPUs the training was 5.5 times as fast and the pipeline 1.9 times.

rightthreads can also make a program slower. One that stays within its limit anyway can lose by having
fewer threads. A PyTorch convolution with pauses between the calls took 16% longer. A scikit-learn grid
search has nothing to gain, because joblib divides the CPUs among its workers itself. Under version 0.1.0
with 16 CPUs it took over nine times as long, because each worker got the full count. Since 0.1.1 each
worker gets its share. These are small programs on two kinds of machine, so time your own both ways.

This is version 0.1.1. It reads Linux cgroups, so it acts in Linux containers. On macOS it finds no limit
and changes nothing, unless you give it a CPU count or `--workers`. Windows has not been run.
[docs/details.md](https://github.com/prawalpokharel/rightthreads/blob/main/docs/details.md) has the full
rules, the library measurements, the timed runs and what is verified. The recorded runs are in
[benchmarks/results](https://github.com/prawalpokharel/rightthreads/tree/main/benchmarks/results).

## Try it

You need Docker and a clone of the repository:

```
git clone https://github.com/prawalpokharel/rightthreads
cd rightthreads
```

This gives a container 2 CPUs, installs rightthreads, NumPy and threadpoolctl in it, and prints the
report:

<!-- recorded: benchmarks/results/report-python313.txt -->
```text
$ docker run --rm --cpus=2 -v "$PWD:/src:ro" python:3.13-slim sh -c "pip install -q --disable-pip-version-check --root-user-action=ignore /src numpy threadpoolctl && rightthreads report"
rightthreads 0.1.1

Detected
  machine             8 CPUs
  scheduler affinity  8 CPUs
  cgroup v2 cpuset    8 CPUs  /sys/fs/cgroup/cpuset.cpus.effective
  cgroup v2 quota     2 CPUs  /sys/fs/cgroup/cpu.max holds "200000 100000"

Usable: 2 CPUs (cgroup v2 quota of 2 CPUs on a machine with 8)

Environment variables that `rightthreads run` would give the command
  OMP_NUM_THREADS           2  set
  OPENBLAS_NUM_THREADS      -  left: unset, so it follows OMP_NUM_THREADS
  MKL_NUM_THREADS           -  left: unset, so it follows OMP_NUM_THREADS
  BLIS_NUM_THREADS          -  left: unset, so it follows OMP_NUM_THREADS
  NUMEXPR_NUM_THREADS       -  left: unset, so it follows OMP_NUM_THREADS
  NUMBA_NUM_THREADS         2  set
  POLARS_MAX_THREADS        2  set
  TF_NUM_INTRAOP_THREADS    2  set
  TF_NUM_INTEROP_THREADS    2  set
  ORT_INTRA_OP_NUM_THREADS  2  set
  ORT_INTER_OP_NUM_THREADS  2  set
  PYTHON_CPU_COUNT          2  set
  PYTHONPATH                +  set: one folder added, so that joblib's workers share the CPUs

Libraries found here, each started in a fresh process. A count is the library's own answer,
or the threads it started for a small job where it has no way to ask.
  library         pool                    threads now  with rightthreads
  python 3.13.18  os.cpu_count()          8            2
                  os.process_cpu_count()  8            2
  numpy 2.5.5     openblas 0.3.34.237.2   8            2
```

Without Docker, install rightthreads and run `rightthreads report --cpus 2`. It shows what a 2-CPU limit
would change on the machine you are on.

## Install

```
pip install rightthreads
```

Python 3.10 or newer, and no required dependencies. `pip install "rightthreads[threadpoolctl]"` adds
threadpoolctl 3.5 or newer, which `apply()` needs to resize BLAS and OpenMP pools that are already
loaded.

## Use

`rightthreads run -- COMMAND` sets the variables and then replaces itself with the command, so the
command keeps the process ID and the exit status. It prints one line to standard error first. `-q`
silences that line and `-v` prints the full tables. The runs below use `rightthreads-bench`, the image
that `benchmarks/Dockerfile` builds.

<!-- recorded: benchmarks/results/threads-plain.txt -->
```text
$ docker run --rm --cpus=2 rightthreads-bench python show_threads.py
os.cpu_count()         8
NumPy BLAS threads     8
PyTorch intra-op       8
```

<!-- recorded: benchmarks/results/threads-rightthreads.txt -->
```text
$ docker run --rm --cpus=2 rightthreads-bench rightthreads run -- python show_threads.py
rightthreads: 2 CPUs (cgroup v2 quota of 2 CPUs on a machine with 8). Set 8 variables to 2.
os.cpu_count()         8
NumPy BLAS threads     2
PyTorch intra-op       2
```

`os.cpu_count()` stays at 8 there because that image has Python 3.12. Python 3.13 and newer read
`PYTHON_CPU_COUNT`, as in the report above. As the entry point of an image, rightthreads covers every
command the container is given. A command started with `docker exec` does not go through it.

<!-- from: benchmarks/Dockerfile.entrypoint -->
```dockerfile
FROM rightthreads-bench
ENTRYPOINT ["rightthreads", "run", "--"]
CMD ["python", "show_threads.py"]
```

In Python, call `apply()` before the numeric libraries are imported. It sets the variables for this
process and for its children.

<!-- from: benchmarks/apply_first.py -->
```python
import rightthreads

result = rightthreads.apply()
print(result.summary())
```

<!-- recorded: benchmarks/results/apply-first.txt -->
```text
$ docker run --rm --cpus=2 rightthreads-bench python apply_first.py
rightthreads: 2 CPUs (cgroup v2 quota of 2 CPUs on a machine with 8). Set 8 variables to 2.
NumPy BLAS threads  2
PyTorch intra-op    2
PyTorch inter-op    8
```

PyTorch's inter-op pool is still 8 there, because no variable sizes it. When a library is already
imported, `apply()` resizes its running pools, the inter-op pool too. It knows those of PyTorch, numexpr,
Numba, PyArrow and TensorFlow, and with threadpoolctl also BLAS and OpenMP pools. It only makes a pool
smaller, unless `force=True`. A call before the imports reaches more than a call after them. Some pools
can be resized for the calling thread only, and numexpr only while the program has no other thread. A
notebook always has some. Where scikit-learn is installed, a late call may also not reach a child process
that is started with a copy of `os.environ`.

`import rightthreads.auto` calls `apply()` once at import. `rightthreads.cpu_count()` returns the usable
CPU count, for sizing a process pool of your own. Python 3.13 and newer read `PYTHON_CPU_COUNT` only
when they start, so after `apply()` only child processes see the count in `os.cpu_count()`. The calling
process keeps the count it started with, and Python 3.12 and older ignore the variable.

ONNX Runtime sizes its pools per session. `ort_session_options()` returns session options with the
counts filled in. Releases before 1.29 need it, because they do not read the `ORT_` variables:

<!-- from: benchmarks/ort_session.py -->
```python
options = rightthreads.ort_session_options()
session = onnxruntime.InferenceSession(path, sess_options=options)
```

In Kubernetes, rightthreads finds the container's CPU limit. A CPU request alone is no limit, so it then
finds all CPUs of the node. `docs/details.md` shows how to hand the request over in `RIGHTTHREADS_CPUS`.

Child processes inherit the variables, so a program that starts N worker processes runs N pools of full
size. `--workers N`, or `apply(workers=N)`, gives each pool the CPUs divided by N. `torchrun` needs that. On
its own it gives each process one thread, but only while `OMP_NUM_THREADS` is unset.

joblib needs no `--workers`, and neither does scikit-learn, which starts its workers through joblib.
rightthreads has joblib divide the counts among them. To reach joblib, `rightthreads run` puts a folder of
its own in front of `PYTHONPATH`, and `apply()` also wraps a method of joblib in the running program.
`--skip PYTHONPATH` turns this off. A Python started with `-I`, `-E` or `-S` does not use the folder, so
there joblib does need `--workers`. Put a tool that starts Python programs, such as
`opentelemetry-instrument`, in front of `rightthreads run`.

To look without changing anything, `rightthreads report` prints what was detected, the variables it
would set, and the threads each installed library starts now and would start (`--json` gives JSON).
`rightthreads count` prints the usable CPU count, and `eval "$(rightthreads env)"` sets the variables in
the current shell.

## Rules

- A variable you set yourself is kept, and so is the pool it controls. `--force` replaces it. If you set
  it after the library was imported, `apply()` gives your count to the running pool.
- OpenBLAS, MKL, BLIS and numexpr read `OMP_NUM_THREADS` while their own variable is unset, so
  rightthreads leaves those four unset where it can. A program that sets `OMP_NUM_THREADS` itself, before
  it imports them, then gets its own count in them. With `--workers` the four are set too, because joblib
  gives its workers a count of its own in every variable that is unset.
- A loaded pool that your program sized itself, for example with `torch.set_num_threads(6)`, is kept
  too. rightthreads tells it by its size: larger than the count, and not a size the library picks by
  itself. `force=True` resizes it.
- With no limit, nothing is changed, unless you give a count (`--cpus`, `RIGHTTHREADS_CPUS` or
  `PYTHON_CPU_COUNT`) or `--workers`, or an earlier rightthreads call left a count.
- A pool that is already running is only made smaller, unless `force=True`.
- `PYTHON_CPU_COUNT` and `-X cpu_count`, when you set them, size every pool, even above the CPUs found.
- The summary line warns when such a count is above the CPUs found, when `RIGHTTHREADS_CPUS` or
  `PYTHON_CPU_COUNT` holds no count and was ignored, and when a cgroup that may hold a quota could not be
  read.
- `NUMBA_NUM_THREADS` is also the most that `numba.set_num_threads` accepts. Under a limit of 2, a program
  that asks Numba for 4 threads gets an error. `--skip NUMBA_NUM_THREADS` leaves Numba alone.
- numexpr prints an error and runs on one thread when it is given more threads than `NUMEXPR_MAX_THREADS`.
  rightthreads stays below that number if it is set first. A program that sets it later has to set
  `NUMEXPR_NUM_THREADS` too.
- Besides the thread variables, child processes get the folder on `PYTHONPATH` and `RIGHTTHREADS_MANAGED`.
  The latter records what rightthreads set, so that a later call can tell its own values from yours.

[docs/details.md](https://github.com/prawalpokharel/rightthreads/blob/main/docs/details.md) lists every
variable and the remaining rules.

## What is verified

Detection has over 200 tests, most of them on fake cgroup trees, and was checked under real limits with
cgroup v2 and v1, and in the pods of a small Kubernetes cluster. joblib's workers got their share with nine
releases, from 0.14.1 to 1.6.0. The test suite passes on Python 3.10 to 3.15 in Linux containers and on
macOS. Version 0.1.0 was tested on x86-64 too, and version 0.1.1 only on arm64. Every output shown here was
recorded by the scripts in `benchmarks/`. Windows is not verified. The timed runs above were made with
version 0.1.0. There is an older set, made on a busy laptop with a limit of 2 CPUs. NumPy showed no clear
difference there, and PyTorch was slower under rightthreads.

## Changes in 0.1.1

- Each joblib worker, such as those of a scikit-learn grid search, gets its share of the CPUs. Before, each
  one got the full count. Child processes get one more folder on `PYTHONPATH` for this, and
  `--skip PYTHONPATH` turns it off.
- A number in the digits of another script, such as `٤` in `OMP_NUM_THREADS`, is no count any more. OpenBLAS
  does not read it and starts a thread for every CPU, so it now gets a count of its own. With such a number
  in `PYTHON_CPU_COUNT`, rightthreads ignores that variable and says so.
- `report` no longer lists packages of the current folder when its search for the installed libraries
  fails or takes too long.
- `report` no longer ends with an error when a variable holds a letter that standard output cannot show.
- The documentation covers Kubernetes, CPU requests and the times of three whole programs.

## Development

In a clone of the repository:

```
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
.venv/bin/ruff check .
.venv/bin/mypy
```

The detection tests build fake cgroup trees, so they run on any system. A test that starts a real
library skips when that library is not installed. `tests/test_readme.py` checks each recorded block in
this file and in `docs/` against its file.

## Licence

MIT. See `LICENSE`.
