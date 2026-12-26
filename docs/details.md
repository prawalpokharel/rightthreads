# rightthreads in detail

The README covers everyday use. This file covers the rest: how the count is found, every variable and
rule, what each library does on its own, the timed runs, and what has been verified.

Paths are relative to the top of the source tree, which is
[on GitHub](https://github.com/prawalpokharel/rightthreads). The recorded runs are in
`benchmarks/results/`. The source distribution has them too.

## How the CPU count is found

The first of these that applies wins:

1. `--cpus N`, or `cpus=N` in Python.
2. `RIGHTTHREADS_CPUS`.
3. `python -X cpu_count=N`, then `PYTHON_CPU_COUNT`, when you set them yourself.
4. The smallest of the machine's CPUs, the scheduler affinity mask, the cgroup cpuset and the cgroup
   CPU quota. Both cgroup v2 (`cpu.max`) and v1 (`cpu.cfs_quota_us` with `cpu.cfs_period_us`) are read,
   on every level of a nested cgroup that the process can see, and the tightest one counts.

A fractional quota is rounded up, so 2.5 CPUs gives 3 threads and 0.5 gives 1. `--round down` gives 2
and 1. A quota that rounds up to the whole machine, such as 7.5 CPUs of 8, changes nothing.

A count from step 3 is used even when it is above the CPUs found in step 4, because you set it, and it
reaches every pool. The one-line summary then warns:

<!-- recorded: benchmarks/results/macos.txt -->
```text
$ PYTHON_CPU_COUNT=16 rightthreads run -- true
rightthreads: 16 CPUs (PYTHON_CPU_COUNT is set). Warning: PYTHON_CPU_COUNT=16 is above the 8 CPUs of the machine, and is used because you set it. Set 7 variables to 16. Kept PYTHON_CPU_COUNT=16 (set by you).
```

The summary also warns when `RIGHTTHREADS_CPUS` or `PYTHON_CPU_COUNT` holds something that is no count and
was ignored. And it warns when a quota may have been missed: when the process's own cgroup is not visible,
or when a quota file on one of its levels could not be read. A quota found on another level is used all the
same. `rightthreads count` and `rightthreads env` print the same warnings to standard error, and
`rightthreads report` shows them as notes. `rightthreads run -q` and `apply()` print nothing, and
`import rightthreads.auto` prints the summary only with `RIGHTTHREADS_VERBOSE=1`. In Python the warnings
are in `result.detection.warnings`.

Two kinds of limit cannot be seen from inside a container. `benchmarks/results/detection-cgroup-v2.txt`
has runs of both:

- A limit on a level above the container's cgroup namespace. A container given `--cpus=4` under a parent
  slice limited to 1 CPU finds 1 in the host's cgroup namespace and 4 in a private one.
- A limit that a mount hides. With cgroup v2 and a private namespace, `-v /sys/fs/cgroup:/sys/fs/cgroup`
  or `-v /sys:/sys` puts the host's cgroup tree over the container's own. rightthreads then uses the whole
  machine and warns that it could not see its cgroup. It finds the limit with `--cgroupns=host`, or when
  the tree is mounted at another path.

## The variables

| Variable | Read by | How it was checked |
|---|---|---|
| `OMP_NUM_THREADS` | OpenMP runtimes | run: PyTorch, LightGBM, PyArrow, libgomp |
| `OPENBLAS_NUM_THREADS` | OpenBLAS | run: NumPy and SciPy wheels |
| `MKL_NUM_THREADS` | Intel MKL, PyTorch | run: NumPy on MKL, PyTorch |
| `BLIS_NUM_THREADS` | BLIS | run: Debian's NumPy on BLIS |
| `NUMEXPR_NUM_THREADS` | numexpr | run |
| `NUMBA_NUM_THREADS` | Numba | run |
| `POLARS_MAX_THREADS` | Polars | run |
| `TF_NUM_INTRAOP_THREADS`, `TF_NUM_INTEROP_THREADS` | TensorFlow | run |
| `ORT_INTRA_OP_NUM_THREADS`, `ORT_INTER_OP_NUM_THREADS` | ONNX Runtime 1.29 and newer | run on 1.29.0 and 1.32.0. Ignored by 1.28.0 |
| `PYTHON_CPU_COUNT` | CPython 3.13 and newer | run on 3.13.18. Ignored by 3.12 |

OpenBLAS, MKL, BLIS and numexpr read `OMP_NUM_THREADS` while their own variable is unset. So rightthreads
normally sets `OMP_NUM_THREADS` and leaves their four variables unset. The rules below say when it sets
them, for example with `--workers`.

PyTorch reads `MKL_NUM_THREADS` before `OMP_NUM_THREADS`, also in a build without MKL. Given 3 and 5,
PyTorch 2.15.0 without MKL starts 3 threads:

<!-- recorded: benchmarks/results/torch-variables.txt -->
```text
$ docker run --rm -e MKL_NUM_THREADS=3 -e OMP_NUM_THREADS=5 rightthreads-bench python -c 'import torch; print(torch.get_num_threads(), torch.backends.mkl.is_available())'
3 False
```

The OpenMP runtime that PyTorch uses, and an OpenBLAS built on it, follow PyTorch's count. So `apply()`
treats them as part of PyTorch's pool and goes by the same two variables. In the PyTorch wheel both come
with PyTorch. A PyTorch from conda shares those of the environment. `rightthreads.VARIABLES` lists the
variables, with a link to the library's documentation where one was found.

rightthreads has three variables of its own:

- `RIGHTTHREADS_CPUS` gives the count, as in step 2 above.
- `RIGHTTHREADS_MANAGED` is set next to the thread variables, and the command and its children inherit
  it. It records which variables rightthreads set and to what count, for example
  `2:OMP_NUM_THREADS,...;4:PYTHON_CPU_COUNT,cpus` after `--cpus 4 --workers 2`. The entry `cpus` is the
  number of CPUs that joblib divides (see "joblib" below). A later call reads `RIGHTTHREADS_MANAGED` to tell
  its own values from yours. Do not set it yourself.
- `RIGHTTHREADS_VERBOSE=1` makes `import rightthreads.auto` print the one-line summary to standard
  error.

The command that `rightthreads run` starts gets your environment, the thread variables,
`RIGHTTHREADS_MANAGED`, and one more folder in front of `PYTHONPATH`, which is there for joblib (see
"joblib" below). rightthreads is a Python program, and two more things come from Python. When no locale is
set, Python adds `LC_CTYPE`. And the command starts with the default handling of the signals SIGPIPE, SIGXFZ
and SIGXFSZ, also when your shell ignores them, as commands started by Python's `subprocess` do.

## Rules

- A variable you set yourself is kept, and so is the pool it controls. `--force` replaces it.
- If you set the variable after its library was imported, the library has not read it. `apply()` then
  gives your count to the running pool, when that is larger than your count.
- A loaded pool that your program sized itself is kept too, unless `force=True` is given. See below.
- With no limit, nothing is changed, unless you give a count (steps 1 to 3 above) or `--workers`, or an
  earlier rightthreads call left a count.
- A pool that is already running is only made smaller, unless `force=True`.
- A count that an earlier rightthreads call set is a ceiling for later calls. A worker started under
  `rightthreads run --workers 4` that calls `apply()` keeps its share, and a call that asks for less
  gets less. The ceiling is not divided a second time: `--workers 4` outside and `apply(workers=2)`
  inside give the smaller of the two sizes. `--force` ignores the earlier call.
- OpenBLAS, MKL, BLIS and numexpr follow `OMP_NUM_THREADS`, and their own four variables stay unset. So
  a count that you, a launcher or the program itself puts into `OMP_NUM_THREADS` reaches them, also
  under `rightthreads run`. A program that starts one process for each CPU often asks for one thread in
  each that way.
- With `--workers` above 1 the four are set too, unless you set `OMP_NUM_THREADS` yourself. joblib gives
  its workers a count of its own in every variable that is unset, and it does not know the number of
  workers you gave.
- The four are also set where following does not work: with `--skip OMP_NUM_THREADS`, also when you set
  that variable yourself, when your `OMP_NUM_THREADS` holds no count, and for numexpr when its maximum is
  lower than the count.
- Where the four are set, a count that the program puts into `OMP_NUM_THREADS` does not reach them. A
  later rightthreads call then removes them, so that they follow it.
- OpenBLAS also reads `OPENBLAS_DEFAULT_NUM_THREADS` and `GOTO_NUM_THREADS`, and BLIS reads `BLIS_NT`. If
  you set one of these, that library is left to follow it. An OpenBLAS built on OpenMP goes by
  `OMP_NUM_THREADS` alone.
- A value that holds no count, such as `abc` or `0`, is kept when you set it, but nothing follows it. A
  number in the digits of another script, such as `٤`, is no count either. With one of these in
  `OMP_NUM_THREADS`, OpenBLAS starts a thread for every CPU it sees, so the four variables are set, and a
  pool that is already loaded is resized. numexpr also gets its own variable when `OMP_NUM_THREADS` is a
  list such as `4,2`, because numexpr 2.14.2 cannot be imported with a list there.
- `--skip NAME` leaves one variable alone, and the loaded pool it controls, also with `--force`. One of
  the four libraries that is not loaded yet still follows `OMP_NUM_THREADS`, so skip both to leave it
  alone.
- numexpr is given at most 64 threads, or the number in `NUMEXPR_MAX_THREADS`. Asked for more,
  numexpr 2.14.2 prints an error and runs on one thread. This also happens when a program itself sets
  `NUMEXPR_MAX_THREADS` below the count, after rightthreads has set the variables. Such a program has to
  set `NUMEXPR_NUM_THREADS` too.

### Pools your program sized

A library cannot say whether its pool size came from your program, so `apply()` goes by the size. A
pool larger than the count is kept when its size is none of those the library may pick by itself:

- one thread for each CPU of the machine (online or configured), the scheduler affinity mask or the
  cgroup cpuset, or for the quota rounded up or down
- one thread for each physical core, as MKL starts by default, and PyTorch on x86-64
- on a Mac with Apple silicon, one thread for each fast core, as PyTorch starts by default
- the value of `PYTHON_CPU_COUNT`, and a count that an earlier rightthreads call gave
- a count that one of the library's variables held when the process started, when rightthreads was
  imported, or at an earlier `apply()` call. Linux shows the first of these, until a program renames
  itself with `setproctitle`. macOS does not show it.
- the count in a variable of the library that you asked to have skipped
- numexpr's cap of 16 threads (8 in older releases), and its maximum, which numexpr starts when only
  `NUMEXPR_MAX_THREADS` is set
- the `MAX_THREADS` that an OpenBLAS reports it was built with, and `OMP_THREAD_LIMIT` for PyArrow

So after `torch.set_num_threads(6)` on a machine with 8 CPUs, `apply()` keeps the 6, and its summary
line ends with "Kept N loaded pools that your program sized." `force=True` resizes them. A program
that picks one of the sizes above is not told apart from the library, and its pool is resized. The other
way round, a pool is kept when the program itself set its variable, imported the library and changed the
variable again, all before it imported rightthreads. Polars has no setter, so its pool is never taken to
be yours.

## Pools that are already loaded

When a library is already imported, `apply()` resizes the pools it has loaded. It only makes a pool
smaller, unless `force=True`, which gives every pool the exact count and so can make one larger. It
knows these pools:

- PyTorch's intra-op pool, and its inter-op pool, which no variable sizes
- numexpr, while no other thread runs, and Numba
- PyArrow's CPU pool. Its separate I/O pool is left alone.
- TensorFlow's two pools
- BLAS and OpenMP pools of any library, when threadpoolctl 3.5 or newer is installed. That is the first
  release that finds the OpenBLAS in NumPy 2 wheels.

Polars is reported but cannot be resized. Before it has started its threads, its size is not read either,
because asking for it starts them. Every other library keeps its size and has no row in the result. That
goes for ONNX Runtime sessions that already exist, too.

When NumPy is loaded but threadpoolctl does not list its BLAS, `apply()` reports a failed `numpy` row. On
a Mac that is the case for NumPy on Apple's Accelerate:

<!-- recorded: benchmarks/results/macos.txt -->
```text
$ python3 -c 'import numpy, rightthreads; r = rightthreads.apply(cpus=2); print(r.summary()); print(*(c.detail for c in r.changes if c.action == "failed"))'
rightthreads: 2 CPUs (the count you gave). Set 8 variables to 2. Could not resize numpy.
threadpoolctl 3.8.0 does not list NumPy's BLAS (accelerate), so it keeps its size
```

rightthreads has no variable for Accelerate either, so it does not size that NumPy.

NumPy from a Linux distribution or from conda may run on another BLAS than the wheels do.
`benchmarks/busy_threads.py` counts the threads that are at work in a matrix product before and after
`apply()`. This is Fedora's NumPy:

<!-- recorded: benchmarks/results/numpy-blas.txt -->
```text
$ docker run --rm --cpus=2 rightthreads-blas:fedora python3 busy_threads.py
NumPy 2.3.5. Threads at work in a matrix product: 8 before apply(), 2 after
  openblas 0.3.29 (libopenblaso-r0.3.29.so)  8 -> 2  set: for the calling thread only
  openmp (libgomp.so.1.0.0)                  8 -> 2  set: for the calling thread only
```

`numpy-blas.txt` has the other runs:

| NumPy | Its BLAS | Before | After `apply()` |
|---|---|---|---|
| Fedora 43 | FlexiBLAS with OpenBLAS on OpenMP | 8 | 2 |
| Debian 13 with `libopenblas0-openmp` | OpenBLAS on OpenMP | 8 | 2 |
| conda-forge, with PyTorch | OpenBLAS on OpenMP | 8 | 2 |
| Debian 13 with `libblis4-openmp` | BLIS | 1 | 1 |
| Debian 13 | the reference BLAS, which has no threads | 1 | 1 |

An OpenBLAS built on OpenMP does not go by `OPENBLAS_NUM_THREADS`. FlexiBLAS hands each call on to
another library, so only that one has a row in the result. BLIS runs one thread unless a variable asks
for more, so NumPy on BLIS goes from 1 thread to 2 under `rightthreads run` with 2 CPUs. A loaded BLIS
is not resized there, because threadpoolctl does not list it under the name Debian gives it. The report
then says "threadpoolctl cannot read blas".

In a Linux container, `benchmarks/apply_after_import.py` imports Numba, numexpr, NumPy, PyArrow, SciPy
and PyTorch first and calls `apply()` last. This is the end of what it prints:

<!-- recorded: benchmarks/results/apply-after-import.txt -->
```text
Thread pools already loaded
  torch intra-op                                            8 -> 2  set
  torch inter-op                                            8 -> 2  set
  numexpr                                                   8 -> 2  set
  numba                                                     8 -> 2  set
  pyarrow                                                   8 -> 2  set
  openblas 0.3.31.dev (libscipy_openblas-b7e2810b.so)       8 -> 2  set
  openblas 0.3.34 (torch/lib/libopenblas.so.0)              8 -> 2  set: for the calling thread only
  openblas 0.3.34.237.2 (libscipy_openblas64_-1b7162d6.so)  8 -> 2  set
  openmp (torch/lib/libgomp.so.1)                           8 -> 2  set: for the calling thread only
```

So the full recipe for PyTorch is one call before the imports and one after.

A call after the imports reaches less than a call before them:

- The rows marked "for the calling thread only" are pools that run on OpenMP. Their setters change the
  count for the thread that calls them. A thread the program starts later can still get the old size. So
  it is with Numba once its threads have started, as they have in `benchmarks/new_thread.py`:

<!-- recorded: benchmarks/results/apply-new-thread.txt -->
```text
$ docker run --rm --cpus=2 rightthreads-bench python new_thread.py
pool                              before  this thread  a new thread
libgomp.so.1                           8            2             8
libopenblas.so.0                       8            2             8
libscipy_openblas-b7e2810b.so          8            2             2
libscipy_openblas64_-1b7162d6.so       8            2             2
torch intra-op                         8            2             2
numba                                  8            2             8
```

- Numba starts its threads when it compiles its first parallel function, or when it is asked for its
  thread count. Before that, `apply()` gives it the count for the whole process, as `NUMBA_NUM_THREADS`
  does before the import. After that, Numba 0.68.1 raises an error at its next compile if
  `NUMBA_NUM_THREADS` has changed. So `apply()` leaves the variable alone, and child processes do not get
  a count through it.
- A count for the whole process is also the most threads Numba accepts. With 2 CPUs,
  `numba.set_num_threads(4)` raises an error. `--skip NUMBA_NUM_THREADS`, or
  `apply(skip="NUMBA_NUM_THREADS")`, leaves Numba alone.
- `apply()` does not start Numba's threads. If they run in a program that then forks worker processes,
  Numba on GNU OpenMP stops each worker at its first parallel call. So `apply()` sets the count through
  private names in Numba. That was run with Numba 0.56.4, 0.60.0, 0.62.1, 0.65.0 and 0.68.1. In a release
  without those names `apply()` reports a failed `numba` row, and has to come before the import.
- numexpr 2.14.2 can hang or crash when it is resized while another thread computes an expression. pandas
  computes large frames with numexpr when it is installed. No call tells whether an expression is being
  computed. So `apply()` resizes numexpr only when the program has no other Python thread, also with
  `force=True`, and otherwise reports a failed `numexpr` row. IPython and notebooks run threads of their
  own, so there the call has to come before the import of numexpr or pandas.
- PyTorch's intra-op count reaches the calling thread and every thread that has not used PyTorch yet. A
  thread that has used it keeps its count.
- PyTorch accepts a single call that sizes its inter-op pool. `apply()` uses it, so a
  `torch.set_num_interop_threads` of your own has to come before `apply()`.
- Polars 2.2.0 reads its variable when it is imported. Older releases, such as 1.39.3, read it at their
  first query. A process that is forked after Polars has started its threads hangs at its first query, so
  `apply()` does not start them.
- TensorFlow fixes its pools when it runs its first operation. After that `apply()` reports them as
  failed, unless TensorFlow started with counts that an earlier rightthreads call gave it.
- scikit-learn uses at most the CPUs the quota allows, until it finds `OMP_NUM_THREADS` in `os.environ`.
  Then it uses the count its OpenMP runtime has. A runtime that was loaded before the call has one thread
  for each CPU of the machine, except in the calling thread. So when scikit-learn is loaded, or is
  installed beside an OpenMP runtime that is loaded, `apply()` does not put `OMP_NUM_THREADS` into
  `os.environ`. Child processes and libraries that are loaded later still get it, through `os.putenv`. A
  child process that is started with a copy of `os.environ` does not, so NumPy and PyTorch start there
  with their own default, as they would without rightthreads. Call `apply()` before the imports to limit
  such a child too. numexpr looks for the variable in `os.environ`, so `apply()` sets `NUMEXPR_NUM_THREADS`
  for it. joblib's workers get their share in any case.

## Python's own count

CPython 3.13 and newer read `PYTHON_CPU_COUNT` once, when the interpreter starts, and then return it
from `os.cpu_count()` and `os.process_cpu_count()`. `rightthreads run` sets it before the command
starts, so the command sees the count. `apply()` and `import rightthreads.auto` set it inside a running
interpreter, so only the processes it starts afterwards see it. The running process keeps the count it
started with. Python 3.12 and older ignore the variable.

## Several worker processes

Child processes inherit the variables. A program that starts N worker processes then runs N pools of
full size. `--workers N`, or `apply(workers=N)`, gives each pool the CPUs divided by N, with at least
one thread, and leaves `PYTHON_CPU_COUNT` at the CPU count.

`torchrun` needs it. On its own it gives each process `OMP_NUM_THREADS=1`, but only when that is unset. With
2 processes under `--cpus=2` each had 1 thread without rightthreads, 2 under a plain `rightthreads run` and
1 with `--workers 2` (`torchrun-plain.txt`, `torchrun-rightthreads.txt` and `torchrun-workers.txt`).

### joblib

joblib needs no `--workers`, and neither does scikit-learn, which uses joblib for `n_jobs`. joblib divides
the CPUs among its worker processes itself:

<!-- recorded: benchmarks/results/joblib-plain.txt -->
```text
$ docker run --rm --cpus=2 rightthreads-bench python joblib_workers.py
worker 1: OMP_NUM_THREADS=1, BLAS threads 1
worker 2: OMP_NUM_THREADS=1, BLAS threads 1
```

It does so only through variables that are unset. One that is set goes to every worker as it is. In version
0.1.0 each worker therefore got the full count of rightthreads. Since 0.1.1 rightthreads has joblib divide
its counts too:

<!-- recorded: benchmarks/results/joblib-rightthreads.txt -->
```text
$ docker run --rm --cpus=2 rightthreads-bench rightthreads run -- python joblib_workers.py
rightthreads: 2 CPUs (cgroup v2 quota of 2 CPUs on a machine with 8). Set 8 variables to 2.
worker 1: OMP_NUM_THREADS=1, BLAS threads 1
worker 2: OMP_NUM_THREADS=1, BLAS threads 1
```

Each worker gets the CPUs divided by the number of workers, and at least one thread. That goes for every
variable that holds a count of rightthreads, also for those joblib does not know, such as
`POLARS_MAX_THREADS`. joblib counts the CPUs itself, and a count you gave with `--cpus` is used when it is
the smaller one. The program's own process keeps the full count. A variable you set yourself still goes to
every worker as it is, and a number you give joblib as `inner_max_num_threads` is used.

For this, rightthreads wraps the method in which joblib prepares the variables of its workers,
`_prepare_worker_env`. The method is not public, but nine releases from 0.14.1 to 1.6.0 all have it:

<!-- recorded: benchmarks/results/joblib-releases.txt -->
```text
$ benchmarks/joblib_releases.sh
OMP_NUM_THREADS, MKL_NUM_THREADS and POLARS_MAX_THREADS in each of 2 workers
joblib   Python    without rightthreads   with it
0.14.1   3.6.15    4 4 -                  1 1 1
0.17.0   3.8.20    4 4 -                  1 1 1
1.0.1    3.8.20    4 4 -                  1 1 1
1.1.1    3.9.25    4 4 -                  1 1 1
1.2.0    3.10.22   1 1 -                  1 1 1
1.3.2    3.10.22   1 1 -                  1 1 1
1.4.2    3.11.18   1 1 -                  1 1 1
1.5.3    3.13.18   1 1 -                  1 1 1
1.6.0    3.15.3    1 1 -                  1 1 1
```

A "-" is a variable that is not set. The releases before 1.2.0 do not see the quota, so on their own they
divide the 8 CPUs of the machine.

- `rightthreads run` and `rightthreads env` put a folder of the installed package in front of `PYTHONPATH`.
  Python runs the file `sitecustomize.py` in it at its start, in the command and in every Python program
  below it, also one with another version of Python or another environment. The file waits until the program
  imports joblib and then wraps the method. It also takes its folder off `sys.path` again, and runs the
  `sitecustomize.py` that Python would have found without it.
- `apply()` wraps the method in the running program, at once or when joblib is imported. It sets
  `PYTHONPATH` for child processes.

The folder does not reach a Python that is started with `-I`, `-E` or `-S`, nor a program that is given
another `PYTHONPATH`. There each worker gets the full count in the variables that rightthreads set, so use
`--workers`. With `n_jobs=-1` joblib starts one worker for each CPU, and the command for that is
`rightthreads run --workers "$(rightthreads count)" -- COMMAND`. `rightthreads report` starts two workers and
shows what they get. It marks a count "above joblib's own share".

Some tools start a program through a `sitecustomize.py` of their own. Put such a tool in front of
`rightthreads run`, for example `opentelemetry-instrument rightthreads run -- COMMAND`. In the other order
the tool's file comes first and has to run the one of rightthreads. OpenTelemetry's does not do that. New
Relic's does, but on Python 3.15 it stops there with an error, and New Relic does not start:

<!-- recorded: benchmarks/results/joblib-beside-tools.txt -->
```text
$ benchmarks/joblib_beside_tools.sh
OMP_NUM_THREADS, MKL_NUM_THREADS and POLARS_MAX_THREADS in each of 2 workers
Python 3.13.18                       alone   below rightthreads run  around rightthreads run
no other tool                        1 1 -   1 1 1
ddtrace-run 4.18.0                   1 1 -   1 1 1                   1 1 1
newrelic-admin run-program 14.5.0    1 1 -   1 1 1                   1 1 1
opentelemetry-instrument 0.67b2      1 1 -   2 1 2                   1 1 1
Python 3.15.3                        alone   below rightthreads run  around rightthreads run
no other tool                        1 1 -   1 1 1
ddtrace-run 4.18.0                   1 1 -   1 1 1                   1 1 1
newrelic-admin run-program 14.5.0    1 1 -   2 1 2 error             1 1 1
opentelemetry-instrument 0.67b2      1 1 -   2 1 2                   1 1 1
```

`--skip PYTHONPATH`, or `apply(skip="PYTHONPATH")`, leaves `PYTHONPATH` and joblib as they are. A program
needs that when it imports a `sitecustomize.py` of its own by that name, from a folder that Python does not
search at its start. Otherwise it gets the file of rightthreads. `--workers` leaves `PYTHONPATH` and joblib
as they are too, because every count is then for one worker already. It gives the program's own process the
lower count as well:

<!-- recorded: benchmarks/results/joblib-workers.txt -->
```text
$ docker run --rm --cpus=2 rightthreads-bench rightthreads run --workers 2 -- python joblib_workers.py
rightthreads: 2 CPUs (cgroup v2 quota of 2 CPUs on a machine with 8), shared by 2 workers. Set 11 variables to 1 and PYTHON_CPU_COUNT to 2.
worker 1: OMP_NUM_THREADS=1, BLAS threads 1
worker 2: OMP_NUM_THREADS=1, BLAS threads 1
```

## Kubernetes

rightthreads finds the CPU limit of the container it runs in. A limit of `1500m` gives 2 and one of `500m`
gives 1. A limit for the whole pod counts too, but containers that share one each find all of it. The
limit is read once, when rightthreads starts, so a program that is already running does not follow a later
resize of its container.

A CPU request is no limit. Without a limit the container may use every idle CPU of its node, so
rightthreads finds all of them. To size the pools for the request, hand it over:

<!-- from: benchmarks/kubernetes_pod.yaml -->
```yaml
      resources:
        requests:
          cpu: "2"
      env:
        - name: RIGHTTHREADS_CPUS
          valueFrom:
            resourceFieldRef:
              resource: requests.cpu
```

With these lines in a pod that runs `rightthreads run -- python …`, its log is:

<!-- recorded: benchmarks/results/detection-kubernetes.txt -->
```text
$ kubectl logs rightthreads-example
rightthreads: 2 CPUs (RIGHTTHREADS_CPUS is set). Set 8 variables to 2.
2 threads
```

Kubernetes rounds a fraction up here, so a request of `1500m` also gives 2.

## What each library does on its own

Thread counts in a fresh process inside `docker run --cpus=2` on an 8-CPU host, linux/arm64. Each
number is from one of the three recorded reports, `report.txt`, `report-tensorflow.txt` and
`report-python313.txt` in `benchmarks/results/`. A library that can say its count was asked. XGBoost,
LightGBM, TensorFlow and ONNX Runtime cannot, so they were given a small job and their new threads were
counted.

`rightthreads report` hides NVIDIA GPUs from each reading, because their driver starts threads of its own.
It takes each reading in a new empty folder and passes on only the absolute entries
of `PYTHONPATH`. So the readings import no `json.py` or `numpy.py` from the folder you are in, unless
`PYTHONPATH` names that folder by its full path. A library found only through `.`, an empty entry or a
relative one is left out of the report. The `rightthreads` command itself follows Python's own rule:
with such an entry, or as `python -m rightthreads`, it imports the standard library's modules from the
current folder if they are there.

| Library | Pool | Threads by default | Under `rightthreads run` |
|---|---|---|---|
| NumPy 2.5.5 | OpenBLAS 0.3.34 | 8 | 2 |
| SciPy 1.18.1 | OpenBLAS 0.3.31.dev | 8 | 2 |
| PyTorch 2.15.0+cpu | intra-op | 8 | 2 |
| PyTorch 2.15.0+cpu | inter-op | 8 | 8, and 2 after `apply()` |
| numexpr 2.14.2 | threads | 8 | 2 |
| Numba 0.68.1 | threads | 8 | 2 |
| PyArrow 26.0.1 | CPU pool | 8 | 2 |
| LightGBM 4.7.0 | training threads | 8 | 2 |
| ONNX Runtime 1.32.0 | default session | 8 | 2 |
| TensorFlow 2.22.0 | intra-op and inter-op | 8 | 2 |
| CPython 3.12.16 | `os.cpu_count()` | 8 | 8 |
| CPython 3.13.18 | `os.cpu_count()` and `os.process_cpu_count()` | 8 | 2 |
| Polars 2.2.0 | thread pool | 2 | 2 |
| joblib 1.6.0 | workers for `n_jobs=-1` | 2 | 2 |
| scikit-learn 1.9.1 | OpenMP threads | 2 | 2 |
| XGBoost 3.4.1 | training threads | 2 | 2 |

Polars, joblib, scikit-learn and XGBoost follow the quota on their own, and rightthreads gives them the
same count. The other libraries start one thread for each CPU of the host, and CPython reports all of them.
ONNX Runtime reads its two variables from version 1.29 on, though its threading documentation does not name
them. `ort_session_options()` does not depend on them. On the first machine below, version 1.28.0 started 48
threads under `rightthreads run`, and 17 with those options.

Two rented x86-64 containers had limits of other kinds:

- A quota of 16.15 CPUs on a machine with 48 (`x86-64-quota.txt`). Most of these libraries started 48
  threads there, PyTorch and MKL 24, one for each core, and numexpr 16. Under `rightthreads run` each had
  17. The four that follow a quota had 17 or, in the case of Polars, 16.
- A cpuset of 2 CPUs on a machine with 256 (`x86-64-cpuset.txt`). Most libraries follow a cpuset, but ONNX
  Runtime started 128 threads and numexpr 16. Under `rightthreads run` both had 2.

OpenBLAS merged its own cgroup v2 quota support on 2026-11-06
([pull request 6229](https://github.com/OpenMathLib/OpenBLAS/pull/6229)), after its latest release,
0.3.34. rightthreads keeps no table of which version does what. `rightthreads report` measures the
libraries you have.

## The timed runs

### Whole programs

`benchmarks/programs/` has three small programs that work on made-up data:

- `grid_search.py` searches for the best settings of a scikit-learn classifier. joblib starts one worker
  process for each CPU it may use.
- `feature_pipeline.py` turns a table of purchases into features of each customer with pandas, and groups
  the customers with NumPy.
- `train_cnn.py` trains a small PyTorch network on the CPU, with a DataLoader that has two workers.

`benchmarks/run_programs.sh` timed each program from start to exit, in the order plain, rightthreads,
rightthreads, plain. It did so four times over, and two times for the grid search with 16 CPUs. The grid
search also ran with `--workers`, set to the number of CPUs in the limit. The containers had `--cpus=2` and
`--cpus=16`, each in a rented virtual machine of its own with 64 CPUs (Intel Xeon E5-2673 v4):

<!-- recorded: benchmarks/results/programs.txt -->
```text
Mean seconds for the whole program, and in brackets plain / this:
  limit    program                                runs of each  plain  rightthreads             with --workers
  2 CPUs   grid_search.py --rows 25000            8             64.7   87.0 (0.74)              64.5 (1.00)
  2 CPUs   feature_pipeline.py --customers 50000  8             134.5  22.8 (5.90)
  2 CPUs   train_cnn.py --images 640 --epochs 1   8             242.5  12.0 (20.24)
  16 CPUs  grid_search.py --rows 120000           4             30.8   over 300.3 (under 0.10)  34.1 (0.90)
  16 CPUs  feature_pipeline.py                    8             75.8   40.0 (1.90)
  16 CPUs  train_cnn.py --images 5120             8             104.7  19.0 (5.52)
```

The work differs between the two limits, so compare times only within a line. The runs were made with
version 0.1.0.

The training and the pipeline gained, most under the small limit. On such a machine PyTorch and NumPy start
64 threads each, which use up a small quota early in each period. With 2 CPUs the kernel paused the plain
training in 98% of the periods, and the plain pipeline in 93%.

The grid search had nothing to gain. joblib takes the quota into account itself and gives each worker its
share of the CPUs, here one thread. Version 0.1.0 gave each worker the full count under a plain
`rightthreads run`. With 2 CPUs the search then took 34% longer. With 16 CPUs there were 16 workers with 16
threads each, and no run had ended after 300 s, when it was stopped. The table can only say "over" and
"under" for these. With `--workers` the search took as long as without rightthreads under 2 CPUs, and 11%
longer under 16. The main process then has one thread too, and it does the last fit alone.

Since version 0.1.1 each worker gets one thread there under a plain `rightthreads run` too, and the main
process keeps the full count (see "joblib" above). The search has not been timed again on these machines.

`programs-2-cpus.txt` and `programs-16-cpus.txt` have the fastest and the slowest run, the ratio in each
block, the pauses, and what the programs printed, which was the same in every run that ended.

### Single operations

`benchmarks/bench.py` times a NumPy matrix product and a PyTorch convolution. `benchmarks/run_abba.sh`
runs it plain and under `rightthreads run`, in the order plain, rightthreads, rightthreads, plain, four
times over.

These runs were in a rented x86-64 container with a quota of 16.15 CPUs on a machine with 48:

<!-- recorded: benchmarks/results/abba-x86-64-quota.txt -->
```text
NumPy 2.5.5: 2000x2000 float64 matrix product
20 timed calls per run, 8 runs per condition. Times are seconds per call.
  condition     threads  mean    lowest run  highest run  median call  slowest call  periods paused
  plain         48       0.1662  0.1462      0.1791       0.1819       0.2989        268 of 268
  rightthreads  17       0.0317  0.0255      0.0396       0.0303       0.0484        51 of 51
  plain / rightthreads, mean seconds per call: 5.25
  the same ratio inside each block of four runs: 4.88, 5.71, 4.99, 5.45
  lowest and highest block: 4.88 and 5.71
  mean of each run, in the order they ran:
    plain         0.1710  0.1462  0.1743  0.1791  0.1644  0.1704  0.1641  0.1599
    rightthreads  0.0396  0.0255  0.0298  0.0320  0.0361  0.0309  0.0291  0.0304

PyTorch 2.15.0+cpu: 3x3 convolution, 64 channels, batch 16 of 56x56
200 timed calls per run, 8 runs per condition. Times are seconds per call.
  condition     threads  mean    lowest run  highest run  median call  slowest call  periods paused
  plain         24       0.0051  0.0049      0.0055       0.0034       0.0425        79 of 83
  rightthreads  17       0.0032  0.0028      0.0039       0.0029       0.0120        47 of 55
  plain / rightthreads, mean seconds per call: 1.57
  the same ratio inside each block of four runs: 1.52, 1.63, 1.51, 1.64
  lowest and highest block: 1.51 and 1.64
  mean of each run, in the order they ran:
    plain         0.0050  0.0052  0.0055  0.0051  0.0050  0.0051  0.0051  0.0049
    rightthreads  0.0039  0.0028  0.0031  0.0034  0.0037  0.0030  0.0031  0.0030
```

NumPy was 5.2 times as fast under rightthreads and PyTorch 1.6 times, with a similar ratio in every block.
Other containers shared the machine.

Fewer threads can also cost time. The kernel pauses a container only when it has used up the quota of a
100 ms period. Work that comes in short bursts may never get there, and then more threads finish it
sooner. In a second set on the same machine, each call came after a pause of 0.25 s, and the convolution
had 64 images in place of 16 (`abba-x86-64-quota-pauses.txt`). The kernel never paused it. PyTorch took
0.034 s with its own 24 threads and 0.040 s with 17, a ratio of 0.86, and it was slower under rightthreads
in every block. NumPy was still 2.8 times as fast.

These are small workloads on one machine. They show what the default thread count can cost and what fewer
threads can cost. Another program may gain less, or lose, so time your own both ways.

An older set showed no clear gain. It ran in containers limited with `--cpus=2` in an 8-CPU virtual
machine, on a laptop whose load average had a median of 130 on 8 cores while the runs went on
(`host-conditions.txt`). NumPy was 1.25 times as fast under rightthreads overall, but the ratio fell from
2.07 in the first block to 0.97 in the last. PyTorch was slower under rightthreads in every block, with a
ratio of 0.66 overall (`abba.txt`). A second set, with the container also pinned to 4 CPUs so that the
plain runs start 4 threads, gave 0.92 for NumPy and 0.68 for PyTorch, with blocks between 0.49 and 2.05
(`abba-of-4.txt`). With that much else running, those timings cannot show what the quota alone costs.

## What is verified and what is not

Verified:

- Detection has over 200 tests, most of them on fake cgroup trees. They cover cgroup v2, v1 and the hybrid
  layout, nested groups, `max`, fractional quotas, cpusets, the affinity mask, `PYTHON_CPU_COUNT`,
  cgroup namespaces, unusual mount tables, and files that cannot be read.
- Detection under real limits, on Debian 13 with kernel 6.12 and Docker 26.1.5, once with cgroup v2 and
  once with systemd's hybrid cgroup v1 layout: Docker's `--cpus`, `--cpu-quota` and `--cpuset-cpus`,
  host and private cgroup namespaces, the host's cgroup tree mounted beside the container's own and over
  it, systemd's `CPUQuota` and `AllowedCPUs`, `taskset`, and a parent slice with a tighter quota. Every
  case gave the expected count (`detection-cgroup-v2.txt` and `detection-cgroup-v1.txt`). The v1 run
  skipped the cpuset cases, because that kernel has no v1 cpuset controller, and a child quota above its
  parent's, which v1 refuses.
- Detection in the pods of a small Kubernetes cluster, one arm64 machine with k3s, containerd and cgroup
  v2, with Kubernetes 1.37.4, 1.35.12 and 1.32.11: limits of 2 CPUs, `1500m` and `500m`, a limit above the
  CPUs of the node, no limit, a request alone, a privileged container, two containers with limits of their
  own, `kubectl exec`, and exclusive CPUs from the kubelet's static CPU manager policy. With 1.37.4 and
  1.35.12 also a limit for the whole pod and a container that was resized while it ran, which 1.32.11 did
  not accept. Every case gave the expected count (`detection-kubernetes.txt`,
  `detection-kubernetes-1.35.txt` and `detection-kubernetes-1.32.txt`).
- Detection in two rented x86-64 containers, one limited by a quota on cgroup v2 and one by a cpuset on
  cgroup v1 (`x86-64-quota.txt` and `x86-64-cpuset.txt`).
- The share of joblib's workers, with nine joblib releases on Python 3.6 to 3.15 (`joblib-releases.txt`),
  and with three tools that start the program through a `sitecustomize.py`, which were told to send nothing
  (`joblib-beside-tools.txt`). The tests check it with joblib 1.6.0. With a stand-in for joblib they check
  the details: variables you set, a number given to joblib, workers inside workers, the `sitecustomize.py`
  files and import hooks of other tools, and a joblib that works in another way.
- The test suite passes in Linux containers on Python 3.10 to 3.15 on arm64, and there also in two images
  with the real libraries (`linux-tests.txt`). It passes on macOS with Python 3.12.
- The suite of version 0.1.0 passes on x86-64 with the same Python versions (`x86-64-quota.txt`), also with
  older libraries, such as NumPy 1.26.4, PyTorch 2.1.2 and ONNX Runtime 1.28.0
  (`benchmarks/requirements-older.txt`), and with the CUDA builds of PyTorch, ONNX Runtime and XGBoost, on a
  machine with two GPUs.
- `apply()` on NumPy with a BLAS from Fedora, Debian and conda-forge (`numpy-blas.txt`), and with Intel MKL
  (`x86-64-quota.txt`). In each run the threads at work afterwards were as many as its rows say.
- On macOS it finds no limit and changes nothing unless asked (`macos.txt`).

Not verified:

- Version 0.1.1 on x86-64, and the time that joblib programs take with it.
- Kubernetes as a cloud provider runs it, on cgroup v1, or with another container runtime than containerd.
- Podman, gVisor, LXD with lxcfs, and Windows.
- TensorFlow with its CUDA libraries, and AMD GPUs. `report` does not hide those.
- OpenBLAS newer than 0.3.34, which has quota support of its own.
- Timings on other machines than those named above, and of programs that also use a GPU.

Detection reads `/proc/self/mountinfo` and the cgroup files without a time limit, so a kernel that is
slow to answer delays the command by as much.

## How the recorded files were made

Eight scripts in `benchmarks/` wrote the files in `benchmarks/results/`. `record.sh` records the
container runs, `record_timed.sh` the timed runs of single operations, `run_programs.sh` those of whole
programs, `detection_matrix.sh` checks detection under real kernel limits, `test_images.sh` runs the tests
in containers, `kubernetes_matrix.sh` checks detection in the pods of a cluster, `record_here.sh` records a
Linux machine without Docker, and `record_macos.sh` records the macOS file. The first five need Linux with
Docker, `detection_matrix.sh` also needs systemd and sudo, and `kubernetes_matrix.sh` needs `kubectl` and a
cluster. `summarize_programs.py` made `programs.txt` from the files of the two limits.

The files of `record.sh`, `test_images.sh` and `record_macos.sh` are from version 0.1.1. The files on
detection and Kubernetes and those from rented machines were recorded with version 0.1.0. What has changed
since then is listed in the README. In the module that finds the CPU count it is one line, the one that
reads `PYTHON_CPU_COUNT`.

The timings of whole programs come from two virtual machines rented at Vast.ai, and the other x86-64 files
from containers rented at RunPod. The other Linux files come from a QEMU virtual machine with Debian 13 on
an Apple M2. `environment.txt` lists the packages and a hash of the source that produced the container runs,
which `benchmarks/source_hash.py` computes.

The timed runs on the laptop are older than the rest. They were made on 2026-12-09, before several rounds
of fixes, and have not been repeated. `abba-environment.txt` has their packages and source hash, and
`host-conditions.txt` describes the machine. Its load was sampled outside these scripts.

## Related tools

Checked on 2026-12-23.

- [threadpoolctl](https://github.com/joblib/threadpoolctl) 3.8.0 limits BLAS and OpenMP pools at
  runtime with a number you give it. rightthreads uses it for that when it is installed.
- `joblib.cpu_count()`, from [loky](https://github.com/joblib/loky), returns a count that follows the
  quota. It was 2 in the runs above. With threadpoolctl,
  `threadpool_limits(limits=joblib.cpu_count())` covers BLAS and OpenMP in one line, if that is all
  you need.
- [numthreads](https://github.com/basnijholt/numthreads) 0.7.0 sets thread variables, and the OpenMP
  count, to a number you pass.
- [proclimits](https://github.com/apify/proclimits) 0.2.0 reports the limits that apply to a process.
- [pyautomaxprocs](https://pypi.org/project/pyautomaxprocs/) 1.0.0, from 2020, returns the count from
  the quota.
