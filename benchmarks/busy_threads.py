"""Call rightthreads.apply() after NumPy is loaded, and count the threads its matrix product runs on.

Linux only. The count is the most threads that were running, or waiting for
a CPU, at one moment. PyTorch is imported too where it is installed.
"""

import importlib
import importlib.util
import os
import threading
import time

import numpy

import rightthreads

torch = importlib.import_module("torch") if importlib.util.find_spec("torch") else None
MATRIX = numpy.random.default_rng(0).normal(size=(1000, 1000))


def running(leave_out: int) -> int:
    count = 0
    for task in os.listdir("/proc/self/task"):
        try:
            with open(f"/proc/self/task/{task}/stat", encoding="ascii", errors="replace") as handle:
                state = handle.read().rpartition(")")[2].split()[0]
        except OSError:  # The thread has just ended.
            continue
        count += state == "R" and int(task) != leave_out
    return count


def at_work() -> int:
    seen, stop = [0], threading.Event()

    def watch() -> None:
        while not stop.is_set():
            seen.append(running(leave_out=threading.get_native_id()))
            time.sleep(0.002)

    MATRIX @ MATRIX  # Here the library starts the threads it needs, and ends others.
    time.sleep(1)  # The threads of LLVM's and Intel's OpenMP stay busy for 0.2 s after their last work.
    watcher = threading.Thread(target=watch)
    watcher.start()
    for _ in range(8):
        MATRIX @ MATRIX
    stop.set()
    watcher.join()
    return max(seen)


before = at_work()
result = rightthreads.apply()
after = at_work()
versions = f"NumPy {numpy.__version__}" + (f", PyTorch {torch.__version__}" if torch else "")
print(f"{versions}. Threads at work in a matrix product: {before} before apply(), {after} after")
print(*str(result).split("Thread pools already loaded\n")[1:])
