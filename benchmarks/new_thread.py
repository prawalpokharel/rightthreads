"""Import the libraries, call rightthreads.apply(), then read each pool from this thread and a new one."""

import os
import threading

import numba
import numpy  # noqa: F401
import scipy.linalg  # noqa: F401
import torch
from threadpoolctl import threadpool_info

import rightthreads


def sizes() -> dict[str, int]:
    rows = [(os.path.basename(info["filepath"]), info["num_threads"]) for info in threadpool_info()]
    found = dict(sorted(rows))
    found["torch intra-op"] = torch.get_num_threads()
    found["numba"] = numba.get_num_threads()
    return found


before = sizes()
rightthreads.apply()
here = sizes()
elsewhere: dict[str, int] = {}
thread = threading.Thread(target=lambda: elsewhere.update(sizes()))
thread.start()
thread.join()

width = max(len(name) for name in before) + 2
print(f"{'pool':<{width}}{'before':>6}{'this thread':>13}{'a new thread':>14}")
for name in before:
    print(f"{name:<{width}}{before[name]:>6}{here[name]:>13}{elsewhere[name]:>14}")
