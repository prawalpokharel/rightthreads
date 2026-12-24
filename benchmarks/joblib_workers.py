"""Show how many BLAS threads each joblib worker process starts."""

import os
import time

from joblib import Parallel, delayed


def worker() -> tuple[str, int]:
    import numpy  # noqa: F401
    from threadpoolctl import threadpool_info

    time.sleep(0.5)  # long enough that every worker process gets a task
    threads = max(info["num_threads"] for info in threadpool_info() if info["user_api"] == "blas")
    return f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}, BLAS threads {threads}", os.getpid()


if __name__ == "__main__":
    results = Parallel(n_jobs=-1)(delayed(worker)() for _ in range(8))
    for number, pid in enumerate(sorted({pid for _, pid in results}), start=1):
        print(f"worker {number}:", next(text for text, owner in results if owner == pid))
