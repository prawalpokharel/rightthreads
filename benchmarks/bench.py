"""Time a NumPy matrix product and a PyTorch convolution.

Prints one JSON line with every timing, the thread counts the libraries
used, and how often the kernel paused this container while the work ran.

    python bench.py --label plain
    rightthreads run -- python bench.py --label rightthreads
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "PYTHON_CPU_COUNT")


def read(path: str) -> str | None:
    try:
        with open(path) as handle:
            return handle.read().strip()
    except OSError:
        return None


def cpu_stat() -> dict[str, int]:
    """This container's cgroup v2 CPU counters, or nothing when they cannot be read."""
    text = read("/sys/fs/cgroup/cpu.stat") or ""
    try:
        return {key: int(value) for key, value in (line.split() for line in text.splitlines())}
    except ValueError:
        return {}


def timed(work: Callable[[], object], repeats: int, warmup: int, pause: float) -> dict[str, object]:
    for _ in range(warmup):
        work()
    before = cpu_stat()
    seconds = []
    for _ in range(repeats):
        time.sleep(pause)
        start = time.perf_counter()
        work()
        seconds.append(time.perf_counter() - start)
    after = cpu_stat()
    result: dict[str, object] = {
        "repeats": repeats,
        "warmup": warmup,
        "pause_seconds": pause,
        "seconds": [round(value, 5) for value in seconds],
        "mean_seconds": round(statistics.mean(seconds), 5),
        "median_seconds": round(statistics.median(seconds), 5),
        "max_seconds": round(max(seconds), 5),
        "total_seconds": round(sum(seconds), 4),
    }
    # A cgroup without the CPU controller has the usage counter alone.
    for name, counter in (("periods", "nr_periods"), ("throttled_periods", "nr_throttled")):
        if counter in before and counter in after:
            result[name] = after[counter] - before[counter]
    for name, counter in (("throttled_seconds", "throttled_usec"), ("cpu_seconds", "usage_usec")):
        if counter in before and counter in after:
            result[name] = round((after[counter] - before[counter]) / 1e6, 4)
    return result


def numpy_matmul(size: int, repeats: int, warmup: int, pause: float) -> dict[str, object]:
    import numpy as np
    from threadpoolctl import threadpool_info

    rng = np.random.default_rng(0)
    a = rng.standard_normal((size, size))
    b = rng.standard_normal((size, size))
    pools = [
        (info["internal_api"], info["num_threads"])
        for info in threadpool_info()
        if info["user_api"] == "blas"
    ]
    result = timed(lambda: a @ b, repeats, warmup, pause)
    result.update(version=np.__version__, work=f"{size}x{size} float64 matrix product", blas_pools=pools)
    result["threads"] = max((threads for _, threads in pools), default=None)
    return result


def torch_conv(batch: int, repeats: int, warmup: int, pause: float) -> dict[str, object]:
    import torch

    torch.manual_seed(0)
    layer = torch.nn.Conv2d(64, 64, kernel_size=3, padding=1)
    images = torch.randn(batch, 64, 56, 56)
    threads = torch.get_num_threads()

    def work() -> None:
        with torch.no_grad():
            layer(images)

    result = timed(work, repeats, warmup, pause)
    result.update(version=torch.__version__, work=f"3x3 convolution, 64 channels, batch {batch} of 56x56")
    result.update(threads=threads, interop_threads=torch.get_num_interop_threads())
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--label", default="", help="name of the condition, copied into the output")
    parser.add_argument("--size", type=int, default=2000, help="rows and columns of the matrices")
    parser.add_argument("--batch", type=int, default=16, help="images per convolution call")
    parser.add_argument("--matmul-repeats", type=int, default=20)
    parser.add_argument("--conv-repeats", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=2, help="calls made before timing starts")
    parser.add_argument("--pause", type=float, default=0.0, help="seconds to wait before each timed call")
    args = parser.parse_args()

    started = datetime.now(timezone.utc)
    begin = time.perf_counter()
    record: dict[str, object] = {
        "label": args.label,
        "started_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "os_cpu_count": os.cpu_count(),
        "cpu_max": read("/sys/fs/cgroup/cpu.max"),
        "cpuset": read("/sys/fs/cgroup/cpuset.cpus.effective"),
        "environment": {name: os.environ[name] for name in THREAD_VARIABLES if name in os.environ},
        "numpy_matmul": numpy_matmul(args.size, args.matmul_repeats, args.warmup, args.pause),
        "torch_conv": torch_conv(args.batch, args.conv_repeats, args.warmup, args.pause),
    }
    record["os_threads_at_end"] = (
        len(os.listdir("/proc/self/task")) if os.path.isdir("/proc/self/task") else None
    )
    record["wall_seconds"] = round(time.perf_counter() - begin, 2)
    json.dump(record, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
