"""Run a program and print one JSON line with the time it took.

Where the container's cgroup v2 counters can be read, the line also says how
much CPU time was used and how often the kernel paused the container. It ends
with what the program printed last.

    python benchmarks/time_program.py --label plain -- python benchmarks/programs/train_cnn.py
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

from bench import cpu_stat, read


def program_of(command: list[str]) -> str:
    """The Python file in the command and its options, or the whole command without one."""
    for place, word in enumerate(command):
        if word.endswith(".py"):
            return " ".join([os.path.basename(word), *command[place + 1 :]])
    return " ".join(command)


def last_line(text: str) -> str:
    return (text.strip().splitlines() or [""])[-1]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--label", required=True, help="name of the condition, copied into the output")
    parser.add_argument("command", nargs="+", help="the program, after --")
    args = parser.parse_args()

    started = datetime.now(timezone.utc)
    before = cpu_stat()
    begin = time.perf_counter()
    done = subprocess.run(args.command, capture_output=True, text=True)
    seconds = time.perf_counter() - begin
    after = cpu_stat()
    if done.returncode != 0:
        print(f"{' '.join(args.command)} ended with status {done.returncode}:", file=sys.stderr)
        print(done.stdout + done.stderr, file=sys.stderr)
        return 1

    record: dict[str, object] = {
        "label": args.label,
        "program": program_of(args.command),
        "command": args.command,
        "started_utc": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seconds": round(seconds, 3),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "os_cpu_count": os.cpu_count(),
        "cpu_max": read("/sys/fs/cgroup/cpu.max"),
        "cpuset": read("/sys/fs/cgroup/cpuset.cpus.effective"),
    }
    for name, counter in (("periods", "nr_periods"), ("throttled_periods", "nr_throttled")):
        if counter in before and counter in after:
            record[name] = after[counter] - before[counter]
    for name, counter in (("throttled_seconds", "throttled_usec"), ("cpu_seconds", "usage_usec")):
        if counter in before and counter in after:
            record[name] = round((after[counter] - before[counter]) / 1e6, 2)
    record["rightthreads"] = next(
        (line for line in done.stderr.splitlines() if line.startswith("rightthreads:")), None
    )
    record["result"] = last_line(done.stdout)
    print(json.dumps(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
