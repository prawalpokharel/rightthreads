"""Summarise the JSON lines written by run_abba.sh.

python benchmarks/summarize.py benchmarks/results/abba.jsonl

The runs come in blocks of four: plain, rightthreads, rightthreads, plain.
Every number is taken from complete blocks only, so that both conditions
are weighted the same against a host that drifts while the runs go on.
"""

from __future__ import annotations

import json
import statistics
import sys

WORKLOADS = (("numpy_matmul", "NumPy"), ("torch_conv", "PyTorch"))
CONDITIONS = ("plain", "rightthreads")
BLOCK = 4


def table(rows: list[tuple[str, ...]]) -> str:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  " + "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip() for row in rows
    )


def run_means(runs: list[dict], key: str, condition: str) -> list[float]:
    return [run[key]["mean_seconds"] for run in runs if run["label"] == condition]


def ratio(runs: list[dict], key: str) -> float:
    plain, sized = (statistics.mean(run_means(runs, key, name)) for name in CONDITIONS)
    return plain / sized


def complete_blocks(runs: list[dict]) -> tuple[list[list[dict]], list[dict]]:
    """Split the runs into blocks of four, and return the runs left over."""
    whole = len(runs) - len(runs) % BLOCK
    return [runs[start : start + BLOCK] for start in range(0, whole, BLOCK)], runs[whole:]


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    with open(sys.argv[1]) as handle:
        every_run = [json.loads(line) for line in handle if line.strip()]
    blocks, left_over = complete_blocks(every_run)
    if not blocks:
        print(f"{len(every_run)} runs in the file, and a summary needs at least {BLOCK}", file=sys.stderr)
        return 1
    for number, block in enumerate(blocks, start=1):
        labels = sorted(run["label"] for run in block)
        if labels != sorted(CONDITIONS * (BLOCK // 2)):
            print(f"block {number} is not two runs of each condition: {', '.join(labels)}", file=sys.stderr)
            return 1
    runs = [run for block in blocks for run in block]

    first = runs[0]
    print(f"{len(runs)} runs, in this order: {', '.join(run['label'] for run in runs)}")
    if left_over:
        names = ", ".join(run["label"] for run in left_over)
        print(f"Left out of every number below, because they do not fill a block of {BLOCK}: {names}")
    print(
        f'Limit: cpu.max "{first["cpu_max"]}", cpuset {first["cpuset"]}, '
        f"os.cpu_count() {first['os_cpu_count']}, {first['machine']}, Python {first['python']}"
    )
    print(f"First run started {runs[0]['started_utc']}, last run started {runs[-1]['started_utc']}")

    for key, name in WORKLOADS:
        print(f"\n{name} {first[key]['version']}: {first[key]['work']}")
        per_condition = len(run_means(runs, key, CONDITIONS[0]))
        pause = first[key].get("pause_seconds")
        print(
            f"{first[key]['repeats']} timed calls per run, {per_condition} runs per condition. "
            f"{f'A pause of {pause:g} s before each call. ' if pause else ''}Times are seconds per call."
        )
        rows = [
            (
                "condition",
                "threads",
                "mean",
                "lowest run",
                "highest run",
                "median call",
                "slowest call",
                "periods paused",
            )
        ]
        for condition in CONDITIONS:
            mine = [run[key] for run in runs if run["label"] == condition]
            means = run_means(runs, key, condition)
            calls = [value for result in mine for value in result["seconds"]]
            threads = sorted({str(result["threads"]) for result in mine})
            counted = all("periods" in result and "throttled_periods" in result for result in mine)
            periods = sum(result.get("periods", 0) for result in mine)
            throttled = sum(result.get("throttled_periods", 0) for result in mine)
            rows.append(
                (
                    condition,
                    "/".join(threads),
                    f"{statistics.mean(means):.4f}",
                    f"{min(means):.4f}",
                    f"{max(means):.4f}",
                    f"{statistics.median(calls):.4f}",
                    f"{max(calls):.4f}",
                    f"{throttled} of {periods}" if counted else "not counted",
                )
            )
        print(table(rows))
        per_block = [ratio(block, key) for block in blocks]
        print(f"  plain / rightthreads, mean seconds per call: {ratio(runs, key):.2f}")
        shown = ", ".join(f"{value:.2f}" for value in per_block)
        print(f"  the same ratio inside each block of four runs: {shown}")
        print(f"  lowest and highest block: {min(per_block):.2f} and {max(per_block):.2f}")
        print("  mean of each run, in the order they ran:")
        for condition in CONDITIONS:
            means = "  ".join(f"{value:.4f}" for value in run_means(runs, key, condition))
            print(f"    {condition.ljust(12)}  {means}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
