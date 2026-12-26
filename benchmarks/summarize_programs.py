"""Summarise the JSON lines written by run_programs.sh.

    python benchmarks/summarize_programs.py benchmarks/results/programs-x86-64-quota.jsonl

Every number is taken from complete blocks only, in which each condition ran
twice, so that all conditions are weighted the same against a machine that
drifts while the runs go on.
"""

from __future__ import annotations

import json
import statistics
import sys

from summarize import table

PLAIN = "plain"


def split(runs: list[dict]) -> tuple[list[list[dict]], list[dict]]:
    """Split one program's runs into blocks with two runs of each condition, and the runs left over."""
    size = 2 * len({run["label"] for run in runs})
    whole = len(runs) - len(runs) % size
    return [runs[start : start + size] for start in range(0, whole, size)], runs[whole:]


def mean_seconds(runs: list[dict], label: str) -> float:
    return statistics.mean(run["seconds"] for run in runs if run["label"] == label)


def summary(program: str, runs: list[dict]) -> str:
    blocks, left_over = split(runs)
    labels = list(dict.fromkeys(run["label"] for run in runs))
    for number, block in enumerate(blocks, start=1):
        if any(sum(run["label"] == label for run in block) != 2 for label in labels):
            raise SystemExit(f"{program}: block {number} does not hold two runs of each condition")
    if PLAIN not in labels or not blocks:
        raise SystemExit(f"{program}: there is no complete block with plain runs")
    runs = [run for block in blocks for run in block]

    lines = [program, f"{2 * len(blocks)} runs per condition. Times are seconds for the whole program."]
    if left_over:
        lines.append(f"Left out, because they fill no block: {', '.join(run['label'] for run in left_over)}")
    rows = [
        ("condition", "mean", "lowest run", "highest run", "CPU seconds", "periods paused", "plain / this")
    ]
    for label in labels:
        mine = [run for run in runs if run["label"] == label]
        seconds = [run["seconds"] for run in mine]
        counted = all("cpu_seconds" in run and "throttled_periods" in run for run in mine)
        paused = sum(run.get("throttled_periods", 0) for run in mine)
        periods = sum(run.get("periods", 0) for run in mine)
        rows.append(
            (
                label,
                f"{statistics.mean(seconds):.1f}",
                f"{min(seconds):.1f}",
                f"{max(seconds):.1f}",
                f"{statistics.mean(run['cpu_seconds'] for run in mine):.0f}" if counted else "not counted",
                f"{paused} of {periods}" if counted else "not counted",
                "" if label == PLAIN else f"{mean_seconds(runs, PLAIN) / statistics.mean(seconds):.2f}",
            )
        )
    lines.append(table(rows))
    for label in labels:
        if label != PLAIN:
            ratios = [mean_seconds(block, PLAIN) / mean_seconds(block, label) for block in blocks]
            lines.append(f"  plain / {label}, in each block: {', '.join(f'{r:.2f}' for r in ratios)}")
    results = dict.fromkeys(run["result"] for run in runs)
    for result in results:
        times = sum(run["result"] == result for run in runs)
        lines.append(f"  printed by {'every run' if len(results) == 1 else f'{times} runs'}: {result}")
    return "\n".join(lines)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    with open(sys.argv[1]) as handle:
        runs = [json.loads(line) for line in handle if line.strip()]
    if not runs:
        print("there are no runs in the file", file=sys.stderr)
        return 1
    first = runs[0]
    print(
        f'Limit: cpu.max "{first["cpu_max"]}", cpuset {first["cpuset"]}, '
        f"os.cpu_count() {first['os_cpu_count']}, {first['machine']}, Python {first['python']}"
    )
    print(f"First run started {runs[0]['started_utc']}, last run started {runs[-1]['started_utc']}")
    for program in dict.fromkeys(run["program"] for run in runs):
        print(f"\n{summary(program, [run for run in runs if run['program'] == program])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
