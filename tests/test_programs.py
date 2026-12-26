"""The scripts that time whole programs and summarise the times."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

BENCHMARKS = Path(__file__).resolve().parent.parent / "benchmarks"
pytestmark = pytest.mark.skipif(not BENCHMARKS.is_dir(), reason="the benchmarks are not in this copy")


def script(name: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(BENCHMARKS / name), *arguments]
    # The limit is only a guard, so a busy machine has all the time it needs.
    return subprocess.run(command, capture_output=True, text=True, timeout=600)


def a_run(label: str, seconds: float, **fields: object) -> dict[str, object]:
    run: dict[str, object] = {
        "label": label,
        "program": "work.py --rows 5",
        "started_utc": "2026-12-25T10:00:00Z",
        "seconds": seconds,
        "cpu_seconds": 2 * seconds,
        "periods": int(10 * seconds),
        "throttled_periods": 3,
        "result": "42",
        "python": "3.12.1",
        "machine": "x86_64",
        "os_cpu_count": 48,
        "cpu_max": "200000 100000",
        "cpuset": "0-47",
    }
    return {**run, **fields}


def summary_of(folder: Path, runs: list[dict[str, object]]) -> subprocess.CompletedProcess[str]:
    path = folder / "runs.jsonl"
    path.write_text("".join(json.dumps(run) + "\n" for run in runs))
    return script("summarize_programs.py", str(path))


def test_a_run_is_recorded():
    program = "import sys; print('first'); print('last'); print('rightthreads: 2 CPUs', file=sys.stderr)"
    done = script("time_program.py", "--label", "plain", "--", sys.executable, "-c", program)
    assert done.returncode == 0, done.stderr
    run = json.loads(done.stdout)
    assert run["label"] == "plain"
    assert run["result"] == "last"
    assert run["rightthreads"] == "rightthreads: 2 CPUs"
    assert 0 < run["seconds"] < 60


def test_the_program_is_named_without_its_folder(tmp_path):
    program = tmp_path / "work.py"
    program.write_text("print('done')")
    done = script("time_program.py", "--label", "plain", "--", sys.executable, str(program), "--rows", "5")
    assert json.loads(done.stdout)["program"] == "work.py --rows 5"


def test_a_failed_program_gives_no_record():
    failing = "import sys; print('half'); sys.exit('no memory')"
    done = script("time_program.py", "--label", "plain", "--", sys.executable, "-c", failing)
    assert done.returncode == 1
    assert done.stdout == ""
    assert "ended with status 1" in done.stderr
    assert "half" in done.stderr
    assert "no memory" in done.stderr


def test_a_run_is_stopped_at_its_limit():
    # The child process keeps the output open, so the run would last a minute if the child were left alive.
    program = "import subprocess; print('begun', flush=True); subprocess.run(['sleep', '60'])"
    done = script("time_program.py", "--label", "plain", "--limit", "2", "--", sys.executable, "-c", program)
    assert done.returncode == 0, done.stderr
    run = json.loads(done.stdout)
    assert run["stopped"] is True
    assert 2 <= run["seconds"] < 30
    assert run["result"] == "nothing, it was stopped"


def test_the_summary_weights_every_condition_the_same(tmp_path):
    first = [("plain", 9.0), ("rightthreads", 5.0), ("rightthreads", 5.0), ("plain", 11.0)]
    second = [("plain", 20.0), ("rightthreads", 20.0), ("rightthreads", 30.0), ("plain", 20.0)]
    done = summary_of(tmp_path, [a_run(*run) for run in [*first, *second, ("plain", 1000.0)]])
    assert done.returncode == 0, done.stderr
    lines = [" ".join(line.split()) for line in done.stdout.splitlines()]
    assert lines[0] == (
        'Limit: cpu.max "200000 100000", cpuset 0-47, os.cpu_count() 48, x86_64, Python 3.12.1'
    )
    assert "work.py --rows 5" in lines
    assert "4 runs per condition. Times are seconds for the whole program." in lines
    assert "Left out, because they fill no block: plain" in lines
    assert "plain 15.0 9.0 20.0 30 12 of 600" in lines
    assert "rightthreads 15.0 5.0 30.0 30 12 of 600 1.00" in lines
    assert "plain / rightthreads, in each block: 2.00, 0.80" in lines
    assert "printed by every run: 42" in lines


def test_the_summary_takes_a_third_condition(tmp_path):
    order = ["plain", "rightthreads", "with --workers", "with --workers", "rightthreads", "plain"]
    seconds = {"plain": 10.0, "rightthreads": 20.0, "with --workers": 5.0}
    done = summary_of(tmp_path, [a_run(label, seconds[label]) for label in order])
    assert "plain / rightthreads, in each block: 0.50" in done.stdout
    assert "plain / with --workers, in each block: 2.00" in done.stdout


def test_a_stopped_run_gives_a_bound(tmp_path):
    slow = {"stopped": True, "result": "nothing, it was stopped"}
    runs = [a_run("plain", 10.0), a_run("rightthreads", 90.0), a_run("rightthreads", 110.0, **slow)]
    done = summary_of(tmp_path, [*runs, a_run("plain", 10.0)])
    assert done.returncode == 0, done.stderr
    lines = [" ".join(line.split()) for line in done.stdout.splitlines()]
    assert "rightthreads over 100.0 90.0 over 110.0 200 6 of 2000 under 0.10" in lines
    assert "plain / rightthreads, in each block: under 0.10" in lines
    assert "printed by 1 run: nothing, it was stopped" in lines


@pytest.mark.parametrize(("sized", "expected"), [(False, "over 5.00"), (True, "unknown")])
def test_a_stopped_plain_run_gives_a_bound(tmp_path, sized, expected):
    plain, other = a_run("plain", 50.0, stopped=True), a_run("rightthreads", 10.0, stopped=sized)
    done = summary_of(tmp_path, [plain, other, other, plain])
    assert f"plain / rightthreads, in each block: {expected}\n" in done.stdout


def test_programs_are_summarised_one_by_one(tmp_path):
    order = ["plain", "rightthreads", "rightthreads", "plain"]
    runs = [a_run(label, 10.0) for label in order]
    runs += [a_run(label, 7.0, program="other.py", result=label) for label in order]
    done = summary_of(tmp_path, runs)
    assert done.stdout.count("2 runs per condition") == 2
    assert "printed by every run: 42" in done.stdout
    assert "printed by 2 runs: plain" in done.stdout
    assert "printed by 2 runs: rightthreads" in done.stdout


def test_several_files_give_one_table(tmp_path):
    workers = ["plain", "rightthreads", "with --workers", "with --workers", "rightthreads", "plain"]
    seconds = {"plain": 30.0, "rightthreads": 300.0, "with --workers": 40.0}
    small, middle = tmp_path / "small.jsonl", tmp_path / "middle.jsonl"
    small_runs = [a_run(label, 10.0 if label == "plain" else 4.0) for label in workers if "--" not in label]
    middle_runs = [
        a_run(label, seconds[label], cpu_max="1615000 100000", stopped=label == "rightthreads")
        for label in workers
    ]
    for path, runs in ((small, small_runs), (middle, middle_runs)):
        path.write_text("".join(json.dumps(run) + "\n" for run in runs))
    done = script("summarize_programs.py", str(small), str(middle))
    assert done.returncode == 0, done.stderr
    assert [" ".join(line.split()) for line in done.stdout.splitlines()] == [
        "Mean seconds for the whole program, and in brackets plain / this:",
        "limit program runs of each plain rightthreads with --workers",
        "2 CPUs work.py --rows 5 2 10.0 4.0 (2.50)",
        "16.15 CPUs work.py --rows 5 2 30.0 over 300.0 (under 0.10) 40.0 (0.75)",
    ]


@pytest.mark.parametrize("cpu_max", [None, "max 100000"])
def test_runs_without_a_quota_are_named_so(tmp_path, cpu_max):
    runs = [
        a_run(label, 10.0, cpu_max=cpu_max) for label in ("plain", "rightthreads", "rightthreads", "plain")
    ]
    path = tmp_path / "runs.jsonl"
    path.write_text("".join(json.dumps(run) + "\n" for run in runs))
    assert script("summarize_programs.py", str(path), str(path)).stdout.count("no quota") == 2


def test_missing_counters_are_said(tmp_path):
    order = ["plain", "rightthreads", "rightthreads", "plain"]
    runs = [a_run(label, 10.0) for label in order]
    for run in runs:
        del run["cpu_seconds"], run["periods"], run["throttled_periods"]
    assert summary_of(tmp_path, runs).stdout.count("not counted") == 4


@pytest.mark.parametrize(
    ("order", "complaint"),
    [
        (["plain", "rightthreads", "rightthreads", "rightthreads"], "does not hold two runs of each"),
        (["rightthreads"] * 4, "no complete block with plain runs"),
        (["plain", "rightthreads"], "no complete block with plain runs"),
        ([], "no runs in the file"),
    ],
)
def test_runs_that_cannot_be_compared_are_refused(tmp_path, order, complaint):
    done = summary_of(tmp_path, [a_run(label, 10.0) for label in order])
    assert done.returncode == 1
    assert complaint in done.stderr
