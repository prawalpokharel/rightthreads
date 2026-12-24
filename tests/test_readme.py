"""The README and docs/ show recorded runs. Each shown block must match its file.

A block is tied to a file by the comment above it, for a recorded output or
for the script that was run:

    <!-- recorded: benchmarks/results/report.txt -->
    <!-- from: benchmarks/apply_first.py -->

The lines of the block must then appear in that file, in order and next to
each other. A block may show only part of a file.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
DOCS = ROOT / "docs"
MARKER = re.compile(r"<!-- (?:recorded|from): (\S+) -->\n```[a-z]*\n(.*?)\n```", re.DOTALL)


def recorded_blocks(page: Path = README) -> list[tuple[str, str]]:
    if not page.is_file():
        return []
    return MARKER.findall(page.read_text(encoding="utf-8"))


def shown_blocks() -> list[tuple[str, str, str]]:
    pages = [README, *sorted(DOCS.glob("*.md"))]
    return [(page.name, path, block) for page in pages for path, block in recorded_blocks(page)]


def contains_run(lines: list[str], wanted: list[str]) -> bool:
    return any(lines[i : i + len(wanted)] == wanted for i in range(len(lines) - len(wanted) + 1))


def test_contains_run():
    assert contains_run(["a", "b", "c"], ["b", "c"])
    assert contains_run(["a", "b", "c"], ["a", "b", "c"])
    assert not contains_run(["a", "b", "c"], ["a", "c"])
    assert not contains_run(["a"], ["a", "b"])


def test_the_readme_has_recorded_blocks():
    if not (ROOT / "benchmarks" / "results").is_dir():
        pytest.skip("the recorded results are not in this copy")
    assert len(recorded_blocks()) >= 3
    assert len(recorded_blocks(DOCS / "details.md")) >= 3


@pytest.mark.parametrize(
    ("page", "path", "block"), shown_blocks(), ids=[f"{page}:{path}" for page, path, _ in shown_blocks()]
)
def test_a_shown_block_matches_its_recorded_file(page, path, block):
    source = ROOT / path
    if not source.is_file():
        pytest.skip(f"{path} is not in this copy")
    recorded = [line.rstrip() for line in source.read_text(encoding="utf-8").splitlines()]
    shown = [line.rstrip() for line in block.splitlines()]
    assert contains_run(recorded, shown), f"the block tied to {path} is not in that file"


def test_the_readme_links_only_to_full_addresses():
    # The README is also shown where the source tree is not, as on PyPI, so a
    # link to a file in the tree would lead nowhere. Paths are written as code.
    targets = re.findall(r"\]\(([^)\s]+)", README.read_text(encoding="utf-8"))
    assert [target for target in targets if not target.startswith("https://")] == []


def test_no_file_is_a_sync_conflict_copy():
    # A file sync service names a conflict copy "name 2.txt", and the
    # source distribution would ship it.
    shipped = [ROOT / name for name in ("src", "tests", "benchmarks", "docs")]
    names = [path.relative_to(ROOT) for folder in shipped if folder.is_dir() for path in folder.rglob("*")]
    names += [path.relative_to(ROOT) for path in ROOT.iterdir() if path.is_file()]
    assert [name for name in names if re.search(r" \d+(\.\w+)?$", name.name)] == []
