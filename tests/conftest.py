"""Shared fixtures: a fake cgroup filesystem and a clean environment."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from rightthreads._env import MARKER, UNLISTED, VARIABLES
from rightthreads._joblib_hook import sitecustomize

# A few mounts that are not cgroups, as a real mountinfo has many.
_OTHER_MOUNTS = """\
22 28 0:21 / /sys rw,nosuid,nodev,noexec,relatime shared:7 - sysfs sysfs rw
23 28 0:22 / /proc rw,nosuid,nodev,noexec,relatime shared:14 - proc proc rw
28 1 254:1 / / rw,relatime shared:1 - ext4 /dev/vda1 rw,discard,errors=remount-ro
"""


class FakeSystem:
    """Builds the files that detection reads, under a temporary directory."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._mounts: list[str] = []
        self._points: list[tuple[int, str]] = [(28, "/"), (22, "/sys"), (23, "/proc")]
        self._cgroups: list[str] = []
        self._shown: list[tuple[str, str, str]] = []
        self._next_id = 30

    def write(self, path: str, text: str) -> None:
        target = self.root / path.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text if text.endswith("\n") or not text else text + "\n")

    def mkdir(self, path: str) -> None:
        (self.root / path.lstrip("/")).mkdir(parents=True, exist_ok=True)

    def _new_mount(self, mount_point: str) -> tuple[int, int]:
        """The ID of a new mount, and the ID of the mount that its folder is on until now."""
        parent = next(
            ident
            for ident, point in reversed(self._points)
            if f"{mount_point}/".startswith(f"{point.rstrip('/')}/")
        )
        self._next_id += 1
        self._points.append((self._next_id, mount_point))
        return self._next_id, parent

    def mount(self, mount_point: str, fstype: str = "tmpfs") -> None:
        """Add a mount that is not a cgroup. It hides what was mounted there and below before."""
        ident, parent = self._new_mount(mount_point)
        self._mounts.append(f"{ident} {parent} 0:{ident} / {mount_point} rw,relatime - {fstype} {fstype} rw")
        self.mkdir(mount_point)

    def mount_v2(
        self,
        mount_point: str = "/sys/fs/cgroup",
        root: str = "/",
        options: str = "rw,nsdelegate",
    ) -> None:
        ident, parent = self._new_mount(mount_point)
        self._mounts.append(
            f"{ident} {parent} 0:29 {root} {mount_point} rw,nosuid,nodev,noexec,relatime shared:8 "
            f"- cgroup2 cgroup {options}"
        )
        self.mkdir(mount_point)
        self._shown.append(("", root, mount_point))

    def mount_v1(self, controllers: str, mount_point: str | None = None, root: str = "/") -> None:
        mount_point = mount_point or f"/sys/fs/cgroup/{controllers}"
        ident, parent = self._new_mount(mount_point)
        self._mounts.append(
            f"{ident} {parent} 0:{ident} {root} {mount_point} rw,nosuid,nodev,noexec,relatime "
            f"shared:{ident} - cgroup cgroup rw,{controllers}"
        )
        self.mkdir(mount_point)
        self._shown.append((controllers, root, mount_point))

    def process_in(self, path: str, controllers: str = "", hierarchy: int | None = None) -> None:
        """Add a line to /proc/self/cgroup. No controllers means cgroup v2."""
        if controllers == "":
            self._cgroups.append(f"0::{path}")
        else:
            number = hierarchy if hierarchy is not None else len(self._cgroups) + 2
            self._cgroups.append(f"{number}:{controllers}:{path}")

    def done(self, *, mountinfo: bool = True, own_folders: bool = True) -> Path:
        """Write the two files in /proc and return the root of the tree.

        The process's own cgroup has a folder under every mount that shows
        it, with the file the kernel puts into each cgroup.
        ``own_folders=False`` leaves out what the test did not make.
        """
        self.write("/proc/self/cgroup", "\n".join(self._cgroups))
        if mountinfo:
            self.write("/proc/self/mountinfo", _OTHER_MOUNTS + "\n".join(self._mounts))
        cgroups = [line.split(":", 2)[1:] for line in self._cgroups if line.count(":") >= 2]
        for controllers, path in cgroups if own_folders else ():
            for shown, root, mount_point in self._shown:
                top = root.rstrip("/")
                rest = path[len(top) :]
                same = set(shown.split(",")) & set(controllers.split(","))
                if same and f"{path}/".startswith(f"{top}/") and ".." not in rest:
                    self.write(f"{mount_point}{rest}/cgroup.procs", "1")
        return self.root


@pytest.fixture
def system(tmp_path: Path) -> FakeSystem:
    return FakeSystem(tmp_path)


@pytest.fixture
def clean_env():
    """Run with none of the thread variables set, and put the environment and sys.meta_path back."""
    saved = dict(os.environ)
    names = [var.name for var in VARIABLES] + [MARKER, "RIGHTTHREADS_CPUS", "RIGHTTHREADS_VERBOSE"]
    for name in names:
        os.environ.pop(name, None)
    yield os.environ
    # apply() may have given a variable to child processes only.
    for name in UNLISTED:
        os.unsetenv(name)
    UNLISTED.clear()
    ours = sitecustomize._JoblibFinder
    sys.meta_path[:] = [finder for finder in sys.meta_path if not isinstance(finder, ours)]
    os.environ.clear()
    os.environ.update(saved)
