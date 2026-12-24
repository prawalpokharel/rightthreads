"""Import this module to size the thread pools once, at import time.

Put it above the imports of NumPy, PyTorch and the other numeric libraries::

    import rightthreads.auto  # noqa: F401

``result`` holds what was found and changed. Set ``RIGHTTHREADS_VERBOSE=1``
to print a one-line summary to standard error.

An import should not stop the program. If sizing fails, one line says so on
standard error and ``result`` is None.
"""

from __future__ import annotations

import os

from ._apply import Result, apply
from ._stderr import say

result: Result | None = None
try:
    result = apply()
except Exception as error:
    say(f"rightthreads: could not size the thread pools ({type(error).__name__}: {error})")

if result is not None and os.environ.get("RIGHTTHREADS_VERBOSE", "").strip().lower() not in (
    "",
    "0",
    "false",
    "no",
):
    say(result.summary())
