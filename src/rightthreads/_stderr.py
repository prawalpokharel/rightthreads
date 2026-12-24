"""Write to standard error, whatever state it is in."""

from __future__ import annotations

import contextlib
import os
import sys

__all__ = ["say"]


def say(text: str) -> None:
    """Print to standard error if it can be written to, and never fail.

    Standard error may be closed, full, or a pipe nobody reads any more.
    None of that may stop the program. The interpreter's own stream is
    written to past its buffer: a line that could not be written would stay
    in there, and the program would end with status 120 for it.
    """
    stream = sys.stderr
    if stream is None:  # Closed when Python started. print() would use standard output.
        return
    is_own = stream is sys.__stderr__
    with contextlib.suppress(Exception):
        if is_own:
            stream.flush()
            os.write(stream.fileno(), f"{text}{os.linesep}".encode(stream.encoding, "backslashreplace"))
        else:  # Replaced, as in a notebook.
            print(text, file=stream, flush=True)
