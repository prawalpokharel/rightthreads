"""Print one SHA-256 over the .py files of the rightthreads package in use.

The recorded files in benchmarks/results carry this value, so a result can
be matched to the code that produced it:

    PYTHONPATH=src python3 benchmarks/source_hash.py
"""

import hashlib
from pathlib import Path

import rightthreads

digest = hashlib.sha256()
for path in sorted(Path(rightthreads.__file__).parent.glob("*.py")):
    digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
print(digest.hexdigest())
