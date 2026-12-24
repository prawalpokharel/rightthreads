"""Size numeric thread pools to the CPUs a container may really use.

Typical use, before the numeric libraries are imported::

    import rightthreads

    rightthreads.apply()

or from the command line::

    rightthreads run -- python train.py
"""

from ._apply import Result, apply, ort_session_options
from ._detect import Detection, cpu_count, detect
from ._env import VARIABLES, Change, EnvVar, apply_plan, plan_env
from ._report import Report, report
from ._version import __version__

__all__ = [
    "VARIABLES",
    "Change",
    "Detection",
    "EnvVar",
    "Report",
    "Result",
    "__version__",
    "apply",
    "apply_plan",
    "cpu_count",
    "detect",
    "ort_session_options",
    "plan_env",
    "report",
]
