"""Print what each of two joblib workers gets in three thread variables.

joblib_releases.sh runs this file on Python 3.6 too, so it keeps to what that version can read.
"""

import os

from joblib import Parallel, delayed

NAMES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS")


def given():
    return " ".join(os.environ.get(name, "-") for name in NAMES)


if __name__ == "__main__":
    print(*sorted(set(Parallel(n_jobs=2)(delayed(given)() for _ in range(4)))), sep=" or ")
