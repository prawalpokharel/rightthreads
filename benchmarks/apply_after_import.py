"""Import the libraries first, then call rightthreads.apply() and print what it did."""

import numba  # noqa: F401
import numexpr  # noqa: F401
import numpy  # noqa: F401
import pyarrow  # noqa: F401
import scipy.linalg  # noqa: F401
import torch  # noqa: F401

import rightthreads

print(rightthreads.apply())
