"""Print the thread counts this process starts with."""

import os

import numpy  # noqa: F401
from threadpoolctl import threadpool_info

# Read before PyTorch is imported, so that only NumPy's BLAS is loaded.
numpy_blas = max(info["num_threads"] for info in threadpool_info() if info["user_api"] == "blas")

import torch  # noqa: E402

print("os.cpu_count()        ", os.cpu_count())
print("NumPy BLAS threads    ", numpy_blas)
print("PyTorch intra-op      ", torch.get_num_threads())
