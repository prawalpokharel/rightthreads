"""Call rightthreads.apply() first, then import the libraries and print their thread counts."""

import rightthreads

result = rightthreads.apply()
print(result.summary())

import numpy  # noqa: E402, F401
from threadpoolctl import threadpool_info  # noqa: E402

# Read before PyTorch is imported, so that only NumPy's BLAS is loaded.
numpy_blas = max(info["num_threads"] for info in threadpool_info() if info["user_api"] == "blas")

import torch  # noqa: E402

print("NumPy BLAS threads ", numpy_blas)
print("PyTorch intra-op   ", torch.get_num_threads())
print("PyTorch inter-op   ", torch.get_num_interop_threads())
