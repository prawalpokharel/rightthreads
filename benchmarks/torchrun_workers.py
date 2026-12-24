"""Show the thread count of each process that torchrun starts."""

import os
import sys

import torch

rank, count = os.environ["LOCAL_RANK"], os.environ.get("OMP_NUM_THREADS")
# Written in one go, so that the lines of two processes do not mix.
sys.stdout.write(f"process {rank}: OMP_NUM_THREADS={count}, PyTorch threads {torch.get_num_threads()}\n")
