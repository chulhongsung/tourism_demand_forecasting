"""One place to fix every random number generator the experiments use.

Call ``set_seed(seed)`` at the start of a run, and again before each model is built when a
fold should not depend on the folds before it. It seeds Python's ``random``, NumPy and PyTorch
(CPU and CUDA), and asks PyTorch for deterministic kernels. XGBoost, LightGBM and Hyper-Trees
take their seed as a parameter (``random_state`` / ``seed``); pass the same value there.

Results are reproducible for the same seed, package versions, hardware and thread counts
(the scripts fix ``n_jobs`` / ``torch.set_num_threads``, since a different number of threads
can change floating-point sums in the last digits).
"""
import os
import random

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    # Needed by cuBLAS for deterministic results on GPU; must be set before the first CUDA call.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)  # also seeds every CUDA device
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
