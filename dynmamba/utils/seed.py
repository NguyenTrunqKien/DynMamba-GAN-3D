import os
import random
from typing import Callable

import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """Set global RNG seeds across Python, NumPy, and PyTorch for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def make_worker_init_fn(seed: int) -> Callable[[int], None]:
    """Create a deterministic DataLoader worker_init_fn derived from base seed."""

    def _init_fn(worker_id: int) -> None:
        worker_seed = (seed + worker_id) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _init_fn


def make_torch_generator(seed: int) -> torch.Generator:
    """Create a seeded torch.Generator for deterministic DataLoader shuffling."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen
