"""Deterministic seed derivation and content hashing.

Every random draw in the system comes from a seed derived by hashing a tuple of
named parts (base seed, split, environment, index...). Hash-derived seeds give
each split its own namespace, and the same tuple always gives the same seed on
every machine and Python version (unlike ``hash()``).
"""
from __future__ import annotations

import hashlib
import random
from typing import Any

import numpy as np

SEED_MAX = 2**32 - 1
_DERIVATION_TAG = "perceptron-seed-v1"


def derive_seed(*parts: Any) -> int:
    """Return a 32-bit seed that is a pure function of ``parts``."""
    if not parts:
        raise ValueError("derive_seed needs at least one part")
    payload = "\x1f".join([_DERIVATION_TAG, *(str(part) for part in parts)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (SEED_MAX + 1)


def split_seed(base_seed: int, split: str, environment: str, index: int) -> int:
    """Seed for the ``index``-th sample of ``environment`` in ``split``."""
    if index < 0:
        raise ValueError("index must be non-negative")
    return derive_seed(base_seed, split, environment, index)


def make_rng(seed: int) -> np.random.Generator:
    """Independent NumPy generator. Never use the global NumPy RNG in this package."""
    if not 0 <= seed <= SEED_MAX:
        raise ValueError(f"seed must be in [0, {SEED_MAX}]")
    return np.random.default_rng(seed)


def seed_everything(seed: int, *, deterministic_torch: bool = True) -> None:
    """Seed Python, NumPy and (if installed) PyTorch for training runs."""
    random.seed(seed)
    np.random.seed(seed % (SEED_MAX + 1))
    try:
        import torch
    except ImportError:  # torch is optional for simulation-only use
        return
    torch.manual_seed(seed)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.benchmark = False


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_array(array: np.ndarray) -> str:
    """Hash an array's dtype, shape and bytes, so equal pixels in a different layout differ."""
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(repr(contiguous.shape).encode("ascii"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()
