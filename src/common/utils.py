"""Reproducibility, logging and small IO utilities.

Every entry-point calls :func:`set_seed` exactly once so that data shuffling,
NumPy sampling and Torch initialisation are deterministic. Torch is imported
lazily so that the lightweight scripts (generation, EDA, baseline) do not pay
the import cost or require a Torch install.
"""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path

import numpy as np

LOGGER_NAME = "absa"


def set_seed(seed: int = 42) -> None:
    """Seed all relevant RNGs for reproducible runs.

    Seeds the standard library, NumPy and (if installed) PyTorch including
    cuDNN determinism flags and the ``PYTHONHASHSEED`` environment variable.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:  # Torch is optional for the lightweight scripts.
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    """Return a configured, idempotent module logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def project_root() -> Path:
    """Return the repository root (two levels above this file)."""
    return Path(__file__).resolve().parents[2]


def results_dir() -> Path:
    """Root folder for all generated results.

    Defaults to ``<repo>/results``. Set ``ABSA_RESULTS_DIR`` to redirect output
    (``scripts/run_all.sh --mock`` uses ``results_mock/`` so a free dry-run can
    never overwrite the real results).
    """
    override = os.environ.get("ABSA_RESULTS_DIR")
    if override:
        p = Path(override)
        return p if p.is_absolute() else project_root() / p
    return project_root() / "results"


def ensure_dir(path: str | os.PathLike) -> Path:
    """Create ``path`` (and parents) if needed and return it as a ``Path``."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
