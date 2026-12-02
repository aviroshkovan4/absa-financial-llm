"""Dataset loading helpers and summary-statistics table."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.common.constants import ASPECTS, CSV_COLUMNS, TEXT_COLUMN
from src.common.utils import project_root


def processed_dir() -> Path:
    return project_root() / "data" / "processed"


def load_split(split: str, data_dir: str | Path | None = None) -> pd.DataFrame:
    """Load a CSV split and validate its schema."""
    base = Path(data_dir) if data_dir else processed_dir()
    path = base / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Generate data first: "
            f"`python -m src.generation.generate`"
        )
    df = pd.read_csv(path)
    missing = [c for c in CSV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns {missing}")
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)
    df["n_words"] = df[TEXT_COLUMN].str.split().str.len()
    return df


def dataset_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Return a tidy summary-statistics table for the six aspects + length."""
    cols = ASPECTS + (["n_words"] if "n_words" in df.columns else [])
    stats = df[cols].describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
    stats = stats.round(3)
    stats.index.name = "feature"
    return stats
