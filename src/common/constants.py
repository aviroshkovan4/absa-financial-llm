"""Project-wide constants shared by every module.

Centralising the aspect list, target range and column order here guarantees
that data generation, scoring and evaluation never disagree about schema.
"""
from __future__ import annotations

# The six financial aspects scored by every model. Order is canonical and is
# used everywhere (CSV columns, prediction-vector order, plots).
ASPECTS: list[str] = [
    "revenue",
    "growth",
    "profitability",
    "management",
    "guidance",
    "risk",
]

# Human-readable labels for figures / tables.
ASPECT_LABELS: dict[str, str] = {
    "revenue": "Revenue",
    "growth": "Growth",
    "profitability": "Profitability",
    "management": "Management",
    "guidance": "Guidance",
    "risk": "Risk",
}

# Continuous sentiment range for every aspect.
SCORE_MIN: float = -1.0
SCORE_MAX: float = 1.0

# Canonical CSV column order: the article text followed by the six targets.
TEXT_COLUMN: str = "article"
CSV_COLUMNS: list[str] = [TEXT_COLUMN] + ASPECTS

# Writing styles used to diversify synthetic generation (LLM #1).
STYLES: list[str] = [
    "earnings_report",
    "analyst_report",
    "press_release",
    "financial_news",
    "investor_commentary",
]

# Default dataset split sizes (overridable from config / CLI).
DEFAULT_SPLIT_SIZES: dict[str, int] = {
    "train": 5000,
    "val": 1000,
    "test": 1000,
}

# Dataset-size ablation grid (Experiment B).
DATASET_SIZE_GRID: list[int] = [500, 1000, 2500, 5000]

# Prompting strategies for the scorer (LLM #2) -- Experiment C.
STRATEGY_ZERO_SHOT: str = "zero_shot"
STRATEGY_FEW_SHOT: str = "few_shot"
STRATEGIES: list[str] = [STRATEGY_ZERO_SHOT, STRATEGY_FEW_SHOT]
