"""Experiment A -- Synthetic data only.

Trains nothing (the scorer is prompt-based) and evaluates both prompting
strategies on the synthetic test split, establishing the central result of the
project: how well an LLM scorer recovers aspect sentiment on LLM-generated
articles. Produces the headline comparison table + figures.

Usage
-----
    python -m experiments.exp_a_synthetic_only --mock          # dry-run
    python -m experiments.exp_a_synthetic_only            # real run (model from config.yaml)
"""
from __future__ import annotations

import argparse

from src.common.utils import get_logger
from src.evaluate import main as evaluate_main
from src.predict import run_prediction

LOGGER = get_logger(__name__)


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment A: synthetic-only.")
    p.add_argument("--model", default=None, help="Override the scorer model in config.yaml.")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--mock", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    paths = []
    for strategy in ("zero_shot", "few_shot"):
        paths.append(
            run_prediction(
                split="test", strategy=strategy, k=args.k, model=args.model,
                mock=args.mock, seed=args.seed, data_dir=None, limit=args.limit,
            )
        )

    # Evaluate every prediction file in the results folder (the two strategies
    # just produced plus any earlier runs, e.g. the hand-scored sample), so the
    # comparison table never silently drops a previously evaluated model.
    import sys

    LOGGER.info("Produced: %s", ", ".join(str(p_) for p_ in paths))
    sys.argv = ["evaluate", "--auto"]
    evaluate_main()
    LOGGER.info("Experiment A complete.")


if __name__ == "__main__":
    main()
