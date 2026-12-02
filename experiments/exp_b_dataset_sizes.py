"""Experiment B -- Dataset size effect.

The scorer has no trainable parameters, so 'dataset size' here is a
**corpus-size robustness study**: we evaluate the scorer over subsets of the
generated corpus of size {500, 1000, 2500, 5000} and report macro MAE with
bootstrap 95% CIs. This answers the question a committee will ask -- how stable
are the reported metrics as the evaluated corpus grows?

We evaluate on the *train* split (the largest, 5000 articles). For a prompt-based
scorer this is leakage-free: the scorer never trained on it. Few-shot exemplars
are drawn from the *validation* split so they never overlap the evaluation pool.

Usage
-----
    python -m experiments.exp_b_dataset_sizes --mock
    python -m experiments.exp_b_dataset_sizes --strategies zero_shot few_shot
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.common.constants import ASPECTS, DATASET_SIZE_GRID
from src.common.data import load_split
from src.common.config import llm_config
from src.common.llm_client import LLMClient
from src.common.utils import ensure_dir, get_logger, set_seed, results_dir
from src.evaluation.metrics import bootstrap_macro_mae
from src.evaluation.visualize import plot_dataset_size_curve
from src.models.llm_scorer import LLMScorer

LOGGER = get_logger(__name__)


def _effective_sizes(requested: list[int], available: int) -> list[int]:
    """Cap requested sizes to what's available and de-duplicate."""
    sizes = sorted({min(s, available) for s in requested})
    if not sizes:
        sizes = [available]
    return sizes


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment B: corpus-size robustness.")
    p.add_argument("--model", default=None, help="Override the scorer model in config.yaml.")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--strategies", nargs="+", default=["zero_shot", "few_shot"])
    p.add_argument("--sizes", nargs="+", type=int, default=DATASET_SIZE_GRID)
    p.add_argument("--mock", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    set_seed(args.seed)

    eval_pool = load_split("train")               # evaluation corpus (largest)
    exemplar_pool = load_split("val")             # few-shot exemplars (disjoint)
    sizes = _effective_sizes(args.sizes, len(eval_pool))
    max_size = max(sizes)
    LOGGER.info("Evaluating corpus sizes: %s (pool=%d)", sizes, len(eval_pool))

    rows = []
    for strategy in args.strategies:
        cache = ensure_dir(results_dir() / "cache" / f"expB_{strategy}_k{args.k}")
        client = LLMClient(llm_config("scoring", mock=args.mock, model=args.model))
        scorer = LLMScorer(
            strategy=strategy, client=client,
            few_shot_examples=exemplar_pool if strategy == "few_shot" else None,
            k=args.k, seed=args.seed, cache_dir=cache,
        )
        subset = eval_pool.head(max_size)
        preds = scorer.predict(subset["article"].tolist())
        y_true_full = subset[ASPECTS].to_numpy(float)

        for size in sizes:
            yt, yp = y_true_full[:size], preds[:size]
            mean, lo, hi = bootstrap_macro_mae(yt, yp, seed=args.seed)
            rows.append({"strategy": strategy, "size": size,
                         "avg_MAE": mean, "ci_low": lo, "ci_high": hi})
            LOGGER.info("%s | size=%-5d avg MAE=%.3f [%.3f, %.3f]",
                        strategy, size, mean, lo, hi)

    curve = pd.DataFrame(rows)
    tab_dir = ensure_dir(results_dir() / "tables")
    curve.to_csv(tab_dir / "experiment_b_dataset_sizes.csv", index=False)
    if not curve.empty and curve["size"].nunique() > 1:
        plot_dataset_size_curve(curve, results_dir() / "figures")
    else:
        LOGGER.warning("Only one effective size (%s); skipping curve plot.",
                       curve["size"].unique() if not curve.empty else "none")
    LOGGER.info("Experiment B complete -> results/tables/experiment_b_dataset_sizes.csv")


if __name__ == "__main__":
    main()
