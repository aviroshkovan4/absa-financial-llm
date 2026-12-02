"""Experiment C -- Prompting strategy comparison.

Compares zero-shot vs few-shot scoring, and optionally sweeps the number of
few-shot exemplars k in {1, 2, 4, 8}. Produces a comparison table and the
model-comparison bar chart.

Usage
-----
    python -m experiments.exp_c_prompting --mock
    python -m experiments.exp_c_prompting --k-sweep 1 2 4 8
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.common.constants import ASPECTS
from src.common.data import load_split
from src.common.config import llm_config
from src.common.llm_client import LLMClient
from src.common.utils import ensure_dir, get_logger, set_seed, results_dir
from src.evaluation.metrics import evaluate
from src.evaluation.visualize import plot_model_comparison_bars
from src.models.llm_scorer import LLMScorer

LOGGER = get_logger(__name__)


def _score(strategy, k, model, mock, seed, test, train):
    cache = ensure_dir(results_dir() / "cache" / f"{strategy}_k{k}")
    client = LLMClient(llm_config("scoring", mock=mock, model=model))
    scorer = LLMScorer(
        strategy=strategy, client=client,
        few_shot_examples=train if strategy == "few_shot" else None,
        k=k, seed=seed, cache_dir=cache,
    )
    preds = scorer.predict(test["article"].tolist())
    y_true = test[ASPECTS].to_numpy(float)
    return evaluate(y_true, preds)


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment C: prompting strategies.")
    p.add_argument("--model", default=None, help="Override the scorer model in config.yaml.")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--k-sweep", nargs="*", type=int, default=[4],
                   help="few-shot k values to evaluate (e.g. 1 2 4 8).")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    set_seed(args.seed)

    test = load_split("test")
    if args.limit:
        test = test.head(args.limit)
    train = load_split("train")

    rows = []
    # Zero-shot baseline.
    _, macro = _score("zero_shot", 0, args.model, args.mock, args.seed, test, train)
    rows.append({"strategy": "zero_shot", **macro})
    LOGGER.info("zero_shot      | avg MAE=%.3f", macro["avg_MAE"])
    # Few-shot k sweep.
    for k in args.k_sweep:
        _, macro = _score("few_shot", k, args.model, args.mock, args.seed, test, train)
        rows.append({"strategy": f"few_shot_k{k}", **macro})
        LOGGER.info("few_shot_k%-3d  | avg MAE=%.3f", k, macro["avg_MAE"])

    summary = pd.DataFrame(rows).set_index("strategy").sort_values("avg_MAE")
    tab_dir = ensure_dir(results_dir() / "tables")
    summary.to_csv(tab_dir / "experiment_c_prompting.csv")
    (tab_dir / "experiment_c_prompting.tex").write_text(
        summary.to_latex(float_format="%.4f", caption="Prompting strategy comparison",
                         label="tab:promptcompare")
    )
    plot_model_comparison_bars(summary, results_dir() / "figures",
                               metric="avg_MAE")
    print("\n=== Experiment C: prompting strategies ===")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
