"""Run the LLM scorer (LLM #2) over a split and persist predictions.

Usage
-----
    python -m src.predict --split test --strategy zero_shot
    python -m src.predict --split test --strategy few_shot --k 4
    python -m src.predict --split test --strategy zero_shot --mock   # free dry-run
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.common.constants import ASPECTS, STRATEGY_ZERO_SHOT
from src.common.data import load_split
from src.common.config import load_config, llm_config
from src.common.llm_client import LLMClient
from src.common.utils import ensure_dir, get_logger, project_root, set_seed, results_dir
from src.models.llm_scorer import LLMScorer

LOGGER = get_logger(__name__)


def run_prediction(
    split: str,
    strategy: str,
    *,
    k: int,
    model: str | None,
    mock: bool,
    seed: int,
    data_dir: str | None,
    limit: int | None,
    config_path: str | None = None,
) -> Path:
    set_seed(seed)
    df = load_split(split, data_dir)
    if limit:
        df = df.head(limit).copy()

    few_shot_examples = None
    if strategy != STRATEGY_ZERO_SHOT:
        few_shot_examples = load_split("train", data_dir)

    cache_dir = ensure_dir(results_dir() / "cache" / f"{strategy}_k{k}")
    client = LLMClient(llm_config("scoring", mock=mock, model=model, config_path=config_path))
    LOGGER.info("Scorer model: %s", client.config.model)
    scorer = LLMScorer(
        strategy=strategy,
        client=client,
        few_shot_examples=few_shot_examples,
        k=k,
        seed=seed,
        cache_dir=cache_dir,
    )

    LOGGER.info("Scoring %d articles (%s, k=%d)...", len(df), strategy, scorer.k)
    preds = scorer.predict(df["article"].tolist())

    out = df[["article"] + ASPECTS].copy()
    for j, a in enumerate(ASPECTS):
        out[f"pred_{a}"] = preds[:, j]

    pred_dir = ensure_dir(results_dir() / "predictions")
    tag = f"{split}_{strategy}_k{k}" if strategy != STRATEGY_ZERO_SHOT else f"{split}_{strategy}"
    out_path = Path(pred_dir) / f"pred_{tag}.csv"
    out.to_csv(out_path, index=False)
    LOGGER.info("Saved predictions to %s", out_path)
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Run the LLM scorer over a split.")
    p.add_argument("--config", default=str(project_root() / "config.yaml"))
    p.add_argument("--split", default="test")
    p.add_argument("--strategy", default=STRATEGY_ZERO_SHOT, choices=["zero_shot", "few_shot"])
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--limit", type=int, default=None, help="Score only first N (debug).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--mock", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config)
    scfg = cfg.get("scoring", {})
    run_prediction(
        split=args.split,
        strategy=args.strategy,
        k=args.k if args.k is not None else scfg.get("k", 4),
        model=args.model,  # None -> config.yaml
        mock=args.mock,
        seed=args.seed,
        data_dir=args.data_dir,
        limit=args.limit,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
