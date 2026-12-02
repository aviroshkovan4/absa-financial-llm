"""Exploratory Data Analysis.

Generates and saves:
  1. Aspect score distributions
  2. Correlation matrix
  3. Article length distribution
  4. Aspect score heatmap
  5. Dataset statistics table  (CSV + LaTeX)
  + writing-style balance

Usage
-----
    python -m src.eda --split train
"""
from __future__ import annotations

import argparse

from src.common.data import dataset_statistics, load_split
from src.common.utils import ensure_dir, get_logger, set_seed, results_dir
from src.evaluation import visualize as viz

LOGGER = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA over a dataset split.")
    parser.add_argument("--split", default="train")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    fig_dir = ensure_dir(results_dir() / "figures")
    tab_dir = ensure_dir(results_dir() / "tables")

    df = load_split(args.split, args.data_dir)
    LOGGER.info("Loaded %s split: %d rows", args.split, len(df))

    paths = []
    paths.append(viz.plot_score_distributions(df, fig_dir))
    paths.append(viz.plot_correlation_matrix(df, fig_dir))
    paths.append(viz.plot_article_length_distribution(df["n_words"], fig_dir))
    paths.append(viz.plot_score_heatmap(df, fig_dir))
    style_fig = viz.plot_style_balance(df, fig_dir)
    if style_fig:
        paths.append(style_fig)

    stats = dataset_statistics(df)
    stats.to_csv(tab_dir / "dataset_statistics.csv")
    (tab_dir / "dataset_statistics.tex").write_text(
        stats.to_latex(float_format="%.3f", caption="Dataset statistics", label="tab:stats")
    )

    LOGGER.info("Saved %d figures to %s", len(paths), fig_dir)
    LOGGER.info("Saved statistics table to %s", tab_dir / "dataset_statistics.csv")
    print("\nDataset statistics:\n", stats.to_string())


if __name__ == "__main__":
    main()
