"""Evaluate saved predictions: metrics tables + publication-quality plots.

Reads one or more prediction CSVs (from ``src.predict``), computes per-aspect
and macro metrics for each, writes comparison tables (CSV + LaTeX) and the
result figures.

Usage
-----
    python -m src.evaluate --pred results/predictions/pred_test_zero_shot.csv \
                           --pred results/predictions/pred_test_few_shot_k4.csv
    # or auto-discover everything in results/predictions:
    python -m src.evaluate --auto
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import pandas as pd

from src.common.constants import ASPECTS
from src.common.utils import ensure_dir, get_logger, set_seed, results_dir
from src.evaluation import visualize as viz
from src.evaluation.metrics import bootstrap_macro_mae, evaluate

LOGGER = get_logger(__name__)


def _name_from_path(path: str) -> str:
    stem = Path(path).stem
    return re.sub(r"^pred_[a-z]+_", "", stem) or stem


def _load_pred(path: str):
    df = pd.read_csv(path)
    y_true = df[ASPECTS].to_numpy(float)
    y_pred = df[[f"pred_{a}" for a in ASPECTS]].to_numpy(float)
    return df, y_true, y_pred


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate predictions and build figures/tables.")
    p.add_argument("--pred", action="append", default=[], help="Prediction CSV (repeatable).")
    p.add_argument("--auto", action="store_true", help="Discover all prediction CSVs.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    set_seed(args.seed)

    fig_dir = ensure_dir(results_dir() / "figures")
    tab_dir = ensure_dir(results_dir() / "tables")
    met_dir = ensure_dir(results_dir() / "metrics")

    preds = list(args.pred)
    if args.auto:
        preds += sorted(glob.glob(str(results_dir() / "predictions" / "pred_*.csv")))
    preds = sorted(set(preds))
    if not preds:
        raise SystemExit("No prediction files. Run src.predict first or pass --pred.")

    summary_rows = []
    per_aspect_tables: dict[str, pd.DataFrame] = {}

    for path in preds:
        name = _name_from_path(path)
        df, y_true, y_pred = _load_pred(path)
        pa, macro = evaluate(y_true, y_pred)

        per_aspect_tables[name] = pa
        pa.to_csv(met_dir / f"per_aspect_{name}.csv")
        # Uncertainty + a trivial reference point on the *same* articles:
        # bootstrap 95% CI for macro MAE, and the MAE of always predicting 0.
        _, ci_lo, ci_hi = bootstrap_macro_mae(y_true, y_pred, n_boot=5000, seed=args.seed)
        baseline_zero = float(abs(y_true).mean())
        summary_rows.append({
            "model": name, "n": len(y_true), **macro,
            "avg_MAE_ci_low": ci_lo, "avg_MAE_ci_high": ci_hi,
            "baseline_zero_avg_MAE": baseline_zero,
        })

        viz.plot_pred_vs_actual(y_true, y_pred, fig_dir, name)
        viz.plot_error_distribution(y_true, y_pred, fig_dir, name)
        LOGGER.info("Evaluated %-18s | n=%d avg MAE=%.3f [95%% CI %.3f-%.3f] "
                    "RMSE=%.3f R2=%.3f | predict-0 baseline MAE=%.3f",
                    name, len(y_true), macro["avg_MAE"], ci_lo, ci_hi,
                    macro["avg_RMSE"], macro["avg_R2"], baseline_zero)

    summary = pd.DataFrame(summary_rows).set_index("model").sort_values("avg_MAE")
    summary.to_csv(tab_dir / "model_comparison.csv")
    (tab_dir / "model_comparison.tex").write_text(
        summary.to_latex(float_format="%.4f", caption="Model comparison", label="tab:compare")
    )

    # Comparison figures across models/strategies.
    viz.plot_model_comparison_bars(summary, fig_dir, metric="avg_MAE")
    viz.plot_model_comparison_bars(summary, fig_dir, metric="avg_RMSE")
    viz.plot_per_aspect_heatmap(per_aspect_tables, fig_dir, metric="MAE")

    print("\n=== Model comparison (sorted by avg MAE) ===")
    print(summary.round(4).to_string())
    LOGGER.info("Wrote comparison table + figures to results/")


if __name__ == "__main__":
    main()
