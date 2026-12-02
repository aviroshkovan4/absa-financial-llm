"""Publication-quality visualisations (matplotlib + seaborn).

Every function writes a PNG (300 dpi) to ``out_dir`` and returns its path so
callers can collect figure paths for the README / slides. A consistent style is
applied on import.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / server-safe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.common.constants import ASPECT_LABELS, ASPECTS
from src.common.utils import ensure_dir

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams.update({"figure.autolayout": True, "savefig.dpi": 300})
# Single-row heatmaps trigger a cosmetic tight-layout notice; bbox_inches="tight"
# on save already crops correctly, so the notice is noise.
warnings.filterwarnings("ignore", message="Tight layout not applied")

_PRETTY = [ASPECT_LABELS[a] for a in ASPECTS]


def _save(fig, out_dir, name: str) -> Path:
    out = Path(ensure_dir(out_dir)) / name
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# EDA figures
# --------------------------------------------------------------------------- #
def plot_score_distributions(df: pd.DataFrame, out_dir) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, aspect in zip(axes.ravel(), ASPECTS):
        sns.histplot(df[aspect], bins=30, kde=True, ax=ax, color="#3b6ea5")
        ax.set_title(ASPECT_LABELS[aspect])
        ax.set_xlabel("score")
        ax.set_xlim(-1, 1)
    fig.suptitle("Aspect score distributions", fontsize=18)
    return _save(fig, out_dir, "eda_score_distributions.png")


def plot_correlation_matrix(df: pd.DataFrame, out_dir, name="eda_correlation_matrix.png") -> Path:
    corr = df[ASPECTS].corr()
    corr.index = _PRETTY
    corr.columns = _PRETTY
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
        vmin=-1, vmax=1, square=True, cbar_kws={"shrink": 0.8}, ax=ax,
    )
    ax.set_title("Aspect score correlation matrix")
    return _save(fig, out_dir, name)


def plot_article_length_distribution(lengths: pd.Series, out_dir) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(lengths, bins=40, kde=True, color="#5a9367", ax=ax)
    ax.axvline(lengths.mean(), color="black", ls="--", label=f"mean = {lengths.mean():.0f}")
    ax.set_title("Article length distribution")
    ax.set_xlabel("words per article")
    ax.legend()
    return _save(fig, out_dir, "eda_article_length.png")


def plot_score_heatmap(df: pd.DataFrame, out_dir, n: int = 60) -> Path:
    sample = df[ASPECTS].head(n)
    sample.columns = _PRETTY
    fig, ax = plt.subplots(figsize=(9, 11))
    sns.heatmap(sample, cmap="RdYlGn", center=0, vmin=-1, vmax=1,
                cbar_kws={"label": "sentiment"}, ax=ax)
    ax.set_title(f"Per-article aspect scores (first {n})")
    ax.set_ylabel("article index")
    return _save(fig, out_dir, "eda_score_heatmap.png")


def plot_style_balance(df: pd.DataFrame, out_dir) -> Path | None:
    if "style" not in df.columns:
        return None
    fig, ax = plt.subplots(figsize=(10, 6))
    df["style"].value_counts().sort_index().plot(kind="bar", color="#7b6fa3", ax=ax)
    ax.set_title("Articles per writing style")
    ax.set_ylabel("count")
    ax.set_xlabel("")
    plt.xticks(rotation=30, ha="right")
    return _save(fig, out_dir, "eda_style_balance.png")


# --------------------------------------------------------------------------- #
# Result figures
# --------------------------------------------------------------------------- #
def plot_model_comparison_bars(summary: pd.DataFrame, out_dir, metric: str = "avg_MAE") -> Path:
    """Bar chart comparing models/strategies on a macro metric.

    ``summary`` index = model/strategy name, columns include ``metric``.
    """
    fig, ax = plt.subplots(figsize=(9, 6))
    order = summary.sort_values(metric).index
    plot_df = summary.loc[order].reset_index()
    name_col = plot_df.columns[0]
    sns.barplot(data=plot_df, x=name_col, y=metric, hue=name_col,
                legend=False, ax=ax, palette="viridis")
    ax.set_title(f"Model comparison — {metric}")
    ax.set_ylabel(metric)
    ax.set_xlabel("")
    for i, v in enumerate(summary.loc[order][metric]):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
    plt.xticks(rotation=20, ha="right")
    return _save(fig, out_dir, f"results_comparison_{metric}.png")


def plot_per_aspect_heatmap(per_aspect: dict[str, pd.DataFrame], out_dir, metric="MAE") -> Path:
    """Heatmap of a metric across (model x aspect)."""
    mat = pd.DataFrame(
        {model: pa[metric] for model, pa in per_aspect.items()}
    ).T
    mat.columns = _PRETTY
    fig, ax = plt.subplots(figsize=(11, 1.4 + 0.8 * len(mat)))
    sns.heatmap(mat, annot=True, fmt=".3f", cmap="rocket_r", ax=ax,
                cbar_kws={"label": metric})
    ax.set_title(f"Per-aspect {metric} by model")
    return _save(fig, out_dir, f"results_aspect_heatmap_{metric}.png")


def plot_pred_vs_actual(y_true, y_pred, out_dir, model_name: str) -> Path:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, j, aspect in zip(axes.ravel(), range(len(ASPECTS)), ASPECTS):
        ax.scatter(y_true[:, j], y_pred[:, j], s=10, alpha=0.4, color="#3b6ea5")
        ax.plot([-1, 1], [-1, 1], "r--", lw=1)
        ax.set_title(ASPECT_LABELS[aspect])
        ax.set_xlabel("actual"); ax.set_ylabel("predicted")
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
    fig.suptitle(f"Predicted vs actual — {model_name}", fontsize=18)
    return _save(fig, out_dir, f"results_scatter_{model_name}.png")


def plot_error_distribution(y_true, y_pred, out_dir, model_name: str) -> Path:
    errs = (np.asarray(y_pred) - np.asarray(y_true))
    long = pd.DataFrame(errs, columns=_PRETTY).melt(var_name="aspect", value_name="error")
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.violinplot(data=long, x="aspect", y="error", hue="aspect",
                   legend=False, ax=ax, palette="Set2", cut=0)
    ax.axhline(0, color="black", lw=1)
    ax.set_title(f"Error distribution (pred − actual) — {model_name}")
    plt.xticks(rotation=20, ha="right")
    return _save(fig, out_dir, f"results_error_dist_{model_name}.png")


def plot_dataset_size_curve(curve: pd.DataFrame, out_dir) -> Path:
    """Experiment B: macro MAE vs evaluation-set size with 95% CI band."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for strat, grp in curve.groupby("strategy"):
        grp = grp.sort_values("size")
        ax.plot(grp["size"], grp["avg_MAE"], marker="o", label=strat)
        ax.fill_between(grp["size"], grp["ci_low"], grp["ci_high"], alpha=0.2)
    ax.set_title("Experiment B — macro MAE vs dataset size")
    ax.set_xlabel("number of evaluated articles")
    ax.set_ylabel("avg MAE (95% CI)")
    ax.legend()
    return _save(fig, out_dir, "results_dataset_size_curve.png")
