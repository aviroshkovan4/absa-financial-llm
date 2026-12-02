"""LLM #1 (offline) -- build train/val/test CSVs with no API calls.

Uses the model-authored article bank (``article_bank.py``) and the correlated
target-profile sampler. The label for each aspect is the sampled latent score
that drove the sentence selection, so labels faithfully match the text.

Usage
-----
    python -m src.generation.generate_local --train 5000 --val 1000 --test 1000
    python -m src.generation.generate_local --train 40 --val 15 --test 20   # quick check
"""
from __future__ import annotations

import argparse
import hashlib
import random
import time
from pathlib import Path

import pandas as pd

from src.common.constants import ASPECTS, CSV_COLUMNS, STYLES, TEXT_COLUMN
from src.common.utils import ensure_dir, get_logger, project_root, set_seed
from src.generation.article_bank import compose_article
from src.generation.prompts import sample_target_profile

LOGGER = get_logger(__name__)


def _norm_hash(text: str) -> str:
    return hashlib.sha1(" ".join(text.lower().split()).encode()).hexdigest()


def generate_split(n: int, rng_seed: int, log_every: int = 1000) -> pd.DataFrame:
    rng = random.Random(rng_seed)
    rows: list[dict] = []
    seen: set[str] = set()
    attempts = 0
    max_attempts = n * 6 + 50

    while len(rows) < n and attempts < max_attempts:
        attempts += 1
        style = STYLES[len(rows) % len(STYLES)]
        profile = sample_target_profile(rng)
        article = compose_article(profile, style, rng)

        if len(article.split()) < 60:
            continue
        h = _norm_hash(article)
        if h in seen:
            continue
        seen.add(h)

        row = {TEXT_COLUMN: article, "style": style}
        for a in ASPECTS:
            row[a] = float(profile[a])
        rows.append(row)
        if len(rows) % log_every == 0:
            LOGGER.info("  generated %d / %d", len(rows), n)

    if len(rows) < n:
        LOGGER.warning("Only produced %d / %d after %d attempts", len(rows), n, attempts)
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Offline synthetic article generator (LLM #1).")
    p.add_argument("--train", type=int, default=5000)
    p.add_argument("--val", type=int, default=1000)
    p.add_argument("--test", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    set_seed(args.seed)
    out_dir = ensure_dir(args.out_dir or (project_root() / "data" / "processed"))
    sizes = {"train": args.train, "val": args.val, "test": args.test}

    LOGGER.info("Generating offline corpus: %s", sizes)
    for i, (split, n) in enumerate(sizes.items()):
        t0 = time.time()
        df = generate_split(n, rng_seed=args.seed + 1000 * (i + 1))
        df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
        out_path = Path(out_dir) / f"{split}.csv"
        df[CSV_COLUMNS + ["style"]].to_csv(out_path, index=False)
        LOGGER.info("Wrote %d rows to %s (%.1fs)", len(df), out_path, time.time() - t0)


if __name__ == "__main__":
    main()
