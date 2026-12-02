"""LLM #1 -- synthetic financial article generator.

Generates the train / validation / test splits as CSV files with columns
``article, revenue, growth, profitability, management, guidance, risk``.

Usage
-----
    python -m src.generation.generate --config config.yaml
    python -m src.generation.generate --train 5000 --val 1000 --test 1000
    python -m src.generation.generate --train 30 --val 10 --test 10 --mock   # free dry-run

Output goes to data/processed_llm/ (never overwrites data/processed/).

Articles are de-duplicated by a hash of their normalised text. Styles are
cycled deterministically so every split is balanced across the five registers.
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import pandas as pd

from src.common.constants import (
    CSV_COLUMNS,
    DEFAULT_SPLIT_SIZES,
    STYLES,
    TEXT_COLUMN,
)
from src.common.config import llm_config
from src.common.llm_client import LLMClient, LLMError
from src.common.utils import ensure_dir, get_logger, project_root, set_seed
from src.generation.prompts import build_generation_prompt

try:  # config loading is optional
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

LOGGER = get_logger(__name__)


def _norm_hash(text: str) -> str:
    return hashlib.sha1(" ".join(text.lower().split()).encode()).hexdigest()


def generate_split(
    client: LLMClient,
    n: int,
    *,
    rng_seed: int,
    log_every: int = 50,
) -> pd.DataFrame:
    """Generate ``n`` unique labelled articles balanced across styles."""
    import random

    rng = random.Random(rng_seed)
    rows: list[dict] = []
    seen: set[str] = set()
    attempts = 0
    max_attempts = n * 4 + 20

    while len(rows) < n and attempts < max_attempts:
        attempts += 1
        style = STYLES[len(rows) % len(STYLES)]
        system, user, _target = build_generation_prompt(style, rng)
        try:
            obj = client.chat_json(system, user, expected_keys=CSV_COLUMNS)
        except LLMError as exc:
            LOGGER.warning("Generation failed, skipping: %s", exc)
            continue

        article = str(obj[TEXT_COLUMN]).strip()
        if len(article.split()) < 60:  # reject degenerate / too-short outputs
            continue
        h = _norm_hash(article)
        if h in seen:
            continue
        seen.add(h)

        row = {TEXT_COLUMN: article, "style": style}
        for col in CSV_COLUMNS:
            if col != TEXT_COLUMN:
                row[col] = float(obj[col])
        rows.append(row)

        if len(rows) % log_every == 0:
            LOGGER.info("  generated %d / %d", len(rows), n)

    if len(rows) < n:
        LOGGER.warning("Only produced %d / %d after %d attempts", len(rows), n, attempts)
    return pd.DataFrame(rows)


def _load_config(path: str | None) -> dict:
    if not path:
        return {}
    p = Path(path)
    if not p.exists() or yaml is None:
        return {}
    with open(p) as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic financial articles (LLM #1).")
    parser.add_argument("--config", default=str(project_root() / "config.yaml"))
    parser.add_argument("--train", type=int, default=None)
    parser.add_argument("--val", type=int, default=None)
    parser.add_argument("--test", type=int, default=None)
    parser.add_argument("--model", default=None, help="Override generator model.")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--mock", action="store_true", help="Free deterministic dry-run.")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    gen_cfg = cfg.get("generation", {})

    set_seed(args.seed)

    sizes = {
        "train": args.train or gen_cfg.get("train_size", DEFAULT_SPLIT_SIZES["train"]),
        "val": args.val or gen_cfg.get("val_size", DEFAULT_SPLIT_SIZES["val"]),
        "test": args.test or gen_cfg.get("test_size", DEFAULT_SPLIT_SIZES["test"]),
    }
    # Written to a separate folder so the shipped dataset in data/processed
    # (used for the reported results) is never overwritten by accident.
    # Use it downstream with:  python -m src.predict --data-dir data/processed_llm
    out_dir = ensure_dir(args.out_dir or (project_root() / "data" / "processed_llm"))

    client = LLMClient(
        llm_config("generation", mock=args.mock, model=args.model,
                   temperature=args.temperature, config_path=args.config)
    )
    LOGGER.info("Generator model: %s", client.config.model)

    LOGGER.info("Generating splits: %s", sizes)
    for i, (split, n) in enumerate(sizes.items()):
        LOGGER.info("=== Generating %s split (%d articles) ===", split, n)
        t0 = time.time()
        # Distinct seed per split so splits never overlap.
        df = generate_split(client, n, rng_seed=args.seed + 1000 * (i + 1))
        # Persist canonical columns (+ style for EDA), shuffled deterministically.
        df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
        out_path = Path(out_dir) / f"{split}.csv"
        df[CSV_COLUMNS + ["style"]].to_csv(out_path, index=False)
        LOGGER.info(
            "Wrote %d rows to %s (%.1fs)", len(df), out_path, time.time() - t0
        )


if __name__ == "__main__":
    main()
