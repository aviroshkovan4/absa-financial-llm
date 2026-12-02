"""LLM #2 -- aspect-based sentiment scorer.

Exposes a small, model-agnostic interface:

    scorer = LLMScorer(strategy="few_shot", few_shot_examples=train_df, k=4)
    preds  = scorer.predict(list_of_articles)   # -> np.ndarray (N, 6)

Predictions are cached to disk (keyed by article hash + strategy) so reruns and
crashes do not re-spend tokens.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.constants import (
    ASPECTS,
    STRATEGY_FEW_SHOT,
    STRATEGY_ZERO_SHOT,
)
from src.common.llm_client import LLMClient, LLMError
from src.common.utils import ensure_dir, get_logger
from src.models.prompts import build_few_shot_block, build_scoring_prompt

LOGGER = get_logger(__name__)


class LLMScorer:
    """Prompt-based aspect-sentiment predictor."""

    def __init__(
        self,
        strategy: str = STRATEGY_ZERO_SHOT,
        *,
        client: LLMClient | None = None,
        few_shot_examples: pd.DataFrame | None = None,
        k: int = 4,
        seed: int = 42,
        cache_dir: str | Path | None = None,
    ) -> None:
        if strategy not in (STRATEGY_ZERO_SHOT, STRATEGY_FEW_SHOT):
            raise ValueError(f"Unknown strategy: {strategy}")
        self.strategy = strategy
        self.k = k if strategy == STRATEGY_FEW_SHOT else 0
        self.seed = seed
        if client is None:
            from src.common.config import llm_config
            client = LLMClient(llm_config("scoring"))
        self.client = client
        self._few_shot_block = ""
        if strategy == STRATEGY_FEW_SHOT:
            if few_shot_examples is None or len(few_shot_examples) == 0:
                raise ValueError("few_shot strategy requires few_shot_examples")
            self._few_shot_block = build_few_shot_block(
                few_shot_examples, self.k, seed=seed
            )
        self.cache_dir = ensure_dir(cache_dir) if cache_dir else None

    # ------------------------------------------------------------------ #
    def _cache_path(self, article: str) -> Path | None:
        if self.cache_dir is None:
            return None
        key = hashlib.sha1(
            (self.strategy + str(self.k) + article).encode()
        ).hexdigest()
        return Path(self.cache_dir) / f"{key}.json"

    def _score_one(self, article: str) -> dict[str, float]:
        cache = self._cache_path(article)
        if cache is not None and cache.exists():
            return json.loads(cache.read_text())

        system, user = build_scoring_prompt(
            article, few_shot_block=self._few_shot_block
        )
        try:
            obj = self.client.chat_json(system, user, expected_keys=ASPECTS)
        except LLMError as exc:
            LOGGER.warning("Scoring failed, returning zeros: %s", exc)
            obj = {a: 0.0 for a in ASPECTS}

        result = {a: float(obj[a]) for a in ASPECTS}
        if cache is not None:
            cache.write_text(json.dumps(result))
        return result

    # ------------------------------------------------------------------ #
    def predict(self, articles: list[str], log_every: int = 50) -> np.ndarray:
        """Return an ``(N, 6)`` array of predicted scores (aspect order)."""
        preds = np.zeros((len(articles), len(ASPECTS)), dtype=np.float32)
        for i, art in enumerate(articles):
            scores = self._score_one(art)
            preds[i] = [scores[a] for a in ASPECTS]
            if (i + 1) % log_every == 0:
                LOGGER.info("  scored %d / %d", i + 1, len(articles))
        return preds

    def predict_frame(self, df: pd.DataFrame, text_col: str = "article") -> pd.DataFrame:
        """Predict over a dataframe and return predictions as a labelled frame."""
        preds = self.predict(df[text_col].astype(str).tolist())
        return pd.DataFrame(preds, columns=ASPECTS, index=df.index)
