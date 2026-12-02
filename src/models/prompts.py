"""Prompt construction for the aspect-sentiment scorer (LLM #2).

Two strategies are supported (Experiment C):

* **zero_shot** -- instructions only.
* **few_shot**  -- the same instructions plus ``k`` labelled exemplars drawn
  from the *training* split (never the evaluation split, to avoid leakage).
"""
from __future__ import annotations

import json

import pandas as pd

from src.common.constants import ASPECTS, TEXT_COLUMN

SYSTEM_PROMPT = (
    "You are a meticulous financial analyst performing aspect-based sentiment "
    "analysis. Given a financial article you rate the sentiment of six business "
    "aspects on a continuous scale from -1 (very negative) to +1 (very "
    "positive), where 0 is neutral. You respond with a single JSON object only."
)

_ASPECT_DESCRIPTIONS = """Aspects to score:
- revenue: top-line sales performance vs expectations.
- growth: trajectory and momentum (YoY/QoQ, new markets, demand).
- profitability: margins, earnings quality, cost control.
- management: leadership quality, execution, strategy, credibility.
- guidance: forward-looking outlook the company/analysts provide.
- risk: downside factors (debt, litigation, competition, macro, uncertainty).
  NOTE: a POSITIVE risk score means risk is LOW / well-managed (good);
  a NEGATIVE score means risk is HIGH / concerning (bad)."""

_OUTPUT_SPEC = (
    'Respond with ONLY this JSON object (continuous floats, not just round '
    'numbers):\n'
    '{"revenue": <float>, "growth": <float>, "profitability": <float>, '
    '"management": <float>, "guidance": <float>, "risk": <float>}'
)


def _format_exemplar(article: str, scores: dict[str, float]) -> str:
    label = {a: round(float(scores[a]), 3) for a in ASPECTS}
    return (
        f"ARTICLE:\n{article.strip()}\n\n"
        f"SCORES:\n{json.dumps(label)}"
    )


def build_few_shot_block(examples: pd.DataFrame, k: int, seed: int = 0) -> str:
    """Build a few-shot exemplar block from labelled training rows."""
    if k <= 0 or examples is None or len(examples) == 0:
        return ""
    sample = examples.sample(n=min(k, len(examples)), random_state=seed)
    blocks = [
        _format_exemplar(row[TEXT_COLUMN], {a: row[a] for a in ASPECTS})
        for _, row in sample.iterrows()
    ]
    joined = "\n\n---\n\n".join(blocks)
    return (
        "Here are labelled examples. Study how scores map to the text:\n\n"
        f"{joined}\n\n---\n\nNow score the following article.\n\n"
    )


def build_scoring_prompt(
    article: str,
    *,
    few_shot_block: str = "",
) -> tuple[str, str]:
    """Return ``(system, user)`` messages for one scoring call."""
    user = (
        f"{_ASPECT_DESCRIPTIONS}\n\n"
        f"{few_shot_block}"
        f"ARTICLE:\n{article.strip()}\n\n"
        f"{_OUTPUT_SPEC}"
    )
    return SYSTEM_PROMPT, user
