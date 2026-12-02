"""Prompt construction for the article generator (LLM #1).

Each article is produced in one of five styles and is *steered* toward a sampled
sentiment profile so the dataset spans the full score space (otherwise an LLM
tends to produce mostly neutral-to-positive coverage). The model is asked to
write the article first and then return the six scores **reflecting what it
actually wrote** -- those returned scores become the supervised labels.
"""
from __future__ import annotations

import random

from src.common.constants import ASPECTS, STYLES

# Short instruction describing each register so the LLM varies form & voice.
STYLE_GUIDE: dict[str, str] = {
    "earnings_report": (
        "a formal quarterly EARNINGS REPORT written by the company, with "
        "headline figures, segment results and a CFO-style outlook section"
    ),
    "analyst_report": (
        "a sell-side ANALYST REPORT with a rating, price target rationale, "
        "and a balanced bull/bear discussion"
    ),
    "press_release": (
        "a corporate PRESS RELEASE announcing results, upbeat but factual, "
        "with an executive quote"
    ),
    "financial_news": (
        "a third-person FINANCIAL NEWS ARTICLE (Reuters/Bloomberg style) "
        "summarising the company's quarter and market reaction"
    ),
    "investor_commentary": (
        "first-person INVESTOR COMMENTARY / blog post giving an opinionated "
        "take on the company's prospects"
    ),
}

# Buckets used to translate a sampled target score into prose guidance.
_BUCKETS = [
    (-1.01, -0.6, "strongly negative"),
    (-0.6, -0.2, "moderately negative"),
    (-0.2, 0.2, "roughly neutral / mixed"),
    (0.2, 0.6, "moderately positive"),
    (0.6, 1.01, "strongly positive"),
]


def _bucket(score: float) -> str:
    for lo, hi, label in _BUCKETS:
        if lo <= score < hi:
            return label
    return "roughly neutral / mixed"


def sample_target_profile(rng: random.Random) -> dict[str, float]:
    """Sample a loosely-correlated target sentiment profile in [-1, 1].

    A shared latent 'mood' plus per-aspect noise yields realistic correlation
    structure (e.g. revenue and growth tend to move together; risk inversely).
    """
    mood = rng.gauss(0.0, 0.5)
    loadings = {
        "revenue": 0.8, "growth": 0.75, "profitability": 0.6,
        "management": 0.4, "guidance": 0.65, "risk": -0.55,
    }
    profile = {}
    for a in ASPECTS:
        val = loadings[a] * mood + rng.gauss(0.0, 0.4)
        profile[a] = max(-1.0, min(1.0, round(val, 3)))
    return profile


SYSTEM_PROMPT = (
    "You are a financial writer who produces realistic, varied financial "
    "documents and labels their sentiment across specific business aspects. "
    "You always respond with a single valid JSON object and nothing else."
)


def build_generation_prompt(style: str, rng: random.Random) -> tuple[str, str, dict]:
    """Return ``(system, user, target_profile)`` for one generation call."""
    if style not in STYLES:
        raise ValueError(f"Unknown style: {style}")
    target = sample_target_profile(rng)
    tone_lines = "\n".join(
        f"  - {a}: aim for a {_bucket(target[a])} tone" for a in ASPECTS
    )
    user = f"""Write {STYLE_GUIDE[style]} about a fictional publicly-traded company.

Requirements:
- 180-320 words of realistic financial language. Invent plausible figures.
- The article MUST contain concrete information about ALL of these aspects:
  revenue, growth, profitability, management, guidance, and risk.
- Steer the sentiment of each aspect approximately as follows:
{tone_lines}
- Do NOT mention these instructions, the target tones, or the word "aspect".

After writing, assign a sentiment score in [-1, 1] to each aspect, reflecting
the tone of the article you actually wrote (-1 very negative, 0 neutral,
+1 very positive). Scores should be continuous (e.g. 0.35, -0.7), not just
round numbers.

Respond with ONLY this JSON object:
{{"article": "<the article text>",
  "revenue": <float>, "growth": <float>, "profitability": <float>,
  "management": <float>, "guidance": <float>, "risk": <float>}}"""
    return SYSTEM_PROMPT, user, target
