# Data Card — Synthetic Financial ABSA Corpus

## Summary
A corpus of synthetic financial articles, each labelled with six continuous
aspect-sentiment scores in `[-1, 1]`: revenue, growth, profitability,
management, guidance, risk.

| Split | Articles | Words (min/mean/max) | Unique |
|-------|---------:|----------------------|-------:|
| train | 5,000 | 111 / 171 / 222 | 100% |
| val   | 1,000 | 118 / 171 / 225 | 100% |
| test  | 1,000 | 118 / 170 / 216 | 100% |

Five writing styles are balanced within each split: earnings report, analyst
report, press release, financial news, investor commentary.

## How it was generated (read this before reporting)
The articles were produced **offline, with no external API**, by an AI-authored
procedural generator (`src/generation/article_bank.py` + `generate_local.py`):

1. A correlated latent sentiment **profile** is sampled per article (a shared
   "mood" with per-aspect loadings: revenue/growth/profitability load
   positively, risk inversely), giving realistic correlation structure and full
   coverage of the score range.
2. For each aspect, a sentence is selected from a **model-authored sentence
   bank** indexed by aspect × sentiment bucket (very negative → very positive),
   with numeric magnitudes scaled to sentiment intensity.
3. Sentences are assembled into one of five **style templates** (also
   model-authored), with shuffled ordering, varied connectors, randomized
   company/sector/figures, and added length.
4. The **label** for each aspect is the latent score that drove its sentence
   selection — so labels faithfully reflect the prose.

### What this means
This is **templated assembly of model-authored text**, not one independent LLM
sample per article. The trade-off is deliberate: labels are faithful by
construction and coverage of the sentiment space is balanced and controllable,
at the cost of lower linguistic diversity than free-form LLM text. A
per-article LLM generator is implemented as an alternative
(`src/generation/generate.py`, `gpt-6-luna`, roughly US$2 for 7,000 articles;
writes to `data/processed_llm/`).

The reported scores (LLM #2) were produced blind by an LLM (Claude, zero-shot)
on 30 held-out test articles. The GPT scorer (`src/predict.py`) can score the
full test split for well under US$1.

## Schema
CSV columns: `article, revenue, growth, profitability, management, guidance,
risk, style`. Scores are continuous floats in `[-1, 1]`.

## Known limitations
* Sentences are drawn from a finite (if large) authored bank; vocabulary
  diversity is lower than free-form LLM text.
* Labels are generator-defined ground truth, not human judgements.
* Numbers are plausible but randomly generated, not tied to real filings.

## Regenerate
```bash
python -m src.generation.generate_local --train 5000 --val 1000 --test 1000 --seed 42
```
Deterministic given the seed.
