"""Unified LLM client used by both the generator (LLM #1) and scorer (LLM #2).

Design goals
------------
* **One code path** for generation and scoring -- both request a JSON object
  with a known set of keys, so a single ``chat_json`` method serves both.
* **Production robustness** -- exponential-backoff retries, strict JSON
  extraction (tolerant of code fences / prose), and schema validation.
* **Free dry-run** -- if ``mock=True`` the client returns *deterministic*
  synthetic JSON. Without ``mock`` and without ``OPENAI_API_KEY`` it raises a
  clear error instead of silently faking results. This lets the full pipeline be smoke-tested with zero API cost. The
  mock backend is **not** a data source for real experiments; it exists only to
  validate plumbing and let you dry-run before spending tokens.

The ``openai`` package is imported lazily inside the real backend so that
dry-runs and tests need no network access or SDK install.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass
from typing import Any

from src.common.constants import ASPECTS, SCORE_MAX, SCORE_MIN, TEXT_COLUMN
from src.common.utils import get_logger

LOGGER = get_logger(__name__)

# A tiny finance lexicon so the *mock scorer* produces signal-bearing scores
# (i.e. dry-run metrics are non-degenerate). Real scoring never uses this.
_POS_WORDS = {
    "beat", "growth", "record", "surge", "strong", "robust", "raised",
    "outperform", "expansion", "profit", "margin", "upgrade", "accelerate",
    "exceeded", "momentum", "improving", "resilient", "confident",
}
_NEG_WORDS = {
    "miss", "decline", "weak", "loss", "cut", "downgrade", "headwind",
    "slowdown", "contraction", "litigation", "impairment", "warning",
    "concern", "deteriorate", "pressure", "uncertainty", "shortfall",
}


DEFAULT_MODEL = "gpt-6-luna"

# Parameter names the client may drop if a model rejects them (HTTP 400).
_DROPPABLE = ("temperature", "seed", "response_format", "reasoning_effort")


@dataclass
class LLMConfig:
    """Configuration for an :class:`LLMClient`.

    Defaults target ``gpt-6-luna`` (a reasoning model): the output budget is
    sent as ``max_completion_tokens`` and reasoning is switched off
    (``reasoning_effort="none"``), which is the setting under which the model
    accepts ``temperature``. Any parameter a model still rejects is dropped
    automatically and the request is retried (see ``_real_response``).
    """

    model: str = DEFAULT_MODEL
    temperature: float | None = 0.7
    max_completion_tokens: int = 4000
    reasoning_effort: str | None = "none"
    max_retries: int = 5
    backoff_base: float = 2.0
    request_timeout: float = 120.0
    mock: bool = False
    allow_mock_fallback: bool = False  # never fake results silently
    seed: int | None = None


class LLMError(RuntimeError):
    """Raised when the LLM call fails after all retries."""


class LLMClient:
    """Thin wrapper over the OpenAI Chat Completions API with a mock backend."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self._api_key = os.environ.get("OPENAI_API_KEY")
        self._use_mock = self.config.mock or (
            self._api_key is None and self.config.allow_mock_fallback
        )
        if not self._use_mock and not self._api_key:
            raise LLMError(
                "OPENAI_API_KEY is not set. Export your key "
                "(export OPENAI_API_KEY=sk-...) or pass --mock for a free dry-run."
            )
        if self._use_mock:
            LOGGER.warning(
                "LLMClient running in MOCK mode (deterministic, no API calls). "
                "Use a real OPENAI_API_KEY for genuine results."
            )
        self._client = None  # lazily constructed real SDK client

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def chat_json(
        self,
        system: str,
        user: str,
        expected_keys: list[str],
        *,
        numeric_keys: list[str] | None = None,
    ) -> dict[str, Any]:
        """Return a validated JSON object with ``expected_keys``.

        Parameters
        ----------
        system, user:
            The system and user message contents.
        expected_keys:
            Keys that must be present in the returned object.
        numeric_keys:
            Subset of keys whose values are clamped to ``[SCORE_MIN, SCORE_MAX]``
            and validated as floats. Defaults to the aspect keys present.
        """
        numeric_keys = numeric_keys or [k for k in expected_keys if k in ASPECTS]

        if self._use_mock:
            obj = self._mock_response(system, user, expected_keys, numeric_keys)
        else:
            obj = self._real_response(system, user)

        self._validate(obj, expected_keys, numeric_keys)
        return obj

    # ------------------------------------------------------------------ #
    # Real backend
    # ------------------------------------------------------------------ #
    def _ensure_client(self):
        if self._client is None:
            try:
                from openai import OpenAI  # lazy import
            except ImportError as exc:  # pragma: no cover - env dependent
                raise LLMError(
                    "openai package not installed. `pip install openai` or run "
                    "with mock=True for a dry-run."
                ) from exc
            # OPENAI_BASE_URL (if set) is honoured by the SDK itself.
            self._client = OpenAI(api_key=self._api_key, timeout=self.config.request_timeout,
                                  max_retries=0)  # retries are handled here
        return self._client

    def _build_request(self, system: str, user: str) -> dict[str, Any]:
        kwargs: dict[str, Any] = dict(
            model=self.config.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_completion_tokens=self.config.max_completion_tokens,
            response_format={"type": "json_object"},
        )
        if self.config.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.config.reasoning_effort
        if self.config.temperature is not None:
            kwargs["temperature"] = self.config.temperature
        if self.config.seed is not None:
            kwargs["seed"] = self.config.seed
        return kwargs

    @staticmethod
    def _rejected_param(message: str, kwargs: dict[str, Any]) -> str | None:
        """Name of the request parameter an HTTP 400 complains about, if any."""
        msg = message.lower()
        unsupported = any(w in msg for w in ("unsupported", "not supported", "unrecognized", "unknown parameter"))
        if not unsupported:
            return None  # e.g. a context-length error: not a parameter problem
        if "max_completion_tokens" in msg and "max_completion_tokens" in kwargs:
            return "max_completion_tokens"
        # Checked in priority order: dropping temperature is preferred over
        # dropping reasoning_effort when an error mentions both.
        for name in _DROPPABLE:
            if name in kwargs and name in msg:
                return name
        return None

    def _real_response(self, system: str, user: str) -> dict[str, Any]:
        import openai  # lazy import (dry-runs need no SDK)

        client = self._ensure_client()
        kwargs = self._build_request(system, user)
        last_err: Exception | None = None
        attempt = 0
        adaptations = 0
        while attempt < self.config.max_retries:
            try:
                resp = client.chat.completions.create(**kwargs)
                choice = resp.choices[0]
                content = (choice.message.content or "").strip()
                if not content:
                    # Reasoning models can spend the whole budget on hidden
                    # reasoning and return an empty answer with HTTP 200.
                    if getattr(choice, "finish_reason", None) == "length":
                        kwargs["max_completion_tokens"] = kwargs.get(
                            "max_completion_tokens", self.config.max_completion_tokens) * 2
                        raise LLMError("empty answer (token budget exhausted); "
                                       f"raising budget to {kwargs['max_completion_tokens']}")
                    raise LLMError("empty answer from model")
                return self._extract_json(content)
            except openai.BadRequestError as exc:
                # A parameter this model does not support: adapt and retry now.
                name = self._rejected_param(str(exc), kwargs)
                if name is None or adaptations >= 6:
                    raise LLMError(f"Request rejected by the API: {exc}") from exc
                adaptations += 1
                if name == "max_completion_tokens":  # older models
                    kwargs["max_tokens"] = kwargs.pop("max_completion_tokens")
                else:
                    kwargs.pop(name)
                LOGGER.warning("Model %s rejected '%s'; retrying without it.",
                               self.config.model, name)
                continue
            except (openai.AuthenticationError, openai.PermissionDeniedError,
                    openai.NotFoundError) as exc:
                # Wrong key or model name: retrying cannot help.
                raise LLMError(
                    f"{type(exc).__name__}: {exc}. Check OPENAI_API_KEY and the "
                    f"model name in config.yaml ('{self.config.model}')."
                ) from exc
            except Exception as exc:  # noqa: BLE001 - transient: rate limit, network, bad JSON
                last_err = exc
                attempt += 1
                if attempt >= self.config.max_retries:
                    break
                wait = self.config.backoff_base ** attempt
                LOGGER.warning(
                    "LLM call failed (attempt %d/%d): %s -- retrying in %.1fs",
                    attempt, self.config.max_retries, exc, wait,
                )
                time.sleep(wait)
        raise LLMError(f"LLM call failed after {self.config.max_retries} attempts: {last_err}")

    # ------------------------------------------------------------------ #
    # Mock backend (deterministic, free)
    # ------------------------------------------------------------------ #
    def _mock_response(
        self,
        system: str,
        user: str,
        expected_keys: list[str],
        numeric_keys: list[str],
    ) -> dict[str, Any]:
        rng = random.Random(self._hash(system + "||" + user))
        obj: dict[str, Any] = {}

        if TEXT_COLUMN in expected_keys:
            # Generation request: synthesise correlated scores + a stub article.
            scores = self._sample_correlated(rng)
            obj[TEXT_COLUMN] = self._stub_article(rng, scores)
            for k in numeric_keys:
                obj[k] = scores.get(k, round(rng.uniform(-1, 1), 3))
        else:
            # Scoring request: derive scores from lexical signal in the article
            # so dry-run predictions correlate (weakly) with content.
            base = self._lexical_score(user)
            for k in numeric_keys:
                jitter = rng.uniform(-0.25, 0.25)
                obj[k] = round(_clamp(base + jitter), 3)
        # Fill any remaining non-numeric expected keys defensively.
        for k in expected_keys:
            obj.setdefault(k, 0.0)
        return obj

    @staticmethod
    def _sample_correlated(rng: random.Random) -> dict[str, float]:
        """Sample six loosely-correlated aspect scores in [-1, 1]."""
        mood = rng.gauss(0, 0.45)  # shared latent sentiment
        out = {}
        loadings = {
            "revenue": 0.8, "growth": 0.7, "profitability": 0.6,
            "management": 0.4, "guidance": 0.6, "risk": -0.5,
        }
        for a, w in loadings.items():
            out[a] = round(_clamp(w * mood + rng.gauss(0, 0.35)), 3)
        return out

    @staticmethod
    def _stub_article(rng: random.Random, scores: dict[str, float]) -> str:
        tone = "strong" if scores["revenue"] > 0 else "soft"
        return (
            f"[DRY-RUN STUB] The company reported {tone} quarterly results. "
            f"Revenue trends and growth were discussed alongside profitability, "
            f"management commentary, forward guidance and key risks. "
            f"This placeholder text exists only to validate the pipeline; replace "
            f"with real LLM output by setting OPENAI_API_KEY. "
            + " ".join(["Lorem ipsum financial narrative."] * rng.randint(3, 9))
        )

    @staticmethod
    def _lexical_score(text: str) -> float:
        toks = re.findall(r"[a-zA-Z]+", text.lower())
        pos = sum(t in _POS_WORDS for t in toks)
        neg = sum(t in _NEG_WORDS for t in toks)
        if pos + neg == 0:
            return 0.0
        return _clamp((pos - neg) / (pos + neg))

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _hash(s: str) -> int:
        return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16) % (2**32)

    @staticmethod
    def _extract_json(content: str) -> dict[str, Any]:
        """Parse JSON, tolerating code fences or surrounding prose."""
        content = content.strip()
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass
        # Strip markdown fences.
        fenced = re.sub(r"^```(?:json)?|```$", "", content, flags=re.MULTILINE).strip()
        try:
            return json.loads(fenced)
        except json.JSONDecodeError:
            pass
        # Grab the first balanced {...} block.
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise LLMError(f"Could not parse JSON from response: {content[:200]!r}")

    @staticmethod
    def _validate(obj: dict, expected_keys: list[str], numeric_keys: list[str]) -> None:
        missing = [k for k in expected_keys if k not in obj]
        if missing:
            raise LLMError(f"Response missing keys {missing}: {obj}")
        for k in numeric_keys:
            try:
                v = float(obj[k])
            except (TypeError, ValueError) as exc:
                raise LLMError(f"Non-numeric value for {k!r}: {obj[k]!r}") from exc
            obj[k] = _clamp(v)


def _clamp(x: float, lo: float = SCORE_MIN, hi: float = SCORE_MAX) -> float:
    return max(lo, min(hi, float(x)))
