"""Load ``config.yaml`` and build LLM client settings from it.

Every entry point (generator, scorer, experiments) gets its model settings from
here, so changing the model in ``config.yaml`` changes it everywhere.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.common.llm_client import DEFAULT_MODEL, LLMConfig
from src.common.utils import project_root


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Return the parsed config (empty dict if the file is missing)."""
    p = Path(path) if path else project_root() / "config.yaml"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def llm_config(
    role: str,
    *,
    mock: bool = False,
    model: str | None = None,
    temperature: float | None = None,
    config_path: str | Path | None = None,
) -> LLMConfig:
    """LLMConfig for ``role`` ("generation" or "scoring"); args override the file."""
    if role not in ("generation", "scoring"):
        raise ValueError(f"Unknown role: {role}")
    section = load_config(config_path).get(role, {})
    default_temp = 0.8 if role == "generation" else 0.0
    return LLMConfig(
        model=model or section.get("model", DEFAULT_MODEL),
        temperature=temperature if temperature is not None else section.get("temperature", default_temp),
        reasoning_effort=section.get("reasoning_effort", "none"),
        max_completion_tokens=int(section.get("max_completion_tokens", 4000 if role == "generation" else 2000)),
        mock=mock,
    )
