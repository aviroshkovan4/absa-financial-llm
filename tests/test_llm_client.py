"""The OpenAI client path, tested against a local server with gpt-6-luna rules."""
from __future__ import annotations

import time

import pytest

from src.common.config import llm_config
from src.common.constants import ASPECTS
from src.common.llm_client import LLMClient, LLMError

SYSTEM = "Score the aspects."
USER = "ARTICLE:\nRevenue rose 12% and margins expanded.\nReturn JSON."


def test_config_targets_current_model():
    cfg = llm_config("scoring")
    assert cfg.model == "gpt-6-luna"
    assert cfg.reasoning_effort == "none"
    assert llm_config("generation").model == "gpt-6-luna"


def test_request_shape_accepted_by_gpt6_luna(fake_api):
    client = LLMClient(llm_config("scoring"))
    out = client.chat_json(SYSTEM, USER, expected_keys=ASPECTS)
    assert set(ASPECTS) <= set(out)
    assert all(-1.0 <= out[a] <= 1.0 for a in ASPECTS)
    req = fake_api.requests[0]
    assert "max_tokens" not in req
    assert req["max_completion_tokens"] == 2000
    assert req["reasoning_effort"] == "none"
    assert len(fake_api.requests) == 1  # accepted on the first try


def test_rejected_parameters_are_dropped_and_retried(fake_api):
    fake_api.reject_temperature_always = True
    fake_api.reject_seed = True
    fake_api.reject_response_format = True
    cfg = llm_config("scoring")
    cfg.seed = 7
    out = LLMClient(cfg).chat_json(SYSTEM, USER, expected_keys=ASPECTS)
    assert set(ASPECTS) <= set(out)
    final = fake_api.requests[-1]
    for dropped in ("temperature", "seed", "response_format"):
        assert dropped not in final


def test_reasoning_on_with_temperature_recovers(fake_api):
    cfg = llm_config("scoring")
    cfg.reasoning_effort = "medium"  # temperature is then rejected by the API
    out = LLMClient(cfg).chat_json(SYSTEM, USER, expected_keys=ASPECTS)
    assert set(ASPECTS) <= set(out)
    assert "temperature" not in fake_api.requests[-1]


def test_empty_answer_raises_budget_and_retries(fake_api):
    fake_api.empty_if_budget_below = 3000
    cfg = llm_config("scoring")
    cfg.backoff_base = 0.01
    out = LLMClient(cfg).chat_json(SYSTEM, USER, expected_keys=ASPECTS)
    assert set(ASPECTS) <= set(out)
    assert fake_api.requests[-1]["max_completion_tokens"] == 4000


def test_unknown_model_fails_fast_with_clear_message(fake_api):
    t0 = time.time()
    with pytest.raises(LLMError, match="model name"):
        LLMClient(llm_config("scoring", model="gpt-does-not-exist")).chat_json(
            SYSTEM, USER, expected_keys=ASPECTS)
    assert time.time() - t0 < 5  # no exponential backoff on a permanent error
    assert len(fake_api.requests) == 1


def test_wrong_key_fails_fast(fake_api, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-wrong")
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        LLMClient(llm_config("scoring")).chat_json(SYSTEM, USER, expected_keys=ASPECTS)
    assert len(fake_api.requests) == 1


def test_missing_key_is_an_error_not_silent_mock(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="OPENAI_API_KEY is not set"):
        LLMClient(llm_config("scoring"))


def test_mock_mode_needs_no_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    out = LLMClient(llm_config("scoring", mock=True)).chat_json(SYSTEM, USER, expected_keys=ASPECTS)
    assert set(ASPECTS) <= set(out)
