"""Shared fixtures: a fake OpenAI server and an isolated results folder."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.fake_openai import VALID_KEY, FakeOpenAI  # noqa: E402


@pytest.fixture()
def fake_api(monkeypatch, tmp_path):
    """Point the OpenAI SDK at a local fake server with gpt-6-luna rules."""
    server = FakeOpenAI().start()
    monkeypatch.setenv("OPENAI_API_KEY", VALID_KEY)
    monkeypatch.setenv("OPENAI_BASE_URL", server.base_url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setenv("ABSA_RESULTS_DIR", str(tmp_path / "results"))
    yield server
    server.stop()


@pytest.fixture()
def subprocess_env(fake_api, tmp_path):
    """Environment for running the CLI entry points against the fake server."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    return env
