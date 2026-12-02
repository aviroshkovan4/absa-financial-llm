"""End-to-end: the CLI entry points against the fake API, plus data and metrics."""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.constants import ASPECTS, CSV_COLUMNS
from src.evaluation.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]


def _run(args: list[str], env: dict) -> subprocess.CompletedProcess:
    proc = subprocess.run([sys.executable, *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return proc


def test_scoring_and_evaluation_end_to_end(subprocess_env, fake_api, tmp_path):
    res = Path(subprocess_env["ABSA_RESULTS_DIR"])
    _run(["-m", "src.predict", "--split", "test", "--strategy", "zero_shot", "--limit", "6"], subprocess_env)
    _run(["-m", "src.predict", "--split", "test", "--strategy", "few_shot", "--k", "2", "--limit", "6"],
         subprocess_env)
    _run(["-m", "src.evaluate", "--auto"], subprocess_env)
    table = pd.read_csv(res / "tables" / "model_comparison.csv")
    assert set(table["model"]) == {"zero_shot", "few_shot_k2"}
    assert (table["n"] == 6).all()
    for fig in ("results_scatter_zero_shot.png", "results_aspect_heatmap_MAE.png"):
        assert (res / "figures" / fig).exists()
    assert all(r["model"] == "gpt-6-luna" for r in fake_api.requests)
    assert all("max_tokens" not in r for r in fake_api.requests)


def test_experiment_c_runs(subprocess_env):
    _run(["-m", "experiments.exp_c_prompting", "--limit", "4", "--k-sweep", "1", "2"], subprocess_env)
    out = Path(subprocess_env["ABSA_RESULTS_DIR"]) / "tables" / "experiment_c_prompting.csv"
    assert len(pd.read_csv(out)) == 3


def test_api_generator_writes_separate_folder(subprocess_env, tmp_path):
    out_dir = tmp_path / "gen"
    _run(["-m", "src.generation.generate", "--train", "5", "--val", "2", "--test", "2",
          "--out-dir", str(out_dir)], subprocess_env)
    df = pd.read_csv(out_dir / "train.csv")
    assert len(df) == 5 and list(df.columns[:7]) == CSV_COLUMNS
    # default destination must never be the shipped dataset folder
    src = (ROOT / "src" / "generation" / "generate.py").read_text()
    assert '"processed_llm"' in src


def test_shipped_dataset_is_valid():
    sizes = {"train": 5000, "val": 1000, "test": 1000}
    seen = set()
    for split, n in sizes.items():
        df = pd.read_csv(ROOT / "data" / "processed" / f"{split}.csv")
        assert len(df) == n
        assert list(df.columns[:7]) == CSV_COLUMNS
        assert df[ASPECTS].abs().max().max() <= 1.0
        assert df["article"].is_unique
        seen |= set(df["article"])
    assert len(seen) == sum(sizes.values())  # no article shared between splits


def test_offline_generator_reproduces_shipped_data(tmp_path):
    _run(["-m", "src.generation.generate_local", "--out-dir", str(tmp_path)],
         {"PATH": "", "PYTHONPATH": str(ROOT)})
    for split in ("train", "val", "test"):
        a = hashlib.sha256((tmp_path / f"{split}.csv").read_bytes()).hexdigest()
        b = hashlib.sha256((ROOT / "data" / "processed" / f"{split}.csv").read_bytes()).hexdigest()
        assert a == b, f"{split}.csv differs"


def test_reported_results_match_predictions():
    df = pd.read_csv(ROOT / "results" / "predictions" / "pred_test_claude_selfscored.csv")
    pa, macro = evaluate(df[ASPECTS].to_numpy(), df[[f"pred_{a}" for a in ASPECTS]].to_numpy())
    assert len(df) == 30
    assert round(macro["avg_MAE"], 3) == 0.121
    assert round(macro["avg_RMSE"], 3) == 0.153
    assert round(macro["avg_R2"], 2) == 0.85
    expected_mae = {"revenue": 0.109, "growth": 0.113, "profitability": 0.097,
                    "management": 0.140, "guidance": 0.104, "risk": 0.160}
    for a, v in expected_mae.items():
        assert round(pa.loc[a, "MAE"], 3) == v, a
    assert round(float(np.abs(df[ASPECTS].to_numpy()).mean()), 2) == 0.34  # predict-0 baseline


def test_metrics_on_known_values():
    y = np.array([[0.5] * 6, [-0.5] * 6])
    pa, macro = evaluate(y, y)
    assert macro["avg_MAE"] == 0 and macro["avg_R2"] == 1
    pa, macro = evaluate(y, y + 0.1)
    assert abs(macro["avg_MAE"] - 0.1) < 1e-9
