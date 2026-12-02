#!/usr/bin/env bash
# End-to-end pipeline.
#
# Data generation is OFFLINE (no API, no cost). Only the scorer (LLM #2) uses
# the OpenAI API. Pass --mock to make scoring/eval free for a full dry-run.
#
#   bash scripts/run_all.sh --mock                  # everything free
#   OPENAI_API_KEY=sk-... bash scripts/run_all.sh   # real LLM scoring (~US$1)
set -euo pipefail
cd "$(dirname "$0")/.."

MOCK=""
TRAIN=5000; VAL=1000; TEST=1000
if [[ "${1:-}" == "--mock" ]]; then
  MOCK="--mock"
  # Dry-run outputs go to a separate folder so they can never overwrite the
  # real results in results/.
  export ABSA_RESULTS_DIR="results_mock"
  echo ">> Scoring in MOCK mode (no API calls). Outputs -> results_mock/"
fi

echo ">> [1/5] Generating data (LLM #1, offline)"
python -m src.generation.generate_local --train $TRAIN --val $VAL --test $TEST

echo ">> [2/5] EDA"
python -m src.eda --split train

echo ">> [3/5] Scoring test set (LLM #2): zero-shot + few-shot"
python -m src.predict --split test --strategy zero_shot $MOCK
python -m src.predict --split test --strategy few_shot --k 4 $MOCK

echo ">> [4/5] Evaluation (tables + figures)"
python -m src.evaluate --auto

echo ">> [5/5] Experiments A / B / C"
python -m experiments.exp_a_synthetic_only $MOCK
python -m experiments.exp_b_dataset_sizes $MOCK
python -m experiments.exp_c_prompting --k-sweep 1 2 4 $MOCK

echo ">> Done. See ${ABSA_RESULTS_DIR:-results}/figures, /tables, /metrics."
