#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
op=${1:-help}
model=${2:-q6}
stage=${3:-bench}
case "$op" in setup|probe|bench|audit|review|report|status) ;;
  *) echo 'Usage: bash local/shortlist.sh setup | {probe|bench|audit|review|status|report} [q6|q8|v21] [probe|bench|audit]' >&2; exit 2;;
esac
case "$model" in q6|q8|v21);; *) echo "Unsupported model"; exit 2;; esac
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  echo "Native Apple Silicon required for this benchmark." >&2
  exit 2
fi
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
for name in ${!LAMQ_@}; do unset "$name"; done
export LAMQ_GLOBAL_KV=fp16 LAMQ_SHARED_LOOP_KV=0
if [[ "$op" == setup ]];then
  git --version
  bash local/start.sh verify
fi
source .venv/bin/activate
pr="$PWD/work/dspark-pr"
run="$PWD/work/dspark-runtime"
if [[ "$op" == setup ]];then
  python lab/shortlist_checkout.py
  git -C "$PWD/work/adapter-pr" diff --cached --check
  export PYTHONPATH="$pr:$PWD/lab"
  python -c 'from pathlib import Path;import runtime_mlx.inkling.generate as m;assert Path(m.__file__).resolve().is_relative_to(Path("work/dspark-pr").resolve())'
  python -m pytest -q "$pr/runtime_mlx/test_inkling_sampling_shortlist.py"
  git -C "$pr" diff --cached --check
fi
export PYTHONPATH="$run:$PWD/lab"
if [[ "$op" == setup ]];then
  python lab/fetch.py dspark
  mkdir -p results/local/shortlist
  python lab/verify_shortlist.py | tee results/local/shortlist/sparse-check.json
  python lab/q6.py
  export LOCKED_DATA="$PWD/work/datasets"
  python -m pytest -q tests "$run/runtime_mlx/test_inkling_sampling_shortlist.py"
  python lab/shortlist_run.py prepare
  exit 0
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "$op" in
  probe|bench|audit)
    caffeinate -i python lab/shortlist_run.py grid "$op" "$model"
    python lab/shortlist_report.py report "$op" "$model";;
  review) python lab/shortlist_report.py review audit "$model";;
  status|report) python lab/shortlist_report.py "$op" "$stage" "$model";;
esac
