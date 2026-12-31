#!/usr/bin/env bash
# From any working directory. This owns only the checkout inside work/ and its loopback server.
set -euo pipefail
cd "$(dirname "$0")/.."
op=${1:-help}
profile=${2:-screen}
seed=${3:-41}
case "$op" in setup|run|review|report|status|counts) ;; *)
  echo 'Usage: bash local/m4.sh setup | counts | {run|status|review|report} {probe|screen|study|full} [seed]' >&2
  exit 2 ;; esac
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  echo 'Run on your M4 Max in a native arm64 terminal.' >&2
  exit 2
fi
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
# Discard inherited runtime tuning in this shell only, leaving the user's environment untouched.
for name in ${!LAMQ_@}; do unset "$name"; done
export LAMQ_GLOBAL_KV=fp16 LAMQ_SHARED_LOOP_KV=0
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
if [[ "$op" == setup ]]; then
  xcrun --find clang
  git --version
  df -h .
  if [[ -f work/shortlist-environment.json ]]; then
    echo 'Reusing the verified shortlist setup. Rechecking environment and hashes.'
    PYTHONPATH="$PWD/work/dspark-runtime:$PWD/lab" .venv/bin/python lab/shortlist_run.py prepare
  else
    bash local/start.sh verify
  fi
fi
source .venv/bin/activate
export PYTHONPATH="$PWD/work/lookatmyquant:$PWD/lab"
if [[ "$op" == setup ]]; then
  python -c 'from long_run import hardware; print(hardware())'
  python lab/q6.py
  python lab/fetch.py dspark
  if ! command -v cmake >/dev/null; then python -m pip install 'cmake==3.31.6'; fi
  cmake --version
  repo=work/llama.cpp
  rev=$(python -c 'from long_runtime import LLAMA_REV;print(LLAMA_REV)')
  if [[ ! -e "$repo" ]]; then
    git init -q "$repo"
    git -C "$repo" remote add origin https://github.com/ggml-org/llama.cpp.git
  fi
  [[ "$(git -C "$repo" remote get-url origin)" == "https://github.com/ggml-org/llama.cpp.git" ]] || { echo "Unexpected llama.cpp remote";exit 2; }
  if ! git -C "$repo" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$repo" fetch --no-tags --depth=1 origin "$rev"
    git -C "$repo" switch --detach "$rev"
  fi
  [[ "$(git -C "$repo" rev-parse HEAD)" == "$rev" ]] && git -C "$repo" diff --quiet HEAD || { echo "Preserve changed llama.cpp and use a fresh handoff directory."; exit 2; }
  cmake -S "$repo" -B work/llama-build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \
    -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_OPENSSL=OFF
  cmake --build work/llama-build --config Release --parallel 6 --target llama-server
  work/llama-build/bin/llama-server --version
  python lab/fetch.py official
  export LOCKED_DATA="$PWD/work/datasets"
  python -m pytest -q tests/test_long.py
  python lab/long_run.py preflight
  python lab/long_run.py counts
  exit 0
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "$op" in
  run)
    caffeinate -i python lab/long_run.py grid "$profile" "$seed"
    python lab/long_report.py report "$profile" "$seed"
    ;;
  counts) python lab/long_run.py counts ;;
  status|review|report) python lab/long_report.py "$op" "$profile" "$seed" ;;
esac
