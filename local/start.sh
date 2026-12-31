#!/usr/bin/env bash
# No push, upload, system installs, cache deletion or global configuration changes.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-verify}
case "$mode" in setup|verify) ;; *) echo "Usage: bash local/start.sh [setup|verify]" >&2; exit 2;; esac
if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
  echo "Use a native arm64 terminal on an Apple Silicon Mac." >&2
  exit 2
fi
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
rev=6d20b8939557bb0fba8fbeffd49f2e03d78d960b
patchfile="$PWD/open-source/inkling-expert-lora-v2.patch"
repo="$PWD/work/lookatmyquant"
mkdir -p work results/local
if [[ ! -e "$repo" ]]; then
  git clone --filter=blob:none --no-checkout https://github.com/ShinMegamiBoson/lookatmyquant.git "$repo"
  git -C "$repo" switch -c inkling-expert-lora "$rev"
fi
if [[ $(git -C "$repo" rev-parse HEAD) != "$rev" ]]; then
  echo "Unexpected checkout. Preserve your branch and use a fresh handoff directory." >&2; exit 2
fi
if git -C "$repo" apply --reverse --check "$patchfile" 2>/dev/null; then
  echo 'Patch already present.'
else
  git -C "$repo" diff --quiet && git -C "$repo" diff --cached --quiet || { echo "Checkout contains edits. Stopping before apply." >&2; exit 2; }
  git -C "$repo" apply --check "$patchfile"
  git -C "$repo" apply "$patchfile"
fi
git -C "$repo" diff --check
if [[ ! -e .venv ]]; then "${PYTHON:-python3.12}" -m venv .venv; fi
source .venv/bin/activate
python -c 'import sys,platform; assert sys.version_info[:2]==(3,12) and platform.machine()=="arm64"'
python -m pip install -r requirements.txt -e "$repo"
python -m pip check
export PYTHONPATH="$repo:$PWD/lab"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -c 'import mlx.core as mx; from runtime_mlx.inkling.expert_lora import ExpertLoRA; assert mx.metal.is_available(); print(mx.device_info())'
python -m pytest -q tests
if [[ "$mode" == setup ]]; then exit 0; fi
python lab/fetch.py base source
export LAMQ_TEST_INKLING_BASE="$(python -c 'from fetch import locate;print(locate("work","base"))')"
export LAMQ_TEST_INKLING_ADAPTERS="$(python -c 'from compact import raw_paths,locate,json;print(json.dumps(list(map(str,raw_paths(locate("work","source"))))))')"
run=results/local/verify-$(date -u '+%Y%m%dT%H%M%SZ')
mkdir "$run"
python -m pip freeze > "$run/environment-local-only.txt"
python -m pytest -q -rs "$repo/runtime_mlx/test_inkling_expert_lora.py" \
    "$repo/runtime_mlx/test_lora_mlx.py::test_inkling_projections_and_aliases" --junitxml="$run/metal.xml"
python - "$run/metal.xml" <<'PY'
import sys,xml.etree.ElementTree as ET
cases=list(ET.parse(sys.argv[1]).iter('testcase'))
if len(cases)<22 or any(any(r.tag in ('failure','skipped','error') for r in case) for case in cases):
    raise SystemExit("Expected 20 expert tests and two projection tests with no skips. Inspect metal.xml.")
PY
if [[ ! -e work/candidate ]]; then python lab/compact.py build | tee "$run/build.txt"; fi
python lab/compact.py verify | tee "$run/size.json"
python lab/study.py parity --out "$run/parity.jsonl"
python lab/tasks.py
LOCKED_DATA="$PWD/work/datasets" python -m pytest -q tests -k "test_data or test_article"
python lab/run.py compact smoke --out "$run/smoke.jsonl"
python lab/score.py "$run/smoke.jsonl"
echo "Verified in $run. Inspect the six final answers for template and stop handling."
