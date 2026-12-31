#!/usr/bin/env bash
# One-copy companion for a separate Q6 adapter. No remote evaluation or upload.
set -euo pipefail
export INKLING_CALLER="$PWD"
cd "$(dirname "$0")"
if [[ ${1:-} == help || $# == 0 ]]; then
  echo 'bash inkling.sh setup | build | fetch NAMESPACE/MODEL --weights SHA256 [--revision SHA --manifest SHA256] [--private] | install FOLDER --weights SHA256 --manifest SHA256 | check | ask [--head default|empirical|serial] [--budget N] [--seed N] [TEXT] | omlx [key | --head default|serial]'
  exit 0
fi
case "$1" in setup|build|fetch|install|check|ask|omlx) ;; *) echo 'Run bash inkling.sh help' >&2; exit 2 ;; esac
[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || { echo 'Use native Apple Silicon on macOS.' >&2; exit 2; }
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
for name in ${!LAMQ_@}; do unset "$name"; done
export LAMQ_GLOBAL_KV=fp16 LAMQ_SHARED_LOOP_KV=0
repo="$PWD/work/runtime"
export PYTHONPATH="$repo:$PWD/lab"
if [[ $1 == omlx ]]; then
  shift
  exec bash local/omlx/start.sh "$@"
fi
mkdir -p work
exec 9>>work/project.lock
py=.venv/bin/python
[[ -x $py ]] || py=${PYTHON:-python3.12}
"$py" -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)' || {
  echo 'Cannot lock this checkout. Unload Inkling in oMLX or wait for the active command.' >&2
  exit 2
}
if [[ $1 == setup ]]; then
  if [[ ! -e .venv ]]; then "${PYTHON:-python3.12}" -m venv .venv; fi
  source .venv/bin/activate
  python -c 'import platform,sys; assert sys.version_info[:2]==(3,12) and platform.machine()=="arm64"'
  rev=6d20b8939557bb0fba8fbeffd49f2e03d78d960b
  if [[ ! -e "$repo" ]]; then
    git init -q "$repo"
    git -C "$repo" remote add origin https://github.com/ShinMegamiBoson/lookatmyquant.git
  fi
  [[ "$(git -C "$repo" remote get-url origin)" == https://github.com/ShinMegamiBoson/lookatmyquant.git ]] || exit 2
  if ! git -C "$repo" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$repo" fetch --no-tags --depth=1 origin "$rev"
    git -C "$repo" switch --detach "$rev"
  fi
  python -c 'from shortlist_checkout import prepare,ROOT,PATCH,ADAPTER; d=ROOT/"work/runtime"; prepare(d,d,[PATCH,ADAPTER])'
  python -m pip install -r requirements-inference.txt -e "$repo"
  python -m pip check
  python -c 'import mlx.core as mx; import inkling; assert mx.metal.is_available(); print(mx.device_info())'
  python lab/fetch.py base dspark
  exit 0
fi
[[ -f .venv/bin/activate && -d "$repo" ]] || { echo 'Run bash inkling.sh setup first.' >&2; exit 2; }
source .venv/bin/activate
case "$1" in
  build)
    [[ ! -e work/q6 && ! -e work/candidate ]] || { echo 'Keep existing adapters and use a fresh checkout for a rebuild.' >&2; exit 2; }
    python lab/fetch.py source
    python lab/compact.py build
    python lab/compact.py verify
    python lab/q6.py
    python lab/inkling.py check ;;
  fetch) python lab/inkling.py "$@" ;;
  *) export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
     python lab/inkling.py "$@" ;;
esac
