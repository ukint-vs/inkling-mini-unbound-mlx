#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
app=/Applications/oMLX.app/Contents/Resources
profile="$PWD/work/omlx"
if [[ $# == 1 && $1 == key ]]; then
    /usr/bin/plutil -extract auth.api_key raw -n "$profile/settings.json" | /usr/bin/pbcopy
    exit
fi
head=default
if [[ $# == 2 && $1 == --head && ( $2 == default || $2 == serial ) ]]; then
    head=$2
elif [[ $# != 0 ]]; then
    echo 'Usage: bash inkling.sh omlx [key | --head default|serial]' >&2
    exit 2
fi
[[ -x "$app/Python/cpython-3.11/bin/python3.11" ]] || { echo 'Install oMLX.app 0.6.2 in /Applications first.' >&2; exit 2; }
[[ -x .venv/bin/python && -d work/runtime && -f work/q6/manifest.json ]] || {
    echo 'Run bash inkling.sh setup and install the released Prime Q6 adapter first.' >&2; exit 2;
}
mkdir -p "$profile"
chmod 700 "$profile"
exec env -i HOME="$profile" PATH=/usr/bin:/bin:/usr/sbin:/sbin LANG=en_US.UTF-8 \
    OMLX_BASE_PATH="$profile" INKLING_PORT="${INKLING_PORT:-8011}" INKLING_HEAD="$head" \
    PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false \
    PYTHONPATH="$app:$app/Python/framework-mlx-base/lib/python3.11/site-packages" \
    "$app/Python/cpython-3.11/bin/python3.11" local/omlx/serve.py
