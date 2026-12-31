#!/usr/bin/env bash
# Run on a clean, dedicated build host with two idle 48 GB GPUs.
set -euo pipefail
case ${1:-} in
    --help|-h|help)
        echo 'Usage: deploy.sh WORK_DIRECTORY [SNAPSHOT_DIRECTORY]'
        echo 'Build and sign LA15, then serve on two GPUs. Use a fresh NEMO_STATE.'
        exit 0 ;;
esac
umask 077
profile=$(cd "$(dirname "$0")/.." && pwd)
export NEMO_STATE=${NEMO_STATE:-"$HOME/.local/share/flare-nemochonk"}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
work=${1:?usage: deploy.sh WORK_DIRECTORY [SNAPSHOT_DIRECTORY]}
[[ $# -le 2 ]] || exit 2
snapshot=""
if [[ $# == 2 ]]; then
    snapshot=$(cd "$2" && pwd -P)
fi
mkdir -p "$work"
work=$(cd "$work" && pwd)
[[ ! -e "$NEMO_STATE/config.toml" && ! -e "$NEMO_STATE/production" && ! -e "$NEMO_STATE/la15" &&
   ! -e "$NEMO_STATE/development-signing-key.pem" && ! -e "$NEMO_STATE/development-publisher.json" ]] ||
    { echo 'Existing state detected. Use the individual steps or select a fresh NEMO_STATE.' >&2; exit 1; }
"$profile/scripts/setup_env.sh" "$work"
source "$work/venv/bin/activate"
export PATH="$work/target/release:$PATH"
"$profile/nemo.sh" init
if [[ -n "$snapshot" ]]; then
    "$profile/nemo.sh" attach "$snapshot"
else
    revision=9cd610c3f4de49ebdaed5ca745acee74757713d6
    hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --revision "$revision" --cache-dir "$NEMO_STATE/hub"
fi
"$profile/nemo.sh" export
mapfile -d '' -t cores < <(find "$NEMO_STATE/cores" -name model.safetensors -print0)
if (( ${#cores[@]} != 1 )); then
    echo 'Expected one base model.safetensors. Select a core directory and run build_production.sh manually.' >&2
    exit 1
fi
"$profile/scripts/build_production.sh" "$work" "$(dirname "${cores[0]}")" "$NEMO_STATE/production"
"$profile/scripts/upgrade_la15.sh" "$work" "$NEMO_STATE/production/multiD2" "$NEMO_STATE/la15"
exec "$profile/nemo.sh" run "$NEMO_STATE/la15/LA15/model.safetensors" reserved
