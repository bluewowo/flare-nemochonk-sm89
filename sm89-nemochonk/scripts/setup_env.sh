#!/usr/bin/env bash
set -euo pipefail
profile=$(cd "$(dirname "$0")/.." && pwd)
case ${1:-} in
    --help|-h|help) echo 'Usage: setup_env.sh WORK_DIRECTORY'; exit 0 ;;
esac
work=${1:?usage: setup_env.sh WORK_DIRECTORY}
mkdir -p "$work"
work=$(cd "$work" && pwd)
"$profile/prepare.sh" "$work"
"$profile/scripts/build_runtime.sh" "$work"
git -C "$work/flashinfer" submodule update --init --recursive
if [[ ! -x "$work/venv/bin/python" ]]; then
    uv venv --python 3.12 "$work/venv"
fi
source "$work/venv/bin/activate"
export BUILD_NIXL_EP=0 BUILD_NCCL_EP=0
uv pip install --index-url https://download.pytorch.org/whl/cu132 \
    torch==2.14.1+cu132 torchvision==0.29.1+cu132
uv pip install --extra-index-url https://download.pytorch.org/whl/cu132 \
    triton==3.8.0 "$work/inference/heliopause" -e "$work/inference[prepare]" \
    -e "$work/flashinfer[b12x]" -e "$work/recipes"
python "$profile/scripts/check_signing.py"
mkdir -p "$work/proto"
proto="$work/inference/helios/proto"
protoc -I "$proto" --python_out="$work/proto" "$proto"/{runtime_core,core}.proto
PYTHONPATH="$work/proto" python -c 'import core_pb2, runtime_core_pb2, b12x, ignition, hyperflare_recipes'
"$work/target/release/flare" run --help >/dev/null
ignition export --help >/dev/null
