#!/usr/bin/env bash
# Standalone TP2 profile. The active environment must contain the patched projects.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
state=${NEMO_STATE:-"$HOME/.local/share/flare-nemochonk"}
usage() {
    echo 'Usage: nemo.sh init | attach SNAPSHOT_DIRECTORY | check | export | run CORE [reserved|dedicated]'
    echo 'For a full LA15 deployment use scripts/deploy.sh WORK_DIRECTORY [SNAPSHOT_DIRECTORY].'
}
case ${1:-} in
    --help|-h|help) usage; exit 0 ;;
    init|attach|check|export|run) ;;
    *) usage >&2; exit 2 ;;
esac
umask 077
mkdir -p "$state"
state=$(cd "$state" && pwd)
cfg="$state/config.toml"
pub="$state/development-publisher.json"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export CUDA_DEVICE_MAX_CONNECTIONS=32 NCCL_P2P_LEVEL=SYS
export B12X_PCIE_DMA_HIER4X2=0 B12X_PCIE_DMA_FP8=i8_ring B12X_ONESHOT_HIER4X2_QUANT=0
export HF_HUB_OFFLINE=1 HF_HUB_CACHE="$state/hub"
ulimit -Sn 65536
snapshot="$state/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/9cd610c3f4de49ebdaed5ca745acee74757713d6"
case "${1:-}" in
    init)
        mkdir -p "$state"/{hub,cores,kernel-cache}
        python3 - "$state" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
with (root / 'config.toml').open('x') as f:
    print('[paths]', file=f)
    for key, dirname in [('hub_cache', 'hub'), ('core_cache', 'cores'), ('kernel_cache', 'kernel-cache')]:
        print(key, '=', json.dumps(str(root / dirname), ensure_ascii=False), file=f)
    print('\n[prefix_cache]\nmemory = "64G"', file=f)
PY
        ;;
    attach)
        source_dir=$(cd "${2:?usage: nemo.sh attach SNAPSHOT_DIRECTORY}" && pwd -P)
        [[ -s "$cfg" ]] || { echo 'Run nemo.sh init first' >&2; exit 1; }
        python3 "$here/check_snapshot.py" "$source_dir"
        mkdir -p "$(dirname "$snapshot")"
        ln -sT -- "$source_dir" "$snapshot"
        ;;
    check|export)
        python3 "$here/check_snapshot.py" "$snapshot"
        [[ "$1" == check ]] && exit 0
        [[ -r "$cfg" ]] || { echo 'Run nemo.sh init first' >&2; exit 1; }
        export SM89_PREFILL_FP8_DENSE=1 SM89_PREFILL_FP8_DENSE_MODE=hybrid
        export SM89_PREFILL_FP8_MIN_ROWWISE_K=2048 SM89_PREFILL_FP8_MIN_M=256
        export B12X_SM89_DSA_PERSIST=1 IGNITION_DENSE_SPECULATIVE_WIDTHS=1
        keys=()
        if [[ -s "$pub" ]]; then keys=(--publisher-key "$pub"); fi
        exec ignition export nemochonk-nano --config "$cfg" "${keys[@]}" \
            --repo-id local/nemochonk-nano-sm89 --gpus 0,1 \
            --max-concurrency 8 --image-concurrency 1 --prefill-chunk-size 8192 \
            --gdp-quantization mxfp8 --draft-head-quantization mxfp8 \
            --mtp-draft-tokens 3 --autotune-effort off --compile-workers 4
        ;;
    run)
        core=${2:?usage: nemo.sh run /path/to/model.safetensors [reserved|dedicated]}
        [[ -s "$core" && -s "$cfg" && -s "$pub" ]] ||
            { echo 'Missing core, config or local publisher profile' >&2; exit 1; }
        case "${3:-reserved}" in
            reserved) reserve=(--memory-limit=-1110M) ;;
            dedicated) reserve=() ;;
            *) echo 'Choose reserved or dedicated' >&2; exit 2 ;;
        esac
        export B12X_PCIE_TP2_REMOTE_PUSH=1 B12X_W4A16_SMALL_M_HOST_BARRIER_RESET=0
        exec flare run "$core" --config "$cfg" --publisher-keys "$pub" \
            --trust-store "$state/trust.toml" --gpus 0,1 --bypass-performance-check \
            "${reserve[@]}" --embedding-table-storage ram --kv-cache-limit memory \
            --host 127.0.0.1 --port 8085 --scheduler-policy throughput
        ;;
esac
