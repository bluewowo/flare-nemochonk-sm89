#!/usr/bin/env bash
# Keep all intermediate cores to allow stage-by-stage comparison and rollback.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")/.." && pwd)
work=$(cd "${1:?usage: build_production.sh WORK_DIRECTORY BASE_CORE_DIRECTORY NEW_OUTPUT_DIRECTORY}" && pwd)
core=$(cd "${2:?missing base core directory}" && pwd)
state=${NEMO_STATE:-"$HOME/.local/share/flare-nemochonk"}
key="$state/development-signing-key.pem"
[[ -f "$key" && ! -L "$key" && -O "$key" && $(stat -c %a "$key") == 600 && -s "$core/model.safetensors" ]] || { echo 'Expected a private local signing key (0600) and complete base core' >&2; exit 1; }
mkdir "${3:?missing output directory}"
out=$(cd "$3" && pwd)
[[ $(stat -c %d "$core") == "$(stat -c %d "$out")" ]] || { echo 'Use the same filesystem for hard links' >&2; exit 1; }
source "$work/venv/bin/activate"
export PYTHONPATH="$work/proto:$work/inference:$here"
python -c 'import sys; sys.exit(0 if __debug__ else "Disable Python optimization for graph and signing checks")'
"$here/scripts/compile_kernels.sh" "$work" "$out/kernels"
for stage in C FADR2 multiD2; do
    python "$here/rebuild.py" "$stage" "$core" "$out/$stage" "$key" "$out/kernels"
    core="$out/$stage"
done
python "$here/verify_prefill.py" "$out/C" "$out/FADR2"
python "$here/verify_graphs.py" "$out/FADR2" "$out/multiD2" "$out/kernels/select2.cubin"
printf 'Prepared %s\n' "$core/model.safetensors"
