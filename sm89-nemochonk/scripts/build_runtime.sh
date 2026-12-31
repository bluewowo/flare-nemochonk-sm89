#!/usr/bin/env bash
# Recompile the serving binary independently of the GPU export and signing tools.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
case ${1:-} in
    --help|-h|help) echo 'Usage: build_runtime.sh WORK_DIRECTORY'; exit 0 ;;
esac
work=${1:?usage: build_runtime.sh WORK_DIRECTORY}
"$here/scripts/prepare_runtime.sh" "$work/runtime"
work=$(cd "$work" && pwd)
cargo build --locked --release --manifest-path "$work/runtime/flare-cli/Cargo.toml" \
    --target-dir "$work/target" --bin flare
"$work/target/release/flare" run --help >/dev/null
printf 'Serving binary: %s\n' "$work/target/release/flare"
