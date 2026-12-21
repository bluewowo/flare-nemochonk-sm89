#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
work=$(cd "${1:?usage: compile_kernels.sh WORK_DIRECTORY OUTPUT_DIRECTORY}" && pwd)
mkdir "${2:?missing output directory}"
cd "$2"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
for k in nv select2; do
    nvcc -O3 -arch=sm_89 --cubin "$here/kernels/$k.cu" -o "$k.cubin"
done
for k in wide second attcut; do
    src=$(sed -n '1s|^--- a/||p' "$here/kernels/$k.diff")
    patch --batch --fuzz=0 -o "$k.py" "$work/flashinfer/$src" < "$here/kernels/$k.diff"
done
for k in ll0 ll1 wide second attcut; do
    mkdir "cache-$k"
    B12X_COMPILE_CACHE_DIR="$PWD/cache-$k" python "$here/converters/compile_cute.py" "$k"
done
