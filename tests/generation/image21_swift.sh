#!/bin/sh
# Run from the checkout root after building kernstride with Metal enabled.
set -eu
build=$1
model=$2
work=$(mktemp -d "$build/image21-swift.XXXXXX")
trap 'rm -rf "$work"' EXIT
swiftc -module-cache-path "$work/modules" -I swift swift/Inference.swift swift/Image.swift tests/generation/image21.swift \
    -L"$build" -lks_inference -Xlinker -rpath -Xlinker "$build" \
    -o "$work/test-image"
python3 "$(dirname "$0")/model_lock.py" "$work/test-image" "$build/kernstride" "$model" "$work/result"
