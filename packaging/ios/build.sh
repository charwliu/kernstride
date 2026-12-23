#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out="${KS_IOS_BUILD:-$PWD/build-ipad}"
headers="${KS_METAL_CPP_ROOT:-$PWD/cmake-build-release/dependencies/metal-cpp-nil-safe}"
test -f "$headers/Metal/Metal.hpp" || { echo "Set KS_METAL_CPP_ROOT to the prepared metal-cpp headers" >&2; exit 1; }
mkdir -p "$out"
export CLANG_MODULE_CACHE_PATH="$out/cache"
sdk=$(xcrun --sdk iphoneos --show-sdk-path)
xcrun --sdk iphoneos metal -fmodules-cache-path="$CLANG_MODULE_CACHE_PATH" -std=metal4.0 -O3 -isysroot "$sdk" -mios-version-min=27.0 -c src/metal/qwen/speech_ipad.metal -o "$out/tts.air"
xcrun --sdk iphoneos metallib "$out/tts.air" -o "$out/tts.metallib"
objects=()
for source in src/support/{error,json,comparison_fixture} src/io/{mapped_file,container} src/tokenizer/{qwen_tokenizer,qwen_mlx_vocab,text_decoder} src/metal/{implementation,qwen/speech}; do
    obj="$out/${source##*/}.o"
    objects+=("$obj")
    xcrun --sdk iphoneos clang++ -target arm64-apple-ios27.0 -DKS_EMBEDDED_TTS -std=c++23 -fblocks -fno-delete-null-pointer-checks \
        -Iinclude -Isrc/metal/private -isystem "$headers" -O2 -c "$source.cpp" -o "$obj"
done
xcrun libtool -static -o "$out/libKernStrideTTS.a" "${objects[@]}"
