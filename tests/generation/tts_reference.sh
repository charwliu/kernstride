#!/bin/bash
# Optional offline oracle. Instrument a private copy of speech-swift, never its installation.
# Arguments: Qwen3TTS sources, DerivedData, SourcePackages/checkouts, empty scratch directory.
set -eu
src=$1
P=$2/Build/Products/Release
C=$3
out=$4
mkdir "$out"
cp "$src"/*.swift "$out/"
cp "$(dirname "$0")/tts_reference.swift" "$out/"
python3 "$(dirname "$0")/tts_instrument.py" "$out" "${TTS_CHECKPOINT_CONFIG:-1}"
cd "$out"
ln -s "$P/mlx-swift_Cmlx.bundle" .
extra=()
for object in Logging MLXOptimizers Crypto; do
    if [[ -f "$P/$object.o" ]]; then extra+=("$P/$object.o"); fi
done
swiftc -O -whole-module-optimization -parse-as-library -target arm64-apple-macos27.2 \
 -I "$C/swift-numerics/Sources/_NumericsShims/include" -Xcc -fmodule-map-file="$2/Build/Intermediates.noindex/GeneratedModuleMaps/yyjson.modulemap" -I "$P" -I "$2/Build/Intermediates.noindex/GeneratedModuleMaps" -I "$C/mlx-swift/Source/Cmlx/include" \
 *.swift ${extra[@]+"${extra[@]}"} "$P"/{EventSource,Jinja,Hub,HuggingFace,OrderedCollections,InternalCollectionsUtilities,yyjson,AudioCommon,MLXCommon,MLX,MLXFast,MLXNN,MLXFFT,Cmlx,ComplexModule,RealModule,Numerics,_NumericsShims}.o \
 -lc++ -framework Accelerate -framework Metal -framework Foundation -o reference
