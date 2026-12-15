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
cd "$out"
ln -s "$P/mlx-swift_Cmlx.bundle" .
sed -i '' 's/hiddenStates = output$/hiddenStates = output; capture("talker.model."+String(i), output)/' Talker.swift
sed -i '' '1,220s/hiddenStates = output$/hiddenStates = output; capture("talker.code_predictor.model."+String(i), output)/' CodePredictor.swift
sed -i '' 's/for l in layers { h = l(h, mask: mask) }/for (i,l) in layers.enumerated() { h = l(h, mask: mask); capture("encoder.encoder_transformer."+String(i),h) }/
s/h = seanet(audio)/h = seanet(audio); capture("seanet",h)/
s/h = downsample(h) /h = downsample(h); capture("downsample",h) /' SpeechTokenizerEncoder.swift
sed -i '' 's/h = out$/h = out; capture("decoder.pre_transformer."+String(index),h)/
s/h = preConv(h)$/h = preConv(h); capture("preconv",h)/
s/h = preConvNeXt1(h)$/h = preConvNeXt1(h); capture("up.0",h)/
s/h = preConvNeXt2(h)$/h = preConvNeXt2(h); capture("up.1",h)/
s/for block in decoderBlocks {/for (i,block) in decoderBlocks.enumerated() {/
s/h = block(h)$/h = block(h); capture("wave."+String(i+1),h)/' SpeechTokenizerDecoder.swift
sed -i '' 's/let h0 = relu(initialConv(mels))/let h0 = relu(initialConv(mels)); capture("speaker.0",h0)/
s/let out1 = block1(h0)/let out1 = block1(h0); capture("speaker.1",out1)/
s/let out2 = block2(out1)/let out2 = block2(out1); capture("speaker.2",out2)/
s/let out3 = block3(out2)/let out3 = block3(out2); capture("speaker.3",out3)/' SpeakerEncoder.swift
# Use the checkpoint eps and actual pre-upsampler kernel length for full PCM.
# Set TTS_CHECKPOINT_CONFIG=0 for the unmodified (cropped) reference.
if [[ ${TTS_CHECKPOINT_CONFIG:-1} == 1 ]]; then
    sed -i '' 's/trimRight = kernelSize - stride/trimRight = stride == 2 ? 0 : kernelSize - stride/' SpeechTokenizerDecoder.swift
    sed -i '' 's/rmsNormEps: Float = 1e-8/rmsNormEps: Float = 1e-5/' Configuration.swift
fi
swiftc -O -whole-module-optimization -parse-as-library -target arm64-apple-macos27.2 \
 -I "$C/swift-numerics/Sources/_NumericsShims/include" -Xcc -fmodule-map-file="$2/Build/Intermediates.noindex/GeneratedModuleMaps/yyjson.modulemap" -I "$P" -I "$2/Build/Intermediates.noindex/GeneratedModuleMaps" -I "$C/mlx-swift/Source/Cmlx/include" \
 *.swift "$P"/{EventSource,Jinja,Hub,HuggingFace,OrderedCollections,InternalCollectionsUtilities,yyjson,Logging,AudioCommon,MLXCommon,MLX,MLXFast,MLXNN,MLXFFT,MLXOptimizers,Cmlx,ComplexModule,RealModule,Numerics,_NumericsShims}.o \
 -lc++ -framework Accelerate -framework Metal -framework Foundation -o reference
