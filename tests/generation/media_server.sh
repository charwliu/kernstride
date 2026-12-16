#!/bin/sh
# Uses only system-generated reference speech. Requires installed zh-CN ASR assets.
set -eu
umask 077
bin="$1/kernstride"
work=$(mktemp -d "${TMPDIR:-/tmp}/ks-media.XXXXXX")
export KERNSTRIDE_HOME=$work KERNSTRIDE_HOST=127.0.0.1:${KS_MEDIA_PORT:-31506}
unset KERNSTRIDE_API_KEY
url=http://$KERNSTRIDE_HOST/v1
"$bin" serve --speech --tts-model "$2" --tts-model "clone=$3" --image-model "$4" >"$work/log" 2>&1 &
server=$!
trap 'status=$?; kill "$server" 2>/dev/null || :; wait "$server" || :; if [ "$status" != 0 ]; then tail -20 "$work/log"; fi; rm -rf "$work"' EXIT
for i in $(seq 1 1200); do
    grep -q 'KernStride http' "$work/log" && break
    kill -0 "$server"
    sleep .1
done
phrase=你好，欢迎使用语音识别。
curl -fsS -F model=apple-speech -F language=zh-cn -F input="$phrase" "$url/audio/speech" >"$work/ref.wav"
curl -fsS -F model=apple-speech -F language=ZH-cn -F stream=true -F file=@"$work/ref.wav" "$url/audio/transcriptions" >"$work/asr"
grep -qx 'event: speech.segment' "$work/asr"
grep -qx 'event: speech.completed' "$work/asr"
curl -fsS -F model=clone -F input=今天的天气很好。 -F stream=true -F reference_audio=@"$work/ref.wav" \
    -F reference_text="$phrase" "$url/audio/speech" >"$work/clone"
curl -fsSN -H 'Content-Type: application/json' --data '{"model":"qwen3-tts","input":"你好，欢迎使用本地语音识别与合成服务，今天的天气很好。","voice":"Vivian","stream":true,"response_format":"pcm"}' "$url/audio/speech" >"$work/tts" &
client=$!
for i in $(seq 1 3000); do
    grep -qx 'event: speech.audio' "$work/tts" && break
    kill -0 "$client"
    sleep .02
done
curl -sS -w '%{http_code}' -o "$work/busy" -H 'X-KernStride-Queue-Ms: 1' -F model=apple-speech -F input="$phrase" "$url/audio/speech" | grep -qx 429
grep -q 'queue_timeout' "$work/busy"
wait "$client"
for mode in clone tts; do
    grep -qx 'event: speech.audio' "$work/$mode"
    grep -qx 'event: speech.completed' "$work/$mode"
done
"$bin" stop clone
"$bin" ps --json | plutil -extract media_models.clone.loaded raw - | grep -qx false
"$bin" load clone
"$bin" ps --json | plutil -extract media_models.clone.loaded raw - | grep -qx true
curl -sS -w '%{http_code}' -o /dev/null -H 'X-KernStride-Service-Ms: 1' -F model=qwen3-tts -F voice=Vivian -F input="$phrase" "$url/audio/speech" | grep -qx 504
curl -fsS -H 'Content-Type: application/json' --data '{"model":"qwen-image-2.1","prompt":"a small red apple","size":"128x128","steps":1,"stream":true}' "$url/images/generations" >"$work/image"
grep -qx 'event: image.progress' "$work/image"
grep -qx 'event: image.completed' "$work/image"
grep -q 'b64_json' "$work/image"
echo 'Streaming transcription, TTS, clone, image generation, reload, queue and service timeouts passed'
