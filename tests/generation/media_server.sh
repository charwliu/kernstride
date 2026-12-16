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
python3 - "$KERNSTRIDE_HOST" <<'PYTHON'
import base64, http.client, json, struct, sys, zlib
def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0)) +
       chunk(b"IDAT", zlib.compress(bytes(2))) + chunk(b"IEND", b""))
def request(path, data=None, content_type="application/json", timeout=60, headers=None):
    conn = http.client.HTTPConnection(sys.argv[1], timeout=timeout)
    body = json.dumps(data) if isinstance(data, dict) else data
    conn.request("GET" if data is None else "POST", "/v1/" + path, body, {"Content-Type": content_type, **(headers or {})})
    response = conn.getresponse()
    result = response.status, json.load(response)
    conn.close()
    return result
status, models = request("models")
assert status == 200
endpoints = {m["id"]:set(m["endpoints"]) for m in models["data"] if "endpoints" in m}
assert endpoints["qwen-image-2.1"] == {"/v1/images/generations", "/v1/images/edits"}
assert endpoints["clone"] == endpoints["qwen3-tts"] == {"/v1/audio/speech"}
for key in ["X-KernStride-Queue-Ms", "X-KernStride-Service-Ms"]:
    status, result = request("images/edits", {}, headers={key: "0"})
    assert status == 400 and result["error"]["param"] == key, (status, result)
for image, key in [("YQ==", "image"), ([base64.b64encode(png).decode(), "YQ=="], "image[1]")]:
    status, result = request("images/edits", dict(model="qwen-image-2.1", prompt="test", size="128x128",
                                                   image=image, steps=1, stream=True))
    assert status == 400 and result["error"]["param"] == key, (status, result)
def field(name, value):
    return f'--ks\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'.encode() + value + b"\r\n"
common = (field("model", b"qwen-image-2.1") + field("prompt", b"test") + field("size", b"128x128") +
          field("steps", b"1") + field("stream", b"true"))
for fields, key in [
    (field("image", b"bad"), "image"),
    (field("image[]", b"bad"), "image[0]"),
    (field("image", png) + field("image", b"bad"), "image[1]"),
    (field("image[]", png) + field("image[]", b"bad"), "image[1]"),
    (field("image", png) + field("image[]", b"bad"), "image"),
    (field("image[]", b"bad") * 9, "image"),
]:
    status, result = request("images/edits", common + fields + b"--ks--\r\n", "multipart/form-data; boundary=ks")
    assert status == 400 and result["error"]["param"] == key, (status, result)
for body, mime, key in [
    (common, "multipart/form-data; boundary=ks; boundary=", "multipart boundary"),
    (field('image";name="', b"bad"), "multipart/form-data; boundary=ks", "multipart name"),
]:
    status, result = request("images/edits", body + b"--ks--\r\n", mime)
    assert status == 400 and result["error"]["param"] == key, (status, result)
# Complete a two-reference edit with synthetic black and white pixels.
white = png[:33] + chunk(b"IDAT", zlib.compress(bytes([0, 255]))) + chunk(b"IEND", b"")
edit = (field("model", b"qwen-image-2.1") + field("prompt", b"black and white squares") +
        field("size", b"128x128") + field("steps", b"1") + field("image[]", png) + field("image[]", white))
status, result = request("images/edits", edit + b"--ks--\r\n", "multipart/form-data; boundary=ks", timeout=300)
assert status == 200, (status, result)
output = base64.b64decode(result["data"][0]["b64_json"], validate=True)
assert output.startswith(png[:8]) and struct.unpack(">II", output[16:24]) == (128, 128)
PYTHON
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
