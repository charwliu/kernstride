"""Check Qwen3-TTS tensor manifests and a failed Metal batch independently."""
import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


build, base = (Path(arg).resolve() for arg in sys.argv[1:])
exe = build / "kernstride"
api = ctypes.CDLL(str(build / "libks_inference.dylib"))
api.ks_model_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_char_p]
api.ks_model_open.restype = ctypes.c_void_p
api.ks_error_message.restype = ctypes.c_char_p


def fixture(root, component):
    # Only metadata is needed for the rejected component. Never modify the source.
    for folder in ("", "speech_tokenizer"):
        (root / folder).mkdir(exist_ok=True)
        for source in (base / folder).iterdir():
            if source.name == "speech_tokenizer" or source.relative_to(base) == component:
                continue
            (root / folder / source.name).symlink_to(source)
    source = base / component
    with source.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    return header, source.stat().st_size - 8 - length


def write_header(path, header, payload):
    data = json.dumps(header).encode()
    data += b" " * (-len(data) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(data)))
        f.write(data)
        f.truncate(f.tell() + payload)


def failed_batch(root, key):
    # Bypass model.open to exercise exception unwinding inside an active Metal batch.
    (root / "reference.pcm").write_bytes(struct.pack("<f", 0.1) * 24000)
    request = dict(model=str(root), voice="clone", language="chinese", text="你好",
                   reference=str(root / "reference"), transcript="参考", mode="icl")
    result = subprocess.run([exe, "--qwen-tts-worker"], input=json.dumps(request) + "\n",
                            text=True, capture_output=True, timeout=60)
    assert result.returncode == 1, (result.returncode, result.stderr)
    assert "autorelease pool" not in result.stderr.lower(), result.stderr
    event = json.loads(result.stdout)
    assert event["type"] == "speech.error" and event["message"] == "Missing " + key, event


for key in ("encoder.encoder.layers.0.conv.weight", "decoder.pre_conv.conv.weight",
            "speaker_encoder.blocks.0.conv.weight"):
    component = Path("model.safetensors")
    if not key.startswith("speaker_encoder."):
        component = "speech_tokenizer" / component
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        header, payload = fixture(root, component)
        tensor = header.pop(key)
        header[key + "_unknown"] = tensor
        write_header(root / component, header, payload)
        if key.startswith("encoder."):
            failed_batch(root, key)
        for change in ("name", "shape"):
            if change == "shape":
                header[key] = header.pop(key + "_unknown")
                tensor["shape"].reverse()
                write_header(root / component, header, payload)
            model = api.ks_model_open(os.fsencode(exe), os.fsencode(root), 0, b"native", b"bf16")
            assert not model, (key, change)
            assert api.ks_error_code() == 400 and key.encode() in api.ks_error_message(), api.ks_error_message()
print("Speech tensor manifests and Metal failure cleanup passed")
