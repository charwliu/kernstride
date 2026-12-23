"""Convert the official Qwen3-TTS CustomVoice snapshot for KernStride on iPad."""
import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np


def convert(source, output):
    config = json.loads((source / "config.json").read_text())
    if (config["tts_model_type"], config["tts_model_size"]) != ("custom_voice", "1b7"):
        raise ValueError("Expected Qwen3-TTS 1.7B CustomVoice")
    path = source / "model.safetensors"
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 2 <= size <= 32 << 20:
            raise ValueError("Invalid safetensors header")
        tensors = json.loads(f.read(size))
    tensors.pop("__metadata__", None)
    header = {"__metadata__": {"kernstride": "tts-int8-symmetric-128-v1"}}
    offset = 0
    plans = []

    def add(name, dtype, shape, length):
        nonlocal offset
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + length])
        offset += length

    for key, tensor in tensors.items():
        shape = tensor["shape"]
        start, end = tensor["data_offsets"]
        if (tensor["dtype"] != "BF16" or min(shape) <= 0 or start < 0
                or end - start != math.prod(shape) * 2 or end + size + 8 > path.stat().st_size):
            raise ValueError(f"Invalid BF16 tensor {key}")
        dense = key.startswith("talker.") and len(shape) == 2 and "embedding" not in key
        if dense:
            rows, width = shape
            if width % 128:
                raise ValueError(f"Invalid projection width {key}")
            add(key, "U8", shape, rows * width)
            add(key + ".scales", "F32", [rows, width // 128], rows * width // 32)
        else:
            add(key, "BF16", shape, end - start)
        plans.append((start + size + 8, end - start, dense))

    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-(len(encoded) + 8) % 16384)
    with (output / "model.int8.safetensors").open("xb") as out, path.open("rb") as src:
        out.write(len(encoded).to_bytes(8, "little"))
        out.write(encoded)
        for start, length, dense in plans:
            src.seek(start)
            scales = []
            while length:
                part = min(length, 4 << 20)
                data = src.read(part)
                if len(data) != part:
                    raise ValueError("Truncated tensor")
                length -= part
                if not dense:
                    out.write(data)
                    continue
                values = (np.frombuffer(data, "<u2").astype("<u4") << 16).view("<f4").reshape(-1, 128)
                peak = np.abs(values).max(axis=1)
                if not np.isfinite(peak).all():
                    raise ValueError("Nonfinite weight")
                scale = np.where(peak > 1e-30, peak / 127, 1).astype("<f4")
                scales.append(scale)
                out.write(np.rint(values * np.reciprocal(scale[:, None])).astype("i1").tobytes())
            for scale in scales:
                out.write(scale.tobytes())
        if out.tell() != offset + 8 + len(encoded):
            raise ValueError("Unexpected packed size")
    (output / "speech_tokenizer").mkdir()
    for name in ("config.json", "vocab.json", "speech_tokenizer/config.json", "speech_tokenizer/model.safetensors"):
        shutil.copyfile(source / name, output / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("Destination must be a new directory")
    with tempfile.TemporaryDirectory(dir=args.destination.parent) as tmp:
        folder = Path(tmp) / "model"
        folder.mkdir()
        convert(args.source, folder)
        folder.rename(args.destination)
