"""Validate the image SSE emitted by the local media regression fixture."""
import base64
import json
from pathlib import Path
import sys

from image21_checks import unique_object, validate_png


def check_stream(text, steps=1, size=128):
    if not text.endswith("\n\n"):
        raise ValueError("Truncated image stream")
    records = text[:-2].split("\n\n")
    if len(records) != steps + 1:
        raise ValueError("Unexpected image event count")
    for i, record in enumerate(records, 1):
        event, data = record.splitlines()
        expected = "image.progress" if i <= steps else "image.completed"
        if event != "event: " + expected or not data.startswith("data: "):
            raise ValueError(f"Expected {expected} at event {i}")
        obj = json.loads(data[6:], object_pairs_hook=unique_object)
        if not isinstance(obj, dict) or obj.get("type") != expected:
            raise ValueError("Wrong image payload type")
        if i <= steps:
            for key, value in (("completed", i), ("total", steps)):
                if type(obj.get(key)) is not int or obj[key] != value:
                    raise ValueError(f"Invalid progress {key}")
        else:
            check_image(obj, size)


def check_image(obj, size):
    images = obj.get("data")
    if (type(obj.get("created")) is not int or obj["created"] <= 0
            or not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], dict)
            or not isinstance(images[0].get("b64_json"), str)):
        raise ValueError("Invalid image completion")
    encoded = images[0]["b64_json"]
    data = base64.b64decode(encoded, validate=True)
    if base64.b64encode(data).decode() != encoded:
        raise ValueError("Noncanonical image Base64")
    validate_png(data, size, size)


if __name__ == "__main__":
    check_stream(Path(sys.argv[1]).read_text())
