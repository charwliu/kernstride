"""Validate public speech JSON lines and media SSE using the local fixtures."""
import base64
import json
from pathlib import Path
import struct
import sys

from image21_checks import unique_object


def require(condition, field):
    if not condition:
        raise ValueError(f"Invalid speech {field}")


def integer(obj, key):
    x = obj.get(key)
    require(type(x) is int and x >= 0, key)
    return x


def records(text, *, sse=False):
    sep = "\n\n" if sse else "\n"
    require(text.endswith(sep), "stream ending")
    result = []
    for record in text[:-len(sep)].split(sep):
        if sse:
            event, data = record.split("\n")
            require(data.startswith("data: "), "SSE data")
            record = data[6:]
        obj = json.loads(record, object_pairs_hook=unique_object)
        require(isinstance(obj, dict) and isinstance(obj.get("type"), str), "object")
        if sse:
            require(event == "event: " + obj["type"], "SSE type")
        result.append(obj)
    return result


def wav(path):
    data = path.read_bytes()
    n = len(data) - 44
    require(n > 0 and n % 2 == 0, "WAV length")
    rate = struct.unpack_from("<I", data, 24)[0]
    require(8000 <= rate <= 96000, "WAV rate")
    header = struct.pack("<4sI8sIHHIIHH4sI", b"RIFF", n + 36, b"WAVEfmt ", 16, 1, 1,
                         rate, rate * 2, 2, 16, b"data", n)
    require(data[:44] == header, "WAV header")
    return n // 2, rate


def transcript(events, source):
    require(events and events[-1].get("type") == "speech.completed", "transcript completion")
    frames, rate = wav(source)
    duration = (frames * 1000000 + rate // 2) // rate
    parts = []
    last = 0
    for obj in events[:-1]:
        require(obj["type"] == "speech.segment" and isinstance(obj.get("text"), str), "segment")
        start = integer(obj, "start_us")
        require(last <= start <= integer(obj, "end_us") <= duration, "timestamps")
        last = start
        parts.append(obj["text"])
    text = "".join(parts)
    require(text.strip() and events[-1].get("text") == text, "transcript")


def synthesis(events, *, output=None, mode=None, voice=None):
    require(events and events[-1].get("type") == "speech.completed", "audio completion")
    end = events[-1]
    rate, frames = integer(end, "sample_rate"), integer(end, "frames")
    require(8000 <= rate <= 96000 and frames > 0 and integer(end, "channels") == 1, "format")
    require(isinstance(end.get("voice"), str) and end["voice"].strip(), "voice")
    if mode:
        require(end.get("model") == "Qwen3-TTS" and end.get("mode") == mode and end["voice"] == voice,
                "Qwen identity")
        require(rate == 24000 and frames % 1920 == 0 and 2 <= frames // 1920 < 8192, "Qwen frames")
    if output is not None:
        require(len(events) == 1 and end.get("wav") == str(output.resolve()), "file completion")
        require(wav(output) == (frames, rate), "published WAV")
        return
    require("wav" not in end, "stream output")
    offset = 0
    for obj in events[:-1]:
        require(obj["type"] == "speech.audio" and obj.get("format") == "pcm_s16le", "audio event")
        require(integer(obj, "sample_rate") == rate and integer(obj, "channels") == 1, "PCM format")
        require(integer(obj, "start_frame") == offset, "offset")
        count = integer(obj, "frames")
        require(0 < count <= 4096 and isinstance(obj.get("audio"), str), "chunk")
        pcm = base64.b64decode(obj["audio"], validate=True)
        require(len(pcm) == count * 2 and base64.b64encode(pcm).decode() == obj["audio"], "PCM data")
        offset += count
    require(offset == frames, "frame count")


if __name__ == "__main__":
    root = Path(sys.argv[1])

    def stream(name):
        return records((root / name).read_text(), sse=True)

    transcript(stream("asr"), root / "ref.wav")
    synthesis(stream("clone"), mode="icl", voice="clone")
    synthesis(stream("tts"), mode="custom_voice", voice="vivian")
