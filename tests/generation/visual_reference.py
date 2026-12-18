"""Generate paired OCR fixtures and compare native exports with pinned Transformers captures."""
import argparse
import base64
import hashlib
from collections import Counter
import json
import math
from pathlib import Path
import re
import subprocess

import numpy as np
from visual_sampling import probe

CASES = ("image", "video", "paired", "frames")
STAGES = ("patches", "features", "logits")
VISION = ("ids", "grid", "positions", "delta", "slots", "times_us")
DISCRETE = VISION + ("forced", "tokens", "stop")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON field {key}")
        result[key] = value
    return result


def manifest(path):
    return json.loads(path.read_text(), object_pairs_hook=unique_fields)


def generate(root):
    from PIL import Image, ImageDraw, ImageFont
    root.mkdir(parents=True, exist_ok=False)
    codes = ["KS1", "KS2", "KS3"]
    font = ImageFont.load_default(size=92)
    for i, code in enumerate(codes):
        image = Image.new("RGB", (448, 192), "white")
        ImageDraw.Draw(image).text((224, 96), code, anchor="mm", font=font, fill="black")
        image.save(root / f"source{i}.png")
    for label, copies in (("ABC", 1), ("AABBCC", 2)):
        out = root / label
        out.mkdir()
        args = ["ffmpeg", "-loglevel", "error", "-framerate", "1", "-i", root / "source%d.png",
                "-vf", f"fps={copies},setpts=N/TB", "-r", "1", "-c:v", "libx264", "-crf", "0",
                "-pix_fmt", "yuv420p", out / "clip.mp4"]
        subprocess.run(args, check=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", out / "clip.mp4", "-fps_mode", "passthrough",
                        out / "%d.png"], check=True)
        expected = [c for c in codes for _ in range(copies)]
        require(len(list(out.glob("*.png"))) == len(expected), "wrong decoded frame count")
        for i, code in enumerate(expected):
            with Image.open(out / f"{i+1}.png") as decoded, Image.open(root / f"source{codes.index(code)}.png") as src:
                require(np.max(np.abs(np.asarray(decoded, dtype=int)-np.asarray(src, dtype=int))) <= 4,
                        "video and image pixels differ")
        (out / "expected.json").write_text(json.dumps(expected))


def score(text, expected):
    actual = re.findall(r"[A-Za-z]+[0-9]+", text)
    missing = list((Counter(expected)-Counter(actual)).elements())
    extra = list((Counter(actual)-Counter(expected)).elements())
    # Match a longest common subsequence so duplicates can be skipped on
    # either side. Every shared occurrence outside it implies a reversal.
    lengths = [0] * (len(expected) + 1)
    for code in actual:
        previous = lengths.copy()
        for j, target in enumerate(expected, 1):
            lengths[j] = previous[j-1]+1 if code == target else max(previous[j], lengths[j-1])
    # Score recognition separately from the explicit codes-only instruction.
    remainder = re.sub(r"[A-Za-z]+[0-9]+", "", text)
    codes_only = bool(actual) and not re.search(r"[^\s,;，、；]", remainder)
    return dict(actual=actual, missing=missing, extra=extra, codes_only=codes_only,
                reordered=lengths[-1] < len(expected)-len(missing), passed=actual == expected)


def expected_codes(path, case):
    codes = manifest(path)
    require(codes in (["KS1", "KS2", "KS3"], ["KS1", "KS1", "KS2", "KS2", "KS3", "KS3"]), "fixture")
    require(case in CASES, "unknown OCR case")
    if case == "image":
        return codes[:1]
    return codes[::len(codes)//3] if case == "frames" else codes


def teacher_tokens(info):
    tokens = info["tokens"]
    require(isinstance(tokens, list) and 1 <= len(tokens) <= 32 and
            all(type(token) is int and 0 <= token < 248320 for token in tokens), "invalid teacher history")
    return tokens


# The fixed Qwen4 processor uses raw BPE byte pieces up to the two
# chat terminators. An OCR answer must not contain other control tokens.
VOCAB_SHA256 = "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"
CHAT_END = (248046, 248044)


def vocabulary(path):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == VOCAB_SHA256, "wrong Qwen4 tiktoken.model")
    return {int(rank): base64.b64decode(piece, validate=True)
            for piece, rank in (line.split() for line in data.splitlines())}


def answer(info, pieces):
    tokens = teacher_tokens(info)
    stopped = tokens[-1] in CHAT_END
    require(info["stop"] == ("stop" if stopped else "length") and (stopped or len(tokens) == 32),
            "inconsistent OCR stop")
    content = tokens[:-1] if stopped else tokens
    require(all(token in pieces for token in content), "control token inside OCR answer")
    text = b"".join(pieces[token] for token in content).decode("utf-8")
    require(text == info["output"], "answer differs from generated tokens")
    return text


def read_array(path, dtype, *shape):
    count = math.prod(shape)
    with path.open("rb") as stream:
        values = np.fromfile(stream, dtype, count=count)
        require(values.size == count and not stream.read(1), f"wrong extent: {path.name}")
    return values.reshape(shape)


def check_metadata(info):
    for key in ("input", "frames", "visual_tokens", "delta"):
        require(type(info[key]) is int, f"invalid {key}")
    require(1 < info["input"] <= 8192 - 32, "invalid export length")
    require(isinstance(info["grid"], list) and info["grid"], "missing grid")
    for row in info["grid"]:
        require(isinstance(row, list) and len(row) == 3 and all(type(n) is int for n in row), "grid type")
    videos = info["videos"]
    video = info["case"] in ("paired", "video")
    require(isinstance(videos, list) and len(videos) == int(video), "video count")
    for plan in videos:
        require(isinstance(plan, dict) and set(plan) == {"slots", "times_us"}, "video plan")
        for key, values in plan.items():
            require(isinstance(values, list) and values and all(type(n) is int and n >= 0 for n in values),
                    f"invalid {key}")
    # Old captures omit the trace. As in --visual-fixed, a supplied
    # partition must consume exactly the prefix before the held-back row.
    previous = 0
    ends = info.get("prefill_ends", [info["input"] - 1])
    require(isinstance(ends, list), "prefill trace")
    for end in ends:
        require(type(end) is int and previous < end < info["input"], "prefill boundary")
        previous = end
    require(previous == info["input"] - 1, "incomplete prefill")


def arrays(root, info=None):
    if info is None:
        info = manifest(root / "manifest.json")
    check_metadata(info)
    ids = read_array(root / "prompt.u32", "<u4", info["input"])
    require(np.all(ids < 248320), "input IDs")
    require(info["case"] == root.name and info["stop"] in ("stop", "length"), "case or stop")
    tokens = teacher_tokens(info)
    logits = read_array(root / "output.f32", "<f4", len(tokens), 248320)
    require(np.isfinite(logits).all() and np.array_equal(logits.argmax(axis=1), tokens), "native logits")
    positions = np.zeros((len(ids), 3), dtype=np.int64)
    cursor = base = 0
    patches, features = [], []
    for i, (start, h, w) in enumerate(info["grid"]):
        end = start + h*w
        require(cursor <= start < end < len(ids) and h > 0 and w > 0, "grid")
        pad = 248057 if info["videos"] else 248056
        require(np.all(ids[start:end] == pad), "wrong placeholder")
        positions[cursor:start] = np.arange(base, base+start-cursor)[:, None]
        base += start-cursor
        positions[start:end] = base
        positions[start:end, 1:] += np.indices((h, w)).reshape(2, -1).T
        cursor, base = end, base + max(h, w)
        raw = read_array(root / f"{i}.bf16", "<u2", h*w*4, 2, 16, 16, 3).astype("<u4")
        patches.append((raw << 16).view("<f4"))
        features.append(read_array(root / f"{i}.f32", "<f4", h*w, 2048))
    positions[cursor:] = np.arange(base, base+len(ids)-cursor)[:, None]
    require(base-cursor == info["delta"], "position offset")
    require(sum(len(group) for group in features) == info["visual_tokens"], "visual tokens")
    require(all(np.isfinite(x).all() for x in patches+features), "nonfinite visual dump")
    slots = info["videos"][0] if info["videos"] else {"slots": [], "times_us": []}
    return dict(ids=ids, positions=positions, grid=np.array(info["grid"]), delta=info["delta"],
                tokens=info["tokens"], forced=info["tokens"][:-1], stop=info["stop"], **slots, patches=np.concatenate(patches),
                features=np.concatenate(features),
                logits=logits)


def verify_pixels(actual, directory, indexes):
    """Compare both temporal planes, including the implicit tail, to decoded PNGs."""
    from PIL import Image
    start = 0
    for _, h, w in actual["grid"]:
        n = h*w*4
        group = actual["patches"][start:start+n].reshape(h, w, 2, 2, 2, 16, 16, 3)
        planes = group.transpose(4, 0, 2, 5, 1, 3, 6, 7).reshape(2, h*32, w*32, 3)
        for plane in planes:
            frame = next(indexes)
            with Image.open(directory / f"{frame+1}.png") as source:
                require(source.size == (w*32, h*32), "expected original-size frame")
                error = np.abs(np.rint((plane+1)*127.5) - np.asarray(source.convert("RGB")))
                require(error.max() <= 16 and error.mean() < .25, f"wrong decoded frame {frame}")
        start += n
    require(next(indexes, None) is None, "unused frame")


def compare(actual, reference, limits, measure_vision=False):
    for key in VISION if measure_vision else DISCRETE:
        x, y = np.asarray(actual[key]), np.asarray(reference[key])
        if x.size and key != "stop":
            require(x.dtype.kind in "iu" and y.dtype.kind in "iu", f"{key} type")
        require(np.array_equal(x, y), f"{key} mismatch")
    metrics = {}
    for stage in STAGES[:2] if measure_vision else STAGES:
        x, y = actual[stage], reference[stage]
        require(x.size and x.shape == y.shape and x.dtype.kind == y.dtype.kind == "f", stage)
        diff = x.astype(np.float64) - y
        require(np.isfinite(diff).all(), f"nonfinite {stage}")
        metrics[stage] = dict(max_abs=float(np.max(np.abs(diff))), rmse=float(np.sqrt(np.mean(diff**2))))
        if measure_vision:
            continue
        for key, value in metrics[stage].items():
            bound = limits[stage][key]
            require(type(bound) in (float, int) and math.isfinite(bound) and 0 <= value <= bound,
                    f"{stage}.{key} {value} exceeds {bound}")
    return metrics


def check_weights(native, reference):
    require(isinstance(native, list) and isinstance(reference, dict), "weight manifest")
    shards, seen = {}, set()
    for entry in native:
        require(isinstance(entry, list) and len(entry) == 3, "weight entry")
        name, size, digest = entry
        require(isinstance(name, str) and name and name not in seen, "empty or duplicate weight name")
        seen.add(name)
        require(not set(name.split("/")) & {"", ".", ".."} and "\\" not in name, "weight path")
        if name.endswith(".safetensors") and "/" not in name:
            require(type(size) is int and size > 0 and isinstance(digest, str) and
                    re.fullmatch("[0-9a-f]{64}", digest), "invalid shard metadata")
            shards[name] = digest
    require(shards and shards == reference, "different checkpoint weights")


def check_archive(ref):
    names = ref.zip.namelist()
    require(all(name.endswith(".npy") for name in names) and len(set(names)) == len(names),
            "invalid or duplicate NPZ member")


def audit(root, expected, reference=None, pins=None, measure_vision=False, tokenizer=None):
    pieces = vocabulary(tokenizer or root / "tiktoken.model")
    codes = expected_codes(expected, "video")
    passed = True
    require(not measure_vision or reference, "missing vision capture")
    if reference:
        meta = manifest(reference / "manifest.json")
        require(meta["vision_only"] is measure_vision, "wrong reference scope")
        require(pins and meta["versions"] == pins and pins["dtype"] == "bfloat16" and
                all(isinstance(pins[k], str) and pins[k].strip() for k in ("transformers", "processor", "snapshot")),
                "unpinned upstream")
    for case in CASES:
        path = root / case
        info = manifest(path / "manifest.json")
        actual = arrays(path, info)
        target = expected_codes(expected, case)
        result = score(answer(info, pieces), target)
        print(case, result)
        passed &= result["passed"] and result["codes_only"]
        if case in ("video", "paired"):
            slots, times = probe(expected.parent / "clip.mp4", case == "paired")
            require(info["frames"] == len(set(slots)) and len(info["videos"]) == 1, "frame count")
            require(actual["slots"] == slots and actual["times_us"] == times,
                    "wrong video time slots")
            require(len(actual["grid"]) == (len(slots)+1)//2, "temporal group count")
            require(all((h,w)==(6,14) for _,h,w in actual["grid"]), "unexpected video resizing")
            verify_pixels(actual, expected.parent, iter(slots + slots[-1:]*(len(slots)%2)))
        else:
            require(not info["videos"] and info["frames"] == 0, "image with video metadata")
            indexes = (0,) if case == "image" else range(0, len(codes), len(codes)//3)
            verify_pixels(actual, expected.parent, iter(i for i in indexes for _ in range(2)))
        if reference:
            if not measure_vision:
                check_weights(info["weights"], meta["weights"])
            with np.load(reference / f"{case}.npz", allow_pickle=False) as ref:
                check_archive(ref)
                limits = None if measure_vision else meta["limits"][case]
                print(case, "vision measurements" if measure_vision else "acceptance",
                      compare(actual, ref, limits, measure_vision))
    require(passed, "OCR content failed independently of cache replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--expected", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="Pinned tiktoken.model for older exports")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--pins", type=Path)
    parser.add_argument("--measure-vision", action="store_true")
    args = parser.parse_args()
    if args.expected:
        audit(args.root, args.expected, args.reference, manifest(args.pins) if args.pins else None,
              args.measure_vision, args.tokenizer)
    elif args.reference or args.pins or args.measure_vision or args.tokenizer:
        parser.error("reference comparison requires --expected")
    else:
        generate(args.root)
