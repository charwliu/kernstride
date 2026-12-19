"""Generate paired OCR fixtures and compare native exports with pinned Transformers captures."""
import argparse
import base64
import hashlib
import io
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import zlib

import numpy as np
from visual_edits import prores_matrix
from visual_prores import DC_UNIT, block_means
from visual_sampling import display_geometry, ffprobe, probe_data, probe_plan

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


def render_code(code):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (448, 192), "white")
    ImageDraw.Draw(image).text((224, 96), code, anchor="mm", font=ImageFont.load_default(size=92), fill="black")
    return image


def check_png_data(compressed, interlaced, error):
    # The fixed dimensions are multiples of eight, so every Adam7 pass
    # has integral dimensions and one filter byte per scanline.
    passes = ((8, 8), (8, 8), (4, 8), (4, 4), (2, 4), (2, 2), (1, 2)) if interlaced else ((1, 1),)
    rows = [(448//dx*3+1, 192//dy) for dx, dy in passes]
    expected = sum(stride*count for stride, count in rows)
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(compressed, expected+1)
    except zlib.error as exc:
        raise ValueError(error) from exc
    require(decoder.eof and not decoder.unused_data and len(raw) == expected, error)
    pos = 0
    for stride, count in rows:
        end = pos+stride*count
        require(max(raw[pos:end:stride]) <= 4, error)
        pos = end


def fixture_png(path, code):
    """Read a single untransformed RGB8 PNG with the generated fixture's color semantics."""
    from PIL import Image
    data = path.read_bytes()
    error = f"frame {path.stem} does not show {code}"
    require(data.startswith(b"\x89PNG\r\n\x1a\n"), error)
    # Pillow can expose 16-bit RGB as RGB8 and omit unsupported or late
    # metadata. It may also stop reading before the end of the IDAT stream.
    pos = 8
    seen_exif = seen_palette = seen_data = False
    compressed = bytearray()
    previous = None
    while pos < len(data):
        size = int.from_bytes(data[pos:pos+4], "big")
        kind = data[pos+4:pos+8]
        require(pos+12+size <= len(data), error)
        crc = int.from_bytes(data[pos+8+size:pos+12+size], "big")
        require(zlib.crc32(data[pos+4:pos+8+size]) == crc, error)
        # ImageIO and Pillow interpret XMP orientation differently, even for
        # equivalent XML. Generated fixtures need no XMP or unknown critical data.
        require(kind.isalpha() and (kind[0] & 32 or kind in (b"IHDR", b"PLTE", b"IDAT", b"IEND")), error)
        if kind in (b"iTXt", b"tEXt", b"zTXt"):
            require(data[pos+8:pos+8+size].split(b"\0", 1)[0] != b"XML:com.adobe.xmp", error)
        if kind == b"eXIf":
            require(not seen_exif, error)
            seen_exif = True
        if pos == 8:
            require(kind == b"IHDR" and size == 13 and
                    data[pos+8:pos+20] == struct.pack(">IIBBBB", 448, 192, 8, 2, 0, 0), error)
            interlaced = data[pos+20]
            require(interlaced in (0, 1), error)
        else:
            require(kind not in (b"IHDR", b"acTL", b"fcTL", b"fdAT", b"tRNS", b"iCCP", b"gAMA", b"cHRM",
                                 b"cICP", b"mDCV", b"cLLI"), error)
        if kind == b"PLTE":
            require(not seen_palette and not seen_data and 0 < size <= 768 and size % 3 == 0, error)
            seen_palette = True
        if kind == b"IDAT":
            require(not seen_data or previous == b"IDAT", error)
            seen_data = True
            compressed.extend(data[pos+8:pos+8+size])
        previous = kind
        pos += size+12
        if kind == b"IEND":
            require(size == 0, error)
            break
    require(seen_data and pos == len(data) and previous == b"IEND", error)
    check_png_data(compressed, interlaced, error)
    with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
        require(image.format == "PNG" and image.n_frames == 1 and image.mode == "RGB" and
                image.size == (448, 192), error)
        image.load()
        require(image.getexif().get(274, 1) == 1 and "transparency" not in image.info, error)
        return np.asarray(image, dtype=int)


def verify_codes(directory, codes, case=None):
    """Regenerate the labeled source independently of all files under audit."""
    indexes = range(len(codes))
    if case == "image":
        indexes = (0,)
    elif case == "frames":
        indexes = indexes[::len(codes)//3]
    for i in indexes:
        code = codes[i]
        pixels = fixture_png(directory / f"{i+1}.png", code)
        require(np.max(np.abs(pixels-np.asarray(render_code(code)))) <= 4, f"frame {i+1} does not show {code}")


def generate(root):
    root.mkdir(parents=True, exist_ok=False)
    codes = ["KS1", "KS2", "KS3"]
    for i, code in enumerate(codes):
        render_code(code).save(root / f"source{i}.png")
    for label, copies in (("ABC", 1), ("AABBCC", 2)):
        out = root / label
        out.mkdir()
        args = ["ffmpeg", "-loglevel", "error", "-framerate", "1", "-i", root / "source%d.png",
                "-vf", f"fps={copies},setpts=N/TB", "-r", "1", "-c:v", "libx264", "-crf", "0",
                "-pix_fmt", "yuv420p", out / "clip.mp4"]
        subprocess.run(args, check=True)
        expected = [c for c in codes for _ in range(copies)]
        with tempfile.TemporaryDirectory() as temp:
            for i, frame in enumerate(clip_frames(out, len(expected), Path(temp)), 1):
                (out / f"{i}.png").write_bytes(frame.read_bytes())
        verify_codes(out, expected)
        (out / "expected.json").write_text(json.dumps(expected))


def fixture_plan(directory, count, paired):
    sources, times, indexes = probe_plan(directory / "clip.mp4", paired)
    require(set(indexes) == set(range(count)) and times == [i*1000000 for i in indexes],
            "wrong fixture clock")
    return sources, times, indexes


def keyed_rgb16(data, size, key):
    """Decode all three components before Pillow can discard their low bytes."""
    from PIL import Image
    raw = subprocess.check_output(
        ["ffmpeg", "-loglevel", "error", "-xerror", "-noautorotate", "-f", "image2pipe", "-c:v", "png",
         "-i", "-", "-frames:v", "1", "-pix_fmt", "rgb48be", "-f", "rawvideo", "-"], input=data, timeout=45)
    width, height = size
    pixels = np.frombuffer(raw, ">u2").reshape(height, width, 3)
    rgb = (pixels >> 8).astype(np.uint8)
    rgb[np.all(pixels == key, axis=2)] = 255
    return Image.fromarray(rgb)


def visible_rgb(image):
    """Match the native white backing before comparing visible pixel values."""
    from PIL import Image
    if image.format == "PNG" and "transparency" in image.info and image.mode in ("L", "RGB"):
        # Inspect IHDR before loading. Pillow keeps tRNS in original units
        # even when expanding packed grayscale or reducing RGB16 to RGB8.
        key = image.info["transparency"]
        source = image.fp
        require(source is not None, "PNG color key requires original samples")
        position = source.tell()
        try:
            source.seek(24)  # Signature, chunk length/type and IHDR dimensions.
            depth = source.read(1)[0]
            if image.mode == "RGB" and depth == 16:
                source.seek(0)
                return keyed_rgb16(source.read(), image.size, key)
        finally:
            source.seek(position)
        if image.mode == "L" and depth in (2, 4):
            gray = np.array(image)
            gray[gray == key*255//((1 << depth)-1)] = 255
            return Image.fromarray(gray).convert("RGB")
    if image.mode == "I;16":
        # Pillow clamps integer grayscale on conversion to RGB. Match its
        # high-byte read of RGB16, testing any color key at full precision.
        pixels = np.asarray(image)
        gray = (pixels >> 8).astype(np.uint8)
        if "transparency" in image.info:
            gray[pixels == image.info["transparency"]] = 255
        return Image.fromarray(gray).convert("RGB")
    if "A" not in image.getbands() and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", image.size, "white"), rgba).convert("RGB")


def display_frame(image, geometry):
    """Map coded RGB pixels to the planned display, independently of native patches."""
    from PIL import Image
    size, (left, top, width, height), (a, b, c, d) = geometry
    # Clip the filter footprint before interpolation. Keep subpixel offsets
    # relative to the first whole pixel in the enclosing rectangle.
    x, y = math.floor(left), math.floor(top)
    region = image.crop((x, y, math.ceil(left+width), math.ceil(top+height)))
    # Invert the centered track transform, including pixel aspect, for Pillow.
    det = a*d - b*c
    xx, xy, yx, yy = d/det, -c/det, -b/det, a/det
    cx = left-x + (width-xx*size[0]-xy*size[1])/2
    cy = top-y + (height-yx*size[0]-yy*size[1])/2
    matrix = tuple(map(float, (xx, xy, cx, yx, yy, cy)))
    return region.transform(size, Image.Transform.AFFINE, matrix, Image.Resampling.BILINEAR, fillcolor="white")


def decode_sources(clip, stream, ordered, args, **kwargs):
    if "jpeg_packets" not in stream:
        command = ["ffmpeg", "-loglevel", "error", "-xerror", "-ignore_editlist", "1",
                   "-apply_cropping", "codec", "-noautorotate", "-i", clip, "-map", "0:v:0",
                   "-fps_mode", "passthrough", "-noautoscale"]
        select = "+".join(f"eq(n\\,{i})" for i in ordered)
        # Preserve PNG color keys and bit depths. Re-encoding through
        # FFmpeg can lose tRNS on 1-, 2- and 4-bit grayscale samples.
        copy_png = stream.get("codec_name") == "png"
        if copy_png:
            command.extend(["-c:v", "copy"])
        if copy_png or stream.get("changing_rasters"):
            if not copy_png and stream.get("changing_size"):
                # Selected rasters have already been checked against the
                # coded dimensions. Keep a packet for every discarded frame
                # without rescaling the samples that will be compared.
                w, h = stream["width"], stream["height"]
                command.extend(["-vf", f"crop=min(iw\\,{w}):min(ih\\,{h}):0:0:exact=1,pad={w}:{h}:0:0"])
            # Filter graph restarts reset select=n. PNG and rawvideo each
            # emit one packet per decoded frame, so select by packet ordinal
            # after encoding. Disable byte mutation in the drop filter.
            command.extend(["-bsf:v", f"noise=amount=0:drop=not({select})", "-frames:v", str(ordered[-1]+1)])
        else:
            command.extend(["-vf", f"select={select}", "-frames:v", str(len(ordered)+1)])
        subprocess.run([*command, *args], check=True, **kwargs)
        return
    # MJPEG samples are independent. Select their original packet spans
    # before FFmpeg can renumber frames on a filter graph reinitialization.
    with clip.open("rb") as movie, tempfile.TemporaryFile() as data:
        length = movie.seek(0, 2)
        for index in ordered:
            pos, size = stream["jpeg_packets"][index]
            require(pos >= 0 and 0 < size <= length-pos, "invalid MJPEG packet")
            movie.seek(pos)
            data.write(movie.read(size))
        data.seek(0)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-xerror", "-f", "mjpeg", "-noautorotate",
                        "-i", "-", "-fps_mode", "passthrough", "-noautoscale", *args],
                       stdin=data, check=True, **kwargs)


def source_pngs(clip, stream, sources, temp):
    """Decode unique coded rasters, retaining alpha and raw source indexes."""
    ordered = sorted(set(sources))
    if stream.get("changing_rasters") and stream.get("codec_name") != "png":
        # Preserve later alpha without quantizing high-depth sources through
        # RGBA8. A single PNG encoder has one output depth for its whole run.
        groups = {}
        for source in ordered:
            fmt = stream["source_formats"][source][0] or ""
            high = re.search(r"(?:9|10|12|14|16|48|64)(?:be|le)$", fmt)
            groups.setdefault("rgba64be" if high else "rgba", []).append(source)
    else:
        groups = {None: ordered}
    decoded = {source: temp / f"{i}.png" for i, source in enumerate(ordered, 1)}
    for fmt, indexes in groups.items():
        options = ["-pix_fmt", fmt] if fmt else []
        folder = temp if len(groups) == 1 else temp / fmt
        folder.mkdir(exist_ok=True)
        decode_sources(clip, stream, indexes, [*options, folder / "%d.png"])
        require(len(list(folder.glob("*.png"))) == len(indexes), "wrong decoded frame count")
        if folder != temp:
            for i, source in enumerate(indexes, 1):
                (folder / f"{i}.png").rename(decoded[source])
    return decoded


def clip_frames(directory, count, temp):
    """Decode each required source once, then follow the full unsampled movie clock."""
    clip = directory / "clip.mp4"
    from PIL import Image
    stream, (sources, _, _) = probe_data(clip, check_rasters=True)
    geometry = display_geometry(stream)
    require(min(geometry[0]) > 0, "empty display raster")
    coded = stream["width"], stream["height"]
    transform = geometry != (coded, (0, 0, *coded), (1, 0, 0, 1))
    require(len(sources) == count and count > 0, "wrong presentation frame count")
    decoded = source_pngs(clip, stream, sources, temp)
    for path in decoded.values():
        with Image.open(path) as image:
            require(image.size == coded, "wrong decoded raster")
            rendered = visible_rgb(image)
            if transform:
                rendered = display_frame(rendered, geometry)
        rendered.save(path)
    return [decoded[source] for source in sources]


def verify_clip(directory, count):
    """Bind each presentation frame to the PNG used by both processors."""
    from PIL import Image
    with tempfile.TemporaryDirectory() as temp:
        for i, path in enumerate(clip_frames(directory, count, Path(temp)), 1):
            with Image.open(path) as frame, Image.open(directory / f"{i}.png") as png:
                require(np.array_equal(visible_rgb(frame), visible_rgb(png)), f"clip frame {i} differs")


def visual_tensors(root, weights, opener, dtype):
    """Inspect indexed shard headers, materializing only the vision tower."""
    prefix = "model.visual."
    require(isinstance(weights, dict), "weight map")
    expected = {key for key in weights if key.startswith(prefix)}
    require(expected, "missing vision index")
    for name in weights.values():
        require(isinstance(name, str) and name.endswith(".safetensors") and
                "/" not in name and "\\" not in name, "invalid shard path")
    tensors = {}
    for name in sorted(set(weights.values())):
        with opener(root / name, framework="pt") as shard:
            for key in shard.keys():
                if key.startswith(prefix):
                    require(key in expected and weights[key] == name, f"unexpected vision tensor {key} in {name}")
                    expected.remove(key)
                    tensor = shard.get_tensor(key)
                    require(tensor.dtype == dtype, f"expected BF16 vision tensor {key}")
                    tensors[key[len(prefix):]] = tensor
    require(not expected, f"missing vision tensors {sorted(expected)}")
    return tensors


def score(text, expected):
    actual = re.findall(r"[A-Za-z]+[0-9]+", text)
    missing = list((Counter(expected)-Counter(actual)).elements())
    extra = list((Counter(actual)-Counter(expected)).elements())
    # Reserve exact matches first, so an extra duplicate is not a case error.
    unmatched = Counter(missing)
    case_errors = []
    for code in extra:
        target = code.upper()
        if unmatched[target]:
            case_errors.append(dict(expected=target, actual=code))
            unmatched[target] -= 1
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
                case_errors=case_errors, case_only=bool(case_errors) and [c.upper() for c in actual] == expected,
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


def completion(tokens, pieces):
    tokens = teacher_tokens({"tokens": tokens})
    stopped = tokens[-1] in CHAT_END
    require(stopped or len(tokens) == 32, "inconsistent OCR stop")
    content = tokens[:-1] if stopped else tokens
    require(all(token in pieces for token in content), "control token inside OCR answer")
    text = b"".join(pieces[token] for token in content).decode("utf-8")
    return text, "stop" if stopped else "length"


def answer(info, pieces):
    text, stop = completion(info["tokens"], pieces)
    require(info["stop"] == stop, "inconsistent OCR stop")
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


# Pinned processor for the two one-frame-per-second OCR fixtures.
# System "Reasoning effort is set to off." followed by the user header.
HEADER = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198]
# "Read all visible codes in order. Return only the codes." and the closed thinking turn.
QUESTION = [4274, 660, 9155, 13513, 303, 1906, 13, 3301, 1132, 279, 13513, 13,
            248046, 198, 248045, 74455, 198, 248068, 248069]


def check_prompt(ids, info):
    expected = HEADER.copy()
    video = bool(info["videos"])
    if video:
        expected.append(248053)
        times = info["videos"][0]["times_us"]
        require(len(info["grid"]) == (len(times)+1)//2, "timestamp count")
    for i, (start, h, w) in enumerate(info["grid"]):
        if video:
            # <X.Y seconds> at the midpoint of the pair, repeating the odd tail.
            total = times[2*i] + times[min(2*i+1, len(times)-1)]
            seconds, fraction = divmod(total, 2000000)
            require(seconds < 10 and fraction in (0, 1000000), "unexpected OCR clock")
            expected.extend([27, 15+seconds, 13, 15+fraction//200000, 6283, 29])
        expected.append(248053)
        require(start == len(expected) and h > 0 and w > 0 and start+h*w < len(ids), "media grid")
        expected.extend([248057 if video else 248056] * (h*w))
        expected.append(248054)
    if video:
        expected.append(248054)
    require(ids.tolist() == expected + QUESTION, "wrong OCR prompt")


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
    check_prompt(ids, info)
    positions = np.zeros((len(ids), 3), dtype=np.int64)
    cursor = base = 0
    patches, features = [], []
    for i, (start, h, w) in enumerate(info["grid"]):
        end = start + h*w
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


def normalized_bytes():
    # tensor_vision.metal clamps to bytes, normalizes in FP32, then rounds to BF16.
    bits = (np.arange(256, dtype=np.float32)/127.5 - 1).view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)


def chroma_tiles(page, sx, sy):
    """Place each chroma neighborhood around the central 2x2 luma samples."""
    ny, nx = 2*sy-1, 2*sx-1
    for component in page[..., 1:].reshape(24, 56, 2, ny, nx).transpose(2, 0, 1, 3, 4):
        # Subsampled axes use four cells per tile, with the source cell
        # at offset 2. Unsubsampled axes repeat a single value throughout.
        rows = [0, 0, 1, 2] if sy == 2 else [0]*8
        cols = [0, 0, 1, 2] if sx == 2 else [0]*8
        yield component[:, :, rows, :][:, :, :, cols].transpose(0, 2, 1, 3).tobytes()


def prores_blocks(raw, width, height, sx, bounds, means=None):
    """Keep complete coded DCT blocks, including positions outside the crop."""
    x0, y0, cols, rows = bounds
    span = 8*sx
    guard = 8 if sx == 2 else 0
    cw = (width+sx-1)//sx
    bottom = (-height) % 8
    luma = np.pad(raw[:width*height].reshape(height, width), ((0, bottom), (0, (-width) % span)), mode="edge")
    chroma = raw[width*height:].reshape(2, height, cw)
    chroma = np.pad(chroma, ((0, 0), (0, bottom), (guard, guard+(-cw) % 8)), mode="edge")
    # Window views keep the strip cost proportional to blocks, not pixels.
    window = np.lib.stride_tricks.sliding_window_view
    y_blocks = window(luma, (8, span))[::8, ::span]
    c_blocks = window(chroma, (8, 8+2*guard), axis=(1, 2))[:, ::8, ::8].transpose(1, 2, 0, 3, 4)
    if means is not None:
        uv = np.pad(means[..., 2:], ((0, 0), (1, 1), (0, 0)), mode="edge")
        means = np.concatenate((means[..., :2], window(uv, 3, axis=1).reshape(*means.shape[:2], 6)), axis=2)
    x = np.arange(x0, x0+cols)
    left, right = x0//span, (x0+cols-1)//span+1
    stride = max(1, 131072//cols)
    for start in range(y0, y0+rows, stride):
        stop = min(start+stride, y0+rows)
        top, end = start//8, (stop-1)//8+1
        count = (end-top)*(right-left)
        values = np.column_stack([blocks[top:end, left:right].reshape(count, -1)
                                  for blocks in (y_blocks, c_blocks)])
        if means is not None:
            values = np.column_stack((values, means[top:end, left:right].reshape(count, 8)))
        y = np.arange(start, stop)[:, None]
        inverse = (y//8-top)*(right-left) + x//span-left
        yield values, inverse, (y % 8)*span + x % span


def calibration_blocks(raw, width, height, sx, sy, bounds):
    """Deduplicate bounded strips before combining neighborhoods across frames."""
    x0, y0, cols, rows = bounds
    size = width*height
    chroma = raw[size:].reshape(2, (height+sy-1)//sy, (width+sx-1)//sx)
    # Keep neighbors in coded coordinates even at a crop or strip boundary.
    padded = np.pad(chroma, ((0, 0), (sy-1, sy-1), (sx-1, sx-1)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (2*sy-1, 2*sx-1), axis=(1, 2))
    stride = max(1, 131072//cols)
    x = np.arange(x0, x0+cols)
    for start in range(y0, y0+rows, stride):
        stop = min(start+stride, y0+rows)
        y = np.arange(start, stop)[:, None]
        luma = raw[:size].reshape(height, width)[start:stop, x0:x0+cols]
        nearby = windows[:, y//sy, x//sx].transpose(1, 2, 0, 3, 4)
        values = np.column_stack((luma.ravel(), nearby.reshape(luma.size, -1)))
        # Compare fixed-width rows as bytes. The order is immaterial.
        keys = values.view(np.dtype((np.void, values.strides[0]))).ravel()
        _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        phase = (y % sy)*2 + x % sx
        yield values[first], inverse.reshape(luma.shape), phase


def mjpeg_ramp(ramp, codes, sx, sy, tags):
    """Reproduce the platform JPEG conversion for independent YCbCr swatches."""
    from PIL import Image

    subsampling = {(2, 2): 2, (2, 1): 1, (1, 1): 0}[sx, sy]
    with tempfile.TemporaryFile() as data:
        # Re-expand each chroma cell without interpolation. Pillow accepts
        # full-size components and downsamples them for the requested SOF.
        for page in codes:
            planes = [Image.fromarray(page[..., 0].repeat(8, 0).repeat(8, 1))]
            for chroma in chroma_tiles(page, sx, sy):
                plane = Image.frombytes("L", (448//sx, 192//sy), chroma)
                planes.append(plane.resize((448, 192), Image.Resampling.NEAREST))
            Image.merge("YCbCr", planes).save(data, "JPEG", quality=100, subsampling=subsampling)
        data.seek(0)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "mjpeg", "-framerate", "1", "-i", "-",
                        "-c:v", "copy", *tags, ramp], stdin=data, check=True)


def jpeg_420(raw, width, height, sx, sy):
    """Average coded JPEG chroma cells before applying any display crop."""
    if (sx, sy) == (2, 2):
        return raw
    size = width*height
    chroma = raw[size:].reshape(2, (height+sy-1)//sy, (width+sx-1)//sx)
    dy, dx = 2//sy, 2//sx
    chroma = np.pad(chroma, ((0, 0), (0, -chroma.shape[1] % dy), (0, -chroma.shape[2] % dx)), mode="edge")
    cells = chroma.reshape(2, (height+1)//2, dy, (width+1)//2, dx)
    total = cells.sum(axis=(2, 4), dtype=np.uint16)
    n = dy*dx
    return np.concatenate((raw[:size], ((total+n//2)//n).astype(np.uint8).ravel()))


def color_tags(space, transfer, primaries, location):
    tags = []
    for option, value in (("-colorspace", space), ("-color_trc", transfer), ("-color_primaries", primaries),
                          ("-chroma_sample_location", location)):
        if value:
            tags.extend([option, value])
    return tags


@dataclass
class ProResRamps:
    primary: Path
    alternate: Path
    use_alternate: np.ndarray


def prores_422_error(path, codes):
    """Compare decoded swatches with independent source Y, Cb, Cr and guards."""
    errors = np.empty(codes.shape[:3], dtype=np.int32)
    with tempfile.TemporaryFile() as decoded:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-xerror", "-i", path,
                        "-pix_fmt", "+yuv422p10le", "-f", "rawvideo", "-"], stdout=decoded, check=True)
        decoded.seek(0)
        for i, page in enumerate(codes):
            frame = decoded.read(448*192*4)
            require(len(frame) == 448*192*4, "short ProRes calibration frame")
            samples = np.frombuffer(frame, "<u2")
            y = samples[:448*192].reshape(192, 448)[:, :432].reshape(24, 8, 9, 48)
            uv = samples[448*192:].reshape(2, 192, 224)[:, :, :216].reshape(2, 24, 8, 9, 24)
            center = y[..., 16:32].transpose(0, 2, 1, 3).reshape(24, 9, 128)
            chroma = uv[..., 6:18].transpose(1, 3, 0, 2, 4).reshape(24, 9, 192)
            actual = np.concatenate((center, chroma), axis=2)
            # Only two guard samples on either side enter interpolation.
            # The remaining samples keep the guard DCT blocks intact.
            neighbors = page[..., 128:].reshape(24, 9, 2, 8, 24)[..., 6:18]
            target = np.concatenate((page[..., :128], neighbors.reshape(24, 9, 192)), axis=2)
            errors[i] = np.abs(actual.astype(np.int32)-target).sum(axis=2)
        require(not decoded.read(1), "extra ProRes calibration frame")
    return errors.reshape(len(codes), -1)


def calibration(clip, count, temp, *, probe=None):
    return calibration_data(clip, count, temp, probe=probe)[:3]


def calibration_data(clip, count, temp, *, probe=None):
    """Read independent YUV codes, preserving the raw source indexes."""
    stream, (sources, _, _) = probe if probe is not None else probe_data(clip, check_rasters=True)
    require(len(sources) == count, "wrong color profile count")
    width, height = stream["width"], stream["height"]
    geometry = display_geometry(stream)
    _, crop, _ = geometry
    fallback = "-", 0, [None]*count, None, 0
    formats = {stream["source_formats"][i] for i in sources}
    if not formats or len({f[1:] for f in formats}) != 1:
        return fallback
    fmt, color_range, space, transfer, primaries, location = stream["source_formats"][sources[0]]
    if color_range not in (None, "tv", "pc"):
        return fallback
    sampling = {"420": (2, 2), "422": (2, 1), "444": (1, 1)}
    layouts = {}
    jpeg = stream.get("codec_name") == "mjpeg"
    prores = (stream.get("codec_name") == "prores" and len(formats) == 1 and
              fmt in ("yuv422p10le", "yuv444p12le", "yuva444p12le") and color_range in (None, "tv"))
    alpha = {} if prores and fmt.startswith("yuva") else None
    for pixel_format, *_ in formats:
        if prores:
            layouts[fmt] = (2 if fmt == "yuv422p10le" else 1, 1)
            continue
        match = re.fullmatch(r"yuvj?(420|422|444)p(10le)?", pixel_format or "")
        if not match:
            return fallback
        layouts[pixel_format] = sampling[match[1]]
        if match[2] or (color_range != "pc" and not pixel_format.startswith("yuvj")):
            jpeg = False
    if len(formats) != 1 and not jpeg:
        return fallback
    sx, sy = (2, 2) if jpeg else layouts[fmt]
    encoder = prores_encoder(clip, stream, sources) if prores else None
    recover_dc = encoder and encoder[1] in ("1", "2") and "prores_packets" in stream
    block_width = 8*sx if prores else 0
    phases = 8*block_width if prores else 4
    ten_bit = fmt.endswith("10le")
    dtype = "<u2" if ten_bit or prores else "u1"
    left, top, w, h = crop
    x0, y0 = math.floor(left), math.floor(top)
    cols, rows = math.ceil(left+w)-x0, math.ceil(top+h)-y0
    # Each distinct combination reserves all of its positions, including
    # those unused in the crop. Keep the intermediate strip offsets exact.
    index_dtype = np.int64 if rows*cols*len(set(sources))*phases > np.iinfo(np.int32).max else np.int32
    local = geometry[0], (left-x0, top-y0, w, h), geometry[2]
    groups = {}
    for i in sorted(set(sources)):
        groups.setdefault(stream["source_formats"][i][0], []).append(i)
    blocks = []
    planes = {}
    offset = 0
    for pixel_format, ordered in groups.items():
        dx, dy = layouts[pixel_format]
        cw, ch = (width+dx-1)//dx, (height+dy-1)//dy
        length = (width*height*(2 if alpha is not None else 1)+2*cw*ch)*np.dtype(dtype).itemsize
        with tempfile.TemporaryFile() as output:
            # All selected samples in this group already have pixel_format.
            # Only discarded frames may need a format conversion.
            target = pixel_format if stream.get("changing_rasters") else "+"+pixel_format
            decode_sources(clip, stream, ordered, ["-pix_fmt", target, "-f", "rawvideo", "-"], stdout=output)
            require(output.tell() == len(ordered)*length, "wrong YUV raster count")
            output.seek(0)
            for i in ordered:
                raw = np.frombuffer(output.read(length), dtype)
                if alpha is not None:
                    # Alpha is full range. Keep its high ten bits independently
                    # of luma/chroma deduplication and the display transform.
                    a = raw[-width*height:].reshape(height, width)
                    alpha[i] = a[y0:y0+rows, x0:x0+cols] >> 2
                    raw = raw[:-width*height]
                if jpeg:
                    raw = jpeg_420(raw, width, height, dx, dy)
                plane = np.empty((rows, cols), dtype=index_dtype)
                row = 0
                bounds = x0, y0, cols, rows
                means = None
                if recover_dc:
                    pos, size = stream["prores_packets"][i]
                    with Path(clip).open("rb") as file:
                        file.seek(pos)
                        means = block_means(file.read(size), width, height)
                strips = (prores_blocks(raw, width, height, sx, bounds, means) if prores else
                          calibration_blocks(raw, width, height, sx, sy, bounds))
                for values, inverse, phase in strips:
                    blocks.append(values)
                    plane[row:row+len(phase)] = (offset+inverse)*phases+phase
                    offset += len(values)
                    row += len(phase)
                planes[i] = plane

    # Reuse swatches across strips and frames, retaining the position
    # of each luma pixel within its original chroma cell.
    colors, inverse = np.unique(np.concatenate(blocks), axis=0, return_inverse=True)
    remap = inverse.ravel().astype(index_dtype)*phases
    for plane in planes.values():
        for row in range(0, rows, 64):
            part = plane[row:row+64]
            part[:] = remap[part//phases] + part%phases
    ramp = temp / "ramp.mp4"
    columns = 9 if block_width == 16 else 56
    per_page = 24*columns
    pages = (len(colors)+per_page-1)//per_page
    codes = np.resize(colors, (pages, 24, columns, colors.shape[1]))
    full = color_range == "pc" or fmt.startswith("yuvj")
    tags = ["-color_range", "pc" if full else "tv"]
    # AVFoundation defaults untagged ProRes to 709 above SD. The
    # 448x192 calibration movie would otherwise default to 601.
    if prores:
        if "id" in stream:
            space = prores_matrix(clip, int(stream["id"], 0), space)
        if space is None and (width > 704 or height > 576):
            space = "bt709"
    tags.extend(color_tags(space, transfer, primaries, location))
    if prores:
        ramp = temp / "ramp.mov"
        prores_ramp(ramp, codes, sx, tags, alpha is not None, encoder=encoder)
        if encoder and encoder[0] == "prores_aw" and encoder[1] in ("0", "1", "2"):
            # Low-rate re-encoding can discard an entire alternating block.
            # Keep the matching encoder on ties, including exact round trips.
            error = prores_422_error(ramp, codes[..., :512])
            if error.any():
                alternate = temp / "alternate.mov"
                # Standard already preserves fine detail. If a block changes,
                # avoid a second rate-controlled quantization of its texture.
                fallback_encoder = None if encoder[1] == "2" else ("prores_videotoolbox", encoder[1])
                prores_ramp(alternate, codes[..., :512], sx, tags, False, encoder=fallback_encoder)
                better = prores_422_error(alternate, codes[..., :512]) < error
                if better.any():
                    ramp = ProResRamps(ramp, alternate, better)
        return (ramp, pages+int(alpha is not None), [(planes[i], local) for i in sources],
                [alpha[i] for i in sources] if alpha is not None else None, block_width)
    if jpeg:
        # Identical YCbCr codes in lossless AVC and JPEG do not necessarily
        # yield the same platform RGB bytes, even with constant chroma.
        mjpeg_ramp(ramp, codes, sx, sy, tags)
        return ramp, pages, [(planes[i], local) for i in sources], None, 0
    params = "lossless=1:pools=1:log-level=error" + (":range=full" if full else "")
    codec = (["-c:v", "libx265", "-tag:v", "hvc1", "-x265-params", params]
             if ten_bit else ["-c:v", "libx264", "-qp", "0"])
    # Stage synthetic frames one at a time rather than retaining a second
    # full raw movie in memory for large, highly varied neighborhoods.
    with tempfile.TemporaryFile() as data:
        for page in codes:
            data.write(page[..., 0].repeat(8, 0).repeat(8, 1).tobytes())
            data.writelines(chroma_tiles(page, sx, sy))
        data.seek(0)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", fmt, "-s", "448x192",
                        "-framerate", "1", *tags, "-i", "-", *codec, "-g", "1", "-pix_fmt", "+"+fmt, *tags, ramp],
                       stdin=data, check=True)
    return ramp, pages, [(planes[i], local) for i in sources], None, 0


def calibrated_frames(table, planes, alpha=None):
    """Render calibrated samples without using pixels from the platform decoder."""
    for indexes, geometry in planes:
        require(geometry == planes[0][1] and indexes.shape == planes[0][0].shape, "inconsistent calibration geometry")
        require(0 <= indexes.min() and indexes.max() < len(table), "invalid calibration index")

    def frames():
        from PIL import Image
        for i, (indexes, _) in enumerate(planes):
            rgb = table[indexes]
            if alpha is not None:
                image = Image.fromarray(rgb)
                image.putalpha(Image.fromarray(alpha[i]))
                rgb = np.asarray(visible_rgb(image))
            yield rgb

    return display_srgb(frames(), planes[0][1], planes[0][0].shape, len(planes))


def display_srgb(frames, geometry, shape, count):
    """Apply the display mapping after converting coded samples to sRGB."""
    from PIL import Image
    size, crop, matrix = geometry
    a, b, c, d = matrix
    if geometry == (size, (0, 0, *size), (1, 0, 0, 1)) and shape == size[::-1]:
        return list(frames)
    if sorted(map(abs, matrix)) == [0, 0, 1, 1] and abs(a*d-b*c) == 1:
        return [np.asarray(display_frame(Image.fromarray(rgb), geometry)) for rgb in frames]

    # Core Graphics chooses different filters even for one 16.16 tick of
    # scale difference. Submit the exact mapping, not a rounded resize.
    width, height = size
    rows, columns = shape
    left, top, w, h = map(float, crop)
    a, b, c, d = map(float, matrix)
    config = dict(width=width, height=height, columns=columns, rows=rows, left=left, top=top,
                  cropWidth=w, cropHeight=h, a=a, b=b, c=c, d=d, count=count)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "display.json").write_text(json.dumps(config))
        # Stage BGRA in bounded strips, without a second full coded raster.
        stride = min(rows, max(1, 131072//columns))
        bgra = np.empty((stride, columns, 4), dtype=np.uint8)
        bgra[..., 3] = 255
        for i, rgb in enumerate(frames):
            with (root / f"{i}.bgra").open("wb") as output:
                for row in range(0, rows, stride):
                    part = rgb[row:row+stride]
                    bgra[:len(part), :, :3] = part[..., ::-1]
                    bgra[:len(part)].tofile(output)
        data = subprocess.check_output(["swift", Path(__file__).with_name("video_display.swift"), root], timeout=90)
    rendered = np.frombuffer(data, np.uint8).reshape(count, height, width, 4)
    return list(rendered[:, :, :, 2::-1])


def prores_encoder(clip, stream, sources):
    """Match the selected progressive ProRes frame headers and luma matrix."""
    packets = stream.get("prores_packets")
    # Encoder profile, frame version, chroma/interlace bits, luma matrix prefix.
    profiles = {"apco": ("0", 0, 0x80, bytes([4, 7, 9, 11, 13, 14, 63, 63])),
                "apcs": ("1", 0, 0x80, bytes([4, 5, 6, 7, 9, 11, 13, 15])),
                "apcn": ("2", 0, 0x80, bytes([4, 4, 5, 5, 6, 7, 7, 9])),
                "apch": ("3", 0, 0x80, bytes([4]*8)),
                "ap4h": ("4", 1, 0xc0, bytes([4]*8)),
                "ap4x": ("5", 1, 0xc0, bytes([2]*8))}
    tag = stream.get("codec_tag_string")
    if not packets or tag not in profiles:
        return None
    profile, expected_version, layout, first_row = profiles[tag]
    selected = None
    with Path(clip).open("rb") as file:
        for index in sorted(set(sources)):
            pos, size = packets.get(index, (-1, 0))
            if pos < 0 or size < 152:
                return None
            file.seek(pos)
            header = file.read(152)
            if len(header) != 152:
                return None
            length, marker, extent, version, vendor, width, height = struct.unpack_from(">I4sHH4sHH", header)
            if (length != size or marker != b"icpf" or extent != 148 or version != expected_version or
                    (width, height) != (stream["width"], stream["height"]) or header[20] & 0xcc != layout or
                    header[27] & 3 != 3):
                return None
            expected = first_row
            if vendor == b"apl0":
                encoder = "prores_videotoolbox"
            elif vendor == b"fmpg" and layout == 0x80:
                encoder = "prores_aw"
                if tag == "apco":
                    # Proxy differs from Apple's luma matrix at column 7.
                    expected = bytes([4, 7, 9, 11, 13, 14, 15, 63])
            else:
                return None
            if header[28:36] != expected or (selected is not None and selected != encoder):
                return None
            selected = encoder
    return (selected, profile) if selected else None


def prores_input(raw, sx):
    """Reduce 12-bit 4444 samples to the ten-bit encoder input range."""
    return np.minimum((raw+2) >> 2, 1023) if sx == 1 else raw


def prores_patterns():
    axis = 1-2*((np.arange(8)//np.array([8, 4, 2, 1])[:, None]) % 2)
    return (axis[:, None, :, None]*axis[None, :, None, :]).reshape(16, 64)[1:]


def prores_lt_candidates(samples, means=None):
    """Quantization can erase the alternating pattern or reverse some signs."""
    span = np.ptp(samples, axis=1)
    half = np.zeros(len(samples), bool)
    if means is not None:
        half = abs(means.astype(int) % DC_UNIT-DC_UNIT//2) <= DC_UNIT//4
    rows = np.flatnonzero(((span > 0) | half) & (span <= 16))
    if not len(rows):
        return (), rows
    blocks = samples[rows].astype(np.int32)
    patterns = prores_patterns()
    scores = blocks @ patterns.T
    best = np.argmax(abs(scores), axis=1)
    peak = scores[np.arange(len(rows)), best]
    keep = (peak != 0) | half[rows]
    rows = rows[keep]
    if not len(rows):
        return (), rows
    blocks = blocks[keep]
    peak = peak[keep]
    pattern = np.sign(peak[:, None])*patterns[best[keep]]
    # For a fully flattened half-code block try the finest checkerboard.
    # The sign of this test pattern is immaterial if all AC terms vanish.
    pattern[peak == 0] = patterns[-1]
    pages = []
    # Quantization can move either an integer or a half-integer mean by
    # a quarter code. Keep both hypotheses and verify before accepting.
    for fractional in (False, True):
        use = half[rows] if fractional else peak != 0
        if not use.any():
            continue
        indexes = rows[use]
        center = (means[indexes, None]//DC_UNIT+0.5 if fractional else
                  np.rint(blocks[use].mean(axis=1, keepdims=True)))
        for amplitude in range(1, 5):
            page = samples.copy()
            page[indexes] = (center+(amplitude-0.5*fractional)*pattern[use]).clip(0, 1023)
            pages.append(page)
    return tuple(pages), rows


def prores_candidates(blocks):
    """Propose two-level 8x8 tiles, with periodic completion of missing signs."""
    lo = blocks.min(axis=1, keepdims=True)
    hi = blocks.max(axis=1, keepdims=True)
    distance = np.minimum(blocks-lo, hi-blocks).max(axis=1)
    rows = np.flatnonzero((distance > 0) & (distance <= 4))
    candidate = blocks.copy()
    if not len(rows):
        return (), rows

    delta = 2*blocks[rows].astype(np.int32)-lo[rows]-hi[rows]
    signs = np.sign(delta)
    # Row correlation cannot resolve an entire row or column of midpoints.
    # Try aligned dyadic stripes and checkerboards, widest cells first.
    patterns = prores_patterns()
    scores = signs @ patterns.T
    best = np.argmax(abs(scores), axis=1)
    score = scores[np.arange(len(rows)), best]
    matched = abs(score) == np.count_nonzero(signs, axis=1)
    periodic = rows[matched]
    pattern = np.sign(score[matched, None])*patterns[best[matched]]
    candidate[periodic] = np.where(pattern > 0, hi[periodic], lo[periodic])

    # For nonperiodic near-binary blocks, weight each row by signed
    # agreement with the known positions of the row being filled.
    other = ~matched & (distance[rows] <= 2)
    if other.any():
        known = signs[other].reshape(-1, 8, 8)
        votes = (known @ known.transpose(0, 2, 1)) @ known
        high = np.where(known == 0, votes, known).reshape(-1, 64) >= 0
        indexes = rows[other]
        candidate[indexes] = np.where(high, hi[indexes], lo[indexes])
    # Try the original endpoints first. Ringing can spread them farther
    # apart, so also test the median excursion from the block midpoint.
    eligible = rows[matched | other]
    if len(periodic):
        amplitude = np.maximum(1, np.rint(np.median(abs(delta[matched]), axis=1)/2))
        middle = (lo[periodic].astype(np.int32)+hi[periodic])/2
        estimate = np.rint(middle+amplitude[:, None]*pattern).clip(0, 1023)
        if not np.array_equal(estimate, candidate[periodic]):
            alternate = candidate.copy()
            alternate[periodic] = estimate
            return (candidate, alternate), eligible
    return (candidate,), eligible


def prores_tiles(frame, sx):
    """Expose all three color planes as complete 8x8 tiles."""
    if sx == 1:
        return frame.reshape(3, 24, 8, 56, 8).transpose(0, 1, 3, 2, 4).reshape(-1, 64)
    y = frame[:448*192].reshape(24, 8, 56, 8).transpose(0, 2, 1, 3)
    uv = frame[448*192:].reshape(2, 24, 8, 28, 8).transpose(0, 1, 3, 2, 4)
    return np.concatenate((y.reshape(-1, 64), uv.reshape(-1, 64)))


def prores_bytes(tiles, sx):
    if sx == 1:
        return tiles.reshape(3, 24, 56, 8, 8).transpose(0, 1, 3, 2, 4).tobytes()
    y = tiles[:24*56].reshape(24, 56, 8, 8).transpose(0, 2, 1, 3)
    uv = tiles[24*56:].reshape(2, 24, 28, 8, 8).transpose(0, 1, 3, 2, 4)
    return y.tobytes()+uv.tobytes()


def prores_422_page(raw, codec, folder, *, lt=False):
    """Verify Y, Cb and Cr candidates in their own planes and slice positions."""
    y = raw[..., :128].reshape(24, 9, 8, 16).transpose(0, 2, 1, 3)
    y = np.pad(y.reshape(192, 9, 16), ((0, 0), (0, 0), (16, 16)), mode="edge")
    y = np.pad(y.reshape(192, 432), ((0, 0), (0, 16)), mode="edge")
    uv = raw[..., 128:512].reshape(24, 9, 2, 8, 24).transpose(2, 0, 3, 1, 4)
    uv = np.pad(uv.reshape(2, 192, 216), ((0, 0), (0, 0), (0, 8)), mode="edge")
    blocks = prores_tiles(np.concatenate((y.ravel(), uv.ravel())), 2)
    means = page_means(raw[..., 512:]) if raw.shape[-1] > 512 else None
    return verified_prores_page(blocks, 2, codec, folder, lt=lt, means=means)


def page_means(dc):
    """Use the same guard positions and plane order as prores_422_page."""
    y = np.pad(dc[..., :2], ((0, 0), (0, 0), (2, 2)), mode="edge").reshape(24, 54)
    uv = dc[..., 2:].reshape(24, 9, 2, 3).transpose(2, 0, 1, 3).reshape(2, 24, 27)
    return np.concatenate((np.pad(y, ((0, 0), (0, 2)), mode="edge").ravel(),
                           np.pad(uv, ((0, 0), (0, 0), (0, 1)), mode="edge").ravel()))


def decoded_means(path):
    packets = ffprobe(path, "packet=pos,size")["packets"]
    with path.open("rb") as file:
        for packet in packets:
            file.seek(int(packet["pos"]))
            dc = block_means(file.read(int(packet["size"])), 448, 192)
            yield np.concatenate((dc[..., :2].ravel(), dc[..., 2:].transpose(2, 0, 1).ravel()))


def prores_444_levels(blocks):
    """Estimate each periodic level before rounding individual 12-bit samples."""
    patterns = prores_patterns()
    samples = blocks.astype(np.int32)
    scores = samples @ patterns.T
    pattern = patterns[np.argmax(abs(scores), axis=1)]
    # Every nonconstant pattern has 32 samples in each phase. Average
    # them in source precision, then reduce to the ten-bit input grid.
    high = (samples*(pattern > 0)).sum(axis=1, keepdims=True)
    low = samples.sum(axis=1, keepdims=True)-high
    levels = (np.where(pattern > 0, high, low)+64)//128
    return np.minimum(levels, 1023).astype("<u2")


def prores_matrix_samples(samples, *, reverse=False, depth=10):
    """Convert planar YUV triples in one batch, retaining the 16-bit result."""
    source, target = ("bt709", "smpte170m") if reverse else ("smpte170m", "bt709")
    fmt = "yuv444p16le" if reverse else f"yuv444p{depth}le"
    _, height, width = samples.shape
    raw = subprocess.check_output([
        "ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", fmt,
        "-s", f"{width}x{height}", "-colorspace", source, "-i", "-", "-colorspace", target,
        "-pix_fmt", "yuv444p16le", "-f", "rawvideo", "-"], input=samples.astype("<u2", copy=False).tobytes())
    return np.frombuffer(raw, "<u2").reshape(samples.shape)


def prores_709_page(levels):
    """Try a BT.601 to BT.709 conversion without truncating its output."""
    samples = np.frombuffer(prores_bytes(levels, 1), "<u2").reshape(3, 192, 448)
    return prores_tiles(prores_matrix_samples(samples).ravel(), 1)


def prores_709_fits(blocks):
    """Recover a pair of colors on the input grid before matrix conversion."""
    cells = blocks.reshape(3, -1, 64).astype(np.int32)
    patterns = prores_patterns()
    scores = cells @ patterns.T
    # A matrix mixes the planes, so use one pattern for all three.
    pattern = patterns[np.argmax((scores**2).sum(axis=0), axis=1)]
    # Each phase contains 32 samples. Scale their 12-bit averages by 16.
    sums = (cells*(pattern > 0)).sum(axis=2)
    targets = np.stack((sums, cells.sum(axis=2)-sums), axis=2).reshape(3, 1, -1)/2
    inverse = prores_matrix_samples(np.rint(targets), reverse=True)
    # Preserve the original ten-bit hypotheses first. A twelve-bit
    # source can retain a common fractional offset in both phases.
    inverse = inverse.astype(np.int32)
    offsets = (np.indices((7, 7, 7), dtype=np.int32)-3).reshape(3, -1, 1)
    for low in range(4):
        centers = (inverse-16*low+32)//64
        codes = (centers+offsets).clip(0, 1023)
        converted = (prores_matrix_samples(codes*4+low, depth=12) if low else
                     prores_matrix_samples(codes))
        yield from prores_color_pairs(converted, targets, pattern, blocks.shape)


def prores_color_pairs(converted, targets, pattern, shape):
    """Rank forward conversions, retrying one phase at a time."""
    cost = np.sum((converted-targets)**2, axis=0)
    columns = np.arange(cost.shape[1])
    # Near clipping several inputs can yield almost identical colors.
    # Hold one phase fixed while retrying the other, bounding the page
    # count to 11 instead of taking the Cartesian product.
    for rank in range(6):
        index = cost.argmin(axis=0)
        pair = converted[:, index, columns].reshape(3, -1, 2)
        cost[index, columns] = np.inf
        if rank == 0:
            best = pair
            yield np.where(pattern > 0, best[..., :1], best[..., 1:]).reshape(shape)
        else:
            yield np.where(pattern > 0, pair[..., :1], best[..., 1:]).reshape(shape)
            yield np.where(pattern > 0, best[..., :1], pair[..., 1:]).reshape(shape)


def verified_prores_page(blocks, sx, codec, folder, *, lt=False, means=None, wide=False, alpha=False):
    """Keep a candidate only if all 64 decoded codes match at source precision."""
    samples = prores_input(blocks, sx)
    candidates, rows = prores_candidates(samples)
    if lt or means is not None:
        extra, extra_rows = prores_lt_candidates(samples, means)
        candidates += extra
        rows = np.union1d(rows, extra_rows)
    joint = [None]*len(candidates)
    if wide:
        levels = prores_444_levels(blocks)
        # Flat chroma has no phase to recover. Different matrix inputs
        # can yield identical 12-bit codes but different platform RGB.
        chroma = levels.reshape(3, -1, 64)[1:]
        alternating = np.any(np.ptp(chroma, axis=2) != 0, axis=0)
        samples = samples << 6
        candidates = tuple(page << 6 for page in (*candidates, levels))
        candidates += (prores_709_page(levels),)
        joint.extend([alternating, alternating])
        if alpha:
            # With alpha, FFmpeg can feed 16-bit converted YUV to the
            # encoder. Try the complete triple before per-plane matches.
            fits = tuple(prores_709_fits(blocks))
            candidates = fits+candidates
            joint = [np.ones_like(alternating)]*len(fits)+joint
        rows = np.arange(len(blocks))
    if not len(rows):
        return prores_bytes(samples, sx)
    fmt = "yuv422p10le" if sx == 2 else "yuv444p16le" if wide else "yuv444p10le"
    decoded_fmt = "yuv422p10le" if sx == 2 else "yuv444p12le"
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        ramp = Path(temp) / "tiles.mov"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", fmt,
                        "-s", "448x192", "-framerate", "1", "-i", "-", *codec, ramp],
                       input=b"".join(prores_bytes(page, sx) for page in candidates), check=True)
        decoded = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-xerror", "-i", ramp,
                                           "-pix_fmt", "+"+decoded_fmt, "-f", "rawvideo", "-"])
        dc = list(decoded_means(ramp)) if means is not None else [None]*len(candidates)
    frames = np.frombuffer(decoded, "<u2").reshape(len(candidates), blocks.size)
    for page, frame, recovered, eligible in zip(candidates, frames, dc, joint, strict=True):
        verified = prores_tiles(frame, sx)
        if eligible is not None:
            # A matrix conversion couples the three planes. Partial matches
            # can shift sRGB rounding even with one exact chroma block.
            matched = np.all(verified == blocks, axis=1).reshape(3, -1)
            exact = np.tile(eligible & matched.all(axis=0), 3)[rows]
        else:
            exact = np.all(verified[rows] == blocks[rows], axis=1)
        if means is not None:
            exact &= recovered[rows] == means[rows]
        samples[rows[exact]] = page[rows[exact]]
        rows = rows[~exact]
    return prores_bytes(samples, sx)


def prores_ramp(ramp, codes, sx, tags, alpha, *, encoder=None):
    """Measure straight sRGB on opaque tiles, then alpha on a separate page."""
    wide = (sx == 1 and encoder is not None and encoder[0] == "prores_videotoolbox" and
            "-colorspace" in tags and tags[tags.index("-colorspace")+1] == "bt709")
    shift = 6 if wide else 0
    fmt = "yuv422p10le" if sx == 2 else ("yuva" if alpha else "yuv")+"444p"+("16le" if wide else "10le")
    opaque = np.full((192, 448), 1023 << shift, dtype="<u2")
    codec = (["-c:v", encoder[0], "-profile:v", encoder[1]] if encoder else
             ["-c:v", "prores_ks", "-profile:v", "3" if sx == 2 else "4",
              "-alpha_bits", "16" if alpha else "0", "-qscale:v", "1", "-quant_mat", "default"])
    with tempfile.TemporaryFile() as data:
        for raw in codes:
            if sx == 2:
                data.write(prores_422_page(raw, codec, ramp.parent, lt=encoder == ("prores_aw", "1")))
                continue
            blocks = raw.reshape(24, 56, 3, 64).transpose(2, 0, 1, 3).reshape(-1, 64)
            data.write(verified_prores_page(blocks, sx, codec, ramp.parent, wide=wide, alpha=alpha))
            if alpha:
                data.write(opaque.tobytes())
        if alpha:
            for value in (64, 512, 512):
                data.write(np.full_like(opaque, value << shift).tobytes())
            tiles = np.resize(np.arange(1024, dtype="<u2") << shift, (24, 56))
            data.write(tiles.repeat(8, 0).repeat(8, 1).tobytes())
        data.seek(0)
        # AVFoundation can ignore a matrix present only in the frame header.
        mov = ["-movflags", "write_colr"] if "-colorspace" in tags else []
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", fmt,
                        "-s", "448x192", "-framerate", "1", *tags, "-i", "-", *codec, *tags, *mov, ramp],
                       stdin=data, check=True)



def prores_srgb(clip, stream, sources, transforms):
    """Convert straight RGB before compositing on the sRGB white backing."""
    from PIL import Image, ImageCms

    def frames(decoded):
        for index, transform in zip(sources, transforms, strict=True):
            with Image.open(decoded[index]) as image:
                require(image.size == (stream["width"], stream["height"]), "wrong decoded raster")
                rgb = ImageCms.applyTransform(image.convert("RGB"), transform)
                if (stream["source_formats"][index][0] or "").startswith("yuva"):
                    require("A" in image.getbands(), "missing ProRes alpha")
                    rgb.putalpha(image.getchannel("A"))
                yield np.asarray(visible_rgb(rgb))

    geometry = display_geometry(stream)
    with tempfile.TemporaryDirectory() as temp:
        decoded = source_pngs(clip, stream, sources, Path(temp))
        return display_srgb(frames(decoded), geometry, (stream["height"], stream["width"]), len(sources))


def read_swatch_profiles(clip, times, ramp, pages, block_width=0):
    if isinstance(ramp, ProResRamps):
        profiles, table = read_swatch_profiles(clip, times, ramp.primary, pages, block_width)
        _, other = read_swatch_profiles(clip, [], ramp.alternate, pages, block_width)
        return profiles, np.where(ramp.use_alternate[..., None, None], other, table)
    options = ["--prores422"] if block_width == 16 else ["--prores444"] if block_width else []
    result = subprocess.run(["swift", Path(__file__).with_name("video_profiles.swift"), clip, ramp, str(pages),
                             *options, *map(str, times)],
                            check=True, stdout=subprocess.PIPE, timeout=90)
    profiles = result.stdout.splitlines()
    require(len(profiles) == len(times)+pages, "missing video color profile")
    raw = b"".join(base64.b64decode(line, validate=True) for line in profiles[len(times):])
    shape = {16: (24*9, 128, 3), 8: (24*56, 64, 4), 0: (24*56, 4, 3)}[block_width]
    table = np.frombuffer(raw, np.uint8).reshape(pages, *shape)
    return profiles[:len(times)], table


def video_profiles(clip, times):
    """Build source-to-sRGB transforms without reading native patch data."""
    from PIL import ImageCms
    probe = probe_data(clip, check_rasters=True)
    stream, (sources, _, _) = probe
    require(len(sources) == len(times), "wrong color profile count")
    with tempfile.TemporaryDirectory() as temp:
        ramp, pages, planes, alpha, block_width = calibration_data(clip, len(times), Path(temp), probe=probe)
        profiles, table = read_swatch_profiles(clip, times, ramp, pages, block_width=block_width)
    if pages:
        if alpha is not None:
            transfer = table[-1, :1024, 0, 3]
            alpha = [transfer[a] for a in alpha]
            table = table[:-1]
        table = table[..., :3]
        return [(None, rgb) for rgb in calibrated_frames(table.reshape(-1, 3), planes, alpha)]
    srgb = ImageCms.createProfile("sRGB")
    transforms = {}
    for profile in set(profiles):
        source = ImageCms.getOpenProfile(io.BytesIO(base64.b64decode(profile, validate=True)))
        transforms[profile] = ImageCms.buildTransform(source, srgb, "RGB", "RGB")
    if stream.get("codec_name") == "prores" and any(
            (stream["source_formats"][i][0] or "").startswith("yuva") for i in sources):
        frames = prores_srgb(clip, stream, sources, [transforms[p] for p in profiles])
        return [(None, rgb) for rgb in frames]
    return [(transforms[p], None) for p in profiles]


def srgb_pixels(image, profile):
    """Apply after verify_clip has bound the PNG to this presentation frame."""
    from PIL import ImageCms
    transform, calibrated = profile
    if calibrated is not None:
        return calibrated
    return np.asarray(ImageCms.applyTransform(image, transform))


def verify_pixels(actual, directory, indexes, seen=None, profiles=None):
    """Compare both temporal planes, including the implicit tail, to decoded PNGs."""
    from PIL import Image
    start = 0
    if seen is None:
        seen = {}
    values = normalized_bytes()
    slots = actual["slots"]
    plane_index = 0
    for _, h, w in actual["grid"]:
        n = h*w*4
        group = actual["patches"][start:start+n].reshape(h, w, 2, 2, 2, 16, 16, 3)
        planes = group.transpose(4, 0, 2, 5, 1, 3, 6, 7).reshape(2, h*32, w*32, 3)
        for plane in planes:
            frame = next(indexes, None)
            require(frame is not None, "missing frame index")
            require(np.all((plane >= -1) & (plane <= 1)), "patch outside normalized range")
            pixels = np.rint((plane+1)*127.5).astype(np.uint8)
            require(np.array_equal(plane, values[pixels]), "invalid normalized byte")
            # Repeated edits can present one source frame at multiple PNG indexes.
            identity = slots[min(plane_index, len(slots)-1)] if slots else frame
            plane_index += 1
            if identity in seen:
                require(plane.tobytes() == seen[identity], f"repeated frame {identity} differs")
            else:
                seen[identity] = plane.tobytes()
            with Image.open(directory / f"{frame+1}.png") as source:
                require(source.size == (w*32, h*32), "expected original-size frame")
                expected = visible_rgb(source)
                if profiles is not None:
                    # Processor PNGs preserve FFmpeg RGB codes. The native
                    # patch input is rendered to an sRGB bitmap by Core Graphics.
                    expected = srgb_pixels(expected, profiles[frame])
                error = np.abs(pixels.astype(np.int16) - np.asarray(expected))
                if actual["slots"]:
                    require(error.max() <= 16 and error.mean() < .25, f"wrong decoded frame {frame}")
                else:
                    require(not error.any(), f"wrong image pixels {frame}")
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


def weight_shards(native):
    require(isinstance(native, list), "weight manifest")
    shards, seen = {}, set()
    for entry in native:
        require(isinstance(entry, list) and len(entry) == 3, "weight entry")
        name, size, digest = entry
        require(isinstance(name, str) and name and name not in seen, "empty or duplicate weight name")
        seen.add(name)
        require(not set(name.split("/")) & {"", ".", ".."} and "\\" not in name, "weight path")
        require(type(size) is int and 0 <= size < 2**64 and isinstance(digest, str) and
                re.fullmatch("[0-9a-f]{64}", digest), "invalid file metadata")
        if name.endswith(".safetensors") and "/" not in name:
            require(size > 0, "empty shard")
            shards[name] = digest
    require(shards, "empty weight manifest")
    return shards


def check_weights(native, reference, sizes=None):
    require(weight_shards(native) == reference, "different checkpoint weights")
    # Legacy captures record only SHA-256. New full references also bind lengths.
    if sizes is not None:
        require(isinstance(sizes, dict) and all(type(n) is int for n in sizes.values()) and
                sizes == {name: n for name, n, _ in native if name in reference}, "different shard sizes")


def export_identity(info):
    require(info["run"] == "export" and info["source"] == "cold", "wrong export origin")
    config = info["config"]
    require(isinstance(config, str) and re.fullmatch(
        r"mode=native kv=(bf16|int8) rows=8 prefill=2048 overlap=0 "
        r"ram=0 disk=0 feature_ram=0 feature_disk=0", config), "wrong export config")
    weight_shards(info["weights"])
    return config, sorted(info["weights"])


def check_archive(ref, fields=None):
    names = ref.zip.namelist()
    require(all(name.endswith(".npy") for name in names) and len(set(names)) == len(names),
            "invalid or duplicate NPZ member")
    if fields is not None:
        require(set(names) == {key+".npy" for key in fields}, "wrong NPZ fields")
    arrays = {}
    for name in names:
        with ref.zip.open(name) as stream:
            arrays[name[:-4]] = np.lib.format.read_array(stream, allow_pickle=False)
            require(not stream.read(1), f"trailing bytes in {name}")
    return arrays


def check_features(actual, seen):
    """Compare repeated native segments within one fixed matrix, never across models."""
    offset = 0
    for _, h, w in actual["grid"]:
        end = offset + h*w
        patches = actual["patches"][4*offset:4*end]
        key = (h, w, hashlib.sha256(patches).digest())
        features = actual["features"][offset:end].tobytes()
        require(seen.setdefault(key, features) == features, "different features for identical patches")
        offset = end


def audit(root, expected, reference=None, pins=None, measure_vision=False, tokenizer=None, check_matrix=False):
    require(not check_matrix or not (reference or pins or measure_vision), "matrix check requires native exports only")
    pieces = vocabulary(tokenizer or root / "tiktoken.model")
    codes = expected_codes(expected, "video")
    verify_codes(expected.parent, codes)
    passed = True
    require(not measure_vision or reference, "missing vision capture")
    if reference:
        meta = manifest(reference / "manifest.json")
        require(meta["vision_only"] is measure_vision, "wrong reference scope")
        require(pins and meta["versions"] == pins and pins["dtype"] == "bfloat16" and
                all(isinstance(pins[k], str) and pins[k].strip() for k in ("transformers", "processor", "snapshot")),
                "unpinned upstream")
    identity = None
    video_planes, features = {}, {}
    profiles = None
    cases = CASES + ("duplicate",) if check_matrix else CASES
    for case in cases:
        path = root / case
        info = manifest(path / "manifest.json")
        actual = arrays(path, info)
        text = answer(info, pieces)
        current = export_identity(info)
        require(identity is None or current == identity, "inconsistent native exports")
        identity = current
        if check_matrix:
            check_features(actual, features)
            if case == "duplicate":
                require(info["frames"] == 0 and len(actual["grid"]) == 2, "duplicate image count")
                verify_pixels(actual, expected.parent, iter([0]*4))
                continue
        else:
            result = score(text, expected_codes(expected, case))
            print(case, result)
            passed &= result["passed"] and result["codes_only"]
        if case in ("video", "paired"):
            if case == "video":
                verify_clip(expected.parent, len(codes))
            slots, times, indexes = fixture_plan(expected.parent, len(codes), case == "paired")
            require(info["frames"] == len(set(indexes)) and len(info["videos"]) == 1, "frame count")
            require(actual["slots"] == slots and actual["times_us"] == times,
                    "wrong video time slots")
            require(len(actual["grid"]) == (len(slots)+1)//2, "temporal group count")
            require(all((h,w)==(6,14) for _,h,w in actual["grid"]), "unexpected video resizing")
            if profiles is None:
                # fixture_plan has verified the one-second presentation clock.
                profiles = video_profiles(expected.parent / "clip.mp4", [i*1000000 for i in range(len(codes))])
            verify_pixels(actual, expected.parent, iter(indexes + indexes[-1:]*(len(indexes)%2)),
                          video_planes, profiles)
        else:
            require(not info["videos"] and info["frames"] == 0, "image with video metadata")
            indexes = (0,) if case == "image" else range(0, len(codes), len(codes)//3)
            verify_pixels(actual, expected.parent, iter(i for i in indexes for _ in range(2)))
        if reference:
            if not measure_vision:
                if "weight_sizes" in meta:
                    require(isinstance(meta["weight_sizes"], dict), "invalid shard sizes")
                check_weights(info["weights"], meta["weights"], meta.get("weight_sizes"))
            with np.load(reference / f"{case}.npz", allow_pickle=False) as ref:
                fields = VISION + STAGES[:2] if measure_vision else DISCRETE + STAGES
                data = check_archive(ref, fields)
                limits = None if measure_vision else meta["limits"][case]
                print(case, "vision measurements" if measure_vision else "acceptance",
                      compare(actual, data, limits, measure_vision))
    if check_matrix:
        print("Native matrix consistency passed (OCR accuracy not evaluated)")
    else:
        require(passed, "OCR content failed independently of cache replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--expected", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="Pinned tiktoken.model for older exports")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--pins", type=Path)
    parser.add_argument("--measure-vision", action="store_true")
    parser.add_argument("--check-matrix", action="store_true",
                        help="Check five native exports independently of OCR accuracy")
    args = parser.parse_args()
    if args.check_matrix and (not args.expected or args.reference or args.pins or args.measure_vision):
        parser.error("--check-matrix requires --expected and native exports only")
    if args.expected:
        audit(args.root, args.expected, args.reference, manifest(args.pins) if args.pins else None,
              args.measure_vision, args.tokenizer, args.check_matrix)
    elif args.reference or args.pins or args.measure_vision or args.tokenizer:
        parser.error("reference comparison requires --expected")
    else:
        generate(args.root)
