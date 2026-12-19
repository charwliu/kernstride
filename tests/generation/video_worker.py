"""Run with a Metal build directory and ffmpeg with libx264 and libx265, NumPy and Pillow."""
from fractions import Fraction
from io import BytesIO
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from visual_edits import boxes, child, read_edits
from visual_reference import clip_frames, fixture_plan, verify_clip
from visual_sampling import probe, probe_data

exe = Path(sys.argv[1]).resolve() / "kernstride"


def run(*args):
    result = subprocess.run(args, env=dict(os.environ, KS_VISION_AUDIT="1"),
                            capture_output=True, text=True, timeout=45)
    assert not result.returncode, (args, result.stdout, result.stderr)
    return result


def verify(path, dimensions, profile):
    args = [path, "video", "1100000", "3100000", "paired"]
    plan = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
    assert plan[:2] == dimensions and plan[9] == profile, plan
    assert plan[5] != 0 and plan[10] == 20, plan
    assert plan[2] == [1100000, 1700000, 2400000, 3000000], plan
    decoded = run(exe, "--media-worker", "decode", *args, "6", "4")
    assert json.loads(decoded.stdout) == plan
    ranges = [line for line in decoded.stderr.splitlines() if line.startswith("video range_us=")]
    assert ranges == ["video range_us=1000000..2500000", "video range_us=3000000..3500000"], ranges
    groups = [Path(f"{path}.patches.{i}").read_bytes() for i in range(2)]
    assert all(groups) and groups[0] != groups[1]
    return groups


def decoded_planes(clip, slots):
    decoded = []
    for group in range((len(slots)+1)//2):
        data = Path(f"{clip}.patches.{group}").read_bytes()
        # Each of 16 patches holds two RGB BF16 planes of 16x16 pixels.
        assert len(data) >= 16*3072
        for offset in (0, 1536):
            decoded.append(b"".join(data[k+offset:k+offset+1536] for k in range(0, 16*3072, 3072)))
    return decoded


def check_color_calibration(base, aperture):
    import numpy as np
    from visual_reference import calibration, render_code, verify_pixels, video_profiles

    folder = base / "calibration"
    folder.mkdir()
    raw = folder / "gray.yuv"
    clip = folder / "clip.mp4"
    baseline = None
    transforms = {
        "scale": (65537, 0, 0, 65536), "shear": (65536, 1, 0, 65536),
        "rotate": (65536, 1, -1, 65536), "reduce": (16384, 0, 0, 16384),
    }
    # Repeat sharp text pixels to distinguish antialiasing filters and
    # the dispatch change one 16.16 tick away from an exact reduction.
    reductions = {"double": (2, 2, 0), "third": (3, 3, 0), "quarter": (4, 4, 0),
                  "tick": (4, 4, 1), "wide": (4, 2, 0), "tall": (2, 4, 0),
                  "horizontal": (2, 1, 0), "vertical": (1, 2, 0)}
    locations = {"center10": "center", "bottom10": "bottom", "topleft10": "topleft"}
    for name, fmt, matrix, transfer in (
            ("crop", "420", 6, None), ("outside", "420", 6, None), ("inside", "420", 6, None),
            ("fcc", "422", 4, None), ("240m", "444", 7, None), ("2020", "420", 9, None),
            ("pq", "420", 9, 16), ("hlg", "420", 9, 18), ("hevc", "420", 1, None),
            ("half", "420", 6, None), ("tint", "422", 6, None), ("tint10", "420", 1, None),
            ("full-pq", "420", 9, 16), ("full-hlg", "420", 9, 18),
            ("full-pq10", "420", 9, 16), ("full-hlg10", "420", 9, 18),
            ("pages", "444", 6, None), ("checker", "420", 6, None),
            ("checker10", "420", 1, None), ("checker-hlg", "420", 9, 18),
            ("full-checker-hlg", "420", 9, 18), ("checker-hlg10", "420", 9, 18),
            ("checker422", "422", 6, None), ("fraction", "420", 6, None),
            ("fraction-pq", "420", 9, 16), ("fraction-hlg", "420", 9, 18),
            ("odd-width", "444", 6, None), ("odd-height", "444", 9, 16),
            ("odd-both", "444", 9, 18), ("scale", "420", 6, None),
            ("shear", "420", 9, 16), ("rotate", "420", 9, 18), ("aspect", "420", 9, 18),
            ("reduce", "420", 6, None), ("center10", "420", 1, None),
            ("bottom10", "420", 9, 18), ("topleft10", "420", 9, 18),
            *((key, "420", 9, {"tick": 16, "wide": 18}.get(key)) for key in reductions)):
        cropped = name in ("crop", "outside") or name.startswith("fraction")
        w, h = (480, 224) if cropped else (448, 192)
        if name in reductions:
            rx, ry, tick = reductions[name]
            transforms[name] = (round(65536/rx)+tick, 0, 0, round(65536/ry))
            w, h = 448*rx, 192*ry
        if name == "reduce":
            w, h = 448*4, 192*4
        if name.startswith("odd"):
            w += int(name != "odd-height")
            h += int(name != "odd-width")
        full = name.startswith("full-")
        depth = 10 if name == "hevc" or name.endswith("10") else 8
        pix = f"yuv{fmt}p" + ("10le" if depth == 10 else "")
        count = w*h
        factor = 1 << (depth-8)
        y = np.full((h, w), 233*factor)
        y[h//2-8:h//2+8] = np.arange(16)[:, None]*12*factor+16*factor
        if name in reductions:
            gray = np.asarray(render_code("KS1"), dtype=np.uint16)[:, :, 0].clip(max=253)
            y = ((gray*219+127)//255+16).repeat(ry, axis=0).repeat(rx, axis=1)
        chroma = np.full(count*2//{"420": 4, "422": 2, "444": 1}[fmt], 128*factor)
        if name in ("outside", "inside"):
            chroma[0] += 1
        if name == "half":
            chroma[:len(chroma)//4] += 1
        if name.startswith("tint"):
            chroma[len(chroma)//2:] += factor
        if "checker" in name:
            cells = chroma.reshape(2, -1, w//2)
            pattern = np.indices(cells.shape[1:]).sum(axis=0) % 2
            cells[1 if depth == 10 else 0] += pattern*factor
        if name in locations:
            chroma.reshape(2, h//2, w//2)[:, :, 1::2] += factor
        if name == "pages":
            # 192 x 8 distinct triplets span two calibration frames.
            y[:] = np.arange(h)[:, None]+16
            chroma[:count].reshape(h, w)[:] += np.arange(w)//56
        raw.write_bytes(np.concatenate((y.ravel(), chroma)).astype("<u2" if depth == 10 else "u1").tobytes()*2)
        tags = ["-colorspace", str(matrix)]
        if name in locations:
            tags.extend(["-chroma_sample_location", locations[name]])
        if full:
            tags.extend(["-color_range", "pc"])
        if transfer:
            tags.extend(["-color_trc", str(transfer), "-color_primaries", "9"])
        params = "lossless=1:pools=1:log-level=error" + (":range=full" if full else "")
        codec = (["-c:v", "libx265", "-tag:v", "hvc1", "-x265-params", params]
                 if depth == 10 else ["-c:v", "libx264", "-qp", "0"])
        path = folder / f"{name}.mp4"
        filters = ["-vf", "setsar=65534/65535:max=65535"] if name == "aspect" else []
        run("ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}",
            "-framerate", "1", *tags, "-i", raw, *filters, *codec, "-g", "1", *tags, path)
        if name in transforms:
            movie = bytearray(path.read_bytes())
            moov = child(movie, (0, len(movie)), b"moov")
            tkhd, _ = child(movie, child(movie, moov, b"trak"), b"tkhd")
            assert movie[tkhd] == 0
            struct.pack_into(">ii4xii", movie, tkhd+40, *transforms[name])
            path.write_bytes(movie)
        if name in locations:
            from visual_sampling import probe_data
            formats = probe_data(path, check_rasters=True)[0]["source_formats"]
            assert all(fmt[-1] == locations[name] for fmt in formats.values())
        if cropped:
            offset = Fraction(1, 1024) if name.startswith("fraction") else 0
            aperture(path, path, 448, 192, offset, -offset)
        elif name.startswith("odd"):
            aperture(path, path, 448, 192, Fraction(448-w, 2), Fraction(192-h, 2))
        clip.write_bytes(path.read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            for frame in clip_frames(folder, 2, Path(tmp)):
                (folder / frame.name).write_bytes(frame.read_bytes())
        verify_clip(folder, 2)
        plan = json.loads(run(exe, "--media-worker", "decode", path, "video", "0", "-1", "paired", "28", "12").stdout)
        data = np.fromfile(f"{path}.patches.0", dtype="<u2")
        patches = (data.astype("<u4") << 16).view("<f4").reshape(336, 2, 16, 16, 3)
        actual = dict(grid=[[0, 6, 14]], slots=plan[4], patches=patches)
        profiles = video_profiles(path, plan[2])
        assert all(rgb is not None and rgb.shape == (192, 448, 3) for _, rgb in profiles), name
        if name in ("pages", "inside", "reduce", "aspect"):
            with tempfile.TemporaryDirectory() as tmp:
                _, pages, planes = calibration(path, len(plan[2]), Path(tmp))
            for indexes, geometry in planes:
                if name == "reduce":
                    assert indexes.shape == (h, w) and pages == 1
                if name == "aspect":
                    assert geometry[2][0] == Fraction(65534, 65535)
                assert 0 <= indexes.min() and indexes.max() < pages*1344*4, name
                if name == "pages":
                    assert indexes.max()//4 == 1535 and pages == 2
                if name == "inside":
                    # The changed corner cell also affects the adjacent 3 cells.
                    assert np.count_nonzero(indexes//4 != indexes[-1, -1]//4) == 16*w+16
        verify_pixels(actual, folder, iter([0, 1]), profiles=profiles)
        if name == "crop":
            baseline = data
        if name == "outside":
            assert np.array_equal(data, baseline)


def gray_jpeg(luma, chroma):
    """Constant 192x128 baseline JPEG. Only the SOF factors vary within a sampling ratio."""
    def segment(marker, payload):
        return struct.pack(">BBH", 255, marker, len(payload)+2) + payload

    # Each block contains a zero DC difference and EOB. Both Huffman
    # tables assign the single symbol 0 a one-bit code 0.
    table = bytes([1]) + bytes(16)
    quant = segment(0xdb, bytes([0]) + bytes([1])*64)
    huffman = segment(0xc4, b"\x00"+table+b"\x10"+table)
    components = bytes([1, luma, 0, 2, chroma, 0, 3, chroma, 0])
    frame = segment(0xc0, struct.pack(">BHHB", 8, 128, 192, 3) + components)
    scan = segment(0xda, bytes([3, 1, 0, 2, 0, 3, 0, 0, 63, 0]))
    y_blocks = (luma >> 4)*(luma & 15)
    c_blocks = (chroma >> 4)*(chroma & 15)
    mcus = 192*128//(64*y_blocks)
    blocks = mcus*(y_blocks+2*c_blocks)
    assert blocks % 4 == 0
    return b"\xff\xd8"+quant+frame+huffman+scan+bytes(blocks//4)+b"\xff\xd9"


def mux_jpegs(path, frames, rate, container):
    # Stream copy keeps the exact SOF and progressive scans under test.
    data = b"".join(frames)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "mjpeg", "-framerate", str(rate),
                    "-i", "-", "-c:v", "copy", "-f", container, path], input=data, check=True, timeout=45)
    packets = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-i", path, "-c:v", "copy",
                                       "-f", "mjpeg", "-"], timeout=45)
    assert packets == data, path


def encode_jpeg(image, subsampling, quality, progressive=False):
    from PIL import Image, JpegImagePlugin

    buf = BytesIO()
    image.save(buf, "JPEG", quality=quality, subsampling=subsampling, progressive=progressive)
    data = buf.getvalue()
    with Image.open(BytesIO(data)) as decoded:
        assert JpegImagePlugin.get_sampling(decoded) == subsampling
        assert bool(decoded.info.get("progressive")) == progressive
    return data


def mjpeg_variants(base):
    from PIL import Image
    from visual_reference import render_code

    frames = {}
    # SOF bytes pack horizontal and vertical factors in the high/low nibble.
    for ratio, y, c in (("420", 0x22, 0x11), ("422", 0x21, 0x11), ("422", 0x22, 0x12),
                        ("444", 0x11, 0x11), ("444", 0x12, 0x12), ("444", 0x21, 0x21),
                        ("440", 0x12, 0x11), ("411", 0x41, 0x11)):
        data = gray_jpeg(y, c)
        with Image.open(BytesIO(data)) as image:
            assert image.getextrema() == ((128, 128),)*3
        frames[f"{ratio}-{y:02x}-{c:02x}"] = data

    source = render_code("KS1").resize((192, 128))
    for subsampling, ratio in enumerate(("444", "422", "420")):
        baseline = encode_jpeg(source, subsampling, 90)
        progressive = encode_jpeg(source, subsampling, 90, progressive=True)
        with Image.open(BytesIO(baseline)) as a, Image.open(BytesIO(progressive)) as b:
            assert a.tobytes() == b.tobytes()
        frames[f"{ratio}-baseline"] = baseline
        frames[f"{ratio}-progressive"] = progressive

    for name, data in frames.items():
        for ext in ("mov", "mp4"):
            path = base / f"mjpeg-{name}.{ext}"
            mux_jpegs(path, [data, data], 25, ext)
            yield path, (192, 128)


def trim_seconds(path, total, skip, keep):
    """Restrict the single version-zero edit of a 1 fps test movie."""
    data = bytearray(path.read_bytes())
    track = child(data, child(data, (0, len(data)), b"moov"), b"trak")
    start, end = child(data, child(data, track, b"edts"), b"elst")
    assert end-start == 20 and data[start] == 0
    duration, first, rate = struct.unpack_from(">Iii", data, start+8)
    second = 1 / Fraction(probe_data(path)[0]["time_base"])
    assert second.denominator == 1 and duration % total == 0
    struct.pack_into(">Iii", data, start+8, duration*keep//total, first+skip*int(second), rate)
    path.write_bytes(data)


def check_mjpeg_ocr(base):
    import numpy as np
    from PIL import Image
    from visual_reference import render_code

    codes = ["KS1", "KS2", "KS3"]
    cases = [(str(sub)*3, ext, pattern) for sub in range(3)
             for ext, pattern in (("mov", "gray"), ("mp4", "gray"), ("mp4", "tint"))]
    cases.extend([("012", "mov", "tint"), ("210", "mp4", "tint"),
                  ("000", "mp4", "stripe"), ("111", "mov", "stripe")])
    for modes, ext, pattern in cases:
        frames = []
        for i, (code, mode) in enumerate(zip(codes, modes, strict=True)):
            image = render_code(code)
            if pattern != "gray":
                # Stay inside the OCR tolerance while varying chroma across
                # frames or across each pair of samples averaged by the decoder.
                y = image.convert("L").point(lambda v: max(2, min(v, 253)))
                cr = Image.new("L", y.size, 127+i)
                if pattern == "stripe":
                    yy, xx = np.indices((y.height, y.width))
                    axis = xx if mode == "0" else yy
                    cr = Image.fromarray((127+2*(axis % 2)).astype("u1"))
                image = Image.merge("YCbCr", (y, Image.new("L", y.size, 128), cr))
            frames.append(encode_jpeg(image, int(mode), 100))
        folder = base / f"ocr-{modes}-{ext}-{pattern}"
        folder.mkdir()
        path = folder / "clip.mp4"  # Fixed fixture name for both container formats.
        mux_jpegs(path, frames, 1, ext)
        check_ocr_pixels(folder, codes, ext, check_trim=modes == "012")


def check_scaled_prores(base, codes, gray, clean):
    import numpy as np

    # Low-rate profiles blur glyph edges at 448x192. Encode enlarged
    # glyphs but keep the background pattern in coded pixel coordinates.
    # Per frame: base Y, luma delta, Cb/Cr deltas, cell width and height.
    full_chroma = ((934, 1, 0, 0, 2, 1), (935, 0, 2, 2, 4, 1), (940, 0, 2, -2, 1, 1))
    cases = (
        ("prores_aw", 2, 4, ((940, 3, 0, 0, 1, 8), (937, 3, 0, 0, 1, 4), (938, 0, 2, 2, 8, 1))),
        ("prores_aw", 2, 4, ((938, 1, 0, 0, 4, 1), (934, 1, 0, 0, 8, 1), (935, 4, 0, 0, 4, 1))),
        ("prores_aw", 2, 4, ((938, 0, 1, 1, 4, 1), (934, 0, 1, 1, 8, 1), (938, 0, 1, -1, 4, 1))),
        ("prores_videotoolbox", 2, 4, ((939, 1, 0, 0, 4, 8), (934, 1, 0, 0, 2, 2), (938, 3, 0, 0, 1, 1))),
        *(("prores_ks", profile, 4, ((938, 1, 0, 0, 2, 1),)*3) for profile in range(4)),
        ("prores_videotoolbox", 2, 4, ((938, 0, 2, -2, 1, 8), (938, 0, 2, 2, 1, 8), (934, 0, 2, -2, 1, 8))),
        ("prores_aw", 2, 4, ((934, 1, 0, 0, 8, 4), (934, 4, 0, 0, 2, 1), (938, 3, 0, 0, 8, 1))),
        ("prores_videotoolbox", 0, 8, ((935, 4, 0, 0, 2, 8), (934, 1, 0, 0, 4, 8), (933, 2, 0, 0, 4, 8))),
        ("prores_aw", 0, 8, ((934, 2, 0, 0, 8, 4), (934, 0, 3, 3, 4, 8), (934, 3, 0, 0, 4, 8))),
        ("prores_aw", 1, 4, ((938, 2, 0, 0, 8, 1), (933, 4, 0, 0, 1, 8), (934, 0, 3, 3, 1, 8))),
        ("prores_aw", 2, 4, ((933, 1, 0, 0, 2, 8), (937, 2, 0, 0, 8, 1), (938, 0, 3, 3, 1, 8))),
        ("prores_aw", 2, 4, ((938, 1, 0, 0, 8, 1), (938, 0, 2, -2, 1, 8), (938, 0, 1, -1, 8, 1))),
    )
    row, col = np.indices((16, 16))
    fixtures = [(encoder, profile, scale, patterns, None, False) for encoder, profile, scale, patterns in cases]
    fixtures.extend(("prores_ks", profile, 4, full_chroma, opacity, False)
                    for profile in (4, 5) for opacity in (None, 1023, 512))
    # Keep chroma constant while varying the coded luma pattern. A small
    # matrix error can survive downsampling even on a near-white field.
    lt = (((933, 4, 0, 0, 1, 8), (940, 4, -4, -4, 1, 8), (935, 4, -4, -4, 2, 1)),
          ((936, 4, -4, -4, 1, 4), (937, 1, 1, 1, 8, 4), (933, 4, 4, 4, 2, 1)),
          ((940, 4, -4, -4, 1, 2), (936, 4, -4, -4, 2, 1), (940, 4, -4, -4, 1, 8)))
    fixtures.extend(("prores_aw", 1, scale, patterns, None, True) for scale in (4, 8) for patterns in lt)
    # Set only the output matrix. FFmpeg converts the input to BT.709
    # before encoding, creating half-code means on near-white tiles.
    tagged_start = len(fixtures)
    stripes = ((937, 4, -4, -4, 2, 8), (937, 4, -4, -4, 2, 1), (940, 2, -2, -2, 1, 1))
    chroma = tuple((933, 0, 4, 0, 1, h) for h in (1, 2, 4))
    for encoder in ("prores_aw", "prores_videotoolbox"):
        for profile in (1, 2):
            for scale in (4, 8):
                fixtures.append((encoder, profile, scale, stripes, None, True))
                fixtures.append((encoder, profile, scale, chroma, None, False))
    fixtures.append(("prores_videotoolbox", 1, 8,
                     ((938, 4, 4, 4, 8, 1), (938, 4, -4, -4, 2, 2), (937, 4, -4, -4, 2, 8)), None, True))
    # Opposite chroma phases at 4x and equal phases at 8x can move the
    # reconstructed RGB across a rounding boundary after downsampling.
    for profile in (4, 5):
        for scale, cb in ((4, -1), (8, 1)):
            patterns = ((933, 0, cb, 1, 1, 1), (933, 0, 1, -1, 1, 1), (933, 0, 0, 0, 1, 1))
            for opacity in (None, 1023, 512):
                fixtures.append(("prores_videotoolbox", profile, scale, patterns, opacity, False))
    for profile, level, cb in ((4, 932, 1), (5, 934, -1)):
        fixtures.append(("prores_videotoolbox", profile, 1, ((level, 0, cb, 1, 8, 4),)*3, 1023, True))
    # Matrix conversion can clip one phase near white. Keep both signs
    # of the tint and unequal chroma amplitudes in the alpha fixtures.
    luma = ((939, 2, -2, -2, 8, 1), (936, 1, 4, -4, 8, 1), (940, 4, -4, -4, 2, 1))
    chroma = ((937, 0, 1, 2, 2, 2), (939, 0, -1, 3, 2, 4), (938, 0, 0, 4, 2, 4))
    for profile in (4, 5):
        for opacity in (1023, 512):
            fixtures.append(("prores_videotoolbox", profile, 4, luma, opacity, True))
            fixtures.append(("prores_videotoolbox", profile, 4, chroma, opacity, False))
        fixtures.append(("prores_videotoolbox", profile, 8,
                         ((940, 0, -2, -2, 4, 4), (934, 0, 3, 3, 4, 4), (933, 0, 0, 4, 4, 2)),
                         1023, False))
    # Preserve fractional input codes across the matrix conversion.
    deep_start = len(fixtures)
    deep_luma = ((935, -3, 0, 0, 2, 8), (935, -3, 3, -3, 4, 8), (938, -1, 0, 0, 4, 2))
    deep_chroma = ((938, 0, -1, 0, 2, 1), (938, 0, -1, 0, 1, 2), (938, 0, 4, -1, 1, 1))
    for profile in (4, 5):
        for opacity in (1023, 512):
            fixtures.append(("prores_videotoolbox", profile, 4, deep_luma, opacity, True))
            fixtures.append(("prores_videotoolbox", profile, 4, deep_chroma, opacity, False))
    for case, (encoder, profile, scale, patterns, opacity, constant_tint) in enumerate(fixtures):
        sx = 2 if profile < 4 else 1
        fmt = "yuv422p10le" if sx == 2 else "yuv444p10le" if opacity is None else "yuva444p10le"
        if case >= deep_start:
            fmt = "yuva444p12le"
        folder = base / f"scaled-{encoder}-{profile}-{case}"
        folder.mkdir()
        path = folder / "clip.mp4"
        width, height = 448*scale, 192*scale
        with tempfile.TemporaryFile() as raw:
            for i, (level, delta, cb, cr, w, h) in enumerate(patterns):
                sign = 1-2*((row//h+col//w) % 2)
                tile = level + delta*sign
                luma = np.rint(64+gray[i]*876/255).astype("<u2").repeat(scale, 0).repeat(scale, 1)
                mask = clean[i].repeat(scale, 0).repeat(scale, 1)
                np.copyto(luma, np.tile(tile.astype("<u2"), (height//16, width//16)), where=mask)
                if case >= deep_start:
                    luma = luma*4+1
                luma.tofile(raw)
                tint_sign = np.ones_like(sign) if constant_tint else sign
                for tint in (cb, cr):
                    chroma = np.tile((512+tint*tint_sign).astype("<u2"), (height//16, width//(16*sx)))
                    chroma[~mask[:, ::sx]] = 512
                    if case >= deep_start:
                        chroma = chroma*4+1
                    chroma.tofile(raw)
                if opacity is not None:
                    alpha = np.where(mask, opacity, 1023).astype("<u2")
                    if case >= deep_start:
                        alpha = alpha*4+1
                    alpha.tofile(raw)
            raw.seek(0)
            options = ["-qscale:v", "1", "-quant_mat", "default"] if encoder == "prores_ks" else []
            if case >= tagged_start:
                options.extend(["-colorspace", "bt709", "-movflags", "write_colr"])
            if sx == 1 and encoder == "prores_ks":
                options.extend(["-alpha_bits", "0" if opacity is None else "16"])
            subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-s", f"{width}x{height}",
                            "-pix_fmt", fmt, "-framerate", "1", "-i", "-", "-c:v", encoder,
                            "-profile:v", str(profile), *options, "-f", "mov", path], stdin=raw, check=True, timeout=45)
        movie = bytearray(path.read_bytes())
        moov = child(movie, (0, len(movie)), b"moov")
        tkhd, _ = child(movie, child(movie, moov, b"trak"), b"tkhd")
        assert movie[tkhd] == 0
        struct.pack_into(">ii4xii", movie, tkhd+40, 65536//scale, 0, 0, 65536//scale)
        path.write_bytes(movie)
        check_ocr_pixels(folder, codes, "mov")


def check_prores_ocr(base):
    import numpy as np
    from PIL import Image
    from visual_reference import render_code, video_profiles

    codes = ["KS1", "KS2", "KS3"]
    gray = np.stack([np.asarray(render_code(code))[:, :, 0] for code in codes]).astype(int)
    for profile in range(6):
        # Near-white codes that survive independent OCR fixture validation
        # but differ by one byte with HEVC or 8-bit RGB calibration.
        folder = base / f"prores-gray-{profile}"
        folder.mkdir()
        y = np.where(gray == 255, 938 if profile < 4 else 932, np.rint(64+gray*876/255))
        chroma = np.full((192 if profile < 4 else 384, 448), 512)
        np.concatenate([np.vstack((plane, chroma)) for plane in y]).astype("<u2").tofile(folder / "gray.yuv")
        run("ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-s", "448x192", "-pix_fmt",
            "yuv422p10le" if profile < 4 else "yuv444p10le", "-framerate", "1", "-i", folder / "gray.yuv",
            "-c:v", "prores_ks", "-profile:v", str(profile), "-alpha_bits", "0", "-qscale:v", "1",
            "-quant_mat", "default", "-f", "mov", folder / "clip.mp4")
        check_ocr_pixels(folder, codes, "mov")

    # Tint only complete white macroblocks, leaving glyph edges intact.
    # Each sample must pass the independent OCR and PNG checks first.
    clean = gray.reshape(3, 24, 8, 28, 16).min(axis=(2, 4)) == 255
    clean = clean.repeat(8, 1).repeat(16, 2)
    check_scaled_prores(base, codes, gray, clean)
    y = np.where(clean, 938, np.rint(64+gray*876/255))
    for profile in range(6):
        variants = ([(0, "flat"), (0, "horizontal"), (0, "vertical")] if profile < 4
                    else [(bits, pattern) for bits in (0, 8, 16) for pattern in ("flat", "vertical")])
        variants.append((0, "luma"))
        variants.append((0, "roundtrip"))
        if profile >= 1:
            variants.append((0, "apple"))
        if profile >= 4:
            variants.append((16, "apple"))
        if profile == 3:
            variants.append((0, "aw"))
        for bits, pattern in variants:
            folder = base / f"prores-tint-{profile}-{bits}-{pattern}"
            folder.mkdir()
            fmt = "yuv422p10le" if profile < 4 else "yuva444p10le" if bits else "yuv444p10le"
            with (folder / "tint.yuv").open("wb") as output:
                for i, (cb, cr) in enumerate(((1, 0), (0, 1), (1, 1))):
                    mask = clean[i, :, ::2] if profile < 4 else clean[i]
                    luma = y[i]
                    if pattern == "horizontal":
                        # All eight cells share the same two codes, but
                        # interpolation varies with the DCT block position.
                        mask = mask*3*(1-2*(np.arange(224) % 2))
                        cb, cr = ((1, -1), (-1, 1), (1, 1))[i]
                    elif (pattern in ("luma", "roundtrip", "aw") or
                          pattern == "apple" and (profile in (1, 2) or profile >= 4 and i == 1)):
                        row, col = np.indices(luma.shape)
                        patterns = (((940, 2, 4, 8), (939, 1, 1, 2), (939, 1, 2, 1)) if pattern == "luma" else
                                    ((932, 2, 2, 1), (934, 4, 1, 2), (936, 2, 4, 8)))
                        if pattern == "apple" and profile == 1:
                            # Keep LT glyph edges within the independent PNG
                            # tolerance while stressing the white blocks.
                            luma = luma + np.where(gray[i] > 127, 2, -2)
                            patterns = ((935, 3, 1, 8), (936, 2, 8, 1), (932, 2, 8, 1))
                        elif pattern == "apple":
                            patterns = ((932, 2, 1, 8), (934, 4, 1, 2), (936, 2, 4, 8))
                        elif pattern == "aw":
                            patterns = ((934, 4, 2, 2), (934, 4, 1, 4), (934, 4, 4, 8))
                        level, delta, w, h = patterns[i]
                        sign = 1-2*((row//h+col//w) % 2)
                        luma = np.where(clean[i], level+delta*sign, luma)
                        cb = cr = 0
                    elif pattern in ("vertical", "apple"):
                        luma = np.where(clean[i], 935, y[i])
                        row, col = np.indices(mask.shape)
                        sign = (row//(1, 4, 1)[i] + (col//8 if i < 2 else 0)) % 2
                        mask = mask*3*(1-2*sign)
                        cb = cr = 1
                    for plane in (luma, 512+cb*mask, 512+cr*mask):
                        plane.astype("<u2").tofile(output)
                    if bits:
                        np.where(clean[i], (1023, 896, 512)[i], 1023).astype("<u2").tofile(output)
            encoder = {"apple": "prores_videotoolbox", "aw": "prores_aw"}.get(pattern)
            codec = (["-c:v", encoder, "-profile:v", str(profile)] if encoder else
                     ["-c:v", "prores_ks", "-profile:v", str(profile), "-alpha_bits", str(bits),
                      "-qscale:v", "1", "-quant_mat", "default"])
            run("ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-s", "448x192", "-pix_fmt", fmt,
                "-framerate", "1", "-i", folder / "tint.yuv", *codec, "-f", "mov", folder / "clip.mp4")
            check_ocr_pixels(folder, codes, "mov")

    for profile in (4, 5):
        for bits in (8, 16):
            folder = base / f"prores-{profile}-{bits}"
            folder.mkdir()
            for i, code in enumerate(codes):
                # Black at alpha 4 gives 251 on white. Applying ICC to
                # the flattened PNG instead raises the background to 252.
                frame = Image.new("RGBA", (448, 192), "black")
                frame.putalpha(render_code(code).convert("L").point(lambda y: max(4, 255-y)))
                if i:
                    frame.paste((48, 90, 156, 4), (0, 0, 64, 192))
                frame.save(folder / f"source{i}.png")
            run("ffmpeg", "-loglevel", "error", "-framerate", "1", "-i", folder / "source%d.png",
                "-c:v", "prores_ks", "-profile:v", str(profile), "-alpha_bits", str(bits),
                "-pix_fmt", "yuva444p10le", "-f", "mov", folder / "clip.mp4")
            check_ocr_pixels(folder, codes, "mov", check_trim=True)

            # A black foreground isolates alpha rounding from RGB conversion.
            # Exercise every input code, including the high end of 16-bit alpha.
            clip = folder / "alpha.mov"
            ramp = np.arange(1024).reshape(16, 64).repeat(12, 0).repeat(7, 1)
            np.stack([np.full_like(ramp, value) for value in (64, 512, 512)] + [ramp]).astype(
                "<u2").tofile(folder / "alpha.yuv")
            run("ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-s", "448x192", "-pix_fmt",
                "yuva444p10le", "-framerate", "1", "-i", folder / "alpha.yuv", "-c:v", "prores_ks",
                "-profile:v", str(profile), "-alpha_bits", str(bits), clip)
            run(exe, "--media-worker", "decode", clip, "video", "0", "-1", "paired", "28", "12")
            raw = np.fromfile(f"{clip}.patches.0", dtype="<u2")
            patches = (raw.astype("<u4") << 16).view("<f4").reshape(6, 14, 2, 2, 2, 16, 16, 3)
            first = patches[:, :, :, :, 0].transpose(0, 2, 4, 1, 3, 5, 6).reshape(192, 448, 3)
            np.testing.assert_array_equal(np.rint((first+1)*127.5), video_profiles(clip, [0])[0][1])


def check_ocr_pixels(folder, codes, ext, check_trim=False):
    import numpy as np
    from visual_reference import verify_codes, verify_pixels, video_profiles

    path = folder / "clip.mp4"
    with tempfile.TemporaryDirectory() as tmp:
        for frame in clip_frames(folder, 3, Path(tmp)):
            (folder / frame.name).write_bytes(frame.read_bytes())
    verify_codes(folder, codes)
    verify_clip(folder, 3)
    profiles = video_profiles(path, [0, 1000000, 2000000])
    assert all(rgb is not None for _, rgb in profiles), folder
    seen = {}
    for mode in ("paired", "auto"):
        # Each decode needs a fresh patch destination.
        movie = folder / f"{mode}.{ext}"
        movie.write_bytes(path.read_bytes())
        args = [movie, "video", "0", "-1", mode]
        plan = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
        sources, times, indexes = fixture_plan(folder, 3, mode == "paired")
        assert plan[:2] == [448, 192] and (plan[4], plan[2]) == (sources, times), movie
        assert json.loads(run(exe, "--media-worker", "decode", *args, "28", "12").stdout) == plan
        groups = (len(indexes)+1)//2
        raw = np.concatenate([np.fromfile(f"{movie}.patches.{i}", dtype="<u2") for i in range(groups)])
        patches = (raw.astype("<u4") << 16).view("<f4").reshape(groups*336, 2, 16, 16, 3)
        actual = dict(grid=[[0, 6, 14]]*groups, slots=sources, patches=patches)
        padded = indexes + indexes[-1:]*(len(indexes)%2)
        verify_pixels(actual, folder, iter(padded), seen, profiles)

    if check_trim:
        # Skip the first sample. Preserve source indexing across MJPEG
        # format changes and ProRes color conversion before compositing.
        trim_seconds(path, 3, 1, 2)
        assert probe_data(path)[1][0] == [1, 2]
        with tempfile.TemporaryDirectory() as tmp:
            for i, frame in enumerate(clip_frames(folder, 2, Path(tmp)), 2):
                assert frame.read_bytes() == (folder / f"{i}.png").read_bytes()
        # Check the edited profiles against the same native planes.
        # Removing swatches can change JPEG tile packing.
        edited = video_profiles(path, [0, 1000000])
        assert all(rgb is not None for _, rgb in edited)
        verify_pixels(actual, folder, iter(padded), seen, [profiles[0], *edited])


def check_patch_rollback(base):
    import resource
    import signal
    from visual_reference import render_code

    def limit_output():
        # Force ftruncate to fail after exclusive creation, in the child only.
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024, 1024))
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)

    frame = render_code("KS1")
    good = encode_jpeg(frame, 1, 100)
    image = base / "mapping.png"
    frame.save(image)
    args = [exe, "--media-worker", "decode", image, "image", "0", "-1", "4", "4"]
    failed = subprocess.run(args, capture_output=True, text=True, timeout=45, preexec_fn=limit_output)
    assert (failed.returncode, failed.stdout) == (3, "media_unavailable\n"), failed
    assert not Path(f"{image}.patches").exists()
    run(*args)
    assert Path(f"{image}.patches").stat().st_size >= 16*3072

    progressive = encode_jpeg(frame, 1, 100, progressive=True)
    support = Path(__file__).with_name("video_decode_support.swift")
    for ext in ("mov", "mp4"):
        sample = base / f"progressive-only.{ext}"
        mux_jpegs(sample, [progressive]*2, 25, ext)
        status = run("swift", support, sample).stdout.strip()
        assert status in ("decoded", "unavailable")
        for mode in ("paired", "auto"):
            path = base / f"rollback-{mode}.{ext}"
            args = [exe, "--media-worker", "decode", path, "video", "0", "-1", mode, "4", "4"]
            if status == "unavailable":
                # Decode two valid groups before hitting a bad tail.
                mux_jpegs(path, [good]*4+[progressive], 1, ext)
                failed = subprocess.run(args, capture_output=True, text=True, timeout=45)
                assert (failed.returncode, failed.stdout) == (2, "media_invalid\n"), failed
                assert not list(base.glob(path.name+".patches.*")), path
                path.unlink()

            # An exclusive-create failure must preserve an existing file,
            # discard only this invocation's groups and allow a clean retry.
            mux_jpegs(path, [good]*5, 1, ext)
            conflict = Path(f"{path}.patches.1")
            conflict.write_bytes(b"existing")
            failed = subprocess.run(args, capture_output=True, text=True, timeout=45)
            assert (failed.returncode, failed.stdout) == (3, "media_unavailable\n"), failed
            assert list(base.glob(path.name+".patches.*")) == [conflict]
            assert conflict.read_bytes() == b"existing"
            conflict.unlink()
            plan = json.loads(run(*args).stdout)
            assert len(set(decoded_planes(path, plan[4]))) == 1


def check_clean_aperture(base):
    from visual_sampling import display_size, probe_data

    def video_boxes(data, tag=b"avc1"):
        parents = []
        box = (0, len(data))
        for kind in (b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd"):
            box = child(data, box, kind)
            parents.append(box)
        assert child(data, (0, len(data)), b"mdat")[1] <= parents[0][0]
        parents.append(child(data, (box[0]+8, box[1]), tag))
        return parents

    def aperture(source, path, width, height, x, y, fit=False, tag=b"avc1"):
        data = bytearray(source.read_bytes())
        parents = video_boxes(data, tag)
        if fit:
            header, _ = child(data, parents[1], b"tkhd")
            assert data[header] == 0
            struct.pack_into(">II", data, header+76, width << 16, height << 16)
        extra = struct.pack(">I4s4IiIiI", 40, b"clap", width.numerator, width.denominator, height.numerator,
                            height.denominator, x.numerator, x.denominator, y.numerator, y.denominator)
        for start, stop in parents:
            struct.pack_into(">I", data, start-8, stop-start+8+len(extra))
        data[stop:stop] = extra
        path.write_bytes(data)
        return stop + 8

    def decode(path, dimensions):
        args = [path, "video", "0", "-1", "paired"]
        plan = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
        assert tuple(plan[:2]) == display_size(probe_data(path)[0]) == dimensions
        assert (plan[4], plan[2]) == probe(path, True)
        assert json.loads(run(exe, "--media-worker", "decode", *args, "4", "4").stdout) == plan
        return decoded_planes(path, plan[4])

    def reject(path, code="media_invalid", end=-1):
        for stage, grid in (("probe", []), ("decode", ["4", "4"])):
            failed = subprocess.run([exe, "--media-worker", stage, path, "video", "0", str(end), "paired", *grid],
                                    capture_output=True, text=True, timeout=10)
            assert (failed.returncode, failed.stdout) == (2, code + "\n"), (path, failed)
        try:
            probe(path, True, end=None if end == -1 else end)
        except ValueError as error:
            assert code in str(error), error
        else:
            raise AssertionError(f"invalid video geometry accepted: {path}")

    check_color_calibration(base, aperture)

    # Match a physical, lossless crop. Use luma only so chroma interpolation
    # at the border cannot vary between the two independent encodes.
    pattern = ("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=160x128:rate=7",
               "-frames:v", "12")
    source = (*pattern, "-c:v", "libx264", "-qp", "0", "-g", "1")
    for sar, size in (("1/1", (128, 96)), ("3/2", (192, 96))):
        full = base / f"coded-{size[0]}.mp4"
        run(*source, "-vf", f"hue=s=0,setsar={sar}", full)
        seen = set()
        for x, y in ((0, 0), (6, 0), (0, -6), (-4, 4)):
            name = f"{size[0]}-{x}-{y}"
            reference = base / f"physical-{name}.mp4"
            run(*source, "-vf", f"hue=s=0,crop=128:96:{16+x}:{16+y},setsar={sar}", reference)
            expected = decode(reference, size)
            seen.add(expected[0])
            for fit in (False, True):
                clip = base / f"clap-{name}-{fit}.mp4"
                aperture(full, clip, 128, 96, x, y, fit)
                original = clip.read_bytes()
                assert decode(clip, size) == expected, clip
                assert clip.read_bytes() == original
        assert len(seen) == 4

    # A one-pixel shift must not pass the original PNG audit just because
    # FFmpeg's YUV420 crop rounds both origins to the same chroma boundary.
    fixture = base / "crop-reference"
    fixture.mkdir()
    clip = fixture / "clip.mp4"
    run("ffmpeg", "-loglevel", "error", "-i", base / "physical-128-0-0.mp4", "-fps_mode", "passthrough",
        fixture / "%d.png")
    square = base / "coded-128.mp4"
    aperture(square, clip, 128, 96, 0, 0)
    verify_clip(fixture, 12)
    payload = aperture(square, clip, 128, 96, 1, 0)
    try:
        verify_clip(fixture, 12)
    except ValueError as error:
        assert "clip frame" in str(error)
    else:
        raise AssertionError("accepted a shifted source crop")

    # The platform may discard malformed clap and substitute the full raster.
    # Exercise both axes, every denominator and signed offset extremes.
    invalid = base / "outside-aperture.mp4"
    valid = (128, 1, 96, 1, 0, 1, 0, 1)
    cases = [(i, 0) for i in (0, 1, 2, 3, 5, 7)]
    cases += [(0, 161), (2, 129), (4, 17), (6, -17), (4, -2**31), (6, 2**31-1)]
    for index, value in cases:
        raw = bytearray(clip.read_bytes())
        fields = list(valid)
        fields[index] = value
        struct.pack_into(">4IiIiI", raw, payload, *fields)
        invalid.write_bytes(raw)
        reject(invalid)

    # Both signs touch the coded boundary exactly. Some platform formats
    # silently return the full rectangle instead of the fractional crop.
    for axis in (0, 1):
        sides = []
        for sign in (-1, 1):
            path = base / f"edge-{axis}-{sign}.mp4"
            size = [128, 96]
            size[axis] += Fraction(1, 5)
            offset = [0, 0]
            offset[axis] = sign * Fraction(159, 10)
            aperture(square, path, *size, *offset)
            sides.append(decode(path, (128, 96)))
            offset[axis] += sign * Fraction(1, 10000000)
            aperture(square, invalid, *size, *offset)
            reject(invalid)
        assert sides[0] != sides[1]

    # Keep the exact product 80.1 * 265/267 = 79.5 through half-up rounding.
    # Equivalent declarations must also render identical pixels.
    halves = []
    for factor in (1, 3, 6, 10000000):
        path = base / f"half-{factor}.mp4"
        aperture(square, path, Fraction(801, 10), 96, 0, 0)
        data = bytearray(path.read_bytes())
        parents = video_boxes(data)
        pos, _ = child(data, (parents[-1][0]+78, parents[-1][1]), b"pasp")
        struct.pack_into(">II", data, pos, 265*factor, 267*factor)
        path.write_bytes(data)
        halves.append(decode(path, (80, 96)))
    assert all(planes == halves[0] for planes in halves)

    # Limit the interval to one frame so temporal budgeting cannot mask a
    # missing single-raster check after rounding the transformed dimensions.
    for w, h, error in ((1.45, 90, "media_invalid"), (90, 1.45, "media_invalid"),
                        (4159.6, 4032.6, "media_limit"), (4032.6, 4159.6, "media_limit")):
        data = bytearray(square.read_bytes())
        header, _ = child(data, video_boxes(data)[1], b"tkhd")
        assert data[header] == 0
        struct.pack_into(">i", data, header+40, round(w*65536/160))
        struct.pack_into(">i", data, header+56, round(h*65536/128))
        invalid.write_bytes(data)
        reject(invalid, error, 100000)

    # Even a description not selected by the first packet must agree with
    # the track's coded dimensions and independently meet admission limits.
    for axis in (0, 1):
        for value, error in ((192, "media_invalid"), (10000, "media_limit")):
            data = bytearray(square.read_bytes())
            parents = video_boxes(data)
            start, end = parents[-1]
            second = data[start-8:end]
            struct.pack_into(">H", second, 8+24+2*axis, value)
            struct.pack_into(">I", data, parents[-2][0]+4, 2)
            for a, z in parents[:-1]:
                struct.pack_into(">I", data, a-8, z-a+8+len(second))
            data[end:end] = second
            invalid.write_bytes(data)
            reject(invalid, error)

    # QuickTime video descriptions share the same geometry even for tags
    # outside the usual MP4 codec set (including the space in "png ").
    for codec, tag in (("prores_ks", b"apcn"), ("mjpeg", b"jpeg"), ("png", b"png ")):
        movie = base / f"{codec}.mov"
        run(*pattern, "-c:v", codec, *(["-profile:v", "2"] if tag == b"apcn" else []), movie)
        folder = base / codec
        folder.mkdir()
        path = folder / "clip.mp4"
        for width in (0, 161):
            aperture(movie, path, width, 96, 0, 0, tag=tag)
            reject(path)
        for width, x, expected in ((Fraction(509, 4), Fraction(1, 2), 127), (Fraction(511, 4), 0, 128)):
            aperture(movie, path, width, 96, x, 0, tag=tag)
            assert display_size(probe_data(path)[0]) == (expected, 96)
            plan = json.loads(run(exe, "--media-worker", "probe", path, "video", "0", "-1", "paired").stdout)
            assert plan[:2] == [expected, 96]
        if codec == "png":
            continue  # No platform PNG video decoder required for metadata checks.
        aperture(movie, path, 128, 96, 0, 0, tag=tag)
        centered_path = folder / "centered.mov"
        centered_path.write_bytes(path.read_bytes())
        centered = decode(centered_path, (128, 96))
        with tempfile.TemporaryDirectory() as tmp:
            for frame in clip_frames(folder, 12, Path(tmp)):
                (folder / frame.name).write_bytes(frame.read_bytes())
        verify_clip(folder, 12)
        aperture(movie, path, 128, 96, Fraction(1, 2), 0, tag=tag)
        assert decode(path, (128, 96)) != centered
        try:
            verify_clip(folder, 12)
        except ValueError as error:
            assert "clip frame" in str(error)
        else:
            raise AssertionError(f"accepted a half-pixel shift for {codec}")

    # Leave the AVC bitstream at 3:2. Equivalent unsigned container ratios
    # must produce the same pixels, even when the platform falls back to 3:2.
    data = bytearray((base / "coded-192.mp4").read_bytes())
    a, z = video_boxes(data)[-1]
    pos, _ = child(data, (a+78, z), b"pasp")
    for ratio, variants in (
        ((3, 2), [(0, 1), (1, 0), (0, 0), None]),
        ((1, 1), [(2**31, 2**31), (2**32-1, 2**32-1)]),
        ((2, 1), [(2**31, 2**30)]),
        ((1, 2), [(2**30, 2**31)]),
    ):
        size = (160*ratio[0]//ratio[1], 128)
        for spacing in [ratio, *variants]:
            path = base / f"aspect-{ratio}-{spacing}.mp4"
            data[pos-4:pos] = b"pasp" if spacing else b"free"
            struct.pack_into(">II", data, pos, *(spacing or ratio))
            path.write_bytes(data)
            planes = decode(path, size)
            if spacing == ratio:
                baseline = planes
            else:
                assert planes == baseline, spacing

    # MOV probing can substitute movie or track scales for codec SAR.
    # Preserve AVC 3:2 and apply only the track scale, exactly once.
    moov, trak = video_boxes(data)[:2]
    mvhd, _ = child(data, moov, b"mvhd")
    tkhd, _ = child(data, trak, b"tkhd")
    for header, width in ((mvhd+36, 240), (tkhd+40, 120)):
        for spacing in (None, (0, 1), (1, 0), (0, 0)):
            movie = data.copy()
            movie[pos-4:pos] = b"pasp" if spacing else b"free"
            struct.pack_into(">II", movie, pos, *(spacing or (3, 2)))
            struct.pack_into(">i", movie, header, 32768)
            path = base / f"fallback-{header}-{spacing}.mp4"
            path.write_bytes(movie)
            assert display_size(probe_data(path)[0]) == (width, 128)
            decode(path, (width, 128))
            assert path.read_bytes() == movie

    # The track canvas is independent of the codec SAR, even without
    # a display matrix. Check both the probe and the actual decoded pixels.
    for coded_width, width in ((128, 160), (192, 240)):
        source = (base / f"coded-{coded_width}.mp4").read_bytes()
        parents = video_boxes(source)
        header, _ = child(source, parents[1], b"tkhd")
        start, end = parents[-1]
        spacing, _ = child(source, (start+78, end), b"pasp")
        expected = decode(base / f"coded-{coded_width}.mp4", (width, 128))
        for i, (ratio, w, h, scale) in enumerate((
                (None, 80, 128, 1), ((0, 1), 160, 64, 1), ((1, 0), 161, 128, 1),
                ((0, 0), 160, 129, 1), (None, 0, 0, 1), (None, 80, 128, 2))):
            movie = bytearray(source)
            if ratio is None:
                movie[spacing-4:spacing] = b"free"
            else:
                struct.pack_into(">II", movie, spacing, *ratio)
            struct.pack_into(">II", movie, header+76, w << 16, h << 16)
            struct.pack_into(">i", movie, header+40, 65536//scale)
            path = base / f"canvas-{coded_width}-{i}.mp4"
            path.write_bytes(movie)
            planes = decode(path, (width//scale, 128))
            if scale == 1:
                assert planes == expected, path
            assert path.read_bytes() == movie

    # The bitstream advertises non-square pixels, but these platform
    # formats fall back to square pixels without a usable container pasp.
    for codec, tag, fmt in (("mpeg4", b"mp4v", "yuv420p"), ("mjpeg", b"jpeg", "yuvj420p"),
                            ("mpeg2video", b"m2v1", "yuv420p"), ("dvvideo", b"dvc ", "yuv411p"),
                            ("h263", b"h263", "yuv420p")):
        w, h, rate = (720, 480, "30000/1001") if codec == "dvvideo" else (160, 128, "25")
        if codec == "h263":
            w, h = 176, 144
        path = base / f"{codec}-aspect.mov"
        run("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate={rate}",
            "-frames:v", "2", "-vf", "setsar=3/2", "-c:v", codec, "-pix_fmt", fmt, path)
        source = path.read_bytes()
        parents = video_boxes(source, tag)
        header, _ = child(source, parents[1], b"tkhd")
        start, end = parents[-1]
        spacing, _ = child(source, (start+78, end), b"pasp")
        for i, ratio in enumerate(((1, 1), None, (0, 1), (1, 0), (0, 0), (3, 2))):
            movie = bytearray(source)
            if ratio is None:
                movie[spacing-4:spacing] = b"free"
            else:
                struct.pack_into(">II", movie, spacing, *ratio)
            struct.pack_into(">II", movie, header+76, w << 16, h << 16)
            path = base / f"{codec}-fallback-{i}.mov"
            path.write_bytes(movie)
            if ratio == (3, 2):
                decode(path, (w*3//2, h))
                continue
            planes = decode(path, (w, h))
            if i == 0:
                baseline = planes
            else:
                assert planes == baseline, path
            assert path.read_bytes() == movie

        # Apply the track scale exactly once despite a conflicting canvas.
        movie = bytearray(source)
        movie[spacing-4:spacing] = b"free"
        struct.pack_into(">i", movie, header+40, 32768)
        struct.pack_into(">II", movie, header+76, w << 15, h << 16)
        path = base / f"{codec}-scaled.mov"
        path.write_bytes(movie)
        decode(path, (w//2, h))

    # Probe all tracks regardless of available system decoders. Compare
    # worker decoding with direct platform access on the same fixtures.
    fixtures = {}
    for codec, tag in (("dpx", b"dpx "), ("tiff", b"tiff"), ("h263p", b"H263"),
                       ("png", b"png "), ("mpeg1video", b"m1v ")):
        path = base / f"{codec}-probe.mov"
        run("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=176x144:rate=25",
            "-frames:v", "2", "-vf", "setsar=3/2", "-c:v", codec, path)
        data = bytearray(path.read_bytes())
        parents = video_boxes(data, tag)
        header, _ = child(data, parents[1], b"tkhd")
        start, end = parents[-1]
        pos, _ = child(data, (start+78, end), b"pasp")
        data[pos-4:pos] = b"free"
        struct.pack_into(">II", data, header+76, 176 << 16, 144 << 16)
        path.write_bytes(data)
        fixtures[path] = (176, 144)
    for ext in ("mov", "mp4"):
        for fmt in ("420", "422", "444"):
            path = base / f"mjpeg-{fmt}.{ext}"
            run("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=176x144:rate=25",
                "-frames:v", "2", "-c:v", "mjpeg", "-pix_fmt", f"yuvj{fmt}p", path)
            fixtures[path] = (176, 144)
    variants = dict(mjpeg_variants(base))
    fixtures.update(variants)
    fixtures.update(mixed_png_fixtures(base))
    support = run("swift", Path(__file__).with_name("video_decode_support.swift"), *fixtures).stdout.splitlines()
    for path, status in zip(fixtures, support, strict=True):
        args = [path, "video", "0", "-1", "paired"]
        plan = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
        assert tuple(plan[:2]) == display_size(probe_data(path)[0]) == fixtures[path], path
        assert (plan[4], plan[2]) == probe(path, True), path
        result = subprocess.run([exe, "--media-worker", "decode", *args, "4", "4"],
                                capture_output=True, text=True, timeout=45)
        if status == "decoded":
            assert result.returncode == 0 and json.loads(result.stdout) == plan, (path, result)
            if path in variants:
                # Both timestamps carry the identical JPEG packet.
                first, second = decoded_planes(path, plan[4])
                assert first == second, path
        else:
            assert status == "unavailable" and (result.returncode, result.stdout) == (2, "media_invalid\n"), path
            assert not list(path.parent.glob(f"{path.name}.patches.*")), path

    large = base / "large-coded.mp4"
    run("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=size=4096x2160:rate=2",
        "-frames:v", "12", "-c:v", "libx264", "-preset", "ultrafast", large)
    small = base / "large-clean.mp4"
    aperture(large, small, 1280, 720, 0, 0)
    plan = json.loads(run(exe, "--media-worker", "probe", small, "video", "0", "-1", "paired").stdout)
    assert plan[:2] == [1280, 720] and plan[4] == list(range(12))
    assert (plan[4], plan[2]) == probe(small, True)


def check_decode_workspace(base):
    clip = base / "shrink.mp4"
    run("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=white:s=4096x2048:r=2:d=1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", clip)
    raw = bytearray(clip.read_bytes())
    movie = child(raw, (0, len(raw)), b"moov")
    tkhd, _ = child(raw, child(raw, movie, b"trak"), b"tkhd")
    assert raw[tkhd] == 0
    struct.pack_into(">ii4xii", raw, tkhd+40, 4096, 0, 0, 4096)
    clip.write_bytes(raw)
    args = [clip, "video", "0", "-1", "paired"]
    plan = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
    assert plan[:2] == [256, 128] and plan[11] == 4096*2048, plan
    decoded = subprocess.run([exe, "--media-worker", "decode", *args, "16", "8"],
                             env=dict(os.environ, KS_VISION_AUDIT="1", KS_VISION_FORCE_UPLOAD="1"),
                             capture_output=True, text=True, check=True, timeout=45)
    assert json.loads(decoded.stdout) == plan
    assert decoded.stderr.count("video raster=4096x2048 ") == 2, decoded.stderr
    assert "vision uploaded_bytes=262144" in decoded.stderr, decoded.stderr


def check_media_turn(base):
    import fcntl
    from PIL import Image

    image = base / "turn.png"
    Image.new("RGB", (64, 64), "white").save(image)
    args = [image, "image", "0", "-1"]
    with tempfile.TemporaryFile() as lock:
        fd = lock.fileno()
        opts = dict(env=dict(os.environ, KS_WORKER_LOCK=str(fd), KS_VISION_AUDIT="1"),
                    pass_fds=(fd,), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for command, stage in [(["probe", *args, "statistics"], "preview"), (["decode", *args, "4", "4"], "patch")]:
            fcntl.lockf(fd, fcntl.LOCK_EX, 1, 2)
            # Metadata does not submit GPU commands and must remain available.
            subprocess.run([exe, "--media-worker", "probe", *args], **opts, check=True, timeout=5)
            with subprocess.Popen([exe, "--media-worker", *command], **opts) as proc:
                try:
                    proc.wait(timeout=1)
                    raise AssertionError((stage, "ignored device turn", proc.communicate()))
                except subprocess.TimeoutExpired:
                    pass
                finally:
                    fcntl.lockf(fd, fcntl.LOCK_UN, 1, 2)
                out, err = proc.communicate(timeout=10)
                assert proc.returncode == 0 and json.loads(out)[:2] == [64, 64] and f"stage={stage} " in err, err


def check_media_device_limit(base):
    from PIL import Image

    def execute(args, cap, force, reject=False):
        result = subprocess.run([exe, "--media-worker", *args], capture_output=True, text=True, timeout=45,
                                env=dict(os.environ, KS_VISION_AUDIT="1", KS_VISION_FORCE_UPLOAD=str(force),
                                         KS_WORKER_MEDIA_DEVICE=str(cap)))
        if reject:
            assert result.returncode == 3 and result.stdout.strip() == "media_device_limit", result
            return
        assert result.returncode == 0, result
        records = [dict(field.split("=") for field in line.split()[1:])
                   for line in result.stderr.splitlines() if line.startswith("vision stage=")]
        assert records and all(float(r["gpu_ms"]) >= 0 and 0 < int(r["workspace_peak_bytes"]) <= cap
                               and r["groups"] == "1" for r in records), result
        return records

    image = base / "wide.png"
    Image.new("RGB", (4160, 65), "white").save(image)
    preview = ["probe", image, "image", "0", "-1", "statistics"]
    execute(preview, 1, 1, True)
    assert execute(preview, 16 << 20, 1)[0]["stage"] == "preview"
    decode = ["decode", image, "image", "0", "-1", "4", "4"]
    execute(decode, 4160*65*4, 1, True)
    assert not Path(f"{image}.patches").exists()
    assert execute(decode, 3 << 20, 1)[0]["patches"] == "16"

    clip = base / "overlap.mp4"
    run("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=448x192:r=1:d=5",
        "-c:v", "libx264", clip)
    decode = ["decode", clip, "video", "0", "-1", "auto", "28", "12"]
    # Two textures fit. Binding the NoCopy output must fail and roll back.
    execute(decode, 1 << 20, 0, True)
    assert not list(base.glob("overlap.mp4.patches.*"))
    previous = None
    for force in (0, 1):
        records = execute(decode, 2 << 20, force)
        assert len(records) == 5 and all(r["stage"] == "patch" and r["patches"] == "336" for r in records)
        files = [Path(f"{clip}.patches.{i}") for i in range(5)]
        groups = [f.read_bytes() for f in files]
        assert len(set(groups)) == 5 and (previous is None or previous == groups)
        previous = groups
        for f in files:
            f.unlink()


def check_track_display(base):
    from PIL import Image
    from visual_sampling import display_size, probe_data

    folder = base / "track-display"
    folder.mkdir()
    clip = folder / "clip.mp4"
    original = (base / "coded-128.mp4").read_bytes()
    movie = child(original, (0, len(original)), b"moov")
    track = child(original, movie, b"trak")
    mv, _ = child(original, movie, b"mvhd")
    tk, _ = child(original, track, b"tkhd")
    assert original[mv] == original[tk] == 0
    unit = 65536
    identity = (unit, 0, 0, unit)
    rotate = (0, unit, -unit, 0)

    def write_matrix(data, offset, matrix):
        a, b, c, d = matrix
        struct.pack_into(">9i", data, offset, a, b, 0, c, d, 0, 0, 0, 1 << 30)

    def plan(dimensions):
        args = [clip, "video", "0", "-1", "paired"]
        native = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
        assert tuple(native[:2]) == display_size(probe_data(clip)[0]) == dimensions
        return native

    for linear, size in ((identity, (160, 128)), (rotate, (128, 160))):
        for index, movie_matrix in enumerate((identity, rotate, (-unit, 0, 0, unit), (0, 0, 0, 0))):
            data = bytearray(original)
            write_matrix(data, mv+36, movie_matrix)
            write_matrix(data, tk+40, linear)
            clip.write_bytes(data)
            native = plan(size)
            path = folder / f"track-{size[0]}-{index}.mp4"
            path.write_bytes(data)
            actual = run(exe, "--media-worker", "decode", path, "video", "0", "-1", "paired", "4", "4")
            assert json.loads(actual.stdout) == native
            planes = decoded_planes(path, native[4])
            if not index:
                baseline = planes
                with tempfile.TemporaryDirectory() as tmp:
                    for frame in clip_frames(folder, 12, Path(tmp)):
                        (folder / frame.name).write_bytes(frame.read_bytes())
            else:
                assert planes == baseline
            verify_clip(folder, 12)

    # A single declared raster can be supported by VideoToolbox even if
    # FFmpeg emits another size. Do not fit those pixels to the probe plan.
    table = track
    for kind in (b"mdia", b"minf", b"stbl", b"stsd"):
        table = child(original, table, kind)
    entry, _ = child(original, (table[0]+8, table[1]), b"avc1")
    for size in ((192, 128), (144, 112)):
        data = bytearray(original)
        struct.pack_into(">HH", data, entry+24, *size)
        clip.write_bytes(data)
        plan(size)
        try:
            verify_clip(folder, 12)
        except ValueError as error:
            assert "wrong decoded raster" in str(error)
        else:
            raise AssertionError("accepted a mismatched decoded raster")

    # A transparent ProRes frame is white on the worker's backing. The
    # invisible black samples must not pass the independent PNG audit.
    source = folder / "transparent.png"
    Image.new("RGBA", (64, 64), (0, 0, 0, 0)).save(source)
    run("ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", "2", "-i", source,
        "-frames:v", "4", "-c:v", "prores_ks", "-profile:v", "4", "-pix_fmt", "yuva444p10le",
        "-f", "mov", clip)
    for i in range(1, 5):
        Image.new("RGB", (64, 64), "white").save(folder / f"{i}.png")
    verify_clip(folder, 4)
    native = plan((64, 64))
    result = run(exe, "--media-worker", "decode", clip, "video", "0", "-1", "paired", "4", "4")
    assert json.loads(result.stdout) == native
    for plane in decoded_planes(clip, native[4]):
        assert plane == struct.pack("<H", 0x3f80)*(len(plane)//2)
    Image.new("RGB", (64, 64), "black").save(folder / "1.png")
    try:
        verify_clip(folder, 4)
    except ValueError as error:
        assert "clip frame" in str(error)
    else:
        raise AssertionError("accepted hidden RGB")


def check_changing_formats(base):
    from PIL import Image
    from visual_reference import calibration

    folder = base / "format-changes"
    folder.mkdir()
    clip = folder / "clip.mp4"
    for codec in ("h264", "hevc"):
        encoder = (["-c:v", "libx264", "-qp", "0"] if codec == "h264" else
                   ["-c:v", "libx265", "-x265-params", "lossless=1:pools=1:log-level=error"])
        for layouts in ("4000", "0004", "4400", "0040", "0SL0", "T000", "0TT0"):
            # In 4000, select=n would return the third frame instead of
            # the second. In 0004, only the discarded tail changes format.
            selected = 3 if layouts == "0SL0" else 1
            packets = bytearray()
            for i, layout in enumerate(layouts):
                fmt = "yuv444p" if layout == "4" else "yuv420p"
                width = {"S": 32, "L": 96}.get(layout, 64)
                raw = bytes([32+i*40])*(width*64) + bytes([128])*width*(128 if layout == "4" else 32)
                if layout == "T":
                    fmt = "yuv420p10le"
                    raw = b"".join(struct.pack("<H", value*4) for value in raw)
                source = ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", fmt,
                          "-s", f"{width}x64", "-r", "1", "-i", "-"]
                if i == selected:
                    # Compare with this source in isolation, including the
                    # local FFmpeg build's limited-range RGB rounding.
                    png = subprocess.check_output([*source, "-c:v", "png", "-f", "image2pipe", "-"],
                                                  input=raw, timeout=45)
                    with Image.open(BytesIO(png)) as image:
                        expected = image.convert("RGB").tobytes()
                    luma = raw[:2 if layout == "T" else 1]*(448*192)
                packets.extend(subprocess.check_output([*source, *encoder, "-g", "1", "-f", codec, "-"],
                                                       input=raw, timeout=45))
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", codec, "-r", "1", "-i", "-",
                            "-c:v", "copy", clip], input=packets, check=True, timeout=45)
            trim_seconds(clip, 4, selected, 1)
            stream, clock = probe_data(clip, check_rasters=True)
            assert clock[0] == [selected] and stream["changing_rasters"]
            with tempfile.TemporaryDirectory() as tmp:
                frame, = clip_frames(folder, 1, Path(tmp))
                with Image.open(frame) as image:
                    assert image.tobytes() == expected, (codec, layouts, image.getextrema())
                ramp, pages, _ = calibration(clip, 1, Path(tmp))
                assert pages == 1
                yuv = subprocess.check_output(["ffmpeg", "-loglevel", "error", "-i", ramp,
                                               "-f", "rawvideo", "-"], timeout=45)
                assert yuv[:len(luma)] == luma, (codec, layouts)

    # Mixing output depths must not change source order or quantize the
    # 16-bit samples differently from a single-depth PNG decode.
    packets = BytesIO()
    for mode, value in (("RGB", 0), ("I;16", 33281), ("RGB", 0), ("I;16", 257)):
        Image.new(mode, (64, 64), value).save(packets, "PNG")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", "1",
                    "-c:v", "png", "-i", "-", "-c:v", "copy", "-f", "mov", clip],
                   input=packets.getvalue(), check=True, timeout=45)
    with tempfile.TemporaryDirectory() as tmp:
        frames = clip_frames(folder, 4, Path(tmp))
        for i, (frame, gray) in enumerate(zip(frames, (0, 130, 0, 1), strict=True), 1):
            assert frame.name == f"{i}.png"
            with Image.open(frame) as image:
                assert image.getextrema() == ((gray, gray),)*3


def check_png_color_keys(base):
    import zlib
    from PIL import Image

    def chunk(kind, data):
        return struct.pack(">I", len(data))+kind+data+struct.pack(">I", zlib.crc32(kind+data))

    folder = base / "png-keys"
    folder.mkdir()
    clip = folder / "clip.mp4"
    packets = []
    for depth, key, other in ((1, 0, 1), (2, 1, 2), (4, 8, 9), (8, 117, 118)):
        scale = 255//((1 << depth)-1)
        row = bytes([key*scale])*(4*depth)+bytes([other*scale])*(4*depth)
        packets.append((depth, 0, struct.pack(">H", key), row, (other*scale,)*3))
    # Only the low byte of green distinguishes the opaque pixel.
    key = struct.pack(">HHH", 30001, 127, 50000)
    other = struct.pack(">HHH", 30001, 128, 50000)
    packets.append((16, 2, key, key*32+other*32, (117, 0, 195)))
    frames = []
    for i, (depth, color, key, row, rgb) in enumerate(packets, 1):
        header = struct.pack(">IIBBBBB", 64, 64, depth, color, 0, 0, 0)
        data = (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR", header)+chunk(b"tRNS", key)
                + chunk(b"IDAT", zlib.compress((b"\0"+row)*64))+chunk(b"IEND", b""))
        frames.append(data)
        expected = Image.new("RGB", (64, 64), "white")
        expected.paste(rgb, (32, 0, 64, 64))
        expected.save(folder / f"{i}.png")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "image2pipe", "-framerate", "1",
                    "-c:v", "png", "-i", "-", "-c:v", "copy", "-f", "mov", clip],
                   input=b"".join(frames), check=True, timeout=45)
    verify_clip(folder, len(packets))
    # Select across a format change, then bind the standalone RGB16 PNG.
    trim_seconds(clip, len(packets), 3, 2)
    (folder / "1.png").write_bytes((folder / "4.png").read_bytes())
    (folder / "2.png").write_bytes(frames[-1])
    verify_clip(folder, 2)
    Image.new("RGB", (64, 64), (117, 0, 195)).save(folder / "2.png")
    try:
        verify_clip(folder, 2)
    except ValueError as error:
        assert "clip frame 2 differs" in str(error)
    else:
        raise AssertionError("accepted hidden RGB16 samples")


def mixed_png_fixtures(base):
    from PIL import Image

    for first in ("RGB", "L", "RGBA"):
        folder = base / f"alpha-{first}"
        folder.mkdir()
        clip = folder / "clip.mp4"
        packets = BytesIO()
        Image.new(first, (64, 64), "white").save(packets, "PNG")
        image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        image.paste((255, 0, 0, 128), (32, 0, 64, 64))
        image.save(packets, "PNG")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "image2pipe", "-framerate", "25",
                        "-c:v", "png", "-i", "-", "-c:v", "copy", "-f", "mov", clip],
                       input=packets.getvalue(), check=True, timeout=45)
        # The independent PNG audit applies even without a platform decoder.
        expected = Image.new("RGB", (64, 64), "white")
        expected.save(folder / "1.png")
        expected.paste((255, 127, 127), (32, 0, 64, 64))
        expected.save(folder / "2.png")
        verify_clip(folder, 2)
        yield clip, (64, 64)


def check_reference_rasters(base):
    from PIL import Image
    from visual_reference import verify_pixels, video_profiles
    import numpy as np

    folder = base / "raster-audit"
    folder.mkdir()
    clip = folder / "clip.mp4"
    for width in (64, 96):
        run("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=size={width}x64:rate=2",
            "-frames:v", "2", "-c:v", "libx264", "-qp", "0", "-g", "1", folder / f"{width}.ts")
    for a, b in ((64, 96), (96, 64), (64, 64)):
        inputs = "|".join(str(folder / f"{w}.ts") for w in (a, b, a))
        run("ffmpeg", "-y", "-loglevel", "error", "-i", f"concat:{inputs}", "-c", "copy", clip)
        # The PNG encoder normally rescales the middle two frames. Even
        # matching PNGs cannot establish that all decoded rasters agreed.
        run("ffmpeg", "-y", "-loglevel", "error", "-i", clip, "-fps_mode", "passthrough", folder / "%d.png")
        if a == b:
            verify_clip(folder, 6)
        else:
            try:
                verify_clip(folder, 6)
            except ValueError as error:
                assert "wrong decoded raster at source frame 2" in str(error)
            else:
                raise AssertionError("accepted an auto-scaled resolution change")

    # Exercise the entire luma ramp, including neutral codes that decode to
    # different R/G/B integers. The independent PNG still uses FFmpeg RGB.
    ramp = np.tile(np.arange(256, dtype=np.uint8), (64, 1))
    raw_yuv = folder / "ramp.yuv"
    raw_yuv.write_bytes((ramp.tobytes()+bytes([128])*(ramp.size//2))*2)
    for matrix in (1, 6):
        path = folder / f"ramp-{matrix}.mp4"
        run("ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-video_size", "256x64",
            "-framerate", "1", "-colorspace", str(matrix), "-i", raw_yuv, "-c:v", "libx264", "-qp", "0", "-g", "1",
            "-colorspace", str(matrix), path)
        clip.write_bytes(path.read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            for frame in clip_frames(folder, 2, Path(tmp)):
                (folder / frame.name).write_bytes(frame.read_bytes())
        verify_clip(folder, 2)
        result = run(exe, "--media-worker", "decode", path, "video", "0", "-1", "paired", "16", "4")
        plan = json.loads(result.stdout)
        raw = np.fromfile(f"{path}.patches.0", dtype="<u2")
        patches = (raw.astype("<u4") << 16).view("<f4").reshape(64, 2, 16, 16, 3)
        actual = dict(grid=[[0, 2, 8]], slots=plan[4], patches=patches)
        profiles = video_profiles(path, plan[2])
        assert all(table is not None for _, table in profiles)
        verify_pixels(actual, folder, iter([0, 1]), profiles=profiles)

    # Reuse the same AVC samples. Only the transfer characteristic differs.
    gray = folder / "gray.mp4"
    Image.new("RGB", (64, 64), (128, 128, 128)).save(folder / "gray.png")
    run("ffmpeg", "-loglevel", "error", "-loop", "1", "-framerate", "1", "-i", folder / "gray.png",
        "-frames:v", "2", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-qp", "0", "-g", "1", gray)
    values = []
    for transfer in (1, 13, 8):
        path = folder / f"transfer-{transfer}.mp4"
        tags = f"h264_metadata=colour_primaries=1:transfer_characteristics={transfer}:matrix_coefficients=1"
        run("ffmpeg", "-loglevel", "error", "-i", gray, "-c", "copy", "-bsf:v", tags, "-color_primaries", "1",
            "-color_trc", str(transfer), "-colorspace", "1", "-movflags", "+write_colr", path)
        clip.write_bytes(path.read_bytes())
        for i in (1, 2):
            (folder / f"{i}.png").write_bytes((folder / "gray.png").read_bytes())
        verify_clip(folder, 2)
        result = run(exe, "--media-worker", "decode", path, "video", "0", "-1", "paired", "4", "4")
        plan = json.loads(result.stdout)
        raw = np.fromfile(f"{path}.patches.0", dtype="<u2")
        patches = (raw.astype("<u4") << 16).view("<f4").reshape(16, 2, 16, 16, 3)
        actual = dict(grid=[[0, 2, 2]], slots=plan[4], patches=patches)
        verify_pixels(actual, folder, iter([0, 1]), profiles=video_profiles(path, plan[2]))
        values.append(round(float(patches[0, 0, 0, 0, 0]+1)*127.5))
    assert values[1] == 128 and values[1] < values[0] < values[2], values


def check_small_avc(base):
    # Lossless AVC support depends on the platform decoder. A valid clock
    # does not guarantee pixel support. Never exclude all short rasters.
    for qp in (18, 0):
        path = base / f"small-{qp}.mp4"
        run("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=80x48:rate=7",
            "-frames:v", "12", "-c:v", "libx264", "-qp", str(qp), "-g", "6", path)
        args = [path, "video", "0", "-1", "paired"]
        plan = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
        assert plan[:2] == [80, 48] and (plan[4], plan[2]) == probe(path, True)
        result = subprocess.run([exe, "--media-worker", "decode", *args, "4", "4"],
                                capture_output=True, text=True, timeout=45)
        if qp == 0 and result.returncode:
            assert (result.returncode, result.stdout) == (2, "media_invalid\n"), result
            assert not list(base.glob(f"{path.name}.patches.*"))
        else:
            assert result.returncode == 0 and json.loads(result.stdout) == plan, result
            assert len(set(decoded_planes(path, plan[4]))) == len(plan[4])


def check_video_dependencies(base):
    def decode(path, start=0, end=-1):
        args = [path, "video", str(start), str(end), "paired"]
        plan = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
        assert (plan[4], plan[2]) == probe(path, True, start, None if end == -1 else end)
        result = run(exe, "--media-worker", "decode", *args, "4", "4")
        assert json.loads(result.stdout) == plan
        assert not list(base.glob("ks-video-*.mov"))
        return plan, decoded_planes(path, plan[4])

    source = ("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=7",
              "-frames:v", "30")
    # Reproduce the misplaced independence hints of a passthrough MOV export.
    for ratio, width in (("3/2", 96), ("2/3", 43)):
        flat = base / f"sar-{width}.mov"
        mixed = base / f"sar-{width}.mp4"
        run(*source, "-vf", f"setsar={ratio}", "-c:v", "libx264", "-bf", "0", "-g", "6",
            "-sc_threshold", "0", flat)
        run("ffmpeg", "-loglevel", "error", "-i", flat, "-c", "copy", "-movflags", "frag_keyframe", mixed)
        plan, planes = decode(flat)
        assert plan[:2] == [width, 64]
        other, pixels = decode(mixed)
        assert other[2:5] == plan[2:5] and pixels == planes

        raw = bytearray(flat.read_bytes())
        parents = []
        box = (0, len(raw))
        for kind in (b"moov", b"trak", b"mdia", b"minf", b"stbl"):
            box = child(raw, box, kind)
            parents.append(box)
        assert child(raw, (0, len(raw)), b"mdat")[1] <= parents[0][0]
        assert not child(raw, box, b"sdtp", optional=True)
        hints = bytearray(30)
        for slot in (7, 13, 19, 25):
            hints[slot] = 0x20
        extra = struct.pack(">I4sI", 12+len(hints), b"sdtp", 0) + hints
        for a, z in parents:
            struct.pack_into(">I", raw, a-8, z-a+8+len(extra))
        raw[box[1]:box[1]] = extra
        exported = base / f"exported-{width}.mov"
        exported.write_bytes(raw)
        assert decode(exported) == (plan, planes)
        assert exported.read_bytes() == raw

    # Split inside a B-frame group. The first three packets are not
    # contiguous in presentation order.
    split = base / "split-b.mp4"
    run(*source, "-c:v", "libx264", "-bf", "3", "-g", "6", "-sc_threshold", "0",
        "-movflags", "frag_keyframe", "-frag_duration", "400000", split)
    plan, _ = decode(split)
    assert plan[10] == 30 and plan[4] == [0, 4, 7, 11, 14, 18, 22, 25, 29]

    # An open GOP has pictures preceding its CRA in display order. Compare
    # isolated seeks against a control that can only decode from the first IDR.
    movie = base / "open-gop.mp4"
    run(*source, "-c:v", "libx265", "-tag:v", "hvc1", "-pix_fmt", "yuv420p10le",
        "-x265-params", "keyint=6:scenecut=0:open-gop=1:bframes=3:colorprim=9:transfer=16:colormatrix=9", movie)
    hybrid = base / "open-gop-hybrid.mp4"
    run("ffmpeg", "-loglevel", "error", "-i", movie, "-c", "copy", "-tag:v", "hvc1",
        "-movflags", "frag_keyframe", hybrid)
    raw = bytearray(movie.read_bytes())
    box = (0, len(raw))
    for kind in (b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stss"):
        box = child(raw, box, kind)
    assert struct.unpack_from(">I", raw, box[0]+4)[0] > 1
    struct.pack_into(">I", raw, box[0]+4, 1)
    for slot in (5, 10, 11):
        for label, data, offset in (("idr", raw, 0), ("flat", movie.read_bytes(), 0),
                                    ("mixed", hybrid.read_bytes(), 2)):
            clip = base / f"{label}-{slot}.mp4"
            clip.write_bytes(data)
            us = ((slot+offset)*1000000+3)//7
            plan, pixels = decode(clip, us, us+1)
            assert plan[4] == [slot] and plan[2] == [us]
            if label == "idr":
                expected = pixels
            assert pixels == expected


def check_hybrid(base):
    # The initial six samples are in stbl. Four truns supply the other 24.
    for bf, signed in ((0, False), (3, False), (3, True)):
        name = f"hybrid-{bf}-{signed}"
        encode = ("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=7",
                  "-frames:v", "30", "-c:v", "libx264", "-bf", str(bf), "-g", "6", "-sc_threshold", "0")
        flags = "frag_keyframe" + ("+negative_cts_offsets" if signed else "")
        preroll = 2 if bf and not signed else 0
        duration = 4571429 if preroll else 4285714
        slots = [0, 4, 7, 11, 14, 18, 22, 25, 29] if preroll else [0, 4, 8, 12, 17, 21, 25, 29]
        for scale in (7000, 1000, 3):
            clip = base / f"{name}-{scale}.mp4"
            run(*encode, "-movie_timescale", str(scale), "-movflags", flags, clip)
            args = [clip, "video", "0", "-1", "paired"]
            plan = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
            assert plan[8] == duration and plan[10] == 30 and plan[4] == slots, plan
            assert (slots, plan[2]) == probe(clip, True, end=duration)
            args[3] = str(duration)
            assert json.loads(run(exe, "--media-worker", "decode", *args, "4", "4").stdout) == plan
            planes = decoded_planes(clip, slots)
            if scale == 7000:
                baseline = planes
                assert len(set(planes)) == len(slots)
            assert planes == baseline

        # Compare a dependent picture that fails random access against the
        # same encode in an ordinary MP4, independent of the hybrid reader.
        source = 10 if bf else 7
        control = base / f"{name}-flat.mp4"
        run(*encode, control)
        sample = base / f"{name}-sample.mp4"
        sample.write_bytes(clip.read_bytes())

        def frame(path, offset):
            us = ((source+offset)*1000000+3)//7
            args = [path, "video", str(us), str(us+1), "paired"]
            plan = json.loads(run(exe, "--media-worker", "decode", *args, "4", "4").stdout)
            assert (plan[4], plan[2]) == ([source], [us]), plan
            return decoded_planes(path, [source])[0]

        assert frame(control, 0) == frame(sample, preroll)


def check_hybrid_hdr(base):
    # Keep the compressed samples and HDR metadata identical. The ordinary
    # container exercises the existing composition + ForceSDR color conversion.
    for transfer in (16, 18):
        hybrid = base / f"hybrid-hdr-{transfer}.mp4"
        flat = base / f"flat-hdr-{transfer}.mp4"
        run("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=7",
            "-frames:v", "30", "-c:v", "libx265", "-tag:v", "hvc1", "-pix_fmt", "yuv420p10le",
            "-x265-params", f"keyint=6:scenecut=0:open-gop=0:bframes=0:colorprim=9:transfer={transfer}:colormatrix=9",
            "-movflags", "frag_keyframe", "-movie_timescale", "3", hybrid)
        run("ffmpeg", "-loglevel", "error", "-i", hybrid, "-c", "copy", "-tag:v", "hvc1", flat)
        original = hybrid.read_bytes()
        assert len(list(boxes(original, 0, len(original), b"moof"))) == 4

        def decode(path, start, end):
            args = [path, "video", str(start), str(end), "paired"]
            plan = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
            assert plan[9] == "hdr-to-sdr-v1"
            assert json.loads(run(exe, "--media-worker", "decode", *args, "4", "4").stdout) == plan
            assert not list(base.glob("ks-video-*.mov"))
            return plan[4], plan[2], decoded_planes(path, plan[4])

        slots, times, planes = decode(hybrid, 0, -1)
        assert (slots, times) == probe(hybrid, True) and len(set(planes)) == len(slots)
        assert (slots, times, planes) == decode(flat, 0, -1)
        assert hybrid.read_bytes() == original
        # A second decode cannot create the existing patch files. The decoder
        # copy must also be released when writing the first group fails.
        failed = subprocess.run([exe, "--media-worker", "decode", hybrid, "video", "0", "-1", "paired", "4", "4"],
                                capture_output=True, text=True, timeout=45)
        assert (failed.returncode, failed.stdout) == (3, "media_unavailable\n"), failed
        assert not list(base.glob("ks-video-*.mov"))
        assert decoded_planes(hybrid, slots) == planes
        # Full sampling skips three of the four previously inaccessible frames.
        for source in (7, 13, 19, 25):
            us = (source*1000000+3)//7
            sample = base / f"hdr-{transfer}-{source}.mp4"
            control = base / f"control-{transfer}-{source}.mp4"
            sample.write_bytes(original)
            control.write_bytes(flat.read_bytes())
            result = decode(sample, us, us+1)
            assert result[:2] == ([source], [us])
            assert result == decode(control, us, us+1)
            assert sample.read_bytes() == original

        # A two-sample run can store the same two flags inline instead of
        # using tfhd defaults and first_sample_flags. Preserve all offsets.
        short = base / f"short-{transfer}.mp4"
        run("ffmpeg", "-loglevel", "error", "-i", hybrid, "-c", "copy", "-tag:v", "hvc1",
            "-frames:v", "8", "-movflags", "frag_keyframe", short)
        raw = bytearray(short.read_bytes())
        traf = child(raw, child(raw, (0, len(raw)), b"moof"), b"traf")
        a, end = child(raw, traf, b"tfhd")
        c, stop = child(raw, traf, b"trun")
        assert struct.unpack_from(">I", raw, a) == (0x39,)
        assert struct.unpack_from(">II", raw, c) == (0x205, 2)
        default, first = raw[end-4:end], raw[c+12:c+16]
        assert end <= c-8 and stop == c+24
        struct.pack_into(">I4sI", raw, a-8, end-a+4, b"tfhd", 0x19)
        struct.pack_into(">I4sI", raw, c-8, stop-c+12, b"trun", 0x601)
        raw[end-4:stop] = raw[end:c+12] + raw[c+16:c+20] + first + raw[c+20:stop] + default
        short.write_bytes(raw)
        control = base / f"short-control-{transfer}.mp4"
        control.write_bytes(flat.read_bytes())
        assert decode(short, 1000000, 1000001) == decode(control, 1000000, 1000001)


def check_fragment_offsets(base):
    # Keep the encoded frames fixed and move either all fragments or just
    # the last three. A signed trun removes B-frame preroll, not the tfdt gap.
    for flags in ("frag_keyframe+empty_moov", "frag_keyframe+empty_moov+negative_cts_offsets",
                  "delay_moov+negative_cts_offsets", "cmaf"):
        original = base / f"original-{flags}.mp4"
        run("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=7",
            "-frames:v", "30", "-c:v", "libx264", "-bf", "3", "-g", "6", "-sc_threshold", "0",
            "-video_track_timescale", "14336", "-movflags", flags, original)
        data = original.read_bytes()
        fragments = [child(data, box, b"traf") for box in boxes(data, 0, len(data), b"moof")]
        assert len(fragments) == 5
        preroll = 2 if flags == "frag_keyframe+empty_moov" else 0
        full = json.loads(run(exe, "--media-worker", "probe", original, "video", "0", "-1", "paired").stdout)
        assert (full[4], full[2]) == probe(original, True)
        assert full[2][0] == (285714 if preroll else 0)
        assert full[8] == (4571429 if preroll else 4285714)

        def frame(path, us, source):
            args = [path, "video", str(us), str(us+1), "paired"]
            plan = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
            assert (plan[4], plan[2]) == probe(path, True, us, us+1) == ([source], [us])
            assert json.loads(run(exe, "--media-worker", "decode", *args, "4", "4").stdout) == plan
            return decoded_planes(path, [source])[0]

        for start in (0, 2):
            raw = bytearray(data)
            for traf in fragments[start:]:
                pos, stop = child(raw, traf, b"tfdt")
                assert raw[pos] == 1 and stop-pos == 12
                tick, = struct.unpack_from(">Q", raw, pos+4)
                struct.pack_into(">Q", raw, pos+4, tick+14336)
            shifted = base / f"gap-{flags}-{start}.mp4"
            shifted.write_bytes(raw)
            plan = json.loads(run(exe, "--media-worker", "probe", shifted, "video", "0", "-1", "paired").stdout)
            assert (plan[4], plan[2]) == probe(shifted, True) and plan[8] == full[8]+1000000
            source = 6*start
            us = ((source+preroll)*1000000+3)//7
            for stage, grid in (("probe", []), ("decode", ["4", "4"])):
                failed = subprocess.run([exe, "--media-worker", stage, shifted, "video", str(us),
                                         str(us+1000000), "paired", *grid], capture_output=True, text=True, timeout=10)
                assert (failed.returncode, failed.stdout) == (2, "media_invalid\n"), failed
            control = base / f"control-{flags}-{start}.mp4"
            control.write_bytes(data)
            assert frame(control, us, source) == frame(shifted, us+1000000, source)


def check_fragment_duration(base):
    # B-frame preroll puts the last presentation end at (30+2)/7 seconds.
    # Change only mvhd, keeping every coded sample and track tick identical.
    source = base / "fragment-source.mp4"
    run("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=7",
        "-frames:v", "30", "-c:v", "libx264", "-bf", "3", "-g", "6", "-movie_timescale", "7000",
        "-movflags", "frag_keyframe+empty_moov", source)
    raw = bytearray(source.read_bytes())
    movie = child(raw, (0, len(raw)), b"moov")
    mvhd = child(raw, movie, b"mvhd")[0]
    assert raw[mvhd] == 0 and read_edits(source, 1) == (0, [])
    duration = 4571429
    slots = [0, 4, 7, 11, 14, 18, 22, 25, 29]
    for scale in (7000, 1000, 3):
        struct.pack_into(">I", raw, mvhd+12, scale)
        clip = base / f"fragment-{scale}.mp4"
        clip.write_bytes(raw)
        args = [clip, "video", "0", "-1", "paired"]
        plan = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
        assert plan[8] == duration and plan[10] == 30 and plan[4] == slots, plan
        assert (plan[4], plan[2]) == probe(clip, True, end=duration)
        args[3] = str(duration)
        assert json.loads(run(exe, "--media-worker", "decode", *args, "4", "4").stdout) == plan
        planes = decoded_planes(clip, slots)
        if scale == 7000:
            baseline = planes
            assert len(set(planes)) == len(slots) and planes[-2] == planes[-1]
        assert planes == baseline
        args[3] = str(duration+1)
        failed = subprocess.run([exe, "--media-worker", "probe", *args], capture_output=True, text=True, timeout=10)
        assert (failed.returncode, failed.stdout) == (2, "media_invalid\n")

    # The movie clock drops 0.2 s at scale 1. A tiny requested interval must
    # still be subject to the full 600 s presentation budget.
    long_clip = base / "fragment-limit.mp4"
    run("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=size=64x64:rate=10/3001",
        "-frames:v", "2", "-c:v", "libx264", "-bf", "0", "-movie_timescale", "1",
        "-movflags", "frag_keyframe+empty_moov", long_clip)
    failed = subprocess.run([exe, "--media-worker", "probe", long_clip, "video", "0", "1", "paired"],
                            capture_output=True, text=True, timeout=10)
    assert (failed.returncode, failed.stdout) == (2, "media_limit\n")


def check_edits(base):
    # Keep mdat and sample offsets untouched. Only resize the trailing movie boxes.
    original = base / "original.mp4"
    run("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=2:duration=3",
        "-c:v", "libx264", "-movie_timescale", "1000", "-video_track_timescale", "1000", original)
    data = original.read_bytes()
    movie = child(data, (0, len(data)), b"moov")
    assert child(data, (0, len(data)), b"mdat")[1] <= movie[0]-8
    track = child(data, movie, b"trak")
    container = child(data, track, b"edts")
    edits = child(data, container, b"elst")
    edit_start, edit_end = edits
    first = read_edits(original, 1)[1][0][1]
    clip = base / "clip.mp4"
    args = [clip, "video", "0", "-1", "paired"]

    def write(version, entries, scale=1000):
        entry = struct.Struct(">Qqi" if version else ">Iii")
        raw = bytearray(data)
        raw[edit_start:edit_end] = struct.pack(">II", version << 24, len(entries)) + b"".join(
            entry.pack(length, source, rate) for length, source, rate in entries)
        for a, b in (movie, track, container, edits):
            struct.pack_into(">I", raw, a-8, b-a+8+len(raw)-len(data))
        if scale != 1000:
            mvhd = child(data, movie, b"mvhd")[0]
            tkhd = child(data, track, b"tkhd")[0]
            assert data[mvhd] == data[tkhd] == 0
            struct.pack_into(">II", raw, mvhd+12, scale, 3*scale)
            struct.pack_into(">I", raw, tkhd+20, 3*scale)
        clip.write_bytes(raw)

    play = (1500, first, 65536)
    for version in (0, 1):
        for rate in (-65536, -1, 0):
            bad = (1500, first, rate)
            for entries in ([(3000, first, rate)], [bad, play], [play, bad]):
                write(version, entries)
                try:
                    probe(clip, True)
                except ValueError as error:
                    assert "unsupported video edit" in str(error)
                else:
                    raise AssertionError(entries)
                for stage, grid in (("probe", []), ("decode", ["4", "4"])):
                    result = subprocess.run([exe, "--media-worker", stage, *args, *grid],
                                            capture_output=True, text=True, timeout=10)
                    assert (result.returncode, result.stdout) == (2, "media_invalid\n"), result
                    assert not list(base.glob("clip.mp4.patches*"))
        write(version, [(1500, -1, 0), play])
        plan = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
        assert (plan[4], plan[2]) == probe(clip, True) == ([0, 1, 2], [1500000, 2000000, 2500000])
    # The generator may echo an exact request time yet return the preceding
    # picture. Compare every BF16 plane with the same unedited coded sample.
    baseline = json.loads(run(exe, "--media-worker", "decode", original, *args[1:], "4", "4").stdout)
    assert baseline[4] == list(range(6))
    planes = decoded_planes(original, baseline[4])
    assert len(set(planes)) == 6

    def check_pixels(name, entries, begin=0, end=-1, mode="paired", version=0, scale=1000):
        write(version, entries, scale)
        path = base / f"{name}.mp4"
        clip.rename(path)
        return verify_pixels(path, begin, end, mode)

    def verify_pixels(path, begin, end, mode):
        request = [path, "video", str(begin), str(end), mode]
        slots, times = probe(path, mode == "paired", begin, None if end == -1 else end)
        plan = json.loads(run(exe, "--media-worker", "probe", *request).stdout)
        assert (plan[4], plan[2]) == (slots, times)
        assert json.loads(run(exe, "--media-worker", "decode", *request, "4", "4").stdout) == plan
        expected = [planes[i] for i in slots + slots[-1:]*(len(slots) % 2)]
        assert decoded_planes(path, slots) == expected, (path, slots, times)
        return slots, times

    for rate in (1.5, 3, 6, 9, 24, 30, 60, 240):
        length = int(3000 / rate)
        check_pixels(f"rate-{rate}", [(length, first, int(rate*65536)), (3000-length, -1, 65536)])
    check_pixels("single", [(1000, first, 3*65536), (2000, -1, 65536)], 333333, 333334)
    check_pixels("partial", [(334, first, 3*65536), (2666, first, 32768)], mode="auto")
    check_pixels("slow", [(3000, first, 49152)], mode="auto")
    # 1 second divided by 38412/65536 is 1706133.499947... us.
    # Rounding via nanoseconds moves it across both request boundaries.
    for version in (0, 1):
        slow = [(3000, first, 38412)]
        assert check_pixels(f"end-{version}", slow, end=1706134, version=version) == (
            [0, 1, 2], [0, 853067, 1706133])
        assert check_pixels(f"start-{version}", slow, begin=1706134, version=version) == ([3], [2559200])
        assert check_pixels(f"tick-{version}", slow, 1706133, 1706134, version=version) == ([2], [1706133])
        # The first edit ends exactly at source frame 2. AVFoundation can
        # report 1.000000001 seconds, which would include the excluded endpoint.
        for scale in (1500, 3500):
            head = (1000, first, scale*65536//1000)
            for offset in (-1, first+1500):
                edits_list = [head, (3*scale-1000, offset, 32768)]
                slots, _ = check_pixels(f"boundary-{version}-{scale}-{offset}", edits_list,
                                        version=version, scale=scale)
                assert slots == ([0, 1] if offset == -1 else [0, 1, 3, 4, 5])
    # Add 1/3 second of gap and 1/3 second of playback before rounding.
    shifted = [(500, -1, 65536), (3000, first, 98304), (1000, -1, 65536)]
    assert check_pixels("shifted-clock", shifted, scale=1500)[1] == [
        333333, 666667, 1000000, 1333333, 1666667, 2000000]
    assert check_pixels("half", [(46, first, 64*65536), (2954, -1, 65536)])[1][1] == 7813
    # The last nonempty edit has no declared duration. The decoder exposes
    # the source at unit speed even when the movie presents it at another rate.
    fragment = base / "open.mp4"
    run("ffmpeg", "-loglevel", "error", "-i", original, "-c", "copy", "-movflags", "delay_moov", fragment)
    raw = bytearray(fragment.read_bytes())
    moov = child(raw, (0, len(raw)), b"moov")
    trak = child(raw, moov, b"trak")
    _, stop = child(raw, child(raw, trak, b"edts"), b"elst")
    duration, entries = read_edits(fragment, 1)
    assert duration == 0 and len(entries) == 1 and entries[0][0] == 0
    for rate, total, begin, end in ((32768, 6000000, 4000000, -1), (98304, 2000000, 0, -1),
                                    (131072, 1500000, 0, 1000000), (38412, 5118400, 1706133, 1706134)):
        struct.pack_into(">i", raw, stop-4, rate)
        path = base / f"open-{rate}.mp4"
        path.write_bytes(raw)
        full = json.loads(run(exe, "--media-worker", "probe", path, *args[1:]).stdout)
        assert full[8] == total and (full[4], full[2]) == probe(path, True)
        verify_pixels(path, begin, end, "paired")
        failed = subprocess.run([exe, "--media-worker", "probe", path, "video", "0", str(total+1), "paired"],
                                capture_output=True, text=True, timeout=10)
        assert (failed.returncode, failed.stdout) == (2, "media_invalid\n")
    struct.pack_into(">i", raw, stop-4, 128)
    fragment.write_bytes(raw)
    failed = subprocess.run([exe, "--media-worker", "probe", fragment, "video", "0", "1000", "paired"],
                            capture_output=True, text=True, timeout=10)
    assert (failed.returncode, failed.stdout) == (2, "media_limit\n")

    # A 1/4096 s edit ends just after source frame 1. Its presentation
    # and the following edit's first frame round to the same microsecond.
    collision = [(1, first+1, 2048*65536), (12287, first+1000, 32768)]
    for mode in ("auto", "paired"):
        assert check_pixels(f"collision-{mode}", collision, 244, 245, mode, scale=4096) == (
            [1, 2], [244, 244])
    # Slowing the first three raw frames produces a valid 1 Hz fixture.
    write(1, [(3000, first, 32768)])
    run("ffmpeg", "-loglevel", "error", "-i", original, "-frames:v", "3", "-fps_mode", "passthrough",
        base / "%d.png")
    assert fixture_plan(base, 3, True) == ([0, 1, 2], [0, 1000000, 2000000], [0, 1, 2])
    verify_clip(base, 3)
    plan = json.loads(run(exe, "--media-worker", "decode", *args, "4", "4").stdout)
    assert (plan[4], plan[2]) == probe(clip, True)
    # Skip source 1, reorder and repeat. Numbered PNGs remain in movie order.
    write(0, [(1000, first+i*500, 32768) for i in (2, 0, 2)])
    assert fixture_plan(base, 3, True)[0] == [2, 0, 2]
    try:
        verify_clip(base, 3)
    except ValueError as error:
        assert "clip frame 1 differs" in str(error)
    else:
        raise AssertionError("accepted PNGs in source order")
    (base / "2.png").write_bytes((base / "1.png").read_bytes())
    (base / "1.png").write_bytes((base / "3.png").read_bytes())
    verify_clip(base, 3)


with tempfile.TemporaryDirectory() as tmp:
    base = Path(tmp)
    check_clean_aperture(base)
    check_mjpeg_ocr(base)
    check_prores_ocr(base)
    check_patch_rollback(base)
    check_decode_workspace(base)
    check_media_device_limit(base)
    check_media_turn(base)
    check_track_display(base)
    check_changing_formats(base)
    check_png_color_keys(base)
    check_reference_rasters(base)
    check_small_avc(base)
    check_video_dependencies(base)
    check_hybrid(base)
    check_hybrid_hdr(base)
    check_fragment_offsets(base)
    check_fragment_duration(base)
    check_edits(base)
    source = ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=10:duration=4"]
    raster = base / "frame.png"
    run(*source, "-frames:v", "1", raster)
    env = dict(os.environ, KS_VISION_AUDIT="1")
    env.pop("KS_VISION_FORCE_UPLOAD", None)
    for flag in (None, "0", "10", "1"):
        image = base / f"frame-{flag}.png"
        image.write_bytes(raster.read_bytes())
        flags = {} if flag is None else {"KS_VISION_FORCE_UPLOAD": flag}
        result = subprocess.run([exe, "--media-worker", "decode", image, "image", "0", "-1", "auto", "4", "4"],
                                env=env | flags, capture_output=True, text=True, timeout=45, check=True)
        patches = Path(f"{image}.patches").read_bytes()
        uploaded = next(int(line.split("=")[1]) for line in result.stderr.splitlines()
                        if line.startswith("vision uploaded_bytes="))
        if flag is None:
            baseline = patches
        assert patches == baseline and patches
        assert (uploaded > 0 if flag == "1" else uploaded == 0), (flag, uploaded)
    sparse = base / "sparse.mp4"
    run(*source[:-1], "testsrc2=size=64x64:rate=1:duration=3", "-c:v", "libx264", sparse)
    # Five overlapping groups exceed the 4K display budget. Four fit.
    large = base / "large.mp4"
    run(*source[:-1], "color=size=3840x2160:rate=1:duration=9", "-c:v", "libx264", "-preset", "ultrafast", large)
    for end, expected in ((5000000, [0, 1, 2, 3, 4]), (4000000, [0, 1, 1, 2, 2, 3, 3])):
        slots, times = probe(large, False, end=end)
        plan = json.loads(run(exe, "--media-worker", "probe", large, "video", "0", str(end), "auto").stdout)
        assert slots == plan[4] == expected and times == plan[2], plan
    for clip, raster, rate, reason in (
            (large, None, None, "media_limit"),
            (base / "long.mp4", "64x64", "1/310", "media_limit"),
            (base / "wide.mp4", "8194x256", "1", "media_limit"),
            (base / "area.mp4", "4098x4098", "1", "media_limit"),
            (base / "aspect.mp4", "4096x32", "1", "media_invalid")):
        if raster:
            run(*source[:-1], f"color=size={raster}:rate={rate}", "-frames:v", "2",
                "-c:v", "libx264", "-preset", "ultrafast", clip)
        for mode in ("auto", "paired"):
            try:
                probe(clip, mode == "paired")
            except ValueError as error:
                assert str(error).startswith(reason), error
            else:
                raise AssertionError(f"unexpected reference admission: {clip}")
            result = subprocess.run([exe, "--media-worker", "probe", clip, "video", "0", "-1", mode],
                                    capture_output=True, text=True, timeout=10)
            assert (result.returncode, result.stdout) == (2, reason+"\n"), result
    # A left-hand white square rotates down and left at +45 degrees.
    # Check its location on the expanded canvas, not just the reported extent.
    marker = base / "marker.mp4"
    run(*source[:-1], "color=black:size=128x64:rate=1:duration=3", "-vf",
        "drawbox=x=8:y=8:w=16:h=16:color=white:t=fill", "-c:v", "libx264", marker)
    for angle, x, y in ((45, 11, 43), (-45, 21, 11)):
        tilted = base / f"tilted{angle}.mov"
        run("ffmpeg", "-loglevel", "error", "-display_rotation", str(angle), "-i", marker, "-c", "copy", tilted)
        args = [tilted, "video", "0", "-1", "auto"]
        plan = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
        assert plan[:2] == [136, 136] and (plan[4], plan[2]) == probe(tilted, False), plan
        assert json.loads(run(exe, "--media-worker", "decode", *args, "4", "4").stdout) == plan
        data = Path(f"{tilted}.patches.0").read_bytes()

        def red(px, py):
            patch = (py//32*2 + px//32)*4 + py//16%2*2 + px//16%2
            offset = (patch*512 + py%16*16 + px%16)*6
            return int.from_bytes(data[offset:offset+2], "little")

        assert red(x, y) == 0x3f80 and red(32, 32) == 0xbf80, (angle, red(x, y), red(32, 32))
    oversized = base / "oversized.mov"
    run("ffmpeg", "-loglevel", "error", "-display_rotation", "45", "-i", large, "-c", "copy", oversized)
    for stage in ("probe", "decode"):
        grid = ["4", "4"] if stage == "decode" else []
        result = subprocess.run([exe, "--media-worker", stage, oversized, "video", "0", "4000000", "auto", *grid],
                                capture_output=True, timeout=10)
        assert (result.returncode, result.stdout) == (2, b"media_limit\n"), result
    try:
        probe(oversized, False, end=4000000)
    except ValueError as error:
        assert "raster dimensions" in str(error), error
    else:
        raise AssertionError("unbounded rotated raster")
    variable = base / "vfr.mp4"
    run(*source[:-1], "testsrc2=size=64x64:rate=10:duration=1", "-vf", "setpts=N+floor(N/4)*2",
        "-fps_mode", "vfr", "-c:v", "libx264", variable)
    # Keep the entire fast-start sample table while cutting the media data.
    fast = base / "fast.mp4"
    run("ffmpeg", "-loglevel", "error", "-i", variable, "-c", "copy", "-movflags", "+faststart", fast)
    movie = fast.read_bytes()
    start = movie.index(b"mdat") + 4
    if movie.index(b"moov") >= start:
        raise AssertionError("missing fast-start metadata")
    packets = json.loads(run("ffprobe", "-v", "error", "-select_streams", "v:0",
                             "-show_entries", "packet=pos", "-of", "json", fast).stdout)["packets"]
    for packet in packets[1:]:
        boundary = base / "packet-boundary.mp4"
        boundary.write_bytes(movie[:int(packet["pos"])])
        try:
            probe(boundary, False)
        except ValueError as error:
            assert "media_invalid" in str(error), error
        else:
            raise AssertionError("accepted incomplete packet table")
        result = subprocess.run([exe, "--media-worker", "probe", boundary, "video", "0", "-1", "auto"],
                                capture_output=True, timeout=10)
        assert (result.returncode, result.stdout) == (2, b"media_invalid\n"), result
    edited = base / "edited.mp4"
    run("ffmpeg", "-loglevel", "error", "-ss", "0.25", "-i", fast, "-c", "copy", edited)
    clock = json.loads(run(exe, "--media-worker", "probe", edited, "video", "0", "-1", "auto").stdout)
    assert probe(edited, False) == (clock[4], clock[2]), clock
    for fraction in (1, 5, 9):
        broken = base / f"truncated-{fraction}.mp4"
        broken.write_bytes(movie[:start+(len(movie)-start)*fraction//10])
        try:
            probe(broken, False)
        except ValueError as error:
            assert "media_invalid" in str(error), error
        else:
            raise AssertionError("truncated video clock accepted")
        for stage in ("probe", "decode"):
            grid = ["4", "4"] if stage == "decode" else []
            result = subprocess.run([exe, "--media-worker", stage, broken, "video", "0", "-1", "auto", *grid],
                                    capture_output=True, timeout=10)
            if (result.returncode, result.stdout) != (2, b"media_invalid\n") or list(base.glob(broken.name+".patches.*")):
                raise AssertionError((stage, fraction, result))
    for mode in ("auto", "paired"):
        slots, times = probe(variable, mode == "paired")
        plan = json.loads(run(exe, "--media-worker", "probe", variable, "video", "0", "-1", mode).stdout)
        assert len(set(b-a for a, b in zip(times, times[1:]))) > 1, times
        assert plan[2] == times and plan[4] == slots, plan
        for start, end in ((100000, 1100000), (200000, 800000), (400001, 1100001)):
            slots, times = probe(variable, mode == "paired", start, end)
            plan = json.loads(run(exe, "--media-worker", "probe", variable, "video", str(start), str(end), mode).stdout)
            assert (plan[4], plan[2]) == (slots, times) and plan[7:9] == [start, end], plan
    # Move the first P frame onto a B frame. FFmpeg's best-effort
    # timestamps hide the collision, while the raw presentation clock does not.
    duplicate = base / "duplicate.mp4"
    run(*source[:-1], "testsrc2=size=64x64:rate=10:duration=1", "-bf", "2", "-x264-params", "b-adapt=0",
        "-video_track_timescale", "10000", "-c:v", "libx264", duplicate)
    movie = bytearray(duplicate.read_bytes())
    offset = movie.index(b"ctts") + 20
    assert movie[offset:offset+8] == bytes.fromhex("00000001 00000fa0")
    movie[offset+4:offset+8] = (2000).to_bytes(4, "big")
    duplicate.write_bytes(movie)
    try:
        probe(duplicate, False)
    except ValueError as error:
        assert "invalid presentation clock" in str(error)
    else:
        raise AssertionError("ambiguous PTS used as a reference")
    # AVFoundation coalesces the coincident samples into one presentation.
    plan = json.loads(run(exe, "--media-worker", "probe", duplicate, "video", "0", "-1", "auto").stdout)
    assert plan[10] == 9 and plan[2] == [0, 400000, 600000, 900000] and plan[4] == [0, 3, 5, 8], plan
    planes = {}
    for mode, slots in [("auto", [0, 1, 1, 2, 2]), ("paired", [0, 1, 2])]:
        # Each decode owns its patch paths and creates them exclusively.
        clip = base / f"{mode}.mp4"
        clip.write_bytes(sparse.read_bytes())
        args = [clip, "video", "0", "-1", mode]
        plan = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
        assert plan[3] == (mode == "auto") and plan[4] == slots and plan[10] == 3, plan
        assert json.loads(run(exe, "--media-worker", "decode", *args, "4", "4").stdout) == plan
        planes[mode] = decoded_planes(clip, slots)
    a, b, c, pad = planes["paired"]
    assert len({a, b, c}) == 3 and c == pad
    assert planes["auto"] == [a, b, b, c, c, c]
    for flags in ("frag_keyframe+empty_moov", "delay_moov"):
        fragment = base / f"{flags}.mp4"
        run("ffmpeg", "-loglevel", "error", "-i", sparse, "-c", "copy", "-movflags", flags, fragment)
        args = [fragment, "video", "0", "-1", "paired"]
        plan = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
        assert probe(fragment, True) == (plan[4], plan[2]), plan
    # Both cuts retain keyframe preroll. Test source ordinals and actual pixels
    # independently of the timestamps reported by either implementation.
    for cut, first in (("0.25", 750000), ("1", 0)):
        for mode in ("auto", "paired"):
            clip = base / f"trim-{cut}-{mode}.mp4"
            run("ffmpeg", "-loglevel", "error", "-ss", cut, "-i", sparse, "-c", "copy", clip)
            args = [clip, "video", "0", "-1", mode]
            plan = json.loads(run(exe, "--media-worker", "probe", *args).stdout)
            slots = [1, 2, 2] if mode == "auto" else [1, 2]
            times = [first+(i-1)*1000000 for i in slots]
            assert (plan[4], plan[2]) == probe(clip, mode == "paired") == (slots, times), plan
            assert json.loads(run(exe, "--media-worker", "decode", *args, "4", "4").stdout) == plan
            assert decoded_planes(clip, slots) == ([b, c, c, c] if mode == "auto" else [b, c])
            for end in (10000, 750000, 750001, first+1000000):
                result = subprocess.run([exe, "--media-worker", "probe", clip, "video", "0", str(end), mode],
                                        capture_output=True, text=True, timeout=10)
                if end <= first:
                    assert (result.returncode, result.stdout) == (2, "media_invalid\n"), result
                    try:
                        probe(clip, mode == "paired", end=end)
                    except ValueError:
                        continue
                    raise AssertionError("accepted empty edit interval")
                trimmed = json.loads(result.stdout)
                assert (trimmed[4], trimmed[2]) == probe(clip, mode == "paired", end=end) == ([1], [first])
    # Remux the same coded frames with different PTS. Pixel digests must stay
    # reusable while the language template receives different time markers.
    shifted = base / "shifted.mp4"
    run("ffmpeg", "-loglevel", "error", "-itsscale", "1.5", "-i", sparse, "-c", "copy", shifted)
    args = [shifted, "video", "0", "-1", "paired"]
    plan = json.loads(run(exe, "--media-worker", "decode", *args, "4", "4").stdout)
    assert plan[2] == [0, 1500000, 3000000], plan
    for i in range(2):
        assert Path(f"{shifted}.patches.{i}").read_bytes() == Path(f"{base}/paired.mp4.patches.{i}").read_bytes()
    sdr = base / "anamorphic.mp4"
    run(*source, "-vf", "setsar=3/2", "-c:v", "libx264", "-g", "5", "-sc_threshold", "0", sdr)
    verify(sdr, [192, 96], "sdr-v1")
    rotated = base / "rotated.mov"
    run("ffmpeg", "-loglevel", "error", "-display_rotation", "90", "-i", sdr, "-c", "copy", rotated)
    verify(rotated, [96, 192], "sdr-v1")
    hdr = base / "pq.mp4"
    run(*source, "-c:v", "libx265", "-tag:v", "hvc1", "-pix_fmt", "yuv420p10le",
        "-x265-params", "keyint=5:scenecut=0:open-gop=0:colorprim=9:transfer=16:colormatrix=9", hdr)
    mapped = verify(hdr, [128, 96], "hdr-to-sdr-v1")
    # Keep coded samples fixed and change only the transfer and color metadata.
    control = base / "bt709.mp4"
    run("ffmpeg", "-loglevel", "error", "-i", hdr, "-c", "copy", "-tag:v", "hvc1",
        "-bsf:v", "hevc_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", control)
    assert mapped != verify(control, [128, 96], "sdr-v1")
print("Video worker checks passed")
