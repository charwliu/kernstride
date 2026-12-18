"""Independent presentation-clock reference for single-track visual fixtures."""
from decimal import Decimal
from fractions import Fraction
import json
import subprocess


def sample(pts, duration, paired, max_groups=8):
    if not pts or duration <= 0 or pts[0] < 0 or any(a >= b for a, b in zip(pts, pts[1:])):
        raise ValueError("invalid presentation clock")
    count = min(len(pts), max(4, min(16, duration // 500000)))
    indices = [round(Fraction(i*(len(pts)-1), max(count-1, 1))) for i in range(count)]
    if (not paired and count == len(pts) and 2 <= count <= min(8, max_groups) and
            all(b-a > 500000 for a, b in zip(pts, pts[1:]))):
        indices = [0] + [i for i in indices[1:] for _ in range(2)]
    return indices, [pts[i] for i in indices]


def interval(pts, duration, paired, start=0, end=None, max_groups=8):
    end = duration if end is None else end
    if not 0 <= start < end <= duration:
        raise ValueError("invalid interval")
    selected = [i for i, value in enumerate(pts) if start <= value < end]
    slots, times = sample([pts[i] for i in selected], end-start, paired, max_groups)
    return [selected[i] for i in slots], times


def check_dimensions(width, height):
    if width > 8192 or height > 8192 or width*height > 16777216:
        raise ValueError("media_limit: raster dimensions")
    if min(width, height) <= 0 or max(width, height) > 64*min(width, height):
        raise ValueError("media_invalid: raster aspect ratio")


def probe(path, paired, start=0, end=None):
    """Apply the worker's admission bounds around the independent slot calculation."""
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                   "-show_entries", "frame=pts_time,duration_time:stream=duration,width,height,sample_aspect_ratio",
                                   "-of", "json", path])
    data = json.loads(raw)
    pts = [int(Decimal(f["pts_time"])*1000000) for f in data["frames"]]
    if not pts:
        raise ValueError("empty presentation clock")
    duration = int(Decimal(data["streams"][0]["duration"])*1000000)
    # Reordered VFR tracks can report a stream duration shorter than the last PTS.
    duration = max(duration, pts[-1] + int(Decimal(data["frames"][-1].get("duration_time", "0"))*1000000))
    if duration > 600000000 or len(pts) > 72000:
        raise ValueError("media_limit: duration or frame count")
    # The native budget uses display pixels, including sample aspect ratio.
    # Quarter turns swap the axes without changing their product.
    stream = data["streams"][0]
    sar = stream.get("sample_aspect_ratio", "N/A")
    ratio = Fraction(1) if sar in ("N/A", "0:1") else Fraction(sar.replace(":", "/"))
    width, height = stream["width"], stream["height"]
    check_dimensions(width, height)
    check_dimensions(width * ratio, height)
    pixels = int(width * ratio + Fraction(1, 2)) * height
    if not pixels:
        raise ValueError("media_invalid: empty raster")
    max_groups = 33554432 // pixels
    slots, times = interval(pts, duration, paired, start, end, max_groups)
    if (len(slots)+1)//2 > max_groups:
        raise ValueError("media_limit: padded frame budget")
    return slots, times
