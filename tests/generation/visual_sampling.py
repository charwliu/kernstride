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


def display_size(stream):
    """Enclose all four corners using the MOV/MP4 16.16 linear transform."""
    width, height = stream["width"], stream["height"]
    check_dimensions(width, height)
    sar = stream.get("sample_aspect_ratio", "N/A")
    if sar not in ("N/A", "0:1"):
        width *= Fraction(sar.replace(":", "/"))
    check_dimensions(width, height)
    for side in stream.get("side_data_list", []):
        if "displaymatrix" not in side:
            continue
        rows = [line.split(":", 1)[-1].split() for line in side["displaymatrix"].strip().splitlines()]
        if len(rows) != 3 or any(len(row) != 3 for row in rows):
            raise ValueError("media_invalid: malformed display matrix")
        a, b, c, d = [Fraction(int(x), 65536) for row in rows[:2] for x in row[:2]]
        if a*d == b*c:
            raise ValueError("media_invalid: singular display matrix")
        width, height = abs(a)*width + abs(c)*height, abs(b)*width + abs(d)*height
        check_dimensions(width, height)
        break
    return int(width + Fraction(1, 2)), int(height + Fraction(1, 2))


def ffprobe(path, fields, *options):
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", *options,
                             "-show_entries", fields, "-of", "json", path], capture_output=True)
    # ffprobe can report truncated packets yet return success with a partial clock.
    if result.returncode or result.stderr.strip():
        raise ValueError("media_invalid: video probe failed")
    return json.loads(result.stdout)


def probe_data(path):
    # A cut exactly between packets can produce a clean EOF. Count physical
    # samples before applying edits, which can hide or repeat displayed frames.
    raw = ffprobe(path, "stream=nb_frames,nb_read_packets", "-ignore_editlist", "1", "-count_packets")
    streams = raw.get("streams", [])
    if not streams or not streams[0].get("nb_read_packets"):
        raise ValueError("media_invalid: missing video packets")
    track = streams[0]
    if "nb_frames" in track and track["nb_frames"] != track["nb_read_packets"]:
        raise ValueError("media_invalid: incomplete video packets")
    return ffprobe(path, "frame=pts_time,duration_time:stream=duration,width,height,sample_aspect_ratio"
                         ":stream_side_data=displaymatrix")


def probe(path, paired, start=0, end=None):
    """Apply the worker's admission bounds around the independent slot calculation."""
    data = probe_data(path)
    pts = [int(Decimal(f["pts_time"])*1000000) for f in data["frames"]]
    if not pts:
        raise ValueError("empty presentation clock")
    duration = int(Decimal(data["streams"][0]["duration"])*1000000)
    # Reordered VFR tracks can report a stream duration shorter than the last PTS.
    duration = max(duration, pts[-1] + int(Decimal(data["frames"][-1].get("duration_time", "0"))*1000000))
    if duration > 600000000 or len(pts) > 72000:
        raise ValueError("media_limit: duration or frame count")
    width, height = display_size(data["streams"][0])
    pixels = width * height
    if not pixels:
        raise ValueError("media_invalid: empty raster")
    max_groups = 33554432 // pixels
    slots, times = interval(pts, duration, paired, start, end, max_groups)
    if (len(slots)+1)//2 > max_groups:
        raise ValueError("media_limit: padded frame budget")
    return slots, times
