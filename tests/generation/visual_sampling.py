"""Independent presentation-clock reference for single-track visual fixtures."""
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from visual_edits import clear_display_geometry, check_dimensions, fragment_clock, read_edits, sample_geometry, timeline


def sample(pts, duration, paired, max_groups=8):
    # Raw ticks are strictly increasing in timeline(). Distinct presentations
    # can share a rounded microsecond and still occupy separate slots.
    if not pts or duration <= 0 or pts[0] < 0 or any(a > b for a, b in zip(pts, pts[1:])):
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


def display_geometry(stream):
    """Enclose all four corners using the MOV/MP4 16.16 linear transform."""
    width, height = stream["width"], stream["height"]
    check_dimensions(width, height)
    # The coded size has its own limit. The temporal budget uses the
    # clean display size after pixel aspect and track rotation.
    left = top = 0
    if "clean_aperture" in stream:
        w, h, dx, dy = stream["clean_aperture"]
        if w + 2*abs(dx) > width or h + 2*abs(dy) > height:
            raise ValueError("media_invalid: clean aperture outside frame")
        left = Fraction(width-w, 2) + dx
        top = Fraction(height-h, 2) + dy
        width, height = w, h
    else:
        margins = ("crop_left", "crop_right", "crop_top", "crop_bottom")
        for side in stream.get("side_data_list", []):
            if any(k in side for k in margins):
                if not all(type(side.get(k)) is int and side[k] >= 0 for k in margins):
                    raise ValueError("media_invalid: crop margins")
                left, top = side["crop_left"], side["crop_top"]
                width -= side["crop_left"] + side["crop_right"]
                height -= side["crop_top"] + side["crop_bottom"]
                break
    check_dimensions(width, height)
    aperture = left, top, width, height
    sar = stream.get("sample_aspect_ratio", "N/A")
    aspect = Fraction(1) if sar in ("N/A", "0:1") else Fraction(sar.replace(":", "/"))
    width *= aspect
    check_dimensions(width, height)
    matrix = stream.get("track_transform", (65536, 0, 0, 65536))
    a, b, c, d = (Fraction(x, 65536) for x in matrix)
    if a*d == b*c:
        raise ValueError("media_invalid: singular display matrix")
    width, height = abs(a)*width + abs(c)*height, abs(b)*width + abs(d)*height
    check_dimensions(width, height)
    size = int(width + Fraction(1, 2)), int(height + Fraction(1, 2))
    check_dimensions(*size)
    return size, aperture, (a*aspect, b*aspect, c, d)


def display_size(stream):
    return display_geometry(stream)[0]


def ffprobe(path, fields, *options):
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", *options,
                             "-show_entries", fields, "-of", "json", path], capture_output=True)
    # ffprobe can report truncated packets yet return success with a partial clock.
    if result.returncode or result.stderr.strip():
        raise ValueError("media_invalid: video probe failed")
    return json.loads(result.stdout)


def platform_aspect(path, track_id):
    """Read format spacing, never the track's transformed display dimensions."""
    # Offline FFmpeg-only checks use the observed square-pixel default for
    # these codecs. On macOS check every description on the selected track.
    if sys.platform != "darwin":
        return Fraction(1)
    helper = Path(__file__).with_name("video_aspect.swift")
    try:
        output = subprocess.check_output(["swift", helper, path, str(track_id)], text=True, timeout=30)
        ratios = {Fraction(line) for line in output.splitlines()}
    except (OSError, subprocess.SubprocessError, ValueError, ZeroDivisionError) as error:
        raise ValueError("media_invalid: pixel aspect probe failed") from error
    if len(ratios) != 1 or min(ratios) <= 0:
        raise ValueError("media_invalid: missing or variable pixel aspect")
    return ratios.pop()


def probe_data(path, *, check_rasters=False):
    # A cut exactly between packets can produce a clean EOF. Count physical
    # samples before applying edits, which can hide or repeat displayed frames.
    raw = ffprobe(path, "stream=nb_frames,nb_read_packets", "-ignore_editlist", "1", "-count_packets")
    streams = raw.get("streams", [])
    if not streams or not streams[0].get("nb_read_packets"):
        raise ValueError("media_invalid: missing video packets")
    track = streams[0]
    packets = int(track["nb_read_packets"])
    declared = int(track.get("nb_frames", packets))
    if declared > packets:
        raise ValueError("media_invalid: incomplete video packets")
    if packets > 72000:
        raise ValueError("media_limit: frame count")
    # FFmpeg's edited clock may discard preroll, renumber frames and snap
    # the first visible PTS to zero. Map raw presentation ticks independently.
    color_fields = ("pix_fmt", "color_range", "color_space", "color_transfer", "color_primaries", "chroma_location")
    fields = "pts,duration"
    if check_rasters:
        fields += ",width,height,pkt_pos,pkt_size," + ",".join(color_fields)
    data = ffprobe(path, f"frame={fields}:stream=id,codec_name,codec_tag_string,time_base,sample_aspect_ratio"
                         ":stream_side_data=crop_left,crop_right,crop_top,crop_bottom,displaymatrix", "-ignore_editlist", "1")
    stream = data["streams"][0]
    track_id = int(stream["id"], 0)
    duration, edits = read_edits(path, track_id)
    # Probe plans use the track declaration. The pixel audit separately
    # requires the decoder to produce this raster without rescaling.
    coded, aperture, aspect, transform, extent = sample_geometry(path, track_id)
    stream["width"], stream["height"] = coded
    stream["track_transform"] = transform
    if aperture:
        stream["clean_aperture"] = aperture
    # For these codecs FFprobe can report bitstream spacing even when
    # the platform format has no pixel aspect extension.
    # Probe geometry is required even when the system cannot decode pixels.
    if aspect is None and stream.get("codec_name") in (
            "mpeg4", "mjpeg", "mpeg2video", "dvvideo", "h263", "dpx", "tiff", "png", "mpeg1video"):
        aspect = platform_aspect(path, track_id)
    if aspect:
        stream["sample_aspect_ratio"] = f"{aspect.numerator}:{aspect.denominator}"
    elif (extent != (coded[0] << 16, coded[1] << 16)
          or any("displaymatrix" in side for side in stream.get("side_data_list", []))):
        # MOV may infer SAR from tkhd dimensions even with identity matrices.
        # Re-probe only SAR, retaining the original clock and geometry.
        with tempfile.TemporaryDirectory() as temp:
            neutral = Path(temp) / "neutral.mp4"
            shutil.copyfile(path, neutral)
            clear_display_geometry(neutral, track_id)
            source = ffprobe(neutral, "stream=id,sample_aspect_ratio", "-ignore_editlist", "1")["streams"][0]
            if int(source["id"], 0) != track_id:
                raise ValueError("media_invalid: different video track")
            stream["sample_aspect_ratio"] = source.get("sample_aspect_ratio", "N/A")
    frames = data.get("frames", [])
    if not frames or any("pts" not in frame for frame in frames):
        raise ValueError("media_invalid: missing presentation clock")
    ticks = [int(frame["pts"]) for frame in frames]
    ticks, initial = fragment_clock(path, track_id, ticks)
    # In hybrid MP4 nb_frames and mvhd can cover only the initial sample table.
    # Accept that count only after checking every selected-track trun.
    if (initial and len(ticks) != packets) or (declared != packets and (not initial or declared != initial)):
        raise ValueError("media_invalid: incomplete video packets")
    if initial and not edits:
        duration = 0
    tail = int(frames[-1].get("duration", 0))
    clock = timeline(ticks, Fraction(stream["time_base"]), duration, edits, tail)
    if check_rasters:
        # Check decoder output before FFmpeg's PNG encoder can silently
        # scale a changed frame back to the dimensions of the first one.
        # A pixel format change resets FFmpeg's select filter counter,
        # including changes in preroll hidden by the edit list.
        raster_fields = ("width", "height", *color_fields)
        if stream.get("codec_name") == "mjpeg" and len({f.get("pix_fmt") for f in frames}) > 1:
            stream["jpeg_packets"] = {i: (int(frames[i].get("pkt_pos", -1)), int(frames[i].get("pkt_size", 0)))
                                      for i in set(clock[0])}
        elif len({tuple(f.get(k) for k in raster_fields) for f in frames}) > 1:
            stream["changing_rasters"] = True
            stream["changing_size"] = any((f.get("width"), f.get("height")) != coded for f in frames)
        if (stream.get("codec_name") == "prores" and
                stream.get("codec_tag_string") in ("apco", "apcs", "apcn", "apch", "ap4h", "ap4x")):
            stream["prores_packets"] = {i: (int(frames[i].get("pkt_pos", -1)), int(frames[i].get("pkt_size", 0)))
                                        for i in set(clock[0])}
        stream["source_formats"] = {}
        for index in set(clock[0]):
            frame = frames[index]
            stream["source_formats"][index] = tuple(frame.get(k) for k in color_fields)
            if (frame.get("width"), frame.get("height")) != coded:
                raise ValueError(f"wrong decoded raster at source frame {index}")
    return stream, clock


def probe_plan(path, paired, start=0, end=None):
    """Apply the worker's admission bounds around the independent slot calculation."""
    stream, (source_ids, pts, duration) = probe_data(path)
    if duration > 600000000 or len(pts) > 72000:
        raise ValueError("media_limit: duration or frame count")
    width, height = display_size(stream)
    pixels = width * height
    max_groups = 33554432 // pixels
    slots, times = interval(pts, duration, paired, start, end, max_groups)
    if (len(slots)+1)//2 > max_groups:
        raise ValueError("media_limit: padded frame budget")
    # The worker reports source ordinals. Decoded PNGs use movie presentation order.
    return [source_ids[i] for i in slots], times, slots


def probe(path, paired, start=0, end=None):
    sources, times, _ = probe_plan(path, paired, start, end)
    return sources, times
