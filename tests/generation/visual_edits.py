"""Read MOV/MP4 track edits for the independent single-video-track reference."""
from bisect import bisect_left
from fractions import Fraction
from mmap import mmap, ACCESS_READ
import struct


def boxes(data, start, end, kind):
    """Walk direct children only. Never scan media payloads for box names."""
    while start < end:
        if end-start < 8:
            raise ValueError("media_invalid: short box header")
        size, name = struct.unpack_from(">I4s", data, start)
        header = 8
        if size == 1:
            if end-start < 16:
                raise ValueError("media_invalid: short extended box")
            size, = struct.unpack_from(">Q", data, start+8)
            header = 16
        elif size == 0:
            size = end-start
        if not header <= size <= end-start:
            raise ValueError("media_invalid: invalid box size")
        if name == kind:
            yield start+header, start+size
        start += size


def child(data, parent, kind, optional=False):
    matches = list(boxes(data, *parent, kind))
    if not matches and optional:
        return None
    if len(matches) != 1:
        raise ValueError(f"media_invalid: missing or duplicate {kind!r}")
    return matches[0]


def header_fields(data, box, movie=False):
    # Both tkhd and mvhd start with version/flags and two creation/modification times.
    start, end = box
    if start == end or data[start] not in (0, 1):
        raise ValueError("media_invalid: invalid movie header")
    wide = data[start] == 1
    offset = start + (20 if wide else 12)
    fmt = (">IQ" if wide else ">II") if movie else ">I"
    if offset + struct.calcsize(fmt) > end:
        raise ValueError("media_invalid: short movie header")
    return struct.unpack_from(fmt, data, offset)


def read_edits(path, track_id):
    with open(path, "rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as data:
        movie = child(data, (0, len(data)), b"moov")
        scale, duration = header_fields(data, child(data, movie, b"mvhd"), movie=True)
        if not scale:
            raise ValueError("media_invalid: zero movie timescale")
        tracks = [track for track in boxes(data, *movie, b"trak")
                  if header_fields(data, child(data, track, b"tkhd")) == (track_id,)]
        if len(tracks) != 1:
            raise ValueError("media_invalid: ambiguous video track")
        container = child(data, tracks[0], b"edts", optional=True)
        edits = child(data, container, b"elst", optional=True) if container else None
        if not edits:
            return Fraction(duration, scale), []
        start, end = edits
        if end-start < 8 or data[start] not in (0, 1):
            raise ValueError("media_invalid: invalid edit header")
        count, = struct.unpack_from(">I", data, start+4)
        entry = struct.Struct(">Qqi" if data[start] else ">Iii")
        if start+8 + count*entry.size != end:
            raise ValueError("media_invalid: edit count")
        segments = []
        for offset in range(start+8, end, entry.size):
            length, source, rate = entry.unpack_from(data, offset)
            if source < -1 or (source != -1 and rate <= 0):
                raise ValueError("unsupported video edit")
            segments.append((Fraction(length, scale), source, Fraction(rate, 65536)))
        return Fraction(duration, scale), segments


def micros(seconds):
    # CMTime rounds nonnegative half ticks away from zero.
    return int(seconds*1000000 + Fraction(1, 2))


def timeline(ticks, time_base, duration, edits, tail=0):
    """Map source presentation ordinals to movie time, before interval selection."""
    if not ticks or time_base <= 0 or any(a >= b for a, b in zip(ticks, ticks[1:])):
        raise ValueError("invalid presentation clock")
    if len(ticks) > 72000:
        raise ValueError("media_limit: frame count")
    # Fragmented MP4 can leave mvhd and the last edit open until EOF.
    # Use the source presentation end only for that case, never to extend a trim.
    if not duration:
        if tail <= 0:
            raise ValueError("media_invalid: unknown presentation end")
        duration = (ticks[-1] + tail)*time_base
        if edits and not edits[-1][0] and edits[-1][1] >= 0:
            _, source, rate = edits[-1]
            length = (duration - source*time_base)/rate
            edits = edits[:-1] + [(length, source, rate)]
        if edits:
            duration = sum(length for length, _, _ in edits)
    source_ids, times = [], []
    target = Fraction(0)
    for length, source, rate in edits or [(duration, 0, 1)]:
        if source != -1:
            stop = source + length*rate/time_base
            for i in range(bisect_left(ticks, source), bisect_left(ticks, stop)):
                source_ids.append(i)
                times.append(micros(target + (ticks[i]-source)*time_base/rate))
                if len(times) > 72000:
                    raise ValueError("media_limit: frame count")
        target += length
    return source_ids, times, micros(duration)
