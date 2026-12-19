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
        if kind is None or name == kind:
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


def video_track(data, movie, track_id):
    tracks = [track for track in boxes(data, *movie, b"trak")
              if header_fields(data, child(data, track, b"tkhd")) == (track_id,)]
    if len(tracks) != 1:
        raise ValueError("media_invalid: ambiguous video track")
    return tracks[0]


def check_dimensions(width, height):
    if width > 8192 or height > 8192 or width*height > 16777216:
        raise ValueError("media_limit: raster dimensions")
    if min(width, height) <= 0 or max(width, height) > 64*min(width, height):
        raise ValueError("media_invalid: raster aspect ratio")


def entry_geometry(data, start, end):
    """Read VisualSampleEntry extensions, skipping a private QuickTime palette."""
    if end-start < 78:
        raise ValueError("media_invalid: short video sample entry")
    width, height = struct.unpack_from(">HH", data, start+24)
    check_dimensions(width, height)
    depth, palette = struct.unpack_from(">HH", data, start+74)
    start += 78
    if depth <= 8 and not palette:
        if end-start < 8:
            raise ValueError("media_invalid: short colour table")
        last, = struct.unpack_from(">H", data, start+6)
        start += 8 + 8*(last+1)
        if start > end:
            raise ValueError("media_invalid: incomplete colour table")

    # FFprobe can normalize unsigned spacing through a signed rational.
    aspect = None
    pasp = child(data, (start, end), b"pasp", optional=True)
    if pasp:
        if pasp[1]-pasp[0] != 8:
            raise ValueError("media_invalid: pixel aspect size")
        h, v = struct.unpack_from(">II", data, pasp[0])
        if h and v:
            aspect = Fraction(h, v)

    clap = child(data, (start, end), b"clap", optional=True)
    if not clap:
        return (width, height), None, aspect
    if clap[1]-clap[0] != 32:
        raise ValueError("media_invalid: clean aperture size")
    fields = struct.unpack_from(">4IiIiI", data, clap[0])
    if not all(fields[1::2]):
        raise ValueError("media_invalid: clean aperture denominator")
    aperture = tuple(Fraction(n, d) for n, d in zip(fields[::2], fields[1::2]))
    w, h, dx, dy = aperture
    if not w or not h or w + 2*abs(dx) > width or h + 2*abs(dy) > height:
        raise ValueError("media_invalid: invalid clean aperture")
    check_dimensions(w, h)
    return (width, height), aperture, aspect


def clear_display_geometry(path, track_id):
    """Neutralize display matrices and selected-track dimensions in a private probe copy."""
    with open(path, "r+b") as file, mmap(file.fileno(), 0) as data:
        movie = child(data, (0, len(data)), b"moov")
        track = video_track(data, movie, track_id)
        for parent, kind, base in ((movie, b"mvhd", 36), (track, b"tkhd", 40)):
            start, stop = child(data, parent, kind)
            offset = start + base + (12 if data[start] else 0)
            if offset+36+(8 if kind == b"tkhd" else 0) > stop:
                raise ValueError("media_invalid: short display geometry")
            struct.pack_into(">9i", data, offset, 65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30)
            if kind == b"tkhd":
                # Zero means unspecified. A square-pixel display declaration
                # could otherwise mask a non-square aspect in the bitstream.
                struct.pack_into(">II", data, offset+36, 0, 0)


def sample_geometry(path, track_id):
    """Read the selected track transform and common sample description geometry."""
    with open(path, "rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as data:
        movie = child(data, (0, len(data)), b"moov")
        track = video_track(data, movie, track_id)
        # FFprobe composes the movie and track matrices. The worker extracts
        # one track into a fresh composition and uses only its linear transform.
        header, stop = child(data, track, b"tkhd")
        offset = header + (52 if data[header] else 40)
        if offset + 44 > stop:
            raise ValueError("media_invalid: short track geometry")
        matrix = struct.unpack_from(">9i", data, offset)
        extent = struct.unpack_from(">II", data, offset+36)  # unsigned 16.16
        transform = matrix[0], matrix[1], matrix[3], matrix[4]
        geometry = None
        for a, z in video_entries(data, track):
            current = entry_geometry(data, a, z)
            if geometry is not None and current != geometry:
                raise ValueError("media_invalid: variable sample geometry")
            geometry = current
        return (*geometry, transform, extent)


def video_entries(data, track):
    table = child(data, child(data, child(data, track, b"mdia"), b"minf"), b"stbl")
    start, end = child(data, table, b"stsd")
    if end-start < 8:
        raise ValueError("media_invalid: short sample description table")
    count, = struct.unpack_from(">I", data, start+4)
    seen = 0
    for entry in boxes(data, start+8, end, None):
        seen += 1
        yield entry
    if not seen or seen != count:
        raise ValueError("media_invalid: sample description count")


def prores_matrix(path, track_id, fallback):
    """Distinguish a MOV matrix declaration from FFprobe's frame header."""
    with open(path, "rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as data:
        movie = child(data, (0, len(data)), b"moov")
        track = video_track(data, movie, track_id)
        matrices = set()
        for start, end in video_entries(data, track):
            # ProRes is direct color, with no QuickTime palette.
            colr = child(data, (start+78, end), b"colr", optional=True)
            if not colr:
                matrices.add(None)
                continue
            a, z = colr
            if z-a < 10 or data[a:a+4] not in (b"nclc", b"nclx"):
                return fallback
            code, = struct.unpack_from(">H", data, a+8)
            matrices.add({1: "bt709", 2: None, 5: "bt470bg", 6: "smpte170m",
                          9: "bt2020nc"}.get(code, fallback))
        return matrices.pop() if len(matrices) == 1 else fallback


def read_edits(path, track_id):
    with open(path, "rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as data:
        movie = child(data, (0, len(data)), b"moov")
        scale, duration = header_fields(data, child(data, movie, b"mvhd"), movie=True)
        if not scale:
            raise ValueError("media_invalid: zero movie timescale")
        container = child(data, video_track(data, movie, track_id), b"edts", optional=True)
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


def fragment_clock(path, track_id, ticks):
    """Return verified presentation ticks and the initial sample count for hybrid files."""
    with open(path, "rb") as file, mmap(file.fileno(), 0, access=ACCESS_READ) as data:
        def number(box, offset, fmt=">I"):
            start, end = box
            if start+offset+struct.calcsize(fmt) > end:
                raise ValueError("media_invalid: short fragment field")
            return struct.unpack_from(fmt, data, start+offset)[0]

        root = (0, len(data))
        movie = child(data, root, b"moov")
        mvex = child(data, movie, b"mvex", optional=True)
        if not mvex:
            return ticks, 0
        track = video_track(data, movie, track_id)
        table = child(data, child(data, child(data, track, b"mdia"), b"minf"), b"stbl")
        sizes = child(data, table, b"stsz", optional=True) or child(data, table, b"stz2", optional=True)
        initial = number(sizes, 8) if sizes else 0
        if initial > len(ticks):
            raise ValueError("media_invalid: incomplete initial samples")

        def expand(kind):
            box = child(data, table, kind, optional=True)
            if not box and kind == b"ctts":
                return [0]*initial
            if not box or number(box, 0, ">B") > int(kind == b"ctts"):
                raise ValueError("media_invalid: sample time table")
            entries = number(box, 4)
            if box[1]-box[0] != 8+8*entries or entries > initial:
                raise ValueError("media_invalid: sample time table size")
            fmt = ">i" if number(box, 0, ">B") else ">I"
            values = []
            for index in range(entries):
                count = number(box, 8+8*index)
                if not count or count > initial-len(values):
                    raise ValueError("media_invalid: sample time run")
                values.extend([number(box, 12+8*index, fmt)]*count)
            if len(values) != initial:
                raise ValueError("media_invalid: incomplete sample time table")
            return values

        default = next((number(box, 12) for box in boxes(data, *mvex, b"trex")
                        if number(box, 4) == track_id), 0)
        raw = []
        dts = 0
        prefix = []
        if initial:
            for duration, cts in zip(expand(b"stts"), expand(b"ctts")):
                prefix.append(dts+cts)
                dts += duration
        negative = False
        for fragment in boxes(data, *root, b"moof"):
            for traf in boxes(data, *fragment, b"traf"):
                header = child(data, traf, b"tfhd")
                if number(header, 4) != track_id:
                    continue
                flags = number(header, 0)
                offset = 8 + (8 if flags & 1 else 0) + (4 if flags & 2 else 0)
                step = number(header, offset) if flags & 8 else default
                base = child(data, traf, b"tfdt", optional=True)
                if base:
                    version = number(base, 0, ">B")
                    if version > 1:
                        raise ValueError("media_invalid: fragment time version")
                    dts = number(base, 4, ">Q" if version else ">I")
                for run in boxes(data, *traf, b"trun"):
                    flags, count = number(run, 0), number(run, 4)
                    version = flags >> 24
                    pos = 8 + (4 if flags & 1 else 0) + (4 if flags & 4 else 0)
                    stride = 4 * ((flags >> 8) & 15).bit_count()
                    if version > 1 or pos+count*stride != run[1]-run[0] or initial+len(raw)+count > len(ticks):
                        raise ValueError("media_invalid: fragment sample table")
                    for _ in range(count):
                        duration = number(run, pos) if flags & 0x100 else step
                        pos += stride
                        # Composition offset is the last optional field. Only v1 is signed.
                        cts = number(run, pos-4, ">i" if version else ">I") if flags & 0x800 else 0
                        negative |= cts < 0
                        raw.append(dts+cts)
                        dts += duration
        if not raw:
            return ticks, 0
        if initial+len(raw) != len(ticks):
            raise ValueError("media_invalid: incomplete fragment samples")
        if not negative and not initial:
            return ticks, 0
        # FFprobe can normalize signed offsets differently in stbl and moof.
        # Verify each region independently without changing decoded frame order.
        # Decode order determines which clock a sample belongs to. A B-frame
        # from the next run can precede an initial sample in presentation order.
        ordered = sorted((tick, region) for region, samples in enumerate((prefix, raw)) for tick in samples)
        shifts = {}
        for actual, (expected, region) in zip(ticks, ordered):
            shift = actual - expected
            if shifts.setdefault(region, shift) != shift:
                raise ValueError("media_invalid: inconsistent fragment timestamps")
        return [tick for tick, _ in ordered], initial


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
