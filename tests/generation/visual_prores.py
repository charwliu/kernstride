"""Read progressive ProRes 422 block means before 10-bit IDCT rounding.

Bitstream conventions: FFmpeg libavcodec/proresdec.c, picture and slice
headers and adaptive DC codebooks. No AC decoding or RGB conversion here.
"""
from functools import lru_cache
import struct

import numpy as np

# A DC coefficient contributes scale * matrix[0] / 32 to an 8x8 block.
DC_UNIT = 32


def dc_values(plane, count):
    """Decode the DC prefix only. AC samples still come from FFmpeg."""
    if not plane:
        return [0]*count
    # A codeword has at most 31 bits. Bound the bit string independently
    # of slice payload size, including on damaged input.
    prefix = plane[:4*count]
    bits = format(int.from_bytes(prefix, "big"), f"0{8*len(prefix)}b")
    pos = 0
    values = []
    negative = False
    previous = 5
    for i in range(count):
        # Rice order, exponential order and last Rice prefix length.
        if i == 0:
            rice, exp, limit = 5, 6, 0
        else:
            rice, exp, limit = ((0, 1, 0), (1, 2, 0), (2, 3, 1), (3, 4, 0))[min(3, (previous+1)//2)]
        zeros = bits.find("1", pos)-pos
        if zeros < 0:
            raise ValueError("truncated ProRes DC prefix")
        pos += zeros+1
        width = rice if zeros <= limit else exp+zeros-limit-1
        if zeros+1+width > 31 or pos+width > len(bits):
            raise ValueError("invalid ProRes DC code")
        base = zeros << rice if zeros <= limit else ((limit+1) << rice)+(1 << width)-(1 << exp)
        code = base+int("0"+bits[pos:pos+width], 2)
        pos += width
        if i == 0:
            value = (code//2) ^ -(code & 1)
        else:
            negative = (negative != bool(code & 1)) if code else False
            value += (-1 if negative else 1)*((code+1)//2)
            previous = code
        if not -32768 <= value <= 32767:
            raise ValueError("invalid ProRes DC coefficient")
        values.append(value)
    return values


@lru_cache(maxsize=256)
def slice_means(data, count, luma_weight, chroma_weight):
    header = data[0] >> 3
    scale = data[1]
    y, u = struct.unpack_from(">HH", data, 2)
    if header < 6 or not y or header+y+u > len(data):
        raise ValueError("invalid ProRes slice")
    end = len(data) if header < 8 else header+y+u+struct.unpack_from(">H", data, 6)[0]
    if end > len(data):
        raise ValueError("short ProRes slice")
    scale = min(224, max(1, scale))
    if scale > 128:
        scale = (scale-96)*4
    planes = data[header:header+y], data[header+y:header+y+u], data[header+y+u:end]
    # Keep the fractional component, including for nonstandard chroma weights.
    dc = np.array(dc_values(planes[0], 4*count)+dc_values(planes[1], 2*count)+
                  dc_values(planes[2], 2*count), dtype=np.int64)
    luma = dc[:4*count].reshape(count, 2, 2).transpose(1, 0, 2)
    uv = dc[4*count:].reshape(2, count, 2).transpose(2, 1, 0)
    weighted = np.concatenate((luma*luma_weight, uv*chroma_weight), axis=2)
    return (512*DC_UNIT+scale*weighted).clip(0, 1023*DC_UNIT).astype(np.uint16)


def block_means(packet, width, height):
    """Return Y-left, Y-right, Cb, Cr for each 16x8 unit."""
    if (min(width, height) < 1 or len(packet) < 164 or packet[4:8] != b"icpf" or packet[8:10] != b"\0\x94" or
            packet[20] & 0xcc != 0x80 or packet[27] & 3 != 3 or
            struct.unpack_from(">HH", packet, 16) != (width, height)):
        raise ValueError("unsupported ProRes frame")
    picture = memoryview(packet)[156:]
    header = picture[0] >> 3
    step = full_step = 1 << (picture[7] >> 4)
    columns, rows = (width+15)//16, (height+15)//16
    if header < 8 or step > 8 or picture[7] & 15:
        raise ValueError("unsupported ProRes picture")
    # Each row ends in the descending powers of two in its remainder.
    slices = rows*(columns//step+(columns % step).bit_count())
    sizes = np.frombuffer(picture, ">u2", slices, header)
    result = np.empty((2*rows, columns, 4), dtype=np.uint16)
    offset = header+sizes.nbytes
    x = y = 0
    for size in sizes.tolist():
        while x+step > columns:
            step //= 2
        if size < 6 or offset+size > len(picture):
            raise ValueError("short ProRes picture")
        data = bytes(picture[offset:offset+size])
        result[y:y+2, x:x+step] = slice_means(data, step, packet[28], packet[92])
        offset += size
        x += step
        if x == columns:
            x = 0
            y += 2
            step = full_step
    return result[:(height+7)//8]
