#!/usr/bin/env python3
"""以 Python 增量 UTF-8 replace 采集字节边界参考；独立工具，不参与原生构建。"""
import codecs
import hashlib
from pathlib import Path
import random
import struct
import sys


def main():
    target = Path(sys.argv[1])
    cases = [b''] + [bytes([a]) for a in range(256)]
    cases += [bytes([a, b]) for a in range(256) for b in range(256)]
    edge = [0, 0x41, 0x7f, 0x80, 0x8f, 0x90, 0x9f, 0xa0, 0xbf, 0xc0, 0xdf, 0xed, 0xef, 0xf0, 0xff]
    for lead in (0xe0, 0xe1, 0xed, 0xef, 0xf0, 0xf1, 0xf4):
        for second in range(256):
            for third in edge:
                cases.append(bytes([lead, second, third]))
                if lead >= 0xf0:
                    for fourth in (0x41, 0x80, 0xbf, 0xff):
                        cases.append(bytes([lead, second, third, fourth]))
    rng = random.Random(20261026)
    cases += [rng.randbytes(rng.randrange(1, 33)) for _ in range(4096)]
    cases += [s.encode('utf-8') for s in ['你好🙂', '\x00a\r\n', '\ufeff\ufffe\U0010ffff', 'e\u0301']]
    with target.open('xb') as out:
        out.write(b'UTF80001' + struct.pack('<I', len(cases)))
        def write(data):
            out.write(struct.pack('<I', len(data)) + data)
        for data in cases:
            write(data)
            decoder = codecs.getincrementaldecoder('utf-8')('replace')
            emitted = [decoder.decode(bytes([b]), final=False).encode('utf-8') for b in data]
            emitted.append(decoder.decode(b'', final=True).encode('utf-8'))
            assert b''.join(emitted) == data.decode('utf-8', 'replace').encode('utf-8')
            for chunk in emitted: write(chunk)
    print('UTF-8 cases', len(cases), 'sha256', hashlib.sha256(target.read_bytes()).hexdigest(), 'python', sys.version)


if __name__ == '__main__':
    main()
