"""Run with BUILD_DIR MODEL_DIR. Exercise the host-owned session without a server."""
import ctypes as c
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import zlib


def red_png():
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">2I5B", 128, 128, 8, 2, 0, 0, 0)
    pixels = (b"\0" + b"\xff\0\0" * 128) * 128
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")


def exercise(build, model, mode, image):
    run = c.CDLL(str(Path(build).resolve() / "libks_chat.dylib")).ks_chat_run_v1
    callback = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_void_p, c.c_size_t, c.c_int64)
    run.argtypes = [c.POINTER(c.c_void_p), c.c_char_p, c.c_void_p, callback,
                    c.POINTER(c.c_int64), c.c_char_p, c.c_size_t]
    handle = c.c_void_p()
    stats = (c.c_int64 * 6)()
    error = c.create_string_buffer(512)
    events = []
    cancel = False
    mtp = mode == "mtp"

    @callback
    def receive(_, data, length, count):
        if count:
            events.append((c.string_at(data, length).hex(), stats[3]))
        return int(cancel)

    def chat(messages, expected=0, **options):
        events.clear()
        error.value = b"stale"
        request = dict(path=model, messages=messages, limit=1, reuse=True, mtp=mtp,
                       temperature=0, topP=1, reasoning=False)
        request.update(options)
        old = handle.value
        result = run(c.byref(handle), json.dumps(request).encode(), None, receive, stats, error, len(error))
        assert result == expected, (result, error.value, options)
        assert bool(error.value) == (expected == -1), error.value
        if expected == -1:
            assert handle.value == old and not events and not any(stats)
        assert not list(Path(os.environ["TMPDIR"]).glob("ks-chat-*"))
        assert not Path(image + ".patches").exists()

    try:
        prompt = [dict(role="user", content="hi")]
        picture = dict(role="user", content="What color?", image=image)
        if not mtp:
            # Keep the directory and request path fixed while replacing a tokenizer file.
            original = Path(model).resolve()
            snapshot = Path(image).parent / "snapshot"
            snapshot.mkdir()
            for file in original.iterdir():
                (snapshot / file.name).symlink_to(file)
            model = str(snapshot)
            chat(prompt)
            tokenizer = snapshot / "tokenizer_config.json"
            tokenizer.unlink()
            tokenizer.write_text("{")
            chat(prompt, -1)
            tokenizer.unlink()
            tokenizer.symlink_to(original / tokenizer.name)
            chat(prompt)
            tokens = stats[0]
            assert tokens > 0
            # Empty history is checked immediately after sampling, before any
            # inference. Preserve the live session on either validation error.
            for key, boundary in (("temperature", 2), ("topP", 1)):
                request = dict(path=model, messages=[], limit=1, reuse=True, mtp=False,
                               temperature=0, topP=1, reasoning=False)
                request[key] = "@literal@"
                for literal, valid in [(f"{boundary}.00000000000000001", False),
                                       (f"{boundary}00000000000000001e-17", False),
                                       (f"{boundary}0.00e-1", True), ("1e-310", True)]:
                    raw = json.dumps(request).replace('"@literal@"', literal)
                    old = handle.value
                    result = run(c.byref(handle), raw.encode(), None, receive, stats, error, len(error))
                    expected = b"Empty chat history" if valid else b"Invalid output budget or sampling options"
                    assert result == -1 and error.value == expected, (key, literal, error.value)
                    assert handle.value == old and not any(stats)
            for bad in ([], [dict(role="invalid", content="x")], [dict(role="tool", content="x")],
                        [dict(prompt[0], extra=True)], [dict(picture, role="assistant")],
                        [picture, dict(picture, image=image + ".missing")]):
                chat(bad, -1)
            for bad in (dict(limit=65537-tokens), dict(limit=65536), dict(temperature=3),
                        dict(topP=0), dict(tools=[]), dict(mtp=True, reuse=1), dict(mtp=True, limit=65535)):
                chat(prompt, -1, **bad)
            chat(prompt + [dict(role="assistant", content="Hello"), dict(role="user", content="again")])
            assert stats[1] == tokens, list(stats)
            chat(prompt, reasoning=True, limit=3)
            assert len(events) == 3 and all(not data for data, _ in events), events
            chat([picture, picture])
            cancel = True
            chat([picture], 1)
            cancel = False
        chat([picture], limit=8)
        assert len(events) == stats[2] and stats[2] > 2 and bool(stats[3]) == mtp, list(stats)
        assert all(0 <= b[1] - a[1] <= 1 for a, b in zip(events, events[1:])), events
        print(json.dumps([list(stats[:3]), stats[5], [piece for piece, _ in events]]))
    finally:
        run(c.byref(handle), None, None, receive, stats, error, len(error))


if len(sys.argv) == 5:
    from model_lock import hold_for_process
    hold_for_process()
    exercise(*sys.argv[1:])
else:
    build, model = sys.argv[1:]
    with tempfile.TemporaryDirectory() as work:
        image = Path(work) / "color.png"
        image.write_bytes(red_png())
        results = []
        for mode in ("native", "mtp"):
            p = subprocess.run([sys.executable, __file__, build, model, mode, str(image)],
                               env=dict(os.environ, TMPDIR=work, KS_VISION_AUDIT="1"),
                               text=True, capture_output=True, timeout=300)
            assert p.returncode == 0, p.stderr
            stats, eos, pieces = json.loads(p.stdout)
            rows = re.findall(r"^fp32 ([0-9a-f]{64}) top1=(\d+)$", p.stderr, re.M)
            assert len(rows) >= len(pieces), p.stderr
            results.append((stats, eos, pieces, rows[-len(pieces):]))
        assert results[0] == results[1], results
        print("Local chat validation, reuse, image cleanup and bitwise visual MTP passed,", len(pieces), "rows")
