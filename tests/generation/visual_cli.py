"""Live CLI, timestamp-only remux and visual cache checks. Pass EXE MODEL ABC_FIXTURE."""
import base64
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time


def motion_clip(path, reverse=False):
    # Keep source pixels identical under time reversal.
    x = "272-128*t" if reverse else "16+128*t"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=white:s=384x192:r=1:d=3", "-f", "lavfi", "-i", "color=red:s=96x96:r=1:d=3",
                    "-filter_complex", f"overlay=x={x}:y=48", "-c:v", "libx264", "-crf", "0", path],
                   check=True)


def run(exe, model, fixture, work):
    with socket.socket() as port:
        port.bind(("127.0.0.1", 0))
        host = f"127.0.0.1:{port.getsockname()[1]}"
    env = dict(os.environ, KERNSTRIDE_HOME=str(work), KERNSTRIDE_HOST=host, HF_HUB_OFFLINE="1")
    for key in ("KERNSTRIDE_API_KEY", "KS_VISION_AUDIT_DIR", "KS_VISION_AUDIT_BY_SLOT", "KS_VISION_EXPORT"):
        env.pop(key, None)
    (work / "Modelfile").write_text(f"FROM {json.dumps(str(model))}\nPARAMETER num_ctx 8192\n")
    subprocess.run([exe, "create", "audit", "-f", work / "Modelfile"], env=env, check=True)
    clip = fixture / "clip.mp4"
    shifted = work / "shifted.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-itsscale", "1.5", "-i", clip, "-c", "copy", shifted],
                   check=True)
    log = work / "server.log"

    def cli(*args, fail=False):
        result = subprocess.run([exe, "run", "audit", *args], env=env, timeout=300, capture_output=True)
        if (result.returncode != 0) != fail or not fail and not result.stdout.strip():
            raise RuntimeError((args, result.returncode, result.stderr[-512:]))
        return result.stdout.decode().strip()

    def video(path, *, invalid=False, **options):
        media = "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode()
        content = [dict(type="input_video", video_data=media, temporal_mode="paired", **options),
                   dict(type="input_text", text="Read the codes in order.")]
        body = dict(model="audit", temperature=0, max_output_tokens=10,
                    input=[dict(role="user", content=content)])
        start = log.stat().st_size
        conn = http.client.HTTPConnection(host, timeout=300)
        try:
            conn.request("POST", "/kernstride/v1/responses", json.dumps(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = json.load(response)
            if invalid:
                trace = log.read_bytes()[start:].decode()
                if response.status != 400 or data["error"]["code"] != "invalid_request" or "reserved_bytes " in trace:
                    raise RuntimeError((response.status, data, trace))
                return
            if response.status != 200:
                raise RuntimeError(data)
        finally:
            conn.close()
        usage = data["usage"]
        return usage["input_tokens_details"]["cached_tokens"], log.read_bytes()[start:].decode()

    def history(follow=None):
        url = "data:image/png;base64," + base64.b64encode((fixture / "2.png").read_bytes()).decode()
        messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                  {"type": "text", "text": "Read the code."}]}]
        if follow:
            messages.extend([{"role": "assistant", "content": "B"}, {"role": "user", "content": follow}])
        body = dict(model="audit", messages=messages, reasoning_effort="medium", temperature=0, max_tokens=3)
        start = log.stat().st_size
        conn = http.client.HTTPConnection(host, timeout=300)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = json.load(response)
            if response.status != 200:
                raise RuntimeError(data)
        finally:
            conn.close()
        trace = log.read_bytes()[start:].decode()
        rows = re.findall(r"fp32 ([0-9a-f]{64}) top1=", trace)
        if len(rows) != 3:
            raise RuntimeError(trace[-1200:])
        usage = data["usage"]
        return usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"], rows

    env["KS_VISION_AUDIT"] = "1"
    prompts = ("Read it again.", "Repeat in lowercase.")
    warm = []

    @contextmanager
    def server(*options):
        with log.open("wb") as output:
            proc = subprocess.Popen([exe, "serve", "--video", "--sessions", "1", *options],
                                    env=env, stdout=output, stderr=subprocess.STDOUT)
            try:
                for _ in range(600):
                    if proc.poll() is not None:
                        raise RuntimeError(log.read_text()[-512:])
                    if "KernStride http" in log.read_text():
                        break
                    time.sleep(.2)
                else:
                    raise TimeoutError("visual server")
                yield
            finally:
                proc.terminate()
                proc.wait(timeout=60)

    def interrupt(marker):
        # Wait for the worker's own phase signal, never a fixed delay.
        image = "data:image/png;base64," + base64.b64encode((fixture / "3.png").read_bytes()).decode()
        parts = [dict(type="input_image", image_url=image), dict(type="input_text", text=" a"*6000)]
        body = dict(model="audit", input=[dict(role="user", content=parts)], temperature=0, max_output_tokens=3)
        start = log.stat().st_size

        def wait_for(signal):
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                with log.open("rb") as lines:
                    lines.seek(start)
                    trace = lines.read().decode(errors="replace")
                if signal in trace:
                    return trace
                if "request failed status=" in trace or "fp32 " in trace:
                    break
                time.sleep(.005)
            raise RuntimeError((signal, trace[-800:]))

        conn = http.client.HTTPConnection(host, timeout=300)
        try:
            conn.request("POST", "/v1/responses", json.dumps(body), {"Content-Type": "application/json"})
            trace = wait_for(marker)
            if "fp32 " in trace:
                raise RuntimeError(("late disconnect", marker))
        finally:
            conn.close()
        trace = wait_for("request failed status=499 ")
        if "execution_ms " not in trace or "fp32 " in trace or "prefix published" in trace:
            raise RuntimeError(("request survived disconnect", trace[-800:]))
        (work / "output.f32").unlink(missing_ok=True)
        print("Disconnected before generation at", marker, flush=True)

    env["KS_VISION_AUDIT_DIR"] = str(work)
    with server("--cache-ram-mib", "1024", "--cache-ssd-mib", "0", "--feature-ssd-mib", "0"):
        for signal in ("audit media_begin", "audit vit_begin", "audit cursor=2048 "):
            interrupt(signal)
        # Check that the single permit and audit output can be reused.
        history()
        (work / "output.f32").unlink()
    del env["KS_VISION_AUDIT_DIR"]

    with server("--cache-ram-mib", "1024"):
        count, cached, _ = history()
        for follow in prompts:
            _, hit, rows = history(follow)
            if cached or hit != count - 1:
                raise RuntimeError(("medium prefix", count, cached, hit))
            warm.append(rows)
    with server("--cache-ram-mib", "0", "--cache-ssd-mib", "0", "--feature-ram-mib", "0", "--feature-ssd-mib", "0"):
        for follow, expected in zip(prompts, warm):
            _, hit, rows = history(follow)
            if hit or rows != expected:
                raise RuntimeError(("medium replay", follow, hit, rows, expected))
        print("Medium append and fork passed", flush=True)
    with server("--cache-ram-mib", "1024"):
        fast = work / "fast.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", clip, "-c", "copy", "-movflags", "+faststart", fast],
                       check=True)
        raw = fast.read_bytes()
        start = raw.index(b"mdat") + 4
        fast.write_bytes(raw[:start+(len(raw)-start)//2])
        video(fast, invalid=True)
        cached, first = video(clip)
        if cached or first.count("vision encoded rows=") != 2:
            raise RuntimeError(first)
        for path, options in ((shifted, {}), (clip, dict(start_us=0, end_us=2900000))):
            cached, trace = video(path, **options)
            if cached or trace.count("vision hit rows=") != 2 or "vision encoded" in trace:
                raise RuntimeError(trace)
        print("Timestamp and interval changes preserve only the expected features", flush=True)
        same = work / "same.png"
        for frame in ("1.png", "2.png"):
            same.write_bytes((fixture / frame).read_bytes())
            start = log.stat().st_size
            cli("--image", same, "--text", "Read the code.")
            trace = log.read_bytes()[start:].decode()
            if "prefix cold 0 " not in trace or "vision encoded" not in trace:
                raise RuntimeError(trace)
        cli("--image", same, "--text", "Compare with", "--image", fixture / "1.png",
            "--video", clip, "--text", "Describe in order.")
        cli("--video", clip, "--video-range-us", "4000000", "5000000", "--text", "Inspect", fail=True)
        same.write_bytes(b"invalid")
        cli("--image", same, "--text", "Inspect", fail=True)
        cli("Reply with one word.")
        print("Same-path replacement, mixed CLI and text recovery passed")
        motion = work / "motion.mp4"
        motion_clip(motion)
        direction = "Which side does the red square move toward? Answer only left or right."
        location = "Which side of the frame contains the red square? Answer only left or right."
        answers = [cli("--video", motion, "--text", direction)]
        for start in (0, 2000000):
            answers.append(cli("--video", motion, "--video-range-us", str(start), str(start+1000000),
                               "--text", location))
        choices = [re.findall(r"\b(?:left|right)\b", a.lower()) for a in answers]
        if choices != [["right"], ["left"], ["right"]]:
            raise RuntimeError(("motion or interval answer", answers))
        reverse = work / "reverse.mp4"
        motion_clip(reverse, reverse=True)
        for first, second, order in ((motion, reverse, ["right", "left"]), (reverse, motion, ["left", "right"])):
            result = cli("--text", "Clip 1:", "--video", first, "--text", "Clip 2:", "--video", second, "--text",
                         "Which direction does the red square move in each clip? Give left or right for each in order.")
            if re.findall(r"\b(?:left|right)\b", result.lower()) != order:
                raise RuntimeError(("ordered motion", order, result))
        print("Motion, interval and swapped order answers passed")


if __name__ == "__main__":
    from model_lock import hold_for_process
    hold_for_process()
    with tempfile.TemporaryDirectory() as directory:
        run(*map(Path, sys.argv[1:]), Path(directory))
