"""Live CLI, timestamp-only remux and visual cache checks. Pass EXE MODEL ABC_FIXTURE."""
import base64
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time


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

    def video(path, **options):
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
            if response.status != 200:
                raise RuntimeError(data)
        finally:
            conn.close()
        usage = data["usage"]
        return usage["input_tokens_details"]["cached_tokens"], log.read_bytes()[start:].decode()

    with log.open("wb") as output:
        proc = subprocess.Popen([exe, "serve", "--video", "--sessions", "1", "--cache-ram-mib", "1024"],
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
            same.write_bytes(b"invalid")
            cli("--image", same, "--text", "Inspect", fail=True)
            cli("Reply with one word.")
            print("Same-path replacement, mixed CLI and text recovery passed")
        finally:
            proc.terminate()
            proc.wait(timeout=60)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        run(*map(Path, sys.argv[1:]), Path(directory))
