"""Exercise the CLI's stream reader and interrupt handling without a model."""
import http.server
import json
import os
import pathlib
import pty
import signal
import socket
import subprocess
import sys
import tempfile
import threading

started = threading.Event()
requests = []


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data":[]}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        requests.append(body)
        text = body["messages"][-1]["content"] if "messages" in body else "media"
        if text == "budget":
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"code": "context_length_exceeded",
                "param": "messages", "message": "context exceeded"}}).encode())
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        error = {"message": "service timeout", "code": "service_timeout"}

        def event(data):
            self.wfile.write(b"data: " + json.dumps(data).encode() + b"\n\n")

        if self.path.endswith("/responses"):
            if self.server.media == "failed":
                event({"type": "response.failed", "response": {"error": error}})
                return
            for seq, status in enumerate(["created", "in_progress", "completed"]):
                if status == "completed" and self.server.media == "missing":
                    return
                event({"type": "response." + status, "sequence_number": seq,
                       "response": {"id": "resp_a", "status": status}})
            if self.server.media == "late":
                event({"type": "response.output_text.delta", "sequence_number": 3, "delta": "late"})
            return
        done = b"data: [DONE]\n\n"
        if text == "bare":
            self.wfile.write(done)
            return
        if text == "wrong":
            event({"type": "response.completed"})
            return
        event({"choices": [{"delta": {"role": "assistant"}}]})
        event({"choices": [{"delta": {"content": "visible"}}]})
        if text == "unfinished":
            self.wfile.write(done)
            return
        if text == "cancel":
            started.set()
            try:
                self.rfile.read(1)
            except ConnectionResetError:
                pass
        elif text in ("next", "late", "missing", "duplicate"):
            event({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            if text != "missing":
                self.wfile.write(done)
            if text == "late":
                event({"choices": [{"delta": {"content": "late"}}]})
            if text == "duplicate":
                self.wfile.write(done)
        else:
            event({"error": error})


with tempfile.TemporaryDirectory() as root, socket.socket(socket.AF_UNIX) as control, \
        http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
    port = server.server_port
    control.bind(root + f"/control-{port}.sock")
    os.environ.update(KERNSTRIDE_HOME=root, KERNSTRIDE_HOST=f"127.0.0.1:{port}")
    os.environ.pop("KERNSTRIDE_API_KEY", None)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cli = [str(pathlib.Path(sys.argv[1]).resolve() / "kernstride"), "run", "test"]
    fixture = pathlib.Path(root) / "transport.png"
    fixture.write_bytes(b"opaque")
    server.media = "failed"
    for args in (["hi"], ["--image", str(fixture)]):
        result = subprocess.run(cli + args, stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
        assert result.returncode and b"service_timeout" in result.stderr and b"HTTP 200" not in result.stderr, result
        assert result.stdout == (b"visible" if args == ["hi"] else b"")
    for text in ("bare", "wrong", "unfinished", "missing", "late", "duplicate", "budget"):
        result = subprocess.run(cli + [text], stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
        assert result.returncode and b"late" not in result.stdout, (text, result)
        if text == "budget":
            assert not result.stdout and all(key in result.stderr for key in
                [b"HTTP 400", b"context_length_exceeded", b"messages", b"context exceeded"]), result
    for server.media in ("missing", "late", "ok"):
        result = subprocess.run(cli + ["--image", str(fixture)], stdin=subprocess.DEVNULL,
                                capture_output=True, timeout=10)
        assert (result.returncode == 0) == (server.media == "ok") and b"late" not in result.stdout, result
    requests.clear()
    master, slave = pty.openpty()
    with subprocess.Popen(cli, stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            os.write(master, b"cancel\n")
            assert started.wait(5)
            proc.send_signal(signal.SIGINT)
            os.write(master, b"next\n/exit\n")
            out, err = proc.communicate(timeout=8)
            assert proc.returncode == 0 and b"Cancelled" in err and out.endswith(b"visible\n"), (out, err)
            assert len(requests) == 2 and requests[-1]["messages"] == [{"role":"user","content":"next"}]
        finally:
            if proc.poll() is None:
                proc.kill()
            os.close(master)
            os.close(slave)
    server.shutdown()
print("Chat and Responses stream errors and interactive cancellation passed")
