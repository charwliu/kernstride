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
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        error = {"message": "service timeout", "code": "service_timeout"}

        def event(data):
            self.wfile.write(b"data: " + json.dumps(data).encode() + b"\n\n")

        if self.path.endswith("/responses"):
            event({"type": "response.failed", "response": {"error": error}})
            return
        event({"choices": [{"delta": {"content": "visible"}}]})
        text = body["messages"][-1]["content"]
        if text == "cancel":
            started.set()
            try:
                self.rfile.read(1)
            except ConnectionResetError:
                pass
        elif text == "next":
            self.wfile.write(b"data: [DONE]\n\n")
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
    for args in (["hi"], ["--image", str(fixture)]):
        result = subprocess.run(cli + args, stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
        assert result.returncode and b"service_timeout" in result.stderr and b"HTTP 200" not in result.stderr, result
        assert result.stdout == (b"visible" if args == ["hi"] else b"")
    master, slave = pty.openpty()
    with subprocess.Popen(cli, stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            os.write(master, b"cancel\n")
            assert started.wait(5)
            proc.send_signal(signal.SIGINT)
            os.write(master, b"next\n/exit\n")
            out, err = proc.communicate(timeout=8)
            assert proc.returncode == 0 and b"Cancelled" in err and out.endswith(b"visible\n"), (out, err)
            assert len(requests) == 4 and requests[-1]["messages"] == [{"role":"user","content":"next"}]
        finally:
            if proc.poll() is None:
                proc.kill()
            os.close(master)
            os.close(slave)
    server.shutdown()
print("Chat and Responses stream errors and interactive cancellation passed")
