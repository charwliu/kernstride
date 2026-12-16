"""Exercise online Codex config publication with local synthetic tool responses."""
import hashlib
import http.server
import json
import os
from pathlib import Path
import socketserver
import subprocess
import sys
import tempfile
import threading
import tomllib


class Admin(socketserver.StreamRequestHandler):
    def handle(self):
        assert json.loads(self.rfile.readline()) == ["capabilities", "test"]
        state["checks"] += 1
        if state["checks"] == 2:
            if mode == "registration":
                record.write_text(json.dumps(dict(entry, revision="changed")))
            if mode == "final_socket":
                control.rename(saved)
        self.wfile.write(json.dumps(profile).encode() + b"\n")


class Responses(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        assert self.path == "/v1/responses"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        state["posts"] += 1
        if state["posts"] == {"mid_probe": 1, "optional": 3}.get(mode):
            control.rename(saved)
        if body["tool_choice"] == "none":
            text = " ".join(item["output"] for item in body["input"] if "output" in item)
            output = [dict(type="message", id="msg", role="assistant", status="completed",
                           content=[dict(type="output_text", text=text)])]
        else:
            tasks = ["alpha", "beta"] if body["parallel_tool_calls"] else ["test"]
            output = [dict(type="function_call", id="fc_" + task, call_id=task, name="readTaskStatus",
                           status="completed", arguments=json.dumps(dict(task=task))) for task in tasks]
        result = dict(object="response", status="completed", id=str(state["posts"]), model="test", output=output)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(result).encode())


exe = Path(sys.argv[1]).resolve() / "kernstride"
digest = hashlib.sha256(exe.read_bytes()).hexdigest()
identity = hashlib.sha256(json.dumps([{}, digest], separators=(",", ":")).encode()).hexdigest()
entry = dict(id="test", context=4096, revision="r1", manifest={})
profile = dict(context=4096, revision="r1", identity=identity, profile="fixture", image=False)
with tempfile.TemporaryDirectory() as tmp, http.server.HTTPServer(("127.0.0.1", 0), Responses) as httpd:
    port = httpd.server_port
    root = Path(tmp)
    control = root / f"control-{port}.sock"
    saved = root / "saved.sock"
    record = root / "model-test.json"
    config = root / "kernstride.config.toml"
    original = b"# Managed by KernStride\n# previous\n"
    config.write_bytes(original)
    env = dict(os.environ, KERNSTRIDE_HOME=tmp, CODEX_HOME=tmp, KERNSTRIDE_HOST=f"127.0.0.1:{port}",
               KERNSTRIDE_API_KEY="")
    with socketserver.UnixStreamServer(str(control), Admin) as admin:
        for server in [admin, httpd]:
            threading.Thread(target=server.serve_forever, daemon=True).start()
        for mode, posts in [("symlink", 0), ("mid_probe", 1), ("optional", 3), ("final_socket", 8),
                            ("registration", 8), ("ok", 8)]:
            if mode == "symlink":
                control.rename(saved)
                control.symlink_to(saved)
            state = dict(checks=0, posts=0)
            record.write_text(json.dumps(entry))
            result = subprocess.run([exe, "launch", "codex", "--model", "test", "--config"],
                                    capture_output=True, env=env, timeout=10)
            assert state["posts"] == posts, (mode, state, result)
            if saved.exists():
                saved.replace(control)
            if mode != "ok":
                reason = b"model changed" if mode == "registration" else b"control socket"
                assert result.returncode and reason in result.stderr, (mode, result)
                assert config.read_bytes() == original
                if mode == "symlink":
                    assert state["checks"] == 0
                assert not list(root.glob("kernstride-models-*.json"))
            else:
                assert not result.returncode and state["checks"] == 2, result
                settings = tomllib.loads(config.read_text())
                assert settings["model_context_window"] == 4096
                catalog = json.loads(Path(settings["model_catalog_json"]).read_text())
                assert catalog["models"][0]["supports_parallel_tool_calls"]
        admin.shutdown()
        httpd.shutdown()
print("Online Codex profile checks passed")
