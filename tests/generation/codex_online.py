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
        reply = profile
        if mode == "changed_profile" and state["checks"] == 2:
            reply = capabilities(kv_format="int8")
        self.wfile.write(json.dumps(reply).encode() + b"\n")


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
            if mode == "bad_call" or (mode == "bad_parallel" and body["parallel_tool_calls"]):
                output[-1]["debug"] = None
            if mode == "bad_preamble":
                output.insert(0, dict(type="message", id="msg", role="assistant", status="completed",
                                      content=[dict(type="output_text", text="ok", annotations=[{}])]))
        if mode == "tiny_score" and body["tool_choice"] == "none":
            output[0]["content"][0]["logprobs"] = [dict(token="x", logprob="tiny")]
        result = dict(object="response", status="completed", id=str(state["posts"]), model="test", output=output)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(result).encode().replace(b'"tiny"', b'1e-400'))


exe = Path(sys.argv[1]).resolve() / "kernstride"
digest = hashlib.sha256(exe.read_bytes()).hexdigest()
revision = "rev_" + "a" * 32
files = [[name, 2, "b" * 64] for name in ("config.json", "model-01.safetensors", "model.safetensors.index.json",
                                         "tiktoken.model", "tokenizer_config.json")]
manifest = dict(files=files, draft=[], draft_root="")
descriptor = dict(architecture="qwen4exp", format="sharded-safetensors", context=1048576, layers=40, hidden=2048,
                  vocabulary=248320, bits=4, group_size=64, metal_graph=True, mtp=True, dflash2_backend=True)
entry = dict(id="test", context=4096, created=1, revision=revision, manifest=manifest,
             descriptor=descriptor, bits=4, path="/fixture/model")
identity = hashlib.sha256(json.dumps([manifest, digest], separators=(",", ":")).encode()).hexdigest()


def capabilities(**changes):
    fields = dict(identity=identity, mode="native", kv_format="bf16", verify_rows=0, visual_verify_rows=0,
                  image=False, video=False, max_visual_tokens=4096, max_media_bytes=536870912,
                  context=4096, revision=revision)
    fields.update(changes)
    fields["profile"] = hashlib.sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()
    return fields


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
        mode = "invalid_profile"
        record.write_text(json.dumps(entry))
        for profile in [dict(capabilities(), profile="0" * 64), capabilities(mode="other"),
                        capabilities(kv_format="fp32"), capabilities(mode="mtp", verify_rows=2),
                        capabilities(mode="dflash2", verify_rows=3), capabilities(video=True),
                        capabilities(visual_verify_rows=2), capabilities(max_media_bytes=0),
                        capabilities(max_visual_tokens=1), capabilities(image=1), None]:
            state = dict(checks=0, posts=0)
            result = subprocess.run([exe, "launch", "codex", "--model", "test", "--config"],
                                    capture_output=True, env=env, timeout=10)
            assert result.returncode and b"invalid server capabilities" in result.stderr, (profile, result)
            assert state == dict(checks=1, posts=0) and config.read_bytes() == original
            assert not list(root.glob("kernstride-models-*.json"))
        # Even a matching capability report must not trigger probes with a damaged local registration.
        for patch in (dict(bits=False), dict(descriptor=[]), dict(path=False), dict(created=False),
                      dict(revision=" "), *(dict(manifest=value) for value in (None, [], "files", 1, False, {}))):
            damaged = dict(entry, **patch)
            record.write_text(json.dumps(damaged))
            raw = json.dumps([damaged["manifest"], digest], separators=(",", ":")).encode()
            profile = capabilities(identity=hashlib.sha256(raw).hexdigest(), revision=damaged["revision"])
            state = dict(checks=0, posts=0)
            result = subprocess.run([exe, "launch", "codex", "--model", "test", "--config"],
                                    capture_output=True, env=env, timeout=10)
            assert result.returncode and b"invalid model registration" in result.stderr, (patch, result)
            assert state == dict(checks=0, posts=0) and config.read_bytes() == original
            assert not list(root.glob("kernstride-models-*.json"))
        profile = capabilities()
        for mode, posts in [("bad_call", 1), ("bad_preamble", 1), ("tiny_score", 2), ("changed_profile", 8), ("symlink", 0),
                            ("mid_probe", 1), ("optional", 3), ("final_socket", 8),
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
                reason = {"registration": b"model changed", "changed_profile": b"server capabilities changed"}.get(
                    mode, b"control socket")
                if mode in ("bad_call", "bad_preamble", "tiny_score"):
                    reason = b"probe.output[0].content[0].logprobs[0].logprob" if mode == "tiny_score" else b"tool call"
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
        catalogs = {settings["model_catalog_json"]}
        for profile in [capabilities(mode="mtp", verify_rows=3),
                        capabilities(mode="dflash2", verify_rows=8, kv_format="int8")]:
            state = dict(checks=0, posts=0)
            subprocess.run([exe, "launch", "codex", "--model", "test", "--config"],
                           check=True, env=env, timeout=10)
            assert state == dict(checks=2, posts=8)
            catalogs.add(tomllib.loads(config.read_text())["model_catalog_json"])
        assert len(catalogs) == 3
        mode = "bad_parallel"
        profile = capabilities()
        state = dict(checks=0, posts=0)
        subprocess.run([exe, "launch", "codex", "--model", "test", "--config"],
                       check=True, env=env, timeout=10)
        assert state == dict(checks=2, posts=7)
        settings = tomllib.loads(config.read_text())
        catalog = json.loads(Path(settings["model_catalog_json"]).read_text())
        assert not catalog["models"][0]["supports_parallel_tool_calls"]
        mode = "ok"
        for cap, limit, compact in [(1, 1, 1), (2, 1, 1), (3, 1, 2), (8, 2, 6), (131072, 10000, 104857)]:
            record.write_text(json.dumps(dict(entry, context=cap)))
            profile = capabilities(context=cap)
            state = dict(checks=0, posts=0)
            subprocess.run([exe, "launch", "codex", "--model", "test", "--config"],
                           check=True, env=env, timeout=10)
            settings = tomllib.loads(config.read_text())
            assert settings["model_context_window"] == cap
            assert settings["model_auto_compact_token_limit"] == compact
            model = json.loads(Path(settings["model_catalog_json"]).read_text())["models"][0]
            assert model["context_window"] == cap and model["truncation_policy"]["limit"] == limit
        admin.shutdown()
        httpd.shutdown()
print("Online Codex profile checks passed")
