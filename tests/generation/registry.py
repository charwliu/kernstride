"""Check named registration isolation against a real loopback server without model weights."""
import hashlib
import http.client
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import time


exe = pathlib.Path(sys.argv[1]).resolve() / "kernstride"
with tempfile.TemporaryDirectory() as directory:
    home = pathlib.Path(directory)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    host = f"127.0.0.1:{port}"
    env = dict(os.environ, KERNSTRIDE_HOME=directory, KERNSTRIDE_HOST=host, KERNSTRIDE_API_KEY="registry-test")
    sources = home / "sources.json"
    for kind in ("fifo", "oversized"):
        if kind == "fifo":
            os.mkfifo(sources)
        else:
            with sources.open("wb") as stream:
                stream.truncate(64 * 1024 * 1024 + 1)
        result = subprocess.run([exe, "pull", "test"], env=env, capture_output=True, timeout=5)
        assert result.returncode == 1 and b"invalid source manifest" in result.stderr, result
        assert not (home / "model-test.json").exists()
        sources.unlink()

    def query(*args, ok=False):
        result = subprocess.run([exe, *args], env=env, capture_output=True, timeout=5)
        if ok:
            assert result.returncode == 0 and not result.stderr, result
        else:
            assert result.returncode == 1 and not result.stdout, result
            assert result.stderr.strip() == b"invalid model registration", result
        return result.stdout

    first = home / "model-alpha.json"
    last = home / "model-zeta.json"
    entry = dict(id="alpha", bits="GGUF", context=131072, path="/fixture.gguf", descriptor={})
    first.write_text(json.dumps(entry))
    row = b"alpha\tGGUF\t131072\t/fixture.gguf"
    last.write_text(json.dumps(dict(id="zeta")))
    query("list")
    query("show", "zeta")
    for invalid in (dict(bits=None), dict(bits=True), dict(bits="4\nextra"), dict(context=0),
                    dict(context=131073), dict(context=1.5), dict(path=""), dict(path=1), dict(path="a\0b")):
        last.write_text(json.dumps(dict(entry, id="zeta", **invalid)))
        query("show", "zeta")
        query("list")
        query("ls")
    assert query("show", "alpha", ok=True).startswith(row + b"\tvisual=")
    last.write_text(json.dumps(dict(entry, id="zeta", descriptor=[], path="/space here/a\tb\nc")))
    query("show", "zeta")
    assert query("list", ok=True) == row + b'\nzeta\tGGUF\t131072\t"/space here/a\\tb\\nc"\n'
    last.unlink()
    first.unlink()

    model = "org/fixture"
    digest = hashlib.sha256(model.encode()).hexdigest()
    record = home / f"model-hf@{digest}.json"
    record.write_text(json.dumps({"id": model, "created": 1}))
    copied = home / "model-copy.json"
    copied.write_text(record.read_text())

    def request(path, status, body=None, auth=True):
        conn = http.client.HTTPConnection(host, timeout=5)
        headers = {"Authorization": "Bearer registry-test"} if auth else {}
        try:
            conn.request("POST" if body else "GET", "/v1/" + path, json.dumps(body) if body else None, headers)
            response = conn.getresponse()
            result = json.loads(response.read())
            assert response.status == status, (path, response.status, result)
            return result
        finally:
            conn.close()

    def expect_response(extra, status, param=None, path="responses"):
        # Withhold the body until the server either accepts the upload or rejects the headers.
        with socket.create_connection(("127.0.0.1", port), timeout=5) as conn, conn.makefile("rb") as stream:
            headers = (f"POST /v1/{path} HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer registry-test\r\n"
                       f"Content-Length: 2\r\nContent-Type: application/json\r\n{extra}\r\n\r\n")
            conn.sendall(headers.encode())
            line = stream.readline()
            assert line.startswith(f"HTTP/1.1 {status} ".encode()), (extra, line)
            if status == 100:
                assert stream.readline() == b"\r\n"
                conn.sendall(b"{}")
                assert stream.readline().startswith(b"HTTP/1.1 400 ")
            elif param:
                response_headers = http.client.parse_headers(stream)
                assert response_headers["X-Request-ID"].startswith("req_")
                error = json.loads(stream.read(int(response_headers["Content-Length"])))["error"]
                assert error["param"] == param, error

    with subprocess.Popen([exe, "serve", "--cache-ram-mib", "0"], env=env) as server:
        try:
            for _ in range(200):
                if (home / f"control-{port}.sock").is_socket():
                    break
                assert server.poll() is None, "startup failed"
                time.sleep(0.05)
            else:
                raise AssertionError("startup timeout")
            expect_response("Expect: 100-Continue", 100)
            expect_response("Expect: unsupported", 417)
            expect_response("Expect: 100-continue\r\nexpect: 100-continue", 417)
            expect_response("Expect: 100-continue\r\ncontent-type: multipart/form-data", 400)
            expect_response("Expect: 100-continue\r\nHost: localhost", 403)
            expect_response("Expect: 100-continue\r\nAuthorization: Bearer other", 401)
            expect_response("Expect: 100-continue\r\nX-KernStride-Session: " + "s" * 129, 400, "X-KernStride-Session")
            expect_response("Expect: 100-continue\r\nX-KernStride-Session: " + "s" * 128, 100)
            for key, maximum in [("X-KernStride-Queue-Ms", 120000), ("X-KernStride-Service-Ms", 3600000)]:
                for value in ["", "0", "1ms", "+1", str(maximum + 1)]:
                    expect_response(f"Expect: 100-continue\r\n{key}: {value}", 400, key)
                expect_response(f"Expect: 100-continue\r\n{key}: {maximum}", 100)
            for key in ["X-KernStride-Queue-Ms", "X-KernStride-Service-Ms", "X-KernStride-Session"]:
                expect_response(f"Expect: 100-continue\r\n{key}: 1\r\n{key.lower()}: 2", 400, key)
            for path in ["images/edits", "audio/speech", "unknown"]:
                expect_response("Expect: 100-continue\r\nX-KernStride-Queue-Ms: 0", 404, "endpoint", path)
            expect_response("Expect: 100-continue\r\nX-KernStride-Service-Ms: 0", 400,
                            "X-KernStride-Service-Ms", "chat/completions")
            for bad in ["%FF", "%C0%80", "%ED%A0%80", "%E4%B8"]:
                assert request("models/" + bad, 400)["error"]["param"] == "model id encoding"
            assert request("models/%E4%B8%AD", 404)["error"]["code"] == "model_not_found"
            assert request("models/copy", 401, auth=False)["error"]["code"] == "invalid_api_key"
            assert request("models", 503)["error"]["code"] == "invalid_registration"
            assert request("models/copy", 503)["error"]["code"] == "invalid_registration"
            assert request("models/not-here", 404)["error"]["code"] == "model_not_found"
            assert request("responses", 503, {"model": "copy", "input": "hi"})["error"]["code"] == "invalid_registration"
            item = request("models/org%2Ffixture", 200)
            assert item["id"] == model and request("models/" + model, 200) == item
            copied.unlink()
            os.mkfifo(copied)
            assert request("models/copy", 503)["error"]["code"] == "invalid_registration"
            copied.unlink()
            with copied.open("wb") as oversized:
                oversized.truncate(64 * 1024 * 1024 + 1)
            assert request("models/copy", 503)["error"]["code"] == "invalid_registration"
            copied.unlink()
            assert request("models", 200)["data"] == [item]
            record.write_text('{"id":"org/fixture","created":false}')
            assert request("models/" + model, 503)["error"]["code"] == "invalid_registration"
        finally:
            server.terminate()
            server.wait(timeout=10)
print("Model registration checks passed")
