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

    def expect_response(extra, status):
        # Withhold the body until the server either accepts the upload or rejects the headers.
        with socket.create_connection(("127.0.0.1", port), timeout=5) as conn, conn.makefile("rb") as stream:
            headers = (f"POST /v1/responses HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer registry-test\r\n"
                       f"Content-Length: 2\r\nContent-Type: application/json\r\n{extra}\r\n\r\n")
            conn.sendall(headers.encode())
            line = stream.readline()
            assert line.startswith(f"HTTP/1.1 {status} ".encode()), (extra, line)
            if status == 100:
                assert stream.readline() == b"\r\n"
                conn.sendall(b"{}")
                assert stream.readline().startswith(b"HTTP/1.1 400 ")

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
