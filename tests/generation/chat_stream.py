"""Exercise the CLI's stream reader and interrupt handling without a model."""
import base64
import hashlib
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
import tty

started = threading.Event()
requests = []


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        mode = self.server.lookup
        self.server.lookups.append(self.path)
        self.server.authorized = "Authorization" in self.headers
        if mode in ("withdraw", "withdraw_hub"):
            self.server.control.rename(self.server.saved)
        elif mode == "restart":
            self.server.control.rename(self.server.saved)
            self.server.replacement.rename(self.server.control)
        result = {"object": "model", "id": self.path.removeprefix("/v1/models/"), "created": 0,
                  "owned_by": "kernstride"}
        status = 200
        if mode == "unrelated_404":
            status, result = 404, {"error": {"code": "invalid_request"}}
        elif mode in ("unknown", "withdraw_hub"):
            status, result = 404, {"error": {"code": "model_not_found"}}
        elif mode == "other_id":
            result["id"] = "other"
        elif mode == "list":
            result = {"object": "list", "data": [result]}
        elif mode == "media":
            result["endpoints"] = ["/v1/images/edits"]
        elif mode == "error":
            result["error"] = {"code": "failed"}
        payload = json.dumps(result).encode()
        if mode == "duplicate":
            payload = b'{"id":"other",' + payload[1:]
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.last_path = self.path
        requests.append(body)
        if self.server.lookup == "stop_after_turn" and len(requests) == 1:
            self.server.control.rename(self.server.saved)
        text = body["messages"][-1]["content"] if "messages" in body else "media"
        if text in ("partial_http_error", "oversize_http_error"):
            payload = b'{"error":{"code":"ambiguous"}}'
            if text == "oversize_http_error":
                payload = payload.ljust(65537)
            self.send_response(400)
            self.send_header("Content-Length", str(len(payload) + int(text == "partial_http_error")))
            self.end_headers()
            self.wfile.write(payload)
            return
        if text == "duplicate_http_error":
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error":{"code":"first","code":"ambiguous"}}')
            return
        if text == "budget":
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"code": "context_length_exceeded",
                "param": "messages", "message": "context exceeded"}}).encode())
            return
        self.send_response(200)
        mode = self.server.media if self.path.endswith("/responses") else text
        if mode != "missing_mime":
            mime = {"wrong_mime": "application/json", "prefix_mime": "text/event-stream-extra",
                    "crlf": "Text/Event-Stream; charset=UTF-8"}.get(mode, "text/event-stream")
            self.send_header("Content-Type", mime)
        self.end_headers()
        error = {"message": "service timeout", "code": "service_timeout"}

        def event(data, complete=True):
            payload = json.dumps(data).encode()
            # Preserve decimal tails that Python float would round away.
            payload = payload.replace(b'"rounded-score"', b'-0.50000000000000001').replace(b'"tiny-score"', b'1e-400')
            payload = payload.replace(b'"equal-score"', b'-50e-2')
            self.wfile.write(b"data: " + payload + (b"\n\n" if complete else b"\n"))

        if self.path.endswith("/responses"):
            mode = self.server.media
            seq = 0

            def send(kind, **data):
                nonlocal seq
                if mode != "missing_event":
                    name = "other" if mode == "wrong_event" else kind
                    if mode == "event_space" and kind == "completed":
                        name += " "
                    separator = {"tight": "", "extra_space": "  ", "tab": "\t"}.get(mode, " ")
                    self.wfile.write(f"event:{separator}response.{name}\n".encode())
                if mode == "frame_details" and kind == "completed":
                    data["incomplete_details"] = dict(reason="max_output_tokens")
                if mode == "ok" and kind in ("output_item.added", "output_item.done"):
                    data["item_id"] = data["item"]["id"]
                if mode == "conflicting_id" and kind == "output_item.done":
                    data["item_id"] = "foreign"
                if "response" in data:
                    data["response"].update(model=body["model"], object="response")
                    if mode == "blank_response_id":
                        data["response"]["id"] = "   "
                    if mode == "mixed_start" and kind == "created":
                        data["response"]["choices"] = []
                    if mode == "nested_terminal" and kind == "completed":
                        data["response"]["sequence_number"] = seq
                    if kind == "completed" and mode == "wrong_model":
                        data["response"]["model"] = "foreign"
                    if mode == "wrong_object":
                        data["response"]["object"] = "chat.completion"
                complete = (mode, kind) not in (("joined", "output_text.delta"), ("partial", "completed"))
                event(dict(type="response." + kind, sequence_number=seq, **data), complete)
                seq += 1

            def timeout_before(kind):
                if mode != "timeout_before_" + kind:
                    return False
                output = []
                if kind in ("part_done", "item_done", "terminal", "changed_terminal"):
                    item.update(status="incomplete", content=[part])
                    if kind == "changed_terminal":
                        part["annotations"] = []
                    output.append(item)
                send("failed", response=dict(id="resp_a", status="failed", error=error, output=output))
                return True

            for status in ("created", "in_progress"):
                if timeout_before(status):
                    return
                start = dict(id="resp_a", status="in_progress", output=[])
                if mode == "failed_start":
                    start.update(status="failed", error=error)
                if mode == "early_output":
                    start["output"] = [{}]
                send(status, response=start)
            if mode == "chat_error":
                event({"error": error})
                return
            if mode == "failed":
                send("failed", response=dict(id="resp_a", status="failed", error=error, output=[]))
                return
            item = dict(id="msg", type="message", role="assistant", status="in_progress", content=[])
            if mode == "control_item_id":
                item["id"] = "msg\x7f"
            if mode == "item_error":
                item["error"] = error
            if mode == "bad_item":
                item["status"] = "completed"
            if mode == "start_phase":
                item["phase"] = "analysis"
            send("output_item.added", output_index=0, item=item)
            part = dict(type="output_text", text="")
            if mode == "part_details":
                part["incomplete_details"] = dict(reason="max_output_tokens")
            identity = dict(output_index=0, content_index=0, item_id=item["id"])
            if mode == "bad_start_annotation":
                part["annotations"] = [{"type": "unknown"}]
            if timeout_before("content"):
                return
            send("content_part.added", part=part, **identity)
            if mode in identity:
                identity[mode] = "foreign" if mode == "item_id" else 1
                send("output_text.delta", delta="foreign", **identity)
                return
            part["text"] = "visible"
            if mode == "mixed":
                identity["choices"] = []
            if mode == "null_error":
                identity["error"] = None
            if mode == "embedded":
                identity["response"] = dict(id="resp_a")
            if timeout_before("delta"):
                return
            if mode != "no_delta":
                send("output_text.delta", delta="visible", **identity)
            else:
                part["text"] = ""
            if mode == "failed_phase":
                item["phase"] = 42
            if mode == "failed_score":
                part["logprobs"] = [dict(token="visible", logprob=1)]
            if mode in ("failed_phase", "failed_score", "failed_item_details", "failed_part_error", "failed_partial", "failed_text", "failed_id", "failed_status", "failed_type"):
                item.update(status="incomplete", content=[part])
                if mode == "failed_item_details":
                    item["incomplete_details"] = dict(reason="max_output_tokens")
                if mode == "failed_part_error":
                    part["error"] = error
                if mode == "failed_type":
                    part["text"] = 42
                if mode == "failed_text":
                    part["text"] = "foreign"
                if mode == "failed_id":
                    item["id"] = "foreign"
                if mode == "failed_status":
                    item["status"] = "completed"
                send("failed", response=dict(id="resp_a", status="failed", error=error, output=[item]))
                return
            send("output_text.done", text=part["text"], **identity)
            if mode == "part_done_error":
                part["error"] = error
            if mode in ("rounded_item", "rounded_terminal", "equivalent", "invalid_score", "tiny_top", "bad_bytes"):
                part["logprobs"] = [dict(token="visible", logprob=1 if mode == "invalid_score" else -0.5)]
                if mode == "tiny_top":
                    part["logprobs"][0]["top_logprobs"] = [dict(token="x", logprob="tiny-score")]
                if mode == "bad_bytes":
                    part["logprobs"][0]["bytes"] = [256]
            if mode in ("byte_item", "byte_terminal"):
                part["logprobs"] = [dict(token="x", logprob=-1, bytes=[120])]
            if mode == "invalid_annotation":
                part["annotations"] = [dict(type="unknown")]
            if timeout_before("part_done"):
                return
            send("content_part.done", part=part, **identity)
            if mode == "byte_item":
                part["logprobs"][0]["bytes"] = [120.0]
            if mode == "rounded_item":
                part["logprobs"][0]["logprob"] = "rounded-score"
            if mode == "equivalent":
                part["logprobs"][0] = dict(logprob="equal-score", token="visible")
            if mode == "changed_part":
                part["annotations"] = [{"type": "foreign"}]
            status = "incomplete" if mode == "length" else "completed"
            item.update(content=[part], status=status)
            if mode == "item_done_details":
                item["incomplete_details"] = dict(reason="max_output_tokens")
            if mode in ("bad_phase", "number_phase", "final_phase", "comment_phase"):
                item["phase"] = {"bad_phase": "analysis", "number_phase": 42, "final_phase": "final_answer",
                                 "comment_phase": "commentary"}[mode]
            if mode == "unknown_message":
                item["debug"] = None
            if timeout_before("item_done"):
                return
            send("output_item.done", output_index=0, item=item)
            if timeout_before("terminal") or timeout_before("changed_terminal"):
                return
            if mode == "missing":
                return
            if mode == "byte_terminal":
                part["logprobs"][0]["bytes"] = [120.0]
            if mode == "rounded_terminal":
                part["logprobs"][0]["logprob"] = "rounded-score"
            terminal = dict(id="resp_a", status=status, output=[] if mode == "wrong_output" else [item])
            if mode in ("length", "bad_details"):
                terminal["incomplete_details"] = dict(reason="max_output_tokens")
            send(status, response=terminal)
            if mode == "late":
                send("output_text.delta", delta="late", **identity)
            return
        done = b"data: [DONE]\n\n"
        if text in ("tight_done", "space_done", "tab_done", "double_done"):
            done = {"tight_done": b"data:[DONE]\r\n\r\n", "space_done": b"data: [DONE] \n\n",
                    "tab_done": b"data:\t[DONE]\n\n", "double_done": b"data:  [DONE]\n\n"}[text]
            text = "next"
        if text == "mixed_error":
            event({"sequence_number": 0, "response": {}, "error": error})
            return
        if text in ("oversize", "crlf"):
            # An SSE comment of exactly 64 MiB, excluding its line ending.
            block = b"x" * (1024 * 1024)
            self.wfile.write(b":" + block[1:])
            for _ in range(63):
                self.wfile.write(block)
            if text == "oversize":
                self.wfile.write(b"x")
                return
            self.wfile.write(b"\r")
            self.wfile.write(b"\n")
        if text == "bare":
            self.wfile.write(done)
            return
        if text == "wrong":
            event({"type": "response.completed"})
            return
        def chunk(delta, reason=None, name="a", index=0):
            obj = "response" if text == "wrong_object" else "chat.completion.chunk"
            model = "foreign" if text == "wrong_model" and "content" in delta else body["model"]
            if text in ("blank_chat_id", "control_chat_id"):
                name = "   " if text == "blank_chat_id" else "a\nb"
            frame = dict(id=name, object=obj, model=model,
                         choices=[dict(index=index, delta=delta, finish_reason=reason)])
            if "content" in delta:
                if text == "mixed":
                    frame["response"] = {}
                if text == "duplicate_key":
                    payload = json.dumps(frame).replace('"content":', '"content": "first", "content":')
                    self.wfile.write(b"data: " + payload.encode() + b"\n\n")
                    return
                if text == "bare_cr":
                    self.wfile.write(b"data: " + json.dumps(frame).encode() + b"\r\r\n\n")
                    return
                if text in ("spaces", "indent", "crlf"):
                    prefix = b" data: " if text == "indent" else b"data: "
                    ending = b"\n \n" if text == "spaces" else b"\r\n\r\n"
                    self.wfile.write(prefix + json.dumps(frame).encode() + ending)
                    return
            event(frame)

        chunk(dict(role="assistant"))
        if text == "empty_reply":
            chunk({}, "stop")
            self.wfile.write(done)
            return
        if text in ("tool_calls", "function_call"):
            chunk({text: [{"index": 0}] if text == "tool_calls" else {"name": "read"}, "content": "foreign"})
            chunk({}, "stop")
            self.wfile.write(done)
            return
        foreign = text in ("wrong_mime", "missing_mime", "prefix_mime", "bare_cr", "changed_id", "changed_choice", "mixed", "duplicate_key", "spaces", "indent")
        chunk(dict(content="foreign" if foreign else "visible"),
              name="b" if text == "changed_id" else "a", index=int(text == "changed_choice"))
        if text in ("usage", "duplicate_usage", "wrong_object", "wrong_model", "partial"):
            chunk({}, "stop")
            for _ in range({"usage": 1, "duplicate_usage": 2}.get(text, 0)):
                event(dict(id="a", object="chat.completion.chunk", model=body["model"], choices=[], usage={}))
            self.wfile.write(done[:-1] if text == "partial" else done)
            return
        if text == "unfinished":
            self.wfile.write(done)
            return
        if text in ("cancel", "hold_open"):
            if text == "cancel":
                started.set()
            try:
                self.rfile.read(1)
            except ConnectionResetError:
                pass
        elif foreign or text in ("blank_chat_id", "control_chat_id", "next", "crlf", "late", "missing", "duplicate"):
            chunk({}, "stop")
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
    server.control = pathlib.Path(root) / f"control-{port}.sock"
    server.saved = pathlib.Path(root) / "saved.sock"
    server.replacement = pathlib.Path(root) / "next.sock"
    control.bind(str(server.control))
    os.environ.update(KERNSTRIDE_HOME=root, KERNSTRIDE_HOST=f"127.0.0.1:{port}")
    os.environ.pop("KERNSTRIDE_API_KEY", None)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cli = [str(pathlib.Path(sys.argv[1]).resolve() / "kernstride"), "run", "test"]
    server.lookups = []
    # Only the original control socket identifies this run across HTTP requests.
    keyed = dict(os.environ, KERNSTRIDE_API_KEY="fixture")
    with socket.socket(socket.AF_UNIX) as replacement:
        replacement.bind(str(server.replacement))
        for server.lookup in ("withdraw", "restart", "symlink", "absent"):
            anonymous = server.lookup in ("symlink", "absent")
            if anonymous:
                server.control.rename(server.saved)
                if server.lookup == "symlink":
                    server.control.symlink_to(server.saved)
            result = subprocess.run(cli + ["next"], env=keyed, stdin=subprocess.DEVNULL,
                                    capture_output=True, timeout=10)
            assert result.returncode and not result.stdout and not requests, (server.lookup, result)
            assert b"control socket" in result.stderr, result
            assert server.authorized == (not anonymous)
            assert server.lookups == ["/v1/models" if anonymous else "/v1/models/test"]
            server.lookups.clear()
            server.saved.replace(server.control)
    for server.lookup in ("unknown", "other_id", "list", "media", "error", "duplicate"):
        result = subprocess.run(cli + ["next"], stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
        assert result.returncode and not result.stdout and not requests, (server.lookup, result, requests)
        assert server.lookups == ["/v1/models/test"], server.lookups
        server.lookups.clear()
    # A Hub registration can race with the first GET. Only an explicit model miss
    # permits a recheck, and a second miss must not send the prompt.
    repo = "org/fixture"
    digest = hashlib.sha256(repo.encode()).hexdigest()
    record = pathlib.Path(root) / f"model-hf@{digest}.json"
    record.write_text(json.dumps({"id": repo, "created": 0}))
    for server.lookup, count in [("unknown", 2), ("unrelated_404", 1)]:
        result = subprocess.run(cli[:-1] + [repo, "next"], stdin=subprocess.DEVNULL,
                                capture_output=True, timeout=10)
        assert result.returncode and b"HTTP 404" in result.stderr and not requests, result
        assert server.lookups == ["/v1/models/" + repo] * count, server.lookups
        server.lookups.clear()
    server.lookup = "withdraw_hub"
    result = subprocess.run(cli[:-1] + [repo, "next"], stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
    assert result.returncode and b"control socket" in result.stderr and not requests, result
    assert server.lookups == ["/v1/models/" + repo]
    server.saved.replace(server.control)
    server.lookups.clear()
    record.unlink()
    server.lookup = "ok"
    fixture = pathlib.Path(root) / "transport.png"
    fixture.write_bytes(b"\x89PNG\r\n\x1a\nfixture")
    clip = pathlib.Path(root) / "clip.MP4"
    clip.write_bytes(b"\x00\x00\x00\x10ftypisom\x00\x00\x00\x00")
    wrong = pathlib.Path(root) / "wrong.png"
    wrong.write_bytes(b"opaque")
    large = pathlib.Path(root) / "large.png"
    with large.open("wb") as out:
        out.write(fixture.read_bytes())
        out.truncate(24 * 1024 * 1024)
    server.media = "ok"
    for args, stdin in [(["--image", str(fixture), "--text", b"\xff"], b""),
                        (["--text", b"\xc3", "--text", b"\xa9"], b""),
                        (["prefix"], b"\xff")]:
        result = subprocess.run(cli + args, input=stdin, capture_output=True, timeout=10)
        assert result.returncode == 2 and b"UTF-8" in result.stderr and not result.stdout, result
        assert not server.lookups and not requests
    for args, reason in [
        (["--image", str(wrong)], b"--image signature"),
        (["--video", str(fixture)], b"--video format"),
        (["--image", str(clip)], b"--image format"),
        (["--image", str(fixture)] * 17, b"too many media items"),
        (["--image", str(large)], b"request body too large"),
    ]:
        result = subprocess.run(cli + args, stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
        assert result.returncode and reason in result.stderr and not result.stdout and not requests, (args, result)
        assert not server.lookups, (args, server.lookups)
    # Exercise cumulative Base64 size and the final JSON overhead separately.
    for size, count in [(12 * 1024 * 1024, 2), (24 * 1024 * 1024 - 3, 1)]:
        with large.open("r+b") as out:
            out.truncate(size)
        result = subprocess.run(cli + ["--image", str(large)] * count, stdin=subprocess.DEVNULL,
                                capture_output=True, timeout=10)
        assert result.returncode and b"request body too large" in result.stderr and not requests, result
        assert not server.lookups, server.lookups
    result = subprocess.run(cli + ["--text", "a"] + ["--image", str(fixture)] * 16,
                            stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
    assert not result.returncode and server.last_path == "/v1/responses", result
    assert len(requests.pop()["input"][0]["content"]) == 17
    result = subprocess.run(cli + ["--text", "a", "--image", str(fixture), "--text", "b", "--video", str(clip)],
                            stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
    assert not result.returncode and result.stdout == b"visible\n", result
    assert server.last_path == "/kernstride/v1/responses"
    parts = requests.pop()["input"][0]["content"]
    assert [p["type"] for p in parts] == ["input_text", "input_image", "input_text", "input_video"]
    assert parts[1]["image_url"] == "data:image/png;base64," + base64.b64encode(fixture.read_bytes()).decode()
    assert parts[3]["video_data"] == "data:video/mp4;base64," + base64.b64encode(clip.read_bytes()).decode()
    # Close the reader before spawning the CLI so even the first write must fail.
    # hold_open sends one delta and waits for the CLI to disconnect without a terminal event.
    for args in (["next"], ["hold_open"], ["empty_reply"], ["--image", str(fixture)]):
        reader, writer = os.pipe()
        os.close(reader)
        with os.fdopen(writer, "wb") as sink:
            result = subprocess.run(cli + args, stdin=subprocess.DEVNULL, stdout=sink,
                                    stderr=subprocess.PIPE, timeout=10)
        assert result.returncode == 1 and b"Chat output failed" in result.stderr, result
        assert len(requests) == 1, requests
        requests.clear()
    server.media = "failed"
    for args in (["hi"], ["--image", str(fixture)]):
        result = subprocess.run(cli + args, stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
        assert result.returncode and b"service_timeout" in result.stderr and b"HTTP 200" not in result.stderr, result
        assert result.stdout == (b"visible" if args == ["hi"] else b"")
    result = subprocess.run(cli + ["crlf"], stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
    assert not result.returncode and result.stdout == b"visible\n", result
    for text in ("tight_done", "space_done", "tab_done", "double_done"):
        result = subprocess.run(cli + [text], stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
        assert (result.returncode == 0) == (text == "tight_done"), (text, result)
        assert result.stdout == (b"visible\n" if text == "tight_done" else b"visible"), result
    for text in ("blank_chat_id", "control_chat_id", "partial_http_error", "oversize_http_error",
                 "wrong_mime", "missing_mime", "prefix_mime", "bare_cr", "mixed_error", "duplicate_http_error",
                 "oversize", "spaces", "indent", "mixed", "duplicate_key", "usage", "duplicate_usage", "wrong_model", "wrong_object", "partial",
                 "tool_calls", "function_call", "changed_id", "changed_choice", "bare", "wrong", "unfinished", "missing", "late", "duplicate", "budget"):
        result = subprocess.run(cli + [text], stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
        assert result.returncode and b"foreign" not in result.stdout and b"late" not in result.stdout, (text, result)
        if text in ("blank_chat_id", "control_chat_id"):
            assert not result.stdout and b"invalid chat response ID" in result.stderr, result
        if text in ("wrong_mime", "missing_mime", "prefix_mime"):
            assert not result.stdout and b"expected text/event-stream" in result.stderr, result
        if text == "mixed_error":
            assert b"unexpected stream error envelope" in result.stderr, result
        if text.endswith("_http_error"):
            assert b"HTTP 400" in result.stderr and b"ambiguous" not in result.stderr, result
        if text == "oversize":
            assert not result.stdout and b"stream line too long" in result.stderr, result
        if text == "budget":
            assert not result.stdout and all(key in result.stderr for key in
                [b"HTTP 400", b"context_length_exceeded", b"messages", b"context exceeded"]), result
    for stage in ("created", "in_progress", "content", "delta", "part_done", "item_done", "terminal", "changed_terminal"):
        server.media = "timeout_before_" + stage
        result = subprocess.run(cli + ["--image", str(fixture)], stdin=subprocess.DEVNULL,
                                capture_output=True, timeout=10)
        visible = stage in ("part_done", "item_done", "terminal", "changed_terminal")
        assert result.returncode and b"service_timeout" in result.stderr, (stage, result)
        assert result.stdout == (b"visible" if visible else b""), (stage, result)
        assert (b"inconsistent failed output" in result.stderr) == (stage == "changed_terminal"), (stage, result)
    for server.media in ("start_phase", "failed_phase", "bad_phase", "number_phase", "unknown_message",
                         "final_phase", "comment_phase", "rounded_item", "rounded_terminal", "equivalent", "invalid_annotation", "bad_start_annotation",
                         "invalid_score", "tiny_top", "bad_bytes", "failed_score", "event_space", "extra_space", "tab",
                         "byte_item", "byte_terminal", "tight", "blank_response_id", "control_item_id", "mixed_start", "nested_terminal",
                         "frame_details", "conflicting_id", "failed_item_details", "failed_part_error",
                         "item_error", "part_details", "part_done_error", "item_done_details",
                         "wrong_mime", "missing_mime", "null_error", "chat_error", "failed_type", "failed_partial", "failed_text", "failed_id", "failed_status",
                         "mixed", "embedded", "no_delta", "changed_part", "joined", "partial", "wrong_model", "wrong_object",
                         "missing_event", "wrong_event", "failed_start", "early_output", "bad_item", "bad_details",
                         "missing", "late", "item_id", "content_index", "output_index", "wrong_output", "length", "ok"):
        result = subprocess.run(cli + ["--image", str(fixture)], stdin=subprocess.DEVNULL,
                                capture_output=True, timeout=10)
        success = server.media in ("ok", "length", "tight", "equivalent", "final_phase", "comment_phase")
        assert (result.returncode == 0) == success, (server.media, result)
        if server.media in ("start_phase", "bad_phase", "number_phase"):
            assert b"item.phase" in result.stderr, result
        if server.media == "unknown_message":
            assert b"item.debug" in result.stderr, result
        assert b"late" not in result.stdout and b"foreign" not in result.stdout, result
        if server.media.startswith("failed_") and server.media != "failed_start":
            assert result.stdout == b"visible", result
            assert b"service_timeout" in result.stderr, result
            assert (b"inconsistent failed output" in result.stderr) == (server.media != "failed_partial"), result
        if server.media == "chat_error":
            assert b"unexpected stream error envelope" in result.stderr, result
        if server.media in ("frame_details", "conflicting_id", "nested_terminal", "part_done_error", "item_done_details"):
            assert result.stdout == b"visible", result
        if server.media in ("start_phase", "blank_response_id", "control_item_id", "mixed_start", "item_error", "part_details",
                            "wrong_mime", "missing_mime", "null_error", "joined", "mixed", "embedded"):
            assert not result.stdout, result
        if not result.returncode:
            assert result.stdout == b"visible\n", result
    requests.clear()
    master, slave = pty.openpty()
    with subprocess.Popen(cli, stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            os.write(master, b"\xff\ncancel\n")
            assert started.wait(5)
            proc.send_signal(signal.SIGINT)
            os.write(master, b"next\n/exit\n")
            out, err = proc.communicate(timeout=8)
            assert b"UTF-8" in err, err
            assert proc.returncode == 0 and b"Cancelled" in err and out.endswith(b"visible\n"), (out, err)
            assert len(requests) == 2 and requests[-1]["messages"] == [{"role":"user","content":"next"}]
        finally:
            if proc.poll() is None:
                proc.kill()
            os.close(master)
            os.close(slave)
    requests.clear()
    # The prompt fits 16 MiB, but each control byte takes six bytes in JSON.
    master, slave = pty.openpty()
    tty.setraw(slave)
    try:
        with subprocess.Popen(cli, stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            def feed():
                data = memoryview(b"next\n" + b"\x01" * 5_600_000 + b"\nnext\n/exit\n")
                while data:
                    data = data[os.write(master, data):]

            writer = threading.Thread(target=feed, daemon=True)
            writer.start()
            try:
                out, err = proc.communicate(timeout=20)
            finally:
                if proc.poll() is None:
                    proc.kill()
            writer.join(timeout=2)
            assert not writer.is_alive() and not proc.returncode and out == b"visible\nvisible\n", (out, err)
            assert err.count(b"request body too large") == 1 and len(requests) == 2, err
            assert requests[-1]["messages"] == [{"role": "user", "content": "next"},
                                               {"role": "assistant", "content": "visible"},
                                               {"role": "user", "content": "next"}]
    finally:
        os.close(master)
        os.close(slave)
    requests.clear()
    server.lookup = "stop_after_turn"
    master, slave = pty.openpty()
    try:
        with subprocess.Popen(cli, stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            os.write(master, b"next\nnext\n/exit\n")
            out, err = proc.communicate(timeout=10)
            assert proc.returncode and b"control socket" in err and len(requests) == 1, (out, err, requests)
    finally:
        os.close(master)
        os.close(slave)
    server.shutdown()
print("Chat and Responses stream errors and interactive cancellation passed")
