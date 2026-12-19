"""Check named registration isolation against a real loopback server without model weights."""
import hashlib
import http.client
import json
import os
import pathlib
import socket
import socketserver
import subprocess
import sys
import tempfile
import time
import threading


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
    descriptor = dict(architecture="qwen4exp", format="sharded-safetensors", context=1048576, layers=40,
                      hidden=2048, vocabulary=248320, bits=4, group_size=64, metal_graph=True, mtp=True,
                      dflash2_backend=True)

    def inventory(*names):
        return [[name, 2, "a" * 64] for name in sorted(names)]

    weights = ("config.json", "model.safetensors.index.json", "model-01.safetensors")
    required = (*weights, "tiktoken.model", "tokenizer_config.json")
    manifest = dict(files=inventory(*required), draft=[], draft_root="")
    registration = dict(id=model, created=1, revision="rev_" + "0123456789abcdef" * 2, context=4096,
                        path=str(home.resolve() / "model"), bits=4, descriptor=descriptor, manifest=manifest)
    bad_revisions = ("", " ", "rev_\n", "rev_" + "0" * 31, "rev_" + "A" * 32,
                     "rev_" + "0" * 31 + "\0", "bad_" + "0" * 32, registration["revision"] + "\n")

    # Offline publication validates the selected metadata without requiring local weights.
    catalog_home = home / "codex"
    env["CODEX_HOME"] = str(catalog_home)
    offline = ["launch", "codex", "--config"]
    for invalid in (dict(revision=" "), dict(manifest=False), dict(manifest={}), dict(created=False),
                    dict(bits=False), dict(descriptor=[]), dict(path=False)):
        first.write_text(json.dumps(dict(registration, id="alpha", **invalid)))
        query(*offline, "--model", "alpha")
        query(*offline)
        assert not catalog_home.exists() or not list(catalog_home.iterdir())
    first.write_text(json.dumps(dict(registration, id="alpha")))
    query(*offline, ok=True)
    published = {f: f.read_bytes() for f in catalog_home.iterdir() if f.is_file()}
    assert catalog_home / "kernstride.config.toml" in published
    for invalid in (dict(created=False), dict(path=False), dict(bits=False), dict(descriptor=[])):
        first.write_text(json.dumps(dict(id="alpha", context=128, **invalid)))
        query(*offline)
    assert {f: f.read_bytes() for f in catalog_home.iterdir() if f.is_file()} == published
    first.unlink()

    class Status(socketserver.StreamRequestHandler):
        def handle(self):
            op, name = json.loads(self.rfile.readline())
            assert (op, name) == self.server.expected
            if self.server.withdraw:
                control.rename(saved)
            reply = self.server.reply
            self.wfile.write((reply if isinstance(reply, bytes) else json.dumps(reply).encode()) + b"\n")

    control = home / f"control-{port}.sock"
    saved = home / "saved.sock"
    with socketserver.UnixStreamServer(str(control), Status) as admin:
        admin.withdraw = False
        admin.expected = ("ps", "")

        def ps(reply, expected=None):
            admin.reply = reply
            result = subprocess.run([exe, "ps"], env=env, capture_output=True, timeout=5)
            if expected is None:
                assert result.returncode == 1 and not result.stdout, result
                assert result.stderr.strip() == b"invalid model status", result
            else:
                assert result.returncode == 0 and not result.stderr and result.stdout == expected, result

        thread = threading.Thread(target=admin.serve_forever, daemon=True)
        thread.start()
        try:
            def command(op, name, reply, error=None):
                admin.expected = (op, name)
                admin.reply = reply
                args = ["clear-cache"] if op == "clear" else [op, name]
                result = subprocess.run([exe, *args], env=env, capture_output=True, timeout=5)
                assert not result.stdout and result.returncode == int(error is not None), (args, reply, result)
                assert result.stderr.strip() == (error or b""), (args, reply, result)

            loaded = dict(architecture="Qwen3-TTS", loaded=True, busy=False)
            stopped = dict(loaded, loaded=False)
            command("load", "error", {"error": loaded})
            command("stop", "error", {"error": stopped})
            command("load", "id", {"error": stopped, "id": loaded})
            system = dict(loaded, architecture="system")
            image = dict(loaded, architecture="Qwen-Image-2.1")
            loading = dict(stopped, busy=True)
            command("load", "apple-speech", {"apple-speech": system})
            command("stop", "apple-speech", {"apple-speech": dict(system, loaded=False), "voice": loading})
            command("load", "image", {"image": dict(image, busy=True)})
            command("stop", "voice", {"voice": loading}, b"invalid management response")
            bad_architectures = [
                ("apple-speech", loaded), ("apple-speech", image), ("voice", system),
                *(("voice", dict(loaded, architecture=value))
                  for value in (None, False, "", "\0", "Qwen3-TTS\0", "unknown")),
            ]
            for key, invalid in bad_architectures:
                command("load", key, {key: invalid}, b"invalid management response")
                command("stop", key, {key: dict(invalid, loaded=False)}, b"invalid management response")
                command("load", "alpha", {"alpha": loaded, key: invalid}, b"invalid management response")
                command("stop", "alpha", {"alpha": stopped, key: invalid}, b"invalid management response")
            command("load", "a" * 96, {"a" * 96: loaded})
            bad_media_ids = ("bad\nid", "x\0y", "a" * 97, "a/b", "a b", "音频")
            for key in bad_media_ids:
                command("load", "alpha", {"alpha": loaded, key: stopped}, b"invalid management response")
                command("stop", "alpha", {"alpha": stopped, key: loaded}, b"invalid management response")
            acknowledgement = dict(registration, id="alpha")
            command("load", "alpha", acknowledgement)
            command("load", "bad id", dict(acknowledgement, id="bad id"), b"invalid management response")
            for invalid in (
                dict(acknowledgement, id="other"), dict(acknowledgement, manifest={}),
                dict(acknowledgement, manifest=dict(manifest, files=[])), dict(acknowledgement, bits=False),
                dict(acknowledgement, descriptor=[]), dict(acknowledgement, context=-1),
                dict(acknowledgement, path=False), dict(acknowledgement, created=False),
                *(dict(acknowledgement, revision=value) for value in bad_revisions),
                *({k: v for k, v in acknowledgement.items() if k != key} for key in acknowledgement),
            ):
                command("load", "alpha", invalid, b"invalid management response")
            command("stop", "alpha", None)
            command("clear", "", None)
            for op, name, reply in [
                ("load", "alpha", None), ("load", "alpha", {}), ("load", "alpha", dict(entry, id="other")),
                ("load", "alpha", {"other": loaded}), ("load", "alpha", {"alpha": stopped}),
                ("load", "alpha", {"alpha": dict(loaded, busy=0)}), ("stop", "alpha", {"alpha": loaded}),
                ("stop", "alpha", []), ("clear", "", True),
            ]:
                command(op, name, reply, b"invalid management response")
            command("load", "error", {"error": "model not available"}, b"management")

            admin.expected = ("ps", "")
            slot = dict(entry, reserved_bytes=123, device_bytes=0, idle_unload_seconds=None)
            busy = row + b"\tslot=0\treserved_bytes=123\tdevice_bytes=0\tidle_unload_seconds=busy\n"
            ps({}, b"")
            ps({"0": slot, "7": dict(slot, idle_unload_seconds=0)},
               busy + busy.replace(b"slot=0", b"slot=7").replace(b"busy", b"0"))
            ps({"0": dict(slot, id="org/fixture", idle_unload_seconds=300)},
               busy.replace(b"alpha", b"org/fixture").replace(b"busy", b"300"))
            admin.expected = ("runtime", "")
            resources = dict(queue_ms=0.1, memory_wait_ms=0, reserved_bytes=123, device_bytes=1,
                             device_peak_bytes=4, denied_bytes=0)
            media = dict(image=resources.copy(), speech=resources.copy())
            experts = dict(expert_slots=0, prefill_row_limit=0, expert_hits=0, expert_cross_session_hits=0,
                           expert_misses=0, expert_evictions=0, expert_read_bytes=0, expert_packed_planes=0,
                           expert_load_ns=0, expert_worker_disk_bytes=0, expert_disk_unavailable=0,
                           expert_independent_gpu_ns=0, expert_overlap_ns=0, expert_gpu_unavailable=0,
                           expert_staging_bound=0, expert_wait_ns=0)
            session = dict(resources, **experts, generation=1, identity="a" * 64, pinned_source="",
                           slot=0, model="alpha", capacity=4096, busy=False, failure="",
                           idle_unload_seconds=300, execution_ms=1.5, position=4095, pinned_position=0,
                           pinned_bytes=0, command="", phase="idle", failure_code="", batch_width=0,
                           recovery_attempts=0, recovery_stage="", recovery_reason="")
            MiB = 1 << 20
            # WorkerMemory::Header has eight progress records, nine counters, eleven six-word allocations,
            # two expert offsets, eight sets of fourteen counters and 32 snapshot directory entries.
            header = 8 * (8 + 9 + 11 * 6 + 2 + 8 * 14) + 32 * (4 * 8 + 2 * 64)
            page = os.sysconf("SC_PAGE_SIZE")
            aligned_header = (header + page - 1) // page * page

            def reservation(reply):
                pool = reply["shared_expert_bytes"]
                fixed = aligned_header + 40 * page if pool else header
                slots = [*reply["sessions"], *reply["media"].values()]
                return (fixed + pool + reply["shared_ram_bytes"] + reply["preview_host_bytes"] +
                        reply["preview_device_bytes"] + sum(w["reserved_bytes"] for w in slots))

            totals = dict(queued=0, ram_hits=0, preview_denials=0, preview_host_bytes=7, preview_device_bytes=2,
                          shared_ram_bytes=MiB, shared_expert_bytes=0, device_limit_bytes=5, device_bytes=3,
                          budget_bytes=2 * MiB)
            report = dict(totals, sessions=[session], media=media, media_models={}, mode="native", kv_format="bf16",
                          admission_policy="session_round_robin")

            def runtime_status(reply, ok):
                if "reserved_bytes" not in reply:
                    reply = dict(reply, reserved_bytes=reservation(reply))
                check_runtime(reply, ok)

            def check_runtime(reply, ok):
                admin.reply = reply
                result = subprocess.run([exe, "ps", "--json"], env=env, capture_output=True, timeout=5)
                if ok:
                    assert result.returncode == 0 and json.loads(result.stdout) == reply, result
                else:
                    assert result.returncode == 1 and not result.stdout, result
                    assert result.stderr.strip() == b"invalid model status", result

            for mode in ("native", "mtp", "dflash2"):
                for kv in ("bf16", "int8"):
                    runtime_status(dict(report, mode=mode, kv_format=kv, ram_hits=2**64 - 1), True)
            # Keep the ledger large enough to isolate capacity and hit-count validation.
            for ram, hits, ok in ((0, 0, True), (0, 1, False), (1, 0, False), (MiB + 1, 0, False),
                                  (MiB, 1, True), (65536 * MiB, 1, True), (65537 * MiB, 0, False)):
                total = ram + MiB
                runtime_status(dict(report, sessions=[], device_bytes=2, shared_ram_bytes=ram, ram_hits=hits,
                                    budget_bytes=total), ok)
            # A rejected sample remains visible until the failed worker closes.
            runtime_status(dict(report, sessions=[dict(session, denied_bytes=1)], device_limit_bytes=4), True)
            balanced = dict(report, reserved_bytes=reservation(report))
            for delta in (-1, 0, 1, 1024):
                check_runtime(dict(report, reserved_bytes=reservation(report) + delta), delta == 0)
            for key in (*totals, "reserved_bytes", "mode", "kv_format", "admission_policy"):
                check_runtime({k: v for k, v in balanced.items() if k != key}, False)
            for key in (*totals, "reserved_bytes"):
                for value in (-1, 1.5, "0", False):
                    check_runtime(dict(balanced, **{key: value}), False)
            for patch in (
                dict(mode=False), dict(mode="unknown"), dict(kv_format="fp32"), dict(admission_policy="fifo"),
                dict(device_bytes=2), dict(device_bytes=4), dict(device_limit_bytes=2 * MiB + 1),
                dict(device_limit_bytes=4), dict(device_limit_bytes=0), dict(reserved_bytes=0),
                dict(reserved_bytes=3 * 123 + 7 + 2 + MiB + 1), dict(reserved_bytes=2 * MiB + 1),
                dict(shared_ram_bytes=2**64 - 1), dict(preview_device_bytes=2**64 - 1),
                dict(sessions=[dict(session, device_bytes=2**64 - 1, reserved_bytes=2**64 - 1,
                                    device_peak_bytes=2**64 - 1)], device_bytes=1),
            ):
                check_runtime(dict(balanced, **patch), False)
            running = dict(session, busy=True, phase="ready", idle_unload_seconds=None, execution_ms=0)
            failed = dict(session, phase="failed", failure="warming", failure_code="service_timeout", execution_ms=0,
                          idle_unload_seconds=None, position=0, reserved_bytes=0, device_bytes=0, device_peak_bytes=0)
            # Idle slots still own the resident model, even when no device allocation is sampled.
            idle = dict(session, device_bytes=0, idle_unload_seconds=0)
            runtime_status(dict(report, sessions=[idle], device_bytes=2), True)
            runtime_status(dict(report, sessions=[dict(idle, reserved_bytes=0)], device_bytes=2), False)
            for command, width in (("select", 1), ("cache.pin", 0)):
                runtime_status(dict(report, sessions=[dict(session, command=command, batch_width=width)]), False)
            # Keep totals consistent so only the failed slot's stale state can cause rejection.
            closed = dict(report, device_bytes=2, sessions=[failed])
            runtime_status(dict(closed, sessions=[dict(failed, denied_bytes=4096, command="select", batch_width=1)]), True)
            for amount in (0, 1, 4096):
                denied = dict(failed, failure_code="device_memory_limit", denied_bytes=amount)
                runtime_status(dict(closed, sessions=[denied]), amount > 0)
            for patch in (dict(reserved_bytes=1), dict(device_peak_bytes=1), dict(position=1),
                          dict(prefill_row_limit=1), dict(reserved_bytes=1, device_bytes=1, device_peak_bytes=1)):
                stale = dict(failed, **patch)
                runtime_status(dict(closed, sessions=[stale], device_bytes=2 + stale["device_bytes"]), False)
            large = dict(report, device_bytes=4, device_limit_bytes=6, sessions=[
                session, dict(running, slot=1), dict(failed, slot=7, model="org/fixture"),
            ], media_models={
                f"model-{i}": stopped for i in range(1200)
            })
            runtime_status(large, True)
            runtime_status(dict(report, media_models={"apple-speech": system, "voice": loading, "image": image}), True)
            for key, invalid in bad_architectures:
                runtime_status(dict(report, media_models={"image": image, key: invalid}), False)
            for worker in (session, running, failed):
                runtime_status(dict(report, sessions=[worker], media_models={"alpha": stopped}), False)
            runtime_status(dict(large, media_models={"alpha": loaded}), False)
            runtime_status(dict(large, media_models={"Alpha": loaded}), True)
            # Keep extreme exponents on the wire instead of rounding them in Python.
            def duration_status(wire, literal, ok):
                admin.reply = wire.replace(b'"duration"', literal)
                result = subprocess.run([exe, "ps", "--json"], env=env, capture_output=True, timeout=5)
                assert result.returncode == (0 if ok else 1), (wire, literal, result)
                if not ok:
                    assert not result.stdout and result.stderr.strip() == b"invalid model status"

            for target in (session, media["image"], media["speech"]):
                fields = ["queue_ms", "memory_wait_ms"]
                if target is session:
                    fields.append("execution_ms")
                for field in fields:
                    original = target[field]
                    target[field] = "duration"
                    wire = json.dumps(balanced).encode()
                    target[field] = original
                    for literal, ok in ((b"-0.0e12", True), (b"1e-300", True), (b"-1e-400", False)):
                        duration_status(wire, literal, ok)

            # Check exact zero before binary64 rounds a tiny positive duration to zero.
            for base, entry, zero_only in (
                (report, running, True), (closed, dict(failed, failure="loading"), True),
                (closed, failed, True), (closed, dict(failed, failure="ready"), True),
                (report, session, False), (report, dict(running, phase="unloading"), False),
                (closed, dict(failed, failure="pin", command="cache.pin"), False),
            ):
                probe = dict(base, sessions=[dict(entry, execution_ms="duration")])
                probe["reserved_bytes"] = reservation(probe)
                wire = json.dumps(probe).encode()
                for literal, ok in ((b"-0.0e-400", True), (b"1e-400", not zero_only), (b"-1e-400", False)):
                    duration_status(wire, literal, ok)

            for phase in ("loading", "ready", "unloading"):
                resident = dict(running, phase=phase, device_bytes=0)
                runtime_status(dict(report, sessions=[resident], device_bytes=2), True)
                runtime_status(dict(report, sessions=[dict(resident, reserved_bytes=0)], device_bytes=2), False)

            pinning = dict(running, phase="pin", command="cache.pin")
            snapshot = dict(pinned_source="ssd", pinned_position=100, pinned_bytes=1024)
            for phase in ("loading", "recovering", "compiling", "warming", "warming_prefill", "warming_decode",
                          "warming_verify", "ready", "unloading"):
                worker = dict(running, phase=phase)
                runtime_status(dict(report, mode="mtp", sessions=[worker]), True)
                for point in (snapshot, dict(pinned_source="cold")):
                    runtime_status(dict(report, mode="mtp", sessions=[dict(worker, **point)]), phase == "unloading")
            runtime_status(dict(report, sessions=[dict(pinning, **snapshot)]), True)
            for phase, command, width in (
                ("pin", "cache.pin", 0), ("restore", "cache.resume", 0), ("prefill", "cache.save", 0),
                ("prefill", "select", 1), ("decode", "select", 1), ("prefill", "consume_prefix", 2048),
                ("vision", "vision.encode", 17), ("verify", "verify_next", 2), ("verify", "verify_adaptive", 3),
            ):
                active = dict(running, phase=phase, command=command, batch_width=width,
                              recovery_attempts=2, recovery_stage="warming", recovery_reason="worker_exit",
                              reserved_bytes=1, device_peak_bytes=10)
                runtime_status(dict(report, mode="mtp", sessions=[active]), phase == "pin")
                active["pinned_source"] = "cold"
                diagnostic = dict(failed, failure=phase, command=command, batch_width=width)
                for mode in ("native", "mtp", "dflash2"):
                    ok = phase != "verify" or mode == "mtp" or (mode == "dflash2" and command == "verify_adaptive")
                    runtime_status(dict(report, mode=mode, sessions=[active]), ok)
                    runtime_status(dict(closed, mode=mode, sessions=[diagnostic]), ok)
                wrong = "decode" if phase == "vision" else "vision"
                runtime_status(dict(report, mode="mtp", sessions=[dict(active, phase=wrong)]), False)
                runtime_status(dict(closed, mode="mtp", sessions=[dict(diagnostic, failure=wrong)]), False)
            for phase, command, width, mode, ok in (
                ("ready", "select", 1, "native", False), ("decode", "", 0, "native", False),
                ("verify", "verify_next", 1, "mtp", False), ("verify", "verify_adaptive", 16, "dflash2", True),
                ("verify", "verify_adaptive", 17, "dflash2", False),
                ("warming_prefill", "select", 1, "native", True), ("warming_verify", "", 0, "native", False),
                ("warming_verify", "verify_adaptive", 8, "mtp", True),
                ("recovering", "consume_prefix", 8, "native", True), ("warming", "cache.pin", 0, "mtp", False),
            ):
                worker = dict(running, phase=phase, command=command, batch_width=width)
                if phase in ("decode", "verify"):
                    worker["pinned_source"] = "cold"
                runtime_status(dict(report, mode=mode, sessions=[worker]), ok)

            # Only a full live hit can skip consuming the final prompt token.
            for phase, command in (("pin", "cache.pin"), ("restore", "cache.resume")):
                for source in ("live", "ram", "ssd"):
                    for at in (126, 127, 128):
                        lease = dict(running, capacity=128, phase=phase, command=command, pinned_source=source,
                                     position=at if source == "live" else 0, pinned_position=at,
                                     pinned_bytes=0 if source == "live" else 1024)
                        runtime_status(dict(report, sessions=[lease]), at <= (127 if source == "live" else 126))

            for capacity in (1, 2):
                unpinned = dict(pinning, capacity=capacity, position=0)
                diagnostic = dict(failed, failure="pin", command="cache.pin", capacity=capacity)
                runtime_status(dict(report, sessions=[unpinned]), capacity == 2)
                runtime_status(dict(closed, sessions=[diagnostic]), capacity == 2)

            for phase, command, width in (("restore", "cache.resume", 0), ("prefill", "select", 1)):
                for capacity in (1, 2):
                    cold = dict(running, phase=phase, command=command, batch_width=width, capacity=capacity,
                                position=0, pinned_source="cold")
                    diagnostic = dict(failed, failure=phase, command=command, batch_width=width, capacity=capacity)
                    runtime_status(dict(report, sessions=[cold]), capacity == 2)
                    runtime_status(dict(closed, sessions=[diagnostic]), capacity == 2)
            for at in (126, 127):
                head = dict(running, phase="prefill", command="select", batch_width=1, capacity=128,
                            pinned_source="live", position=at, pinned_position=at)
                runtime_status(dict(report, sessions=[head]), at == 126)

            # A save advances the restored prefix and leaves the head token and one output.
            # A decode follows first-token selection and needs a second output.
            for phase, command, width, minimum in (("prefill", "cache.save", 0, 18), ("decode", "select", 1, 3)):
                for capacity in (minimum - 1, minimum):
                    step = dict(running, phase=phase, command=command, batch_width=width, capacity=capacity,
                                position=0, pinned_source="cold")
                    diagnostic = dict(failed, failure=phase, command=command, batch_width=width, capacity=capacity)
                    runtime_status(dict(report, sessions=[step]), capacity == minimum)
                    runtime_status(dict(closed, sessions=[diagnostic]), capacity == minimum)
                for source in ("live", "ram", "ssd"):
                    needed = 2 if phase == "decode" and source == "live" else 3
                    for remaining in (needed - 1, needed):
                        hit = dict(step, capacity=100 + remaining, pinned_source=source, pinned_position=100,
                                   position=100 if source == "live" else 0, pinned_bytes=0 if source == "live" else 1024)
                        runtime_status(dict(report, sessions=[hit]), remaining == needed)
            seed = dict(running, phase="warming_decode", command="select", batch_width=1, capacity=1, position=0)
            runtime_status(dict(report, sessions=[seed]), True)

            # Generation keeps one input token for selection and at least one output token.
            prefix = dict(running, phase="prefill", command="consume_prefix", capacity=128, position=0,
                          pinned_source="cold")
            for width in (126, 127, 128, 512):
                runtime_status(dict(report, sessions=[dict(prefix, batch_width=width)]), width == 126)
            restored = dict(prefix, **snapshot)
            for width in (26, 27):
                runtime_status(dict(report, sessions=[dict(restored, batch_width=width)]), width == 26)
            warm = dict(prefix, phase="warming_prefill", pinned_source="")
            for width in (127, 128):
                runtime_status(dict(report, sessions=[dict(warm, batch_width=width)]), width == 127)
            diagnostic = dict(failed, failure="prefill", command="consume_prefix", capacity=128, batch_width=512)
            runtime_status(dict(closed, sessions=[diagnostic]), False)

            # Warmup publishes only the fixed probes that fit and the clipped maximum.
            for limit, maximum in ((0, 2048), (7, 7), (64, 64), (256, 256)):
                for width in (7, 8, 17, 64, 128, maximum):
                    block = dict(warm, capacity=4096, prefill_row_limit=limit, batch_width=width)
                    runtime_status(dict(report, sessions=[block]), width <= maximum and width in (8, 128, maximum))
            for phase in ("warming_prefill", "recovering", "unloading"):
                for width in (16, 17):
                    block = dict(warm, phase=phase, capacity=26, prefill_row_limit=64, batch_width=width)
                    runtime_status(dict(report, mode="mtp", sessions=[block]), width == 17)
            # A failed worker has lost the explicit row limit that could explain a smaller maximum.
            clipped = dict(failed, failure="warming_prefill", command="consume_prefix", batch_width=17)
            runtime_status(dict(closed, sessions=[clipped]), True)
            # A clipped maximum can identify the shared DFlash2 configuration even without a verify command.
            block = dict(warm, capacity=64, batch_width=55)
            for width in (47, 55, 59):
                peer = dict(block, slot=1, batch_width=width)
                for order in ([block, peer], [peer, block]):
                    runtime_status(dict(report, sessions=order, mode="dflash2", device_bytes=4, device_limit_bytes=6),
                                   width == 55)

            # A stage can arrive before the worker publishes its command.
            for stage, mode, minimum in (
                ("warming_verify", "mtp", 3), ("warming_verify", "dflash2", 3),
                ("warming_prefill", "native", 2), ("warming_prefill", "mtp", 10),
                ("warming_prefill", "dflash2", 6),
            ):
                for capacity in (minimum - 1, minimum):
                    worker = dict(running, phase=stage, capacity=capacity, position=0)
                    retry = dict(worker, phase="recovering", recovery_stage=stage, recovery_attempts=1,
                                 recovery_reason="worker_exit")
                    diagnostic = dict(failed, failure=stage, capacity=capacity)
                    for base, entry in ((report, worker), (report, retry), (closed, diagnostic)):
                        runtime_status(dict(base, mode=mode, sessions=[entry]), capacity == minimum)

            # The peer's clipped width requires eight DFlash2 rows, even on a retry.
            for capacity in (9, 10):
                peer = dict(running, position=0, slot=1, capacity=capacity, recovery_attempts=1,
                            recovery_stage="warming_prefill", recovery_reason="worker_timeout")
                for order in ([block, peer], [peer, block]):
                    runtime_status(dict(report, sessions=order, mode="dflash2", device_bytes=4, device_limit_bytes=6),
                                   capacity == 10)

            # Warmup reserves a seed plus the entire configured speculative window.
            for mode, reserve in (("native", 1), ("mtp", 9), ("dflash2", 5)):
                for capacity in (7 + reserve, 8 + reserve):
                    block = dict(warm, capacity=capacity, batch_width=8)
                    diagnostic = dict(failed, failure="warming_prefill", command="consume_prefix",
                                      capacity=capacity, batch_width=8)
                    runtime_status(dict(report, mode=mode, sessions=[block]), capacity == 8 + reserve)
                    runtime_status(dict(closed, mode=mode, sessions=[diagnostic]), capacity == 8 + reserve)

            for phase in ("recovering", "unloading"):
                for capacity in (16, 17):
                    block = dict(warm, phase=phase, capacity=capacity, batch_width=8)
                    runtime_status(dict(report, mode="mtp", sessions=[block]), capacity == 17)
            draining = dict(prefix, phase="unloading", capacity=10, batch_width=8)
            runtime_status(dict(report, mode="mtp", sessions=[draining]), True)

            # The final selected token is never included in the committed position.
            for resident in (session, pinning):
                for at in (127, 128, 129):
                    runtime_status(dict(report, sessions=[dict(resident, position=at, capacity=128)]), at < 128)

            # Overlap can hand off two full chunks, but never doubles a clipped limit.
            for rows, width, ok in ((16, 16, True), (16, 17, False), (16, 512, False), (0, 4096, True),
                                    (2048, 4096, True), (2047, 2048, False), (0, 4097, False)):
                block = dict(prefix, capacity=8192, prefill_row_limit=rows, batch_width=width)
                runtime_status(dict(report, sessions=[block]), ok)
            oversized = dict(warm, capacity=8192, batch_width=2049)
            runtime_status(dict(report, sessions=[oversized]), False)

            # Generation has already emitted one token. Only DFlash2 can pad a short tail to eight rows.
            for mode, command, width in (("mtp", "verify_next", 2), ("mtp", "verify_adaptive", 1),
                                         ("mtp", "verify_adaptive", 2), ("mtp", "verify_adaptive", 3),
                                         ("dflash2", "verify_adaptive", 8), ("dflash2", "verify_adaptive", 16)):
                remaining = 8 if mode == "dflash2" and width == 8 else 1 + max(2, width)
                verify = dict(running, phase="verify", command=command, batch_width=width,
                              position=0, pinned_source="cold")
                minimum = remaining + (3 if command == "verify_next" else 1)
                for capacity in sorted({1, remaining, remaining + 1, minimum - 1, minimum}):
                    runtime_status(dict(report, mode=mode, sessions=[dict(verify, capacity=capacity)]),
                                   capacity >= minimum)
                    diagnostic = dict(failed, failure="verify", command=command, batch_width=width, capacity=capacity)
                    runtime_status(dict(closed, mode=mode, sessions=[diagnostic]), capacity >= minimum)
                for source in ("live", "ram", "ssd"):
                    limit = 128 - remaining - (source != "live")
                    for at in (limit, limit + 1):
                        hit = dict(verify, capacity=128, position=at if source == "live" else 0, pinned_source=source,
                                   pinned_position=at, pinned_bytes=0 if source == "live" else 1024)
                        runtime_status(dict(report, mode=mode, sessions=[hit]), at == limit)

            for capacity in (5, 6):
                teardown = dict(running, phase="unloading", command="verify_next", batch_width=2,
                                position=0, capacity=capacity)
                runtime_status(dict(report, mode="mtp", sessions=[teardown]), capacity == 6)

            # A second session can rule out eight-row tail reuse and require a wider warmup reserve.
            tail = dict(running, phase="verify", command="verify_adaptive", batch_width=8,
                        position=0, pinned_source="cold")
            wide = dict(tail, slot=1, batch_width=16)
            pair = dict(report, mode="dflash2", device_bytes=4, device_limit_bytes=6)
            for step, minimum in ((dict(warm, batch_width=8), 25), (tail, 10)):
                for capacity in (minimum - 1, minimum):
                    other = dict(step, capacity=capacity)
                    for order in ([other, wide], [wide, other]):
                        runtime_status(dict(pair, sessions=order), capacity == minimum)
            for width in (2, 8):
                warming = dict(running, phase="warming_verify", command="verify_adaptive", batch_width=width,
                               capacity=3, position=0)
                runtime_status(dict(report, mode="mtp", sessions=[warming]), width == 2)
            tiny = dict(failed, failure="verify", command="verify_next", batch_width=2, capacity=1)
            runtime_status(dict(closed, mode="mtp", sessions=[tiny]), False)

            # Validate pool geometry even before any language worker has been admitted.
            for pool, ok in ((0, True), (1, False), (13 << 20, False), (14 << 20, True),
                             ((14 << 20) + 1, False), (32640 << 20, True), (32641 << 20, False)):
                total = pool + 2 * MiB
                runtime_status(dict(report, sessions=[], device_bytes=2, shared_expert_bytes=pool,
                                    budget_bytes=total, device_limit_bytes=total), ok)
            runtime_status(dict(report, sessions=[dict(session, prefill_row_limit=32)]), True)
            for key in experts.keys() - {"expert_slots", "prefill_row_limit"}:
                runtime_status(dict(report, sessions=[dict(session, **{key: 1})]), False)
            history = dict(failed, expert_hits=100, expert_cross_session_hits=20)
            runtime_status(dict(closed, sessions=[history]), False)

            def expert_report(worker, mib, mode="native"):
                pool = mib << 20
                return dict(report, sessions=[worker], mode=mode, shared_expert_bytes=pool,
                            device_limit_bytes=pool + 5, budget_bytes=pool + 2 * MiB)

            # MTP publishes the requested warmup width before dispatch, but generates at most three rows.
            for phase, limit in (("verify", 3), ("warming_verify", 8), ("recovering", 8)):
                for width in (limit, limit + 1, 16):
                    worker = dict(running, phase=phase, command="verify_adaptive", batch_width=width,
                                  pinned_source="cold" if phase == "verify" else "", position=0)
                    runtime_status(dict(report, mode="mtp", sessions=[worker]), width == limit)
            for phase, limit in (("verify", 3), ("warming_verify", 8)):
                for width in (limit, limit + 1):
                    diagnostic = dict(failed, failure=phase, command="verify_adaptive", batch_width=width)
                    runtime_status(dict(closed, mode="mtp", sessions=[diagnostic]), width == limit)

            # MTP publishes the clipped request, then the tree or two-row fallback dispatch.
            for capacity, allowed in ((3, (2,)), (5, (2, 3, 4)), (8, (2, 3, 7)), (4096, (2, 3, 8))):
                for width in (1, 2, 3, 4, 7, 8):
                    probe = dict(running, phase="warming_verify", position=0, capacity=capacity,
                                 command="verify_adaptive", batch_width=width)
                    diagnostic = dict(failed, failure="warming_verify", capacity=capacity,
                                      command="verify_adaptive", batch_width=width)
                    runtime_status(dict(report, mode="mtp", sessions=[probe]), width in allowed)
                    runtime_status(dict(closed, mode="mtp", sessions=[diagnostic]), width in allowed)

            # DFlash2 warmup can publish the request, a hardware-limited tree or a short linear fallback.
            for capacity, allowed in ((3, (2,)), (6, (2, 3, 4, 5)), (8, (2, 3, 4, 7)),
                                      (16, (2, 3, 4, 8, 15)), (4096, (2, 3, 4, 8, 16))):
                for width in (1, 2, 3, 4, 5, 7, 8, 15, 16):
                    probe = dict(running, phase="warming_verify", position=0, capacity=capacity,
                                 command="verify_adaptive", batch_width=width)
                    diagnostic = dict(failed, failure="warming_verify", capacity=capacity,
                                      command="verify_adaptive", batch_width=width)
                    runtime_status(dict(report, mode="dflash2", sessions=[probe]), width in allowed)
                    runtime_status(dict(closed, mode="dflash2", sessions=[diagnostic]), width in allowed)
            # At capacity 64 a 59-row prefix implies a four-row tree, excluding an eight-row warmup.
            narrow = dict(warm, slot=1, capacity=64, batch_width=59)
            for width in (4, 8):
                retry = dict(running, phase="recovering", position=0, command="verify_adaptive", batch_width=width)
                for order in ([retry, narrow], [narrow, retry]):
                    runtime_status(dict(report, sessions=order, mode="dflash2", device_bytes=4, device_limit_bytes=6),
                                   width == 4)

            # The smallest possible service-wide DFlash2 configuration is 4, 8 or 16 rows.
            for width, required_rows in ((4, 4), (5, 8), (8, 8), (9, 16), (16, 16)):
                for rows in (4, 8, 16):
                    worker = dict(running, phase="verify", command="verify_adaptive", batch_width=width,
                                  position=0, pinned_source="cold", expert_slots=8 * rows, prefill_row_limit=rows)
                    status = expert_report(worker, 54 * rows // 4, "dflash2")
                    runtime_status(status, rows >= required_rows)
                    diagnostic = dict(failed, failure="verify", command="verify_adaptive", batch_width=width)
                    runtime_status(dict(status, sessions=[diagnostic], device_bytes=2), rows >= required_rows)
            wide = dict(running, phase="verify", command="verify_adaptive", batch_width=16, position=0,
                        pinned_source="cold", expert_slots=128, prefill_row_limit=16)
            small = dict(session, slot=1, identity="b" * 64, expert_slots=67, prefill_row_limit=8)
            pair = dict(expert_report(wide, 216, "dflash2"), device_bytes=4, device_limit_bytes=216 * MiB + 6)
            for width in (8, 16):
                verifying = dict(wide, batch_width=width)
                for order in ([verifying, small], [small, verifying]):
                    runtime_status(dict(pair, sessions=order), width == 8)

            # Minimum prompt sizes with 16 items. Width 17 requires a video with two groups,
            # width 23 fills that video, and width 24 requires a second video.
            for width, tokens in ((1, 3), (2, 6), (16, 48), (17, 61), (23, 103), (24, 116), (128, 928)):
                vision = dict(running, phase="vision", command="vision.encode", batch_width=width,
                              position=0, pinned_source="cold")
                diagnostic = dict(failed, failure="vision", command="vision.encode", batch_width=width)
                for capacity in (tokens, tokens + 1):
                    runtime_status(dict(report, sessions=[dict(vision, capacity=capacity)]), capacity > tokens)
                    runtime_status(dict(closed, sessions=[dict(diagnostic, capacity=capacity)]), capacity > tokens)
                # The first missing grid may follow a pinned start marker and video timestamp.
                end = 100 + tokens - (3 if width > 16 else 1)
                for capacity in (end, end + 1):
                    hit = dict(vision, capacity=capacity, **snapshot)
                    runtime_status(dict(report, sessions=[hit]), capacity > end)
            for width, capacity in ((17, 52), (129, 4096), (4096, 16384)):
                for base, entry in ((report, vision), (closed, diagnostic)):
                    invalid = dict(entry, batch_width=width, capacity=capacity)
                    runtime_status(dict(base, sessions=[invalid]), False)

            # The Q4/Q8 models share a service limit, but small pools cap each independently.
            for mib, left, right, ok in (
                (0, 16, 16, True), (0, 16, 64, False), (0, 0, 16, False),
                (432, 0, 16, True), (432, 0, 8, False), (432, 64, 16, True), (432, 64, 15, False),
                (216, 16, 8, True), (216, 12, 8, True), (216, 6, 6, True), (216, 6, 8, False),
            ):
                a = dict(session, expert_slots=mib * 256 // 432, prefill_row_limit=left)
                b = dict(session, slot=1, model="beta", identity="b" * 64, expert_slots=mib * 256 // 816,
                         prefill_row_limit=right)
                pair = dict(expert_report(a, mib), device_bytes=4, device_limit_bytes=(mib << 20) + 6)
                for order in ([a, b], [b, a]):
                    runtime_status(dict(pair, sessions=order), ok)
            mixed = dict(report, sessions=[dict(session, prefill_row_limit=32), dict(failed, slot=1)])
            runtime_status(mixed, True)

            # Aliases may share an artifact. The digest, not the label, determines its layout.
            q4 = dict(session, expert_slots=256)
            q8 = dict(session, slot=1, model="other", expert_slots=135, prefill_row_limit=16)
            pair = dict(expert_report(q4, 432), device_bytes=4, device_limit_bytes=(432 << 20) + 6)
            for order in ([q4, q8], [q8, q4]):
                runtime_status(dict(pair, sessions=order), False)
            runtime_status(dict(pair, sessions=[q4, dict(q4, slot=1, model="other")]), True)
            runtime_status(dict(pair, sessions=[q4, dict(q8, model="alpha", identity="b" * 64)]), True)
            # At the slot cap, only retained read statistics distinguish Q4 from Q8.
            capped = dict(expert_report(q4, 32640), device_bytes=4, device_limit_bytes=(32640 << 20) + 6)
            for layer in (432, 816):
                resident = dict(session, expert_slots=10240, expert_misses=1,
                                expert_read_bytes=layer * MiB // 256, expert_staging_bound=layer * MiB // 256)
                other = dict(resident, slot=1, expert_read_bytes=432 * MiB // 256, expert_staging_bound=432 * MiB // 256)
                runtime_status(dict(capped, sessions=[resident, other]), layer == 432)
                retained = dict(failed, slot=1, expert_misses=1, expert_read_bytes=432 * MiB // 256,
                                expert_staging_bound=432 * MiB // 256)
                runtime_status(dict(capped, sessions=[retained, resident], device_bytes=3), layer == 432)

            # A failed model still had to fit the working set before its worker could read experts.
            for mode, minimum in (("native", 8), ("mtp", 72), ("dflash2", 32)):
                for layer in (432, 816):
                    stride = layer * MiB // 256
                    retained = dict(failed, expert_misses=1, expert_read_bytes=stride, expert_staging_bound=stride)
                    threshold = (minimum * layer + 255) // 256
                    for mib in (threshold - 1, threshold):
                        runtime_status(dict(expert_report(retained, mib, mode), device_bytes=2), mib == threshold)
            q8 = 816 * MiB // 256
            q8_history = dict(failed, expert_misses=1, expert_read_bytes=q8, expert_staging_bound=q8)
            runtime_status(dict(expert_report(q8_history, 14), device_bytes=2), False)
            runtime_status(dict(expert_report(failed, 14), device_bytes=2), True)

            for patch in (dict(expert_cross_session_hits=1), dict(expert_evictions=1), dict(expert_overlap_ns=1)):
                runtime_status(expert_report(dict(session, expert_slots=256, **patch), 432), False)
            for mode, minimum in (("native", 8), ("mtp", 72), ("dflash2", 32)):
                for slots in (minimum - 1, minimum):
                    worker = dict(session, expert_slots=slots, prefill_row_limit=1)
                    mib = (slots * 816 + 255) // 256
                    runtime_status(expert_report(worker, mib, mode), slots == minimum)
            for mib, slots, ok in ((1, 256, False), (431, 256, False), (432, 256, True), (432, 135, True),
                                   (432, 128, False), (432, 0, False), (816, 256, True), (32640, 10240, True)):
                runtime_status(expert_report(dict(session, expert_slots=slots, prefill_row_limit=1), mib), ok)
            worker = dict(session, expert_slots=128, prefill_row_limit=16, expert_hits=2, expert_cross_session_hits=2,
                          expert_evictions=1, expert_misses=1, expert_read_bytes=432 * MiB // 256,
                          expert_staging_bound=432 * MiB // 256, expert_load_ns=100,
                          expert_independent_gpu_ns=100, expert_overlap_ns=100)
            runtime_status(expert_report(worker, 216), True)
            # Misses precede the asynchronous reads. All completion counters use the same layout.
            for mib in (432, 816):
                stride = mib * MiB // 256
                one = dict(session, expert_slots=256, expert_misses=1, expert_read_bytes=stride,
                           expert_staging_bound=stride)
                for patch in ({}, dict(expert_disk_unavailable=1), dict(expert_packed_planes=3),
                              dict(expert_misses=2), dict(expert_read_bytes=0, expert_staging_bound=0),
                              dict(expert_misses=2**64 - 1, expert_packed_planes=3)):
                    runtime_status(expert_report(dict(one, **patch), mib), True)
                for patch in (dict(expert_read_bytes=2 * stride), dict(expert_read_bytes=stride - 1),
                              dict(expert_read_bytes=0), dict(expert_read_bytes=2**64 - 1),
                              dict(expert_staging_bound=1), dict(expert_staging_bound=0),
                              dict(expert_disk_unavailable=2), dict(expert_packed_planes=4),
                              dict(expert_misses=2**64 - 1, expert_packed_planes=2**64 - 1),
                              dict(expert_misses=2, expert_disk_unavailable=2),
                              dict(expert_disk_unavailable=1, expert_worker_disk_bytes=1)):
                    runtime_status(expert_report(dict(one, **patch), mib), False)
                pending = dict(one, expert_read_bytes=0, expert_staging_bound=0)
                for key in ("expert_disk_unavailable", "expert_worker_disk_bytes", "expert_packed_planes", "expert_load_ns",
                            "expert_wait_ns", "expert_gpu_unavailable", "expert_independent_gpu_ns", "expert_overlap_ns"):
                    runtime_status(expert_report(dict(pending, **{key: 1}), mib), False)
                # Waiting includes synchronization and may outlast the host load.
                timed = dict(one, expert_load_ns=100, expert_wait_ns=120)
                for gpu, overlap, ok in ((300, 100, True), (300, 101, False), (50, 50, True), (50, 51, False)):
                    sample = dict(timed, expert_independent_gpu_ns=gpu, expert_overlap_ns=overlap)
                    runtime_status(expert_report(sample, mib), ok)
                for unavailable, gpu, ok in ((1, 0, True), (1, 1, False), (2, 0, False), (2**64 - 1, 0, False)):
                    sample = dict(timed, expert_misses=2, expert_gpu_unavailable=unavailable,
                                  expert_independent_gpu_ns=gpu)
                    runtime_status(expert_report(sample, mib), ok)
                for completed, unavailable, ok in ((4, 0, False), (5, 1, True), (5, 2, False), (6, 2, True)):
                    batch = dict(one, expert_misses=6, expert_read_bytes=completed * stride,
                                 expert_staging_bound=8 * stride, expert_disk_unavailable=unavailable)
                    runtime_status(expert_report(batch, mib), ok)
                    gpu_batch = dict(batch, expert_disk_unavailable=0, expert_gpu_unavailable=unavailable)
                    runtime_status(expert_report(gpu_batch, mib), ok)
                # A failed slot loses its slot count, but still reports its previous reads.
                retained = dict(failed, expert_misses=1, expert_read_bytes=stride, expert_staging_bound=stride)
                runtime_status(dict(expert_report(retained, mib), device_bytes=2), True)
                other = (816 if mib == 432 else 432) * MiB // 256
                mixed = dict(one, expert_read_bytes=other, expert_staging_bound=other)
                runtime_status(expert_report(mixed, mib), False)
            for ram in (0, MiB):
                exact = (216 << 20) + aligned_header + ram + 40 * page + 3 * 123 + 7 + 2
                pool_report = dict(expert_report(worker, 216), shared_ram_bytes=ram)
                for delta in (-40 * page, -1, 0, 1, MiB):
                    runtime_status(dict(pool_report, reserved_bytes=exact + delta, budget_bytes=exact + MiB), delta == 0)
            runtime_status(dict(expert_report(worker, 216), device_limit_bytes=(216 << 20) + 4), False)
            for rows in (0, 17):
                runtime_status(expert_report(dict(worker, prefill_row_limit=rows), 216), False)
            runtime_status(dict(expert_report(history, 432), device_bytes=2), True)
            runtime_status(dict(expert_report(dict(failed, expert_slots=256), 432), device_bytes=2), False)
            live = dict(running, phase="decode", command="select", batch_width=1,
                        position=100, pinned_source="live")
            for at in (99, 100, 101):
                runtime_status(dict(report, sessions=[dict(live, pinned_position=at)]), at == 100)

            # Admission clears the previous duration. Idle teardown can retain the last completed sample.
            decoding = dict(live, pinned_position=100)
            for worker in (running, pinning, decoding, dict(running, phase="warming")):
                for ms in (0, 500):
                    runtime_status(dict(report, sessions=[dict(worker, execution_ms=ms)]), ms == 0)
            runtime_status(dict(report, sessions=[dict(running, phase="unloading", execution_ms=500)]), True)
            runtime_status(dict(closed, sessions=[dict(failed, execution_ms=500)]), False)
            completed = dict(failed, failure="decode", command="select", batch_width=1, execution_ms=500)
            runtime_status(dict(closed, sessions=[completed]), True)

            # The zero-count publication race ends before the worker becomes ready.
            for worker in (running, pinning, decoding, dict(running, phase="unloading"),
                           dict(running, phase="warming"), dict(running, phase="recovering")):
                for attempts in (0, 1):
                    retry = dict(worker, recovery_attempts=attempts, recovery_stage="warming", recovery_reason="worker_exit")
                    runtime_status(dict(report, sessions=[retry]), attempts > 0 or worker["phase"] in ("warming", "recovering"))

            for stage in ("loading", "recovering", "compiling", "warming", "warming_prefill",
                          "warming_decode", "warming_verify"):
                spawning = stage in ("loading", "recovering")
                for reason in ("spawn", "worker_exit", "worker_timeout"):
                    retry = dict(recovery_stage=stage, recovery_reason=reason)
                    ok = spawning == (reason == "spawn")
                    # The event can precede the count, but its two fields belong to one attempt.
                    for base in (dict(running, phase="recovering"), dict(session, recovery_attempts=1)):
                        runtime_status(dict(report, mode="mtp", sessions=[dict(base, **retry)]), ok)
                initialization = dict(failed, failure=stage, failure_code="worker_initialization_failed")
                runtime_status(dict(closed, mode="mtp", sessions=[initialization]), not spawning)
                conflict = dict(initialization, denied_bytes=4096)
                runtime_status(dict(closed, mode="mtp", sessions=[conflict]), False)
                premature = dict(failed, failure=stage, failure_code="worker_execution_failed")
                runtime_status(dict(closed, mode="mtp", sessions=[premature]), False)
                write = dict(failed, failure=stage, failure_code="worker_write")
                runtime_status(dict(closed, mode="mtp", sessions=[write]), False)

            # Both EOF and an explicit failure consult the device ledger before choosing the error code.
            for code in ("worker_exit", "worker_execution_failed", "device_memory_limit"):
                for denied in (0, 4096):
                    diagnostic = dict(failed, failure="decode", command="select", batch_width=1,
                                      failure_code=code, denied_bytes=denied)
                    runtime_status(dict(closed, sessions=[diagnostic]), bool(denied) == (code == "device_memory_limit"))
            for stage in ("loading", "recovering", "warming"):
                for attempts in (0, 1, 2):
                    diagnostic = dict(failed, failure=stage, recovery_attempts=attempts,
                                      recovery_stage="warming" if attempts else "",
                                      recovery_reason="worker_exit" if attempts else "")
                    runtime_status(dict(closed, sessions=[diagnostic]), stage != "loading" or not attempts)
            # Admission clears progress before the first spawn. A retry may retain a warmup command.
            for command, width in (("", 0), ("consume_prefix", 8), ("select", 1), ("verify_adaptive", 8)):
                diagnostic = dict(failed, failure="loading", command=command, batch_width=width)
                runtime_status(dict(closed, mode="mtp", sessions=[diagnostic]), not command)
                retry = dict(diagnostic, failure="recovering", recovery_attempts=1,
                             recovery_stage="warming", recovery_reason="worker_exit")
                runtime_status(dict(closed, mode="mtp", sessions=[retry]), True)
                no_retry = dict(diagnostic, failure="recovering")
                runtime_status(dict(closed, mode="mtp", sessions=[no_retry]), not command)
                for stage, count in (("loading", 1), ("recovering", 2)):
                    spawn = dict(retry, recovery_stage=stage, recovery_reason="spawn", recovery_attempts=count)
                    runtime_status(dict(closed, mode="mtp", sessions=[spawn]), not command)

            # Cancellation during the first backoff retains its cause but no new attempt.
            for code in ("cancelled", "service_timeout"):
                for reason, stage in (("spawn", "loading"), ("worker_exit", "warming"), ("worker_timeout", "warming")):
                    first = dict(failed, failure="recovering", failure_code=code, recovery_attempts=0,
                                 recovery_stage=stage, recovery_reason=reason)
                    runtime_status(dict(closed, sessions=[first]), True)
                    progress = dict(first, command="consume_prefix", batch_width=8)
                    runtime_status(dict(closed, sessions=[progress]), reason != "spawn")
                    runtime_status(dict(closed, sessions=[dict(first, failure="warming")]), False)

            # The ledger is cleared before backoff. A live snapshot can precede that reset.
            for stage in ("loading", "recovering", "warming"):
                diagnostic = dict(failed, failure=stage, denied_bytes=4096)
                runtime_status(dict(closed, sessions=[diagnostic]), stage == "warming")
            backoff = dict(failed, failure="recovering", recovery_attempts=1, recovery_stage="warming",
                           recovery_reason="worker_timeout", denied_bytes=4096)
            runtime_status(dict(closed, sessions=[backoff]), False)
            transition = dict(running, phase="recovering", recovery_stage="warming",
                              recovery_reason="worker_timeout", denied_bytes=4096)
            runtime_status(dict(report, sessions=[transition]), True)

            # An interrupted backoff can retain only the last read error.
            for code in ("worker_exit", "worker_timeout"):
                for reason, stage in (("", ""), ("spawn", "loading"), ("worker_exit", "warming"),
                                      ("worker_timeout", "warming")):
                    event = dict(failed, failure="recovering", failure_code=code, recovery_reason=reason,
                                 recovery_stage=stage, recovery_attempts=int(bool(reason)))
                    runtime_status(dict(closed, sessions=[event]), code == reason)
                    runtime_status(dict(closed, sessions=[dict(event, failure="warming")]), True)

            # Unlike a final failure, a running snapshot can sample the phase before the retry counter.
            racing = dict(running, phase="loading", recovery_stage="loading", recovery_reason="spawn")
            runtime_status(dict(report, sessions=[racing]), True)
            runtime_status(dict(report, sessions=[dict(racing, recovery_attempts=1)]), True)

            # Read errors require a spawned child. The first reply is read in warming.
            for code in ("worker_exit", "worker_timeout", "invalid_worker_reply"):
                for stage in ("loading", "warming"):
                    diagnostic = dict(failed, failure=stage, failure_code=code)
                    runtime_status(dict(closed, sessions=[diagnostic]), stage == "warming")

            # Only a started worker can report a malformed reply or a device denial.
            for stage in ("loading", "recovering", "warming"):
                diagnostic = dict(failed, failure=stage)
                if stage == "recovering":
                    diagnostic.update(recovery_attempts=1, recovery_stage="warming", recovery_reason="worker_exit")
                for code, denied in (("device_memory_limit", 4096), ("invalid_worker_reply", 0)):
                    entry = dict(diagnostic, failure_code=code, denied_bytes=denied)
                    runtime_status(dict(closed, sessions=[entry]), stage == "warming")

            # The second retry replaces the first event before incrementing the counter.
            for base, state in ((report, racing), (report, session), (closed, failed)):
                for stage in ("loading", "recovering"):
                    for attempts in (1, 2):
                        event = dict(state, recovery_attempts=attempts, recovery_stage=stage, recovery_reason="spawn")
                        runtime_status(dict(base, sessions=[event]), attempts == 1 or stage == "recovering")

            # Writes occur only when submitting a request or continuing a worker handshake.
            for stage, command, width, ok in (
                ("ready", "", 0, True), ("pin", "cache.pin", 0, True), ("restore", "cache.resume", 0, False),
                ("vision", "vision.encode", 1, True), ("prefill", "consume_prefix", 8, True),
                ("prefill", "cache.save", 0, True), ("prefill", "select", 1, False),
                ("decode", "select", 1, False), ("verify", "verify_adaptive", 3, False),
            ):
                write = dict(failed, failure=stage, failure_code="worker_write", command=command, batch_width=width)
                runtime_status(dict(closed, mode="mtp", sessions=[write]), ok)

            for code in ("worker_initialization_failed", "worker_recovery_exhausted"):
                decoded = dict(failed, failure="decode", failure_code=code, command="select", batch_width=1,
                               recovery_attempts=2, recovery_stage="warming", recovery_reason="worker_exit")
                runtime_status(dict(closed, sessions=[decoded]), False)
            spawn_failure = dict(failed, failure="recovering", failure_code="worker_recovery_exhausted",
                                 recovery_attempts=2, recovery_stage="recovering", recovery_reason="spawn")
            # Backoff can retain progress, but the last spawn clears it even if that spawn fails.
            for command, width in (("", 0), ("select", 1), ("consume_prefix", 8), ("verify_adaptive", 8)):
                for stage in ("recovering", "warming"):
                    entry = dict(spawn_failure, failure=stage, command=command, batch_width=width)
                    runtime_status(dict(closed, mode="mtp", sessions=[entry]), stage == "warming" or not command)
            runtime_status(dict(closed, sessions=[dict(spawn_failure, recovery_stage="warming_decode")]), False)
            exhausted = dict(failed, failure_code="worker_recovery_exhausted", recovery_attempts=2,
                             recovery_stage="warming_verify", recovery_reason="worker_timeout")
            for valid in (
                dict(running, phase="unloading"),
                dict(running, phase="recovering", recovery_stage="loading", recovery_reason="spawn"),
                dict(session, recovery_attempts=1, recovery_stage="compiling", recovery_reason="worker_exit"),
                dict(pinning, pinned_source="cold"),
                dict(pinning, pinned_source="live", position=4095, pinned_position=4095),
                dict(pinning, pinned_source="ram", pinned_position=2, pinned_bytes=MiB),
                dict(pinning, pinned_source="ssd", pinned_position=4094, pinned_bytes=4 << 30),
            ):
                runtime_status(dict(report, sessions=[valid], device_bytes=2 + valid["device_bytes"]), True)
            runtime_status(dict(closed, mode="mtp", sessions=[exhausted]), True)
            invalid_sessions = [
                exhausted,
                dict(failed, identity=False), dict(failed, identity=""), dict(failed, identity="z" * 64),
                dict(failed, phase="ready"), dict(failed, busy=True), dict(failed, failure="unknown"),
                dict(failed, failure_code=""), dict(failed, failure_code="unknown"),
                dict(session, generation=0), dict(session, failure_code="worker_exit"),
                dict(session, recovery_reason="spawn"), dict(running, phase="unknown"),
                dict(exhausted, recovery_attempts=1, recovery_stage="warming"), dict(exhausted, recovery_stage="decode"),
                dict(exhausted, recovery_stage="warming", recovery_reason="unknown"), dict(exhausted, recovery_stage="warming", recovery_reason=""),
                dict(pinning, pinned_source="unknown"), dict(session, pinned_source="cold"),
                dict(pinning, pinned_position=1), dict(pinning, pinned_source="cold", pinned_position=1),
                dict(pinning, pinned_source="live"), dict(pinning, pinned_source="live", pinned_position=2, pinned_bytes=1),
                dict(pinning, pinned_source="ram", pinned_position=2, pinned_bytes=1),
                dict(pinning, pinned_source="ram", pinned_position=2, pinned_bytes=MiB + 1),
                dict(pinning, pinned_source="ssd", pinned_position=2, pinned_bytes=8),
                dict(pinning, pinned_source="ssd", pinned_position=4096, pinned_bytes=20000),
                dict(pinning, pinned_source="ssd", pinned_position=1, pinned_bytes=(4 << 30) + 1),
                dict(session, expert_hits=-1), dict(session, expert_worker_disk_bytes="0"),
                dict(session, expert_wait_ns=1.5), dict(session, expert_read_bytes=False),
                dict(session, expert_cross_session_hits=1), dict(session, expert_overlap_ns=1),
                dict(session, expert_evictions=1), dict(session, expert_slots=10241),
                dict(session, prefill_row_limit=2049), dict(session, expert_slots=128, prefill_row_limit=17),
                dict(session, expert_slots=128),
                *({k: v for k, v in session.items() if k != key}
                  for key in (*experts, "generation", "identity", "phase", "failure_code", "pinned_source",
                              "recovery_stage", "recovery_reason")),
                dict(session, reserved_bytes=0), dict(session, device_peak_bytes=0),
                dict(session, position=-1), dict(session, position=4097), dict(session, pinned_position=4097),
                dict(session, pinned_bytes=False), dict(session, recovery_attempts=-1),
                dict(session, recovery_attempts=3), dict(session, recovery_attempts=1.5),
                dict(session, recovery_stage=False), dict(session, recovery_reason=[]),
                dict(session, batch_width="1"), dict(session, batch_width=-1), dict(session, batch_width=1),
                dict(session, command="unknown"), dict(session, command="select", batch_width=2),
                dict(session, command="verify_next", batch_width=1), dict(session, command="consume_prefix"),
                dict(session, command="verify_adaptive", batch_width=17),
                dict(session, command="vision.encode", batch_width=4097),
                *({k: v for k, v in session.items() if k != key}
                  for key in ("position", "batch_width", "command", "recovery_attempts")),
                dict(session, slot=8), dict(session, slot=-1), dict(session, slot=0.5),
                dict(session, model=""), dict(session, capacity=0), dict(session, busy=1),
                dict(session, busy=True), dict(session, failure="warming"), dict(session, failure=False),
                dict(session, idle_unload_seconds=None), dict(session, idle_unload_seconds=301),
                dict(session, execution_ms=-1), dict(session, reserved_bytes=-1),
                dict(session, device_bytes=True), dict(session, device_peak_bytes=1.5),
                {k: v for k, v in session.items() if k != "denied_bytes"},
            ]
            for item in invalid_sessions:
                runtime_status(dict(report, sessions=[item], device_bytes=2 + item["device_bytes"]), False)
            for key in media:
                for change in (dict(reserved_bytes=0), dict(device_peak_bytes=0)):
                    runtime_status(dict(report, media=dict(media, **{key: dict(resources, **change)})), False)
            for count in (2, 9):
                runtime_status(dict(report, sessions=[session] * count, device_bytes=2 + count,
                                    device_limit_bytes=4 + count), False)
            for malformed in (None, {}, dict(balanced, sessions=[None]), dict(balanced, sessions=[{}]),
                              dict(balanced, media=None), dict(balanced, media=dict(image=resources)),
                              dict(balanced, media=dict(media, image=dict(resources, queue_ms="0"))),
                              dict(balanced, media=dict(media, speech=dict(resources, denied_bytes=-1))),
                              *(dict(balanced, media_models={key: loaded}) for key in bad_media_ids),
                              dict(balanced, media_models={"error": dict(loaded, loaded=1)}),
                              dict(balanced, media_models={"bad": dict(loaded, architecture="")})):
                check_runtime(malformed, False)
            admin.expected = ("ps", "")
            ps({"0": dict(slot, reserved_bytes=0)})
            ps({"0": dict(slot, idle_unload_seconds=0, reserved_bytes=0)})
            ps(b'{"0":null,"0":' + json.dumps(slot).encode() + b'}')
            ps(b'{"0":')
            ps([])
            ps({"0": slot, "1": None})
            for field in ("device_bytes", "reserved_bytes", "idle_unload_seconds", "context"):
                ps({"0": slot, "1": {k: v for k, v in slot.items() if k != field}})
            for key in ("8", "01", "1\n"):
                ps({"0": slot, key: slot})
            for bad in (dict(id="bad\tid"), dict(id=None), dict(device_bytes=False), dict(reserved_bytes=-1),
                        dict(device_bytes=124),
                        dict(idle_unload_seconds=1.5), dict(idle_unload_seconds=-1), dict(idle_unload_seconds=301)):
                ps({"0": slot, "1": dict(slot, **bad)})
            admin.reply = {}
            admin.withdraw = True
            changed = subprocess.run([exe, "ps"], env=env, capture_output=True, timeout=5)
            assert changed.returncode and not changed.stdout and b"control socket changed" in changed.stderr, changed
            saved.rename(control)
        finally:
            admin.shutdown()
            thread.join()
    serve = [exe, "serve", "--cache-ram-mib", "0"]
    control.rename(saved)
    control.symlink_to(saved)
    for args in ([exe, "ps"], [exe, "ps", "--json"], serve):
        rejected = subprocess.run(args, env=env, capture_output=True, timeout=5)
        assert rejected.returncode and b"control socket" in rejected.stderr, rejected
        assert control.is_symlink() and saved.is_socket()
    control.unlink()
    saved.unlink()

    # A listening endpoint must survive startup. Once closed, it is safe to reclaim.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(control))
        listener.listen()
        original = control.stat()
        rejected = subprocess.run(serve, env=env, capture_output=True, timeout=5)
        assert rejected.returncode and b"control socket in use" in rejected.stderr, rejected
        assert os.path.samestat(original, control.stat())

    record.write_text(json.dumps(registration))
    copied = home / "model-copy.json"
    copied.write_text(record.read_text())

    def request(path, status, body=None, auth=True, content_type=None):
        conn = http.client.HTTPConnection(host, timeout=5)
        headers = {"Authorization": "Bearer registry-test"} if auth else {}
        if content_type is not None:
            headers["Content-Type"] = content_type
        try:
            payload = body if isinstance(body, bytes) else json.dumps(body) if body else None
            conn.request("POST" if body else "GET", "/v1/" + path, payload, headers)
            response = conn.getresponse()
            result = json.loads(response.read())
            assert response.status == status, (path, response.status, result)
            return result
        finally:
            conn.close()

    def expect_response(extra, status, param=None, path="responses", *, length=2, auth=True,
                        content_type="application/json"):
        # Withhold the body until the server either accepts the upload or rejects the headers.
        with socket.create_connection(("127.0.0.1", port), timeout=5) as conn, conn.makefile("rb") as stream:
            authorization = "Authorization: Bearer registry-test\r\n" if auth else ""
            headers = (f"POST /v1/{path} HTTP/1.1\r\nHost: {host}\r\n{authorization}"
                       f"Content-Length: {length}\r\nContent-Type: {content_type}\r\n{extra}\r\n\r\n")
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

    def model_headers(authority, status, *fields, param=None, path="models/org%2Ffixture"):
        # HTTPConnection.getresponse skips interim 100 replies. Check the first status line directly.
        with socket.create_connection(("127.0.0.1", port), timeout=5) as conn, conn.makefile("rb") as stream:
            headers = [f"GET /v1/{path} HTTP/1.1", f"Host: {authority}", "Authorization: Bearer registry-test"]
            headers.extend(f"{name}: {value}" for name, value in fields)
            conn.sendall(("\r\n".join(headers) + "\r\n\r\n").encode())
            line = stream.readline()
            assert line.startswith(f"HTTP/1.1 {status} ".encode()), (authority, fields, line)
            response = http.client.parse_headers(stream)
            assert response["X-Request-ID"].startswith("req_")
            data = json.loads(stream.read(int(response["Content-Length"])))
            if param:
                assert data["error"]["param"] == param, data

    def management(args):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(5)
            client.connect(str(control))
            client.sendall(json.dumps(args).encode() + b"\n")
            with client.makefile("rb") as stream:
                return json.loads(stream.readline())

    def wait_ready(server):
        for _ in range(200):
            if control.is_socket():
                try:
                    if management(["ps", ""]) == {}:
                        break
                except (ConnectionRefusedError, FileNotFoundError):
                    pass
            assert server.poll() is None, "startup failed"
            time.sleep(0.05)
        else:
            raise AssertionError("startup timeout")

    # No model or speech worker is needed to validate uploads.
    with subprocess.Popen(serve + ["--speech"], env=env) as server:
        try:
            wait_ready(server)
            speech = dict(model="missing", input="hello")
            # Lookup preserves the supplied ID, including Unicode whitespace.
            for name in ("", " ", "\t", "\u00a0", "\u3000", " apple-speech "):
                status = 404 if name else 400
                for endpoint, key, value in (("speech", "input", "hi"), ("transcriptions", "file", "Zg==")):
                    form = (f'--ks\r\nContent-Disposition: form-data; name=model\r\n\r\n{name}\r\n'
                            f'--ks\r\nContent-Disposition: form-data; name={key}\r\n\r\n{value}\r\n--ks--\r\n')
                    for payload, mime in (({"model": name, key: value}, "application/json"),
                                          (form.encode(), "multipart/form-data; boundary=ks")):
                        error = request("audio/" + endpoint, status, payload, content_type=mime)["error"]
                        assert error["param"] == "model", error
                        assert error["code"] == ("model_not_found" if name else "invalid_request"), error
            # Empty optional fields must reach the same model lookup as an omitted field.
            for text, status in (("", 404), ("words", 400)):
                body = dict(speech, voice="", reference_text=text)
                form = "".join(f'--ks\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
                               for k, v in body.items()) + "--ks--\r\n"
                for payload, mime in ((body, "application/json"), (form.encode(), "multipart/form-data; boundary=ks")):
                    error = request("audio/speech", status, payload, content_type=mime)["error"]
                    assert error["param"] == ("model" if not text else "reference_audio"), error
            for literal in (b"0.499999999999999999", b"2.00000000000000001"):
                body = b'{"model":"missing","input":"hello","speed":' + literal + b'}'
                assert request("audio/speech", 400, body)["error"]["param"] == "speed"
                form = (b'--ks\r\nContent-Disposition: form-data; name=speed\r\n\r\n' + literal +
                        b'\r\n--ks\r\nContent-Disposition: form-data; name=model\r\n\r\nmissing'
                        b'\r\n--ks\r\nContent-Disposition: form-data; name=input\r\n\r\nhello\r\n--ks--\r\n')
                error = request("audio/speech", 400, form, content_type="multipart/form-data; boundary=ks")["error"]
                assert error["param"] == "speed", error
            for reference in ("", "!!!!", "Zh=="):
                error = request("audio/speech", 400, dict(speech, reference_audio=reference))["error"]
                assert error["param"] == "reference_audio", error
            clone = dict(speech, reference_audio="Zg==")
            assert request("audio/speech", 400, dict(clone, voice="vivian"))["error"]["param"] == "voice"
            for mime in (None, "application/json", 'Application/JSON;Charset="utf-8"'):
                request("audio/speech", 404, clone, content_type=mime)
            expect_response("Expect: 100-continue", 400, "multipart boundary", "audio/speech",
                            content_type="multipart/form-data; boundary=ks; boundary=other")
            expect_response("Expect: 100-continue", 400, "multipart boundary", "audio/speech",
                            content_type="multipart/form-data; boundary=ks; name=x; NAME=y")
            for mime in ("application/json; boundary=x; Boundary=y", "text/plain", "application/json-extra", "application/json; charset",
                         'application/json; charset="bad', "application/json; charset=utf-8; key="):
                expect_response("Expect: 100-continue", 400, "Content-Type", "audio/speech", content_type=mime)
        finally:
            server.terminate()
            server.wait(timeout=10)

    # Only the index differs from its registered digest, without a size change.
    snapshot = home.resolve() / "probe"
    snapshot.mkdir()
    for name in required:
        (snapshot / name).write_bytes(b"{}")
    blob = (snapshot / "config.json").rename(snapshot.with_name("blob"))
    (snapshot / "config.json").symlink_to(blob)
    text_request = dict(model=model, input="hi")
    files = [[name, 2, hashlib.sha256(b"{}").hexdigest()] for name in sorted(required)]
    intact = dict(registration, path=str(snapshot), manifest=dict(manifest, files=files))
    index = snapshot / "model.safetensors.index.json"
    for option, value in (("--expert-cache-mib", "432"), ("--memory-mib", "1")):
        with subprocess.Popen(serve + [option, value], env=env) as server:
            try:
                wait_ready(server)
                actual = json.loads(query("ps", "--json", ok=True))
                if option == "--expert-cache-mib":
                    assert actual["reserved_bytes"] == (432 << 20) + aligned_header + 40 * page, actual
                record.write_text(json.dumps(intact))
                index.write_bytes(b"[]")
                error = request("responses", 503, text_request)["error"]
                assert (error["code"], error["message"]) == ("invalid_registration", "artifact identity"), error
                index.write_bytes(b"{}")
                if option == "--memory-mib":
                    assert request("responses", 503, text_request)["error"]["message"] == "memory budget"
            finally:
                server.terminate()
                server.wait(timeout=10)
    record.write_text(json.dumps(registration))

    with subprocess.Popen(serve, env=env) as server:
        try:
            wait_ready(server)
            assert management(["ps", ""]) == {}
            for args in (["unknown", ""], ["ps"], ["ps", "extra"], ["runtime", None],
                         ["clear", "extra"], ["load", ""], ["stop", "a\0b"], ["stop", "missing", "extra"],
                         ["capabilities", 1], [], {}):
                assert management(args) == {"error": "invalid management request"}, args
            assert "sessions" in management(["runtime", ""])
            report = json.loads(query("ps", "--json", ok=True))
            assert report["sessions"] == [] and report["media_models"] == {}
            score = dict(token="x", logprob=0, top_logprobs=[dict(token="x", logprob="tiny")])
            part = dict(type="output_text", text="x", logprobs=[score])
            history = dict(model=model, input=[dict(role="assistant", content=[part])])
            wire = json.dumps(history).encode().replace(b'"tiny"', b"1e-400")
            error = request("responses", 400, wire)["error"]
            assert error["param"] == "input[0].content[0].logprobs[0].top_logprobs[0].logprob", error
            for path, prompt in (("responses", dict(input="hi")),
                                 ("chat/completions", dict(messages=[dict(role="user", content="hi")]))):
                for field, literal in (("temperature", b"-1e-400"), ("temperature", b"2.00000000000000001"),
                                       ("top_p", b"1.00000000000000001")):
                    wire = json.dumps(dict(prompt, model=model, **{field: "number"})).encode()
                    error = request(path, 400, wire.replace(b'"number"', literal))["error"]
                    assert error["param"] == field, error
            for path in ("models", "models/org%2Ffixture"):
                model_headers(host, 400, ("Content-Type", "text/plain"), ("content-type", "application/json"),
                              param="Content-Type", path=path)
                model_headers(host, 417, ("Expect", "unsupported"), param="Expect", path=path)
                model_headers(host, 417, ("Expect", "100-continue"), ("expect", "100-continue"),
                              param="Expect", path=path)
            model_headers(host, 404, ("Expect", "unsupported"), param="endpoint", path="unknown")
            model_headers(host, 401, ("Authorization", "Bearer duplicate"), ("Expect", "unsupported"),
                          param="API key")
            for authority in ("localhost:0", "127.0.0.1:65536", "localhost:+1", "localhost:", "localhost:80:80"):
                model_headers(authority, 403, param="host")
            for authority in ("LOCALHOST", "localhost:1", "127.0.0.1:65535"):
                model_headers(authority, 200, ("Expect", "100-Continue"))
            large = 32 * 1024 * 1024 + 1
            expect_response("Expect: 100-continue", 401, "API key", length=large, auth=False)
            expect_response("Expect: 100-continue", 404, "endpoint", "audio/speech", length=large)
            expect_response("Expect: 100-continue", 413, "body", length=large)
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
            for bad in ["%00", "%1F", "%7F", "%C2%80", "%C2%85", "%C2%9F", "%FF", "%C0%80", "%ED%A0%80", "%E4%B8"]:
                assert request("models/" + bad, 400)["error"]["param"] == "model id encoding"
            for valid in ["%C2%A0", "%C3%85", "%25C2%2585"]:
                assert request("models/" + valid, 404)["error"]["code"] == "model_not_found"
            assert request("models/%E4%B8%AD", 404)["error"]["code"] == "model_not_found"
            assert request("models/copy", 401, auth=False)["error"]["code"] == "invalid_api_key"
            assert request("models", 503)["error"]["code"] == "invalid_registration"
            assert request("models/copy", 503)["error"]["code"] == "invalid_registration"
            assert request("models/not-here", 404)["error"]["code"] == "model_not_found"
            assert request("responses", 503, {"model": "copy", "input": "hi"})["error"]["code"] == "invalid_registration"
            # A missing model must not hide errors detected before model lookup.
            for path, key in [("responses", "max_output_tokens"), ("chat/completions", "max_tokens"),
                              ("chat/completions", "max_completion_tokens")]:
                body = {"model": "not-here"}
                if path == "responses":
                    body["input"] = "hi"
                else:
                    body["messages"] = [{"role": "user", "content": "hi"}]
                for value in [2**64 - 1, 2**64, 10**127, -(2**64), 1e30, 131073.5]:
                    error = request(path, 400, {**body, key: value})["error"]
                    code = "context_length_exceeded" if isinstance(value, int) and value > 0 else "invalid_request"
                    assert (error["code"], error["param"]) == (code, key), error
            body = dict(model="not-here", messages=[dict(role="user", content="hi")],
                        max_tokens=2**64, max_completion_tokens=1)
            error = request("chat/completions", 400, body)["error"]
            assert (error["code"], error["param"]) == ("invalid_request", "max_tokens"), error
            for name in ["a\x00b", "a\x85b"]:
                tool = dict(type="function", name="f", parameters=dict(type="object", properties={name: {"type": "string"}}))
                error = request("responses", 400, dict(model="not-here", input="hi", tools=[tool]))["error"]
                assert error["param"] == error["message"] == "tools[0].parameters.properties." + name, error
            for path, key, role, part, field in [
                ("responses", "input", "user", dict(type="text", text="hi"), "type"),
                ("responses", "input", "user", dict(type="input_text", text="hi", extra=None), "extra"),
                ("chat/completions", "messages", "assistant", dict(type="output_text", text="hi"), "type"),
                ("chat/completions", "messages", "user", dict(type="input_text", text="hi"), "type"),
            ]:
                body = {"model": "not-here", key: [dict(role=role, content=[part])]}
                error = request(path, 400, body)["error"]
                assert error["param"] == f"{key}[0].content[0].{field}", error
            body = dict(model="not-here", input=[dict(role="user", type=None, content="hi")])
            assert request("responses", 400, body)["error"]["param"] == "input[0].type"
            body = dict(model="not-here", messages=[dict(role="assistant", content=None),
                        dict(role="user", content=[dict(type="text", text="hi")])], max_tokens=None)
            request("chat/completions", 404, body)
            for marker in ("vision_start", "vision_end", "vision_pad", "image_pad", "video_pad"):
                text = f"prefix<|{marker}|>suffix"
                error = request("responses", 400, dict(model="not-here", input=text))["error"]
                assert error["param"] == "input", error
                for path, key, kind in [("responses", "input", "input_text"), ("chat/completions", "messages", "text")]:
                    parts = [dict(type=kind, text=text[:10]), dict(type=kind, text=text[10:])]
                    body = {"model": "not-here", key: [dict(role="user", content=parts)]}
                    assert request(path, 400, body)["error"]["param"] == f"{key}[0].content[1].text"
            request("responses", 404, dict(model="not-here", input="<|image_pad| and <|im_end|>"))
            part = {"type": "input_text", "text": "hi", "unexpected\x00field": 1}
            error = request("responses", 400, dict(model="not-here", input=[dict(role="user", content=[part])]))["error"]
            assert error["param"] == "input[0].content[0].unexpected\x00field", error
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
            gguf = dict(descriptor, format="gguf-v3", bits=0, group_size=0, metal_graph=False,
                        mtp=False, dflash2_backend=False)
            single = dict(registration, bits="GGUF", descriptor=gguf, path=str(home / "model.gguf"),
                          manifest=dict(manifest, files=inventory("model.gguf")))
            bf16 = dict(descriptor, bits=16, group_size=0, metal_graph=False, dflash2_backend=False)
            compat = dict(manifest, files=inventory(*weights, "tokenizer-compat/tokenizer.json"))
            draft = dict(manifest, draft=inventory("dflash2/config.json", "dflash2/model.safetensors"),
                         draft_root=str(home / "draft"))
            for valid in (single, dict(registration, bits=16, descriptor=bf16),
                          dict(registration, manifest=compat), dict(registration, manifest=draft),
                          *(dict(registration, bits=bits, descriptor=dict(descriptor, bits=bits, group_size=group))
                            for bits, group in ((4, 32), (5, 64), (6, 128), (8, 64)))):
                record.write_text(json.dumps(valid))
                assert request("models/" + model, 200) == item
                assert request("models", 200)["data"] == [item]
            for damaged in (
                *({k: v for k, v in registration.items() if k != key} for key in registration if key != "id"),
                dict(registration, created=False), dict(registration, bits=False), dict(registration, bits=8),
                dict(registration, context=-1), dict(registration, context=131073),
                dict(registration, path=False), dict(registration, path="/tmp\0bad"),
                *(dict(registration, revision=value) for value in bad_revisions),
                dict(registration, descriptor=[]), dict(registration, descriptor=dict(descriptor, context=1024)),
                dict(registration, descriptor=dict(descriptor, mtp=1)), dict(registration, manifest=False),
                *(dict(registration, descriptor=dict(descriptor, **{key: 1}))
                  for key in ("layers", "hidden", "vocabulary", "group_size")),
                dict(registration, descriptor=dict(descriptor, context=65536)),
                dict(registration, descriptor=dict(descriptor, metal_graph=False)),
                dict(registration, descriptor=dict(descriptor, dflash2_backend=False)),
                dict(registration, descriptor=dict(descriptor, group_size=0)),
                dict(registration, bits=7, descriptor=dict(descriptor, bits=7)),
                dict(registration, bits=16, descriptor=dict(bf16, metal_graph=True)),
                dict(registration, bits=16, descriptor=dict(bf16, group_size=64)),
                dict(single, descriptor=dict(gguf, mtp=True)), dict(single, manifest=manifest),
                dict(single, path=str(home / "other.gguf")),
                *(dict(registration, manifest=dict(manifest, files=inventory(*(n for n in required if n != missing))))
                  for missing in required),
                *(dict(registration, manifest=dict(manifest, files=inventory(*required, extra)))
                  for extra in ("a/b/c.json", "bad/config.json", "a.bin", "dflash2/config.json")),
                dict(registration, manifest=dict(draft, draft=inventory("dflash2/sub/config.json"))),
                dict(registration, manifest=dict(compat, files=inventory(*weights, "tokenizer-compat/tokenizer.json",
                                                                          "tiktoken.model"))),
                dict(registration, manifest=dict(manifest, files=[["config.json", 0, "a" * 64], *manifest["files"][1:]])),
                dict(registration, manifest=dict(manifest, files=[])),
                dict(registration, manifest=dict(manifest, files=[["../config.json", 2, "a" * 64]])),
                dict(registration, manifest=dict(manifest, files=[["config.json", 2, "bad"]])),
            ):
                record.write_text(json.dumps(damaged))
                for path, body in (("models", None), ("models/" + model, None),
                                   ("responses", dict(model=model, input="hi")),
                                   ("chat/completions", dict(model=model, messages=[dict(role="user", content="hi")]))):
                    assert request(path, 503, body)["error"]["code"] == "invalid_registration", (path, damaged)
            # Metadata queries do not require a local snapshot. Generation and load do.
            image = dict(type="input_image", image_url="data:image/png;base64,iVBORw0KGgo=")
            for absent in (registration, single):
                record.write_text(json.dumps(absent))
                assert request("models/" + model, 200) == item
                for path, body in (("responses", dict(model=model, input="hi")),
                                   ("responses", dict(model=model, input=[dict(role="user", content=[image])])),
                                   ("chat/completions", dict(model=model, messages=[dict(role="user", content="hi")]))):
                    assert request(path, 503, body)["error"]["code"] == "invalid_registration"
                assert "error" in management(["load", model])
            record.write_text(json.dumps(registration))
            # The inventory is structurally valid, but its digests disagree with the files on disk.
            snapshot = snapshot.rename(registration["path"])
            assert request("models/" + model, 200) == item
            # Only the root is pinned. Links to individual HF blobs are legitimate.
            alias = snapshot.with_name("alias")
            alias.symlink_to(snapshot)
            for path in (str(alias), str(snapshot) + "/."):
                record.write_text(json.dumps(dict(registration, path=path)))
                assert request("models/" + model, 200) == item
                error = request("responses", 503, text_request)["error"]
                assert (error["code"], error["message"]) == ("invalid_registration", "registered checkpoint changed"), error
            record.write_text(json.dumps(registration))
            # All sizes match. Digest failure must take precedence over unsupported vision.
            visual = dict(model=model, input=[dict(role="user", content=[image])])
            chat_image = dict(type="image_url", image_url=dict(url=image["image_url"]))
            chat = dict(model=model, messages=[dict(role="user", content=[chat_image])])
            for endpoint, body in (("responses", visual), ("chat/completions", chat)):
                error = request(endpoint, 503, body)["error"]
                assert error["code"] == "invalid_registration" and error["message"] == "artifact identity", error
            shard = snapshot / "model-01.safetensors"
            shard.unlink()
            assert request("responses", 503, visual)["error"]["code"] == "invalid_registration"
            shard.write_bytes(b"x")
            assert request("responses", 503, visual)["error"]["code"] == "invalid_registration"
            shard.write_bytes(b"{}")
            error = request("responses", 503, dict(model=model, input="hi"))["error"]
            assert error["code"] == "invalid_registration" and error["message"] == "artifact identity", error
            # Both protocols must drain against the same deadline, even with partial input.
            with socket.create_connection(("127.0.0.1", port), timeout=8) as upload, \
                    socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as admin_client:
                admin_client.connect(str(control))
                admin_client.sendall(b'["ps",')
                assert management(["ps", ""]) == {}
                control.rename(saved)
                control.write_text("keep")
                upload.sendall((f"POST /v1/responses HTTP/1.1\r\nHost: {host}\r\n"
                                "Authorization: Bearer registry-test\r\nContent-Length: 10\r\n"
                                "Expect: 100-continue\r\n\r\n").encode())
                stream = upload.makefile("rb")
                assert stream.readline().startswith(b"HTTP/1.1 100 ") and stream.readline() == b"\r\n"
                upload.sendall(b"{")
                server.terminate()
                assert stream.readline().startswith(b"HTTP/1.1 503 ")
                headers = http.client.parse_headers(stream)
                assert json.loads(stream.read(int(headers["Content-Length"])))["error"]["code"] == "shutdown"
                assert server.wait(timeout=2) == 0
                stream.close()
        finally:
            server.terminate()
            server.wait(timeout=10)
        assert control.read_text() == "keep"
print("Model registration checks passed")
