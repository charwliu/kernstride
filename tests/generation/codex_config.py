"""Verify offline Codex profile publication without starting Codex or loading weights."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib

exe = Path(sys.argv[1]).resolve() / "kernstride"
with tempfile.TemporaryDirectory() as directory:
    home = Path(directory)
    root = home / 'Codex "test" 目录'
    root.mkdir()
    key = "fixture-secret"
    env = dict(os.environ, CODEX_HOME=str(root), KERNSTRIDE_HOME=str(home),
               KERNSTRIDE_HOST="127.0.0.1:11435", KERNSTRIDE_API_KEY=key)
    profile = root / "kernstride.config.toml"
    existing = {root / name: b"keep" for name in ("config.toml", "auth.json", "other.config.toml")}
    for file, data in existing.items():
        file.write_bytes(data)
    record = home / "model-test.json"

    def register(context):
        record.write_text(json.dumps({"id": "test", "context": context, "created": 1}))

    def launch(*args, error=None):
        result = subprocess.run([exe, "launch", "codex", "--config", *args], env=env,
                                capture_output=True, timeout=5)
        assert key.encode() not in result.stdout + result.stderr, result
        if error:
            assert result.returncode == 1 and not result.stdout and error.encode() in result.stderr, result
        else:
            assert not result.returncode and result.stdout.decode().strip() == str(profile), result

    register(4096)
    launch("--model", "test")
    original = profile.read_bytes()
    config = tomllib.loads(original.decode())
    provider = config["model_providers"]["kernstride"]
    assert provider["env_key"] == "KERNSTRIDE_API_KEY" and provider["base_url"] == "http://127.0.0.1:11435/v1"
    assert "model_context_window" not in config and "model_auto_compact_token_limit" not in config
    catalog = Path(config["model_catalog_json"])
    assert catalog.is_absolute() and catalog.parent == root
    payload = catalog.read_bytes()
    entry, = json.loads(payload)["models"]
    assert entry["slug"] == "test" and entry["input_modalities"] == ["text"] and "context_window" not in entry
    assert key.encode() not in original + payload
    launch()
    assert profile.read_bytes() == original
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(error="Codex profile busy")
        assert profile.read_bytes() == original and catalog.read_bytes() == payload
    finally:
        os.close(fd)
    for args in [("--model", ""), ("--model", "test", "--model", "test"), ("--config",), ("--", "exec")]:
        launch(*args, error="argument")
    for context in (0, -1, 1.5, 131073, None, "4096", True):
        register(context)
        launch("--model", "test", error="model context")
    register(4096)
    assert profile.read_bytes() == original and catalog.read_bytes() == payload
    for target, label in [(catalog, "catalog"), (profile, "profile")]:
        saved = target.read_bytes()
        target.write_bytes(b"unmanaged")
        launch(error="unmanaged " + label)
        assert target.read_bytes() == b"unmanaged"
        target.unlink()
        target.symlink_to(root / "config.toml")
        launch(error="unmanaged " + label)
        assert target.is_symlink()
        target.unlink()
        os.mkfifo(target)
        launch(error="unmanaged " + label)
        assert target.is_fifo()
        target.unlink()
        target.write_bytes(saved)
    assert all(file.read_bytes() == data for file, data in existing.items())
    assert not list(root.glob(".tmp-*"))
    env["HOME"] = str(home)
    env["CODEX_HOME"] = ""
    env.pop("KERNSTRIDE_API_KEY")
    profile = home / ".codex" / "kernstride.config.toml"
    launch("--model", "test")
    assert "env_key" not in tomllib.loads(profile.read_text())["model_providers"]["kernstride"]
print("Offline Codex profile checks passed")
