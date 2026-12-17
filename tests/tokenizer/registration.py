"""Exercise local create/show with a quantized Qwen4 snapshot and the official compat vocabulary."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


build, source, official = map(Path, sys.argv[1:])
with tempfile.TemporaryDirectory() as directory:
    home = Path(directory)
    root = home / "snapshot"
    root.mkdir()
    for file in source.iterdir():
        if file.name not in {"tokenizer_config.json", "tiktoken.model", "tokenizer-compat", "model_index.json"}:
            (root / file.name).symlink_to(file.resolve())
    (root / "model_index.json").write_text("{}")
    compat = root / "tokenizer-compat/tokenizer.json"
    compat.parent.mkdir()
    compat.write_bytes((official / "tokenizer-compat/tokenizer.json").read_bytes())
    vocab = root / "tiktoken.model"
    data = (source / vocab.name).read_bytes()
    vocab.write_bytes(data)
    config = root / "tokenizer_config.json"
    original = (source / config.name).read_bytes()
    config.write_bytes(original)
    modelfile = home / "Modelfile"
    modelfile.write_text(f'FROM "{root}"\n')
    record = home / "model-test.json"

    def cli(*args):
        return subprocess.run([build / "kernstride", *args], capture_output=True, text=True, timeout=180,
                              env=dict(os.environ, KERNSTRIDE_HOME=directory))

    def show(expected):
        result = cli("show", "test")
        assert result.returncode == 0 and f"\tvisual={expected}\t" in result.stdout, result

    create = ("create", "test", "-f", modelfile)
    result = cli(*create)
    assert result.returncode == 0, result
    registered = record.read_bytes()
    manifest = json.loads(registered)["manifest"]
    assert any(row[0] == "tokenizer-compat/tokenizer.json" for row in manifest["files"])
    if (source / "dflash2/model.safetensors").exists():
        assert any(row[0] == "dflash2/model.safetensors" for row in manifest["draft"])
    show("true")
    for key in ("bits", "hidden", "both"):
        altered = json.loads(registered)
        if key != "hidden":
            altered["bits"] = 64
        if key != "bits":
            altered["descriptor"]["hidden"] = 8
        record.write_text(json.dumps(altered))
        for args in [("show", "test"), ("list",), ("ls",)]:
            result = cli(*args)
            assert result.returncode == 1 and not result.stdout and result.stderr.strip() == "invalid model registration", result
    record.write_bytes(registered)

    def reject(case):
        result = cli(*create)
        assert result.returncode == 1 and result.stderr.strip() == "invalid tokenizer", (case, result)
        assert record.read_bytes() == registered, case
        show("false")

    # Same bytes on disk in a different order still form a usable rank table.
    # A successful tokenizer load alone must not attest the registered snapshot.
    lines = data.splitlines(keepends=True)
    lines[0], lines[1] = lines[1], lines[0]
    changed = b"".join(lines)
    assert len(changed) == len(data) and changed != data
    vocab.write_bytes(changed)
    subprocess.run([build / "ks_qwen_tokenizer_tests", "--qwen4", root], check=True, timeout=60)
    show("false")
    vocab.write_bytes(data)

    invalid = json.loads(original)
    tokens = invalid["added_tokens_decoder"]
    tokens["248056"], tokens["248057"] = tokens["248057"], tokens["248056"]
    config.write_text(json.dumps(invalid))
    reject("swapped media tokens")
    config.write_bytes(original)
    vocab.write_bytes(data.replace(b" ", b"==== ", 1))
    reject("excess base64 padding")
    vocab.write_bytes(data.replace(b" ", b" 0", 1))
    reject("leading zero rank")
    vocab.unlink()
    config.unlink()

    table = json.loads((official / "tokenizer-compat/tokenizer.json").read_bytes())
    compat.write_text(json.dumps(table, ensure_ascii=False))
    subprocess.run([build / "ks_qwen_tokenizer_tests", "--qwen4", root], check=True, timeout=60)
    vocab.mkdir()
    reject("directory instead of root vocabulary")
    vocab.rmdir()
    vocab.symlink_to("missing.model")
    reject("dangling root vocabulary")
    vocab.unlink()
    rules = table["model"]["merges"]
    for section, key, value in [
        ("model", "merges", []), ("model", "merges", False),
        ("model", "merges", rules[1::-1] + rules[2:]),
        ("model", "merges", [rules[0]] + rules[:-1]),
        ("model", "dropout", 0.5), ("model", "end_of_word_suffix", "</w>"),
        ("model", "continuing_subword_prefix", "##"), ("model", "unk_token", "<unk>"),
        ("model", "fuse_unk", True), ("decoder", "add_prefix_space", True),
        (None, "post_processor", {"type": "TemplateProcessing"}),
        (None, "truncation", {"max_length": 1}), (None, "padding", {"pad_id": 0}),
    ]:
        target = table[section] if section else table
        saved = target[key]
        target[key] = value
        compat.write_text(json.dumps(table, ensure_ascii=False))
        reject(key)
        target[key] = saved
print("Qwen4 tokenizer registration and capability checks passed")
