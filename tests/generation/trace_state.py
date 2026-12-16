"""Compare committed state at every selection using the Qwen4 oQ4e MTP snapshot."""
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile

exe = pathlib.Path(sys.argv[1]).resolve() / "kernstride"
model = sys.argv[2]


def generate(root, name, *flags):
    out = root / name
    subprocess.run([exe, "bench", model, "--capacity", "256", "--max-tokens", "6",
                    "--prompt", "Count from 1 to 20", "--output", out, *flags],
                   check=True, timeout=300, stdout=subprocess.DEVNULL)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["math_profile"] == "qwen4-affine-bf16-v1"
    assert manifest["gdn_state_dtype"] == "f32"
    if "--trace" not in flags:
        assert not list(out.glob("step-*"))
        return manifest, []
    states = []
    for i in range(manifest["selected_count"]):
        step = out / f"step-{i}"
        assert (step / "logits.f32").stat().st_size == 248320 * 4
        meta = json.loads((step / "state.json").read_text())
        pos = len(manifest["prompt_ids"]) + i
        assert meta["position"] == pos
        state = {}
        with (step / "state.bin").open("rb") as data:
            for block in meta["arrays"]:
                label = block["name"]
                assert label not in state and block["offset"] == data.tell()
                raw = data.read(block["bytes"])
                assert len(raw) == block["bytes"] > 0
                if label.endswith("GDN recurrent state"):
                    assert len(raw) == 4096 * 128 * 4 and block["dtype"] == "f32"
                if label.endswith(("QSA key cache", "QSA value cache")):
                    assert len(raw) == pos * 512 * 2 and block["dtype"] == "bf16"
                state[label] = hashlib.sha256(raw).digest()
            assert not data.read(1)
        assert len([k for k in state if k.endswith("GDN recurrent state")]) == 30
        assert "blk.1.PLE ring" in state and "blk.3.QSA key cache" in state
        states.append(state)
    return manifest, states


with tempfile.TemporaryDirectory() as work:
    root = pathlib.Path(work)
    native, baseline = generate(root, "native", "--trace")
    mtp, actual = generate(root, "mtp", "--trace", "--mtp")
    assert mtp["mtp"]["accepted"] > 0 and mtp["selected_ids"] == native["selected_ids"]
    for i, (a, b) in enumerate(zip(baseline, actual, strict=True)):
        differences = [k for k in a if not k.endswith("bank") and a[k] != b.get(k)]
        assert not differences, (i, differences)
    plain, _ = generate(root, "plain")
    assert plain["selected_ids"] == native["selected_ids"]
    print("Native and MTP committed state matches at", len(actual), "selections")
