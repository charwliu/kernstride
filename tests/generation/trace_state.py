"""Compare committed state at every selection using the Qwen4 oQ4e MTP snapshot."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

from audit_logits import row_identity
from compare_qwen4_oq4e import VOCABULARY, check_trace

PROMPT = "Count from 1 to 20"
CAPACITY = 256
LIMIT = 6


def layout(position, mtp):
    # This short BF16 run never allocates the sparse index. MTP also has draft KV.
    blocks = {"blk.1.PLE ring": ("f32", 9 * 8192 * 4)}
    if mtp:
        blocks["MTP previous residual"] = ("f32", 8192 * 4)
    else:
        blocks["GDN fixed bank"] = ("u32", 32 * 4)
    for i in range(41 if mtp else 40):
        prefix = f"blk.{i}."
        if i % 4 == 3 or i == 40:
            for kind in ("key", "value"):
                blocks[prefix + f"QSA {kind} cache"] = ("bf16", position * 512 * 2)
        else:
            if mtp:
                blocks[prefix + "GDN active bank"] = ("u32", 32 * 4)
            blocks[prefix + "GDN convolution history"] = ("f32", 8192 * 3 * 4)
            blocks[prefix + "GDN recurrent state"] = ("f32", 32 * 128 * 128 * 4)
    return blocks


def valid_values(raw, dtype):
    view = memoryview(raw)
    if dtype == "u32":
        return max(view.cast("I")) <= 1
    if dtype == "bf16":
        return all(x & 0x7f80 != 0x7f80 for x in view.cast("H"))
    return all(map(math.isfinite, view.cast("f")))


def read_state(step, position, mtp, selected):
    meta = json.loads((step / "state.json").read_text())
    if type(meta["position"]) is not int or meta["position"] != position:
        raise ValueError(f"Wrong position at {step}")
    with (step / "logits.f32").open("rb") as stream:
        digest, top = row_identity(stream.read(VOCABULARY * 4 + 1))
    if top != selected:
        raise ValueError(f"Logits disagree with selection at {step}")
    state = {"logits": digest}
    remaining = layout(position, mtp)
    with (step / "state.bin").open("rb") as data:
        for block in meta["arrays"]:
            label = block["name"]
            dtype, size = block["dtype"], block["bytes"]
            if (type(size) is not int or remaining.pop(label, None) != (dtype, size)
                    or type(block["offset"]) is not int or block["offset"] != data.tell()):
                raise ValueError(f"Invalid state descriptor at {step}: {label}")
            raw = data.read(size)
            if len(raw) != size or not valid_values(raw, dtype):
                raise ValueError(f"Invalid state data at {step}: {label}")
            # Bank selectors describe physical storage. Recurrent data is already gathered.
            if dtype != "u32" and not label.startswith(("MTP ", "blk.40.")):
                state[label] = hashlib.sha256(raw).digest()
        if remaining or data.read(1):
            raise ValueError(f"Missing blocks or trailing state at {step}: {list(remaining)}")
    return state


def validate(out, model, mtp=False, trace=True):
    m = json.loads((out / "manifest.json").read_text())
    check_trace(m, model, PROMPT, CAPACITY, LIMIT, mtp=mtp, trace=trace)
    if m["math_profile"] != "qwen4-affine-bf16-v1" or m["gdn_state_dtype"] != "f32":
        raise ValueError("Wrong trace math profile")
    if mtp:
        stats = m["mtp"]
        counts = [stats[k] for k in ("accepted", "rejected", "proposed")]
        if (any(type(x) is not int or x < 0 for x in counts) or not counts[0]
                or sum(counts[:2]) != counts[2] or counts[2] >= m["selected_count"]):
            raise ValueError("Invalid MTP pair coverage")
    steps = [out / f"step-{i}" for i in range(m["selected_count"])] if trace else []
    if set(out.glob("step-*")) != set(steps):
        raise ValueError(f"Wrong trace step inventory in {out}")
    history = {k: m[k] for k in ("prompt_ids", "selected_ids", "emitted_ids", "eog_ids", "stop_reason")}
    states = [read_state(step, len(m["prompt_ids"]) + i, mtp, m["selected_ids"][i])
              for i, step in enumerate(steps)]
    return history, states


def main(build, model):
    exe = Path(build).resolve() / "kernstride"
    with tempfile.TemporaryDirectory() as work:
        def generate(name, *flags):
            out = Path(work) / name
            subprocess.run([exe, "bench", model, "--capacity", str(CAPACITY), "--max-tokens", str(LIMIT),
                            "--prompt", PROMPT, "--output", out, *flags],
                           check=True, timeout=300, stdout=subprocess.DEVNULL)
            return validate(out, model, "--mtp" in flags, "--trace" in flags)

        native, baseline = generate("native", "--trace")
        mtp, actual = generate("mtp", "--trace", "--mtp")
        plain, _ = generate("plain")
        if not native == mtp == plain:
            raise ValueError("Native, MTP and plain histories differ")
        for i, (a, b) in enumerate(zip(baseline, actual, strict=True)):
            if a != b:
                raise ValueError(f"Selection {i + 1} differs: {[k for k in a.keys() | b.keys() if a.get(k) != b.get(k)]}")
        print("Native and MTP committed state matches at", len(actual), "selections")


if __name__ == "__main__":
    main(*sys.argv[1:])
