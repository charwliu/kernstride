"""Check the effective affine formats of the two Qwen4 visual matrix profiles."""
import json
from pathlib import Path
import sys


def unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate field {name}")
        result[name] = value
    return result


def check_profile(config, names, bits):
    modules = {key.removesuffix(".scales") for key in names
               if key.startswith("language_model.") and key.endswith(".scales")}
    if "language_model.lm_head" not in modules or not any(".mlp.switch_mlp." in m for m in modules):
        raise ValueError("missing quantized language head or routed experts")
    descriptors = [config[k] for k in ("quantization", "quantization_config") if k in config]
    if not descriptors:
        raise ValueError("missing affine configuration")
    # Resolve per-module overrides as the MLX loader does. The native loader
    # separately checks layer coverage, packed shapes and scale storage.
    for quant in descriptors:
        # The service also selects the image detail profile from the base width.
        if not isinstance(quant, dict) or type(quant.get("bits")) is not int or quant["bits"] != bits:
            raise ValueError(f"expected {bits}-bit base quantization")
        for name in sorted(modules):
            width, group = 8, 64
            if ".mlp.switch_mlp." in name:
                width = bits
            elif ".mlp.shared_expert." in name:
                group = 128
            elif ".ngram_embedding.shards." in name:
                width, group = bits, 32
            elif name == "language_model.lm_head" and bits == 4:
                width = 6
            spec = quant.get(name, quant)
            if (not isinstance(spec, dict) or type(spec.get("bits")) is not int or
                    type(spec.get("group_size")) is not int or
                    (spec["bits"], spec["group_size"], spec.get("mode", "affine")) != (width, group, "affine")):
                raise ValueError(f"expected AF{width}G{group} for {name}")


def check_model(root, bits):
    config = json.loads((root / "config.json").read_text(), object_pairs_hook=unique)
    index = root / "model.safetensors.index.json"
    names = json.loads(index.read_text(), object_pairs_hook=unique)["weight_map"]
    check_profile(config, names, bits)


if __name__ == "__main__":
    for model, bits in zip(sys.argv[1:], (4, 8), strict=True):
        check_model(Path(model), bits)
