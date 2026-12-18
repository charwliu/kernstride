"""Run serially against a local Qwen-Image-2.1 snapshot. No Python ML dependencies."""
import argparse
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import tempfile
import time

from image21_checks import manifest, png_bytes


def validate(directory, width, height, channels, steps, *, q4, snapshot=None, **request):
    report = json.loads((directory / "manifest.json").read_text())
    # Unlike the isolated benchmark, this CLI smoke test inherits user switches.
    direct = any(os.getenv(k) == "1" for k in ("KS_IMAGE_DIRECT", "KS_IMAGE_CALIBRATE"))
    prefetch = os.getenv("KS_IMAGE_COPY_WEIGHTS") != "1" and os.getenv("KS_IMAGE_VAE_PREFETCH") != "0"
    identity, _ = manifest(report, q4=q4, size=width, height=height, steps=steps, direct=direct, prefetch=prefetch,
                           rgba=channels == 4, **request)
    if snapshot is not None and identity != snapshot:
        raise ValueError("Snapshot changed during generation")
    png_bytes(directory, width, height, channels)
    return report


def replay(original, folder, q4):
    report = validate(folder, 128, 160, 3, 2, q4=q4, snapshot=original["snapshot_id"], seed=92, noise="f32")
    if report["condition_tokens"] != original["condition_tokens"] or report["sigmas"] != original["sigmas"]:
        raise ValueError("Replay condition or explicit schedule changed")


def test_config(cli, model, root):
    # Copy only metadata. A supported configuration must reach the missing weights index.
    snapshot = root / "config"
    processor = "processor/preprocessor_config.json"
    encoder = "text_encoder/config.json"
    dit = "transformer/config.json"
    vae = "vae/config.json"
    scheduler = "scheduler/scheduler_config.json"
    tokens = "processor/added_tokens.json"
    for name in ("model_index.json", tokens, processor, encoder, dit, vae, scheduler):
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((model / name).read_bytes())

    packer = cli.with_name("ks_pack_image21")
    mlx = json.loads((snapshot / dit).read_bytes()).get("mlx_format")
    mode = "--check-mlx" if mlx else "--check-bf16"

    def check(expected, field):
        output = root / "unexpected"
        result = subprocess.run([cli, "image", "generate", snapshot, "--prompt", "x", "--output", output],
                                capture_output=True, timeout=30)
        assert result.returncode == 1 and expected in result.stderr, (field, result.stderr)
        assert not output.exists()
        if packer.exists():
            result = subprocess.run([packer, mode, snapshot], capture_output=True, timeout=30)
            assert result.returncode == 1 and expected in result.stderr, (field, result.stderr)

    index = b"model.safetensors.index.json"
    check(index, "control")
    if packer.exists():
        manifest = snapshot / "model_index.json"
        manifest.unlink()
        result = subprocess.run([packer, mode, snapshot], capture_output=True, timeout=30)
        assert result.returncode == 1 and b"model_index.json" in result.stderr, result.stderr
        manifest.write_bytes((model / "model_index.json").read_bytes())

    # Both front ends must reject contradictory precision declarations before
    # choosing an index, even in a metadata-only snapshot.
    quantization = {"bits": 4, "group_size": 64, "mode": "affine"}
    for name in (encoder, dit, vae):
        path = snapshot / name
        original = path.read_bytes()
        obj = json.loads(original)
        if name == vae:
            obj["quantization"] = quantization
            expected = b"Unexpected VAE quantization"
        elif mlx:
            del obj["quantization"]
            expected = b"Missing JSON key: quantization"
        else:
            obj["quantization"] = quantization
            expected = b"Unexpected BF16 quantization"
        path.write_text(json.dumps(obj))
        check(expected, name)
        if packer.exists():
            dest = root / "unexpected-packed"
            result = subprocess.run([packer, snapshot, dest], capture_output=True, timeout=30)
            assert result.returncode == 1 and expected in result.stderr, (name, result.stderr)
            assert not dest.exists()
        path.write_bytes(original)

    def change(name, fields, value, expected):
        path = snapshot / name
        original = path.read_bytes()
        for field in fields.split():
            obj = json.loads(original)
            target = obj
            *parents, key = field.split(".")
            for part in parents:
                target = target[part]
            old = target[key]
            target[key] = value
            raw = json.dumps(obj)
            if value == "fraction":
                # Keep the low digits that a Python float would round away.
                raw = raw.replace('"fraction"', str(old) + ".000000000000000001")
            path.write_text(raw)
            check(expected, (name, field))
        path.write_bytes(original)

    integer = b"Expected exact uint64 JSON integer"
    for name, field in [(tokens, "<|im_start|>"), (processor, "patch_size"), (encoder, "image_token_id"),
                        (encoder, "text_config.head_dim vision_config.depth"), (dit, "num_layers"),
                        (vae, "z_dim"), (scheduler, "num_train_timesteps")]:
        change(name, field, "fraction", integer)
    change(dit, "num_layers", 32.0, integer)
    change(encoder, "text_config.max_position_embeddings", "fraction", integer)
    if mlx:
        for name in (encoder, dit):
            change(name, "quantization.bits quantization.group_size", "fraction", integer)
    for name, fields in [
        (encoder, "text_config.vocab_size vision_config.in_channels vision_config.intermediate_size "
                  "vision_config.num_position_embeddings vision_config.spatial_merge_size vision_config.temporal_patch_size"),
        (dit, "context_in_dim mlp_ratio"),
        (vae, "num_res_blocks"),
    ]:
        change(name, fields, 0, b"Unsupported image model field")
        change(name, fields, "fraction", integer)
    change(processor, "do_convert_rgb do_rescale do_normalize do_resize", False, b"Required image preprocessing")
    change(processor, "data_format", "channels_last", b"Unsupported image channel")
    change(processor, "rescale_factor", 1.0, b"Unsupported image model field")
    change(encoder, "model_type text_config.model_type vision_config.model_type", "other", b"encoder model type")
    change(encoder, "text_config.rope_scaling.rope_type", "linear", b"encoder RoPE")
    change(encoder, "text_config.rope_scaling.mrope_interleaved", False, b"encoder RoPE")
    change(encoder, "text_config.max_position_embeddings", 8191, b"Insufficient encoder context")
    change(encoder, "text_config.max_position_embeddings", 8192, index)
    change(encoder, "text_config.rope_theta", 5000000.0, index)
    change(vae, "is_residual", False, b"residual image VAE")
    change(scheduler, "shift", 2.0, index)
    change(vae, "dropout", 0.1, index)


def test(cli, model, root):
    test_config(cli, model, root)
    common = ["--width", "128", "--height", "160", "--steps", "2"]
    prompt = ["--prompt", "A flower in a vase."]
    generate = [cli, "image", "generate", model, *common, *prompt]
    edit = [cli, "image", "edit", model, *common, "--prompt", "把第二张图里的花放进第一张图",
            "--reference-resolution", "288", "--rgba"]

    def run(args, name, success=True):
        output = root / name
        proc = subprocess.run([*args, "--output", output], capture_output=True, timeout=600)
        assert proc.returncode == (0 if success else 1), proc.stderr
        if success:
            progress = [line for line in proc.stderr.splitlines() if line.startswith(b"Denoising ")]
            assert progress == [b"Denoising 1/2", b"Denoising 2/2"], progress
        else:
            assert not output.exists()
        return output

    # Exercise both parsers before checkpoint loading. A missing edit reference
    # must not mask an accepted out-of-range decimal.
    for command in (generate, edit):
        for flag, values, expected in [
            ("--guidance", ("0.999999999", "100.000001", "10000000000000000001e-17", "nan"), b"Expected guidance"),
            ("--sigmas", ("1.000000001,0", "100000000000000001e-17,0", "1,-0.1,0", "1,nan,0"), b"Expected sigma"),
        ]:
            for value in values:
                result = subprocess.run([*command, flag, value, "--output", root / "range"],
                                        capture_output=True, timeout=30)
                assert result.returncode == 1 and expected in result.stderr, (flag, value, result.stderr)
                assert not (root / "range").exists()

    run([*generate, "--sigmas", "1,1,0"], "schedule", False)
    run([*generate, "--vae", "fast"], "invalid-vae", False)
    run(edit, "empty", False)
    run([cli, "image", "generate", model, *prompt, "--width", "127"], "size", False)
    run([cli, "image", "generate", model, *prompt, "--width", "2048", "--height", "2080"], "oversize", False)
    run([cli, "image", "generate", root, *prompt], "invalid", False)
    noise = root / "input.f32"
    noise.write_bytes(struct.pack("<f", 0.25) * (128 * 160 // 4))
    a = run([*generate, "--guidance", "0.10e1", "--noise-f32", noise], "a")
    config = json.loads((model / "transformer/config.json").read_text())
    q4 = bool(config.get("mlx_format"))
    report = validate(a, 128, 160, 3, 2, q4=q4, noise="f32")
    common_checks = dict(q4=q4, snapshot=report["snapshot_id"], noise="mt19937_64")
    if q4:
        invalid = root / "wrong-bits"
        invalid.mkdir()
        for name in ("model_index.json", "processor", "scheduler", "text_encoder", "vae"):
            (invalid / name).symlink_to((model / name).resolve())
        (invalid / "transformer").mkdir()
        config["quantization"]["bits"] = 8
        (invalid / "transformer/config.json").write_text(json.dumps(config))
        proc = subprocess.run([cli, "image", "generate", invalid, *common, *prompt, "--output", root / "bad"],
                              capture_output=True, timeout=30)
        assert proc.returncode == 1 and b"Unsupported image model field bits" in proc.stderr
        assert not (root / "bad").exists()
    b = run([*generate, "--noise-f32", noise, "--seed", "92", "--sigmas", ",".join(map(str, report["sigmas"]))], "b")
    replay(report, b, q4)
    assert (a / "image.png").read_bytes() == (b / "image.png").read_bytes()
    # A non-default grid must override both the step count and the default sigmas.
    custom = run([cli, "image", "generate", model, *prompt, "--width", "128", "--height", "160",
                  "--noise-f32", noise, "--seed", "92", "--steps", "3", "--sigmas", "1,0.5,0"], "custom")
    validate(custom, 128, 160, 3, 2, q4=q4, snapshot=report["snapshot_id"], noise="f32",
             seed=92, explicit_sigmas=[1, .5, 0])
    assert (custom / "image.png").read_bytes() != (a / "image.png").read_bytes()
    reject = subprocess.run([*generate, "--output", a], capture_output=True)
    assert reject.returncode == 1 and (a / "image.png").read_bytes() == (b / "image.png").read_bytes()
    c = run([cli, "image", "generate", model, "--prompt", "一枝梅花", "--steps", "2",
             "--width", "160", "--height", "128", "--negative-prompt", "blurry", "--guidance", "2"], "c")
    validate(c, 160, 128, 3, 2, guidance=2, **common_checks)
    for name, paths, expected in [("ac", [a, c], [[256, 320], [320, 256]]),
                                  ("ca", [c, a], [[320, 256], [256, 320]])]:
        output = run([*edit, "--image", paths[0] / "image.png", "--image", paths[1] / "image.png"], name)
        validate(output, 128, 160, 4, 2, references=expected, **common_checks)
    assert (root / "ac/image.png").read_bytes() != (root / "ca/image.png").read_bytes()
    tiled = run([cli, "image", "generate", model, *prompt, "--steps", "2",
                 "--width", "544", "--height", "544", "--rgba"], "tiled")
    validate(tiled, 544, 544, 4, 2, **common_checks)
    with subprocess.Popen([cli, "image", "generate", model, *prompt, "--width", "256", "--height", "256",
                           "--output", root / "abort"], stderr=subprocess.PIPE) as process:
        assert process.stderr.readline().startswith(b"Denoising 1/")
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=120) == 130
    assert not (root / "abort").exists() and not list(root.glob("*.partial.*"))
    # The CLI is waiting inside next() during VAE decoding, with no further progress events.
    with subprocess.Popen([cli, "image", "generate", model, *prompt, "--steps", "1",
                           "--width", "544", "--height", "544", "--output", root / "late-abort"],
                          stderr=subprocess.PIPE) as process:
        assert process.stderr.readline().startswith(b"Denoising 1/1")
        time.sleep(0.05)
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=120) == 130
    assert not (root / "late-abort").exists() and not list(root.glob("*.partial.*"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    from model_lock import hold_for_process
    hold_for_process()
    with tempfile.TemporaryDirectory() as directory:
        test(args.executable.resolve(), args.model, Path(directory))
