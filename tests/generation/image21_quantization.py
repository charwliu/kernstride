"""CPU regression for the offline Qwen-Image-2.1 quantizer."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from quantize_image21 import component, fit, main, rename, statistics

SNAPSHOT = "a" * 64


def document(body):
    digest = hashlib.sha256(body.encode()).hexdigest()
    return f"# kernstride-image-moments-v2 {SNAPSHOT} {len(body.splitlines())} {digest}\n{body}"


class ImageQuantization(unittest.TestCase):
    def test_packing_and_constant_groups(self):
        x = torch.arange(16).repeat(4).reshape(1, 64)
        x = torch.cat((x, torch.full_like(x, -3)), dim=1).bfloat16()
        codes, scales, biases, _, error = fit(x, torch.ones(128))
        self.assertEqual(codes.dtype, torch.uint32)
        self.assertEqual(codes.tolist(), [[0x76543210, 0xFEDCBA98] * 4 + [0] * 8])
        self.assertEqual(scales[0, 0].item(), 1)
        self.assertEqual(biases.tolist(), [[0., -3.]])
        self.assertEqual(error, 0)

    def test_weighted_error(self):
        rng = torch.Generator().manual_seed(19)
        x = torch.randn(16, 128, generator=rng).bfloat16()
        importance = torch.rand(128, generator=rng)
        codes, scales, biases, initial, refined = fit(x, importance)
        self.assertLess(refined, initial)
        shifts = torch.arange(8) * 4
        values = ((codes.long().unsqueeze(-1) >> shifts) & 15).reshape(16, 2, 64)
        decoded = values * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)
        weights = importance.reshape(2, 64)
        weights /= weights.sum(1, keepdim=True)
        error = ((decoded - x.float().reshape_as(decoded)).square() * weights).sum()
        self.assertAlmostEqual(error.item(), refined, places=5)

    def test_moments(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "moments.tsv"
            path.write_text(document("proj 1 1 4\nproj 3 15 32\n"))
            self.assertEqual(statistics([path], SNAPSHOT)["proj"].tolist(), [2., 3.])
            path.write_text(document("proj 3 nan 0\n"))
            with self.assertRaises(ValueError):
                statistics([path], SNAPSHOT)


    def test_invalid_calibration(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "moments.tsv"
            for line in ("", "a 1 ", "a 1_0 1", "a +2 1", "a 1 1oops", "a 1 -1",
                         "a 0 1", "a 18446744073709551616 1", "a 1 1 2\na 1 3",
                         "a 1 3\na 1 1 2", "a 1 3e38\na 1 3e38"):
                with self.subTest(line=line), self.assertRaises(ValueError):
                    p.write_text(document(line))
                    statistics([p], SNAPSHOT)

    def test_snapshot_identity(self):
        with tempfile.TemporaryDirectory() as root:
            a, b = Path(root) / "a", Path(root) / "b"
            a.write_text(document("proj 1 4"))
            valid = document("proj 1 14")
            b.write_text(valid)
            self.assertEqual(statistics([a, b], SNAPSHOT)["proj"].item(), 3)
            for bad in ("proj 1 14", valid.replace(SNAPSHOT, "b" * 64), valid.replace("v2", "v1")):
                b.write_text(bad)
                with self.assertRaisesRegex(ValueError, "snapshot"):
                    statistics([a, b], SNAPSHOT)
            with self.assertRaisesRegex(ValueError, "snapshot"):
                statistics([a], "b" * 64)

    def test_final_newline_is_part_of_digest(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "moments.tsv"
            for ending in ("", "\n"):
                data = document("proj 1 4" + ending)
                path.write_text(data)
                self.assertEqual(statistics([path], SNAPSHOT)["proj"].item(), 2)
                path.write_text(data[:-1] if ending else data + "\n")
                with self.assertRaisesRegex(ValueError, "corrupt"):
                    statistics([path], SNAPSHOT)

    def test_integrity_per_file(self):
        with tempfile.TemporaryDirectory() as root:
            a, b = Path(root) / "gen", Path(root) / "edit"
            body = "a 1 1\nb 1 4\n"
            valid = document(body)
            b.write_text(valid)
            for damaged in (valid[:-6], valid[:-1], valid.replace("b 1 4", "b 1 5"),
                            valid.replace(" 2 ", " 1 "), valid + "c 1 1\n"):
                a.write_text(damaged)
                for files in ([a, b], [b, a]):
                    with self.subTest(files=files, damaged=damaged), self.assertRaisesRegex(ValueError, "corrupt"):
                        statistics(files, SNAPSHOT)

    def test_prefix_only(self):
        for src, dst in (("model.language_model.", "language_model.model."),
                         ("model.visual.", "vision_tower."), ("lm_head.", "language_model.lm_head."),
                         ("time_text_embed.timestep_embedder.", "time_text_embed."),
                         ("modulation.1.", "modulation.0.")):
            name = "text_encoder" if src.startswith(("model.", "lm_head.")) else "transformer"
            key = src + "weight"
            for other in {"text_encoder", "transformer", "vae"} - {name}:
                self.assertEqual(rename(other, key), key)
            self.assertEqual(rename(name, key), dst + "weight")
            self.assertEqual(rename(name, "extension." + key), "extension." + key)
            self.assertEqual(rename(name, src + key), dst + key)

    def test_nonfinite_fit(self):
        for x in (float("nan"), float("inf"), 3e38):
            with self.subTest(x=x), self.assertRaises(ValueError):
                fit(torch.tensor([[x, -x] * 32]), torch.ones(64))


class Checkpoint(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "source"
        self.dst = self.root / "output"
        self.dst.mkdir()
        self.w = torch.randn(4, 64, generator=torch.Generator().manual_seed(7)).bfloat16()

    def destination(self, i):
        dest = self.root / str(i)
        dest.mkdir()
        return dest

    def fixture(self, shards, name="transformer", config=None):
        folder = self.src / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text(json.dumps(config or {}))
        index = folder / ("model.safetensors.index.json" if name == "text_encoder" else "diffusion_pytorch_model.safetensors.index.json")
        mapping = {}
        for i, tensors in enumerate(shards):
            filename = "diffusion_pytorch_model.safetensors" if name == "vae" else f"s{i}.safetensors"
            save_file(tensors, folder / filename)
            mapping.update(dict.fromkeys(tensors, filename))
        index.write_text(json.dumps({"weight_map": mapping}))
        return index

    def test_index(self):
        index = self.fixture([{"a.weight": self.w}, {"b.weight": self.w}])
        for i, mapping in enumerate(({}, {"a.weight": "../s0.safetensors"}, {"missing": "s0.safetensors"},
                                     {"a.weight": "s1.safetensors", "b.weight": "s0.safetensors"})):
            index.write_text(json.dumps({"weight_map": mapping}))
            with self.subTest(mapping=mapping), self.assertRaisesRegex(ValueError, "shard|Shard"):
                component(self.src, self.destination(i), "transformer", {}, {})

    def test_duplicate_shards(self):
        self.fixture([{"a": self.w, "dup": self.w.clone()}, {"dup": self.w}])
        with self.assertRaisesRegex(ValueError, "disagreement"):
            component(self.src, self.dst, "transformer", {}, {})

    def test_renamed_and_generated_keys(self):
        for i, key in enumerate(("modulation.0.weight", "modulation.0.scales", "modulation.0.biases")):
            self.fixture([{"modulation.1.weight": self.w}, {key: self.w}])
            stats = {k: torch.ones(64) for k in ("modulation.0", "modulation.1")}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Duplicate output"):
                component(self.src, self.destination(i), "transformer", stats, {"modulation.1.weight": False})

    def test_layout(self):
        for i, key in enumerate(("kernstride_dit_layout", "kernstride_mlp_layout", "quantization", "mlx_format")):
            self.fixture([{"a": self.w}], config={key: True})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "unquantized"):
                component(self.src, self.destination(i), "transformer", {}, {})

    def test_source_values(self):
        for i, (name, key, x) in enumerate((
            ("vae", "conv.weight", self.w),
            ("vae", "conv.weight", self.w.float() * float("inf")),
            ("transformer", "norm.weight", self.w[0].float()),
            ("transformer", "proj.weight", self.w.float()),
            ("transformer", "proj.weight", self.w * float("nan")),
            ("transformer", "norm.weight", self.w[0] * float("nan")),
        )):
            self.fixture([{key: x}], name)
            with self.subTest(key=key, i=i), self.assertRaisesRegex(ValueError, "dtype|Non-finite"):
                component(self.src, self.destination(i), name, {"proj": torch.ones(64)}, {"proj.weight": False})

    def test_uniform_embeddings(self):
        keys = ("model.language_model.embed_tokens", "model.visual.pos_embed", "lm_head")
        self.fixture([{k + ".weight": self.w.clone() for k in keys}], "text_encoder")
        component(self.src, self.dst, "text_encoder", {k: torch.arange(64).float() for k in keys},
                  {k + ".weight": True for k in keys})
        actual = load_file(next((self.dst / "text_encoder").glob("*.safetensors")))
        expected = fit(self.w, torch.ones(64))
        for key, value in actual.items():
            self.assertTrue(torch.equal(value, expected[("weight", "scales", "biases").index(key.split(".")[-1])]))

    def test_extensions_do_not_enter_ranking_or_uniform_quantization(self):
        keys = ("extension.proj", "extension.not_lm_head", "extension.nonembed_tokens",
                "extension.other_pos_embed", "extension.model.visual.pos_embed", "lm_head")
        tensors = {k + ".weight": self.w.clone() for k in keys}
        tensors["img_in.weight"] = self.w.clone()
        self.fixture([tensors])
        plan = {"img_in.weight": False}
        with self.assertRaisesRegex(ValueError, "calibration width for img_in"):
            component(self.src, self.destination(0), "transformer", {}, plan)
        stats = {"img_in": torch.ones(64), "extension.proj": torch.ones(64)}
        report = component(self.src, self.dst, "transformer", stats, plan)
        self.assertEqual(report["packed"], 1)
        actual = load_file(next((self.dst / "transformer").glob("*.safetensors")))
        self.assertEqual(set(actual), set(tensors) | {"img_in.scales", "img_in.biases"})
        for key in keys:
            self.assertEqual(actual[key + ".weight"].dtype, torch.bfloat16)
            self.assertTrue(torch.equal(actual[key + ".weight"], self.w))

    def test_vae_layout_is_schema_driven(self):
        gamma = torch.arange(3.).reshape(3, 1, 1, 1)
        kernel = torch.arange(120.).reshape(2, 3, 4, 5)
        tensors = {"encoder.norm_out.gamma": gamma, "encoder.conv_in.weight": kernel,
                   "extension.gamma": torch.arange(12.).reshape(3, 4), "extension.weight": kernel.clone(),
                   "extension.encoder.conv_in.weight": kernel.clone(), "extension.tensor": kernel.clone()}
        self.fixture([tensors], "vae")
        plan = {"encoder.norm_out.gamma": "flatten", "encoder.conv_in.weight": "ohwi"}
        report = component(self.src, self.dst, "vae", {}, plan)
        self.assertEqual(report["packed"], 0)
        actual = load_file(next((self.dst / "vae").glob("*.safetensors")))
        tensors["encoder.norm_out.gamma"] = gamma.flatten()
        tensors["encoder.conv_in.weight"] = kernel.permute(0, 2, 3, 1)
        self.assertEqual(actual.keys(), tensors.keys())
        for key in tensors:
            self.assertTrue(torch.equal(actual[key], tensors[key]), key)

    def test_no_publication_after_failed_validation(self):
        for folder in ("processor", "scheduler"):
            (self.src / folder).mkdir(parents=True)
        (self.src / "model_index.json").write_text("{}")
        moments = self.root / "m"
        moments.write_text(document("a 1 1"))
        output = self.root / "new"
        failure = subprocess.CalledProcessError(1, "validator")
        success = subprocess.CompletedProcess([], 0, stdout=SNAPSHOT + ' stamp\n{"text_encoder":{},"transformer":{},"vae":{}}\n')
        for results in ([failure], [success, failure]):
            with patch.object(sys, "argv", ["quantize", str(self.src), str(output), str(moments),
                                            "--validator", "validator"]), \
                    patch("quantize_image21.component", return_value={}) as convert, \
                    patch("quantize_image21.subprocess.run", side_effect=results) as run:
                with self.assertRaises(subprocess.CalledProcessError):
                    main()
                self.assertEqual([c.args[0][1] for c in run.call_args_list], ["--check-bf16", "--publish-mlx"][:len(results)])
                self.assertEqual(convert.call_count, 3 if len(results) == 2 else 0)
                if len(results) == 2:
                    self.assertEqual(run.call_args.args[0][-3:], [self.src, SNAPSHOT, "stamp"])
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
