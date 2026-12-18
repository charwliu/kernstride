"""Local BF16 Qwen4 reference for the KS1/KS2/KS3 fixture. Never fetch model code."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import types

import numpy as np
from PIL import Image
import torch
import transformers as hf
from transformers.video_utils import VideoMetadata

from visual_reference import CASES, expected_codes, manifest as read_manifest, require, score, teacher_tokens
from visual_reference import completion, verify_clip, verify_codes, visual_tensors, vocabulary
from visual_sampling import probe

VERSION = "5.27.1"
SNAPSHOT = "849378c8db0d4537b7c6731738147378729d8920"
SOURCES = {
    "processing_qwen4": "8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8",
    "encoding_qwen4": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "tokenization_qwen4": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
}


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def load_processor(root):
    require(hf.__version__ == VERSION and root.name == SNAPSHOT, "wrong Transformers or snapshot")
    package = types.ModuleType("qwen4_fixture")
    package.__path__ = []
    sys.modules[package.__name__] = package
    # Execute only the checked bytes, including relative imports.
    for name in ("encoding_qwen4", "tokenization_qwen4", "processing_qwen4"):
        path = root / (name + ".py")
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == SOURCES[name], name)
        module = types.ModuleType("qwen4_fixture." + name)
        module.__package__ = package.__name__
        module.__file__ = str(path)
        sys.modules[module.__name__] = module
        exec(compile(data, str(path), "exec"), module.__dict__)
    from qwen4_fixture.processing_qwen4 import Qwen4VLProcessor
    from qwen4_fixture.tokenization_qwen4 import Qwen4Tokenizer
    return Qwen4VLProcessor(hf.Qwen2VLImageProcessor.from_pretrained(root, local_files_only=True),
                            Qwen4Tokenizer.from_pretrained(root, local_files_only=True),
                            hf.Qwen3VLVideoProcessor.from_pretrained(root, local_files_only=True))


def inputs(proc, case, fixture):
    n = len(json.loads((fixture / "expected.json").read_text()))
    video = case in ("paired", "video")
    slots, times = probe(fixture / "clip.mp4", case == "paired") if video else ([], [])
    indexes = slots if video else [0] if case == "image" else range(0, n, n//3)
    pixels = [np.array(Image.open(fixture / f"{i+1}.png").convert("RGB")) for i in indexes]
    if video:
        # The pinned processor divides indices by fps to obtain presentation
        # seconds. Use microsecond ticks so VFR gaps survive the conversion.
        meta = VideoMetadata(total_num_frames=n, fps=1000000, frames_indices=times.copy())
        kw = dict(videos=[np.stack(pixels)], video_metadata=[meta], do_sample_frames=False)
        content = [dict(type="video", video="clip.mp4")]
    else:
        kw = dict(images=pixels)
        content = [dict(type="image", image="frame.png") for _ in pixels]
        slots = []
    content.append(dict(type="text", text="Read all visible codes in order. Return only the codes."))
    ids = proc.apply_chat_template([dict(role="user", content=content)], tokenize=True,
                                   add_generation_prompt=True, enable_thinking=False)
    batch = proc(input_ids=ids, return_tensors="pt", **kw)
    batch.pop("video_metadata", None)
    return batch, slots, times


def vision_weights(root):
    from safetensors import safe_open
    weights = read_manifest(root / "model.safetensors.index.json")["weight_map"]
    return visual_tensors(root, weights, safe_open, torch.bfloat16)


def vision_model(root, config):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel
    tensors = vision_weights(root)
    tower = Qwen4MoeVisionModel(config.vision_config)
    tower.load_state_dict(tensors, strict=True, assign=True)
    return tower.eval()


def extract(model, tower, batch, slots, times):
    video = bool(slots)
    pixel = batch["pixel_values_videos" if video else "pixel_values"]
    grid = batch["video_grid_thw" if video else "image_grid_thw"]
    pos, delta = model.get_rope_index(**batch)
    ids = batch.input_ids[0]
    starts = torch.where((ids == 248053) & (ids.roll(-1) == (248057 if video else 248056)))[0] + 1
    merged = [[h//2, w//2] for t, h, w in grid.tolist() for _ in range(t)]
    spans = [[i, *hw] for i, hw in zip(starts.tolist(), merged, strict=True)]
    features = tower(pixel.to(torch.bfloat16), grid_thw=grid).pooler_output
    return dict(ids=ids.numpy(), positions=pos[:, 0].T.numpy(), delta=delta.item(), grid=spans,
                slots=slots, times_us=times,
                patches=pixel.reshape(-1, 3, 2, 16, 16).permute(0, 2, 3, 4, 1).float().numpy(),
                features=features.float().numpy())


@torch.inference_mode()
def capture(args):
    root = args.model
    codes = expected_codes(args.fixture / "expected.json", "video")
    verify_codes(args.fixture, codes, args.ocr_case)
    if args.ocr_case not in ("image", "frames"):
        verify_clip(args.fixture, len(codes))
    proc = load_processor(root)
    config = hf.Qwen4MoeConfig.from_pretrained(root, local_files_only=True)
    args.output.mkdir(mode=0o700)
    if args.vision_only:
        with torch.device("meta"):
            model = hf.Qwen4MoeModel(config)
        tower = vision_model(root, config)
    else:
        # Check the source before from_pretrained can cast mixed weights to BF16.
        vision_weights(root)
        language = hf.Qwen4MoeForConditionalGeneration.from_pretrained(
            root, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa").eval()
        model = language.model
        tower = model.visual
    if args.ocr_case:
        # A semantic control for the upstream language model. Never write
        # an acceptance manifest without the fixed history and error limits.
        case = args.ocr_case
        target = expected_codes(args.fixture / "expected.json", case)
        batch, _, _ = inputs(proc, case, args.fixture)
        generated = language.generate(**batch, do_sample=False, max_new_tokens=32)[0, batch.input_ids.size(1):]
        text, stop = completion(generated.tolist(), vocabulary(root / "tiktoken.model"))
        result = score(text, target)
        report = dict(case=case, snapshot=SNAPSHOT, tokens=generated.tolist(), stop=stop, output=text, **result)
        (args.output / "ocr.json").write_text(json.dumps(report, indent=2))
        print(report, flush=True)
        require(result["passed"] and result["codes_only"], "upstream OCR failed")
        return
    for case in CASES:
        batch, slots, times = inputs(proc, case, args.fixture)
        data = extract(model, tower, batch, slots, times)
        if not args.vision_only:
            # Keep the selected history fixed even if greedy generation diverges.
            frozen = teacher_tokens(read_manifest(args.native / case / "manifest.json"))
            generated = language.generate(**batch, do_sample=False, max_new_tokens=32)[0, batch.input_ids.size(1):]
            stop = generated[-1].item() in np.atleast_1d(language.generation_config.eos_token_id)
            data.update(tokens=generated.numpy(), stop="stop" if stop else "length", forced=frozen[:-1])
            for key, values in (("input_ids", frozen[:-1]), ("attention_mask", [1]*(len(frozen)-1)),
                                ("mm_token_type_ids", [0]*(len(frozen)-1))):
                batch[key] = torch.cat((batch[key], batch[key].new_tensor([values])), dim=1)
            data["logits"] = language(**batch, logits_to_keep=len(frozen)).logits[0].float().numpy()
        np.savez(args.output / f"{case}.npz", **data)
        print(case, data["grid"], data["features"].shape, flush=True)
    manifest = dict(versions=dict(transformers=VERSION, snapshot=SNAPSHOT,
                                  processor=SOURCES["processing_qwen4"], dtype="bfloat16"),
                    vision_only=args.vision_only)
    if not args.vision_only:
        manifest["limits"] = read_manifest(args.limits)
        shards = sorted(root.glob("*.safetensors"))
        manifest["weights"] = {p.name: digest(p) for p in shards}
        manifest["weight_sizes"] = {p.name: p.stat().st_size for p in shards}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "fixture", "output"):
        parser.add_argument(name, type=Path)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--vision-only", action="store_true")
    scope.add_argument("--ocr-case", choices=CASES)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--limits", type=Path)
    args = parser.parse_args()
    if not (args.vision_only or args.ocr_case) and not (args.native and args.limits):
        parser.error("full capture requires --native and --limits")
    from model_lock import hold_for_process
    hold_for_process()
    capture(args)
