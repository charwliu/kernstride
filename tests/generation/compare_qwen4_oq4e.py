#!/usr/bin/env python3
"""Compare Qwen4 oQ4e with oMLX using greedy generation and aligned full-vocabulary logits."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess


VOCABULARY = 248320


def check_ids(ids):
    if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < VOCABULARY for i in ids):
        raise ValueError("Invalid Qwen4 token IDs")


def check_trace(candidate, model, prompt, capacity, limit, *, mtp=False, trace=True):
    expected = dict(profile="qwen4-safetensors-affine-metal-tensor-cpu-dispatch-v1",
                    model=str(model), formatted_prompt=prompt, input_mode="raw", kv_format="bf16",
                    capacity=capacity, max_tokens=limit, diagnostic_export=trace)
    for key, value in expected.items():
        if type(candidate.get(key)) is not type(value) or candidate[key] != value:
            raise ValueError(f"Unexpected native trace {key}")
    if ("mtp" in candidate) != mtp or "dflash2" in candidate:
        raise ValueError("Unexpected speculative decoding configuration")
    for key in ("prompt_ids", "selected_ids", "emitted_ids", "eog_ids"):
        check_ids(candidate[key])
    selected = candidate["selected_ids"]
    eog = set(candidate["eog_ids"])
    count = len(selected)
    consumed = len(candidate["prompt_ids"]) + count - 1
    if (not candidate["prompt_ids"] or not 1 <= count <= limit or consumed > capacity
            or type(candidate["selected_count"]) is not int or candidate["selected_count"] != count
            or type(candidate["consumed_count"]) is not int or candidate["consumed_count"] != consumed):
        raise ValueError("Invalid trace token accounting")
    eos = selected[-1] in eog
    if (candidate["stop_reason"] != ("eos" if eos else "max_tokens") or (not eos and count != limit)
            or eog.intersection(selected[:-1]) or candidate["emitted_ids"] != (selected[:-1] if eos else selected)):
        raise ValueError("Invalid trace stop or emitted tokens")


def read_logits(path):
    import numpy as np

    with path.open("rb") as stream:
        data = stream.read(VOCABULARY * 4 + 1)
    if len(data) != VOCABULARY * 4:
        raise ValueError(f"Wrong FP32 vocabulary extent in {path}")
    return np.frombuffer(data, dtype="<f4")


def first_difference(reference, candidate):
    common = min(len(reference), len(candidate))
    position = next((i for i in range(common) if reference[i] != candidate[i]), common)
    if position == len(reference) == len(candidate):
        return None
    return {
        "position": position + 1,
        "omlx": reference[position] if position < len(reference) else None,
        "kernstride": candidate[position] if position < len(candidate) else None,
    }


async def capture_omlx(model, prompt, candidate, output):
    from omlx import __version__ as omlx_version
    from omlx._torch_stub import install

    install()
    import mlx.core as mx
    import numpy as np
    from omlx.engine.vlm import VLMBatchedEngine
    from omlx.model_settings import ModelSettings
    from omlx.request import SamplingParams

    engine = VLMBatchedEngine(str(model), trust_remote_code=True, model_settings=ModelSettings(
        mtp_enabled=False, turboquant_kv_enabled=False, qwen4_ple_ssd_offload=True,
    ))
    await engine.start()
    try:
        prompt_ids = list(engine.tokenizer.encode(prompt, add_special_tokens=False))
        reference = {"engine": "omlx", "version": omlx_version, "mlx": mx.__version__,
                     "device": mx.device_info()["device_name"], "mtp": False, "kv_compression": False,
                     "prompt_ids": prompt_ids}
        prompt_difference = first_difference(prompt_ids, candidate["prompt_ids"])
        if prompt_difference is not None:
            return {"reference": reference, "prompt_first_difference": prompt_difference,
                    "greedy_first_difference": None, "stop_matches": None, "logits": []}
        raw = engine._engine

        async def generate(limit, replay=False):
            sampling = SamplingParams(max_tokens=limit, temperature=0.0, top_p=1.0, ignore_eos=replay)
            request = await raw.add_request(prompt=prompt_ids, sampling_params=sampling,
                                            skip_cache_store=True, benchmark_trace=True)
            async for result in raw.stream_outputs(request):
                if result.error:
                    raise RuntimeError(result.error)
                if result.finished:
                    if result.cached_tokens != 0 or result.prompt_tokens != len(prompt_ids):
                        raise RuntimeError("oMLX must prefill the entire prompt")
                    return result
            raise RuntimeError("oMLX did not return a completed request")

        free = await generate(candidate["max_tokens"])
        forced_ids = candidate["selected_ids"]
        expected_inputs = [prompt_ids[-1], *forced_ids[:-1]]
        submitted = 0
        rows = []
        dtype = None
        adapter = engine._adapter
        adapter_type = type(adapter)
        original_call = adapter_type.__call__
        scheduler = raw.engine.scheduler
        original_sampler = scheduler._build_sampler_and_processors

        def capture(self, ids, *args, **kwargs):
            nonlocal dtype
            result = original_call(self, ids, *args, **kwargs)
            # A one-token prefill chunk can also call the adapter. The sampler
            # advances only after a decode call returns logits for selection.
            if self is adapter and tuple(ids.shape) == (1, 1) and submitted < len(forced_ids):
                logits = getattr(result, "logits", result)
                token = int(ids.item())
                if token == expected_inputs[submitted]:
                    dtype = str(logits.dtype)
                    pending[:] = [np.asarray(logits[0, -1].astype(mx.float32), dtype="<f4")]
            return result

        def replay_sampler(params, request=None):
            fallback, processors = original_sampler(params, request)

            def select(logprobs):
                nonlocal submitted
                # oMLX can sample the next lookahead token before emitting its final token.
                if submitted == len(forced_ids):
                    return fallback(logprobs)
                if len(pending) != 1 or logprobs.shape[0] != 1:
                    raise RuntimeError(f"oMLX did not expose single-context logits at selection {submitted + 1}")
                rows.append(pending.pop())
                token = forced_ids[submitted]
                submitted += 1
                return mx.full((1,), token, dtype=mx.uint32)

            return select, processors

        pending = []
        adapter_type.__call__ = capture
        scheduler._build_sampler_and_processors = replay_sampler
        try:
            replay = await generate(len(forced_ids), replay=True)
        finally:
            adapter_type.__call__ = original_call
            scheduler._build_sampler_and_processors = original_sampler
        if list(replay.output_token_ids) != forced_ids or len(rows) != len(forced_ids):
            raise RuntimeError("oMLX replay did not consume the requested continuation")

        per_position = []
        with (output / "omlx-logits.f32").open("xb") as stream:
            for i, row in enumerate(rows):
                actual = read_logits(output / "kernstride" / f"step-{i}" / "logits.f32")
                if row.ndim != 1 or row.size == 0 or actual.shape != row.shape:
                    raise ValueError(f"Logit shape mismatch at selection {i + 1}")
                if not np.isfinite(row).all() or not np.isfinite(actual).all():
                    raise ValueError(f"Non-finite logits at selection {i + 1}")
                diff = actual.astype(np.float64) - row
                actual_top1 = int(actual.argmax())
                if actual_top1 != forced_ids[i]:
                    raise ValueError(f"Kernstride logits and greedy selection differ at selection {i + 1}")
                per_position.append({"position": i + 1, "vocab_size": int(row.size),
                                     "omlx_top1": int(row.argmax()), "kernstride_top1": actual_top1,
                                     "max_abs": float(np.max(np.abs(diff))),
                                     "rmse": float(np.sqrt(np.mean(diff * diff)))})
                stream.write(row.tobytes())
        reference.update(greedy_emitted_ids=list(free.output_token_ids), finish_reason=free.finish_reason,
                         prefill_chunks=list(free.benchmark_prefill_chunks), logits_dtype=dtype)
        return {
            "reference": reference,
            "prompt_first_difference": None,
            "greedy_first_difference": first_difference(free.output_token_ids, candidate["emitted_ids"]),
            "stop_matches": {"eos": "stop", "max_tokens": "length"}.get(candidate["stop_reason"]) == free.finish_reason,
            "replay_selected_ids": forced_ids,
            "logits": per_position,
        }
    finally:
        await engine.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local Qwen4-35B-A3B-oQ4e-mtp snapshot")
    parser.add_argument("--kernstride", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True, help="raw UTF-8 prompt")
    parser.add_argument("--output", type=Path, required=True, help="new comparison directory")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--capacity", type=int, default=4096)
    args = parser.parse_args()
    if not 1 <= args.max_tokens < args.capacity <= 131072:
        parser.error("expected 1 <= max-tokens < capacity <= 131072")

    model = args.model.resolve(strict=True)
    snapshot_metadata = {name: hashlib.sha256((model / name).read_bytes()).hexdigest()
                         for name in ("config.json", "model.safetensors.index.json")}
    prompt_bytes = args.prompt_file.read_bytes()
    prompt = prompt_bytes.decode("utf-8")
    args.output.mkdir()
    with (args.output / "kernstride.log").open("xb") as log:
        subprocess.run([str(args.kernstride.resolve(strict=True)), "bench", str(model), "--backend", "metal",
                        "--trace", "--input-mode", "raw", "--capacity", str(args.capacity),
                        "--max-tokens", str(args.max_tokens), "--prompt", prompt,
                        "--output", str(args.output / "kernstride")], stdout=log, stderr=subprocess.STDOUT, check=True)

    candidate = json.loads((args.output / "kernstride" / "manifest.json").read_text())
    check_trace(candidate, model, prompt, args.capacity, args.max_tokens)
    from model_lock import model_lock
    with model_lock():
        report = asyncio.run(capture_omlx(model, prompt, candidate, args.output))
    report.update({"model": str(model), "model_metadata_sha256": snapshot_metadata,
                   "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
                   "prompt_ids": candidate["prompt_ids"], "kernstride_profile": candidate["profile"],
                   "kernstride_kv_format": candidate["kv_format"],
                   "kernstride_emitted_ids": candidate["emitted_ids"], "kernstride_stop_reason": candidate["stop_reason"]})
    compatible = (report["prompt_first_difference"] is None and report["greedy_first_difference"] is None
                  and report["stop_matches"] is True)
    report["greedy_compatible"] = compatible
    with (args.output / "comparison.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"oMLX {report['reference']['version']}: greedy {'match' if compatible else 'diff'}, "
          f"{len(report['logits'])} aligned logit rows")
    return 0 if compatible else 1


if __name__ == "__main__":
    raise SystemExit(main())
