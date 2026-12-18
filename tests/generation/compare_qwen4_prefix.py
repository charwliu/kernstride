#!/usr/bin/env python3
"""Measure Qwen4 next-token agreement on fixed text and check native MTP."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import re
import subprocess

from compare_qwen4_oq4e import VOCABULARY, check_ids, first_difference


MIN_POSITIONS = 16_384
CAPACITY = 131072
GENRES = {"code", "dialogue", "prose"}
REGRESSION = Path(__file__).with_name("fixtures") / "qwen4_oq4e_step69.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, report):
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_sequences(tokenizer, manifest, free_limit):
    regression = read_json(REGRESSION)
    cases = []
    if manifest is not None:
        seen = {regression["id"]}
        for case in read_json(manifest):
            name = case["id"]
            if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or name in seen or case["genre"] not in GENRES:
                raise ValueError(f"Invalid or duplicate audit case {name}")
            source = (manifest.parent / case["path"]).resolve(strict=True)
            text = source.read_bytes()
            tokens = list(tokenizer.encode(text.decode("utf-8"), add_special_tokens=False))
            start, count = case["prefill"], case["positions"]
            if type(start) is not int or type(count) is not int or not (0 < start < start + count <= min(len(tokens), CAPACITY) and start + free_limit <= CAPACITY):
                raise ValueError(f"Invalid lengths for {name}, which encodes to {len(tokens)} tokens")
            cases.append({**case, "sha256": hashlib.sha256(text).hexdigest(), "source_tokens": len(tokens),
                          "prompt_ids": tokens[:start], "continuation_ids": tokens[start:start + count]})
            seen.add(name)
        if {case["genre"] for case in cases} != GENRES or sum(case["positions"] for case in cases) < MIN_POSITIONS:
            raise ValueError("The corpus requires all three genres and at least 16,384 scored positions")
    return cases + [regression]


def fixed_top1(mx, row):
    if tuple(row.shape) != (VOCABULARY,):
        raise ValueError("Incomplete oMLX vocabulary")
    # Evaluate the reduction and the finite check together at the sampler boundary.
    return mx.where(mx.all(mx.isfinite(row)), mx.argmax(row).astype(mx.int32), -1)


async def capture_omlx(model, manifest, output, free_limit):
    from omlx import __version__ as omlx_version
    from omlx._torch_stub import install

    install()
    import mlx.core as mx
    from omlx.engine.vlm import VLMBatchedEngine
    from omlx.model_settings import ModelSettings
    from omlx.request import SamplingParams

    engine = VLMBatchedEngine(str(model), trust_remote_code=True, model_settings=ModelSettings(
        mtp_enabled=False, turboquant_kv_enabled=False, qwen4_ple_ssd_offload=True,
    ))
    await engine.start()
    try:
        cases = load_sequences(engine.tokenizer, manifest, free_limit)
        raw = engine._engine
        adapter = engine._adapter
        adapter_type = type(adapter)
        scheduler = raw.engine.scheduler

        async def generate(prompt, limit, fixed):
            sampling = SamplingParams(max_tokens=limit, temperature=0.0, top_p=1.0, ignore_eos=fixed)
            request = await raw.add_request(prompt=prompt, sampling_params=sampling,
                                            skip_cache_store=True, benchmark_trace=True)
            async for result in raw.stream_outputs(request):
                if result.error:
                    raise RuntimeError(result.error)
                if result.finished:
                    if result.cached_tokens != 0 or result.prompt_tokens != len(prompt):
                        raise RuntimeError("oMLX must prefill the entire prompt")
                    return result
            raise RuntimeError("oMLX did not return a completed request")

        async def fixed_predictions(prompt, continuation):
            expected_inputs = [prompt[-1], *continuation[:-1]]
            original_call = adapter_type.__call__
            original_sampler = scheduler._build_sampler_and_processors
            predictions = []
            pending = None

            def capture(self, ids, *args, **kwargs):
                nonlocal pending
                result = original_call(self, ids, *args, **kwargs)
                offset = len(predictions)
                if (self is adapter and tuple(ids.shape) == (1, 1) and offset < len(continuation)
                        and int(ids.item()) == expected_inputs[offset]):
                    logits = getattr(result, "logits", result)
                    pending = fixed_top1(mx, logits[0, -1])
                return result

            def replay_sampler(params, request=None):
                fallback, processors = original_sampler(params, request)

                def select(logprobs):
                    nonlocal pending
                    offset = len(predictions)
                    if offset == len(continuation):
                        return fallback(logprobs)
                    if pending is None or logprobs.shape[0] != 1:
                        raise RuntimeError(f"oMLX replay missed logits at fixed position {offset + 1}")
                    token = int(pending.item())
                    if token < 0:
                        raise ValueError(f"Non-finite oMLX logits at position {offset + 1}")
                    predictions.append(token)
                    pending = None
                    return mx.full((1,), continuation[offset], dtype=mx.uint32)

                return select, processors

            adapter_type.__call__ = capture
            scheduler._build_sampler_and_processors = replay_sampler
            try:
                result = await generate(prompt, len(continuation), fixed=True)
            finally:
                adapter_type.__call__ = original_call
                scheduler._build_sampler_and_processors = original_sampler
            if list(result.output_token_ids) != continuation or len(predictions) != len(continuation):
                raise RuntimeError("oMLX replay did not consume the requested continuation")
            return predictions, list(result.benchmark_prefill_chunks)

        for case in cases:
            prompt, tail = case["prompt_ids"], case["continuation_ids"]
            free = await generate(prompt, free_limit, fixed=False)
            fixed, chunks = await fixed_predictions(prompt, tail)
            case.update(omlx_free=list(free.output_token_ids), omlx_stop=free.finish_reason,
                        omlx_fixed=fixed, omlx_prefill_chunks=chunks)
            words = " ".join(map(str, prompt + tail))
            (output / f"{case['id']}.ids").write_text(f"{len(prompt)} {int('genre' not in case)}\n{words}\n")
            write_json(output / f"{case['id']}.reference.json", case)
            print(f"oMLX {case['id']}: {len(fixed)} fixed positions, {len(case['omlx_free'])} free tokens", flush=True)
        return {"version": omlx_version, "mlx": mx.__version__, "device": mx.device_info()["device_name"],
                "kv_compression": False, "mtp": False}, cases
    finally:
        await engine.stop()


def capture_native(binary, model, output, cases, free_limit):
    command = [str(binary.resolve(strict=True)), str(model), str(free_limit),
               *(str(output / f"{case['id']}.ids") for case in cases)]
    known_names = {case["id"] for case in cases}
    results = {name: {} for name in known_names}
    with (output / "native.stdout").open("x") as stream, (output / "native.stderr").open("x") as error:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=error, text=True) as proc:
            for line in proc.stdout:
                stream.write(line)
                words = line.split()
                if len(words) < 2 or words[0] not in known_names:
                    continue
                name, kind, *values = words
                if any(not re.fullmatch(r"[0-9]+", v) for v in values):
                    raise ValueError(f"Invalid native integer {name} {kind}")
                if kind in results[name]:
                    raise ValueError(f"Duplicate native result {name} {kind}")
                results[name][kind] = [int(v) for v in values]
                print(f"Kernstride {name} {kind}: {len(values)} rows", flush=True)
            if proc.wait() != 0:
                raise RuntimeError(f"Native audit failed, see {error.name}")
    return results


def summarize(cases, native, free_limit):
    summaries = []
    regression = None
    for case in cases:
        results = native[case["id"]]
        fixed = {"fixed"} if "genre" in case else {"fixed", "fixed_mtp"}
        if set(results) != fixed | {"free", "free_mtp", "free_mtp_batches"}:
            raise ValueError(f"Unexpected result fields for {case['id']}")
        for kind in fixed | {"free", "free_mtp"}:
            check_ids(results[kind])
            if kind in fixed and len(results[kind]) != len(case["continuation_ids"]):
                raise ValueError(f"Invalid {kind} length")
            if kind not in fixed and len(results[kind]) > free_limit:
                raise ValueError(f"Too many {kind} tokens")
        batches = results["free_mtp_batches"]
        # First selection comes from prefill. A final batch can select EOS without emitting it.
        maximum = min(len(results["free_mtp"]), max(0, free_limit - 2))
        if (len(batches) != 1 or type(batches[0]) is not int or not 0 <= batches[0] <= maximum
                or (free_limit >= 3 and results["free_mtp"] and not batches[0])):
            raise ValueError("Invalid MTP verification count")
        check_ids(case["omlx_fixed"])
        check_ids(case["omlx_free"])
        if len(case["omlx_free"]) > free_limit:
            raise ValueError("Too many oMLX free tokens")
        kernel_fixed = results["fixed"]
        omlx_fixed = case["omlx_fixed"]
        if len(omlx_fixed) != len(kernel_fixed):
            raise ValueError(f"Incomplete fixed predictions for {case['id']}")
        diffs = [{"position": i, "omlx": ref, "kernstride": got}
                 for i, (ref, got) in enumerate(zip(omlx_fixed, kernel_fixed), 1) if ref != got]
        # Use the same difference record shape for both cross-engine and MTP checks.
        free_mtp = first_difference(results["free"], results["free_mtp"])
        if free_mtp is not None:
            free_mtp = {"position": free_mtp["position"], "serial": free_mtp["omlx"], "mtp": free_mtp["kernstride"]}
        entry = {"id": case["id"], "prefill": len(case["prompt_ids"]), "positions": len(kernel_fixed),
                 "matches": len(kernel_fixed) - len(diffs), "fixed_mismatches": diffs,
                 "free_tokens": {"omlx": len(case["omlx_free"]), "kernstride": len(results["free"])},
                 "free_first_difference": first_difference(case["omlx_free"], results["free"]),
                 "mtp_free_count": len(results["free_mtp"]), "mtp_free_first_difference": free_mtp,
                 "mtp_free_batches": results["free_mtp_batches"][0]}
        if "genre" in case:
            entry.update(genre=case["genre"], source=case["path"], sha256=case["sha256"])
            summaries.append(entry)
        else:
            step = case["first_difference"]
            fixed_mtp = first_difference(kernel_fixed, results["fixed_mtp"])
            if fixed_mtp is not None:
                fixed_mtp = {"position": fixed_mtp["position"], "serial": fixed_mtp["omlx"],
                             "mtp": fixed_mtp["kernstride"]}
            entry.update(known_position=step, known_reference_top1=case["reference_top1"],
                         known_native_top1=case["known_native_top1"], actual_reference_top1=omlx_fixed[step - 1],
                         actual_native_top1=kernel_fixed[step - 1],
                         anchors={str(i): {"omlx": omlx_fixed[i - 1], "kernstride": kernel_fixed[i - 1]}
                                  for i in case["anchors"]},
                         fixed_mtp_count=len(results["fixed_mtp"]), mtp_fixed_first_difference=fixed_mtp)
            entry["compatible_with_fixture"] = (omlx_fixed == case["continuation_ids"] and
                all(diff["position"] == step and diff["kernstride"] == case["known_native_top1"] for diff in diffs))
            regression = entry

    def totals(entries):
        positions = sum(entry["positions"] for entry in entries)
        matches = sum(entry["matches"] for entry in entries)
        return {"cases": len(entries), "positions": positions, "matches": matches,
                "top1_agreement": matches / positions if positions else None}

    return {"total": totals(summaries), "genres": {genre: totals([c for c in summaries if c["genre"] == genre])
            for genre in sorted(GENRES)}, "cases": summaries, "step69_regression": regression}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="local Qwen4 oQ4e model directory")
    parser.add_argument("--native", required=True, type=Path, help="ks_qwen4_prefix_audit executable")
    parser.add_argument("--output", required=True, type=Path, help="new audit directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--corpus", type=Path, help="JSON list of id, genre, path, prefill, and positions fields")
    mode.add_argument("--regression-only", action="store_true")
    parser.add_argument("--free-limit", type=int, default=128)
    args = parser.parse_args()
    if not 1 <= args.free_limit <= CAPACITY - 1024:
        parser.error("--free-limit is out of range")
    model = args.model.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir()
    from model_lock import model_lock
    with model_lock():
        details, cases = asyncio.run(capture_omlx(model, args.corpus, output, args.free_limit))
    native = capture_native(args.native, model, output, cases, args.free_limit)
    report = summarize(cases, native, args.free_limit)
    report.update(reference=details, model=str(model),
                  native_profile="qwen4-safetensors-affine-metal-tensor-cpu-dispatch-v1", native_kv_format="bf16",
                  free_limit=args.free_limit,
                  model_metadata_sha256={name: digest(model / name) for name in
                                         ("config.json", "model.safetensors.index.json")},
                  native_binary_sha256=digest(args.native))
    write_json(output / "report.json", report)
    regression = report["step69_regression"]
    failed = (not regression["compatible_with_fixture"] or regression["mtp_fixed_first_difference"] is not None or
              any(case["mtp_free_first_difference"] is not None for case in [*report["cases"], regression]))
    print(f"Report: {output / 'report.json'}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
