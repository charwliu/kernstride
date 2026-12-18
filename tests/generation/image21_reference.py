"""Two-step BF16 CPU reference for the 128x128, 256x256 and 512x512 text-to-image fixtures."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from importlib import metadata
import os
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import diffusers
import numpy as np
from PIL import Image
import torch
import transformers

from image21_checks import manifest, paired_run, png_bytes, read_raw, reference_records
from image21_layers import keys


MLP_LAYERS = (16, 34)
MLP_STAGES = ("post_norm", "gate", "up", "swiglu", "down")
LAYER0 = ("input_norm", "q_proj", "q_norm", "q_rope", "k_proj", "k_norm", "k_rope", "v_proj",
          "attention", "o_proj", "attention_residual", "post_norm", "gate", "up", "swiglu", "down")


PREFIX_STAGES = ("text_norm", "in_proj", "gelu", "input", "time", "time_fc1", "time_act1",
                 "time_fc2", "time_act2", "modulation", "modulated", "q_proj", "k_proj",
                 "v_proj", "q_rope", "k_rope", "sdpa", "out_proj")


MLP5 = ("mlp5.input", "mlp5.gate", "mlp5.up", "mlp5.swiglu", "mlp5.down")


def capture(pipe, noise, out, bf16_exp, mlp_layers, attention_layers, vae_checks, *, forward_only=False, size=128, ordered_prefix=False):
    target_rows = (size // 16) ** 2
    values = {}
    step = 0

    def save(key, value):
        if key in values:
            raise ValueError(f"Duplicate reference checkpoint {key}")
        values[key] = value.detach().float().cpu().numpy().copy()

    def inputs(module, args, kwargs):
        save("ids", kwargs["input_ids"][0])
        mask = kwargs["attention_mask"]
        np.testing.assert_array_equal(mask, torch.ones_like(mask))
        save("causal_ends", mask[0].cumsum(0))

    def begin(module, args, kwargs):
        nonlocal step
        step += 1
        if kwargs["kv_cache_mode"] != ("extract" if step == 1 else "cached"):
            raise ValueError("Unexpected prefix cache mode")
        if step == 1:
            save("text.condition", kwargs["encoder_hidden_states"][0])
            save("noise", kwargs["hidden_states"][0])
            mask = kwargs["encoder_hidden_states_mask"]
            if mask is not None:
                np.testing.assert_array_equal(mask, torch.ones_like(mask))

    from diffusers.models.transformers.transformer_qwenimage21 import apply_rotary_emb_qwen
    prefix_phase = []

    def layout(module, args, kwargs):
        if step == 1:
            prefix = len(values["text.condition"])
            save("prefix.input", kwargs["hidden_states"][0, :prefix])
            save("prefix.modulation", kwargs["modulation"][-1:])
            prefix_phase.append(kwargs["rotary_emb"][:prefix])
            if kwargs["segments"] != [(0, prefix, True)]:
                raise ValueError(f"Unexpected prefix mask {kwargs['segments']}")
            mask = kwargs["target_token_mask"]
            np.testing.assert_array_equal(mask, np.arange(prefix + target_rows) >= prefix)
            valid = kwargs["key_valid"]
            if valid is not None:
                np.testing.assert_array_equal(valid, torch.ones_like(valid))
            save("prefix_ends", (~mask).cumsum(0)[~mask])
            # Kernel ends count local K/V rows, cached prefix keys are separate.
            save("target_ends", mask.sum().expand_as(mask[mask]))

    def block(index, op, tensor):
        rows = tensor[0]
        prefix = len(values["text.condition"]) if step == 1 else 0
        if rows.shape != (prefix + target_rows, 4096):
            raise ValueError(f"Unexpected block shape {rows.shape}")
        key = f"transformer_blocks.{index}.{op}"
        # KernStride stops prefix prefill after the final K/V projection.
        if prefix and index < 31:
            save("prefix." + key, rows[:prefix])
        save(f"step.{step}." + key, rows[prefix:])

    def finish(pipe, index, timestep, kwargs):
        if index + 1 != step:
            raise ValueError("Unexpected scheduler order")
        save(f"step.{step}.latent", kwargs["latents"][0])
        return kwargs

    decode = pipe.vae.decode

    def pixels(*args, **kwargs):
        result = decode(*args, **kwargs)
        save("vae.clamped", result[0][0, :, 0].permute(1, 2, 0))
        return result

    text = getattr(pipe.text_encoder.model, "language_model", pipe.text_encoder.model)
    with ExitStack() as stack, torch.inference_mode():
        def hook(handle):
            stack.callback(handle.remove)

        hook(pipe.text_encoder.register_forward_pre_hook(inputs, with_kwargs=True))
        hook(text.layers[0].register_forward_pre_hook(
            lambda mod, args, kw: save("text.embedding", (args[0] if args else kw["hidden_states"])[0]),
            with_kwargs=True))
        first = text.layers[0]
        attn, mlp = first.self_attn, first.mlp
        phase, masks = [], []

        def record(name, x):
            save("text.layer.0." + name, x[0].flatten(1))

        def rope(module, args, kwargs):
            phase.extend(kwargs["position_embeddings"])
            masks.append(kwargs.get("attention_mask"))

        hook(attn.register_forward_pre_hook(rope, with_kwargs=True))
        for name, module in (("input_norm", first.input_layernorm), ("q_proj", attn.q_proj),
                             ("k_proj", attn.k_proj), ("v_proj", attn.v_proj), ("q_norm", attn.q_norm),
                             ("k_norm", attn.k_norm), ("post_norm", first.post_attention_layernorm),
                             ("gate", mlp.gate_proj), ("up", mlp.up_proj), ("down", mlp.down_proj)):
            hook(module.register_forward_hook(lambda m, a, y, name=name: record(name, y)))
        for name, module in (("attention", attn.o_proj), ("attention_residual", first.post_attention_layernorm),
                             ("swiglu", mlp.down_proj)):
            hook(module.register_forward_pre_hook(lambda m, a, name=name: record(name, a[0])))
        for i, layer in enumerate(text.layers):
            if i:
                for name, module in (("attention", layer.self_attn.o_proj),
                                     ("attention_residual", layer.post_attention_layernorm),
                                     ("swiglu", layer.mlp.down_proj)):
                    hook(module.register_forward_pre_hook(
                        lambda m, a, i=i, name=name: save(f"text.layer.{i}.{name}", a[0][0])))
            if i < attention_layers:
                hook(layer.self_attn.o_proj.register_forward_hook(
                    lambda m, a, y, i=i: save(f"text.layer.{i}.o_proj", y[0])))
            if 0 < i < attention_layers:
                for name, module in (("input_norm", layer.input_layernorm), ("q_proj", layer.self_attn.q_proj),
                                     ("k_proj", layer.self_attn.k_proj), ("v_proj", layer.self_attn.v_proj)):
                    hook(module.register_forward_hook(
                        lambda m, a, y, i=i, name=name: save(f"text.layer.{i}.{name}", y[0])))
            if i in mlp_layers:
                for name, module in (("post_norm", layer.post_attention_layernorm), ("gate", layer.mlp.gate_proj),
                                     ("up", layer.mlp.up_proj), ("down", layer.mlp.down_proj)):
                    hook(module.register_forward_hook(
                        lambda m, a, y, i=i, name=name: save(f"text.layer.{i}.{name}", y[0])))
            hook(layer.register_forward_hook(lambda m, a, y, i=i: save(f"text.layer.{i}", y[0])))
        txt = pipe.transformer.txt_in
        dit = pipe.transformer.transformer_blocks[0]
        da = dit.attn

        def prefix_save(name, y):
            if step == 1:
                save("prefix." + name, y[0, :len(values["text.condition"])])

        time = pipe.transformer.time_text_embed.timestep_embedder
        def time_save(name, y):
            if step == 1:
                save("prefix." + name, y[-1:])
        hook(time.linear_1.register_forward_pre_hook(lambda m, a: time_save("time", a[0])))
        for name, module in (("time_fc1", time.linear_1), ("time_act1", time.act),
                             ("time_fc2", time.linear_2), ("time_act2", pipe.transformer.modulation[0])):
            hook(module.register_forward_hook(lambda m, a, y, name=name: time_save(name, y)))
        dit_mlp = pipe.transformer.transformer_blocks[5].img_mlp
        for name, module in (("mlp5.input", dit_mlp.gate_layer), ("mlp5.swiglu", dit_mlp.out)):
            hook(module.register_forward_pre_hook(lambda m, a, name=name: prefix_save(name, a[0])))
        for name, module in (("mlp5.gate", dit_mlp.gate_layer), ("mlp5.up", dit_mlp.proj), ("mlp5.down", dit_mlp.out)):
            hook(module.register_forward_hook(lambda m, a, y, name=name: prefix_save(name, y)))
        for name, module in (("text_norm", txt.text_norm), ("in_proj", txt.in_layer), ("gelu", txt.act),
                             ("q_proj", da.to_q), ("k_proj", da.to_k), ("v_proj", da.to_v),
                             ("out_proj", da.to_out[0])):
            hook(module.register_forward_hook(lambda m, a, y, name=name: prefix_save(name, y)))
        for name, module in (("modulated", da.to_q), ("sdpa", da.to_out[0])):
            hook(module.register_forward_pre_hook(lambda m, a, name=name: prefix_save(name, a[0])))
        for name, module in (("q_rope", da.norm_q), ("k_rope", da.norm_k)):
            def rotary_hook(m, a, y, name=name):
                if step == 1:
                    z = y[:, :len(prefix_phase[0])].bfloat16()
                    prefix_save(name, apply_rotary_emb_qwen(z, prefix_phase[0], use_real=False).flatten(2))
            hook(module.register_forward_hook(rotary_hook))
        hook(pipe.transformer.register_forward_pre_hook(begin, with_kwargs=True))
        hook(pipe.transformer.transformer_blocks[0].register_forward_pre_hook(layout, with_kwargs=True))
        for i, layer in enumerate(pipe.transformer.transformer_blocks):
            hook(layer.img_norm2.register_forward_pre_hook(lambda m, a, i=i: block(i, "attention", a[0])))
            hook(layer.register_forward_hook(lambda m, a, y, i=i: block(i, "mlp", y)))
        hook(pipe.transformer.register_forward_hook(
            lambda m, a, y: save(f"step.{step}.positive", y[0][0, -target_rows:])))
        # decode() clamps to [-1, 1]. The native tap is before PNG clamping.
        if vae_checks is not None:
            # Compare immediately to avoid holding all full-resolution feature maps.
            def audit_vae(name, tensor):
                if name in vae_checks or tensor.dtype != torch.float32:
                    raise ValueError(f"Invalid VAE checkpoint {name}")
                target = tensor[0].reshape(tensor.size(1), -1).contiguous().numpy()
                actual = read_raw(out / f"vae.{name}.raw", "<f4").reshape(target.shape)
                if not np.isfinite(actual).all() or not np.isfinite(target).all():
                    raise ValueError(f"Non-finite VAE checkpoint {name}")
                value = metrics(actual, target)
                value["fp32_bit_differences"] = int(np.count_nonzero(actual.view("<u4") != target.view("<u4")))
                vae_checks[name] = value

            hook(pipe.vae.post_quant_conv.register_forward_pre_hook(lambda m, a: audit_vae("input", a[0])))
            for name, module in pipe.vae.named_modules():
                if name != "post_quant_conv" and not name.startswith("decoder."):
                    continue
                if (isinstance(module, torch.nn.Conv2d) or name.split(".")[-1].startswith("norm")
                        or name.rpartition(".")[0].rpartition(".")[2] in ("resnets", "up_blocks")):
                    hook(module.register_forward_hook(lambda m, a, y, n=name: audit_vae(n, y)))
                if name.endswith(".attentions.0.proj"):
                    hook(module.register_forward_pre_hook(lambda m, a, n=name: audit_vae(n + ".input", a[0])))

        hook(pipe.vae.decoder.register_forward_hook(
            lambda m, a, y: save("vae.pixels", y[0, :, 0].permute(1, 2, 0))))
        stack.enter_context(patch.object(pipe.vae, "decode", pixels))
        prediction = pipe(prompt=PROMPT, width=size, height=size, num_inference_steps=2,
                          latents=noise.clone(), output_type="np", use_kv_cache=True,
                          true_cfg_scale=1.0, callback_on_step_end=finish).images[0]
    # Reconstruct the two rotary outputs with the installed Transformers function.
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb
    with torch.inference_mode():
        def heads(x):
            return x.reshape(1, -1, x.shape[-1] // 128, 128).transpose(1, 2)

        def rotary(q, k):
            return tuple(t.transpose(1, 2).flatten(2) for t in
                         apply_rotary_pos_emb(heads(q), heads(k), *phase))

        def ref(name):
            return torch.from_numpy(values["text.layer.0." + name]).bfloat16()[None]

        for name, tensor in zip(("q_rope", "k_rope"), rotary(ref("q_norm"), ref("k_norm"))):
            record(name, tensor)

        if forward_only:
            return values, prediction

        def native(name):
            raw = read_raw(out / ("text." + name + ".raw"), "<u2")
            return torch.from_numpy(raw).view(torch.bfloat16).reshape(1, len(values["ids"]), -1)

        x = native("embedding")
        isolated = {}

        def source(name):
            return native("layer.0." + name)

        def replay(name, result):
            actual = native("layer.0") if name == "output" else source(name)
            if actual.shape != result.shape or not torch.isfinite(result).all():
                raise ValueError(f"Invalid replay at {name}")
            isolated[name] = metrics(actual[0].float().numpy(), result[0].float().numpy())

        replay("input_norm", first.input_layernorm(x))

        def projection_audit(i, layer):
            result = {}
            z = native(f"layer.{i}.input_norm")
            for name in ("q", "k", "v"):
                projection = getattr(layer.self_attn, name + "_proj")
                weight = projection.weight
                digest = hashlib.sha256(weight.contiguous().view(torch.uint16).numpy()).hexdigest()
                if digest != (out / f"layer.{i}.{name}_weight_sha256.raw").read_text():
                    raise ValueError(f"Different {name} weights")
                projected = projection(z)

                # Recompute only disputed elements to avoid a full double-precision GEMM.
                actual = native(f"layer.{i}.{name}_proj")
                result[name + "_proj"] = metrics(actual[0].float().numpy(), projected[0].float().numpy())
                if name != "v":
                    normalized = getattr(layer.self_attn, name + "_norm")(actual.view(-1, 128)).view_as(actual)
                    observed = native(f"layer.{i}.{name}_norm")
                    result[name + "_norm"] = metrics(observed[0].float().numpy(), normalized[0].float().numpy())
                row, col = torch.where(actual[0] != projected[0])
                if row.numel():
                    terms = z[0, row].double() * weight[col].double()
                    dot = terms.sum(-1)
                    rounded = dot.bfloat16()
                    result[name + "_proj"]["fp64"] = dict(
                        first=float(dot[0]), first_rounded=float(rounded[0]),
                        native_matches=int((actual[0, row, col] == rounded).sum()),
                        reference_matches=int((projected[0, row, col] == rounded).sum()))
            return result

        qkv = [projection_audit(i, layer) for i, layer in enumerate(text.layers) if i < attention_layers]
        isolated.update(qkv[0])
        for name, tensor in zip(("q_rope", "k_rope"), rotary(source("q_norm"), source("k_norm"))):
            replay(name, tensor)
        # Hold the normalized activations fixed while varying the phase and product rounding.
        angles = torch.from_numpy(read_raw(out / "phase.raw", "<f4").reshape(1, 1, -1, 64, 2))
        cos, sin = (v.repeat(1, 1, 1, 2) for v in angles.unbind(-1))
        for label, coeff, expected in zip(("cos", "sin"), (cos, sin), phase, strict=True):
            isolated["phase_" + label] = metrics(coeff.bfloat16().float().squeeze(1).numpy(),
                                                 expected.float().numpy())
        for name in ("q", "k"):
            y = heads(source(name + "_norm")).float()
            left, right = y.chunk(2, -1)
            rotated = torch.cat((-right, left), -1)
            target = heads(source(name + "_rope"))
            trials = {}
            for label, c, s in (("fp32", cos, sin), ("bf16", cos.bfloat16().float(), sin.bfloat16().float()),
                                ("reference", phase[0][:, None].float(), phase[1][:, None].float())):
                a, b = y * c, rotated * s
                for round_product in (False, True):
                    value = a.bfloat16() + b.bfloat16() if round_product else (a + b).bfloat16()
                    trials[label + ("_rounded" if round_product else "_single")] = int((value != target).sum())
            isolated[name + "_rope"]["mismatches_vs_native"] = trials

        layers = []
        for i, layer in enumerate(text.layers):
            prefix = f"layer.{i}"
            data = {k: native(prefix + "." + k) for k in
                    ("q_rope", "k_rope", "v_proj", "attention", "alternative", "attention_residual", "post_norm", "swiglu")}
            previous = native(f"layer.{i-1}") if i else x
            layers.append(analyze_layer(layer, data, previous, native(prefix), masks[0], bf16_exp))
            if i < attention_layers:
                layers[i]["qkv"] = qkv[i]
                layers[i]["input_norm"] = metrics(native(prefix + ".input_norm")[0].float().numpy(),
                                                  layer.input_layernorm(previous)[0].float().numpy())
                weight = layer.self_attn.o_proj.weight
                digest = hashlib.sha256(weight.contiguous().view(torch.uint16).numpy()).hexdigest()
                if digest != (out / f"{prefix}.o_weight_sha256.raw").read_text():
                    raise ValueError(f"Different {prefix} output weights")
                projected = native(prefix + ".o_proj")
                expected = layer.self_attn.o_proj(data["attention"])
                layers[i]["o_proj"] = metrics(projected[0].float().numpy(), expected[0].float().numpy())
                replayed = previous + projected
                layers[i]["residual_add"] = metrics(data["attention_residual"][0].float().numpy(),
                                                     replayed[0].float().numpy())
                if not torch.equal(replayed, data["attention_residual"]):
                    raise ValueError(f"Fused residual differs from BF16 add at {prefix}")
            if i in mlp_layers:
                names = ("attention_residual", *MLP_STAGES)
                actual = {k: native(prefix + "." + k) for k in names}
                target = {k: torch.from_numpy(values[f"text.{prefix}.{k}"]).bfloat16()[None] for k in names}
                layers[i]["channel_audit"] = audit_mlp(
                    layer, actual, target, native(prefix), values["text." + prefix],
                    len(values["ids"]) - len(values["text.condition"]), out, prefix)
        isolated["attention"] = layers[0]["attention"]
        residual = source("attention_residual")
        replay("attention_residual", x + attn.o_proj(source("attention")))
        replay("post_norm", first.post_attention_layernorm(residual))
        for name in ("gate", "up"):
            proj = getattr(mlp, name + "_proj")
            digest = hashlib.sha256(proj.weight.contiguous().view(torch.uint16).numpy()).hexdigest()
            if digest != (out / f"layer.0.{name}_sha256.raw").read_text():
                raise ValueError(f"Different layer 0 {name} weights")
            replay(name, proj(source("post_norm")))
        gate, up = source("gate"), source("up")
        replay("swiglu", mlp.act_fn(gate) * up)
        for name, g, u in (("gate_only", ref("gate"), up), ("up_only", gate, ref("up"))):
            predicted = mlp.act_fn(g) * u
            isolated["swiglu"][name] = metrics(predicted[0].float().numpy(), ref("swiglu")[0].float().numpy())
        digest = hashlib.sha256(mlp.down_proj.weight.contiguous().view(torch.uint16).numpy()).hexdigest()
        if digest != (out / "layer.0.down_sha256.raw").read_text():
            raise ValueError("Different layer 0 down weights")
        down = mlp.down_proj(source("swiglu"))
        replay("down", down)
        replay("output", residual + down)
        fused = native("layer.0")
        separate = residual + source("down")
        isolated["down_residual_add"] = metrics(fused[0].float().numpy(), separate[0].float().numpy())
        if not torch.equal(fused, separate):
            raise ValueError("Layer 0 fused residual differs from separate BF16 addition")
        prefix_audit = audit_prefix(pipe.transformer, out, values, prefix_phase[0], apply_rotary_emb_qwen, ordered_prefix)
    return values, prediction, isolated, layers, prefix_audit


def read_prefix_phase(out, rows, ordered):
    if not ordered:
        return None
    raw = read_raw(out / "prefix.phase.raw", "<f4").reshape(rows, 64, 2)
    if not np.isfinite(raw).all():
        raise ValueError("Invalid native prefix phase")
    return raw


def audit_prefix(transformer, out, values, phase, rotate, ordered):
    """Replay time conditioning, block zero attention and block five MLP on native operands."""
    raw_phase = read_prefix_phase(out, len(phase), ordered)
    txt, block = transformer.txt_in, transformer.transformer_blocks[0]
    attn = block.attn
    def read(key):
        bits = read_raw(out / (key + ".raw"), "<u2")
        return torch.from_numpy(bits).view(torch.bfloat16).reshape(values[key].shape)[None]

    x = {name: read("prefix." + name) for name in PREFIX_STAGES + MLP5}
    result = {}
    def check(name, y):
        if y.shape != x[name].shape or not torch.isfinite(y).all():
            raise ValueError(f"Invalid prefix replay at {name}")
        result[name] = metrics(x[name][0].float().numpy(), y[0].float().numpy())

    check("text_norm", txt.text_norm(read("text.condition")))
    check("in_proj", txt.in_layer(x["text_norm"]))
    check("gelu", txt.act(x["in_proj"]))
    check("input", txt.out_layer(x["gelu"]))
    time = transformer.time_text_embed.timestep_embedder
    # Preserve the two-row GEMM shape of the joint target/condition forward.
    for key, source, op in (("time_fc1", "time", time.linear_1), ("time_act1", "time_fc1", time.act),
                            ("time_fc2", "time_act1", time.linear_2), ("time_act2", "time_fc2", transformer.modulation[0]),
                            ("modulation", "time_act2", transformer.modulation[1])):
        check(key, op(x[source][0].repeat(2, 1))[-1:][None])
    scale, gate, scale2, gate2 = x["modulation"].chunk(4, -1)
    check("modulated", block.img_norm1(x["input"]) * (1 + scale))
    def heads(y):
        return y.unflatten(-1, (attn.heads, -1))
    for key in "qkv":
        check(key + "_proj", getattr(attn, "to_" + key)(x["modulated"]))
        if key != "v":
            norm = getattr(attn, "norm_" + key)(heads(x[key + "_proj"])).bfloat16()
            if raw_phase is not None:
                native = read_raw(out / f"prefix.{key}_norm.raw", "<u2")
                native = torch.from_numpy(native).view(torch.bfloat16).reshape_as(norm)
                result[key + "_norm"] = metrics(native[0].float().numpy(), norm[0].float().numpy())
                norm = native
                result["phase"] = metrics(raw_phase, torch.view_as_real(phase).float().numpy())
                candidate = rotate(norm, torch.view_as_complex(torch.from_numpy(raw_phase)), use_real=False)
                result[key + "_native_phase"] = metrics(x[key + "_rope"][0].float().numpy(),
                                                         candidate[0].flatten(1).float().numpy())
            check(key + "_rope", rotate(norm, phase, use_real=False).flatten(2))
    q, k, v = (heads(x[key]).transpose(1, 2) for key in ("q_rope", "k_rope", "v_proj"))
    mask = torch.ones(len(phase), len(phase), dtype=torch.bool).tril()[None, None]
    sdpa = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    check("sdpa", sdpa.transpose(1, 2).flatten(2))
    check("out_proj", attn.to_out[0](x["sdpa"]))
    x["residual"] = read("prefix.transformer_blocks.0.attention")
    check("residual", x["input"] + gate.tanh() * x["out_proj"])
    combined = x["input"].float() + gate.tanh().float() * x["out_proj"].float()
    result["single_round_residual"] = metrics(x["residual"][0].float().numpy(), combined[0].bfloat16().float().numpy())
    block5 = transformer.transformer_blocks[5]
    mlp = block5.img_mlp
    skip = read("prefix.transformer_blocks.5.attention")
    check("mlp5.input", block5.img_norm2(skip) * (1 + scale2))
    check("mlp5.gate", mlp.gate_layer(x["mlp5.input"]))
    check("mlp5.up", mlp.proj(x["mlp5.input"]))
    check("mlp5.swiglu", mlp.activation_fn(x["mlp5.gate"]) * x["mlp5.up"])
    check("mlp5.down", mlp.out(x["mlp5.swiglu"]))
    x["mlp5.output"] = read("prefix.transformer_blocks.5.mlp")
    check("mlp5.output", skip + gate2.tanh() * x["mlp5.down"])
    replay = skip + gate2.tanh() * mlp(block5.img_norm2(skip) * (1 + scale2))
    actual = x["mlp5.output"][0].float().numpy()
    result["mlp5.local"] = metrics(actual, replay[0].float().numpy())
    result["mlp5.propagated"] = metrics(replay[0].float().numpy(), values["prefix.transformer_blocks.5.mlp"])
    return result


def audit_mlp(layer, actual, target, output, reference, row, out, prefix):
    """Replay each boundary on native operands. Attribute the first retained token in execution order."""
    mlp = layer.mlp
    channel = 2276
    weights = {}
    for name in ("gate", "up", "down"):
        w = getattr(mlp, name + "_proj").weight
        digest = hashlib.sha256(w.contiguous().view(torch.uint16).numpy()).hexdigest()
        if digest != (out / f"{prefix}.{name}_sha256.raw").read_text():
            raise ValueError(f"Different {prefix} {name} weights")
        weights[name] = w

    def compare(a, b):
        return metrics(a[0].float().numpy(), b[0].float().numpy())

    residual = actual["attention_residual"]
    norm = layer.post_attention_layernorm(residual)
    z = actual["post_norm"]
    gate, up = mlp.gate_proj(z), mlp.up_proj(z)
    active = mlp.act_fn(actual["gate"]) * actual["up"]
    down = mlp.down_proj(actual["swiglu"])
    if not torch.equal(residual + actual["down"], output):
        raise ValueError(f"Unfused projection does not reproduce {prefix} residual")
    local = {name: compare(actual[name], value) for name, value in
             zip(MLP_STAGES, (norm, gate, up, active, down), strict=True)}
    local["down_channel"] = compare(actual["down"][:, :, channel], down[:, :, channel])

    def point(x):
        return float(x[0, row, channel])

    # Each step replaces one more reference operand. Keep full matrix shapes.
    residual_ref = target["attention_residual"]
    ref_out = float(reference[row, channel])
    stages = dict(reference=ref_out,
                  residual_skip=point(residual + target["down"]),
                  residual_input=point(residual + mlp(norm)),
                  norm=point(residual + mlp.down_proj(mlp.act_fn(gate) * up)),
                  gate=point(residual + mlp.down_proj(mlp.act_fn(actual["gate"]) * up)),
                  up=point(residual + mlp.down_proj(active)),
                  swiglu=point(residual + down),
                  down=point(output))
    if point(residual_ref + target["down"]) != ref_out:
        raise ValueError("Reference residual mismatch")
    w = weights["down"][channel].double()
    def dot(y):
        return float(y[0, row].double() @ w)

    # Keep the projection and activation arithmetic fixed while switching the
    # incoming residual. Then switch the local operators in execution order.
    replay_gate = mlp.gate_proj(norm)
    replay_up = mlp.up_proj(norm)
    path = dict(reference=dot(target["swiglu"]),
                upstream=dot(mlp.act_fn(replay_gate) * replay_up),
                norm=dot(mlp.act_fn(gate) * up),
                gate=dot(mlp.act_fn(actual["gate"]) * up),
                up=dot(active), swiglu=dot(actual["swiglu"]))
    # Average the two replacement orders to share the gate/up interaction.
    gate_first = dot(mlp.act_fn(replay_gate) * target["up"])
    up_first = dot(mlp.act_fn(target["gate"]) * replay_up)
    gate_share = ((gate_first - path["reference"]) + (path["upstream"] - up_first)) / 2
    shares = dict(gate=gate_share, up=path["upstream"] - path["reference"] - gate_share)
    products = {k: d["swiglu"][0, row].double() * w for k, d in (("native", actual), ("reference", target))}
    diff = products["native"] - products["reference"]
    top = []
    for j in diff.abs().topk(8).indices.tolist():
        item = dict(index=j, weight=float(w[j]), delta=float(diff[j]))
        for key, d in (("native", actual), ("reference", target)):
            item[key] = {name: float(d[name][0, row, j]) for name in ("gate", "up", "swiglu")}
        item["same_input"] = dict(gate=float(gate[0, row, j]), up=float(up[0, row, j]),
                                  swiglu=float(active[0, row, j]))
        top.append(item)
    # FP64 channel sums before the projection and residual BF16 rounding boundaries.
    dots = {}
    for key, d in (("native", actual), ("reference", target)):
        exact = products[key].sum()
        dots[key] = dict(fp64=float(exact), rounded=float(exact.bfloat16()), down=point(d["down"]),
                         skip=point(d["attention_residual"]))
    return dict(row=row, channel=channel, same_input=local, output_by_replacement=stages,
                dots=dots, same_input_down=point(down), fp64_activation_delta=float(diff.sum()),
                fp64_by_replacement=path, upstream_split=shares, top=top)


def analyze_layer(layer, data, previous, output, mask, bf16_exp):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def heads(name):
        x = data[name]
        return x.view(1, x.size(1), -1, 128).transpose(1, 2)

    def compare(a, b):
        if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("Invalid replay operands")
        return metrics(a[0].float().numpy(), b[0].float().numpy())

    attn = layer.self_attn
    if attn.config._attn_implementation != "sdpa":
        raise ValueError("Expected the Transformers SDPA backend")
    q, k, v = heads("q_rope"), heads("k_rope"), heads("v_proj")
    ref = sdpa_attention_forward(attn, q, k, v, mask, scaling=attn.scaling)[0].flatten(2)
    k, v = [t.repeat_interleave(attn.num_key_value_groups, dim=1).float() for t in (k, v)]
    scores = (q.float() @ k.mT) * attn.scaling
    scores.masked_fill_(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    total = weights.sum(-1, keepdim=True)
    probs = weights / total
    # Isolate the numerator and denominator effects of the ARM BF16 exponential.
    x = (scores - scores.amax(-1, keepdim=True)).clamp(min=-88)
    n = (x * float.fromhex("0x1.715476p+0")).round()
    r = torch.addcmul(x, n, torch.full_like(n, -float.fromhex("0x1.62e43p-1")))
    c = torch.addcmul(torch.full_like(r, float.fromhex("0x1.017d34p-1")), r,
                      torch.full_like(r, float.fromhex("0x1.5592ecp-3")))
    cubic = torch.addcmul(1 + r, r * r, c) * torch.exp2(n)
    cubic.masked_fill_(x < -float.fromhex("0x1.5ebb82p+6"), 0)
    cubic_total = cubic.sum(-1, keepdim=True)
    cubic_pv = cubic.bfloat16().float() @ v

    def trial(y):
        return compare(y.bfloat16().transpose(1, 2).flatten(2), ref)

    residual = data["attention_residual"]
    # Separate sensitivity to FP32 reduction order from the BF16 rounding point.
    precise = (q.double() @ k.double().mT) * attn.scaling
    precise.masked_fill_(torch.ones_like(precise, dtype=torch.bool).triu(1), -torch.inf)
    precise_w = (precise - precise.amax(-1, keepdim=True)).exp()
    # How much does replacing only this attention output move the layer result?
    corrected = previous + attn.o_proj(ref)
    native_residual = previous + attn.o_proj(data["attention"])
    def finish(x):
        return x + layer.mlp(layer.post_attention_layernorm(x))
    return dict(attention=compare(data["attention"], ref),
                attention_effect=compare(finish(native_residual), finish(corrected)),
                fp64_bf16_exp=trial((precise_w.bfloat16().double() @ v.double()) / precise_w.sum(-1, keepdim=True)),
                metal_online=compare(data["alternative" if bf16_exp else "attention"], ref),
                metal_bf16_exp=compare(data["attention" if bf16_exp else "alternative"], ref),
                fp32=trial(probs @ v),
                bf16_exp=trial((weights.bfloat16().float() @ v) / total),
                cubic_both=trial(cubic_pv / cubic_total),
                cubic_numerator=trial(cubic_pv / total),
                cubic_denominator=trial((weights.bfloat16().float() @ v) / cubic_total),
                bf16_prob=trial(probs.bfloat16().float() @ v),
                projection=compare(residual, native_residual),
                post_norm=compare(data["post_norm"], layer.post_attention_layernorm(residual)),
                mlp=compare(output, residual + layer.mlp(data["post_norm"])),
                down=compare(output, residual + layer.mlp.down_proj(data["swiglu"])))


def metrics(actual, ref):
    if actual.shape != ref.shape:
        raise ValueError(f"Metric shape mismatch: {actual.shape} vs {ref.shape}")
    if not np.isfinite(actual).all() or not np.isfinite(ref).all():
        raise ValueError("Non-finite metric input")
    err = np.abs(actual.astype(np.float64) - ref)
    first = np.flatnonzero(err)
    diff = None
    if first.size:
        i = int(first[0])
        diff = dict(index=[int(j) for j in np.unravel_index(i, err.shape)],
                    native=float(actual.flat[i]), reference=float(ref.flat[i]))
    return dict(shape=list(ref.shape), mae=float(err.mean()), maximum=float(err.max()),
                rmse=float(np.sqrt(np.mean(err**2))), different=int(first.size), first=diff)


PROMPT = "A single bright red apple on a white table, studio photograph."


def default_image(cli, model, directory, output, packed_model, size):
    """Exercise automatic selection without forcing an ordered kernel."""
    noise = torch.randn(1, (size // 16) ** 2, 64, generator=torch.Generator().manual_seed(42)).bfloat16()
    initial = directory / "noise.f32"
    noise.float().numpy().tofile(initial)
    out = directory / "native"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KS_IMAGE_", "KS_VISION_"))}
    env["KS_IMAGE_LAYER_AUDIT"] = "1"
    subprocess.run([cli, "image", "generate", packed_model or model, "--prompt", PROMPT, "--steps", "2",
                    "--width", str(size), "--height", str(size), "--noise-f32", initial, "--output", out],
                   check=True, timeout=600, env=env)
    info = json.loads((out / "manifest.json").read_text())
    manifest(info, q4=False, size=size)
    png_bytes(out, size, size)
    if info["dit_ordered_mma"] is not True or bool(packed_model) != (info.get("dit_layout") == "dot32-mma-v1"):
        raise ValueError("Expected automatic BF16 MMA selection")
    pipe = diffusers.QwenImage21Pipeline.from_pretrained(
        model, dtype={"default": torch.bfloat16, "vae": torch.float32}, local_files_only=True)
    values, prediction = capture(pipe, noise, out, True, range(1, 36), 36, None, forward_only=True, size=size)
    np.testing.assert_array_equal(pipe.scheduler.sigmas.numpy(), np.float32(info["sigmas"]))
    mismatches = []
    lines = (out / "layers.sha256").read_text().splitlines()
    for expected, line in zip(keys(None), lines, strict=True):
        key, count, digest = line.split()
        if expected != key:
            raise ValueError(f"Unexpected checkpoint {key}, expected {expected}")
        x = torch.from_numpy(values[key])
        if key != "vae.pixels":
            x = x.bfloat16().view(torch.int16)
        raw = x.numpy().tobytes()
        if len(raw) != int(count) or hashlib.sha256(raw).hexdigest() != digest:
            mismatches.append(key)
    rgb = metrics(np.asarray(Image.open(out / "image.png")), np.rint(prediction[:, :, :3] * 255).astype(np.uint8))
    result = dict(snapshot=info["snapshot_id"], checkpoints=len(lines), mismatches=mismatches, rgb=rgb)
    if output:
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False))
    if mismatches or rgb["different"]:
        raise ValueError("Default prediction differs from Diffusers")


def comparison_order(checkpoints, layer_count, attention_layers, mlp_layers):
    # Select the CPU hooks, preserving the validated native execution order.
    selected = set(keys(None))
    selected.update("prefix." + name for name in PREFIX_STAGES + MLP5)
    selected.update("text.layer.0." + name for name in LAYER0)
    for i in range(1, layer_count):
        ops = ["attention", "attention_residual"]
        if i < attention_layers:
            ops.extend(("input_norm", "q_proj", "k_proj", "v_proj", "o_proj"))
        ops.extend(MLP_STAGES if i in mlp_layers else ("swiglu",))
        selected.update(f"text.layer.{i}.{op}" for op in ops)
    missing = selected.difference(checkpoints)
    if missing:
        raise ValueError(f"Missing checkpoints {missing}")
    return [key for key in checkpoints if key in selected]


def reference_options(packed, dot32, bf16_exp, mma):
    if packed:
        if dot32 not in (None, "dit_reduce") or mma is False:
            raise ValueError("Prepacked BF16 requires ordered MMA and dit_reduce")
        return "dit_reduce", True, True
    return dot32 or "off", bf16_exp, mma


def check_bf16_dispatch(info, dot32, mma, packed_model):
    if info["dit_ordered"] is not (dot32 == "dit_reduce"):
        raise ValueError("Unexpected BF16 ordered dispatch")
    if mma is not None and info["dit_ordered_mma"] is not mma:
        raise ValueError("Unexpected BF16 MMA selection")
    if "mlp_layout" in info or bool(packed_model) != ("dit_layout" in info):
        raise ValueError("Unexpected BF16 reference layout")


def compare(cli, model, directory, output, limits, bf16_exp, dot32, ordered_vae=False, metal_vae=False, mma=None, packed_model=None):
    audit_vae = ordered_vae or metal_vae
    noise = torch.randn(1, 64, 64, generator=torch.Generator().manual_seed(42)).bfloat16()
    initial = directory / "noise.f32"
    noise.float().numpy().tofile(initial)
    out = directory / "native"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KS_IMAGE_", "KS_VISION_"))}
    env.update(KS_IMAGE_LAYER_AUDIT="reference", KS_IMAGE_DOT32=dot32, KS_IMAGE_BF16_EXP=str(int(bf16_exp)))
    if mma is not None:
        env["KS_IMAGE_ORDERED_MMA"] = str(int(mma))
    if audit_vae:
        env["KS_IMAGE_VAE_AUDIT"] = "metal" if metal_vae else "ordered"
    command = [cli, "image", "generate", packed_model or model, "--prompt", PROMPT, "--steps", "2",
               "--width", "128", "--height", "128", "--noise-f32", initial]
    if metal_vae:
        production = directory / "production"
        plain = {k: v for k, v in env.items() if k not in ("KS_IMAGE_LAYER_AUDIT", "KS_IMAGE_VAE_AUDIT")}
        subprocess.run([*command, "--output", production], check=True, timeout=600, env=plain)
        plain_info = json.loads((production / "manifest.json").read_text())
        check_bf16_dispatch(plain_info, dot32, mma, packed_model)
        backend = plain_info["vae_backend"]
        if backend != "Metal-ordered" or {f.name for f in production.iterdir()} != {"image.png", "manifest.json"}:
            raise ValueError("Expected exact Metal decoding without audit files")
    subprocess.run([*command, "--output", out], check=True, timeout=600, env=env)
    report = json.loads((out / "manifest.json").read_text())
    check_bf16_dispatch(report, dot32, mma, packed_model)
    if metal_vae:
        paired_run(report, plain_info, q4=False)
        png_bytes(production, 128, 128)
    else:
        manifest(report, q4=False, cpu_vae=ordered_vae)
    png_bytes(out, 128, 128)
    checkpoints = [key for key, _ in reference_records(out, q4=False, dot32=dot32)]
    pipe = diffusers.QwenImage21Pipeline.from_pretrained(
        model, dtype={"default": torch.bfloat16, "vae": torch.float32}, local_files_only=True)
    if (pipe.vae.dtype != torch.float32 or pipe.text_encoder.dtype != torch.bfloat16
            or pipe.transformer.dtype != torch.bfloat16):
        raise ValueError("Reference precision mismatch")
    text = getattr(pipe.text_encoder.model, "language_model", pipe.text_encoder.model)
    attention_layers = len(text.layers) if dot32 in ("all", "dit", "dit_input", "dit_proj", "dit_mlp", "dit_reduce") else 16
    mlp_layers = range(1, len(text.layers)) if dot32 in ("mlp", "all", "dit", "dit_input", "dit_proj", "dit_mlp", "dit_reduce") else MLP_LAYERS
    vae_checks = {} if audit_vae else None
    values, prediction, isolated, layers, prefix_audit = capture(
        pipe, noise, out, bf16_exp, mlp_layers, attention_layers, vae_checks, ordered_prefix=dot32 == "dit_reduce")
    np.testing.assert_array_equal(pipe.scheduler.sigmas.numpy(), np.float32(report["sigmas"]))
    stages = {}
    structural = ("ids", "causal_ends", "prefix_ends", "target_ends")
    ordered = comparison_order(checkpoints, len(layers), attention_layers, mlp_layers)
    for key in [*structural, *ordered, "vae.rgb", "vae.alpha", "png", "png.uint8"]:
        if key in ("vae.rgb", "vae.alpha"):
            channels = slice(0, 3) if key == "vae.rgb" else slice(3, 4)
            actual = np.clip(native_vae[:, :, channels], -1, 1)
            ref = values["vae.clamped"][:, :, channels]
        elif key == "png.uint8":
            actual = np.asarray(Image.open(out / "image.png"), dtype=np.uint8)
            ref = np.rint(prediction[:, :, :3] * 255).astype(np.uint8)
        elif key == "png":
            actual = np.asarray(Image.open(out / "image.png"), dtype=np.float32) / 255
            ref = prediction[:, :, :3]
        else:
            ref = values[key]
            raw = (out / (key + ".raw")).read_bytes()
            if key in structural:
                actual = np.frombuffer(raw, "<u4")
            else:
                if key == "vae.pixels":
                    actual = np.frombuffer(raw, "<f4")
                else:
                    actual = (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4")
                actual = actual.reshape(ref.shape)
                if key == "vae.pixels":
                    native_vae = actual
        if key in structural or key == "noise":
            np.testing.assert_array_equal(actual, ref, err_msg=key)
        if actual.shape != ref.shape or not np.isfinite(ref).all() or not np.isfinite(actual).all():
            raise ValueError(f"Invalid shape or non-finite values at {key}")
        stages[key] = metrics(actual, ref)
        if key in ordered and key != "vae.pixels":
            # Include signed zeros. A numeric comparison alone treats -0 as +0.
            bits = np.frombuffer(raw, "<u2")
            expected = torch.from_numpy(ref).bfloat16().view(torch.uint16).numpy().reshape(-1)
            stages[key]["bf16_bit_differences"] = int(np.count_nonzero(bits != expected))
        if key.startswith("text.layer.") and (key.count(".") == 2 or key.endswith((".attention_residual", ".swiglu"))):
            delta = actual.astype(np.float64) - ref
            peak = np.unravel_index(np.abs(delta).argmax(), delta.shape)
            retained = delta[-len(values["text.condition"]):]
            location = np.unravel_index(np.abs(retained).argmax(), retained.shape)
            stages[key].update(retained_peak=[int(location[0] + len(delta) - len(retained)), int(location[1])],
                               retained_max=float(np.abs(retained).max()), peak=[int(j) for j in peak], native_peak=float(actual[peak]),
                               reference_peak=float(ref[peak]),
                               retained_rmse=float(np.sqrt(np.mean(retained ** 2))))
    unknown = limits.keys() - stages.keys()
    if unknown:
        raise ValueError(f"Unknown checkpoints {unknown}")
    first_excess = next((k for k, v in stages.items() if k in limits and v["rmse"] > limits[k]), None)
    source = metadata.distribution("diffusers").read_text("direct_url.json")
    revision = json.loads(source or "{}").get("vcs_info", {}).get("commit_id")
    result = dict(dot32=dot32, bf16_exp=bf16_exp, diffusers_commit=revision, diffusers=diffusers.__version__,
                  transformers=transformers.__version__, torch=torch.__version__,
                  snapshot=report["snapshot_id"], sigmas=report["sigmas"], prompt=PROMPT,
                  noise_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(), condition_kv=report["condition_kv"],
                  first_difference=next((k for k, v in stages.items() if k != "png" and v["different"]), None),
                  rmse_limits=limits, first_rmse_excess=first_excess, stages=stages, same_input=isolated, text_layers=layers, prefix_same_input=prefix_audit)
    checked = {k: v["bf16_bit_differences"] for k, v in stages.items() if "bf16_bit_differences" in v}
    result["bf16_checkpoints"] = len(checked)
    result["dit_ordered_mma"] = report.get("dit_ordered_mma", False)
    result["first_bf16_bit_difference"] = next((k for k, count in checked.items() if count), None)
    if audit_vae:
        if report.get("vae_backend") != ("Metal-ordered" if metal_vae else "CPU-Accelerate-audit") or len(vae_checks) != 106:
            raise ValueError("Incomplete or wrong VAE backend audit")
        vae_checks["pixels"] = dict(stages["vae.pixels"])
        vae_checks["pixels"]["fp32_bit_differences"] = int(np.count_nonzero(
            native_vae.view("<u4") != values["vae.pixels"].view("<u4")))
        result["vae_backend"] = report["vae_backend"]
        result["vae_checks"] = vae_checks
        result["first_vae_bit_difference"] = next(
            (k for k, v in vae_checks.items() if v["fp32_bit_differences"]), None)
    if metal_vae:
        rgb = np.asarray(Image.open(production / "image.png"), dtype=np.uint8)
        result["production_rgb"] = metrics(rgb, np.rint(prediction[:, :, :3] * 255).astype(np.uint8))
    report_json = json.dumps(result, indent=2 if output else None, allow_nan=False)
    if output:
        output.write_text(report_json + "\n")
        print(json.dumps(dict(first_difference=result["first_difference"], rgb_uint8=stages["png.uint8"],
                              png_vs_float=stages["png"]), allow_nan=False))
    else:
        print(report_json)
    if dot32 == "dit_reduce" and bf16_exp and result["first_bf16_bit_difference"]:
        raise ValueError(f"BF16 bit mismatch at {result['first_bf16_bit_difference']}")
    if audit_vae and (result["first_vae_bit_difference"] or stages["png.uint8"]["different"]):
        raise ValueError(f"VAE mismatch at {result['first_vae_bit_difference'] or 'png.uint8'}")
    if metal_vae and result["production_rgb"]["different"]:
        raise ValueError("Production Metal RGB differs from Diffusers")
    if first_excess:
        raise ValueError(f"RMSE exceeds limit at {first_excess}")
    for name in ("q_rope", "k_rope"):
        if isolated[name]["mismatches_vs_native"]["bf16_rounded"]:
            raise ValueError(f"{name} diverged from BF16 products with native phases")
    if stages["png"]["mae"] >= 0.01 or stages["png"]["rmse"] >= 0.02:
        raise ValueError("RGB error exceeds fixed fixture tolerances")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("model", type=Path)
    selection = parser.add_mutually_exclusive_group()
    for size in (256, 512):
        selection.add_argument(f"--default-{size}", action="store_const", const=size, dest="default_size",
                               help=f"Check automatic {size}x{size} BF16 MMA against Diffusers")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--rmse-limits", type=Path, help="JSON map from checkpoint names to maximum RMSE")
    parser.add_argument("--bf16-exp", action="store_true", help="Use BF16 exponential weights for short text SDPA")
    parser.add_argument("--packed-model", type=Path, help="Use prepacked BF16 only for Metal, keep Diffusers on the original")
    parser.add_argument("--mma", action=argparse.BooleanOptionalAction, help="Require ordered MMA or scalar dot32")
    parser.add_argument("--dot32", choices=("off", "k", "kq", "qkv", "qkvo", "mlp0", "down0", "mlp", "all", "dit", "dit_input", "dit_proj", "dit_mlp", "dit_reduce"),
                        help="all extends ordered attention and 4096-wide RMSNorm to all text layers")
    vae = parser.add_mutually_exclusive_group()
    vae.add_argument("--metal-vae", action="store_true",
                     help="Audit ordered FP32 Metal decoding and require exact RGB bytes")
    vae.add_argument("--ordered-vae", action="store_true",
                        help="Audit the CPU Accelerate FP32 decoder and require exact RGB bytes")
    args = parser.parse_args()
    from model_lock import hold_for_process
    hold_for_process()
    if not args.default_size:
        try:
            args.dot32, args.bf16_exp, args.mma = reference_options(
                args.packed_model, args.dot32, args.bf16_exp, args.mma)
        except ValueError as error:
            parser.error(str(error))
    if args.mma is not None and args.dot32 != "dit_reduce":
        parser.error("MMA comparison requires --dot32 dit_reduce")
    if (args.ordered_vae or args.metal_vae) and (args.dot32 != "dit_reduce" or not args.bf16_exp):
        parser.error("VAE audit requires --dot32 dit_reduce --bf16-exp")
    limits = json.loads(args.rmse_limits.read_text()) if args.rmse_limits else {}
    if not isinstance(limits, dict) or any(type(x) not in (float, int) or not np.isfinite(x) or x < 0
                                           for x in limits.values()):
        parser.error("Expected nonnegative finite RMSE limits")
    torch.set_num_threads(8)
    with tempfile.TemporaryDirectory() as tmp:
        if args.default_size:
            if args.default_size == 512 and not args.packed_model:
                parser.error("--default-512 requires --packed-model with prepacked BF16 weights")
            if (args.mma is not None or args.dot32 not in (None, "off") or args.bf16_exp or args.ordered_vae or
                    args.metal_vae or args.rmse_limits):
                parser.error("Default image audit checks unforced selection and exact checkpoint hashes")
            default_image(args.executable.resolve(), args.model, Path(tmp), args.report, args.packed_model, args.default_size)
            raise SystemExit(0)
        compare(args.executable.resolve(), args.model, Path(tmp), args.report, limits, args.bf16_exp, args.dot32,
                args.ordered_vae, args.metal_vae, args.mma, args.packed_model)
