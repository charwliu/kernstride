"""Trace DiT feed-forward error on the two-step 64-row Q4 reference fixture."""
import numpy as np
import torch

from image21_checks import read_raw


def operand(folder, key, rows=64, width=4096):
    raw = read_raw(folder / (key + ".raw"), "<u2")
    return torch.from_numpy(raw).view(torch.bfloat16).reshape(1, rows, width)


def error(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError("Mismatched MLP trace shapes")
    delta = actual.float() - expected.float()
    return dict(different=int((actual.view(torch.int16) != expected.view(torch.int16)).sum()),
                rmse=float(delta.square().mean().sqrt()), maximum=float(delta.abs().max()))


@torch.inference_mode()
def replay_block(block, folder, step, index, reference=None):
    """Separate local errors from propagated errors, holding residual and gate fixed."""
    tag = f"step.{step}."
    base = tag + f"transformer_blocks.{index}."
    mod = operand(folder, tag + "modulation", 1, 16384)
    scale, gate = mod.chunk(4, dim=-1)[2:]
    skip = operand(folder, base + "attention")
    x = operand(folder, base + "mlp.input")
    g, u, h = (operand(folder, base + "mlp." + name, width=12288) for name in ("gate", "up", "swiglu"))
    d = operand(folder, base + "mlp.down")
    y = operand(folder, base + "mlp")
    mlp = block.img_mlp
    rg, ru = mlp.gate_layer(x), mlp.proj(x)
    act, correct = mlp.activation_fn(g), mlp.activation_fn(rg)
    gain = gate.tanh()

    def add(value):
        return skip + gain * value

    # The local down comparison uses captured SwiGLU. For branch isolation
    # both variants use the same reference down projection and residual.
    rd = mlp.out(h)
    result = dict(local=dict(input=error(x, block.img_norm2(skip) * (1 + scale)),
                             gate=error(g, rg), up=error(u, ru), swiglu=error(h, act * u),
                             down=error(d, rd), residual=error(y, add(d))))
    if reference is not None:
        result["natural"] = {}
        for name, value in (("attention", skip), ("mlp.input", x), ("mlp.gate", g), ("mlp.up", u),
                            ("mlp.swiglu", h), ("mlp.down", d), ("mlp", y)):
            result["natural"][name] = error(value, operand(reference, base + name, width=value.shape[-1]))
        exact = mlp.out(correct * ru)
        result["propagation"] = dict(
            gate_only=error(add(mlp.out(act * ru)), add(exact)),
            up_only=error(add(mlp.out(correct * u)), add(exact)),
            both=error(add(rd), add(exact)), down_only=error(y, add(rd)),
            total=error(y, add(exact)), swiglu=error(h, correct * ru), down=error(d, exact))
    return result


@torch.inference_mode()
def trace_attention_mlp(block, fast, ordered):
    """Replay step 1 only. Later steps already have different incoming latents."""
    def read(folder, name):
        return operand(folder, "step.1." + name)

    def shared(key, rows=64, width=4096):
        left, right = (operand(f, key, rows, width) for f in (fast, ordered))
        if error(left, right)["different"]:
            raise ValueError(f"Block 0 replay requires identical {key}")
        return left

    def heads(x):
        return x.reshape(1, -1, 32, 128).transpose(1, 2)

    residual = shared("step.1.input")
    shared("step.1.modulated")
    _, att_gate, scale, mlp_gate = shared("step.1.modulation", 1, 16384).chunk(4, dim=-1)
    pk, pv = (shared("prefix." + name, -1) for name in ("k_rope", "v_proj"))
    prefix = "transformer_blocks.0."
    target = read(ordered, prefix + "mlp")
    observed = read(fast, prefix + "mlp")
    delta = (observed.float() - target.float()).square()[0]
    channel = int(delta.sum(0).argmax())
    row = int(delta[:, channel].argmax())
    share = float(delta[:, channel].sum() / delta.sum()) if delta.sum() else 0.
    result = dict(row=row, channel=channel, channel_squared_error_share=share, variants={})

    def value(x):
        return float(x[0, row, channel])

    def record(name, projection):
        skip = residual + att_gate.tanh() * projection
        x = block.img_norm2(skip) * (1 + scale)
        down = block.img_mlp(x)
        branch = mlp_gate.tanh() * down
        total = skip.float() + branch.float()
        output = total.bfloat16()
        result["variants"][name] = dict(
            attention=error(skip, read(ordered, prefix + "attention")),
            mlp=error(output, target), skip=value(skip), down=value(down),
            branch=value(branch), before_rounding=value(total), output=value(output))
        return skip, output

    # A letter denotes a fast operand. Keep reference output projection
    # and MLP throughout the eight combinations to isolate Q/K/V effects.
    for mask in range(8):
        name = "".join(c for i, c in enumerate("qkv") if mask & (1 << i)) or "ordered"
        q, k, v = (read(fast if mask & (1 << i) else ordered, key)
                   for i, key in enumerate(("q_rope", "k_rope", "v_proj")))
        sdpa = torch.nn.functional.scaled_dot_product_attention(
            heads(q), heads(torch.cat((pk, k), 1)), heads(torch.cat((pv, v), 1))).transpose(1, 2).flatten(2)
        projection = block.attn.to_out[0](sdpa)
        skip, output = record(name, projection)
        result["variants"][name]["sdpa"] = error(sdpa, read(ordered, "sdpa"))
        if mask in (0, 7) and error(sdpa, read(fast if mask else ordered, "sdpa"))["different"]:
            raise ValueError(f"Block 0 SDPA replay mismatch at {name}")
        if not mask and (error(projection, read(ordered, "out_proj"))["different"]
                         or error(skip, read(ordered, prefix + "attention"))["different"]
                         or error(output, target)["different"]):
            raise ValueError("Ordered attention/MLP replay mismatch")

    skip, output = record("qkv_out", read(fast, "out_proj"))
    if error(skip, read(fast, prefix + "attention"))["different"]:
        raise ValueError("Fast attention residual replay mismatch")
    result["local_mlp"] = error(observed, output)
    result["observed"] = dict(mlp=error(observed, target), output=value(observed))
    return result
