"""Check Qwen3-TTS configuration, tensor manifests and a failed Metal batch independently."""
import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


build, base, *custom = (Path(arg).resolve() for arg in sys.argv[1:])
exe = build / "kernstride"
api = ctypes.CDLL(str(build / "libks_inference.dylib"))
api.ks_model_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_char_p]
api.ks_model_open.restype = ctypes.c_void_p
api.ks_error_message.restype = ctypes.c_char_p


def link_snapshot(root, component, snapshot=base):
    # Only metadata is needed for the rejected component. Never modify the source.
    for folder in ("", "speech_tokenizer"):
        (root / folder).mkdir(exist_ok=True)
        for source in (snapshot / folder).iterdir():
            if source.name == "speech_tokenizer" or source.relative_to(snapshot) == component:
                continue
            (root / folder / source.name).symlink_to(source)


def fixture(root, component):
    link_snapshot(root, component)
    source = base / component
    with source.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    return header, source.stat().st_size - 8 - length


def write_header(path, header, payload):
    data = json.dumps(header).encode()
    data += b" " * (-len(data) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(data)))
        f.write(data)
        f.truncate(f.tell() + payload)


def reference_checks(root, key):
    # A valid buffer reaches the intentionally missing encoder tensor.
    # Invalid buffers must fail before any Metal batch or audio event.
    sample = struct.pack("<f", 0.1)

    def trial(pcm, frames=24000, rate=24000, valid=False):
        (root / "reference.pcm").write_bytes(pcm)
        request = dict(model=str(root), voice="clone", language="chinese", text="你好",
                       reference=str(root / "reference"), reference_frames=frames, reference_sample_rate=rate,
                       transcript="参考", mode="icl")
        result = subprocess.run([exe, "--qwen-tts-worker"], input=json.dumps(request) + "\n",
                                text=True, capture_output=True, timeout=60)
        assert result.returncode == 1, (result.returncode, result.stderr)
        assert "autorelease pool" not in result.stderr.lower(), result.stderr
        event = json.loads(result.stdout)
        assert event["type"] == "speech.error", event
        if valid:
            assert event["message"] == "Missing " + key, event
        else:
            assert event["code"] == "invalid_speech_audio", event

    trial(sample * 24000, valid=True)
    trial(bytes(96000))
    trial(struct.pack("<f", -0.0001) * 24000)
    for bad in (float("nan"), float("inf"), -float("inf")):
        trial(sample * 23999 + struct.pack("<f", bad))
    trial(sample * 48000)
    trial(sample * 24001)
    trial(sample * 24000 + b"\0")
    # 48,001 source frames at 48 kHz give 24,000.5 output frames.
    for size in (24000, 24001, 24002):
        trial(sample * size, 48001, 48000, valid=size != 24002)


def reject_snapshot(root, field):
    model = api.ks_model_open(os.fsencode(exe), os.fsencode(root), 0, b"native", b"bf16")
    assert not model, field
    assert api.ks_error_code() == 400 and field.encode() in api.ks_error_message(), api.ks_error_message()


def check_config(snapshot, component, section, key, expected, wrong):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        link_snapshot(root, component, snapshot)
        config = json.loads((snapshot / component).read_text())
        target = config
        for name in section:
            target = target[name]
        if expected is dict:
            assert isinstance(target[key], dict)
        else:
            assert target[key] == expected
        if isinstance(expected, (str, bool)) or (isinstance(expected, list) and isinstance(expected[0], str)):
            invalid = (wrong, 0, {}, None)
        else:
            if isinstance(expected, list):
                malformed = (expected[:-1], expected + [1], [float(expected[0]), *expected[1:]], expected[0])
            elif expected is dict:
                malformed = (0,)
            elif key == "rope_theta":
                malformed = (expected + 0.5,)
            else:
                malformed = (float(expected),)
            invalid = (wrong, str(expected), *malformed, True, None)
        for value in invalid:
            if value is None:
                del target[key]
            else:
                target[key] = value
            (root / component).write_text(json.dumps(config))
            reject_snapshot(root, key)


def check_token_mappings(snapshot):
    component = Path("vocab.json")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        link_snapshot(root, component, snapshot)
        vocab = json.loads((snapshot / component).read_text())
        # Keep a complete, bijective BPE table while breaking just one prompt ID.
        for name in ("assistant", "Ċ"):
            vocab[name], vocab["x"] = vocab["x"], vocab[name]
            (root / component).write_text(json.dumps(vocab))
            reject_snapshot(root, "vocabulary mapping")
            vocab[name], vocab["x"] = vocab["x"], vocab[name]

    component = Path("tokenizer_config.json")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        link_snapshot(root, component, snapshot)
        config = json.loads((snapshot / component).read_text())
        added = config["added_tokens_decoder"]
        for key in ("151643", "151644", "151645", "151671", "151672", "151673"):
            token = added.pop(key)
            for replacement in (None, dict(token, content="<invalid>"), dict(token, special=False),
                                dict(token, normalized=True), dict(token, single_word=True),
                                dict(token, lstrip=True), dict(token, rstrip=True)):
                if replacement is not None:
                    added[key] = replacement
                (root / component).write_text(json.dumps(config))
                reject_snapshot(root, key)
            added[key] = token
        for alias in ("<tts_text_bos>", "assistant", "\n"):
            added["151676"] = dict(added["151672"], content=alias)
            (root / component).write_text(json.dumps(config))
            reject_snapshot(root, "content")
        del added["151676"]
        added["0151672"] = added["151672"]
        (root / component).write_text(json.dumps(config))
        reject_snapshot(root, "added_tokens_decoder")
        del added["0151672"]
        raw = json.dumps(config)
        for malformed in ("{", "[]", raw.replace('"151672":', '"151672": null, "151672":')):
            (root / component).write_text(malformed)
            reject_snapshot(root, "tokenizer_config.json")


main = Path("config.json")
codec = Path("speech_tokenizer/config.json")
talker = ("talker_config",)
# Only Base has a speaker encoder.
check_config(base, main, (), "speaker_encoder_config", dict, [])
check_config(base, main, ("speaker_encoder_config",), "enc_dim", 2048, 1024)
check_config(base, main, ("speaker_encoder_config",), "sample_rate", 24000, 16000)

for snapshot in (base, *custom):
    check_token_mappings(snapshot)
    tokenizer = Path("tokenizer_config.json")
    predictor = talker + ("code_predictor_config",)
    for component, section, key, expected, wrong in (
        (main, (), "architectures", ["Qwen3TTSForConditionalGeneration"], ["wrong"]),
        (main, (), "tokenizer_type", "qwen3_tts_tokenizer_12hz", "wrong"),
        (main, (), "tts_model_type", "base" if snapshot == base else "custom_voice", "wrong"),
        (main, (), "tts_model_size", "1b7", "wrong"),
        (main, (), "im_end_token_id", 151645, 151644),
        (main, talker, "model_type", "qwen3_tts_talker", "wrong"),
        (main, predictor, "model_type", "qwen3_tts_talker_code_predictor", "wrong"),
        (codec, (), "architectures", ["Qwen3TTSTokenizerV2Model"], ["wrong"]),
        (codec, (), "model_type", "qwen3_tts_tokenizer_12hz", "wrong"),
        (tokenizer, (), "tokenizer_class", "Qwen2Tokenizer", "wrong"),
        (tokenizer, (), "add_bos_token", False, True),
        (tokenizer, (), "add_prefix_space", False, True),
        (tokenizer, (), "split_special_tokens", False, True),
        (tokenizer, (), "eos_token", "<|im_end|>", "<|endoftext|>"),
        (tokenizer, (), "pad_token", "<|endoftext|>", "<|im_end|>"),
        (main, (), "im_start_token_id", 151644, 151645),
        (main, (), "assistant_token_id", 77091, 77092),
        (main, (), "tts_pad_token_id", 151671, 151672),
        (main, (), "tts_bos_token_id", 151672, 151671),
        (main, (), "tts_eos_token_id", 151673, 151672),
        (main, talker, "text_vocab_size", 151936, 32000),
        (main, talker, "text_hidden_size", 2048, 1024),
        (main, talker, "vocab_size", 3072, 2048),
        (main, talker + ("code_predictor_config",), "vocab_size", 2048, 1024),
        (main, talker, "codec_pad_id", 2148, 2149),
        (main, talker, "codec_bos_id", 2149, 2150),
        (main, talker, "codec_eos_token_id", 2150, 2151),
        (main, talker, "codec_think_id", 2154, 2155),
        (main, talker, "codec_think_bos_id", 2156, 2157),
        (main, talker, "codec_think_eos_id", 2157, 2156),
        (main, talker, "num_code_groups", 16, 8),
        (main, talker + ("code_predictor_config",), "num_code_groups", 16, 8),
        (codec, (), "input_sample_rate", 24000, 16000),
        (codec, (), "output_sample_rate", 24000, 16000),
        (codec, (), "encode_downsample_rate", 1920, 960),
        (codec, (), "decode_upsample_rate", 1920, 960),
        (codec, (), "encoder_valid_num_quantizers", 16, 8),
        (codec, ("encoder_config",), "sampling_rate", 24000, 16000),
        (codec, ("encoder_config",), "codebook_size", 2048, 1024),
        (codec, ("decoder_config",), "codebook_size", 2048, 1024),
        (codec, ("decoder_config",), "num_quantizers", 16, 8),
        (codec, ("encoder_config",), "num_quantizers", 32, 16),
        (codec, ("encoder_config",), "num_semantic_quantizers", 1, 2),
        (codec, ("decoder_config",), "num_semantic_quantizers", 1, 2),
        (codec, ("encoder_config",), "upsampling_ratios", [8, 6, 5, 4], [6, 8, 5, 4]),
        (codec, ("decoder_config",), "upsampling_ratios", [2, 2], [1, 4]),
        (codec, ("decoder_config",), "upsample_rates", [8, 5, 4, 3], [5, 8, 4, 3]),
    ):
        check_config(snapshot, component, section, key, expected, wrong)

    fields = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
              "num_key_value_heads", "head_dim", "rope_theta")
    for component, section, dimensions in (
        (main, talker, (2048, 6144, 28, 16, 8, 128, 1000000)),
        (main, talker + ("code_predictor_config",), (1024, 3072, 5, 16, 8, 128, 1000000)),
        (codec, ("encoder_config",), (512, 2048, 8, 8, 8, 64, 10000)),
        (codec, ("decoder_config",), (512, 1024, 8, 16, 16, 64, 10000)),
    ):
        activation = "gelu" if section == ("encoder_config",) else "silu"
        check_config(snapshot, component, section, "hidden_act", activation, "relu")
        check_config(snapshot, component, section, "attention_bias", False, True)
        for key, expected in zip(fields, dimensions, strict=True):
            wrong = 10000 if key == "rope_theta" and expected == 1000000 else expected // 2
            check_config(snapshot, component, section, key, expected, wrong)


for key in ("encoder.encoder.layers.0.conv.weight", "decoder.pre_conv.conv.weight",
            "speaker_encoder.blocks.0.conv.weight"):
    component = Path("model.safetensors")
    if not key.startswith("speaker_encoder."):
        component = "speech_tokenizer" / component
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        header, payload = fixture(root, component)
        tensor = header.pop(key)
        header[key + "_unknown"] = tensor
        write_header(root / component, header, payload)
        if key.startswith("encoder."):
            reference_checks(root, key)
        for change in ("name", "shape"):
            if change == "shape":
                header[key] = header.pop(key + "_unknown")
                tensor["shape"].reverse()
                write_header(root / component, header, payload)
            model = api.ks_model_open(os.fsencode(exe), os.fsencode(root), 0, b"native", b"bf16")
            assert not model, (key, change)
            assert api.ks_error_code() == 400 and key.encode() in api.ks_error_message(), api.ks_error_message()
print("Speech configuration, tensor manifests, reference PCM and Metal failure cleanup passed")
