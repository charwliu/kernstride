"""Check Qwen3-TTS configuration, tensor manifests and a failed Metal batch independently."""
import ctypes
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import wave

from speech_checks import records, synthesis, transcript


build, base, *custom = (Path(arg).resolve() for arg in sys.argv[1:])
from model_lock import hold_for_process
hold_for_process()
exe = build / "kernstride"
api = ctypes.CDLL(str(build / "libks_inference.dylib"))
api.ks_model_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_char_p]
api.ks_model_open.restype = ctypes.c_void_p
api.ks_model_close.argtypes = [ctypes.c_void_p]
api.ks_error_message.restype = ctypes.c_char_p


def link_snapshot(root, component, snapshot=base, *other_private):
    # Only metadata is needed for the rejected component. Never modify the source.
    for folder in ("", "speech_tokenizer"):
        (root / folder).mkdir(exist_ok=True)
        for source in (snapshot / folder).iterdir():
            if source.name == "speech_tokenizer" or source.relative_to(snapshot) in (component, *other_private):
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


def check_speech_cli():
    with tempfile.TemporaryDirectory() as directory:
        def run(*args, ok=True):
            result = subprocess.run([exe, "speech", *args], cwd=directory, text=True,
                                    capture_output=True, timeout=90)
            assert (result.returncode == 0) == ok, (args, result.returncode, result.stderr[:200])
            return result.stdout

        for command in ([], ["transcribe"], ["synthesize"]):
            assert "kernstride speech" in run(*command, "--help")
        run("unknown", "--help", ok=False)
        run("synthesize", "--text", "hello", "--help", ok=False)
        for option in ("--model", "--output", "--text", "--speed", "--reference-audio", "--locale"):
            run("synthesize", option, "", ok=False)
        for option in ("--voice", "--reference-text"):
            run("synthesize", "--text", "hello", option, "", option, "", ok=False)
        for option in ("--model", "--speed", "--voice", "--reference-text", "--reference-audio", "--locale"):
            run("synthesize", "--text", "hello", option, "--help", ok=False)
        run("transcribe", "--input", "missing", "--locale", "--help", ok=False)
        for speed in ("0.499999999999999999", "2.00000000000000001", "nan", "inf"):
            run("synthesize", "--text", "你好", "--speed", speed, ok=False)
        for speed in ("50e-2", "2.00", "1.999999999999999999", ".50000000000000001"):
            synthesis(records(run("synthesize", "--text", "你好", "--speed", speed)))
        phrase = "你好，今天的天气很好，我们一起去公园。"
        # --help is a real filename in both option-value positions.
        output = Path(directory) / "--help"
        result = run("synthesize", "--text", phrase, "--voice", "", "--reference-text", "", "--output", "--help")
        synthesis(records(result), output=output)
        transcript(records(run("transcribe", "--input", "--help")), output)
        run("synthesize", "--output", "--help", "--text", "--help", ok=False)  # existing output
        for snapshot in (base, *custom):
            reference = ["--reference-audio", "--help"] if snapshot == base else []
            for speed in ("0.999999999999999999", "1.00000000000000001"):
                run("synthesize", "--speed", speed, "--model", snapshot, "--text", "你好", *reference, ok=False)
                run("synthesize", "--model", snapshot, "--text", "你好", *reference, "--speed", speed, ok=False)
        result = run("synthesize", "--model", base, "--speed", "0.10e1", "--text", "你好", "--reference-audio", "--help",
                     "--output", "clone.wav", "--reference-text", "")
        synthesis(records(result), output=Path(directory) / "clone.wav", mode="icl-auto", voice="clone")


def check_worker_modes(snapshot):
    clone = snapshot == base
    request = dict(model=str(snapshot), voice="clone" if clone else "vivian", language="chinese", text="你好")
    # No reference file is needed. Reject contradictory inputs before PCM access or Metal.
    cases = [dict(mode=mode, transcript="") for mode in
             (None, 1, "", "unknown", "icl", "icl-auto", "custom_voice" if clone else "x-vector")]
    cases += [dict(transcript=""), dict(mode="icl", transcript=None),
              dict(mode="icl", transcript="　"), dict(mode="icl", transcript="a" * 8193),
              dict(mode="icl-auto", transcript="explicit"), dict(mode="icl", auto_transcript="auto"),
              dict(mode="icl-auto", transcript="explicit", auto_transcript="auto"),
              dict(mode="x-vector" if clone else "custom_voice", transcript="unexpected")]
    for fields in cases:
        result = subprocess.run([exe, "--qwen-tts-worker"], input=json.dumps(request | fields) + "\n",
                                text=True, capture_output=True, timeout=60)
        assert result.returncode == 1, (result.returncode, result.stderr)
        assert json.loads(result.stdout) == {"type": "speech.error", "code": "invalid_speech_event"}, fields


def check_worker_requests():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "reference.wav"
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 24000, 0, "NONE", ""))
            audio.writeframes(struct.pack("<h", 1000) * 24000)
        common = dict(task="synthesize", text='他说："a:b" \\ :', speed=1, locale="zh_CN",
                      language="chinese", model=str(base), voice="clone", reference=str(path))
        # Check raw decimals even when a key is escaped and text contains JSON punctuation.
        for clone in (False, True):
            body = common if clone else dict(task="synthesize", locale="zh-CN", text='",}: "speed": 2')
            good = ("10e-1", "1.00") if clone else ("0.5", "20e-1", "1.999999999999999999", "0.50000000000000001")
            bad = ("0.999999999999999999", "1." + "0" * 80 + "1") if clone else (
                "0.499999999999999999", "2.00000000000000001", "200000000000000001e-17")
            for value in good + bad:
                fields = {k: v for k, v in body.items() if k != "speed"}
                line = json.dumps(fields)[:-1] + r', "sp\u0065ed" : ' + value + ' }'
                result = subprocess.run([build / "ks_speech_worker"], input=line + "\n",
                                        text=True, capture_output=True, timeout=30)
                event = json.loads(result.stdout)
                if value in good:
                    assert result.returncode == 0 and event["type"] == "ready", (value, event)
                else:
                    assert result.returncode == 1 and event.get("code") == "invalid_speech_event", (value, event)
        for swift in (False, True):
            command = [build / "ks_speech_worker"] if swift else [exe, "--qwen-tts-worker"]
            request = common | (dict(transcript="参考") if swift else dict(mode="icl", transcript="参考"))
            cases = [dict(task="recognize"), dict(voice="vivian"), dict(speed=2), dict(locale="zh--CN"),
                     dict(path="file"), dict(speed=None)]
            for key in ("text", "transcript"):
                cases.extend({key: bad} for bad in ("　", "a\0b", "你" * 2731))
            cases += [dict(text=""), dict(transcript=None)]
            cases += [dict(locale="en-US"), dict(language="unknown")]
            lines = [json.dumps(request | change) for change in cases]
            for key in ("task", "transcript", "mode" if not swift else "voice"):
                escaped = r"\u%04x" % ord(key[0]) + key[1:]
                lines.append('{"' + escaped + '":"other",' + json.dumps(request)[1:])
            if swift:
                probe = subprocess.run(command, input=json.dumps(request) + "\n", text=True,
                                       capture_output=True, timeout=30)
                assert probe.returncode == 0 and json.loads(probe.stdout)["type"] == "ready", probe
            elif custom:
                preset = dict(model=str(custom[0]), voice="vivian", text="你好", language="chinese",
                              mode="custom_voice", transcript="")
                for key in ("reference", "reference_frames", "reference_sample_rate"):
                    lines.append(json.dumps(preset | {key: "unexpected"}))
            for line in lines:
                result = subprocess.run(command, input=line + "\n", text=True, capture_output=True, timeout=30)
                assert result.returncode == 1 and json.loads(result.stdout) == {
                    "type": "speech.error", "code": "invalid_speech_event"}, (command, line[:200], result.stdout[:200])
                assert not Path(str(path) + ".pcm").exists()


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


def neighbors(value):
    return math.nextafter(value, -math.inf), math.nextafter(value, math.inf)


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
            elif key == "rope_theta" or isinstance(expected, float):
                malformed = (expected + 0.5, *neighbors(expected))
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


def check_sample_rates():
    # CAF stores the sample rate as Float64. WAV fixtures with integer Hz
    # cannot expose truncation when publishing ready.sample_rate.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "source.caf"
        samples = struct.pack("<h", 1000) * 240000
        for rate in (8000, 24000, 96000, 8000.5, 24000.75, 44100.5, 95999.75):
            desc = struct.pack(">d4sIIIII", rate, b"lpcm", 2, 2, 1, 1, 16)
            path.write_bytes(b"caff\0\1\0\0desc" + struct.pack(">Q", len(desc)) + desc +
                             b"data" + struct.pack(">QI", len(samples) + 4, 0) + samples)
            for task, param in (("recognize", "file"), ("synthesize", "reference_audio")):
                request = dict(task=task, locale="zh-CN")
                if task == "recognize":
                    request["path"] = str(path)
                else:
                    request.update(model="base", voice="clone", reference=str(path), transcript="参考", text="你好")
                result = subprocess.run([build / "ks_speech_worker"], input=json.dumps(request) + "\n",
                                        text=True, capture_output=True, timeout=30)
                event = json.loads(result.stdout)
                if rate == int(rate):
                    assert result.returncode == 0 and event["type"] == "ready", (rate, event)
                    assert event["sample_rate"] == rate and event["frames"] == 240000, event
                else:
                    assert result.returncode == 1 and event["type"] == "speech.error", (rate, event)
                    assert event["param"] == param and "integer sample rate" in event["message"], event
                assert not Path(str(path) + ".pcm").exists()


def check_token_mappings(snapshot):
    component = Path("vocab.json")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        link_snapshot(root, component, snapshot)
        vocab = json.loads((snapshot / component).read_text())
        # Preserve bijectivity and every merge while swapping base-byte IDs.
        for left, right, error in (("assistant", "x", "vocabulary mapping"), ("Ċ", "x", "vocabulary mapping"),
                                   ("a", "b", "byte alphabet"), ("!", "Ń", "byte alphabet"),
                                   ("ÿ", "Ā", "byte alphabet")):
            vocab[left], vocab[right] = vocab[right], vocab[left]
            (root / component).write_text(json.dumps(vocab))
            reject_snapshot(root, error)
            vocab[left], vocab[right] = vocab[right], vocab[left]

    component = Path("tokenizer_config.json")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        link_snapshot(root, component, snapshot)
        config = json.loads((snapshot / component).read_text())
        added = config["added_tokens_decoder"]
        for key in ("151643", "151644", "151645", "151671", "151672", "151673", "151674"):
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


def check_mutations(snapshot, component, cases):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        link_snapshot(root, component, snapshot)
        original = (snapshot / component).read_text()
        for path, wrong, error in cases:
            cfg = json.loads(original)
            parts = path.split(".")
            obj = cfg
            for key in parts[:-1]:
                obj = obj[key]
            obj[parts[-1]] = wrong
            (root / component).write_text(json.dumps(cfg))
            reject_snapshot(root, error)
        duplicate = '{"x":1,"x":2,' + original.lstrip()[1:]
        for invalid in ("[]", "{", duplicate):
            (root / component).write_text(invalid)
            reject_snapshot(root, component.name)


def check_merges(snapshot):
    component = Path("merges.txt")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        link_snapshot(root, component, snapshot)
        path = root / component
        lines = (snapshot / component).read_text().splitlines(keepends=True)
        for data in ("broken", "#version: 0.2\n" * 2 + "".join(lines), "".join(lines[:-1]), "".join([lines[1], lines[0], *lines[2:]]),
                     "".join(lines) + "\nx y\n"):
            path.write_text(data)
            reject_snapshot(root, "merges.txt")


def accept_snapshot(root):
    model = api.ks_model_open(os.fsencode(exe), os.fsencode(root), 0, b"native", b"bf16")
    assert model, api.ks_error_message()
    api.ks_model_close(model)


def check_rank_identity(snapshot):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        link_snapshot(root, Path("vocab.json"), snapshot, Path("merges.txt"))
        vocab = json.loads((snapshot / "vocab.json").read_text())
        lines = (snapshot / "merges.txt").read_text().splitlines()
        # The row order, not serialization details, binds tokens to embeddings.
        (root / "vocab.json").write_text(json.dumps(vocab, sort_keys=True, ensure_ascii=False))
        (root / "merges.txt").write_text("#version: 0.2\r\n" + "\r\n".join(lines))
        accept_snapshot(root)
        # Both files still agree after swapping adjacent merge ranks.
        index = vocab["hello"] - 256
        assert lines[index:index + 2] == ["h ello", "ĠN ick"]
        lines[index], lines[index + 1] = lines[index + 1], lines[index]
        vocab["hello"], vocab["ĠNick"] = vocab["ĠNick"], vocab["hello"]
        (root / "vocab.json").write_text(json.dumps(vocab))
        (root / "merges.txt").write_text("\n".join(lines))
        reject_snapshot(root, "vocabulary ranks")


def check_preprocessors(snapshot):
    main = Path("preprocessor_config.json")
    audio = Path("speech_tokenizer/preprocessor_config.json")
    check_mutations(snapshot, main, [("processor_class", "wrong", "processor_class")])
    check_mutations(snapshot, audio, [
        ("feature_extractor_type", "wrong", "feature_extractor_type"),
        ("feature_size", 2, "feature_size"),
        ("sampling_rate", 16000, "sampling_rate"),
        ("sampling_rate", 24000.0, "sampling_rate"),
        ("sampling_rate", None, "sampling_rate"),
    ])
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        link_snapshot(root, main, snapshot, audio, Path("speech_tokenizer/configuration.json"))
        accept_snapshot(root)
        (root / main).write_text('{"padding_side":"right"}')
        (root / audio).write_text('{"sampling_rate":24000,"chunk_length_s":1,"overlap":1}')
        accept_snapshot(root)


def check_ignored_metadata():
    # Native text limits and codec KV allocation are independent of these
    # upstream defaults. The reference encoder does not perform upsampling.
    for component, changes in (
        (Path("tokenizer_config.json"), ("model_max_length",)),
        (Path("speech_tokenizer/config.json"), ("encoder_config.upsample_groups",
                                                "encoder_config.max_position_embeddings",
                                                "decoder_config.max_position_embeddings")),
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            link_snapshot(root, component)
            config = json.loads((base / component).read_text())
            for path in changes:
                parts = path.split(".")
                target = config
                for key in parts[:-1]:
                    target = target[key]
                target[parts[-1]] = 1
            (root / component).write_text(json.dumps(config))
            accept_snapshot(root)


def check_generation(snapshot):
    component = Path("generation_config.json")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        link_snapshot(root, component, snapshot)
        path = root / component
        # A missing file and a partial declaration both inherit native defaults.
        for defaults in (None, {"top_p": 1, "temperature": 0.9, "min_new_tokens": 2, "num_beams": 1,
                                "eos_token_id": [2150], "no_repeat_ngram_size": 0, "transformers_version": "test"}):
            if defaults is not None:
                path.write_text(json.dumps(defaults))
            accept_snapshot(root)
        # Distinct spellings rounding to the native double are compatible.
        path.write_text('{"top_p":1.000000000000000001,"temperature":0.900000000000000001}')
        accept_snapshot(root)
        for key, value in (("min_new_tokens", 8192), ("min_new_tokens", 3), ("min_new_tokens", -1),
                           ("min_new_tokens", 2.0), ("min_new_tokens", True), ("num_beams", 4),
                           ("num_beam_groups", 2), ("num_return_sequences", 2), ("eos_token_id", 2151),
                           ("eos_token_id", [2150, 2151]), ("no_repeat_ngram_size", 2),
                           ("bad_words_ids", [[123]]), ("forced_eos_token_id", 2151), ("unknown_option", 1)):
            path.write_text(json.dumps({key: value}))
            reject_snapshot(root, key)
        for key, value in json.loads((snapshot / component).read_text()).items():
            adjacent = neighbors(value) if key in ("top_p", "subtalker_top_p", "temperature",
                                                    "subtalker_temperature", "repetition_penalty") else ()
            for bad in (False if isinstance(value, bool) else value / 2, str(value), None, *adjacent):
                path.write_text(json.dumps({key: bad}))
                reject_snapshot(root, key)


check_speech_cli()
check_worker_requests()
check_sample_rates()
check_ignored_metadata()
main = Path("config.json")
codec = Path("speech_tokenizer/config.json")
talker = ("talker_config",)
# Only Base has a speaker encoder.
check_config(base, main, (), "speaker_encoder_config", dict, [])
check_config(base, main, ("speaker_encoder_config",), "enc_dim", 2048, 1024)
check_config(base, main, ("speaker_encoder_config",), "sample_rate", 24000, 16000)

for snapshot in (base, *custom):
    check_worker_modes(snapshot)
    check_token_mappings(snapshot)
    check_merges(snapshot)
    check_rank_identity(snapshot)
    check_preprocessors(snapshot)
    check_generation(snapshot)
    changes = [
        ("talker_config.sliding_window", 72, "sliding_window"),
        ("talker_config.code_predictor_config.sliding_window", 72, "sliding_window"),
        ("talker_config.code_predictor_config.rope_scaling", {}, "rope_scaling"),
        ("talker_config.layer_types", ["full_attention"] * 27 + ["sliding_attention"], "layer_types"),
    ]
    changes.append(("talker_config.codec_language_id.chinese", 2050, "language id"))
    for prefix in ("talker_config.", "talker_config.code_predictor_config."):
        for key in ("add_cross_attention", "tie_word_embeddings", "tie_encoder_decoder", "is_encoder_decoder"):
            changes.append((prefix + key, True, key))
        changes.append((prefix + "pruned_heads", {"0": [0]}, "pruned_heads"))
    for prefix in ("", "talker_config.", "talker_config.code_predictor_config."):
        for key in ("dtype", "torch_dtype"):
            changes.append((prefix + key, "float16", key))
    check_mutations(snapshot, codec, [(prefix + key, "float16", key)
                                    for prefix in ("", "encoder_config.", "decoder_config.")
                                    for key in ("dtype", "torch_dtype")])
    for control in (2148, 2149, 2150, 2154, 2155, 2156, 2157):
        changes.append(("talker_config.codec_language_id.english", control, "language id"))
        if snapshot != base:
            changes.append(("talker_config.spk_id.vivian", control, "speaker id"))
    if snapshot != base:
        for collision in (2050, 3066):
            changes.append(("talker_config.spk_id.vivian", collision, "speaker id"))
        for bad in ("unknown", "english", True, None, 42):
            changes.append(("talker_config.spk_is_dialect.eric", bad, "spk_is_dialect"))
    check_mutations(snapshot, main, changes)
    check_mutations(snapshot, Path("tokenizer_config.json"), [
        ("bos_token", "<invalid>", "bos_token"),
        ("unk_token", "<invalid>", "unk_token"),
        ("additional_special_tokens", [], "additional_special_tokens"),
        ("additional_special_tokens", ["<tts_pad>", "<tts_pad>"], "additional_special_tokens"),
        ("extra_special_tokens", [], "extra_special_tokens"),
    ] + [(prefix + key, "<invalid>", key) for prefix in ("", "extra_special_tokens.")
         for key in ("audio_token", "audio_bos_token", "audio_eos_token", "image_token", "video_token",
                     "vision_bos_token", "vision_eos_token")])
    tokenizer = Path("tokenizer_config.json")
    predictor = talker + ("code_predictor_config",)
    for component, section, key, expected, wrong in (
        (main, talker, "codec_nothink_id", 2155, 2150),
        (main, talker, "max_position_embeddings", 32768, 8703),
        (main, predictor, "max_position_embeddings", 65536, 15),
        (main, talker, "use_sliding_window", False, True),
        (main, predictor, "use_sliding_window", False, True),
        (main, predictor, "layer_types", ["full_attention"] * 5, ["sliding_attention"] * 5),
        (main, talker + ("rope_scaling",), "type", "default", "linear"),
        (main, talker + ("rope_scaling",), "rope_type", "default", "linear"),
        (main, talker + ("rope_scaling",), "interleaved", True, False),
        (main, talker + ("rope_scaling",), "mrope_section", [24, 20, 20], [20, 24, 20]),
        (main, (), "architectures", ["Qwen3TTSForConditionalGeneration"], ["wrong"]),
        (main, (), "model_type", "qwen3_tts", "wrong"),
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
        (codec, ("encoder_config",), "audio_channels", 1, 2),
        (codec, ("encoder_config",), "normalize", False, True),
        (codec, ("encoder_config",), "use_causal_conv", True, False),
        (codec, ("encoder_config",), "pad_mode", "constant", "reflect"),
        (codec, ("encoder_config",), "use_conv_shortcut", False, True),
        (codec, ("encoder_config",), "dtype", "float32", "float16"),
        (codec, ("encoder_config",), "_frame_rate", 12.5, 25),
        (codec, ("encoder_config",), "kernel_size", 7, 9),
        (codec, ("encoder_config",), "last_kernel_size", 3, 5),
        (codec, ("encoder_config",), "residual_kernel_size", 3, 5),
        (codec, ("encoder_config",), "num_filters", 64, 32),
        (codec, ("encoder_config",), "num_residual_layers", 1, 2),
        (codec, ("encoder_config",), "compress", 2, 4),
        (codec, ("encoder_config",), "codebook_dim", 256, 128),
        (codec, ("encoder_config",), "vector_quantization_hidden_dimension", 256, 128),
        (codec, ("decoder_config",), "latent_dim", 1024, 512),
        (codec, ("decoder_config",), "decoder_dim", 1536, 768),
        (codec, ("decoder_config",), "codebook_dim", 512, 256),
        (codec, ("decoder_config",), "vector_quantization_hidden_dimension", 512, 256),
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
        eps = "norm_eps" if section == ("encoder_config",) else "rms_norm_eps"
        check_config(snapshot, component, section, eps, 1e-6 if component == main else 1e-5, 0.01)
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
