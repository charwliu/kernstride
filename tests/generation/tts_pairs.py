"""Speaker similarity diagnostic using only locally synthesized references."""
from array import array
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

from speech_checks import records, synthesis, transcript


def pairs(build, custom, base, folder):
    phrase = "你好，欢迎使用语音识别。"
    target = "今天的天气很好，我们一起去公园。"

    def run(*args):
        from model_lock import model_lock
        with model_lock():
            return records(subprocess.check_output([build / "kernstride", "speech", *args], text=True, timeout=180))

    def generate(name, model, voice, mode, text, *options):
        path = folder / (name + ".wav")
        events = run("synthesize", "--model", model, "--text", text, "--output", path, *options)
        synthesis(events, output=path, mode=mode, voice=voice)
        with wave.open(str(path)) as wav:
            samples = array("h", wav.readframes(wav.getnframes()))
        path.with_suffix(".f32").write_bytes(array("f", (s / 32768 for s in samples)).tobytes())
        return path

    refs, outputs = [], []
    for voice in ("vivian", "uncle_fu"):
        ref = generate(voice, custom, voice, "custom_voice", phrase, "--voice", voice)
        refs.append(ref)
        outputs.append(generate(voice + "-clone", base, "clone", "icl", target,
                                "--reference-audio", ref, "--reference-text", phrase))
    if refs[0].read_bytes() == refs[1].read_bytes():
        raise ValueError("Identical speaker references")
    subprocess.run([build / "ks_tts_audit", base, "--speaker-pairs",
                    *(p.with_suffix(".f32") for p in refs + outputs)], check=True, timeout=180)
    for output in outputs:
        events = run("transcribe", "--input", output)
        transcript(events, output)
        if list(filter(str.isalpha, events[-1]["text"])) != list(filter(str.isalpha, target)):
            raise ValueError("Transcript differs from the target")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        pairs(*map(Path, sys.argv[1:]), Path(tmp).resolve())
