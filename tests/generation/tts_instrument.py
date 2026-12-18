"""Instrument a private Qwen3TTS source copy, checking every edit before writing."""
from pathlib import Path
import re
import sys


def instrument(root, configured):
    sources = {}

    def replace(name, old, new):
        path = root / (name + ".swift")
        if path not in sources:
            sources[path] = path.read_text()
        pattern = r"(?m)^(?P<indent>[ \t]*)" + re.escape(old) + r"(?=[ \t]*(?://.*)?$)"
        sources[path], count = re.subn(pattern, lambda m: m["indent"] + new, sources[path])
        if count != 1:
            raise ValueError(f"{name}: expected one occurrence of {old!r}, found {count}")

    def tap(name, statement, label, value):
        replace(name, statement, f'{statement}; capture({label},{value})')

    tap("Talker", "hiddenStates = output", '"talker.model."+String(i)', "output")
    # The second, uncached loop has no index and must not be instrumented.
    tap("CodePredictor", "newCache.append(updatedCache)", '"talker.code_predictor.model."+String(i)', "output")
    enc, dec = "SpeechTokenizerEncoder", "SpeechTokenizerDecoder"
    replace(enc, "for l in layers { h = l(h, mask: mask) }",
            'for (i,l) in layers.enumerated() { h = l(h, mask: mask); capture("encoder.encoder_transformer."+String(i),h) }')
    tap(enc, "var h = seanet(audio)", '"seanet"', "h")
    tap(enc, "h = downsample(h)", '"downsample"', "h")
    tap(dec, "h = out", '"decoder.pre_transformer."+String(index)', "h")
    for op, label in (("preConv", "preconv"), ("preConvNeXt1", "up.0"), ("preConvNeXt2", "up.1")):
        tap(dec, f"h = {op}(h)", f'"{label}"', "h")
    replace(dec, "for block in decoderBlocks {", "for (i,block) in decoderBlocks.enumerated() {")
    tap(dec, "h = block(h)", '"wave."+String(i+1)', "h")
    tap("SpeakerEncoder", "let h0 = relu(initialConv(mels))", '"speaker.0"', "h0")
    for i, arg in enumerate(("h0", "out1", "out2"), 1):
        tap("SpeakerEncoder", f"let out{i} = block{i}({arg})", f'"speaker.{i}"', f"out{i}")
    if configured:
        replace(dec, "self.trimRight = kernelSize - stride", "self.trimRight = stride == 2 ? 0 : kernelSize - stride")
        replace("Configuration", "public var rmsNormEps: Float = 1e-8", "public var rmsNormEps: Float = 1e-5")
    for path, text in sources.items():
        path.write_text(text)


if __name__ == "__main__":
    instrument(Path(sys.argv[1]), sys.argv[2] == "1")
