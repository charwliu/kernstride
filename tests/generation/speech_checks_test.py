"""Offline mutations of the CLI and HTTP speech fixtures."""
import base64
import json
from pathlib import Path
import tempfile
import unittest
import wave

from speech_checks import records, synthesis, transcript, wav


def encode(*events, sse=False):
    return "".join((f'event: {event["type"]}\ndata: ' if sse else "") +
                   json.dumps(event) + ("\n\n" if sse else "\n") for event in events)


class SpeechChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "speech.wav"
        with wave.open(str(self.output), "wb") as f:
            f.setparams((1, 2, 24000, 0, "NONE", ""))
            f.writeframes(bytes(7680))
        self.chunk = dict(type="speech.audio", format="pcm_s16le", channels=1, sample_rate=24000,
                          frames=1920, start_frame=0, audio=base64.b64encode(bytes(3840)).decode())
        self.last = dict(self.chunk, start_frame=1920)
        self.end = dict(type="speech.completed", channels=1, sample_rate=24000, frames=3840,
                        voice="vivian", model="Qwen3-TTS", mode="custom_voice")

    def test_audio(self):
        for sse in (False, True):
            def check(*events):
                synthesis(records(encode(*events, sse=sse), sse=sse), mode="custom_voice", voice="vivian")
            check(self.chunk, self.last, self.end)
            for events in ((self.end,), (self.chunk, self.last), (self.end, self.chunk),
                           (self.chunk, self.last, self.end, self.end), (self.chunk, self.chunk, self.end)):
                with self.assertRaises(ValueError):
                    check(*events)
            for change in (dict(type="other"), dict(channels=True), dict(frames=1920.0), dict(format="wav"),
                           dict(start_frame=1), dict(sample_rate=8000), dict(audio="!"),
                           dict(audio=base64.b64encode(bytes(3841)).decode())):
                with self.assertRaises(ValueError):
                    check(dict(self.chunk, **change), self.last, self.end)
            for change in (dict(mode="icl"), dict(voice="clone"), dict(model="other"), dict(frames=1920),
                           dict(channels=True), dict(wav="unexpected")):
                with self.assertRaises(ValueError):
                    check(self.chunk, self.last, dict(self.end, **change))

    def test_asr(self):
        part = dict(type="speech.segment", text="a", start_us=1, end_us=160000)
        end = dict(type="speech.completed", text="a")
        for sse in (False, True):
            def check(*events):
                transcript(records(encode(*events, sse=sse), sse=sse), self.output)
            check(part, end)
            for events in ((part,), (end, part), (end, part, end), (part, dict(end, text="b")),
                           (part, dict(part, start_us=0), dict(end, text="aa")),
                           (dict(part, start_us=True), end), (dict(part, end_us=160001), end)):
                with self.assertRaises(ValueError):
                    check(*events)

    def test_framing(self):
        data = encode(self.end, sse=True)
        for bad in (data[:-1], data.replace("completed", "error", 1),
                    data.replace('"channels":', '"channels":0,"channels":')):
            with self.assertRaises(ValueError):
                records(bad, sse=True)

    def test_file(self):
        end = dict(self.end, wav=str(self.output.resolve()))
        synthesis([end], output=self.output, mode="custom_voice", voice="vivian")
        for events in ([], [dict(end, type="wrong")], [self.chunk, end], [dict(end, frames=1)], [dict(end, wav="other")]):
            with self.assertRaises(ValueError):
                synthesis(events, output=self.output)
        data = self.output.read_bytes()
        for bad in (data[:4], data[:-2], data + bytes(2), data.replace(b"data", b"xxxx")):
            self.output.write_bytes(bad)
            with self.assertRaises(ValueError):
                wav(self.output)


if __name__ == "__main__":
    unittest.main()
