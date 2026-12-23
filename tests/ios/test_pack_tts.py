"""Run from the repository root with Python and NumPy."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "packaging/ios"))
from pack_tts import convert


class PackingTest(unittest.TestCase):
    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            dest = root / "int8"
            dest.mkdir()
            (root / "speech_tokenizer").mkdir()
            for filename in ("vocab.json", "speech_tokenizer/config.json", "speech_tokenizer/model.safetensors"):
                (root / filename).write_bytes(b"test")
            (root / "config.json").write_text('{"tts_model_type":"custom_voice","tts_model_size":"1b7"}')
            weight = "talker.codec_head.weight"
            embedding = "talker.model.text_embedding.weight"
            header = json.dumps({
                weight: dict(dtype="BF16", shape=[2, 128], data_offsets=[0, 512]),
                embedding: dict(dtype="BF16", shape=[1, 128], data_offsets=[512, 768]),
            }).encode()
            values = np.zeros(384, dtype="<f4")
            values[:128] = np.arange(-64, 64)
            raw = (values.view("<u4") >> 16).astype("<u2").tobytes()
            with (root / "model.safetensors").open("wb") as out:
                out.write(len(header).to_bytes(8, "little") + header + raw)
            convert(root, dest)
            self.assertFalse((dest / "model.safetensors").exists())
            data = (dest / "model.int8.safetensors").read_bytes()
            start = 8 + int.from_bytes(data[:8], "little")
            packed = json.loads(data[8:start])
            self.assertEqual(packed[weight + ".scales"]["shape"], [2, 1])
            self.assertEqual(packed[embedding]["dtype"], "BF16")
            self.assertEqual(data[start + 264:], raw[512:])
            q = np.frombuffer(data, "i1", 256, start).reshape(2, 128)
            scales = np.frombuffer(data, "<f4", 2, start + 256)
            self.assertEqual(scales[1], 1)
            np.testing.assert_allclose(q * scales[:, None], values[:256].reshape(2, 128), atol=0.253)


if __name__ == "__main__":
    unittest.main()
