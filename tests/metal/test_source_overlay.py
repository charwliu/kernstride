"""Exercise the frozen-source guards without a model checkout."""
import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from source_overlay_v1 import check_mutations
import fixture_inventory as fixtures


class SourceOverlayTests(unittest.TestCase):
    def test_components(self):
        for module in ('conv', 'delta', 'gdn_gates', 'gdn_norm', 'head_norm', 'stable_silu'):
            with self.subTest(module=module), tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                rules = importlib.import_module(f'verify_{module}_v1')
                source, parent = root / 'source', root / 'parent'
                for tree in (source, parent):
                    for name in ('src/model/example.cpp', 'src/tokenizer/qwen_unicode.hpp'):
                        path = tree / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(name)
                overlays = {}
                for name in rules.OVERLAYS:
                    path = source / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(name)
                    overlays[name] = fixtures.archive(path, root / '.reference-artifacts/sha256')
                with patch.object(fixtures, 'WORKSPACE', root):
                    component = 'silu' if module == 'stable_silu' else module
                    result = check_mutations(rules.source_tree, source, parent, overlays, component)
                    self.assertEqual(result['cases'], 10 if module == 'head_norm' else 8)
                    path = source / 'src/model/example.cpp'
                    path.unlink()
                    path.symlink_to(parent / 'src/model/example.cpp')
                    with self.assertRaises(ValueError):
                        rules.source_tree(source, parent, overlays)

    def test_archive_preserves_existing_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input'
            path.write_bytes(b'data')
            cas = path.parent / 'cas'
            item = fixtures.archive(path, cas)
            self.assertEqual(fixtures.archive(path, cas), item)
            snapshot = Path(item['snapshot'])
            snapshot.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                fixtures.archive(path, cas)
            self.assertEqual(snapshot.read_bytes(), b'changed')


if __name__ == '__main__':
    unittest.main()
