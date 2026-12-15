#!/usr/bin/env python3
"""变异重放证明，验证缺失夹具守卫、错误验证层/运行库和晚加载映像均被拒绝。"""
import argparse
import json
import sys
from pathlib import Path
import tempfile
import unittest

from verify_pointwise_v3 import audit
from verify_pointwise_v2 import WORKSPACE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tokenizer'))
from fixture_inventory import archive

ROOT = None


class GuardAuditTests(unittest.TestCase):
    def reject(self, mutate, expected):
        with tempfile.TemporaryDirectory(prefix='pointwise-guard-audit-') as directory:
            root = Path(directory).resolve()
            before = json.loads((ROOT / 'execution-before.json').read_text())
            record = json.loads((ROOT / 'execution.json').read_text())
            for profile in ('release', 'asan', 'experimental'):
                target = root / profile
                target.mkdir()
                for file in (ROOT / profile).iterdir():
                    (target / file.name).symlink_to(file)
                record['commands'][profile + '/reference']['command'][-1] = str(target / 'output.bin')
            mutate(root, before, record)
            (root / 'execution-before.json').write_text(json.dumps(before))
            (root / 'execution.json').write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, expected):
                audit(root)

    def test_missing_projection_guard(self):
        def mutate(root, before, record):
            file = record['fixture_paths']['ENGINE_METAL_PROJECTION_FIXTURE']
            del before['inputs'][file]
            del record['inputs'][file]
        self.reject(mutate, 'not guarded')

    def test_wrong_fixture_mapping(self):
        def mutate(root, before, record):
            for data in (before, record):
                data['fixture_paths']['ENGINE_METAL_PROJECTION_FIXTURE'] = '/tmp/wrong-reference.bin'
        self.reject(mutate, 'not guarded')

    def changed_log(self, transform, expected):
        def mutate(root, before, record):
            file = root / 'release/unit.log'
            text = file.read_text()
            file.unlink()  # 只删除临时symlink；绝不写入原始保留文件。
            file.write_text(transform(text, root))
            record['outputs']['release/unit.log'] = archive(file, WORKSPACE / '.reference-artifacts/sha256')
        self.reject(mutate, expected)

    def test_missing_gpu_validation(self):
        self.changed_log(lambda text, root: text.replace('Metal GPU Validation Enabled', 'validation removed'), 'validation missing')

    def test_wrong_cpp_runtime(self):
        self.changed_log(lambda text, root: text.replace('runtime std::generic_category -> /opt/llvm/23.1.5/',
                                                        'runtime std::generic_category -> /usr/lib/'), 'LLVM runtime differs')

    def test_late_unbound_image(self):
        def change(text, root):
            file = root / 'foreign.dylib'
            file.write_bytes(b'fixture')
            return text + '\nimage=' + str(file) + '\n'
        self.changed_log(change, 'unbound native image')


def main():
    global ROOT
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    ROOT = p.parse_args().root.resolve()
    unittest.main(argv=['test_pointwise_guard_audit_v2'], verbosity=2)


if __name__ == '__main__':
    main()
