"""Focused small CPU counterexamples; uses immutable small component captures.

Original files are read-only. Corruption tests alter owned copies in memory.
Synthetic/mutated SDK records are never presented as native GPU evidence.
"""
import copy
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import verify_activation_simd_workspace as qa

ROOT = qa.BASE / 'gpu-p0-current/activation-simd-workspace'


class CaptureTests(unittest.TestCase):
    def reject_manifest(self, mutate):
        read = qa.Reads.read

        def modified(reader, path):
            raw = read(reader, path)
            if Path(path).name == 'manifest.json':
                value = json.loads(raw)
                mutate(value)
                return json.dumps(value).encode()
            return raw

        with patch.object(qa.Reads, 'read', modified):
            with self.assertRaises(ValueError):
                with qa.Reads() as reads:
                    qa.review_capture(reads, ROOT / 'normal')

    def test_both_actual_captures_complete_content(self):
        result = qa.audit(ROOT)
        self.assertEqual(len(result['semantic_reads']), 74)
        self.assertTrue(result['complete_semantic_read_after_guards'])
        for record in result['captures'].values():
            self.assertEqual(record['complete_quantization_outputs'], 12)
            self.assertEqual(record['reborrow_buffer_requests'], [1, 0])
            self.assertEqual(record['enable_API_calls'], 16)
            self.assertFalse(record['FFN_workspace_factory_acceptance'])

    def test_new_schema_scope_and_integer_boolean_types(self):
        for key, value in (('schema', 'qwen-ffn-tight-budget-v1'), ('complete', 1),
                           ('whole_model', True), ('performance_acceptance', True),
                           ('budget_bytes', 33554432.0), ('unknown', False)):
            self.reject_manifest(lambda m, k=key, v=value: m.__setitem__(k, v))

    def test_cache_identity_order_and_exact_precharge(self):
        self.reject_manifest(lambda m: m['modes'].reverse())
        for field in ('workspace_cache_budget_bytes', 'actual_initial_resident', 'final_resident'):
            self.reject_manifest(lambda m, k=field: m['modes'][1].__setitem__(k, 0))

    def test_ten_rows_complete_and_ordered(self):
        self.reject_manifest(lambda m: m['modes'][0]['checks'].pop())
        self.reject_manifest(lambda m: m['modes'][0]['checks'].reverse())
        self.reject_manifest(lambda m: m['modes'][0]['checks'].append(copy.deepcopy(m['modes'][0]['checks'][0])))

    def test_enable_flags_before_after_and_refusal(self):
        for index in (0, 1, 2, 4, 5, 6, 8, 9):
            for field in ('success', 'activation_simd_before', 'activation_simd_after', 'healthy_after'):
                self.reject_manifest(lambda m, i=index, k=field: m['modes'][1]['checks'][i].__setitem__(
                    k, not m['modes'][1]['checks'][i][k]))

    def test_enable_cannot_create_commands_or_buffers(self):
        for field in ('SDK_command_requests', 'SDK_buffer_requests'):
            for index in (0, 1, 2, 4, 5, 6, 8, 9):
                self.reject_manifest(lambda m, i=index, k=field: m['modes'][0]['checks'][i].__setitem__(k, 1))

    def test_active_and_idle_exact_ledger_no_refund_or_leak(self):
        for index in (0, 1, 2, 4, 5, 6, 8, 9):
            for field in ('resident_before', 'resident_after'):
                self.reject_manifest(lambda m, i=index, k=field: m['modes'][1]['checks'][i].__setitem__(
                    k, m['modes'][1]['checks'][i][k] + 1))

    def test_original_active_resource_error_not_replaced(self):
        for value in (None, {'code': 5, 'message': qa.ERROR},
                      {'code': 'invalid_argument', 'message': 'a later error'}):
            self.reject_manifest(lambda m, v=value: m['modes'][1]['checks'][5].__setitem__('error', v))

    def test_release_summary_all_original_upload_counts(self):
        for field in ('vector_bytes', 'parameter_bytes', 'vector_upload_SDK_commands', 'vector_upload_SDK_buffers',
                      'parameter_upload_SDK_commands', 'parameter_upload_SDK_buffers', 'actual_resident_after_release'):
            self.reject_manifest(lambda m, k=field: m['modes'][1]['checks'][7].__setitem__(
                k, m['modes'][1]['checks'][7][k] + 1))

    def test_actual_reborrow_allocates_only_when_cache_zero(self):
        for index in (0, 1):
            for field, wrong in (('SDK_buffer_requests', 2), ('SDK_command_requests', 1),
                                 ('elements', 72), ('resident_after_release', 1), ('cached_reborrow_observed', 1)):
                self.reject_manifest(lambda m, i=index, k=field, v=wrong: m['modes'][i]['same_length_reborrow'].__setitem__(k, v))

    def test_quantization_actual_original_terminal_and_count(self):
        for field, wrong in (('SDK_command_requests', 0), ('original_status', 5), ('original_error', {}),
                             ('original_command_retained', False), ('full_CPU_bytes_equal', 1)):
            self.reject_manifest(lambda m, k=field, v=wrong: m['modes'][1]['quantization'][5].__setitem__(k, v))

    def test_quantization_shape_order_or_extra_case(self):
        self.reject_manifest(lambda m: m['modes'][0]['quantization'].reverse())
        for field, wrong in (('blocks', 64), ('input_elements', 16639), ('output_bytes', 18979), ('name', 'q8k-64')):
            self.reject_manifest(lambda m, k=field, v=wrong: m['modes'][0]['quantization'][5].__setitem__(k, v))

    def reject_bytes(self, match, change):
        read = qa.Reads.read

        def modified(reader, path):
            raw = read(reader, path)
            return change(raw) if match(Path(path)) else raw

        with patch.object(qa.Reads, 'read', modified):
            with self.assertRaises(ValueError):
                with qa.Reads() as reads:
                    qa.review_capture(reads, ROOT / 'normal')

    def test_equal_CPU_and_actual_corruption_still_rejected(self):
        self.reject_bytes(lambda p: p.name in ('q8k-65-CPU.bin', 'q8k-65-actual.bin'),
                          lambda raw: raw[:-1] + bytes([raw[-1] ^ 1]))

    def test_full_input_tail_nonfinite_and_signed_zero_checked(self):
        for word in (0x7fc00000, 0x00000000):
            self.reject_bytes(lambda p: p.name == 'q80-65-input.f32',
                              lambda raw, w=word: raw[:-4] + struct.pack('<I', w))
        self.reject_bytes(lambda p: p.name == 'q80-3-input.f32',
                          lambda raw: raw[:132] + b'\0\0\0\0' + raw[136:])

    def test_scale_code_and_Q8K_sum_bytes_checked(self):
        for leaf, offset in (('q80-1-CPU.bin', 0), ('q80-1-actual.bin', 33),
                             ('q8k-1-actual.bin', 3), ('q8k-1-actual.bin', 260), ('q8k-1-CPU.bin', 291)):
            self.reject_bytes(lambda p, name=leaf: p.name == name,
                              lambda raw, i=offset: raw[:i] + bytes([raw[i] ^ 1]) + raw[i + 1:])

    def test_complete_extent_no_truncation_or_trailing_bytes(self):
        for operation in (lambda raw: raw[:-1], lambda raw: raw + b'\0'):
            self.reject_bytes(lambda p: p.name == 'q80-1-actual.bin', operation)


class ArithmeticTests(unittest.TestCase):
    def test_manual_fixture_maximum_tie_and_signed_zero(self):
        raw, _ = qa.fixture('q80', 3)
        self.assertEqual(struct.unpack_from('<f', raw, 7 * 4)[0], 2)
        self.assertEqual(struct.unpack_from('<f', raw, 31 * 4)[0], -2)
        self.assertEqual(struct.unpack_from('<I', raw, 33 * 4)[0], 0x80000000)
        self.assertEqual(struct.unpack_from('<I', raw, 32 * 4)[0], 0)
        for kind, blocks in (('old', 1), ('q80', True), ('q8k', 64)):
            with self.assertRaises(ValueError):
                qa.fixture(kind, blocks)

    def test_literal_Q8_scales_codes_and_zero_blocks(self):
        q80 = qa.quantized_fixture('q80', 3)
        self.assertEqual(q80[:2], b'\x08\x24')
        self.assertEqual(struct.unpack_from('<b', q80, 2)[0], -15)
        self.assertEqual(struct.unpack_from('<b', q80, 9)[0], 127)
        self.assertEqual(struct.unpack_from('<b', q80, 33)[0], -127)
        self.assertEqual(q80[34:68], bytes(34))
        q8k = qa.quantized_fixture('q8k', 65)
        self.assertEqual(q8k[:4], b'\x04\x02\x81\xbc')
        self.assertEqual(struct.unpack_from('<b', q8k, 11)[0], -127)
        self.assertEqual(struct.unpack_from('<b', q8k, 259)[0], 127)
        self.assertEqual(q8k[292:584], bytes(292))
        for block in (0, 2, 3, 64):
            start = 292 * block
            values = struct.unpack_from('<256b', q8k, start + 4)
            self.assertEqual(struct.unpack_from('<16h', q8k, start + 260),
                             tuple(sum(values[i:i + 16]) for i in range(0, 256, 16)))

    def test_exact_integer_nearest_even_positive_and_negative(self):
        for n, d, expected in ((1, 2, 0), (3, 2, 2), (5, 2, 2), (-1, 2, 0), (-3, 2, -2), (-5, 2, -2)):
            self.assertEqual(qa.rne(n, d), expected)


class SafetyTests(unittest.TestCase):
    def test_strict_json_and_nested_bool_integer_equality(self):
        for raw in (b'{"x":0,"x":1}', b'{"x":{"y":0,"y":1}}', b'{"x":1.0}',
                    b'{"x":1e300}', b'{"x":NaN}', b'{"x":Infinity}'):
            with self.assertRaises(ValueError):
                qa.decode(raw)
        with self.assertRaises(ValueError):
            qa.exact({'x': [True]}, {'x': [1]})

    def test_single_link_paths_no_symlink_or_parent_traversal(self):
        with tempfile.TemporaryDirectory(dir='/private/tmp') as tmp:
            root = Path(tmp); path = root / 'input'; path.write_bytes(b'x')
            self.assertEqual(qa.read_owned(path)[0], b'x')
            alias = root / 'alias'; alias.symlink_to(path)
            with self.assertRaises(ValueError): qa.read_owned(alias)
            with self.assertRaises(ValueError): qa.read_owned(root / '..' / root.name / 'input')
            alias.unlink(); os.link(path, alias)
            with self.assertRaises(ValueError): qa.read_owned(path)

    def test_final_read_guard_and_first_error_preserved(self):
        with tempfile.TemporaryDirectory(dir='/private/tmp') as tmp:
            path = Path(tmp) / 'input'; path.write_bytes(b'first')
            with self.assertRaises(ValueError):
                with qa.Reads() as reads:
                    reads.read(path); path.write_bytes(b'later')
            primary = RuntimeError('first semantic error')
            try:
                with qa.Reads() as reads:
                    reads.read(path); path.write_bytes(b'after'); raise primary
            except RuntimeError as error:
                self.assertIs(error, primary)
                self.assertTrue(any('Secondary focused' in note for note in error.__notes__))

    def test_FD_guard_error_survives_close_error(self):
        with tempfile.TemporaryDirectory(dir='/private/tmp') as tmp:
            path = Path(tmp) / 'input'; path.write_bytes(b'x')
            actual_close, actual_fstat = os.close, os.fstat
            def close(fd):
                actual_close(fd); raise OSError('secondary close')
            def fstat(fd):
                actual_fstat(fd); raise ValueError('primary FD failure')
            with patch.object(qa.os, 'close', close), patch.object(qa.os, 'fstat', fstat):
                with self.assertRaisesRegex(ValueError, 'primary FD') as caught:
                    qa.read_owned(path)
            self.assertTrue(any('secondary close' in note for note in caught.exception.__notes__))

    def test_closed_tree_rejects_extra_file_and_symlink(self):
        with tempfile.TemporaryDirectory(dir='/private/tmp') as tmp:
            root = Path(tmp)
            for name, _ in qa.CACHES:
                (root / name).mkdir()
                for kind, _, _ in qa.KINDS:
                    for blocks in qa.BLOCKS:
                        for suffix in ('input.f32', 'CPU.bin', 'actual.bin'):
                            (root / name / f'{kind}-{blocks}-{suffix}').write_bytes(b'')
            (root / 'manifest.json').write_bytes(b'{}')
            qa.tree(root)
            (root / 'cache8/extra').write_bytes(b'')
            with self.assertRaises(ValueError): qa.tree(root)
            (root / 'cache8/extra').unlink()
            path = root / 'cache8/q80-1-CPU.bin'; path.unlink(); path.symlink_to(root / 'manifest.json')
            with self.assertRaises(ValueError): qa.tree(root)


if __name__ == '__main__':
    unittest.main()
