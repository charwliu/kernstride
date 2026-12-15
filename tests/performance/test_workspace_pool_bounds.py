"""Small independent pool-reader counterexamples; no SDK/model/process launch.

Two immutable small real manifests supply positive observations. Mutations are
owned in-memory copies, not GPU evidence. Large-array tests allocate CPU bytes
only; the separate semantic audit reads all four actual large arrays per mode.
"""
import copy
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import verify_workspace_pool_bounds as qa


def row(value, stage, field='allocation_requests'):
    return next(item for item in value['observations'] if item['stage'] == stage and field in item)


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.originals = [qa.decode(qa.owned(qa.CAPTURE / role / 'manifest.json')[0]) for role in ('normal', 'validation')]

    def reject(self, change):
        value = copy.deepcopy(self.originals[0]); change(value)
        with self.assertRaises(ValueError):
            qa.manifest_contract(value)

    def test_both_actual_manifests_all_slots(self):
        for value in self.originals:
            qa.manifest_contract(value)
        self.assertEqual(len(qa.plan()), 70)
        self.assertEqual(len(qa.array_specs()), 16)
        self.assertEqual(sum(count * 4 for _, count, _ in qa.array_specs()), 33558644)

    def test_independent_manual_critical_slot_counts(self):
        actual = qa.plan()
        self.assertEqual(actual[3], ('request', 'slots-cold-513-held', 513, 4, 513))
        self.assertEqual(actual[6], ('request', 'slots-first-512-reborrow', 0, 0, 0))
        self.assertEqual(actual[8], ('request', 'slots-513th-reborrow', 1, 4, 1))
        self.assertEqual(actual[16], ('ledger', 'bytes-two-cold-held', 25165824))
        self.assertEqual(actual[20], ('request', 'bytes-first-reborrow', 0, 0, 0))
        self.assertEqual(actual[21], ('request', 'bytes-second-reborrow', 1, 8388608, 1))
        self.assertEqual(actual[38], ('ledger', 'owners-old-short-new-held', 8388652))
        self.assertEqual(actual[63], ('ledger', 'budget-hit-full', 8388616))

    def test_order_missing_extra_duplicate_slots(self):
        self.reject(lambda m: m['observations'].pop())
        self.reject(lambda m: m['observations'].reverse())
        self.reject(lambda m: m['observations'].append(copy.deepcopy(m['observations'][0])))
        self.reject(lambda m: m['observations'].__setitem__(6, copy.deepcopy(m['observations'][3])))

    def test_configuration_source_scope_and_exact_types(self):
        for key, wrong in (('schema', 'invalid-workspace-cache-v1'), ('complete', 1), ('object_limit', 513),
                           ('cache_bytes', 8388607), ('GPU_compute_exercised', True), ('Muse_or_Session_acceptance', True),
                           ('performance_acceptance', True), ('model_loaded', True), ('unknown', False)):
            self.reject(lambda m, k=key, v=wrong: m.__setitem__(k, v))
        for index in (0, 11, 26, 45, 51):
            self.reject(lambda m, i=index: m['observations'][i].__setitem__('budget_bytes', m['observations'][i]['budget_bytes'] + 1))

    def test_actual_and_selfsigned_expected_ledger_both_cannot_change(self):
        for original in self.originals[0]['observations']:
            if 'resident_bytes' not in original:
                continue
            stage = original['stage']
            def change(m, name=stage):
                item = row(m, name, 'resident_bytes')
                item['resident_bytes'] += 1
                item['expected_resident_bytes'] += 1
            self.reject(change)

    def test_ledger_health_and_modes_unchanged(self):
        for field in ('failed', 'activation_simd', 'fused_guards'):
            self.reject(lambda m, f=field: row(m, 'budget-third-four-refused-unchanged', 'resident_bytes').__setitem__(f, True))

    def test_all_original_request_parameters_and_return_bits(self):
        for key, wrong in (('ordinal', 512), ('device_address', 0), ('device_address', True),
                           ('requested_bytes', 8), ('resource_options', 0), ('SDK_call_returned', False),
                           ('SDK_returned_address', 0), ('SDK_returned_nil', True), ('SDK_returned_length', 8),
                           ('SDK_storage_mode', 2), ('SDK_hazard_tracking_mode', 0)):
            self.reject(lambda m, k=key, v=wrong: row(m, 'slots-cold-513-held')['requests'][-1].__setitem__(k, v))

    def test_receiver_drift_and_duplicate_cold_allocations(self):
        self.reject(lambda m: row(m, 'slots-cold-513-held')['requests'][-1].__setitem__(
            'device_address', row(m, 'slots-cold-513-held')['requests'][0]['device_address'] + 8))
        self.reject(lambda m: row(m, 'slots-cold-513-held')['requests'][-1].__setitem__(
            'SDK_returned_address', row(m, 'slots-cold-513-held')['requests'][0]['SDK_returned_address']))

    def test_counter_flags_and_expected_counter_not_authority(self):
        for key, wrong in (('allocation_requests', True), ('command_requests', 1), ('overflow', True),
                           ('expected_allocation_requests', 0)):
            self.reject(lambda m, k=key, v=wrong: row(m, 'slots-513th-reborrow').__setitem__(k, v))
        self.reject(lambda m: row(m, 'slots-first-512-reborrow').__setitem__('expected_allocation_requests', None))
        self.reject(lambda m: row(m, 'slots-create').__setitem__('expected_allocation_requests', 0))

    def test_every_request_window_zero_command_policy(self):
        for item in self.originals[0]['observations']:
            if 'allocation_requests' in item:
                self.reject(lambda m, name=item['stage']: row(m, name).__setitem__('command_requests', 1))

    def test_known_live_owners_cannot_alias_new_SDK_objects(self):
        for target, source in (('slots-513th-reborrow', 'slots-cold-513-held'),
            ('bytes-cold-second', 'bytes-cold-first'), ('bytes-second-reborrow', 'bytes-cold-first'),
            ('owners-held-owner-not-idle', 'owners-initial'), ('owners-different-length-miss', 'owners-initial'),
            ('owners-different-length-miss', 'owners-held-owner-not-idle'), ('budget-second-four', 'budget-first-four')):
            self.reject(lambda m, t=target, s=source: row(m, t)['requests'][0].__setitem__(
                'SDK_returned_address', row(m, s)['requests'][0]['SDK_returned_address']))

    def test_released_SDK_address_reuse_is_legal(self):
        value = copy.deepcopy(self.originals[0])
        row(value, 'slots-513th-reborrow')['requests'][0]['SDK_returned_address'] = \
            row(value, 'slots-cold-513-held')['requests'][-1]['SDK_returned_address']
        row(value, 'bytes-second-reborrow')['requests'][0]['SDK_returned_address'] = \
            row(value, 'bytes-cold-second')['requests'][0]['SDK_returned_address']
        qa.manifest_contract(value)

    def test_budget_original_refusal_classification_and_text(self):
        for stage in ('budget-create-Result', 'budget-no-active-room-Result', 'budget-third-four-refused-Result',
                      'budget-eight-refused-Result'):
            for field, wrong in (('success', True), ('error_code', 0), ('error_code', True), ('error_message', 'later failure')):
                self.reject(lambda m, s=stage, k=field, v=wrong: row(m, s, 'error_code').__setitem__(k, v))

    def test_exact_array_metadata_no_paths_or_partial_raw_claims(self):
        for key, wrong in (('file', '../raw.f32'), ('elements', 2097151), ('raw_bytes', 8388604), ('raw_saved', False)):
            self.reject(lambda m, k=key, v=wrong: m['arrays'][2].__setitem__(k, v))
        self.reject(lambda m: m['arrays'].reverse())


class ArrayTests(unittest.TestCase):
    def test_manual_small_bits_and_slot_rational_sequence(self):
        self.assertEqual(qa.expected_array('slots-cold-all')[:4], b'\0\0\x80\x3a')
        self.assertEqual(struct.unpack('<f', qa.expected_array('slots-cold-all')[-4:])[0], 513 / 1024)
        self.assertEqual(struct.unpack('<f', qa.expected_array('slots-warm-all')[-4:])[0], -513 / 2048)
        expected = struct.pack('<4I', 0x3f800000, 0x80000000, 0x40000000, 0xc0400000)
        self.assertEqual(qa.expected_array('owners-old-final'), expected)
        qa.compare_array(expected, 'owners-old-final')

    def test_four_full_large_arrays_including_last_word(self):
        for stem, word in (('bytes-cold-first', 0x3f800000), ('bytes-cold-second', 0xc0000000),
                           ('bytes-warm-first-after-second', 0x40400000), ('bytes-warm-second', 0xc0800000)):
            raw = struct.pack('<I', word) * 2097152
            qa.compare_array(raw, stem)
            with self.assertRaises(ValueError):
                qa.compare_array(raw[:-4] + struct.pack('<I', word ^ 1), stem)

    def test_signed_zero_nonfinite_extent_and_extra_bytes(self):
        raw = qa.expected_array('owners-old-final')
        for wrong in (raw[:4] + bytes(4) + raw[8:], raw[:-4] + struct.pack('<I', 0x7fc00000), raw[:-1], raw + b'\0'):
            with self.assertRaises(ValueError):
                qa.compare_array(wrong, 'owners-old-final')


class SafetyTests(unittest.TestCase):
    def test_strict_nested_JSON_duplicate_nonfinite_and_integer_bool(self):
        for raw in (b'{"a":0,"a":1}', b'{"a":{"b":0,"b":1}}', b'{"a":1.0}', b'{"a":1e999}',
                    b'{"a":NaN}', b'{"a":Infinity}', b'\xff'):
            with self.assertRaises(ValueError): qa.decode(raw)
        for value in (True, -1, 1 << 64, 1.0):
            with self.assertRaises(ValueError): qa.uint(value)

    def test_FD_paths_symlinks_hardlinks_and_parent_traversal(self):
        with tempfile.TemporaryDirectory(dir='/private/tmp') as tmp:
            root = Path(tmp); path = root / 'raw'; path.write_bytes(b'raw')
            self.assertEqual(qa.owned(path)[0], b'raw')
            link = root / 'link'; link.symlink_to(path)
            with self.assertRaises(ValueError): qa.owned(link)
            with self.assertRaises(ValueError): qa.owned(root / '..' / root.name / 'raw')
            link.unlink(); os.link(path, link)
            with self.assertRaises(ValueError): qa.owned(path)

    def test_read_after_change_and_primary_error_preservation(self):
        with tempfile.TemporaryDirectory(dir='/private/tmp') as tmp:
            path = Path(tmp) / 'raw'; path.write_bytes(b'old')
            with self.assertRaises(ValueError):
                with qa.Reads() as reads: reads.read(path); path.write_bytes(b'new')
            primary = RuntimeError('first content error')
            try:
                with qa.Reads() as reads: reads.read(path); path.write_bytes(b'end'); raise primary
            except RuntimeError as error:
                self.assertIs(error, primary)
                self.assertTrue(any('Secondary pool' in note for note in error.__notes__))

    def test_close_cannot_replace_first_FD_failure(self):
        with tempfile.TemporaryDirectory(dir='/private/tmp') as tmp:
            path = Path(tmp) / 'raw'; path.write_bytes(b'raw')
            real_close = os.close
            def close(fd): real_close(fd); raise OSError('secondary close')
            with (patch.object(qa.os, 'fstat', side_effect=ValueError('primary FD')),
                  patch.object(qa.os, 'close', side_effect=close)):
                with self.assertRaisesRegex(ValueError, 'primary FD') as caught: qa.owned(path)
            self.assertTrue(any('secondary close' in note for note in caught.exception.__notes__))

    def test_closed_tree_no_extra_missing_or_symlink_leaf(self):
        with tempfile.TemporaryDirectory(dir='/private/tmp') as tmp:
            root = Path(tmp)
            (root / 'manifest.json').write_bytes(b'{}')
            for stem, _, _ in qa.array_specs(): (root / (stem + '.f32')).write_bytes(b'')
            qa.closed_tree(root)
            extra = root / 'extra'; extra.write_bytes(b'')
            with self.assertRaises(ValueError): qa.closed_tree(root)
            extra.unlink(); leaf = root / 'owners-peer.f32'; leaf.unlink()
            with self.assertRaises(ValueError): qa.closed_tree(root)
            leaf.symlink_to(root / 'manifest.json')
            with self.assertRaises(ValueError): qa.closed_tree(root)


if __name__ == '__main__': unittest.main()
