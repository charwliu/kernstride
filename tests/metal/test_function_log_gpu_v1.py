"""日志故障证据读者的独立 CPU 测试；全部夹具均为假数据，不是 SDK/GPU 事实。

仅导入纯数据读者。合成的程序、库、PID、运行时日志和 wait 声明从不被执行；
唯一子进程用于带超时验证无写端 FIFO，不启动设备或接触模型。
预期对象独立对照 command_trap.cpp 的 KS_VALIDATION_LOG_PROBE 分支及
fault_evidence.hpp 编写，不借用被测读者的常量或对象生成器。
"""

import contextlib
import errno
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


READER_PATH = Path(__file__).with_name('verify_function_log_gpu_v1.py')
SPEC = importlib.util.spec_from_file_location('independent_function_log_reader', READER_PATH)
reader = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reader)

REJECTIONS = (
    'reject-old-embedding', 'reject-old-download', 'reject-old-zeros',
    'reject-cross-embedding', 'reject-cross-download',
)
ROWS = ('baseline.f32', 'trap-library-control.f32', 'fresh.f32')
CAPTURE_NAMES = {
    'manifest.json', 'environment.json', 'library-identities.json',
    'actual-command-result.json', 'attempt-state.json', *ROWS,
    *(name + '.json' for name in REJECTIONS),
}
FAULT = ('Metal MXFP8 embedding command: status=4; '
         'shader-validation type=0; command_error=none')
SUCCESS = ('actual SDK validation log, isolation and fresh context passed; '
           'native status5 not claimed\n')


def digest(data):
    """只散列本测试创建的小字节串。"""
    return hashlib.sha256(data).hexdigest()


def error(phase, code='invalid_argument', number=5, message='CPU 合成的拒绝诊断'):
    """独立逐字段抄写 C++ 错误文档合同。"""
    return dict(schema='metal-command-fault-error-v1', status='error', phase=phase,
                exception_kind='returned_error', error_code=code, error_code_value=number,
                message=message, this_probe_published_success=False)


class SyntheticCapture:
    """13 文件夹具；信任副本和假输入置于捕获目录外，所有输入均不可执行。"""

    def __init__(self, root):
        self.root = Path(root)
        self.capture = self.root / 'capture'
        self.capture.mkdir()
        self.program = self.root / 'synthetic-program.cpu.txt'
        self.good = self.root / 'synthetic-good.library-bytes'
        self.trap = self.root / 'synthetic-trap.library-bytes'
        self.providers = [self.root / name for name in (
            'synthetic-libcxx.txt', 'synthetic-abi.txt', 'synthetic-unwind.txt')]
        for index, path in enumerate([self.program, self.good, self.trap, *self.providers]):
            path.write_bytes(('CPU SYNTHETIC ONLY, never execute; input %d\n' % index).encode())
        self.good_sha = digest(self.good.read_bytes())
        self.trap_sha = digest(self.trap.read_bytes())
        self.command = [str(p) for p in (self.program, self.good, self.trap, self.capture)]
        self.runtime = ['runtime std::generic_category -> ' + str(self.providers[0]),
                        'runtime __cxa_throw -> ' + str(self.providers[1]),
                        'runtime _Unwind_Resume -> ' + str(self.providers[2])]
        self.stdout = self.root / 'synthetic.stdout'
        self.stderr = self.root / 'synthetic.stderr'
        self.result = self.root / 'synthetic-result.json'
        self.binding = self.root / 'synthetic-before.json'
        self.trust = self.root / 'synthetic-external-trust.json'
        self.stdout.write_text(SUCCESS)
        self.stderr.write_text('\n'.join(self.runtime + [
            'Metal API Validation Enabled', 'Metal GPU Validation Enabled', 'Trap hit',
        ]) + '\n')
        self.put(self.result, dict(pid=424242, actual_exit=0, original_Popen_wait=True,
                                   command=self.command))
        before = dict(schema='metal-function-log-gpu-before-v1', native_command=self.command,
                      selected_files={str(p): dict(bytes=p.stat().st_size, sha256=digest(p.read_bytes()))
                                      for p in [self.program, self.good, self.trap, *self.providers]},
                      good_library_sha256=self.good_sha, trap_library_sha256=self.trap_sha,
                      expected_runtime_lines=self.runtime)
        self.put(self.binding, before)
        self.put(self.trust, before)
        self.put('environment.json', {
            'MTL_DEBUG_LAYER': '1', 'MTL_DEBUG_LAYER_ERROR_MODE': 'assert',
            'MTL_SHADER_VALIDATION': '1', 'MTL_SHADER_VALIDATION_DEFAULT_STATE': 'all',
            'MTL_SHADER_VALIDATION_GLOBAL_MEMORY': '1', 'MTL_SHADER_VALIDATION_FAIL_MODE': 'zerofill',
            'MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING': '1',
            'MTL_SHADER_VALIDATION_REPORT_TO_STDERR': '1',
            'MTL_SHADER_VALIDATION_ABORT_ON_FAULT': '0', 'MTL_SHADER_VALIDATION_DISABLE_PIPELINES': '',
        })
        self.put('library-identities.json', dict(good_sha256=self.good_sha, trap_sha256=self.trap_sha))
        self.put('actual-command-result.json', error('actual_trap_command', 'io', 0, FAULT))
        self.put('attempt-state.json', dict(returned_success=False, failed=True,
                                            resident_before=3136, resident_after=3136))
        for name in REJECTIONS:
            self.put(name + '.json', error(name))
        for name in ROWS:
            (self.capture / name).write_bytes(bytes(1024))
        self.put('manifest.json', dict(
            schema='metal-validation-log-component-v1', actual_shader_validation_log_error=True,
            actual_embedding_command_error=False, native_status_error_observed=False,
            rows=8, columns=256, per_context_budget=1048576, good_library_sha256=self.good_sha,
            trap_library_sha256=self.trap_sha, library_post_verified=True,
            failed_context_isolated=True, failed_and_cross_context_rejections=5,
            explicit_fresh_context=True, complete_positive_zero_rows=3, model_execution=False,
            full_session_rebuild=False, natural_driver_fault_taxonomy_verified=False))

    def path(self, path):
        return path if isinstance(path, Path) else self.capture / path

    def put(self, path, value):
        self.path(path).write_text(json.dumps(value, ensure_ascii=False) + '\n')

    def get(self, path):
        return json.loads(self.path(path).read_bytes())

    def change(self, path, **fields):
        value = self.get(path)
        value.update(fields)
        self.put(path, value)

    def bind(self, transform):
        """同步改外部绑定与信任副本，检查其内容约束而非仅副本相等。"""
        value = self.get(self.binding)
        transform(value)
        self.put(self.binding, value)
        self.put(self.trust, value)

    def verify(self):
        return reader.verify_execution(self.capture, self.stdout, self.stderr,
                                       self.result, self.binding, self.trust)

    def component(self, good=None, trap=None):
        return reader.verify_capture(self.capture, self.good_sha if good is None else good,
                                     self.trap_sha if trap is None else trap)


class ReaderTests(unittest.TestCase):
    """按独立风险分组，有限子例覆盖边界，避免字段笛卡尔积。"""

    @contextlib.contextmanager
    def fixture(self):
        with tempfile.TemporaryDirectory(prefix='metal-reader-CPU-SYNTHETIC-') as root:
            yield SyntheticCapture(root)

    def rejected(self, fixture, message=None):
        with self.assertRaisesRegex((ValueError, OSError), message or '.'):
            fixture.verify()

    def test_positive_exact_13_file_contract_and_conservative_claims(self):
        with self.fixture() as f:
            self.assertEqual({p.name for p in f.capture.iterdir()}, CAPTURE_NAMES)
            self.assertEqual(len(CAPTURE_NAMES), 13)
            expected = dict(passed=True, capture_files=13, complete_F32_values=768,
                            actual_validation_log_contract_verified=True,
                            native_status5_or_full_model_rebuild_verified=False,
                            process_exit_or_input_guards_verified=False)
            self.assertEqual(f.component(), expected)
            self.assertEqual(f.verify(), expected)

    def test_status5_ordinary_error_and_unexpected_success_rejected(self):
        documents = [
            error('actual_trap_command', 'io', 0,
                  'Metal MXFP8 embedding command: status=5; command_error=synthetic'),
            error('actual_trap_command', 'io', 0, 'ordinary I/O failure'),
            error('actual_trap_command', 'invalid_argument', 5, FAULT),
            {'unexpected_success': True},
        ]
        for document in documents:
            with self.subTest(document=document), self.fixture() as f:
                f.put('actual-command-result.json', document)
                self.rejected(f, 'Actual SDK validation-log error')

    def test_error_document_shape_phase_code_and_publication(self):
        for key, value in [('phase', 'fresh_row'), ('exception_kind', 'engine_failure'),
                           ('error_code_value', 5), ('this_probe_published_success', True),
                           ('status', 'success'), ('schema', 'other')]:
            with self.subTest(key=key), self.fixture() as f:
                f.change('actual-command-result.json', **{key: value})
                self.rejected(f)

    def test_isolation_and_exact_resident_budget(self):
        for fields in [dict(returned_success=True), dict(failed=False),
                       dict(resident_after=4160), dict(resident_before=0, resident_after=0),
                       dict(resident_before=3137, resident_after=3137)]:
            with self.subTest(fields=fields), self.fixture() as f:
                f.change('attempt-state.json', **fields)
                self.rejected(f, 'Failure isolation or output budget')

    def test_all_five_refusals_required_and_not_success(self):
        for name in REJECTIONS:
            with self.subTest(name=name), self.fixture() as f:
                f.put(name + '.json', {'unexpected_success': True})
                self.rejected(f, 'Missing rejection diagnostic')
        for fields in [dict(message=''), dict(message=5), dict(error_code='io'),
                       dict(error_code_value=True), dict(phase='another_phase')]:
            with self.subTest(fields=fields), self.fixture() as f:
                f.change('reject-old-zeros.json', **fields)
                self.rejected(f)

    def test_positive_zero_requires_every_bit_of_all_three_rows(self):
        # 末元素差异避免只检查首元素/抽样；负零不能按 float 相等误收。
        for name in ROWS:
            for bits in [0x80000000, 0x00000001, 0x3f800000, 0x7fc00000]:
                with self.subTest(name=name, bits=hex(bits)), self.fixture() as f:
                    (f.capture / name).write_bytes(bytes(1020) + struct.pack('<I', bits))
                    self.rejected(f, 'Complete positive-zero row')
        for length in [0, 1023, 1025, 2048]:
            with self.subTest(length=length), self.fixture() as f:
                (f.capture / 'fresh.f32').write_bytes(bytes(length))
                self.rejected(f, 'Complete positive-zero row')

    def test_manifest_shape_budget_and_claims(self):
        for fields in [dict(rows=256, columns=8), dict(columns=255), dict(per_context_budget=2097152),
                       dict(complete_positive_zero_rows=2), dict(explicit_fresh_context=False),
                       dict(actual_embedding_command_error=True), dict(native_status_error_observed=True),
                       dict(actual_shader_validation_log_error=False), dict(model_execution=True),
                       dict(full_session_rebuild=True), dict(natural_driver_fault_taxonomy_verified=True)]:
            with self.subTest(fields=fields), self.fixture() as f:
                f.change('manifest.json', **fields)
                self.rejected(f, 'Complete validation-log manifest')

    def test_inventory_every_missing_file_and_extra_file(self):
        for name in sorted(CAPTURE_NAMES):
            with self.subTest(missing=name), self.fixture() as f:
                (f.capture / name).unlink()
                self.rejected(f, 'Complete capture inventory')
        for name in ['unexpected-success.f32', 'error.json', '.extra']:
            with self.subTest(extra=name), self.fixture() as f:
                (f.capture / name).write_bytes(b'CPU synthetic extra')
                self.rejected(f, 'Complete capture inventory')

    def test_complete_json_objects_reject_extra_or_missing_keys(self):
        for name in ['manifest.json', 'environment.json', 'library-identities.json',
                     'actual-command-result.json', 'attempt-state.json', 'reject-cross-download.json']:
            for operation in ['missing', 'extra']:
                with self.subTest(name=name, operation=operation), self.fixture() as f:
                    value = f.get(name)
                    if operation == 'missing':
                        del value[next(iter(value))]
                    else:
                        value['synthetic_extra'] = False
                    f.put(name, value)
                    self.rejected(f)

    def test_bool_int_float_confusion_rejected(self):
        cases = [('actual-command-result.json', 'error_code_value', False),
                 ('actual-command-result.json', 'this_probe_published_success', 0),
                 ('attempt-state.json', 'failed', 1), ('attempt-state.json', 'returned_success', 0),
                 ('attempt-state.json', 'resident_after', 3136.0),
                 ('manifest.json', 'model_execution', 0), ('manifest.json', 'rows', 8.0),
                 ('manifest.json', 'library_post_verified', 1),
                 ('reject-old-download.json', 'error_code_value', 5.0)]
        for name, key, value in cases:
            with self.subTest(name=name, key=key, value=value), self.fixture() as f:
                f.change(name, **{key: value})
                self.rejected(f)

    def test_actual_validation_environment_exact(self):
        for key, value in [('MTL_SHADER_VALIDATION', '0'),
                           ('MTL_SHADER_VALIDATION_ABORT_ON_FAULT', '1'),
                           ('MTL_SHADER_VALIDATION_DISABLE_PIPELINES', 'all'),
                           ('MTL_DEBUG_LAYER', 1)]:
            with self.subTest(key=key), self.fixture() as f:
                f.change('environment.json', **{key: value})
                self.rejected(f, 'Actual probe environment')

    def test_duplicate_json_keys_at_top_and_nested_levels(self):
        for location in ['manifest', 'nested_binding', 'result']:
            with self.subTest(location=location), self.fixture() as f:
                path = {'manifest': f.capture / 'manifest.json', 'nested_binding': f.binding,
                        'result': f.result}[location]
                raw = path.read_text()
                if location == 'nested_binding':
                    raw = raw.replace('"bytes": ', '"bytes": 0, "bytes": ', 1)
                else:
                    key = 'rows' if location == 'manifest' else 'pid'
                    raw = raw[:-2] + ', "%s": %d}\n' % (key, 8 if key == 'rows' else 424242)
                path.write_text(raw)
                self.rejected(f, 'Duplicate JSON key')

    def test_nonfinite_json_constants(self):
        for token in ['NaN', 'Infinity', '-Infinity']:
            with self.subTest(token=token), self.fixture() as f:
                f.result.write_text('{"pid":' + token + '}')
                self.rejected(f, 'Nonfinite JSON')

    def test_malformed_json_and_wrong_document_shape(self):
        for raw in [b'{"rows":8,}', b'{}\n{}', b'\xff', b'[]', b'null']:
            with self.subTest(raw=raw), self.fixture() as f:
                (f.capture / 'manifest.json').write_bytes(raw)
                self.rejected(f)

    def test_exponent_overflow_must_not_load_as_infinity(self):
        # parse_constant 不会接收到 1e999；该反例必须真实拒绝，不能标 expectedFailure。
        for token in ['1e999', '-1e999']:
            with self.subTest(token=token), self.fixture() as f:
                path = f.root / 'synthetic-overflow.json'
                path.write_text('{"value":' + token + '}')
                with self.assertRaises(ValueError):
                    reader.load(path)

    def test_library_sha_encoding_and_distinctness(self):
        for good, trap in [('a' * 63, 'b' * 64), ('A' * 64, 'b' * 64),
                           ('g' * 64, 'b' * 64), ('a' * 64, 'a' * 64)]:
            with self.subTest(good=good, trap=trap), self.fixture() as f:
                with self.assertRaises(ValueError):
                    f.component(good, trap)

    def test_manifest_and_capture_library_identity_must_match_bound_inputs(self):
        for name, key in [('library-identities.json', 'good_sha256'),
                          ('library-identities.json', 'trap_sha256'),
                          ('manifest.json', 'good_library_sha256'),
                          ('manifest.json', 'trap_library_sha256')]:
            with self.subTest(name=name, key=key), self.fixture() as f:
                f.change(name, **{key: 'a' * 64})
                self.rejected(f)
        for key in ['good_library_sha256', 'trap_library_sha256']:
            with self.subTest(before=key), self.fixture() as f:
                f.bind(lambda doc: doc.update({key: 'a' * 64}))
                self.rejected(f, 'Library identity detached')

    def test_program_and_each_library_must_be_bound(self):
        for index in range(3):
            with self.subTest(index=index), self.fixture() as f:
                f.bind(lambda doc: doc['selected_files'].pop(f.command[index]))
                self.rejected(f, 'Program and both libraries must be bound')

    def test_bound_library_sha_must_be_string_even_when_trust_agrees(self):
        # 同时改身份与选中输入记录，避免只测两字段不相等而漏测类型混淆。
        for value in [None, True, 64, ['a' * 64], {'sha256': 'a' * 64}]:
            with self.subTest(value=value), self.fixture() as f:
                def corrupt(doc):
                    doc['good_library_sha256'] = value
                    doc['selected_files'][str(f.good)]['sha256'] = value
                f.bind(corrupt)
                self.rejected(f, 'Bound input changed')

    def test_changed_input_sha_size_and_same_size_content(self):
        for index in range(6):
            with self.subTest(index=index), self.fixture() as f:
                path = [f.program, f.good, f.trap, *f.providers][index]
                original = path.read_bytes()
                path.write_bytes(b'X' + original[1:])
                self.rejected(f, 'Bound input changed')
        with self.fixture() as f:
            f.program.write_bytes(f.program.read_bytes() + b'X')
            self.rejected(f, 'Bound input changed')

    def test_result_original_wait_exit_and_pid_types(self):
        for key, value in [('original_Popen_wait', False), ('original_Popen_wait', 1),
                           ('actual_exit', 1), ('actual_exit', -9), ('actual_exit', False),
                           ('actual_exit', 0.0), ('pid', 0), ('pid', -1), ('pid', True),
                           ('pid', '424242'), ('pid', 424242.0)]:
            with self.subTest(key=key, value=value), self.fixture() as f:
                f.change(f.result, **{key: value})
                self.rejected(f)
        for key in ['original_Popen_wait', 'actual_exit', 'pid', 'command']:
            with self.subTest(missing=key), self.fixture() as f:
                doc = f.get(f.result)
                del doc[key]
                f.put(f.result, doc)
                self.rejected(f)

    def test_command_original_arguments_and_bound_capture(self):
        with self.fixture() as f:
            f.change(f.result, command=[*f.command[:2], str(f.good), f.command[3]])
            self.rejected(f, 'Original command differs')
        for shape in ['short', 'string', 'nonstring', 'capture']:
            with self.subTest(shape=shape), self.fixture() as f:
                command = f.command.copy()
                if shape == 'short':
                    command.pop()
                elif shape == 'string':
                    command = ' '.join(command)
                elif shape == 'nonstring':
                    command[0] = 3
                else:
                    command[-1] = str(f.root / 'other-capture')
                f.bind(lambda doc: doc.update(native_command=command))
                self.rejected(f, 'Bound (command|capture path)')

    def test_trust_mismatch_same_path_inside_capture_and_wrong_schema(self):
        with self.fixture() as f:
            f.change(f.trust, good_library_sha256='a' * 64)
            self.rejected(f, 'Complete external before/trust')
        with self.fixture() as f:
            f.trust = f.binding
            self.rejected(f, 'Trust must be external and distinct')
        with self.fixture() as f:
            inside = f.capture / 'external-trust.json'
            inside.write_bytes(f.trust.read_bytes())
            f.trust = inside
            self.rejected(f, 'Trust must be external and distinct')
        with self.fixture() as f:
            f.bind(lambda doc: doc.update(schema='other'))
            self.rejected(f, 'Wrong before schema')

    def test_complete_stdout_not_substring(self):
        for raw in [b'', SUCCESS.rstrip().encode(), b'prefix\n' + SUCCESS.encode(),
                    SUCCESS.encode() + b'extra\n']:
            with self.subTest(raw=raw), self.fixture() as f:
                f.stdout.write_bytes(raw)
                self.rejected(f, 'Complete original stdout')

    def test_each_validation_log_marker_required(self):
        for marker in ['Metal API Validation Enabled', 'Metal GPU Validation Enabled', 'Trap hit']:
            with self.subTest(marker=marker), self.fixture() as f:
                f.stderr.write_text(f.stderr.read_text().replace(marker, 'missing'))
                self.rejected(f, 'Actual SDK validation/trap log absent')

    def test_runtime_missing_changed_extra_or_reordered(self):
        for lines in [[], ['runtime libc++=wrong', 'runtime libunwind=wrong'],
                      ['runtime extra=unbound'], ['reverse']]:
            with self.subTest(lines=lines), self.fixture() as f:
                runtime = list(reversed(f.runtime)) if lines == ['reverse'] else lines
                f.stderr.write_text('\n'.join(runtime + [
                    'Metal API Validation Enabled', 'Metal GPU Validation Enabled', 'Trap hit']) + '\n')
                self.rejected(f, 'Original private LLVM providers differ')

    def test_old_two_arbitrary_runtime_lines_are_explicit_negative_control(self):
        # 原 V1 假正例保留为明确反例，不能用任意两行代替实际三提供者合同。
        with self.fixture() as f:
            old = ['runtime libc++=' + str(f.providers[0]),
                   'runtime libunwind=' + str(f.providers[2])]
            f.bind(lambda doc: doc.update(expected_runtime_lines=old))
            f.stderr.write_text('\n'.join(old + [
                'Metal API Validation Enabled', 'Metal GPU Validation Enabled', 'Trap hit']) + '\n')
            self.rejected(f, 'Three runtime providers required')

    def test_empty_expected_and_actual_runtime_identity_must_be_rejected(self):
        # 两边都空不能把“相等”当作已验证了私有 LLVM 提供者。
        with self.fixture() as f:
            f.bind(lambda doc: doc.update(expected_runtime_lines=[]))
            f.stderr.write_text('Metal API Validation Enabled\nMetal GPU Validation Enabled\nTrap hit\n')
            self.rejected(f, 'Three runtime providers required')

    def test_runtime_libraries_must_remain_in_selected_input_binding(self):
        # 保留原运行时行，只从绑定/信任副本同时删除提供者，暴露身份与输入脱离。
        with self.fixture() as f:
            f.bind(lambda doc: [doc['selected_files'].pop(str(path)) for path in f.providers])
            self.rejected(f, 'Runtime provider must be bound')

    def test_positive_pid_is_external_observation_not_process_authentication(self):
        # 纯读者没有可信的原 PID 锚点；正整数通过不构成实际进程身份验证。
        with self.fixture() as f:
            f.change(f.result, pid=424243)
            result = f.verify()
            self.assertFalse(result['process_exit_or_input_guards_verified'])

    def test_sanitizer_failures_rejected(self):
        for diagnostic in ['ERROR: AddressSanitizer: synthetic',
                           'synthetic.cpp:1:2: runtime error: synthetic UB']:
            with self.subTest(diagnostic=diagnostic), self.fixture() as f:
                f.stderr.write_text(f.stderr.read_text() + diagnostic + '\n')
                self.rejected(f, 'Original sanitizer failure')

    def test_regular_open_flags_and_fstat_used(self):
        with self.fixture() as f:
            path = f.capture / 'fresh.f32'
            with mock.patch.object(reader.os, 'open', wraps=os.open) as opened, \
                    mock.patch.object(reader.os, 'fstat', wraps=os.fstat) as inspected:
                self.assertEqual(reader.regular(path), bytes(1024))
            self.assertEqual(opened.call_count, 1)
            self.assertEqual(opened.call_args.args[1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            self.assertGreaterEqual(inspected.call_count, 2)

    def test_regular_symlink_hardlink_and_directory_rejected(self):
        for kind in ['symlink', 'hardlink', 'directory']:
            with self.subTest(kind=kind), self.fixture() as f:
                path = f.capture / 'fresh.f32'
                saved = f.root / 'synthetic-saved-row'
                path.rename(saved)
                if kind == 'symlink':
                    path.symlink_to(saved)
                elif kind == 'hardlink':
                    os.link(saved, path)
                else:
                    path.mkdir()
                self.rejected(f)

    def test_external_evidence_symlink_and_hardlink_rejected(self):
        for attribute in ['binding', 'trust', 'result', 'stdout', 'stderr', 'program']:
            for kind in ['symlink', 'hardlink']:
                with self.subTest(attribute=attribute, kind=kind), self.fixture() as f:
                    path = getattr(f, attribute)
                    saved = f.root / ('saved-' + attribute)
                    path.rename(saved)
                    if kind == 'symlink':
                        path.symlink_to(saved)
                    else:
                        os.link(saved, path)
                    self.rejected(f)

    def test_capture_directory_symlink_rejected(self):
        with self.fixture() as f:
            actual = f.capture
            f.capture = f.root / 'capture-link'
            f.capture.symlink_to(actual, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, 'Capture must be a real directory'):
                f.component()

    def test_fifo_without_writer_rejected_with_finite_timeout(self):
        # 子进程只 import 纯读者并读 FIFO；从不执行合成 native_command。
        with self.fixture() as f:
            fifo = f.root / 'synthetic-no-writer.fifo'
            os.mkfifo(fifo)
            self.assertTrue(stat.S_ISFIFO(fifo.lstat().st_mode))
            code = (
                'import importlib.util, sys\n'
                's=importlib.util.spec_from_file_location("cpu_reader", sys.argv[1])\n'
                'm=importlib.util.module_from_spec(s); s.loader.exec_module(m)\n'
                'try: m.regular(sys.argv[2])\n'
                'except ValueError as e:\n'
                ' assert "Expected ordinary unique file" in str(e), str(e)\n'
                ' print("CPU FIFO without writer rejected"); sys.exit(0)\n'
                'sys.exit(19)\n'
            )
            completed = subprocess.run([sys.executable, '-B', '-c', code, str(READER_PATH), str(fifo)],
                                       capture_output=True, timeout=5, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr.decode())
            self.assertEqual(completed.stdout, b'CPU FIFO without writer rejected\n')

    def test_file_budget_rejects_sparse_64_mib_plus_one(self):
        with self.fixture() as f:
            path = f.root / 'synthetic-sparse-budget.bin'
            with path.open('wb') as stream:
                stream.truncate(64 * 1024 * 1024 + 1)
            with self.assertRaisesRegex(ValueError, 'file budget exceeded'):
                reader.regular(path)

    def test_file_budget_includes_exactly_64_mib(self):
        # 仅本测试新建的稀疏零文件；不是模型权重或设备缓冲。
        with self.fixture() as f:
            path = f.root / 'synthetic-exact-budget.bin'
            limit = 64 * 1024 * 1024
            with path.open('wb') as stream:
                stream.truncate(limit)
            raw = reader.regular(path)
            self.assertEqual(len(raw), limit)
            self.assertEqual(raw.count(0), limit)

    def test_regular_detects_metadata_race_and_short_read(self):
        for field in ['st_dev', 'st_ino', 'st_size', 'st_nlink', 'st_mtime_ns', 'st_ctime_ns']:
            with self.subTest(field=field), self.fixture() as f:
                path = f.capture / 'fresh.f32'
                original = path.stat()
                names = ['st_mode', 'st_dev', 'st_ino', 'st_size', 'st_nlink',
                         'st_mtime_ns', 'st_ctime_ns']
                changed = {name: getattr(original, name) for name in names}
                changed[field] += 1
                with mock.patch.object(reader.os, 'fstat', side_effect=[original, SimpleNamespace(**changed)]):
                    with self.assertRaisesRegex(ValueError, 'File changed during complete read'):
                        reader.regular(path)
        with self.fixture() as f:
            path = f.capture / 'fresh.f32'
            original = path.stat()
            changed = SimpleNamespace(**{name: getattr(original, name) for name in names})
            changed.st_size += 1
            with mock.patch.object(reader.os, 'fstat', return_value=changed):
                with self.assertRaisesRegex(ValueError, 'File changed during complete read'):
                    reader.regular(path)

    def test_open_failure_is_not_success(self):
        with self.fixture() as f:
            with mock.patch.object(reader.os, 'open', side_effect=OSError(errno.EIO, 'CPU synthetic I/O')):
                with self.assertRaises(OSError):
                    reader.regular(f.capture / 'fresh.f32')


if __name__ == '__main__':
    unittest.main(verbosity=2)
