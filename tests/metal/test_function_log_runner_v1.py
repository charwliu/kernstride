"""Independent CPU-only runner tests: synthetic evidence is never GPU proof.

Only the run_child integration tests launch processes, restricted to small Python
programs via sys.executable. execute uses non-executable text inputs and a patched
Popen; private LLVM paths are redirected to local text, never loaded or executed.
No expectedFailure or skip: contract violations remain real failures.
"""

import contextlib
import errno
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock


HERE = Path(__file__).resolve().parent
REAL_POPEN = subprocess.Popen


def module_from_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reader = module_from_file('independent_runner_reader', HERE / 'verify_function_log_gpu_v1.py')
with mock.patch.dict(sys.modules, verify_function_log_gpu_v1=reader):
    runner = module_from_file('independent_function_log_runner', HERE / 'run_function_log_gpu_v1.py')

SOURCE_COMMIT = 'a3bf4383e372fcfb36ca65cf8170ca177a2b3971'
NORMAL_STDOUT = (
    b'PASS MoE q8-small32 projections=14 observer_downloads=20 initial_plus_zero=false\n'
    b'PASS MoE q8-small64-ties24 projections=29 observer_downloads=40 initial_plus_zero=false\n'
    b'PASS MoE qwen-q4-q5-q8 projections=14 observer_downloads=20 initial_plus_zero=false\n'
    b'PASS MoE mixed-q6-full-topk projections=14 observer_downloads=20 initial_plus_zero=false\n'
    b'PASS MoE initial-plus-zero-discriminator projections=11 observer_downloads=16 initial_plus_zero=true\n'
    b'PASS MoE input/shape/all-eight-ownership/FE/budget/old capability legacy_checked=false\n'
    b'PASS device expert routing/move/cross-context/indirect/budget controls\n'
)
VALIDATION_ENV = {
    'MTL_DEBUG_LAYER': '1', 'MTL_DEBUG_LAYER_ERROR_MODE': 'assert',
    'MTL_SHADER_VALIDATION': '1', 'MTL_SHADER_VALIDATION_DEFAULT_STATE': 'all',
    'MTL_SHADER_VALIDATION_GLOBAL_MEMORY': '1', 'MTL_SHADER_VALIDATION_FAIL_MODE': 'zerofill',
    'MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING': '1',
    'MTL_SHADER_VALIDATION_REPORT_TO_STDERR': '1',
    'MTL_SHADER_VALIDATION_ABORT_ON_FAULT': '0', 'MTL_SHADER_VALIDATION_DISABLE_PIPELINES': '',
}
MARKERS = 'Metal API Validation Enabled\nMetal GPU Validation Enabled\n'
PROVIDER_PATHS = (
    '/opt/llvm/23.1.5/lib/c++/libc++.dylib',
    '/opt/llvm/23.1.5/lib/c++/libc++abi.dylib',
    '/opt/llvm/23.1.5/lib/unwind/libunwind.dylib',
)
SYMBOLS = ('std::generic_category', '__cxa_throw', '_Unwind_Resume')
COMPONENTS = ('release-normal', 'release-validation', 'experimental-normal',
              'experimental-validation', 'probe')


def put(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')


def get(path):
    return json.loads(Path(path).read_bytes())


def identity(path):
    raw = Path(path).read_bytes()
    return dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


class QwenFixture:
    """Synthetic completed original job; all input identities are tiny CPU text."""

    def __init__(self, root):
        self.directory = Path(root) / 'qwen-CPU-SYNTHETIC'
        self.directory.mkdir()
        (self.directory / 'external-trust').mkdir()
        data = self.directory / 'cpu-selected.txt'
        data.write_bytes(b'CPU synthetic, not a model\n')
        before = dict(selected_files={str(data): identity(data)}, cpu_synthetic=True)
        put(self.directory / 'native-before.json', before)
        put(self.directory / 'external-trust/native-before.json', before)
        put(self.directory / 'selected-after.json', before['selected_files'])
        audit = dict(full_4096=True, actual_consumptions=8218, cpu_synthetic=True,
                     independent_extra={'all_values': [1, 2, 3]})
        put(self.directory / 'reader.stdout', audit)
        final = dict(passed=True, full4096_validated=True, inputs_stable=True,
                     full_model_SHA_prepost=True, device_expert_path=True,
                     actual_consumptions=8218, source_commit=SOURCE_COMMIT, audit=audit)
        for index, label in enumerate(('native', 'reader')):
            result = dict(pid=424240 + index, returncode=0, original_Popen_wait=True,
                          command=['CPU synthetic, never execute', label])
            put(self.directory / (label + '-result.json'), result)
            final[label] = result
        put(self.directory / 'FINAL.json', final)

    def change(self, name, **fields):
        value = get(self.directory / name)
        value.update(fields)
        put(self.directory / name, value)

    def process(self, label, **fields):
        """Synchronize both copies so rejection tests the value/type itself."""
        self.change(label + '-result.json', **fields)
        self.change('FINAL.json', **{label: get(self.directory / (label + '-result.json'))})

    def audit(self, **fields):
        self.change('reader.stdout', **fields)
        self.change('FINAL.json', audit=get(self.directory / 'reader.stdout'))


class CpuCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='function-log-runner-CPU-')
        # macOS temporary paths can be aliases (/var -> /private/var).
        # execute resolves provider paths before constructing its runtime contract.
        self.root = Path(self.temporary.name).resolve()
        self.addCleanup(self.temporary.cleanup)
        # A stray launch in any gate/check/execute test fails before OS execution.
        self.forbidden = self.enterContext(mock.patch.object(
            runner.subprocess, 'Popen', side_effect=AssertionError('Unpatched process launch prohibited')))

    def fresh(self):
        root = self.root / str(len(list(self.root.iterdir())))
        root.mkdir()
        return root


class QwenGateTests(CpuCase):
    def rejected(self, fixture, message):
        output = fixture.directory.parent / 'must-not-start'
        with self.assertRaisesRegex((ValueError, OSError), message):
            # Missing ready is deliberate: the original-job gate must fail first.
            runner.execute(output, fixture.directory.parent / 'absent-ready.json', fixture.directory)
        self.forbidden.assert_not_called()
        self.assertFalse(output.exists())

    def test_valid_final_requires_no_process(self):
        f = QwenFixture(self.fresh())
        self.assertEqual(runner.require_qwen_complete(f.directory), get(f.directory / 'FINAL.json'))
        self.forbidden.assert_not_called()

    def test_missing_final_or_failure_refuses_before_ready(self):
        for kind in ('missing-final', 'failure'):
            with self.subTest(kind=kind):
                f = QwenFixture(self.fresh())
                if kind == 'missing-final':
                    (f.directory / 'FINAL.json').unlink()
                else:
                    put(f.directory / 'FAILURE.json', {'passed': False})
                self.rejected(f, 'FINAL.json|failure remains unresolved')

    def test_every_completion_flag_requires_true_bool(self):
        for field in ('passed', 'full4096_validated', 'inputs_stable',
                      'full_model_SHA_prepost', 'device_expert_path'):
            for value in (False, 1, 'true', None):
                with self.subTest(field=field, value=value):
                    f = QwenFixture(self.fresh())
                    f.change('FINAL.json', **{field: value})
                    self.rejected(f, 'completion missing: ' + field)

    def test_exact_frozen_source_commit_required(self):
        for value in (None, SOURCE_COMMIT[:7], 'b' * 40, True):
            with self.subTest(value=value):
                f = QwenFixture(self.fresh())
                f.change('FINAL.json', source_commit=value)
                self.rejected(f, 'frozen production commit')

    def test_8218_is_integer_in_both_final_and_reader(self):
        for place in ('final', 'audit'):
            for value in (8217, 8219, True, False, 8218.0, '8218', None):
                with self.subTest(place=place, value=value):
                    f = QwenFixture(self.fresh())
                    if place == 'final':
                        f.change('FINAL.json', actual_consumptions=value)
                    else:
                        f.audit(actual_consumptions=value)
                    self.rejected(f, 'consumption scope|reader scope')

    def test_reader_audit_is_complete_exact_document(self):
        for kind in ('missing-file', 'extra', 'missing-field', 'nested-difference', 'full-4096-type'):
            with self.subTest(kind=kind):
                f = QwenFixture(self.fresh())
                path = f.directory / 'reader.stdout'
                if kind == 'missing-file':
                    path.unlink()
                else:
                    doc = get(path)
                    if kind == 'extra':
                        doc['unbound'] = 7
                    elif kind == 'missing-field':
                        del doc['cpu_synthetic']
                    elif kind == 'nested-difference':
                        doc['independent_extra']['all_values'][-1] = 4
                    else:
                        doc['full_4096'] = 1
                    put(path, doc)
                self.rejected(f, 'reader.stdout|complete reader result')

    def test_reader_full4096_cannot_be_forged_in_both_copies(self):
        for value in (False, 1, None, 'true'):
            with self.subTest(value=value):
                f = QwenFixture(self.fresh())
                f.audit(full_4096=value)
                self.rejected(f, 'full4096 reader absent')

    def test_process_wait_exit_and_pid_types_checked_in_both_copies(self):
        for label in ('native', 'reader'):
            for key, values, message in (
                ('original_Popen_wait', (False, 1, None), 'wait missing'),
                ('returncode', (1, -9, False, 0.0, '0', None), 'process failed'),
                ('pid', (0, -1, True, 424240.0, '424240', None), 'PID missing'),
            ):
                for value in values:
                    with self.subTest(label=label, key=key, value=value):
                        f = QwenFixture(self.fresh())
                        f.process(label, **{key: value})
                        self.rejected(f, message)

    def test_process_result_detached_from_final_rejected(self):
        for label in ('native', 'reader'):
            with self.subTest(label=label):
                f = QwenFixture(self.fresh())
                f.change(label + '-result.json', pid=555555)
                self.rejected(f, 'process result differs: ' + label)

    def test_missing_original_process_fields_rejected(self):
        for label in ('native', 'reader'):
            for key in ('returncode', 'original_Popen_wait', 'pid'):
                with self.subTest(label=label, key=key):
                    f = QwenFixture(self.fresh())
                    result = get(f.directory / (label + '-result.json'))
                    del result[key]
                    put(f.directory / (label + '-result.json'), result)
                    f.change('FINAL.json', **{label: result})
                    self.rejected(f, 'process failed|wait missing|PID missing')

    def test_postguards_and_external_trust_required(self):
        for name in ('selected-after.json', 'external-trust/native-before.json'):
            for kind in ('missing', 'changed', 'bool-for-int'):
                with self.subTest(name=name, kind=kind):
                    f = QwenFixture(self.fresh())
                    path = f.directory / name
                    if kind == 'missing':
                        path.unlink()
                    elif kind == 'changed':
                        put(path, {'different': True})
                    else:
                        doc = get(path)
                        files = doc if name == 'selected-after.json' else doc['selected_files']
                        files[next(iter(files))]['bytes'] = True
                        put(path, doc)
                    self.rejected(f, 'selected-after|native-before|postguards differ|trust differs')


class EnvironmentTests(CpuCase):
    def test_strip_inherited_mtl_dyld_and_three_primary_sanitizers(self):
        inherited = {
            'MTL_DEBUG_LAYER': 'bad', 'MTL_FUTURE_OPTION': 'inherited',
            'DYLD_INSERT_LIBRARIES': '/cpu/fake', 'DYLD_LIBRARY_PATH': '/cpu/fake',
            'ASAN_OPTIONS': 'bad', 'LSAN_OPTIONS': 'bad', 'UBSAN_OPTIONS': 'bad',
            'PATH': '/cpu/bin', 'HOME': '/cpu/home', 'TMPDIR': '/cpu/tmp',
            'CLIENT_TOKEN': 'CPU synthetic secret', 'XPC_SERVICE_NAME': 'cpu-client',
            'LANG': 'zh_CN.UTF-8', '__CF_USER_TEXT_ENCODING': 'cpu', 'EMPTY_CLIENT': '',
        }
        expected = {key: value for key, value in inherited.items()
                    if not key.startswith(('MTL_', 'DYLD_')) and not key.endswith('_OPTIONS')}
        with mock.patch.dict(os.environ, inherited, clear=True):
            self.assertEqual(runner.child_environment(False), expected)
            self.assertEqual(runner.child_environment(True), {**expected, **VALIDATION_ENV})
            self.assertEqual(dict(os.environ), inherited)

    def test_other_sanitizer_overrides_are_also_removed(self):
        for key in ('TSAN_OPTIONS', 'MSAN_OPTIONS', 'HWASAN_OPTIONS', 'DFSAN_OPTIONS',
                    'SCUDO_OPTIONS', 'ASAN_SYMBOLIZER_PATH', 'UBSAN_SYMBOLIZER_PATH'):
            with self.subTest(key=key), mock.patch.dict(
                    os.environ, {key: 'inherited-sanitizer', 'CLIENT_VARIABLE': 'keep'}, clear=True):
                for validation in (False, True):
                    with self.subTest(validation=validation):
                        expected = {'CLIENT_VARIABLE': 'keep'}
                        if validation:
                            expected.update(VALIDATION_ENV)
                        self.assertEqual(runner.child_environment(validation), expected)


class NormalOutputTests(CpuCase):
    def fixture(self):
        directory = self.fresh()
        runtime = ['runtime ' + symbol + ' -> /CPU-SYNTHETIC/' + str(i)
                   for i, symbol in enumerate(SYMBOLS)]
        (directory / 'stdout').write_bytes(NORMAL_STDOUT)
        (directory / 'stderr').write_text('\n'.join(runtime) + '\n' + MARKERS)
        return directory, {'actual_exit': 0}, runtime

    def test_exact_complete_output_and_validation_positive(self):
        directory, result, runtime = self.fixture()
        for validation in (False, True):
            self.assertIsNone(runner.check_normal(directory, result, runtime, validation))

    def test_complete_stdout_rejects_missing_reordered_extra_and_near_matches(self):
        lines = NORMAL_STDOUT.splitlines(keepends=True)
        variants = [b'', NORMAL_STDOUT[:-1], b'prefix\n' + NORMAL_STDOUT,
                    NORMAL_STDOUT + b'extra\n', NORMAL_STDOUT.replace(b'projections=29', b'projections=28'),
                    NORMAL_STDOUT.replace(b'initial_plus_zero=true', b'initial_plus_zero=false'),
                    NORMAL_STDOUT.replace(b'legacy_checked=false', b'legacy_checked=true'),
                    NORMAL_STDOUT.replace(b'\n', b'\r\n'), b''.join(reversed(lines))]
        variants.extend(b''.join(lines[:i] + lines[i + 1:]) for i in range(len(lines)))
        for index, raw in enumerate(variants):
            with self.subTest(variant=index):
                directory, result, runtime = self.fixture()
                (directory / 'stdout').write_bytes(raw)
                with self.assertRaisesRegex(ValueError, 'Complete normal MoE stdout differs'):
                    runner.check_normal(directory, result, runtime, True)

    def test_provider_missing_extra_reordered_wrong_path_or_symbol_rejected(self):
        for kind in ('missing', 'extra', 'reordered', 'path', 'symbol', 'duplicate'):
            with self.subTest(kind=kind):
                directory, result, runtime = self.fixture()
                actual = runtime.copy()
                if kind == 'missing':
                    actual.pop()
                elif kind == 'extra':
                    actual.append('runtime extra -> /CPU-SYNTHETIC/extra')
                elif kind == 'reordered':
                    actual.reverse()
                elif kind == 'path':
                    actual[1] += '-changed'
                elif kind == 'symbol':
                    actual[1] = actual[1].replace('__cxa_throw', '__wrong')
                else:
                    actual[2] = actual[1]
                (directory / 'stderr').write_text('\n'.join(actual) + '\n' + MARKERS)
                with self.assertRaisesRegex(ValueError, 'private LLVM providers differ'):
                    runner.check_normal(directory, result, runtime, True)

    def test_matching_empty_or_invalid_provider_contract_still_rejected(self):
        for kind in ('empty', 'two', 'duplicate', 'arbitrary-symbols'):
            with self.subTest(kind=kind):
                directory, result, runtime = self.fixture()
                runtime = {'empty': [], 'two': runtime[:2], 'duplicate': [runtime[0]] * 3,
                           'arbitrary-symbols': ['runtime arbitrary -> /CPU/' + str(i) for i in range(3)]}[kind]
                (directory / 'stderr').write_text('\n'.join(runtime) + '\n' + MARKERS)
                with self.assertRaises(ValueError):
                    runner.check_normal(directory, result, runtime, True)

    def test_exit_zero_must_be_int_and_sanitizer_diagnostics_rejected(self):
        for code in (1, -9, False, 0.0, '0'):
            with self.subTest(code=code):
                directory, result, runtime = self.fixture()
                result['actual_exit'] = code
                with self.assertRaisesRegex(ValueError, 'Normal MoE component failed'):
                    runner.check_normal(directory, result, runtime, False)
        for diagnostic in ('ERROR: AddressSanitizer: CPU synthetic', 'cpu.cpp:1: runtime error: CPU UB'):
            with self.subTest(diagnostic=diagnostic):
                directory, result, runtime = self.fixture()
                with (directory / 'stderr').open('a') as stream:
                    stream.write(diagnostic + '\n')
                with self.assertRaisesRegex(ValueError, 'sanitizer diagnostic'):
                    runner.check_normal(directory, result, runtime, False)

    def test_both_validation_markers_are_required(self):
        for marker in MARKERS.splitlines():
            with self.subTest(marker=marker):
                directory, result, runtime = self.fixture()
                path = directory / 'stderr'
                path.write_text(path.read_text().replace(marker, 'absent'))
                with self.assertRaisesRegex(ValueError, 'validation absent'):
                    runner.check_normal(directory, result, runtime, True)


class ChildTests(CpuCase):
    def test_real_cpu_python_pid_streams_original_wait_and_failure_exit(self):
        with tempfile.TemporaryDirectory(prefix='runner-real-CPU-') as temporary:
            for exit_code in (0, 23):
                with self.subTest(exit_code=exit_code):
                    directory = Path(temporary) / ('exit-' + str(exit_code))
                    command = [sys.executable, '-I', '-S', '-B', '-c',
                               'import os,sys; '
                               'os.write(1,("CPU-PID="+str(os.getpid())+"\\n").encode()+b"out\\x00tail\\n"); '
                               'os.write(2,b"CPU-stderr\\x00tail\\n"); sys.exit(' + str(exit_code) + ')']
                    processes = []

                    def launch(args, **kwargs):
                        self.assertEqual(args, command)
                        process = REAL_POPEN(args, **kwargs)
                        processes.append(process)
                        process.wait = mock.Mock(wraps=process.wait)
                        return process

                    with mock.patch.object(runner.subprocess, 'Popen', side_effect=launch) as opened:
                        result = runner.run_child(directory, command, {'CPU_CLIENT': 'preserved'})
                    opened.assert_called_once()
                    process, = processes
                    process.wait.assert_called_once_with()
                    self.assertIs(type(result['pid']), int)
                    self.assertGreater(result['pid'], 0)
                    self.assertNotEqual(result['pid'], os.getpid())
                    self.assertEqual(result, dict(pid=process.pid, command=command,
                                                 actual_exit=exit_code, original_Popen_wait=True))
                    self.assertEqual(get(directory / 'result.json'), result)
                    self.assertEqual(get(directory / 'started.json'), {'pid': process.pid, 'command': command})
                    self.assertEqual(get(directory / 'command.json'), command)
                    self.assertEqual(get(directory / 'diagnostic-environment.json'), {})
                    self.assertEqual((directory / 'stdout').read_bytes(),
                                     ('CPU-PID=' + str(process.pid) + '\n').encode() + b'out\x00tail\n')
                    self.assertEqual((directory / 'stderr').read_bytes(), b'CPU-stderr\x00tail\n')
                    self.assertTrue(opened.call_args.kwargs['stdout'].closed)
                    self.assertTrue(opened.call_args.kwargs['stderr'].closed)
                    if os.environ.get('FUNCTION_LOG_RUNNER_CPU_EVIDENCE'):
                        evidence = Path(os.environ['FUNCTION_LOG_RUNNER_CPU_EVIDENCE'])
                        shutil.copytree(directory, evidence / directory.name)
                    print('CPU_REAL_WAIT', json.dumps(result), flush=True)

    def test_wait_baseexceptions_drain_original_object_without_respawn(self):
        for interrupted in (KeyboardInterrupt('CPU interrupt'), SystemExit('CPU parent exit')):
            with self.subTest(exception=type(interrupted).__name__):
                process = SimpleNamespace(pid=543210, wait=mock.Mock(side_effect=[interrupted, 23]))
                directory = self.fresh() / 'child'
                with mock.patch.object(runner.subprocess, 'Popen', return_value=process) as opened:
                    with self.assertRaises(type(interrupted)) as raised:
                        runner.run_child(directory, ['CPU fake, not executable'], {})
                self.assertIs(raised.exception, interrupted)
                opened.assert_called_once()
                self.assertEqual(process.wait.call_args_list, [mock.call(), mock.call()])
                self.assertEqual(get(directory / 'result.json')['actual_exit'], 23)
                self.assertIs(get(directory / 'result.json')['parent_interrupted'], True)
                self.assertIs(get(directory / 'result.json')['original_Popen_wait'], True)

    def test_repeated_wait_interruptions_drain_same_object_and_preserve_first_exception(self):
        for first in (KeyboardInterrupt('CPU first interrupt'), InterruptedError('CPU first EINTR')):
            with self.subTest(first=type(first).__name__):
                process = SimpleNamespace(pid=543212, wait=mock.Mock(side_effect=[
                    first, KeyboardInterrupt('CPU repeated interrupt'), InterruptedError('CPU repeated EINTR'), 19]))
                directory = self.fresh() / 'child'
                with mock.patch.object(runner.subprocess, 'Popen', return_value=process) as opened:
                    with self.assertRaises(type(first)) as raised:
                        runner.run_child(directory, ['CPU fake, not executable'], {})
                opened.assert_called_once()
                self.assertEqual(process.wait.call_args_list, [mock.call()] * 4)
                self.assertIs(raised.exception, first)
                result = get(directory / 'result.json')
                self.assertEqual(result['actual_exit'], 19)
                self.assertEqual(result['pid'], process.pid)
                self.assertIs(result['parent_interrupted'], True)
                self.assertIs(result['original_Popen_wait'], True)

    def test_started_enospc_and_start_broken_pipe_still_wait_once_no_respawn(self):
        for kind in ('started-enospc', 'start-broken-pipe'):
            with self.subTest(kind=kind):
                directory = self.fresh() / 'child'
                process = SimpleNamespace(pid=543211, wait=mock.Mock(return_value=17))
                original_save = runner.save
                error = (OSError(errno.ENOSPC, 'CPU simulated started.json full') if kind == 'started-enospc'
                         else BrokenPipeError('CPU simulated START pipe'))

                def save(path, value):
                    if kind == 'started-enospc' and Path(path).name == 'started.json':
                        raise error
                    original_save(path, value)

                def announce(*args, **kwargs):
                    if kind == 'start-broken-pipe' and args[0] == 'START':
                        raise error

                with mock.patch.object(runner.subprocess, 'Popen', return_value=process) as opened, \
                        mock.patch.object(runner, 'save', side_effect=save), \
                        mock.patch.object(runner, 'print', side_effect=announce, create=True):
                    with self.assertRaises(type(error)) as raised:
                        runner.run_child(directory, ['CPU fake, not executable'], {})
                self.assertIs(raised.exception, error)
                opened.assert_called_once()
                process.wait.assert_called_once_with()
                result = get(directory / 'result.json')
                self.assertEqual(result['pid'], process.pid)
                self.assertEqual(result['actual_exit'], 17)
                self.assertIs(result['parent_interrupted'], True)
                self.assertTrue(opened.call_args.kwargs['stdout'].closed)

    def test_before_spawn_save_failure_never_launches(self):
        directory = self.fresh() / 'child'
        with mock.patch.object(runner, 'save', side_effect=OSError(errno.ENOSPC, 'CPU pre-spawn full')):
            with self.assertRaises(OSError):
                runner.run_child(directory, ['CPU fake'], {})
        self.forbidden.assert_not_called()

    def test_existing_child_evidence_is_not_overwritten_or_retried(self):
        directory = self.fresh()
        (directory / 'result.json').write_bytes(b'previous failure\n')
        with self.assertRaises(FileExistsError):
            runner.run_child(directory, ['CPU fake'], {})
        self.assertEqual((directory / 'result.json').read_bytes(), b'previous failure\n')
        self.forbidden.assert_not_called()


class ExecuteFixture:
    def __init__(self, root):
        self.root = root
        self.qwen = QwenFixture(root)
        self.output = root / 'output'
        self.ready = root / 'ready.json'
        self.frozen = root / 'ready'
        files = []
        for profile in ('release', 'experimental'):
            directory = self.frozen / profile
            directory.mkdir(parents=True)
            for name in ('engine-metal-qwen-moe-tests', 'matvec.metallib'):
                path = directory / name
                path.write_bytes(('CPU non-executable text: ' + str(path)).encode())
                files.append(path)
        for name in ('engine-metal-validation-log-probe', 'metal-command-trap.metallib'):
            path = self.frozen / 'release' / name
            path.write_bytes(('CPU non-executable text: ' + name).encode())
            files.append(path)
        source = self.frozen / 'source'
        source.mkdir()
        (source / 'CPU-frozen-source.txt').write_bytes(b'CPU source\n')
        put(self.ready, dict(passed=True, retained_programs={str(p): identity(p) for p in files},
                             source={'CPU-frozen-source.txt': identity(source / 'CPU-frozen-source.txt')}))
        self.providers = [root / ('CPU-provider-' + str(i)) for i in range(3)]
        for i, path in enumerate(self.providers):
            path.write_bytes(('CPU fake provider ' + str(i)).encode())
        self.runtime = ['runtime ' + symbol + ' -> ' + str(path)
                        for symbol, path in zip(SYMBOLS, self.providers)]
        self.launched = []
        self.waits = []
        self.environments = []
        self.on_wait = None
        self.audit = {'passed': True, 'CPU_SYNTHETIC_ORCHESTRATION_ONLY': True}

    def path(self, path):
        return dict(zip(PROVIDER_PATHS, self.providers)).get(str(path), Path(path))

    def popen(self, command, *, env, stdout, stderr):
        """No OS launch: streams are real local files; each original mock waits once."""
        label = Path(stdout.name).parent.name
        index = len(self.launched)
        if label != COMPONENTS[index]:
            raise AssertionError('Unexpected launch order or retry: ' + label)
        expected_profile = 'experimental' if label.startswith('experimental') else 'release'
        expected_name = 'engine-metal-validation-log-probe' if label == 'probe' else 'engine-metal-qwen-moe-tests'
        if command[0] != str(self.frozen / expected_profile / expected_name):
            raise AssertionError('Unexpected command: ' + repr(command))
        if any(Path(arg).exists() and os.access(arg, os.X_OK) for arg in command[:2]):
            raise AssertionError('Synthetic input must not be executable')
        self.launched.append(label)
        self.environments.append(env.copy())
        stdout.write(NORMAL_STDOUT if label != 'probe' else b'CPU synthetic probe stdout\n')
        stdout.flush()
        stderr.write(('\n'.join(self.runtime) + '\n' + MARKERS).encode())
        stderr.flush()

        def wait():
            self.waits.append(label)
            if self.on_wait:
                return self.on_wait(label)
            return 0

        return SimpleNamespace(pid=600000 + index, wait=mock.Mock(side_effect=wait))

    @contextlib.contextmanager
    def patches(self, test):
        with mock.patch.object(runner, 'Path', side_effect=self.path), \
                mock.patch.object(runner.subprocess, 'Popen', side_effect=self.popen) as opened, \
                mock.patch.object(runner, 'verify_execution', return_value=self.audit) as verify, \
                mock.patch.dict(os.environ, {'CPU_CLIENT': 'keep', 'MTL_PARENT': 'remove',
                                            'DYLD_PARENT': 'remove', 'ASAN_OPTIONS': 'remove'}, clear=True):
            try:
                yield opened, verify
            finally:
                # execute makes trust read-only; restore only our synthetic fixture for cleanup.
                trust = self.output / 'external-trust'
                if trust.exists():
                    trust.chmod(0o755)
                    for path in trust.iterdir():
                        path.chmod(0o644)

    def execute(self):
        return runner.execute(self.output, self.ready, self.qwen.directory)


class ExecuteTests(CpuCase):
    def fixture(self):
        return ExecuteFixture(self.fresh())

    def test_success_order_binding_environment_postguards_and_conservative_final(self):
        f = self.fixture()
        with f.patches(self) as (opened, verify):
            f.execute()
            self.assertEqual(opened.call_count, 5)
            self.assertEqual(f.launched, list(COMPONENTS))
            self.assertEqual(f.waits, list(COMPONENTS))
            verify.assert_called_once_with(f.output / 'probe/capture', f.output / 'probe/stdout',
                                           f.output / 'probe/stderr', f.output / 'probe/result.json',
                                           f.output / 'before.json', f.output / 'external-trust/before.json')
            before = get(f.output / 'before.json')
            self.assertEqual(before, get(f.output / 'external-trust/before.json'))
            self.assertEqual(before['selected_files'], get(f.output / 'selected-after.json'))
            self.assertEqual(before['selected_files'][str(f.qwen.directory / 'reader.stdout')],
                             identity(f.qwen.directory / 'reader.stdout'))
            self.assertEqual(before['expected_runtime_lines'], f.runtime)
            for label, environment in zip(COMPONENTS, f.environments):
                expected = {'CPU_CLIENT': 'keep'}
                if label.endswith('validation') or label == 'probe':
                    expected.update(VALIDATION_ENV)
                self.assertEqual(environment, expected)
                result = get(f.output / label / 'result.json')
                self.assertIs(result['original_Popen_wait'], True)
            final = get(f.output / 'FINAL.json')
            self.assertEqual(final, dict(passed=True, normal_components=4, controlled_fault_probes=1,
                                        original_Popen_wait=True, inputs_stable=True, capture_audit=f.audit,
                                        native_status5_verified=False, full_model_reset_verified=False,
                                        independent_normal_component_oracle=False))
            self.assertEqual((f.output / 'external-trust').stat().st_mode & 0o777, 0o555)
            self.assertEqual((f.output / 'external-trust/before.json').stat().st_mode & 0o777, 0o444)
            self.assertFalse((f.output / 'FAILURE.json').exists())

    def test_ready_failures_and_changed_inputs_refuse_before_launch(self):
        for kind in ('passed-int', 'program-changed', 'source-changed', 'probe-unbound', 'normal-unbound'):
            with self.subTest(kind=kind):
                f = self.fixture()
                ready = get(f.ready)
                if kind == 'passed-int':
                    ready['passed'] = 1
                elif kind == 'program-changed':
                    next(iter(f.frozen.glob('release/*'))).write_bytes(b'changed')
                elif kind == 'source-changed':
                    (f.frozen / 'source/CPU-frozen-source.txt').write_bytes(b'changed')
                else:
                    name = ('release/engine-metal-validation-log-probe' if kind == 'probe-unbound'
                            else 'experimental/engine-metal-qwen-moe-tests')
                    del ready['retained_programs'][str(f.frozen / name)]
                put(f.ready, ready)
                with f.patches(self) as (opened, verify):
                    with self.assertRaisesRegex(ValueError, 'Frozen|not (in )?frozen'):
                        f.execute()
                    opened.assert_not_called()
                    verify.assert_not_called()
                    self.assertFalse(f.output.exists())

    def test_first_nonzero_at_each_stage_stops_without_retry_and_runs_postguards(self):
        for index, stage in enumerate(COMPONENTS):
            with self.subTest(stage=stage):
                f = self.fixture()
                f.on_wait = lambda label: 23 if label == stage else 0
                with f.patches(self) as (opened, verify):
                    with self.assertRaisesRegex(ValueError, 'Normal MoE component failed|preserve first failure'):
                        f.execute()
                    self.assertEqual(f.launched, list(COMPONENTS[:index + 1]))
                    self.assertEqual(f.waits, f.launched)
                    self.assertEqual(opened.call_count, index + 1)
                    verify.assert_not_called()
                    failure = get(f.output / 'FAILURE.json')
                    self.assertIs(failure['passed'], False)
                    self.assertIs(failure['automatic_retry'], False)
                    self.assertEqual(get(f.output / stage / 'result.json')['actual_exit'], 23)
                    self.assertEqual(get(f.output / 'selected-after.json'),
                                     get(f.output / 'before.json')['selected_files'])
                    self.assertFalse((f.output / 'FINAL.json').exists())

    def test_zero_exit_bad_normal_stdout_stops_before_next_process(self):
        f = self.fixture()

        def corrupt(label):
            (f.output / label / 'stdout').write_bytes(NORMAL_STDOUT + b'CPU extra\n')
            return 0

        f.on_wait = corrupt
        with f.patches(self) as (opened, verify):
            with self.assertRaisesRegex(ValueError, 'Complete normal MoE stdout differs'):
                f.execute()
            opened.assert_called_once()
            verify.assert_not_called()
            self.assertTrue((f.output / 'selected-after.json').exists())
            self.assertIn('stdout differs', get(f.output / 'FAILURE.json')['error'])

    def test_probe_audit_failure_keeps_first_failure_and_postguards(self):
        f = self.fixture()
        with f.patches(self) as (opened, verify):
            verify.side_effect = ValueError('CPU synthetic audit refusal')
            with self.assertRaisesRegex(ValueError, 'CPU synthetic audit refusal'):
                f.execute()
            self.assertEqual(opened.call_count, 5)
            verify.assert_called_once()
            self.assertTrue((f.output / 'selected-after.json').exists())
            self.assertEqual(get(f.output / 'FAILURE.json')['error'], 'CPU synthetic audit refusal')
            self.assertFalse((f.output / 'FINAL.json').exists())
            self.assertFalse((f.output / 'capture-audit.json').exists())

    def test_postguard_input_before_and_trust_changes_record_separate_failure(self):
        for kind in ('source', 'reader-stdout', 'own-before', 'external-trust'):
            with self.subTest(kind=kind):
                f = self.fixture()

                def tamper(label):
                    if label == 'probe':
                        if kind == 'source':
                            (f.frozen / 'source/CPU-frozen-source.txt').write_bytes(b'CPU changed source')
                        elif kind == 'reader-stdout':
                            f.qwen.audit(cpu_synthetic='changed during run')
                        else:
                            path = f.output / ('before.json' if kind == 'own-before'
                                               else 'external-trust/before.json')
                            path.chmod(0o644)
                            doc = get(path)
                            doc['CPU_changed'] = True
                            put(path, doc)
                    return 0

                f.on_wait = tamper
                with f.patches(self) as (opened, verify):
                    with self.assertRaisesRegex(ValueError, 'Bound inputs changed|Own before changed|External trust changed'):
                        f.execute()
                    self.assertEqual(opened.call_count, 5)
                    self.assertTrue((f.output / 'selected-after.json').exists())
                    self.assertIs(get(f.output / 'POSTGUARD-FAILURE.json')['passed'], False)
                    self.assertFalse((f.output / 'FINAL.json').exists())

    def test_first_failure_survives_simultaneous_postguard_failure(self):
        f = self.fixture()

        def fail_and_tamper(label):
            (f.frozen / 'source/CPU-frozen-source.txt').write_bytes(b'CPU tampered')
            return 23

        f.on_wait = fail_and_tamper
        with f.patches(self) as (opened, verify):
            with self.assertRaisesRegex(ValueError, 'Bound inputs changed'):
                f.execute()
            opened.assert_called_once()
            verify.assert_not_called()
            self.assertIn('Normal MoE component failed', get(f.output / 'FAILURE.json')['error'])
            self.assertIn('Bound inputs changed', get(f.output / 'POSTGUARD-FAILURE.json')['error'])
            self.assertFalse((f.output / 'FINAL.json').exists())

    def test_original_baseexception_runs_postguards_and_no_further_launch(self):
        f = self.fixture()
        first = True

        def interrupt_once(label):
            nonlocal first
            if first:
                first = False
                raise KeyboardInterrupt('CPU synthetic parent interruption')
            return 0

        f.on_wait = interrupt_once
        with f.patches(self) as (opened, verify):
            with self.assertRaisesRegex(KeyboardInterrupt, 'CPU synthetic parent interruption'):
                f.execute()
            opened.assert_called_once()
            self.assertEqual(f.waits, ['release-normal', 'release-normal'])
            self.assertTrue((f.output / 'selected-after.json').exists())
            self.assertIs(get(f.output / 'release-normal/result.json')['parent_interrupted'], True)
            self.assertIn('parent interruption', get(f.output / 'FAILURE.json')['error'])
            self.assertFalse((f.output / 'FINAL.json').exists())

    def test_existing_output_preserves_old_failure_without_launch(self):
        f = self.fixture()
        f.output.mkdir()
        previous = b'{"CPU previous failure":"keep every byte"}\n'
        (f.output / 'FAILURE.json').write_bytes(previous)
        with f.patches(self) as (opened, verify):
            with self.assertRaises(FileExistsError):
                f.execute()
            opened.assert_not_called()
            verify.assert_not_called()
            self.assertEqual((f.output / 'FAILURE.json').read_bytes(), previous)


if __name__ == '__main__':
    unittest.main(verbosity=2)
