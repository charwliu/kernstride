"""SDK/TLS读者的合成协议反例；不会创建设备、加载SDK或执行native。"""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location('tls_reader', Path(__file__).with_name('verify_metal_sdk_tls.py'))
R = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(R)
PID = 4321
RUNTIME = '/synthetic/build/runtime/libclang_rt.asan_osx_dynamic.dylib'


def stdout(submissions=1):
    """仅合成日志，既非SDK结果，也非实测字节。"""
    doc = dict(schema='metal-sdk-tls-probe-v1', pid=PID, submissions=submissions,
               commits=submissions, waits=submissions, verified_bytes=submissions*64,
               registry_id=99 if submissions else 0, owned_references_released_before_after=True,
               model=False, shader=False, engine_core_linked=False, engine_metal_linked=False)
    rows = [f'sdk-tls-bytes\t{i}\t{(bytes([i+1])*64).hex()}' for i in range(submissions)]
    footers = ["Suite 'global': all tests passed (0 asserts in 0 tests)"]
    if submissions:
        footers.append(f"Suite 'SDK only blit lifetime': all tests passed ({5+6*submissions} asserts in 1 tests)")
        rows.append(json.dumps(doc))
        rows.extend(footers)
    else:
        rows.append(json.dumps(doc)); rows.extend(footers)
    return ('\n'.join(rows)+'\n').encode()


def stderr(submissions=1, sanitized=False):
    """合成固定六provider；没有GPU Validation启动行是合法blit情形。"""
    rows = []
    for phase in ('before', 'after'):
        rows.append(f'sdk-tls-runtime\t{phase}\t{PID}\t230105')
        for index, name in enumerate(R.SYMBOLS):
            kind = 'direct' if index == 0 else 'RTLD_DEFAULT'
            provider = R.PROVIDERS[0] if index == 0 else R.PROVIDERS[2] if index == 3 else R.PROVIDERS[1]
            address = f'0x{index+16:x}'
            if index >= 4:
                provider, address = (RUNTIME, address) if sanitized else ('null', 'null')
            rows.append(f'sdk-tls-symbol\t{name}\t{kind}\t{address}\t{provider}')
        if phase == 'before':
            rows.extend(f'sdk-tls-command\t{i}\t4\t0' for i in range(submissions))
    return ('\n'.join(rows)+'\n').encode()


LEAK = b'''\n==4321==ERROR: LeakSanitizer: detected memory leaks
Direct leak of 1128 byte(s) in 1 object(s) allocated from:
    #0 synthetic_stack_only
Direct leak of 1 byte(s) in 1 object(s) allocated from:
    #0 synthetic_stack_only
Suppressions used:
  count      bytes template
      9        360 *_fetchInitializingClassList*
-----------------------------------------------------
SUMMARY: AddressSanitizer: 1129 byte(s) leaked in 2 allocation(s).
'''


class ReaderTests(unittest.TestCase):
    def read(self, out=None, err=None, n=1, sanitized=False, actual_exit=0):
        return R.review_case(stdout(n) if out is None else out, stderr(n, sanitized) if err is None else err,
                             pid=PID, submissions=n, sanitized=sanitized, actual_exit=actual_exit,
                             environment=copy.deepcopy(R.SAN_ENV if sanitized else R.RELEASE_ENV),
                             runtime=RUNTIME if sanitized else None)

    def test_release_zero_no_device(self):
        result = self.read(n=0)
        self.assertEqual(result['actual_readback_bytes'], 0)
        self.assertEqual(result['runtime']['commands'], [])
        self.assertFalse(result['whole_model_sanitizer_passed'])

    def test_release_single_complete_payload(self):
        self.assertEqual(self.read()['full_payloads_hex'], ['01'*64])

    def test_sixteen_independent_payloads(self):
        result = self.read(n=16)
        self.assertEqual(result['actual_readback_bytes'], 1024)
        self.assertEqual(result['full_payloads_hex'][-1], '10'*64)

    def test_SAN_success_still_not_model_SAN(self):
        result = self.read(sanitized=True)
        self.assertTrue(result['probe_sanitizer_passed'])
        self.assertFalse(result['whole_model_sanitizer_passed'])

    def test_LSan_exit86_evidence_consistent_not_SAN(self):
        result = self.read(err=stderr(sanitized=True)+LEAK, sanitized=True, actual_exit=86)
        self.assertTrue(result['evidence_consistent'])
        self.assertFalse(result['probe_sanitizer_passed'])
        self.assertTrue(result['diagnostics']['LSan_only'])
        self.assertEqual(result['diagnostics']['summaries'], [dict(bytes=1129, allocations=2)])
        self.assertEqual(result['diagnostics']['producer_style_broad_markers'], ['ASan', 'LSan'])
        self.assertEqual(result['diagnostics']['observed_suppression_rows'], [
            dict(count=9, bytes=360, template='*_fetchInitializingClassList*')])

    def test_leak_exit_zero_still_fails_SAN(self):
        self.assertFalse(self.read(err=stderr(sanitized=True)+LEAK, sanitized=True)['probe_sanitizer_passed'])

    def test_ASan_nonleak_separated(self):
        result = self.read(err=stderr(sanitized=True)+b'ERROR: AddressSanitizer: heap-use-after-free\n',
                           sanitized=True, actual_exit=-6)
        self.assertFalse(result['diagnostics']['LSan_only'])
        self.assertIn('ASan_nonleak', result['diagnostics']['issues'])

    def test_UBSan_separated(self):
        result = self.read(err=stderr(sanitized=True)+b'NSObject.hpp:1:2: runtime error: null pointer\n',
                           sanitized=True, actual_exit=86)
        self.assertEqual(result['diagnostics']['issues'], ['UBSan'])

    def test_unknown_SAN_marker_cannot_pass(self):
        result = self.read(err=stderr(sanitized=True)+b'LeakSanitizer: unrecognized diagnostic\n', sanitized=True)
        self.assertFalse(result['probe_sanitizer_passed'])
        self.assertEqual(result['diagnostics']['issues'], ['unclassified_sanitizer_marker'])

    def test_last_actual_byte_mutation(self):
        with self.assertRaises(ValueError): self.read(out=stdout().replace(b'01'*64, b'01'*63+b'00'))

    def test_last_submission_mutation(self):
        with self.assertRaises(ValueError): self.read(out=stdout(16).replace(b'10'*64, b'10'*63+b'11'), n=16)

    def test_missing_actual_payload_not_replaced_by_counts(self):
        with self.assertRaises(ValueError): self.read(out=b'\n'.join(stdout().split(b'\n')[1:]))

    def test_wrong_hex_length(self):
        with self.assertRaises(ValueError): self.read(out=stdout().replace(b'01'*64, b'01'*63))

    def test_duplicate_payload_index(self):
        with self.assertRaises(ValueError): self.read(out=stdout(16).replace(b'bytes\t15\t', b'bytes\t14\t'), n=16)

    def test_extra_payload(self):
        with self.assertRaises(ValueError): self.read(out=stdout()+b'sdk-tls-bytes\t1\t'+b'02'*64+b'\n')

    def test_bool_count(self):
        with self.assertRaises(ValueError): self.read(out=stdout().replace(b'"commits": 1', b'"commits": true'))

    def test_duplicate_JSON_key(self):
        with self.assertRaises(ValueError): self.read(out=stdout().replace(b'"pid": 4321', b'"pid": 4321, "pid": 4321'))

    def test_nonintegral_or_NaN_JSON(self):
        for value in (b'1.0', b'NaN', b'Infinity', b'-0'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.read(out=stdout().replace(b'"commits": 1', b'"commits": '+value))

    def test_old_schema(self):
        with self.assertRaises(ValueError): self.read(out=stdout().replace(b'metal-sdk-tls-probe-v1', b'engine-runtime-diagnostics-v1'))

    def test_false_release_scope_or_engine_flag(self):
        for field in (b'owned_references_released_before_after', b'engine_core_linked', b'engine_metal_linked', b'model', b'shader'):
            before = b'"'+field+b'": '+(b'true' if field.startswith(b'owned_') else b'false')
            after = b'"'+field+b'": '+(b'false' if field.startswith(b'owned_') else b'true')
            with self.subTest(field=field), self.assertRaises(ValueError): self.read(out=stdout().replace(before, after))

    def test_fabricated_zero_device(self):
        with self.assertRaises(ValueError): self.read(out=stdout(0).replace(b'"registry_id": 0', b'"registry_id": 9'), n=0)

    def test_zero_mode_command_rejected(self):
        with self.assertRaises(ValueError): self.read(err=stderr(1), n=0)

    def test_unknown_or_failed_UT_footer(self):
        for extra in (b'arbitrary trailing text\n', b'Suite global: FAILED\n'):
            with self.subTest(extra=extra), self.assertRaises(ValueError): self.read(out=stdout()+extra)

    def test_wrong_UT_assert_count(self):
        with self.assertRaises(ValueError): self.read(out=stdout().replace(b'11 asserts', b'10 asserts'))

    def test_unknown_original_exit(self):
        for value in (None, True, '0'):
            with self.subTest(value=value), self.assertRaises(ValueError): self.read(actual_exit=value)

    def test_wrong_PID_or_libcpp(self):
        for before, after in ((b'4321', b'4322'), (b'230105', b'230000')):
            with self.subTest(after=after), self.assertRaises(ValueError): self.read(err=stderr().replace(before, after))

    def test_wrong_status_or_error_code(self):
        for row in (b'0\t5\t2', b'0\t4\t2'):
            with self.subTest(row=row), self.assertRaises(ValueError): self.read(err=stderr().replace(b'0\t4\t0', row))

    def test_missing_duplicate_or_outside_command(self):
        line = b'sdk-tls-command\t0\t4\t0\n'
        for raw in (stderr().replace(line, b''), stderr().replace(line, line*2),
                    stderr().replace(line, b'')+line):
            with self.subTest(raw=raw), self.assertRaises(ValueError): self.read(err=raw)

    def test_wrong_or_system_provider(self):
        with self.assertRaises(ValueError): self.read(err=stderr().replace(R.PROVIDERS[0].encode(), b'/usr/lib/libc++.1.dylib'))

    def test_SAN_optional_symbol_null(self):
        with self.assertRaises(ValueError): self.read(err=stderr(sanitized=True).replace(RUNTIME.encode(), b'null'), sanitized=True)

    def test_Release_optional_symbol_nonnull(self):
        with self.assertRaises(ValueError): self.read(err=stderr().replace(b'null\tnull', b'0x123\t'+RUNTIME.encode()))

    def test_changed_after_address(self):
        with self.assertRaises(ValueError): self.read(err=stderr().replace(b'0x10', b'0x999', 1))

    def test_reordered_missing_or_duplicate_phase(self):
        for before, after in ((b'\tafter\t', b'\tbefore\t'), (b'\tbefore\t', b'\tafter\t')):
            with self.subTest(after=after), self.assertRaises(ValueError): self.read(err=stderr().replace(before, after))
        with self.assertRaises(ValueError): self.read(err=stderr()+stderr())

    def test_orphan_symbol_or_unknown_TSV(self):
        for line in (b'sdk-tls-unknown\tx\n', b'sdk-tls-symbol\t__asan_init\tRTLD_DEFAULT\tnull\tnull\n'):
            with self.subTest(line=line), self.assertRaises(ValueError): self.read(err=stderr()+line)

    def test_no_validation_message_required(self):
        result = self.read()
        self.assertFalse(result['runtime']['GPU_validation_message_required'])
        self.assertFalse(result['runtime']['GPU_validation_observed'])

    def test_wrong_validation_PID(self):
        raw = stderr().replace(b'sdk-tls-command', b'probe[999:1] Metal API Validation Enabled\nsdk-tls-command')
        with self.assertRaises(ValueError): self.read(err=raw)

    def test_leak_summary_totals(self):
        with self.assertRaises(ValueError): R.diagnostics(LEAK.replace(b'1129 byte(s) leaked', b'1130 byte(s) leaked'))

    def test_custom_suppression_or_disable(self):
        env = copy.deepcopy(R.SAN_ENV); env['LSAN_OPTIONS'] += ':detect_leaks=0'
        with self.assertRaises(ValueError):
            R.review_case(stdout(), stderr(sanitized=True), pid=PID, submissions=1, sanitized=True,
                          actual_exit=0, environment=env, runtime=RUNTIME)

    def test_single_object_link(self):
        R.link_command('clang++ probe.cpp.o -o probe -framework Foundation -framework Metal',
                       object_file='probe.cpp.o', sanitized=False)

    def test_engine_or_extra_object_or_opaque_link(self):
        for extra in ('libengine_core.a', '-lengine_metal', 'extra.cpp.o', '@hidden.rsp', 'shader.metallib'):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                R.link_command('clang++ probe.cpp.o '+extra, object_file='probe.cpp.o', sanitized=False)

    def test_actual_SAN_runtime_link(self):
        args = 'clang++ probe.cpp.o -fsanitize=address,undefined -fno-sanitize-link-runtime '+RUNTIME
        R.link_command(args, object_file='probe.cpp.o', sanitized=True, runtime=RUNTIME)
        with self.assertRaises(ValueError):
            R.link_command(args.replace(RUNTIME, '/usr/lib/wrong.dylib'), object_file='probe.cpp.o',
                           sanitized=True, runtime=RUNTIME)

    def test_real_pins_not_sanitizer_success(self):
        self.assertEqual(R.FINAL_PINS['exits'], [0,0,0,0,86,86])
        self.assertEqual(R.FINAL_PINS['tool']['actual_exit'], 1)
        self.assertIn('not independently recovered', R.FINAL_PINS['tool']['source'])

    def test_exact_colored_UT_only(self):
        raw = stdout().replace(b"Suite '",b"\x1b[32mSuite '").replace(b'passed (',b'passed\x1b[0m (')
        self.read(out=raw)
        with self.assertRaises(ValueError): self.read(out=raw.replace(b'\x1b[32m',b'\x1b[31m'))

    def actual_rows(self):
        rows, checks = [], []
        for i, (role,n) in enumerate(R.CASES):
            name = role+'-'+str(n)
            rows.append(dict(name=name,command=[str(R.BUILDS[role]/'engine-metal-sdk-tls-probe'),'--run',str(n)],
                pid=R.FINAL_PINS['pids'][i],actual_exit=R.FINAL_PINS['exits'][i],original_Popen_wait=True,
                original_wait_method='popen',start_ns=10+i*10,end_ns=15+i*10,SDK_validation_requested=True))
            checks.append(dict(name=name,rows=[],checker_pid=R.FINAL_PINS['checker_pid']))
        return rows,checks

    def test_terminal_serial_scope(self):
        rows, checks = self.actual_rows(); R.terminals(rows,checks,100)
        for field,value in (('actual_exit',None),('actual_exit',True),('original_Popen_wait',False),
                            ('end_ns',None),('start_ns',1),('original_wait_method','timeout')):
            bad = copy.deepcopy(rows); bad[-1][field] = value
            with self.subTest(field=field,value=value), self.assertRaises((ValueError,TypeError)):
                R.terminals(bad,checks,100)

    def test_terminal_after_audit_or_busy(self):
        rows, checks = self.actual_rows()
        with self.assertRaises(ValueError): R.terminals(rows,checks,50)
        checks[-1]['rows'] = [{'pid':123}]
        with self.assertRaises(ValueError): R.terminals(rows,checks,100)

    def test_closed_inventory_late_file_dir_wrong_node(self):
        root = Path('/synthetic/capture')
        names = {role+'-'+str(n) for role,n in R.CASES}
        class Reads:
            def __init__(self): self.extra = set()
            def files(self,path):
                return R.ROOT_FILES|names|self.extra if path==root else {'audit.json','command.json','native.json','stdout','stderr'}
        reads = Reads(); self.assertEqual(len(R.inventory(reads,root)),39)
        for extra in ('late.bin','late-empty-directory'):
            reads.extra = {extra}
            with self.subTest(extra=extra), self.assertRaises(ValueError): R.inventory(reads,root)

    def test_single_actual_compile_no_exemption(self):
        source,build = Path('/synthetic/source'),Path('/synthetic/build')
        obj = build/'tests/CMakeFiles/engine-metal-sdk-tls-probe.dir/metal/sdk_tls_probe.cpp.o'
        args = ['/opt/llvm/23.1.5/bin/clang++','--no-default-config','-nostdinc++','-nostdlib++','-std=c++23',
                '-ffp-contract=off','-fblocks','-DBOOST_UT_DISABLE_MODULE','-O3','-DNDEBUG','-Werror',
                '-isystem',str(source/'tests/vendor/boost-ut/include'),'-isystem',str(build/'dependencies/metal-cpp-nil-safe'),
                '-isystem','/opt/llvm/23.1.5/include/c++/v1','-arch','arm64','-isysroot',
                '/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.2.sdk',
                '-o',str(obj),'-c',str(source/'tests/metal/sdk_tls_probe.cpp')]
        import shlex
        row = dict(directory=str(build),file=str(source/'tests/metal/sdk_tls_probe.cpp'),output=str(obj),command=shlex.join(args))
        self.assertEqual(R.compile_contract([row],source,build,False),str(obj))
        for suffix in (' -fno-sanitize=all',' @hidden.rsp',' -DKS_TEST_GRAPH_STAGE_OBSERVER=1',' -fsanitize=address,undefined'):
            bad = dict(row,command=row['command']+suffix)
            with self.subTest(suffix=suffix), self.assertRaises(ValueError): R.compile_contract([bad],source,build,False)
        with self.assertRaises(ValueError): R.compile_contract([row,row],source,build,False)


if __name__ == '__main__':
    unittest.main()
