"""严格复读新日志故障探针的完整取证；本模块不启动进程、设备或GPU。"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import stat

FAULT_MESSAGE = 'Metal MXFP8 embedding command: status=4; shader-validation type=0; command_error=none'
SUCCESS_LINE = 'actual SDK validation log, isolation and fresh context passed; native status5 not claimed\n'
VALIDATION_ENV = {
    'MTL_DEBUG_LAYER': '1', 'MTL_DEBUG_LAYER_ERROR_MODE': 'assert', 'MTL_SHADER_VALIDATION': '1',
    'MTL_SHADER_VALIDATION_DEFAULT_STATE': 'all', 'MTL_SHADER_VALIDATION_GLOBAL_MEMORY': '1',
    'MTL_SHADER_VALIDATION_FAIL_MODE': 'zerofill', 'MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING': '1',
    'MTL_SHADER_VALIDATION_REPORT_TO_STDERR': '1', 'MTL_SHADER_VALIDATION_ABORT_ON_FAULT': '0',
    'MTL_SHADER_VALIDATION_DISABLE_PIPELINES': '',
}


def need(value, message):
    """拒绝缺失或错误的验收证据，不把异常降级成成功。"""
    if not value:
        raise ValueError(message)


def exact(actual, expected, message):
    """逐层比较JSON类型和值，拒绝bool冒充整数。"""
    need(type(actual) is type(expected), message)
    if isinstance(expected, dict):
        need(actual.keys() == expected.keys(), message)
        for key, value in expected.items():
            exact(actual[key], value, message + '/' + key)
    elif isinstance(expected, list):
        need(len(actual) == len(expected), message)
        for a, e in zip(actual, expected):
            exact(a, e, message)
    else:
        need(actual == expected, message)


def regular(path):
    """只读取普通独占文件，不跟随符号链接或等待FIFO写端。"""
    path = Path(path)
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, 'rb') as source:
        before = os.fstat(source.fileno())
        need(stat.S_ISREG(before.st_mode) and before.st_nlink == 1,
             'Expected ordinary unique file: ' + str(path))
        need(before.st_size <= 64 * 1024 * 1024, 'Component reader file budget exceeded: ' + str(path))
        raw = source.read(64 * 1024 * 1024 + 1)
        after = os.fstat(source.fileno())
        fields = ['st_dev', 'st_ino', 'st_size', 'st_nlink', 'st_mtime_ns', 'st_ctime_ns']
        need(len(raw) == before.st_size and all(getattr(before, k) == getattr(after, k) for k in fields),
             'File changed during complete read: ' + str(path))
        return raw


def load(path):
    """禁止重复键及非有限JSON常量。"""
    def pairs(items):
        result = {}
        for key, value in items:
            need(key not in result, 'Duplicate JSON key: ' + key)
            result[key] = value
        return result

    def constant(value):
        raise ValueError('Nonfinite JSON constant: ' + value)

    def floating(value):
        result = float(value)
        need(math.isfinite(result), 'Overflowing JSON floating value: ' + value)
        return result

    return json.loads(regular(path), object_pairs_hook=pairs, parse_constant=constant, parse_float=floating)


def error_document(phase, code, value, message):
    """按原C++取证格式构造完整预期对象。"""
    return dict(schema='metal-command-fault-error-v1', status='error', phase=phase,
                exception_kind='returned_error', error_code=code, error_code_value=value,
                message=message, this_probe_published_success=False)


def verify_capture(capture, good_sha, trap_sha):
    """核对13份真实捕获；调用方仍须提供自己的原生wait及输入前后守卫。"""
    capture = Path(capture)
    info = capture.lstat()
    need(stat.S_ISDIR(info.st_mode), 'Capture must be a real directory')
    need(type(good_sha) is str and type(trap_sha) is str and len(good_sha) == len(trap_sha) == 64 and
         good_sha != trap_sha, 'Distinct full library SHA required')
    need(all(c in '0123456789abcdef' for c in good_sha + trap_sha), 'Invalid library SHA encoding')
    rejects = ['reject-old-embedding', 'reject-old-download', 'reject-old-zeros',
               'reject-cross-embedding', 'reject-cross-download']
    expected_files = {'manifest.json', 'environment.json', 'library-identities.json', 'actual-command-result.json',
                      'attempt-state.json', 'baseline.f32', 'trap-library-control.f32', 'fresh.f32',
                      *(name + '.json' for name in rejects)}
    exact({p.name for p in capture.iterdir()}, expected_files, 'Complete capture inventory differs')
    for name in expected_files:
        regular(capture / name)
    exact(load(capture / 'environment.json'), VALIDATION_ENV, 'Actual probe environment differs')
    exact(load(capture / 'library-identities.json'), dict(good_sha256=good_sha, trap_sha256=trap_sha),
          'Actual library identities differ')
    exact(load(capture / 'actual-command-result.json'), error_document('actual_trap_command', 'io', 0, FAULT_MESSAGE),
          'Actual SDK validation-log error differs')
    exact(load(capture / 'attempt-state.json'), dict(returned_success=False, failed=True,
                                                   resident_before=3136, resident_after=3136),
          'Failure isolation or output budget differs')
    for name in rejects:
        doc = load(capture / (name + '.json'))
        need(isinstance(doc, dict) and isinstance(doc.get('message'), str) and doc['message'],
             'Missing rejection diagnostic: ' + name)
        exact(doc, error_document(name, 'invalid_argument', 5, doc['message']), 'Refusal contract differs: ' + name)
    for name in ['baseline.f32', 'trap-library-control.f32', 'fresh.f32']:
        need(regular(capture / name) == bytes(256 * 4), 'Complete positive-zero row differs: ' + name)
    report = dict(schema='metal-validation-log-component-v1', actual_shader_validation_log_error=True,
                  actual_embedding_command_error=False, native_status_error_observed=False,
                  rows=8, columns=256, per_context_budget=1 << 20, good_library_sha256=good_sha,
                  trap_library_sha256=trap_sha, library_post_verified=True, failed_context_isolated=True,
                  failed_and_cross_context_rejections=5, explicit_fresh_context=True, complete_positive_zero_rows=3,
                  model_execution=False, full_session_rebuild=False, natural_driver_fault_taxonomy_verified=False)
    exact(load(capture / 'manifest.json'), report, 'Complete validation-log manifest differs')
    return dict(passed=True, capture_files=13, complete_F32_values=768, actual_validation_log_contract_verified=True,
                native_status5_or_full_model_rebuild_verified=False, process_exit_or_input_guards_verified=False)


def verify_execution(capture, stdout, stderr, result, binding, trust):
    """严格核对外部绑定、原Popen.wait、完整stdout和SDK日志；不推断进程终态。"""
    before = load(binding)
    exact(before, load(trust), 'Complete external before/trust differs')
    need(before.get('schema') == 'metal-function-log-gpu-before-v1', 'Wrong before schema')
    need(Path(binding).resolve() != Path(trust).resolve() and
         not Path(trust).resolve().is_relative_to(Path(capture).resolve()), 'Trust must be external and distinct')
    command = before.get('native_command')
    need(type(command) is list and len(command) == 4 and all(type(x) is str for x in command), 'Bound command shape differs')
    need(Path(command[-1]) == Path(capture), 'Bound capture path differs')
    selected = before.get('selected_files')
    need(type(selected) is dict and all(x in selected for x in command[:3]), 'Program and both libraries must be bound')
    # 此读者验收Release/experimental的三提供者合同，不能用空列表或未绑定的文本替代。
    expected_runtime = before.get('expected_runtime_lines')
    need(type(expected_runtime) is list and len(expected_runtime) == 3, 'Three runtime providers required')
    runtime_paths = []
    for symbol, line in zip(['std::generic_category', '__cxa_throw', '_Unwind_Resume'], expected_runtime):
        prefix = 'runtime ' + symbol + ' -> '
        need(type(line) is str and line.startswith(prefix), 'Runtime symbol/order differs')
        path = line[len(prefix):]
        need(Path(path).is_absolute() and path in selected, 'Runtime provider must be bound: ' + symbol)
        runtime_paths.append(path)
    need(len(set(runtime_paths)) == 3, 'Runtime providers must use distinct library paths')
    for key, argument in [('good_library_sha256', command[1]), ('trap_library_sha256', command[2])]:
        exact(before[key], selected[argument]['sha256'], 'Library identity detached from actual bound input')
    actual = load(result)
    need(type(actual.get('pid')) is int and actual['pid'] > 0, 'Original native PID missing')
    exact(actual.get('actual_exit'), 0, 'Original native wait failed')
    exact(actual.get('original_Popen_wait'), True, 'Original Popen.wait absent')
    exact(actual.get('command'), before['native_command'], 'Original command differs')
    for path, expected in selected.items():
        raw = regular(path)
        exact(dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()), expected,
              'Bound input changed: ' + path)
    need(regular(stdout) == SUCCESS_LINE.encode(), 'Complete original stdout differs')
    log = regular(stderr).decode()
    runtime = [line for line in log.splitlines() if line.startswith('runtime ')]
    exact(runtime, expected_runtime, 'Original private LLVM providers differ')
    need('Metal API Validation Enabled' in log and 'Metal GPU Validation Enabled' in log and 'Trap hit' in log,
         'Actual SDK validation/trap log absent')
    need('ERROR: AddressSanitizer' not in log and 'runtime error:' not in log, 'Original sanitizer failure')
    return verify_capture(capture, before['good_library_sha256'], before['trap_library_sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['capture', 'stdout', 'stderr', 'result', 'binding', 'trust']:
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify_execution(args.capture, args.stdout, args.stderr, args.result, args.binding, args.trust), indent=2))
