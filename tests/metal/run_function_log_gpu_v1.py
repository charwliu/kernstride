"""串行复验冻结MoE组件后仅运行一次日志故障探针；必须先取得原4096作业的完成记录。"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess

from verify_function_log_gpu_v1 import (
    VALIDATION_ENV, exact, load, need, regular, verify_execution,
)


def identity(path):
    """完整散列普通文件，与取证读者共用独占文件限制。"""
    raw = regular(path)
    return dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def save(path, value):
    """独占创建证据文件，禁止覆盖上次运行结果。"""
    with Path(path).open('x') as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write('\n')


def require_qwen_complete(directory):
    """只接受原生、读者及后守卫均成功的完整8218次消费记录。"""
    directory = Path(directory)
    need(not (directory / 'FAILURE.json').exists(), 'Original Qwen failure remains unresolved')
    final = load(directory / 'FINAL.json')
    for key in ['passed', 'full4096_validated', 'inputs_stable', 'full_model_SHA_prepost', 'device_expert_path']:
        exact(final.get(key), True, 'Original Qwen completion missing: ' + key)
    exact(final.get('actual_consumptions'), 8218, 'Original full4096 consumption scope differs')
    exact(final.get('source_commit'), 'a3bf4383e372fcfb36ca65cf8170ca177a2b3971',
          'Original Qwen frozen production commit differs')
    audit = load(directory / 'reader.stdout')
    exact(final.get('audit'), audit, 'Original Qwen complete reader result differs')
    exact(audit.get('full_4096'), True, 'Original Qwen full4096 reader absent')
    exact(audit.get('actual_consumptions'), 8218, 'Original Qwen reader scope differs')
    for label in ['native', 'reader']:
        result = load(directory / (label + '-result.json'))
        exact(result, final.get(label), 'Original Qwen process result differs: ' + label)
        exact(result.get('returncode'), 0, 'Original Qwen process failed: ' + label)
        exact(result.get('original_Popen_wait'), True, 'Original Qwen wait missing: ' + label)
        need(type(result.get('pid')) is int and result['pid'] > 0, 'Original Qwen PID missing')
    before = load(directory / 'native-before.json')
    exact(before, load(directory / 'external-trust/native-before.json'), 'Original Qwen trust differs')
    exact(load(directory / 'selected-after.json'), before['selected_files'], 'Original Qwen postguards differ')
    return final


def child_environment(validation):
    """保留macOS客户端环境，移除继承的注入和Metal诊断覆盖。"""
    result = {k: v for k, v in os.environ.items()
              if not k.startswith(('DYLD_', 'MTL_', 'ASAN_', 'LSAN_', 'UBSAN_',
                                   'TSAN_', 'MSAN_', 'HWASAN_', 'DFSAN_', 'SCUDO_'))}
    if validation:
        result.update(VALIDATION_ENV)
    return result


def run_child(directory, command, environment):
    """保存原Popen对象的wait退出码和完整流，不超时重跑。"""
    directory.mkdir()
    save(directory / 'command.json', command)
    # 仅记录与诊断相关的环境，避免把无关客户端变量写入证据。
    save(directory / 'diagnostic-environment.json', {k: v for k, v in environment.items()
                                                    if k.startswith(('MTL_', 'DYLD_'))})
    with (directory / 'stdout').open('xb') as out, (directory / 'stderr').open('xb') as err:
        process = subprocess.Popen(command, env=environment, stdout=out, stderr=err)
        try:
            save(directory / 'started.json', dict(pid=process.pid, command=command))
            print('START', directory.name, process.pid, flush=True)
            code = process.wait()
        except BaseException:
            # 启动记录写满、父输出断管或首次中断后仍等待原子进程，不重启探针。
            while True:
                try:
                    code = process.wait()
                    break
                except (KeyboardInterrupt, InterruptedError):
                    continue
            save(directory / 'result.json', dict(pid=process.pid, command=command, actual_exit=code,
                                                  original_Popen_wait=True, parent_interrupted=True))
            raise
    result = dict(pid=process.pid, command=command, actual_exit=code, original_Popen_wait=True)
    save(directory / 'result.json', result)
    print('EXIT', directory.name, process.pid, code, flush=True)
    return result


def check_normal(directory, result, runtime, validation):
    """核对正常组件自身断言、完整PASS文本及实际私有运行库；不宣称独立模型数值基线。"""
    exact(result['actual_exit'], 0, 'Normal MoE component failed')
    need(type(runtime) is list and len(runtime) == 3, 'Three normal component runtime providers required')
    paths = []
    for symbol, line in zip(['std::generic_category', '__cxa_throw', '_Unwind_Resume'], runtime):
        prefix = 'runtime ' + symbol + ' -> '
        need(type(line) is str and line.startswith(prefix), 'Normal component runtime symbol/order differs')
        path = line[len(prefix):]
        need(Path(path).is_absolute(), 'Normal component runtime path must be absolute')
        paths.append(path)
    need(len(set(paths)) == 3, 'Normal component runtime providers must be distinct')
    labels = [('q8-small32', 3, False), ('q8-small64-ties24', 8, False),
              ('qwen-q4-q5-q8', 3, False), ('mixed-q6-full-topk', 3, False),
              ('initial-plus-zero-discriminator', 2, True)]
    expected = ''.join(f'PASS MoE {name} projections={3*k+5} observer_downloads={4*k+8} '
                       f'initial_plus_zero={str(zero).lower()}\n' for name, k, zero in labels)
    expected += 'PASS MoE input/shape/all-eight-ownership/FE/budget/old capability legacy_checked=false\n'
    expected += 'PASS device expert routing/move/cross-context/indirect/budget controls\n'
    exact(regular(directory / 'stdout'), expected.encode(), 'Complete normal MoE stdout differs')
    stderr = regular(directory / 'stderr').decode()
    exact([x for x in stderr.splitlines() if x.startswith('runtime ')], runtime,
          'Normal MoE private LLVM providers differ')
    need('runtime error:' not in stderr and 'ERROR: AddressSanitizer' not in stderr,
         'Normal component sanitizer diagnostic')
    if validation:
        need('Metal API Validation Enabled' in stderr and 'Metal GPU Validation Enabled' in stderr,
             'Normal component validation absent')


def execute(output, ready_manifest, qwen_directory):
    """先审原作业终态、再串行四组件及一个探针，失败保留原件且不自动重试。"""
    output, ready_manifest, qwen_directory = map(lambda p: Path(p).absolute(),
                                               [output, ready_manifest, qwen_directory])
    require_qwen_complete(qwen_directory)
    ready = load(ready_manifest)
    exact(ready.get('passed'), True, 'Frozen candidate incomplete')
    root = ready_manifest.parent / 'ready'
    selected = {}
    for path, expected in ready['retained_programs'].items():
        exact(identity(path), expected, 'Frozen program/library differs: ' + path)
        selected[path] = expected
    for name, expected in ready['source'].items():
        path = str(root / 'source' / name)
        exact(identity(path), expected, 'Frozen selected source differs: ' + name)
        selected[path] = expected
    providers = [('std::generic_category', '/opt/llvm/23.1.5/lib/c++/libc++.dylib'),
                 ('__cxa_throw', '/opt/llvm/23.1.5/lib/c++/libc++abi.dylib'),
                 ('_Unwind_Resume', '/opt/llvm/23.1.5/lib/unwind/libunwind.dylib')]
    runtime = []
    for symbol, path in providers:
        path = str(Path(path).resolve(strict=True))
        selected[path] = identity(path)
        runtime.append('runtime ' + symbol + ' -> ' + path)
    qwen_files = ['FINAL.json', 'native-result.json', 'reader-result.json', 'reader.stdout',
                  'native-before.json', 'external-trust/native-before.json', 'selected-after.json']
    for path in [ready_manifest, Path(__file__).resolve(),
                 Path(__file__).resolve().with_name('verify_function_log_gpu_v1.py'),
                 *(qwen_directory / name for name in qwen_files)]:
        selected[str(path)] = identity(path)
    release = root / 'release'
    command = [str(release / name) for name in ['engine-metal-validation-log-probe',
                                               'matvec.metallib', 'metal-command-trap.metallib']]
    command.append(str(output / 'probe/capture'))
    need(all(path in selected for path in command[:3]), 'Release probe not in frozen inputs')
    for profile in ['release', 'experimental']:
        need(str(root / profile / 'engine-metal-qwen-moe-tests') in selected and
             str(root / profile / 'matvec.metallib') in selected, 'Normal component not frozen')
    output.mkdir()
    before = dict(schema='metal-function-log-gpu-before-v1', native_command=command,
                  selected_files=selected, expected_runtime_lines=runtime,
                  good_library_sha256=selected[command[1]]['sha256'],
                  trap_library_sha256=selected[command[2]]['sha256'])
    save(output / 'before.json', before)
    trust = output / 'external-trust'
    trust.mkdir()
    save(trust / 'before.json', before)
    (trust / 'before.json').chmod(0o444)
    trust.chmod(0o555)
    try:
        for profile in ['release', 'experimental']:
            for validation in [False, True]:
                directory = output / (profile + ('-validation' if validation else '-normal'))
                args = [str(root / profile / 'engine-metal-qwen-moe-tests'),
                        str(root / profile / 'matvec.metallib'), str(directory / 'capture')]
                result = run_child(directory, args, child_environment(validation))
                check_normal(directory, result, runtime, validation)
        probe = output / 'probe'
        result = run_child(probe, command, child_environment(True))
        exact(result['actual_exit'], 0, 'Validation-log probe failed; preserve first failure')
        audit = verify_execution(probe / 'capture', probe / 'stdout', probe / 'stderr',
                                 probe / 'result.json', output / 'before.json', trust / 'before.json')
        save(output / 'capture-audit.json', audit)
    except BaseException as error:
        save(output / 'FAILURE.json', dict(passed=False, error=str(error), automatic_retry=False))
        raise
    finally:
        try:
            after = {path: identity(path) for path in selected}
            save(output / 'selected-after.json', after)
            exact(after, selected, 'Bound inputs changed during GPU execution')
            exact(load(output / 'before.json'), before, 'Own before changed')
            exact(load(trust / 'before.json'), before, 'External trust changed')
        except BaseException as error:
            save(output / 'POSTGUARD-FAILURE.json', dict(passed=False, error=str(error)))
            raise
    save(output / 'FINAL.json', dict(passed=True, normal_components=4, controlled_fault_probes=1,
                                    original_Popen_wait=True, inputs_stable=True, capture_audit=audit,
                                    native_status5_verified=False, full_model_reset_verified=False,
                                    independent_normal_component_oracle=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('ready_manifest', type=Path)
    parser.add_argument('qwen_completed_directory', type=Path)
    args = parser.parse_args()
    execute(args.output, args.ready_manifest, args.qwen_completed_directory)
