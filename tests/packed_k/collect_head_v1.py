#!/usr/bin/env python3
"""冻结旧/新Q6_K投影输入，比较真实完整词表；后台长测期间计时不作为性能验收。"""
import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

WORKSPACE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tokenizer'))
from fixture_inventory import archive, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--current-build', type=Path, required=True)
    parser.add_argument('--baseline-build', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    current, baseline = args.current_build.resolve(), args.baseline_build.resolve()
    parent = WORKSPACE / '.reference-artifacts/qwen-localize-fixed-383-v1'
    source = WORKSPACE / '.reference-artifacts/qwen-localize-383-v3/prefix-383-observed/prefix-383'
    parent_record = json.loads((parent / 'execution.json').read_text())
    model = Path(parent_record['model_root'])
    x = parent / 'prefix-383/trace-383/result_norm.f32'
    expected = source / 'logits.f32.raw'
    entries = json.loads((source / 'tensors.json').read_text())
    ref_norm = [v for v in entries if v['position'] == 383 and v['name'] == 'result_norm']
    if len(ref_norm) != 1 or sha(x) != sha(source / ref_norm[0]['file']):
        raise ValueError('native/reference complete normalized input differs')
    if sha(model) != parent_record['model_full_sha256_after']:
        raise ValueError('model complete SHA-256 differs')
    commands = subprocess.check_output(
        ['ninja', '-C', str(current), '-t', 'commands', 'engine-qwen-projection-head'], text=True)
    (root / 'current-commands.txt').write_text(commands)
    # Ninja结尾只有CMake生成的冒号空操作；解析为参数列表，不执行shell。
    link = commands.strip().splitlines()[-1]
    if not link.startswith(': && ') or not link.endswith(' && :'):
        raise ValueError('unexpected native link command')
    command = shlex.split(link[len(': && '):-len(' && :')])
    command[command.index('-o') + 1] = str(root / 'baseline-head')
    command[command.index('libengine_core.a')] = str(baseline / 'libengine_core.a')
    subprocess.run(command, cwd=current, check=True, capture_output=True)
    shutil.copy2(current / 'engine-qwen-projection-head', root / 'current-head')
    (root / 'baseline-link.json').write_text(json.dumps(command, indent=2) + '\n')
    cas = WORKSPACE / '.reference-artifacts/sha256'
    inputs = [Path(__file__), Path(__file__).with_name('head.cpp'), x, expected,
              source / ref_norm[0]['file'], source / 'tensors.json', parent / 'execution.json',
              root / 'current-commands.txt', root / 'baseline-link.json',
              current / 'libengine_core.a', baseline / 'libengine_core.a',
              current / 'CMakeCache.txt', baseline / 'CMakeCache.txt',
              current / 'CMakeFiles/engine-qwen-projection-head.dir/tests/packed_k/head.cpp.o',
              root / 'baseline-head', root / 'current-head',
              WORKSPACE / 'engine/src/cpu/activation_quant.cpp',
              parent / 'source/src/cpu/activation_quant.cpp']
    for suffix in ['bin/clang++', 'lib/c++/libc++.dylib', 'lib/c++/libc++abi.dylib',
                   'lib/unwind/libunwind.dylib']:
        inputs.append(Path('/opt/llvm/23.1.5') / suffix)
    bindings = {str(path.resolve()): archive(path, cas) for path in inputs}
    before = {'model_file': str(model), 'model_full_sha256_before': sha(model),
              'bindings': bindings, 'complete_model_sha256_verified': True,
              'reference_revision': 'llama.cpp-v0.7.0',
              'controlled_performance_measurement': False, 'whole_model_acceptance': False,
              'reason': 'concurrent frozen Qwen4096 run; only component numerical parity is accepted'}
    (root / 'execution-before.json').write_text(json.dumps(before, indent=2) + '\n')
    results = {}
    for name in ['baseline', 'current']:
        command = list(map(str, [root / f'{name}-head', model, x, expected, root / name]))
        with (root / f'{name}.stdout').open('w') as out, (root / f'{name}.stderr').open('w') as err:
            subprocess.run(command, stdout=out, stderr=err, check=True)
        results[name] = json.loads((root / name / 'manifest.json').read_text())
        if sha(root / name / 'logits.f32') != sha(expected):
            raise ValueError(name + ' complete vocabulary differs')
    for path, item in bindings.items():
        if sha(path) != item['sha256'] or sha(item['snapshot']) != item['sha256']:
            raise ValueError('bound input changed: ' + path)
    after_model = sha(model)
    if after_model != before['model_full_sha256_before']:
        raise ValueError('model changed during comparison')
    outputs = [p for p in root.rglob('*') if p.is_file() and p.name not in
               ('execution-before.json', 'execution.json', 'baseline-head', 'current-head')]
    final = {**before, 'model_full_sha256_after': after_model, 'inputs_unchanged_after_execution': True,
             'status': 'Q6_K_FULL_VOCABULARY_COMPONENT_EXACT', 'results': results,
             'reference_logits_sha256': sha(expected),
             'outputs': {str(p.relative_to(root)): archive(p, cas) for p in outputs}}
    (root / 'execution.json').write_text(json.dumps(final, indent=2) + '\n')
    print('PASS Q6_K baseline/current full248320 vocabulary exact; performance diagnostic only', flush=True)


if __name__ == '__main__':
    main()
