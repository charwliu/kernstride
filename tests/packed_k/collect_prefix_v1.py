#!/usr/bin/env python3
"""以优化后的当前Qwen二进制重放13词元，逐字节比较既有冻结完整阶段/状态证据。"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

WORKSPACE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tokenizer'))
from fixture_inventory import archive, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--binary', type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    parent = WORKSPACE / '.reference-artifacts/qwen-localize-fixed-383-v1'
    previous = json.loads((parent / 'execution.json').read_text())
    model = Path(previous['model_root'])
    if sha(model) != previous['model_full_sha256_after']:
        raise ValueError('complete model SHA-256 differs')
    shutil.copy2(args.binary, root / 'engine-qwen-localize')
    shutil.copy2(parent / 'prefix-13-plan.json', root / 'plan.json')
    cas = WORKSPACE / '.reference-artifacts/sha256'
    inputs = [Path(__file__), root / 'engine-qwen-localize', root / 'plan.json',
              parent / 'execution.json', WORKSPACE / 'engine/src/cpu/activation_quant.cpp']
    bindings = {str(p.resolve()): archive(p, cas) for p in inputs}
    gold = {str(p.relative_to(parent / 'prefix-13')): previous['outputs'][str(p.relative_to(parent))]
            for p in (parent / 'prefix-13').rglob('*') if p.is_file()}
    for item in gold.values():
        if sha(item['snapshot']) != item['sha256']:
            raise ValueError('frozen prefix source differs')
    before = {'bindings': bindings, 'gold_files': gold, 'model_file': str(model),
              'model_full_sha256_before': sha(model), 'whole_model_acceptance': False,
              'numeric_tolerance': 'NOT_FROZEN', 'consumed_count': 13,
              'full4096_revalidated_with_optimized_binary': False}
    (root / 'execution-before.json').write_text(json.dumps(before, indent=2) + '\n')
    command = list(map(str, [root / 'engine-qwen-localize', model, root / 'capture', root / 'plan.json']))
    with (root / 'stdout.log').open('w') as out, (root / 'stderr.log').open('w') as err:
        subprocess.run(command, stdout=out, stderr=err, check=True)
    files = {str(p.relative_to(root / 'capture')): p for p in (root / 'capture').rglob('*') if p.is_file()}
    if files.keys() != gold.keys():
        raise ValueError('prefix complete output inventory differs')
    for name, path in files.items():
        if sha(path) != gold[name]['sha256']:
            raise ValueError('optimized prefix differs: ' + name)
    for path, item in bindings.items():
        if sha(path) != item['sha256']:
            raise ValueError('prefix input changed: ' + path)
    after = sha(model)
    if after != before['model_full_sha256_before']:
        raise ValueError('model changed during prefix')
    outputs = {str(p.relative_to(root)): archive(p, cas) for p in files.values()}
    final = {**before, 'status': 'OPTIMIZED_Q6_QWEN_PREFIX13_EXACT', 'command': command,
             'inputs_unchanged_after_execution': True, 'model_full_sha256_after': after,
             'all_output_files_byte_exact': True, 'output_files_compared': len(files), 'outputs': outputs}
    (root / 'execution.json').write_text(json.dumps(final, indent=2) + '\n')
    print('PASS optimized Q6 full Qwen13 prefix complete stage/state/vocabulary files byte exact', flush=True)


if __name__ == '__main__':
    main()
