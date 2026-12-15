#!/usr/bin/env python3
"""用真实恢复日志验证审计器拒绝配置错接、守卫缺失、运行库/验证层和摘要期待值损坏。"""
import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--auditors', type=Path, help='Directory containing the original audit modules')
    args = parser.parse_args()
    if args.auditors:
        sys.path.insert(0, str(args.auditors.resolve()))
    from verify_metal_recovery_v1 import check_logs, check_sha_oracle, SHA_MARKER, GUARD_MARKER, VALID_MARKER
    original = args.root.resolve()
    record = json.loads((original / 'execution.json').read_text())
    rejected = []
    with tempfile.TemporaryDirectory(prefix='metal-recovery-audit-') as temporary:
        root = Path(temporary)
        (root / 'build').symlink_to(original / 'build', target_is_directory=True)
        own = copy.deepcopy(record)
        own['recovery_commands'] = {k: [v.replace(str(original), str(root), 1) if v.startswith(str(original)) else v for v in command]
                                    for k, command in own['recovery_commands'].items()}
        for name in own['recovery_commands']:
            filename = 'recovery-' + name + '.log'
            (root / filename).symlink_to(original / filename)
        positive = check_logs(root, own)

        def reject(label, action):
            try:
                action()
            except (ValueError, OSError, KeyError):
                rejected.append(label)
            else:
                raise ValueError('recovery auditor accepted mutation: ' + label)

        wrong = copy.deepcopy(own)
        wrong['recovery_commands']['cpu'] = wrong['recovery_commands']['gpu']
        reject('wrong-activation-source-command', lambda: check_logs(root, wrong))
        for label, filename, text in [
                ('missing-cache-guard', 'recovery-gpu.log', GUARD_MARKER),
                ('missing-sha-boundaries', 'recovery-cpu.log', SHA_MARKER),
                ('missing-valid-library-refusal', 'recovery-gpu-packed.log', VALID_MARKER),
                ('wrong-valid-library-capability', 'recovery-cpu-packed.log', 'replacement packed=true'),
                ('missing-LLVM-runtime', 'recovery-gpu.log', 'runtime __cxa_throw'),
                ('missing-validation-layer', 'recovery-gpu.log', 'Metal GPU Validation Enabled'),
                ('missing-shared-rms-regression', 'recovery-float-rms.log', 'PASS Metal RMS mapped cache identity'),
                ('missing-rms-legacy-guard', 'recovery-float-rms-legacy.log', 'PASS legacy projection library')]:
            path = root / filename
            target = path.resolve()
            changed = '\n'.join(line for line in path.read_text().splitlines() if text not in line)
            path.unlink()
            path.write_text(changed)
            reject(label, lambda: check_logs(root, own))
            path.unlink()
            path.symlink_to(target)
        wrong = copy.deepcopy(own)
        del wrong['outputs']['recovery-cpu.log']
        reject('unbound-log', lambda: check_logs(root, wrong))
        wrong = copy.deepcopy(own)
        wrong['recovery_actual_file_images'].append('/unbound/native/image')
        reject('wrong-native-image-inventory', lambda: check_logs(root, wrong))
        path = root / 'recovery-gpu-packed.log'
        target = path.resolve()
        path.unlink()
        reject('missing-valid-library-log', lambda: check_logs(root, own))
        path.symlink_to(target)
        source = root / 'source/tests/metal/quantized_backend.cpp'
        source.parent.mkdir(parents=True)
        raw = (original / 'source/tests/metal/quantized_backend.cpp').read_text()
        source.write_text(raw)
        sizes = check_sha_oracle(root)
        source.write_text(raw.replace('6e340b9cffb37a989ca544e6bb780a2c78901d3fb33738768511a30617afa01d', '0' * 64))
        reject('wrong-independent-sha-oracle', lambda: check_sha_oracle(root))
        if check_logs(root, own) != positive or len(rejected) != 13:
            raise ValueError('recovery auditor mutation coverage incomplete')
    print(json.dumps({'status': 'PASS', 'positive': positive, 'sha_file_sizes': sizes, 'rejected': rejected}, indent=2))


if __name__ == '__main__':
    main()
