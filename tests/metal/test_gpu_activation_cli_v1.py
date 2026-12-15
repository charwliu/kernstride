#!/usr/bin/env python3
"""验证新GPU配置的参数拒绝发生在模型访问和输出目录创建前。"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    args = parser.parse_args()
    build = args.build.resolve()
    results = []
    with tempfile.TemporaryDirectory(prefix='qwen-gpu-activation-cli-') as temporary:
        root = Path(temporary)
        library = str(build / 'matvec.metallib')
        cases = [
            (['--metal-gpu-activation'], 'Missing or repeated Metal library'),
            (['--metal-gpu-activation', '', '0'], 'Missing or repeated Metal library'),
            (['--metal-gpu-activation', library], 'Invalid prompt length'),
            (['--metal-gpu-activation', library, '248320'], 'Invalid token ID'),
            (['--metal-gpu-activation', library, '--metal-gpu-activation', library, '0'],
             'Missing or repeated Metal library'),
            (['--metal-quantized', library, '--metal-gpu-activation', library, '0'],
             'Missing or repeated Metal library'),
            (['0', '--metal-gpu-activation', library], 'Invalid token ID')]
        for index, (tail, expected) in enumerate(cases):
            output = root / str(index)
            command = [str(build / 'engine-qwen-generate'), str(root / 'missing.gguf'), str(output), '4', '1', *tail]
            run = subprocess.run(command, capture_output=True, text=True)
            if run.returncode == 0 or expected not in run.stderr or output.exists() or run.stdout:
                raise ValueError('GPU generation parameter rejection differs: ' + str(index))
            results.append({'case': index, 'expected_error': expected, 'returncode': run.returncode})
        output = root / 'cpu-localize'
        run = subprocess.run([str(build / 'engine-qwen-localize'), str(root / 'missing.gguf'), str(output),
                              str(root / 'missing.json'), '--metal-gpu-activation', library],
                             capture_output=True, text=True)
        if run.returncode == 0 or 'built without Metal' not in run.stderr or output.exists() or run.stdout:
            raise ValueError('CPU localization did not reject GPU feature before model/plan access')
        results.append({'case': 'cpu-localize', 'returncode': run.returncode})
    print(json.dumps({'status': 'PASS', 'cases': results, 'outputs_created': False}, indent=2))


if __name__ == '__main__':
    main()
