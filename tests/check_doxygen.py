#!/usr/bin/env python3
"""检查生产接口及独立测试/工具翻译单元的中文文档，保留各自诊断和输入摘要。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess


def digest(path):
    """计算本次文档输入的SHA-256；不作为编译或运行来源证明。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(output, jobs):
    """按独立程序边界运行Doxygen，避免同名匿名空间被合并。"""
    root = Path(__file__).resolve().parents[1]
    output = output.resolve()
    files = sorted([*root.glob('tests/**/*.cpp'), *root.glob('tools/**/*.cpp')])
    def input_files():
        paths = {root / 'Doxyfile', Path(__file__).resolve(), root / 'docs/api.dox',
                 *root.glob('tests/**/*.cpp'), *root.glob('tools/**/*.cpp')}
        for folder in ('include', 'src'):
            paths.update(p for p in (root / folder).rglob('*') if p.suffix in ('.hpp', '.cpp'))
        return paths

    inputs = input_files()
    before = {str(p.relative_to(root)): digest(p) for p in sorted(inputs)}
    base = (root / 'Doxyfile').read_text()
    output.mkdir(parents=True, exist_ok=False)
    version = subprocess.run(['doxygen', '--version'], check=True, capture_output=True, text=True).stdout.strip()

    def check(path):
        name = str(path.relative_to(root)) if path else 'production'
        directory = output / name.replace('/', '_')
        config = base + f'\nOUTPUT_DIRECTORY = "{directory}"\nGENERATE_HTML = NO\nGENERATE_XML = YES\n'
        if path:
            config += f'INPUT = "{path}"\n'
        (output / (directory.name + '.Doxyfile')).write_text(config)
        result = subprocess.run(['doxygen', '-'], input=config, text=True, capture_output=True, cwd=root)
        log = result.stdout + result.stderr
        (output / (directory.name + '.log')).write_text(log)
        return {'input': name, 'returncode': result.returncode, 'diagnostics': log,
                'passed': result.returncode == 0 and not log}

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(check, [None, *files]))
    unchanged = input_files() == inputs and all(
        (root / name).is_file() and digest(root / name) == value for name, value in before.items())
    report = {'doxygen_version': version, 'preprocessing': 'Doxyfile default; no build-variant macros injected',
              'production_and_translation_units': rows, 'inputs_sha256': before,
              'inputs_unchanged': unchanged, 'all_passed': unchanged and all(r['passed'] for r in rows),
              'compilation_or_runtime_validation': False}
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    for row in rows:
        if not row['passed']:
            print(row['input'], row['diagnostics'], flush=True)
    print(json.dumps({'translation_units': len(files), 'production_passed': rows[0]['passed'],
                      'inputs_unchanged': unchanged, 'all_passed': report['all_passed']}))
    return report['all_passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='尚不存在的独立输出目录')
    parser.add_argument('--jobs', type=int, choices=range(1, 17), default=4, metavar='1..16')
    args = parser.parse_args()
    raise SystemExit(0 if audit(args.output, args.jobs) else 1)
