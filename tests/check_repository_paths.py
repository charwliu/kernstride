"""检查Git索引或修订中的大小写/Unicode路径别名；仅为开发检查，不参与引擎构建或运行。"""
import argparse
import json
from pathlib import Path
import subprocess
import unicodedata


def inspect_paths(paths):
    """比较每一级路径，拒绝文件覆盖、目录拼写别名和文件/目录别名。"""
    nodes = {}
    for path in paths:
        parts = path.split('/')
        for length in range(1, len(parts) + 1):
            prefix = '/'.join(parts[:length])
            key = unicodedata.normalize('NFC', prefix).casefold()
            node = (prefix, 'file' if length == len(parts) else 'directory')
            nodes.setdefault(key, set()).add(node)
    return [{'normalized_path': key,
             'entries': [{'path': path, 'kind': kind} for path, kind in sorted(nodes[key])]}
            for key in sorted(nodes) if len(nodes[key]) > 1]


def main():
    """返回0表示没有路径别名，1表示发现冲突，2表示Git或路径解码失败。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--revision', help='检查指定Git修订；省略时检查当前暂存索引')
    args = parser.parse_args()
    command = ['git', '-C', str(args.repo)]
    command += ['ls-tree', '-rz', '--name-only', args.revision] if args.revision else ['ls-files', '--cached', '-z']
    try:
        result = subprocess.run(command, check=True, capture_output=True)
        paths = [part.decode('utf-8') for part in result.stdout.split(b'\0') if part]
        conflicts = inspect_paths(paths)
    except (OSError, UnicodeError, subprocess.CalledProcessError) as error:
        print(json.dumps({'passed': False, 'error': str(error)}, ensure_ascii=True))
        return 2
    print(json.dumps({'passed': not conflicts, 'repository': str(args.repo.resolve()),
                      'source': args.revision or 'index', 'path_count': len(paths),
                      'conflict_count': len(conflicts), 'conflicts': conflicts}, ensure_ascii=True, indent=2))
    return 1 if conflicts else 0


if __name__ == '__main__':
    raise SystemExit(main())
