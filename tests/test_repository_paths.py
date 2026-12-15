"""路径检查的语义反例与真实临时Git索引，不修改项目Git配置或工作树。"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from check_repository_paths import inspect_paths


class PathContracts(unittest.TestCase):
    """覆盖跨平台导出中会丢失路径或改变目录拼写的情况。"""

    def test_distinct_paths(self):
        """普通共享目录及中文空格路径不应被拒绝。"""
        self.assertEqual(inspect_paths(['a/x.json', 'a/y.json', '中文 空格/z.json']), [])

    def test_file_alias(self):
        """同目录仅大小写不同的文件必须报告。"""
        self.assertEqual(len(inspect_paths(['a/RESULT.json', 'a/result.json'])), 1)

    def test_directory_alias(self):
        """不同文件也不能通过目录大小写产生两个拼写。"""
        conflicts = inspect_paths(['Trace/first.json', 'trace/second.json'])
        self.assertEqual(len(conflicts), 1)
        self.assertEqual({x['kind'] for x in conflicts[0]['entries']}, {'directory'})

    def test_file_directory_alias(self):
        """文件与目录归一化后同名不能导出为同一对象。"""
        conflicts = inspect_paths(['record', 'RECORD/part.json'])
        self.assertEqual({x['kind'] for x in conflicts[0]['entries']}, {'file', 'directory'})

    def test_unicode_normalization(self):
        """Unicode规范等价但原字节不同的路径必须报告。"""
        self.assertEqual(len(inspect_paths(['caf\u00e9.json', 'cafe\u0301.json'])), 1)

    def test_actual_git_index(self):
        """不依赖磁盘大小写规则，直接构造Git索引并检查真实CLI退出与修复对照。"""
        with tempfile.TemporaryDirectory(prefix='engine-path-index-') as temporary:
            root = Path(temporary)
            subprocess.run(['git', '-c', 'init.defaultBranch=main', 'init', '--quiet', str(root)], check=True)
            blob = subprocess.check_output(['git', '-C', str(root), 'hash-object', '-w', '--stdin'], input=b'fixture\n').decode().strip()
            for name in ['data/RESULT.json', 'data/result.json']:
                subprocess.run(['git', '-C', str(root), '-c', 'core.ignorecase=false', 'update-index', '--add',
                                '--cacheinfo', '100644,' + blob + ',' + name], check=True)
            command = [sys.executable, '-B', str(Path(__file__).with_name('check_repository_paths.py')), '--repo', str(root)]
            failed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(failed.returncode, 1)
            self.assertEqual(json.loads(failed.stdout)['conflict_count'], 1)
            subprocess.run(['git', '-C', str(root), 'update-index', '--force-remove', '--', 'data/RESULT.json'], check=True)
            passed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(passed.returncode, 0)
            self.assertEqual(json.loads(passed.stdout)['conflict_count'], 0)


if __name__ == '__main__':
    unittest.main()
