"""CPU控制测试：实际marker子进程证明失败门未启动；不运行模型或声称真实系统空闲。"""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import benchmark_preflight as module


class PreflightTests(unittest.TestCase):
    def test_actual_own_pid_excluded_but_other_python_retained(self):
        own = os.getpid()
        rows = module.active_rows(f"{own} 100 /test/Python\n{own + 1} 6 /test/Python\n", own)
        self.assertEqual(rows, [dict(pid=own + 1, cpu_percent=6.0, name="Python")])

    def test_idle_python_and_space_in_executable(self):
        self.assertEqual(module.active_rows("123 0 /Application Folder/Python\n", 124), [])

    def test_compiler_blocks_even_low_cpu(self):
        self.assertEqual(module.active_rows("123 0 /opt/llvm/bin/clang++\n", 124),
                         [dict(pid=123, cpu_percent=0.0, name="clang++")])

    def test_kernstride_blocks_even_low_cpu(self):
        self.assertEqual(module.active_rows("123 0 /Application Folder/kernstride\n", 124),
                         [dict(pid=123, cpu_percent=0.0, name="kernstride")])

    def test_ks_probe_blocks_even_low_cpu(self):
        self.assertEqual(module.active_rows("123 0 /Application Folder/ks_qwen_generate\n", 124),
                         [dict(pid=123, cpu_percent=0.0, name="ks_qwen_generate")])

    def test_snapshot_error_propagates_without_spawn(self):
        primary = OSError("original ps failure")
        def fail():
            raise primary
        with patch.object(module.subprocess, "Popen") as spawn:
            with self.assertRaises(OSError) as caught:
                module.start_checked([sys.executable], preflight=fail)
            self.assertIs(caught.exception, primary)
            spawn.assert_not_called()

    def test_busy_gate_prevents_actual_marker_child(self):
        with tempfile.TemporaryDirectory() as root:
            marker = Path(root) / "must-not-exist"
            command = [sys.executable, "-c", "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text('started')", str(marker)]
            with self.assertRaises(module.BusyWorkload):
                module.start_checked(command, preflight=lambda: [dict(pid=123, name="engine-test")])
            self.assertFalse(marker.exists())

    def test_success_returns_original_popen(self):
        with tempfile.TemporaryDirectory() as root:
            marker = Path(root) / "started"
            process = module.start_checked([sys.executable, "-c", "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text('started')", str(marker)], preflight=lambda: [])
            self.assertIsInstance(process, module.subprocess.Popen)
            self.assertEqual(process.wait(), 0)
            self.assertEqual(marker.read_text(), "started")

    def test_malformed_snapshot_never_spawns(self):
        for value in ("bad", "1 nan Python", "1 inf Python", "0 10 Python", "1 -1 Python", "1 0 a\n1 0 b"):
            with self.subTest(value=value), patch.object(module.subprocess, "Popen") as spawn:
                with self.assertRaises(ValueError):
                    module.start_checked([sys.executable], preflight=lambda: module.active_rows(value, 999))
                spawn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
