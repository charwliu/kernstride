"""Run explicitly with BUILD_DIR. Uses no weights, but contends on the real lock."""
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import unittest

from model_lock import LOCK

BUILD = Path(sys.argv.pop(1)).resolve() if __name__ == "__main__" else None
HELPER = Path(__file__).with_name("model_lock.py").resolve()


@unittest.skipUnless(BUILD, "explicit lock integration test requires BUILD_DIR")
class ModelLockTest(unittest.TestCase):
    def launch(self, *args, **kwargs):
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, **kwargs)
        self.addCleanup(proc.communicate)
        self.addCleanup(proc.kill)
        return proc

    def line(self, pipe):
        self.assertTrue(select.select([pipe], [], [], 10)[0], "timeout waiting for lock probe")
        return pipe.readline().decode().strip()

    def test_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            holder = self.launch(sys.executable, HELPER, "/bin/sh", "-c", "echo ready; read done")
            self.assertEqual(self.line(holder.stdout), "ready")
            missing = Path(tmp) / "no-model"
            env = dict(os.environ, TMPDIR=tmp, KERNSTRIDE_HOME=tmp)
            waiters = []
            for command in ([BUILD / "ks_server_audit", missing, missing, "native"],
                            [BUILD / "ks_qwen4_prefix_audit", missing, "--trace-lifetime", "hello"],
                            [sys.executable, HELPER, "/usr/bin/true"]):
                proc = self.launch(*command, env=env, cwd=tmp)
                self.assertEqual(self.line(proc.stderr), f"Waiting for Kernstride real-model test lock: {LOCK}")
                waiters.append(proc)

            # The same binaries also have modes that must not wait for this lock.
            subprocess.run([BUILD / "ks_inference_audit"], check=True, timeout=10)
            invalid = subprocess.run([BUILD / "ks_qwen4_prefix_audit", missing, "--reference",
                                      "prompt", "ref", "3"], capture_output=True, timeout=10)
            self.assertIn(b"Invalid verification width", invalid.stderr)
            for proc in waiters:
                self.assertIsNone(proc.poll())
            holder.kill()
            holder.wait(timeout=5)
            for proc in waiters[:-1]:
                self.assertGreater(proc.wait(timeout=10), 0)  # non-existent model
            self.assertEqual(waiters[-1].wait(timeout=10), 0)


if __name__ == "__main__":
    unittest.main()
