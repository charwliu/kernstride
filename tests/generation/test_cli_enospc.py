"""只在普通临时目录构造CPU对照；不挂载映像、不填满磁盘、不运行模型。"""

from copy import deepcopy
import json
import errno
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from unittest.mock import Mock

import run_cli_enospc as cli
import cli_enospc_volume as volume


class Controls(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cli-enospc-cpu-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.capture = self.root / "native"
        self.capture.mkdir()
        for name in ("output.bytes", "output.txt"):
            (self.capture / name).touch()
        self.process = type("CPUProcess", (), {"pid": 12345, "poll": lambda self: None})()

    def test_window(self):
        result = cli.await_empty_streams(self.process, self.capture, self.capture.stat().st_dev)
        self.assertIs(result["native_alive"], True)
        with self.assertRaises(ValueError):
            cli.await_empty_streams(self.process, self.capture, self.capture.stat().st_dev + 1)
        (self.capture / "output.bytes").write_bytes(b"first output")
        with self.assertRaises(ValueError):
            cli.await_empty_streams(self.process, self.capture, self.capture.stat().st_dev)
        (self.capture / "output.bytes").write_bytes(b"")
        (self.capture / "manifest.json.pending").symlink_to(self.root / "absent")
        with self.assertRaises(ValueError):
            cli.await_empty_streams(self.process, self.capture, self.capture.stat().st_dev)

    def test_window_missing_or_exited(self):
        with patch.object(cli.time, "monotonic", side_effect=[0, 2]), patch.object(cli.time, "sleep"):
            with self.assertRaises(ValueError):
                cli.await_empty_streams(self.process, self.root / "absent", 1, timeout=1)
        self.process.poll = lambda: 1
        with self.assertRaises(ValueError):
            cli.await_empty_streams(self.process, self.capture, self.capture.stat().st_dev)

    def test_capture_copy_and_rejected_nodes(self):
        copied = cli.copy_capture(self.capture, self.root / "copy")
        self.assertEqual(set(copied), {"output.bytes", "output.txt"})
        (self.capture / "unexpected.f32").touch()
        with self.assertRaises(ValueError):
            cli.copy_capture(self.capture, self.root / "extra")
        (self.capture / "unexpected.f32").unlink()
        (self.capture / "output.txt").unlink()
        (self.capture / "output.txt").symlink_to(self.root / "absent")
        with self.assertRaises(ValueError):
            cli.copy_capture(self.capture, self.root / "link")
        alias = self.root / "alias"
        alias.symlink_to(self.root / "absent")
        with self.assertRaises(ValueError):
            cli.copy_capture(alias, self.root / "root-link")

    def test_full_volume_failure_contract(self):
        home = self.root / "failure"
        home.mkdir()
        capture = home / "capture"
        cli.copy_capture(self.capture, capture)
        (home / "capture.stdout").write_bytes(b"")
        message = "Metal API Validation Enabled\nMetal GPU Validation Enabled\nios_base::clear: unspecified iostream_category error\n"
        (home / "capture.stderr").write_text(message)
        row = {"actual_exit": 1}
        fill = {"total_successful_bytes": 1024, "maximum_bytes": 16 << 20, "write_calls": 6,
                "available_blocks": 0, "st_dev": 1, "fillers": [
                    {"filler": 0, "bytes": 1024, "one_byte_errno": 28},
                    {"filler": 1, "bytes": 0, "one_byte_errno": 28}],
                "probe": {"requested": 1, "returned": None, "errno": 28}}
        self.assertFalse(cli.validate_failure(home, row, fill, "hfs")["success_manifest"])
        for changed_exit in (0, -9, True, 1.0):
            with self.subTest(exit=changed_exit), self.assertRaises(ValueError):
                cli.validate_failure(home, {"actual_exit": changed_exit}, fill, "hfs")
        for key, value in (("maximum_bytes", 1 << 30), ("total_successful_bytes", True),
                           ("write_calls", 0), ("available_blocks", 1)):
            bad = deepcopy(fill)
            bad[key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                cli.validate_failure(home, row, bad, "hfs")
        for field, value in (("requested", True), ("returned", 1), ("errno", 27), ("errno", 28.0)):
            bad = deepcopy(fill)
            bad["probe"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                cli.validate_failure(home, row, bad, "hfs")
        (capture / "manifest.json").write_text("{}\n")
        with self.assertRaises(ValueError):
            cli.validate_failure(home, row, fill, "hfs")
        (capture / "manifest.json").unlink()
        (home / "capture.stderr").write_text(message + "runtime error: wrong failure\n")
        with self.assertRaises(ValueError):
            cli.validate_failure(home, row, fill, "hfs")
        (home / "capture.stderr").write_text(message)
        apfs = deepcopy(fill)
        apfs.update(maximum_bytes=64 << 20, available_blocks=444)
        self.assertTrue(cli.validate_failure(home, row, apfs, "apfs")["filesystem_full_observed"])

    def test_same_wait_handle_after_timeout_or_callback_failure(self):
        for timeout in (False, True):
            home = self.root / ("timeout" if timeout else "callback")
            home.mkdir()

            class Process:
                pid = 12345

                def __init__(self):
                    self.waits = []

                def poll(self):
                    return None

                def wait(self, timeout=None):
                    self.waits.append(timeout)
                    if timeout is not None:
                        raise subprocess.TimeoutExpired("CPU-only observation", timeout)
                    return 1

            process, rows = Process(), []

            def callback(*unused):
                raise ValueError("CPU-only missed injection window")

            with patch.object(cli.subprocess, "Popen", return_value=process) as popen:
                with self.assertRaises(subprocess.TimeoutExpired if timeout else ValueError):
                    cli.invoke_cli("failure", ["unused-cpu-mock"], self.capture, home, {},
                                   None if timeout else callback, rows.append)
            self.assertEqual(popen.call_count, 1)
            self.assertEqual(process.waits, [1200, None] if timeout else [None])
            self.assertEqual(rows[0]["actual_exit"], 1)
            self.assertIs(rows[0]["original_Popen_wait"], True)
            self.assertEqual(json.loads((home / "observation-failure.json").read_text())["actual_exit"], None)

    def test_native_log_failure_still_reaps_same_child(self):
        for after_launch in (False, True):
            home = self.root / ("log-after-launch" if after_launch else "log-before-launch")
            home.mkdir()
            process = Mock(pid=34567)
            process.wait.return_value = 1
            process.poll.return_value = None
            error = OSError(errno.ENOSPC, "Modeled evidence log failure")
            # command.json在启动前写；仅在该写入成功后才可能需要回收子进程。
            failure = [None, error, error] if after_launch else error
            with patch.object(cli.subprocess, "Popen", return_value=process) as popen, \
                    patch.object(cli, "save", side_effect=failure):
                with self.assertRaises(OSError):
                    cli.invoke_cli("failure", ["not-executed"], self.capture, home, {}, None, lambda row: None)
            self.assertEqual(popen.call_count, int(after_launch))
            if after_launch:
                process.wait.assert_called_once_with()
            else:
                process.wait.assert_not_called()
            process.kill.assert_not_called()


class BoundedVolumeControls(unittest.TestCase):
    def fixture(self):
        return dict(filesystem="apfs", mount=Path("/private/tmp/synthetic/volume"), device="/dev/disk91s1",
            info=dict(DeviceNode="/dev/disk91s1", DeviceIdentifier="disk91s1", MountPoint="/private/tmp/synthetic/volume",
                FilesystemType="apfs", TotalSize=63 << 20, VolumeUUID="synthetic-volume", BusProtocol="Disk Image",
                APFSSnapshot=False, APFSPhysicalStores=[dict(APFSPhysicalStore="disk90s1")],
                APFSContainerReference="disk91", ParentWholeDisk="disk91"),
            attach_devices=["/dev/disk90", "/dev/disk90s1", "/dev/disk91", "/dev/disk91s1"],
            physical=dict(DeviceNode="/dev/disk90s1", DeviceIdentifier="disk90s1", WholeDisk=False,
                BusProtocol="Disk Image", APFSContainerReference="disk91", ParentWholeDisk="disk90"),
            backing=dict(DeviceNode="/dev/disk90", DeviceIdentifier="disk90", ParentWholeDisk="disk90",
                WholeDisk=True, BusProtocol="Disk Image", VirtualOrPhysical="Virtual", TotalSize=64 << 20))

    def test_actual_backing_metadata_contract(self):
        good = self.fixture()
        self.assertEqual(volume.volume_identity(**good)["image_bytes"], 64 << 20)
        for container in (True, [], "disk999"):
            bad = deepcopy(good)
            bad["info"]["ParentWholeDisk"] = container
            bad["info"]["APFSContainerReference"] = container
            bad["physical"]["APFSContainerReference"] = container
            with self.subTest(container=container), self.assertRaises(ValueError):
                volume.volume_identity(**bad)
        for field, value in (("TotalSize", True), ("TotalSize", 128 << 20), ("VirtualOrPhysical", "Physical")):
            bad = deepcopy(good)
            bad["backing"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                volume.volume_identity(**bad)

    def test_two_fillers_global_bound_and_real_failure_events(self):
        quotas, events = {101: 3, 102: 2}, []

        def write(fd, data):
            if quotas[fd] == 0:
                raise OSError(errno.ENOSPC, "CPU-only modeled SDK failure")
            count = min(quotas[fd], len(data))
            quotas[fd] -= count
            return count

        result = volume.bounded_fill([101, 102], 6, events.append, write)
        self.assertEqual(result["total_successful_bytes"], 5)
        self.assertEqual(result["write_calls"], len(events))
        self.assertEqual([r["one_byte_errno"] for r in result["fillers"]], [28, 28])
        for fd in (0, 1):
            self.assertTrue(any(r == dict(filler=fd, requested=1, returned=None, errno=28) for r in events))

    def test_fill_refuses_non_ENOSPC_and_zero_progress(self):
        for error in (errno.EIO, errno.EFBIG, errno.EINTR):
            writer = Mock(side_effect=OSError(error, "CPU-only"))
            with self.subTest(errno=error), self.assertRaises(ValueError):
                volume.bounded_fill([101, 102], 6, lambda r: None, writer)
            self.assertEqual(writer.call_count, 1)
        for count in (0, -1, True, None, 7):
            writer = Mock(return_value=count)
            with self.subTest(returned=count), self.assertRaises(ValueError):
                volume.bounded_fill([101, 102], 6, lambda r: None, writer)
            self.assertEqual(writer.call_count, 1)
        writer = Mock(side_effect=lambda fd, data: len(data))
        with self.assertRaises(ValueError):
            volume.bounded_fill([101, 102], 6, lambda r: None, writer)
        self.assertEqual(writer.call_count, 1)  # 达到总上限后不再试写第七字节。

    def test_auxiliary_timeout_or_interrupt_preserves_original_wait(self):
        for failure in (subprocess.TimeoutExpired("mock", 45), KeyboardInterrupt()):
            with tempfile.TemporaryDirectory(prefix="volume-wait-cpu-") as temporary:
                owner = volume.OwnedVolume.__new__(volume.OwnedVolume)
                owner.output, owner.commands, owner.environment = Path(temporary), [], {}
                process = Mock(pid=54321)
                process.wait.side_effect = [failure, 0]
                with patch.object(volume.subprocess, "Popen", return_value=process) as popen:
                    with self.assertRaises(type(failure)) as raised:
                        owner.run("modeled", ["not-executed"])
                    self.assertIs(raised.exception, failure)
                self.assertEqual(popen.call_count, 1)
                self.assertEqual(process.wait.call_args_list, [unittest.mock.call(timeout=45), unittest.mock.call()])
                self.assertEqual(owner.commands[0]["actual_exit"], 0)
                self.assertIsNotNone(owner.commands[0]["observation_error"])
                process.kill.assert_not_called()
                process.terminate.assert_not_called()

    def test_partial_attach_without_mount_is_never_claimed_detached(self):
        owner = volume.OwnedVolume.__new__(volume.OwnedVolume)
        owner.mount = Path("/private/tmp/synthetic-only/volume")
        owner.commands = [{"name": "attach", "actual_exit": 1}]
        owner.attach_started, owner.ejected = True, False
        owner.run = Mock()
        with patch.object(volume.os.path, "ismount", return_value=False):
            with self.assertRaises(ValueError):
                owner.close()
        owner.run.assert_not_called()
        owner.ejected = True
        with patch.object(volume.os.path, "ismount", return_value=False):
            owner.close()

    def test_auxiliary_observation_log_failure_cannot_skip_reaping(self):
        with tempfile.TemporaryDirectory(prefix="volume-log-cpu-") as temporary:
            owner = volume.OwnedVolume.__new__(volume.OwnedVolume)
            owner.output, owner.commands, owner.environment = Path(temporary), [], {}
            owner.save = Mock(side_effect=OSError(errno.ENOSPC, "Modeled evidence volume full"))
            process = Mock(pid=65432)
            primary = subprocess.TimeoutExpired("mock", 45)
            process.wait.side_effect = [primary, 0]
            with patch.object(volume.subprocess, "Popen", return_value=process) as popen:
                with self.assertRaises(subprocess.TimeoutExpired) as raised:
                    owner.run("modeled", ["not-executed"])
                self.assertIs(raised.exception, primary)
                self.assertTrue(any("Modeled evidence" in note for note in raised.exception.__notes__))
            self.assertEqual(popen.call_count, 1)
            self.assertEqual(process.wait.call_args_list, [unittest.mock.call(timeout=45), unittest.mock.call()])
            process.kill.assert_not_called()


if __name__ == "__main__":
    unittest.main()
