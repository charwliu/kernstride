"""APFS128 trace卷的有界CPU对照；命令、挂载、写盘全部mock，兼容旧12组。"""

from copy import deepcopy
import errno
from pathlib import Path
import stat
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cli_enospc_volume as volume
import test_cli_enospc as legacy


class TraceVolumeControls(unittest.TestCase):
    """只检验容量传递、元数据、预算及失败清理，不模拟GPU数值。"""

    def owner(self, filesystem="apfs", image_bytes=None):
        with patch.object(Path, "mkdir") as mkdir:
            owner = volume.OwnedVolume(filesystem, "/private/tmp/synthetic-trace-output", "unused-guard", {},
                                       image_bytes=image_bytes)
        mkdir.assert_called_once_with(mode=0o700)
        return owner

    def metadata(self, owner=None):
        data = legacy.BoundedVolumeControls().fixture()
        data["info"]["TotalSize"] = 127 << 20
        data["backing"]["TotalSize"] = 128 << 20
        if owner is not None:
            data["mount"] = owner.mount
            data["info"]["MountPoint"] = str(owner.mount)
        return data

    def prepare_mocked(self, owner, data):
        """执行真实prepare控制流，但任何文件/命令接触均由mock接管。"""
        owner.save, owner.run, owner.guard = Mock(), Mock(), Mock()
        owner.info = Mock(side_effect=[data["info"], data["physical"], data["backing"]])
        attached = "\n".join(device + (" APFS " + str(owner.mount) if device == data["device"] else " image")
                             for device in data["attach_devices"])

        def fake_stat(path, *args, **kwargs):
            if path == owner.image:
                return SimpleNamespace(st_mode=stat.S_IFREG | 0o600, st_size=owner.image_bytes)
            if path == owner.mount:
                return SimpleNamespace(st_dev=777)
            if path == Path("/"):
                return SimpleNamespace(st_dev=1)
            raise AssertionError("Unexpected filesystem stat: " + str(path))

        def fake_read(path, *args, **kwargs):
            if path == owner.output / "attach.stdout":
                return attached
            raise AssertionError("Unexpected filesystem read: " + str(path))

        with patch.object(Path, "stat", fake_stat), patch.object(Path, "lstat", fake_stat), \
                patch.object(Path, "read_text", fake_read), patch.object(Path, "write_text", return_value=1), \
                patch.object(volume.os.path, "ismount", return_value=True), \
                patch.object(volume.subprocess, "Popen", side_effect=AssertionError("No disk tool may execute")):
            owner.prepare()

    def test_capacity_defaults_and_strict_128_only(self):
        self.assertEqual(volume.SIZES, {"hfs": 16 << 20, "apfs": 64 << 20})
        for filesystem, requested, expected in [("hfs", None, 16 << 20), ("hfs", 16 << 20, 16 << 20),
                                                 ("apfs", None, 64 << 20), ("apfs", 64 << 20, 64 << 20),
                                                 ("apfs", 128 << 20, 128 << 20)]:
            with self.subTest(filesystem=filesystem, requested=requested):
                self.assertEqual(volume.image_capacity(filesystem, requested), expected)
                self.assertEqual(self.owner(filesystem, requested).image_bytes, expected)

        class IntegerSubclass(int):
            pass

        invalid = [True, False, 0, -1, 32 << 20, 63 << 20, 65 << 20, 127 << 20,
                   (128 << 20) + 1, 256 << 20, float(128 << 20), str(128 << 20), IntegerSubclass(128 << 20)]
        for requested in invalid:
            with self.subTest(requested=requested), patch.object(Path, "mkdir") as mkdir, \
                    patch.object(volume.uuid, "uuid4") as nonce:
                with self.assertRaises(ValueError):
                    volume.OwnedVolume("apfs", "unused", "unused", {}, image_bytes=requested)
                mkdir.assert_not_called()
                nonce.assert_not_called()
        for requested in [64 << 20, 128 << 20]:
            with self.assertRaises(ValueError):
                volume.image_capacity("hfs", requested)
        with self.assertRaises(TypeError):
            volume.OwnedVolume("apfs", "unused", "unused", {}, 128 << 20)

    def test_128_identity_default_and_backing_boundaries(self):
        hfs = dict(filesystem="hfs", mount=Path("/private/tmp/synthetic-hfs"), device="/dev/disk88",
                   info=dict(DeviceNode="/dev/disk88", DeviceIdentifier="disk88", MountPoint="/private/tmp/synthetic-hfs",
                             FilesystemType="hfs", TotalSize=16 << 20, VolumeUUID="synthetic-hfs", VirtualOrPhysical="Virtual"),
                   attach_devices=["/dev/disk88"])
        self.assertEqual(volume.volume_identity(**hfs)["image_bytes"], 16 << 20)
        self.assertEqual(volume.volume_identity(**legacy.BoundedVolumeControls().fixture())["image_bytes"], 64 << 20)
        good = self.metadata()
        result = volume.volume_identity(**good, image_bytes=128 << 20)
        self.assertEqual((result["image_bytes"], result["volume_bytes"]), (128 << 20, 127 << 20))
        with self.assertRaises(ValueError):
            volume.volume_identity(**good)  # 默认仍为64，不能悄悄接受128。
        for field, values in [("backing", [True, float(128 << 20), 64 << 20, (128 << 20) - 1, (128 << 20) + 1]),
                              ("info", [True, float(127 << 20), 3 << 20, (128 << 20) + 1])]:
            for value in values:
                bad = deepcopy(good)
                bad[field]["TotalSize"] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    volume.volume_identity(**bad, image_bytes=128 << 20)
        bad = deepcopy(good)
        bad["backing"]["VirtualOrPhysical"] = "Physical"
        with self.assertRaises(ValueError):
            volume.volume_identity(**bad, image_bytes=128 << 20)

    def test_prepare_passes_exact_capacity_without_disk_tools(self):
        owner = self.owner(image_bytes=128 << 20)
        self.prepare_mocked(owner, self.metadata(owner))
        create = owner.run.call_args_list[0]
        command = create.args[1]
        self.assertEqual(create.args[0], "create")
        self.assertEqual(command[command.index("--size") + 1], str(128 << 20))
        self.assertEqual(owner.identity["image_bytes"], 128 << 20)
        self.assertEqual(owner.identity["st_dev"], 777)
        self.assertTrue(owner.attach_started)
        owner.guard.assert_called_once_with("guard-before")

    def test_prepare_identity_failure_cleanup_is_owned_nonforce(self):
        owner = self.owner(image_bytes=128 << 20)
        data = self.metadata(owner)
        data["backing"]["TotalSize"] = 64 << 20
        with self.assertRaises(ValueError):
            self.prepare_mocked(owner, data)
        self.assertTrue(owner.attach_started)
        self.assertIsNone(owner.identity)
        owner.guard.assert_not_called()
        owner.run.reset_mock()
        with patch.object(volume.os.path, "ismount", side_effect=[True, False]):
            owner.close()
        owner.run.assert_called_once_with("eject", ["/usr/sbin/diskutil", "eject", owner.mount])
        self.assertTrue(owner.ejected)

    def test_postfill_64_bound_and_total_128_budget(self):
        # 只在内存回调中计数，绝不调用os.write或实际填充卷。
        maximum = 128 << 20
        for reserved in [0, 8 << 20, 64 << 20, maximum - 6]:
            budget = min(64 << 20, maximum - reserved)
            quotas, events = {101: 3, 102: 2}, []

            def writer(descriptor, data):
                if quotas[descriptor] == 0:
                    raise OSError(errno.ENOSPC, "CPU-only modeled failure")
                count = min(quotas[descriptor], len(data))
                quotas[descriptor] -= count
                return count

            result = volume.bounded_fill([101, 102], budget, events.append, writer)
            self.assertEqual(result["total_successful_bytes"], 5)
            self.assertLessEqual(reserved + result["total_successful_bytes"], maximum)
            self.assertEqual([r["one_byte_errno"] for r in result["fillers"]], [errno.ENOSPC, errno.ENOSPC])
        for bad in [0, True, float(64 << 20), (64 << 20) + 1, 128 << 20]:
            writer = Mock()
            with self.subTest(maximum=bad), self.assertRaises(ValueError):
                volume.bounded_fill([101, 102], bad, lambda event: None, writer)
            writer.assert_not_called()


def load_tests(loader, tests, pattern):
    """本文件5组增量，加上原文件12组，保持默认兼容性实际执行。"""
    tests.addTests(loader.loadTestsFromModule(legacy))
    return tests


if __name__ == "__main__":
    unittest.main()
