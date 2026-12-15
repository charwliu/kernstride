"""只创建本次独占16MiB HFS或64/128MiB APFS卷，并在显式身份检查后有界填充。

开发验证辅助，不进入C++引擎依赖；不接受用户提供的现有映像、卷或设备作为填充目标。
"""

import errno
import json
import os
from pathlib import Path
import plistlib
import re
import stat
import subprocess
import time
import uuid

from original_process import capture_streams, retain_error, wait_original

SIZES = {"hfs": 16 << 20, "apfs": 64 << 20}
TRACE_IMAGE_BYTES = 128 << 20


def need(value, message):
    if not value:
        raise ValueError(message)


def image_capacity(filesystem, image_bytes=None):
    """默认容量保持；仅允许显式APFS128MiB供完整trace及同卷恢复使用。"""
    need(filesystem in SIZES, "Unknown bounded filesystem")
    maximum = SIZES[filesystem] if image_bytes is None else image_bytes
    need(type(maximum) is int and
         (maximum == SIZES[filesystem] or filesystem == "apfs" and maximum == TRACE_IMAGE_BYTES),
         "Only original default capacity or explicit128MiB APFS is supported")
    return maximum


def volume_identity(filesystem, mount, device, info, attach_devices, physical=None, backing=None, *, image_bytes=None):
    """纯元数据检查：APFS必须绑定独占RAW backing链，不接受主机卷或更大容器。"""
    maximum = image_capacity(filesystem, image_bytes)
    need(type(device) is str and re.fullmatch(r"/dev/disk[0-9]+(?:s[0-9]+)*", device), "Device spelling")
    need(info["DeviceNode"] == device and info["DeviceIdentifier"] == device[5:], "Volume device identity")
    need(info["MountPoint"] == str(mount) and info["FilesystemType"] == filesystem, "Volume mount/filesystem")
    need(type(info["TotalSize"]) is int and 4 << 20 <= info["TotalSize"] <= maximum, "Bounded volume bytes")
    need(type(info.get("VolumeUUID")) is str and bool(info["VolumeUUID"]), "Actual volume UUID")
    if filesystem == "hfs":
        need(info["TotalSize"] == maximum and info["VirtualOrPhysical"] == "Virtual", "Exact HFS image")
    else:
        need(info["BusProtocol"] == "Disk Image" and info["APFSSnapshot"] is False, "APFS image volume")
        stores = info["APFSPhysicalStores"]
        need(type(stores) is list and len(stores) == 1, "One APFS physical store")
        store = stores[0]["APFSPhysicalStore"]
        need(type(store) is str and re.fullmatch(r"disk[0-9]+s[0-9]+", store), "APFS store spelling")
        need("/dev/" + store in attach_devices and physical is not None and backing is not None, "APFS backing records")
        need(physical["DeviceNode"] == "/dev/" + store and physical["DeviceIdentifier"] == store, "Physical store identity")
        need(physical["WholeDisk"] is False and physical["BusProtocol"] == "Disk Image", "Physical image store")
        container = info["APFSContainerReference"]
        need(type(container) is str and re.fullmatch(r"disk[0-9]+", container), "APFS container spelling/type")
        need(type(info["ParentWholeDisk"]) is str and type(physical["APFSContainerReference"]) is str and
             physical["APFSContainerReference"] == container == info["ParentWholeDisk"] and
             re.fullmatch(re.escape(container) + r"s[0-9]+", info["DeviceIdentifier"]), "APFS container and volume binding")
        parent = physical["ParentWholeDisk"]
        need(type(parent) is str and re.fullmatch(r"disk[0-9]+", parent), "Backing device spelling")
        need("/dev/" + parent in attach_devices and parent != info["ParentWholeDisk"], "Separate backing device")
        need(backing["DeviceNode"] == "/dev/" + parent and backing["DeviceIdentifier"] == parent, "Backing identity")
        need(backing["ParentWholeDisk"] == parent and backing["WholeDisk"] is True, "Whole backing image")
        need(backing["BusProtocol"] == "Disk Image" and backing["VirtualOrPhysical"] == "Virtual", "Virtual backing")
        need(type(backing["TotalSize"]) is int and backing["TotalSize"] == maximum, "Exact APFS image capacity")
    return {"filesystem": filesystem, "mount": str(mount), "device": device,
            "volume_UUID": info["VolumeUUID"], "volume_bytes": info["TotalSize"], "image_bytes": maximum}


def bounded_fill(descriptors, maximum, observe, write=os.write):
    """两个预打开填充FD合计成功字节不越界；每个FD必须实际得到一字节ENOSPC。"""
    need(type(maximum) is int and 0 < maximum <= SIZES["apfs"], "Fill byte bound")
    need(len(descriptors) == 2 and len(set(descriptors)) == 2, "Two separate filler descriptors")
    total, calls, results = 0, 0, []
    payload = b"Z" * 65536
    for index, descriptor in enumerate(descriptors):
        chunk, written = 65536, 0
        while True:
            need(total < maximum and calls < 16384, "Fill safety bound reached before actual ENOSPC")
            requested = min(chunk, maximum - total)
            calls += 1
            try:
                count = write(descriptor, payload[:requested])
            except OSError as error:
                observe({"filler": index, "requested": requested, "returned": None, "errno": error.errno})
                need(error.errno == errno.ENOSPC, "Expected real ENOSPC, not another SDK error")
                if requested == 1:
                    results.append({"filler": index, "bytes": written, "one_byte_errno": errno.ENOSPC})
                    break
                chunk = 4096 if chunk > 4096 else 1
                continue
            observe({"filler": index, "requested": requested, "returned": count, "errno": 0})
            need(type(count) is int and 0 < count <= requested, "Invalid or zero-progress write result")
            total += count
            written += count
    return {"total_successful_bytes": total, "maximum_bytes": maximum, "write_calls": calls, "fillers": results}


class OwnedVolume:
    """独占nonce路径及映像；所有日志留在卷外，异常也只正常卸载自己的挂载点。"""

    def __init__(self, filesystem, output, guard_binary, environment, *, image_bytes=None):
        need(filesystem in SIZES, "Explicit hfs or apfs required")
        self.image_bytes = image_capacity(filesystem, image_bytes)
        self.filesystem, self.output, self.guard_binary = filesystem, Path(output), Path(guard_binary)
        self.environment = environment
        self.nonce = uuid.uuid4().hex
        self.root = Path("/private/tmp") / ("muser-output-enospc-" + self.nonce)
        self.image, self.mount = self.root / "test.dmg", self.root / "volume"
        self.root.mkdir(mode=0o700)
        self.commands, self.identity = [], None
        self.device = None
        self.attach_started, self.ejected = False, False

    def save(self, name, value):
        (self.output / name).write_text(json.dumps(value, indent=2) + "\n")

    def run(self, name, command, expected=0):
        """观察超时后继续回收原Popen；不kill、不重启磁盘工具或探针。"""
        need(getattr(self, "active_command", None) is None, "Previous volume command terminal unavailable")
        command = list(map(str, command))
        start = time.monotonic()
        primary, child, waited = None, None, None
        try:
            with capture_streams(self.output / (name + ".stdout"), self.output / (name + ".stderr")) as (out, err):
                child = subprocess.Popen(command, stdout=out, stderr=err, env=self.environment)
                self.active_command = child
                def observe(failure):
                    self.save(name + "-live.json", {"pid": child.pid,
                        "observation_timeout": isinstance(failure, subprocess.TimeoutExpired),
                        "observation_error": type(failure).__name__ + ": " + str(failure), "no_restart": True})
                waited = wait_original(child, timeout=45, on_error=observe)
        except BaseException as failure:
            primary = failure
        if child is None:
            raise primary
        if waited is None:
            waited = wait_original(child)
        if waited.error is not None:
            primary = retain_error(waited.error, primary, "volume capture streams") if primary is not None else waited.error
        if waited.code is not None:
            self.active_command = None
        row = {"name": name, "command": command, "pid": child.pid, "actual_exit": waited.code,
               "original_Popen_wait": waited.method == "popen",
               "observation_timed_out": isinstance(primary, subprocess.TimeoutExpired),
               "observation_error": None if primary is None else type(primary).__name__ + ": " + str(primary),
               "seconds": time.monotonic() - start}
        if waited.method != "popen":
            row["original_wait_method"] = waited.method
        self.commands.append(row)
        try:
            self.save("volume-commands.json", self.commands)
        except BaseException as failure:
            primary = retain_error(primary, failure, "volume terminal record")
        if primary is not None:
            raise primary
        code = waited.code
        need(expected is None or code == expected, "Volume command failed: " + name)
        return code

    def prepare(self):
        """固定容量创建、显式挂载及完整backing核对，随后用原C++ guard再次核验。"""
        maximum = self.image_bytes
        self.save("volume-prepared.json", {"root": str(self.root), "image": str(self.image), "mount": str(self.mount),
            "nonce": self.nonce, "filesystem": self.filesystem, "requested_bytes": maximum})
        if self.filesystem == "apfs":
            command = ["/usr/sbin/diskutil", "image", "create", "blank", "--format", "RAW", "--size", str(maximum),
                       "--fs", "APFS", "--volumeName", "Engine CLI ENOSPC", self.image]
        else:
            command = ["/usr/bin/hdiutil", "create", "-size", "16m", "-fs", "HFS+", "-layout", "NONE", "-type", "UDIF",
                       "-volname", "Engine CLI ENOSPC", "-nospotlight", self.image]
        self.run("create", command)
        need(stat.S_ISREG(self.image.lstat().st_mode) and maximum <= self.image.stat().st_size <= maximum + (1 << 20), "Exact new image file")
        self.run("image-info", ["/usr/sbin/diskutil", "image", "info", "--plist", self.image])
        self.attach_started = True
        self.run("attach", ["/usr/sbin/diskutil", "image", "attach", "--nobrowse", "--mountPoint", self.mount,
                            "--mountOptions", "noowners", self.image])
        need(os.path.ismount(self.mount), "Own mount absent")
        (self.mount / ".engine-output-enospc").write_text(self.nonce)
        lines = (self.output / "attach.stdout").read_text().splitlines()
        devices = [line.split()[0] for line in lines if line.split() and line.split()[0].startswith("/dev/disk")]
        mounted = [line.split()[0] for line in lines if line.split() and line.split()[-1] == str(self.mount)]
        need(len(mounted) == 1, "Unique newly mounted device")
        self.device = mounted[0]
        info = self.info("volume-info", self.mount)
        physical = backing = None
        if self.filesystem == "apfs":
            stores = info["APFSPhysicalStores"]
            need(type(stores) is list and len(stores) == 1, "One declared APFS store")
            store = stores[0]["APFSPhysicalStore"]
            need(type(store) is str and re.fullmatch(r"disk[0-9]+s[0-9]+", store), "APFS store spelling")
            physical = self.info("physical-info", "/dev/" + store)
            parent = physical["ParentWholeDisk"]
            need(type(parent) is str and re.fullmatch(r"disk[0-9]+", parent), "Backing disk spelling")
            backing = self.info("backing-info", "/dev/" + parent)
        self.identity = volume_identity(self.filesystem, self.mount, self.device, info, devices, physical, backing,
                                        image_bytes=maximum)
        self.identity["st_dev"] = self.mount.stat().st_dev
        need(self.identity["st_dev"] != Path("/").stat().st_dev, "Own image must differ from host filesystem")
        self.save("volume-identity.json", self.identity)
        self.guard("guard-before")

    def info(self, name, target):
        self.run(name, ["/usr/sbin/diskutil", "info", "-plist", target])
        return plistlib.loads((self.output / (name + ".stdout")).read_bytes())

    def guard(self, name):
        flags = ["--apfs"] if self.filesystem == "apfs" else []
        self.run(name, [self.guard_binary, *flags, "--check", self.mount, self.device, self.nonce])
        observed = json.loads((self.output / (name + ".stdout")).read_text())
        need(observed["event"] == "guard_passed" and observed["check_only"] is True and
             observed["volume"] == str(self.mount) and observed["device"] == self.device and
             observed["filesystem"] == self.filesystem and type(observed["total_bytes"]) is int and
             observed["total_bytes"] == self.identity["volume_bytes"], "Actual C++ volume guard differs")
        need(self.mount.stat().st_dev == self.identity["st_dev"], "Mounted volume identity changed")

    def check_descriptor(self, descriptor):
        info = os.fstat(descriptor)
        need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_dev == self.identity["st_dev"],
             "Expected single-link filler on own volume")
        return info

    def close(self):
        """不强制卸载；部分attach但无挂载点时明确报告清理未验证，不冒称设备已回收。"""
        need(getattr(self, "active_command", None) is None, "Original volume command terminal unavailable")
        if not os.path.ismount(self.mount):
            attach_seen = getattr(self, "attach_started", False) or any(row.get("name") == "attach" for row in self.commands)
            need(not attach_seen or getattr(self, "ejected", False), "Image attachment cleanup unverified after partial attach")
            return
        if self.identity is not None:
            info = self.info("eject-identity", self.mount)
            need(info["DeviceNode"] == self.device and info["MountPoint"] == str(self.mount) and
                 info["VolumeUUID"] == self.identity["volume_UUID"], "Refuse unrelated mount cleanup")
        self.run("eject", ["/usr/sbin/diskutil", "eject", self.mount])
        need(not os.path.ismount(self.mount), "Own volume remains mounted; no force attempted")
        self.ejected = True
