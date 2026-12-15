"""创建本次独占16MiB HFS或显式64MiB APFS映像，核验身份后运行ENOSPC探针并正常弹出。

仅使用Python标准库和macOS SDK工具；不属于引擎运行依赖，不接受现有卷或设备作为写入目标。
"""

import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess
import time
import uuid


def digest(path):
    """读取本次小型源码、程序和测试库的完整SHA-256。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def strict_json(text):
    """拒绝重复键和非有限数字，不让后字段覆盖已记录的真实事实。"""
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate observation key: " + key)
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError("Nonfinite observation: " + value)

    return json.loads(text, object_pairs_hook=pairs, parse_constant=nonfinite)


def validate_native(path, expected_filesystem="hfs", maximum_bytes=16 * 1024 * 1024, expected_identity=None):
    """独立读取全部八例原始尝试、成功及完成事件，严格验证真实SDK阶段。"""
    if not __debug__:
        raise RuntimeError("ENOSPC validation requires enabled assertions")
    assert expected_filesystem in ("hfs", "apfs") and type(maximum_bytes) is int
    records = [strict_json(line) for line in path.read_text().splitlines()]
    assert len(records) == 18 and all(type(row) is dict for row in records)
    assert [row["event"] for row in records] == ["guard_passed"] + [
        event for _ in range(8) for event in ("attempt", "case_passed")] + ["complete"]
    attempts = [row for row in records if row.get("event") == "attempt"]
    passed = [row for row in records if row.get("event") == "case_passed"]
    complete = [row for row in records if row.get("event") == "complete"]
    guard = records[0]
    assert set(guard) == {"event", "filesystem", "total_bytes", "volume", "device", "check_only",
                          "actual_fopen_provider", "post_open_fill_test_process_only"}
    assert guard["filesystem"] == expected_filesystem
    assert type(guard["total_bytes"]) is int and 4 * 1024 * 1024 <= guard["total_bytes"] <= maximum_bytes
    assert guard["check_only"] is False and guard["post_open_fill_test_process_only"] is True
    assert all(type(guard[key]) is str and guard[key] for key in ("volume", "device", "actual_fopen_provider"))
    if expected_identity is not None:
        assert set(expected_identity) == {"volume", "device", "total_bytes"}
        assert all(type(guard[key]) is type(value) and guard[key] == value for key, value in expected_identity.items())
    assert len(attempts) == len(passed) == 8 and len(complete) == 1
    assert json.dumps(complete[0]["cases"], sort_keys=True, allow_nan=False) == json.dumps(passed, sort_keys=True, allow_nan=False)
    assert set(complete[0]) == {"event", "cases", "model_or_GPU_execution", "host_file_size_limit_modified"}
    assert type(complete[0]["cases"]) is list
    assert complete[0]["model_or_GPU_execution"] is False
    assert complete[0]["host_file_size_limit_modified"] is False
    boolean_keys = {"filler_ENOSPC", "filler_one_byte_ENOSPC", "filler_safety_bound",
                    "secondary_filler_one_byte_ENOSPC", "post_open_exclusive_mode", "zero_available_blocks_required",
                    "helper_ios_failure", "buffered_write_good", "unexpected_success", "final_manifest_exists"}
    integer_keys = {"case", "kind", "filler_bytes", "secondary_filler_bytes", "post_open_hook_calls",
                    "post_open_hook_error", "SDK_write_calls", "SDK_write_requested", "SDK_write_returned",
                    "SDK_write_failure_errno", "SDK_close_calls", "SDK_close_result", "SDK_close_errno",
                    "available_blocks_after_fill", "helper_errno"}
    base_keys = boolean_keys | integer_keys | {"event", "pending_name", "unexpected_error"}
    for index, (attempt, row) in enumerate(zip(attempts, passed)):
        assert set(attempt) == base_keys and set(row) == base_keys | {"reclaimed_space_and_published_again"}
        for item in (attempt, row):
            assert all(type(item[key]) is bool for key in boolean_keys)
            assert all(type(item[key]) is int for key in integer_keys)
            assert all(0 <= item[key] <= (1 << 64) - 1 for key in integer_keys - {"SDK_close_result"})
            assert item["SDK_close_result"] in (-1, 0)
            assert type(item["pending_name"]) is str and type(item["unexpected_error"]) is str
        assert row["case"] == index and row["kind"] == index % 4
        assert row["pending_name"] == ("manifest.pending" if index < 4 else "manifest.json.pending")
        assert {key: value for key, value in row.items()
                if key not in ("event", "reclaimed_space_and_published_again")} == {
                    key: value for key, value in attempt.items() if key != "event"}
        assert row["filler_ENOSPC"] and row["filler_one_byte_ENOSPC"]
        assert not row["filler_safety_bound"] and 0 < row["filler_bytes"] <= guard["total_bytes"]
        assert type(row["available_blocks_after_fill"]) is int and row["available_blocks_after_fill"] >= 0
        if expected_filesystem != "apfs":
            assert row["available_blocks_after_fill"] == 0
        assert row["zero_available_blocks_required"] is (expected_filesystem != "apfs")
        assert row["secondary_filler_one_byte_ENOSPC"] is (expected_filesystem == "apfs")
        assert 0 <= row["secondary_filler_bytes"] <= row["filler_bytes"]
        if expected_filesystem == "hfs":
            assert row["secondary_filler_bytes"] == 0
        assert row["helper_ios_failure"] and row["helper_errno"] == errno.ENOSPC
        assert not row["unexpected_success"] and not row["unexpected_error"]
        assert not row["final_manifest_exists"] and row["reclaimed_space_and_published_again"] is True
        assert row["buffered_write_good"] is (index % 4 == 1)
        assert 0 <= row["SDK_write_returned"] <= row["SDK_write_requested"]
        if index % 4 < 2:
            assert not row["post_open_exclusive_mode"]
            assert all(row[key] == 0 for key in integer_keys if key.startswith("SDK_") or key.startswith("post_open_"))
        if index % 4 == 1:
            assert row["buffered_write_good"]
        if index % 4 >= 2:
            assert row["post_open_hook_calls"] == 1 and row["post_open_hook_error"] == 0
            assert row["post_open_exclusive_mode"] and row["SDK_write_calls"] > 0
            assert row["SDK_close_calls"] == 1
        if index % 4 == 2:
            assert row["SDK_write_requested"] == 65536
            assert row["SDK_write_returned"] < row["SDK_write_requested"]
            assert row["SDK_write_failure_errno"] == errno.ENOSPC
        if index % 4 == 3:
            assert row["SDK_write_requested"] == row["SDK_write_returned"] == 3
            assert row["SDK_write_failure_errno"] == 0
            assert row["SDK_close_result"] == -1 and row["SDK_close_errno"] == errno.ENOSPC
    return {"actual_passed_cases": 8, "actual_filler_and_helper_ENOSPC": True,
            "SDK_write_and_close_phases_verified": True,
            "recovered_and_published_each_time": True, "no_model_or_GPU": True}


def main():
    """记录实际命令退出码和完整日志；异常也只正常弹出本控制器新建的挂载点。"""
    if not __debug__:
        raise RuntimeError("ENOSPC controller requires enabled assertions before any filesystem access")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--filesystem", choices=("hfs", "apfs"), default="hfs")
    args = parser.parse_args()
    apfs = args.filesystem == "apfs"
    image_bytes = (64 if apfs else 16) * 1024 * 1024
    probe_flags = ["--apfs"] if apfs else []
    binary, source = args.binary.resolve(strict=True), args.source_root.resolve(strict=True)
    inputs = [binary, binary.parent / "libengine-enospc-injection.dylib",
              source / "CMakeLists.txt", source / "tools/generation_output.hpp",
              *[source / "tests/generation" / name for name in
                ("enospc.cpp", "enospc_injection.cpp", "enospc_injection.hpp", "run_enospc.py")]]
    if Path(__file__).resolve() not in inputs:
        inputs.append(Path(__file__).resolve())
    before = {str(path): digest(path) for path in inputs}
    output = args.output.resolve()
    output.mkdir()  # 拒绝覆盖任何已有证据目录。
    nonce = uuid.uuid4().hex
    root = Path("/private/tmp") / ("muser-output-enospc-" + nonce)
    os.mkdir(root, 0o700)
    image, mount = root / "test.dmg", root / "volume"
    rows, success = [], False

    def put(name, value):
        (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    def run(name, command, expected=0):
        command = [str(value) for value in command]
        start = time.monotonic()
        with (output / (name + ".stdout")).open("xb") as stdout, \
                (output / (name + ".stderr")).open("xb") as stderr:
            try:
                result = subprocess.run(command, stdout=stdout, stderr=stderr, timeout=45)
                code = result.returncode
            except subprocess.TimeoutExpired:
                rows.append({"name": name, "command": command, "actual_exit": None,
                             "timed_out": True, "seconds": time.monotonic() - start})
                put("commands.json", rows)
                raise
        row = {"name": name, "command": command, "actual_exit": code,
               "seconds": time.monotonic() - start}
        rows.append(row)
        put("commands.json", rows)
        print(json.dumps(row), flush=True)
        if expected is not None:
            assert code == expected, name
        return code

    (output / "controller.py").write_bytes(Path(__file__).read_bytes())
    put("PREPARED.json", {"root": str(root), "image": str(image), "mount": str(mount),
                          "nonce": nonce, "requested_image_size_MiB": image_bytes // (1024 * 1024),
                          "filesystem": args.filesystem,
                          "source_and_binary_SHA": before,
                          "no_existing_image_or_volume_target": not image.exists() and not mount.exists(),
                          "GPU_or_model_execution": False})
    try:
        assert not image.exists() and not mount.exists()
        if apfs:
            run("create", ["/usr/sbin/diskutil", "image", "create", "blank", "--format", "RAW",
                           "--size", str(image_bytes), "--fs", "APFS", "--volumeName", "Engine ENOSPC APFS", image])
        else:
            run("create", ["/usr/bin/hdiutil", "create", "-size", "16m", "-fs", "HFS+", "-layout", "NONE",
                           "-type", "UDIF", "-volname", "Engine ENOSPC", "-nospotlight", image])
        assert image.is_file() and image_bytes <= image.stat().st_size <= image_bytes + 1024 * 1024
        run("image-info-before", ["/usr/sbin/diskutil", "image", "info", "--plist", image])
        run("attach", ["/usr/sbin/diskutil", "image", "attach", "--nobrowse", "--mountPoint", mount,
                       "--mountOptions", "noowners", image])
        assert os.path.ismount(mount)
        (mount / ".engine-output-enospc").write_text(nonce)
        devices = []
        for line in (output / "attach.stdout").read_text().splitlines():
            parts = [part.strip() for part in line.split("\t")]
            if len(parts) >= 2 and parts[-1] == str(mount) and parts[0].startswith("/dev/disk"):
                devices.append(parts[0])
        assert len(devices) == 1, devices
        device = devices[0]
        run("device-info", ["/usr/sbin/diskutil", "info", "-plist", mount])
        info = plistlib.loads((output / "device-info.stdout").read_bytes())
        assert info["DeviceNode"] == device and info["MountPoint"] == str(mount)
        assert info["DeviceIdentifier"] == device.removeprefix("/dev/")
        assert info["FilesystemType"] == args.filesystem
        assert type(info["TotalSize"]) is int
        if apfs:
            assert 4 * 1024 * 1024 <= info["TotalSize"] <= image_bytes
            assert info["BusProtocol"] == "Disk Image" and info["APFSSnapshot"] is False
            stores = info["APFSPhysicalStores"]
            assert len(stores) == 1
            store = stores[0]["APFSPhysicalStore"]
            assert type(store) is str and re.fullmatch(r"disk[0-9]+s[0-9]+", store)
            attach_devices = [line.split()[0] for line in (output / "attach.stdout").read_text().splitlines()]
            assert "/dev/" + store in attach_devices
            run("physical-store-info", ["/usr/sbin/diskutil", "info", "-plist", "/dev/" + store])
            physical = plistlib.loads((output / "physical-store-info.stdout").read_bytes())
            assert physical["DeviceNode"] == "/dev/" + store and physical["DeviceIdentifier"] == store
            assert physical["WholeDisk"] is False and physical["BusProtocol"] == "Disk Image"
            assert physical["APFSContainerReference"] == info["APFSContainerReference"] == info["ParentWholeDisk"]
            parent = physical["ParentWholeDisk"]
            assert type(parent) is str and re.fullmatch(r"disk[0-9]+", parent)
            assert "/dev/" + parent in attach_devices and parent != info["ParentWholeDisk"]
            run("backing-device-info", ["/usr/sbin/diskutil", "info", "-plist", "/dev/" + parent])
            backing = plistlib.loads((output / "backing-device-info.stdout").read_bytes())
            assert backing["DeviceNode"] == "/dev/" + parent and backing["DeviceIdentifier"] == parent
            assert backing["ParentWholeDisk"] == parent
            assert backing["VirtualOrPhysical"] == "Virtual" and backing["BusProtocol"] == "Disk Image"
            assert type(backing["TotalSize"]) is int and backing["TotalSize"] == image_bytes and backing["WholeDisk"] is True
        else:
            assert info["TotalSize"] == image_bytes and info["VirtualOrPhysical"] == "Virtual"
        put("EXACT-DEVICE-IDENTITY.json", {"actual_virtual_volume_bytes": info["TotalSize"],
                                          "filesystem": args.filesystem,
                                          "device": device, "mount": str(mount),
                                          "volume_UUID": info.get("VolumeUUID"), "image": str(image)})
        run("guard-before", [binary, *probe_flags, "--check", mount, device, nonce])
        run("native", [binary, *probe_flags, mount, device, nonce])
        put("READER.json", validate_native(output / "native.stdout", args.filesystem, image_bytes,
                                           {"volume": str(mount), "device": device, "total_bytes": info["TotalSize"]}))
        run("guard-after", [binary, *probe_flags, "--check", mount, device, nonce])
        success = True
    except BaseException as error:
        put("FAILURE.json", {"type": type(error).__name__, "message": str(error), "commands": len(rows)})
        raise
    finally:
        # 新建根由本控制器独占，挂载点在attach之前不存在；不使用force，也不操作其他设备。
        detached = not os.path.ismount(mount)
        cleanup_error = None
        if not detached:
            try:
                code = run("eject", ["/usr/sbin/diskutil", "eject", mount], expected=None)
                detached = code == 0 and not os.path.ismount(mount)
            except BaseException as error:
                cleanup_error = error
                detached = not os.path.ismount(mount)
        after = {str(path): digest(path) for path in inputs}
        put("FINAL.json", {"passed": success and detached and before == after and cleanup_error is None, "detached": detached,
                           "cleanup_error": None if cleanup_error is None else type(cleanup_error).__name__ + ": " + str(cleanup_error),
                           "mount_still_present": os.path.ismount(mount),
                           "source_and_binary_SHA_stable": before == after,
                           "source_and_binary_SHA_after": after, "owned_root": str(root),
                           "image_bytes": image.stat().st_size if image.exists() else None,
                           "model_or_GPU_execution": False})
        if not detached:
            raise RuntimeError("Owned test image remains attached; no force unmount attempted")
        if cleanup_error is not None:
            raise RuntimeError("Owned image cleanup did not complete normally") from cleanup_error
        assert before == after, "Source or executable changed during actual ENOSPC run"


if __name__ == "__main__":
    main()
