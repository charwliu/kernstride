"""Shared CLI failure injection and capture assertions."""
import argparse
import errno
import json
import os
from pathlib import Path
import resource
import shutil
import stat
import subprocess
import time

from cli_enospc_volume import OwnedVolume, SIZES, bounded_fill, need
from fixture_fs import sha

GUARD_SHA = "86bbae77f9d775d303a7ea902d5597c2a2a901bce16911e205e9da5c045cc1b4"
INJECTION_SHA = "dafa38ce667fbae17aab373dc8ca325b54ddca7aa0ec4a7ac9ca8db0539e6e46"


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def regular(path):
    info = Path(path).lstat()
    need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "Expected original single-link regular file")
    return info


def copy_capture(source, target):
    """原进程终态后复制小型无trace捕获；不跟随链接或复制模型/填充文件。"""
    target.mkdir()
    try:
        mode = source.lstat().st_mode
    except FileNotFoundError:
        return {}
    need(stat.S_ISDIR(mode), "Expected native capture directory")
    result = {}
    for path in sorted(source.iterdir()):
        info = regular(path)
        need(path.name in {"output.bytes", "output.txt", "manifest.json", "manifest.json.pending"} and
             info.st_size <= 1 << 20, "Unexpected no-trace capture payload")
        digest = sha(path)
        shutil.copyfile(path, target / path.name)
        need(sha(path) == sha(target / path.name) == digest, "Capture changed during CPU copy")
        result[path.name] = {"bytes": info.st_size, "sha256": digest}
    return result


def await_empty_streams(process, capture, device, timeout=1200):
    """只在原进程存活且两输出文件无数据块时填充；错过窗口则本轮失败，不重试。"""
    start = time.monotonic()
    while True:
        need(process.poll() is None, "CLI exited before the ENOSPC injection window")
        try:
            mode = capture.lstat().st_mode
        except FileNotFoundError:
            mode = None
        need(mode is None or stat.S_ISDIR(mode), "Expected original native output directory")
        if mode is not None and all(os.path.lexists(capture / name) for name in ("output.bytes", "output.txt")):
            rows = {}
            for name in ("output.bytes", "output.txt"):
                info = regular(capture / name)
                need(info.st_dev == device and info.st_size == 0 and info.st_blocks == 0,
                     "CLI output already wrote or allocated blocks; do not retry")
                rows[name] = {"inode": info.st_ino, "device": info.st_dev, "bytes": info.st_size, "blocks": info.st_blocks}
            need(not os.path.lexists(capture / "manifest.json") and not os.path.lexists(capture / "manifest.json.pending"),
                 "CLI already reached publication")
            return {"pid": process.pid, "native_alive": True, "streams": rows, "seconds": time.monotonic() - start}
        need(time.monotonic() - start <= timeout, "Observation window expired; preserve original process")
        time.sleep(0.001)


def validate_failure(home, row, fill, filesystem):
    """满卷时真实CLI必须退出1、不发文本、不发布成功清单；不冒称内部fwrite errno采集。"""
    need(type(row["actual_exit"]) is int and row["actual_exit"] == 1, "Expected actual CLI execution failure")
    for key in ("total_successful_bytes", "maximum_bytes", "write_calls", "available_blocks", "st_dev"):
        need(type(fill[key]) is int, "Exact integer fill observations required")
    need(type(fill["fillers"]) is list and len(fill["fillers"]) == 2, "Two filler observations")
    for index, observed in enumerate(fill["fillers"]):
        need(all(type(observed[key]) is int for key in ("filler", "bytes", "one_byte_errno")) and
             observed["filler"] == index and observed["bytes"] >= 0, "Exact ordered filler values")
    need(sum(r["bytes"] for r in fill["fillers"]) == fill["total_successful_bytes"] and
         0 < fill["write_calls"] <= 16384, "Exact combined fill accounting")
    need(type(fill["probe"]["requested"]) is int and type(fill["probe"]["errno"]) is int, "Exact probe SDK integers")
    need(fill["probe"]["requested"] == 1 and fill["probe"]["returned"] is None and
         fill["probe"]["errno"] == errno.ENOSPC, "Independent real SDK one-byte write must fail ENOSPC")
    need(fill["fillers"][0]["bytes"] > 0 and
         all(r["one_byte_errno"] == errno.ENOSPC for r in fill["fillers"]), "Both filler descriptors reached ENOSPC")
    need(0 < fill["total_successful_bytes"] <= fill["maximum_bytes"] == SIZES[filesystem], "Bounded fill report")
    if filesystem == "hfs":
        need(fill["available_blocks"] == 0, "HFS must actually report zero available blocks")
    else:
        need(type(fill["available_blocks"]) is int and fill["available_blocks"] >= 0, "APFS count observation")
    capture = home / "capture"
    need({p.name for p in capture.iterdir()} == {"output.bytes", "output.txt"}, "No success or pending manifest on raw-output failure")
    for path in capture.iterdir():
        regular(path)
        need(path.read_bytes() == b"", "Full-volume first-write failure must not emit partial text")
    need((home / "capture.stdout").read_bytes() == b"", "No stdout before failed raw output flush")
    log = (home / "capture.stderr").read_text()
    need("Metal API Validation Enabled" in log and "Metal GPU Validation Enabled" in log, "Real Metal path required")
    need("ios_base::clear: unspecified iostream_category error" in log, "Expected actual C++ stream failure")
    need("selection " not in log and "selected=" not in log, "Failure must precede a completed selection record")
    need("AddressSanitizer" not in log and "runtime error:" not in log, "Not a sanitizer failure")
    return {"real_CLI_exit": 1, "filesystem_full_observed": True, "success_manifest": False,
            "stdout_empty": True, "CLI_internal_errno_not_instrumented": True,
            "not_GPU_failure_recovery": True}


def invoke_cli(name, args, capture, home, environment, callback, record_result):
    """原生进程只启动一次；观察/注入失败后仍先回收同一wait句柄，再复制原捕获。"""
    save(home / "command.json", args)
    saved_error, start = None, time.monotonic()
    with (home / "capture.stdout").open("xb") as out, (home / "capture.stderr").open("xb") as err:
        process = subprocess.Popen(args, stdout=out, stderr=err, env=environment)
        try:
            save(home / "process.json", {"pid": process.pid, "command": args})
            if callback is not None:
                callback(process, capture)
            code = process.wait(timeout=1200)
        except BaseException as failure:
            saved_error = failure
            try:
                save(home / "observation-failure.json", {"pid": process.pid, "actual_exit": process.poll(),
                    "error": type(failure).__name__ + ": " + str(failure), "no_restart": True})
            finally:
                code = process.wait()
    row = {"case": name, "pid": process.pid, "actual_exit": code, "seconds": time.monotonic() - start,
           "original_Popen_wait": True}
    save(home / "result.json", row)
    record_result(row)
    save(home / "capture-identities.json", copy_capture(capture, home / "capture"))
    if saved_error is not None:
        raise saved_error
    return row
