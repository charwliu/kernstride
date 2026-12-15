"""Strict, model-independent evidence readers for performance checks."""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat


def need(ok, message):
    if not ok:
        raise ValueError(message)


def exact(actual, expected, label):
    """递归比较精确类型，拒绝 False==0 和 1.0==1。"""
    need(type(actual) is type(expected), label + ": type")
    if type(expected) is dict:
        need(actual.keys() == expected.keys(), label + ": keys")
        for key, value in expected.items():
            exact(actual[key], value, label + "." + key)
    elif type(expected) is list:
        need(len(actual) == len(expected), label + ": length")
        for i, value in enumerate(expected):
            exact(actual[i], value, label + f"[{i}]")
    else:
        need(actual == expected, label + ": value")


def uint(value, label, positive=False):
    need(type(value) is int and int(positive) <= value <= (1 << 64) - 1, label + ": uint64")
    return value


def sha(value):
    need(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value), "Lowercase full SHA required")
    return value


def strict_json(data):
    def pairs(rows):
        obj = {}
        for key, value in rows:
            need(key not in obj, "Duplicate JSON key")
            obj[key] = value
        return obj

    def decimal(value):
        result = float(value)
        need(math.isfinite(result), "Nonfinite/overflow JSON float")
        return result

    def integer(value):
        result = int(value)
        need(-(1 << 63) <= result <= (1 << 64) - 1, "Overflow JSON integer")
        return result

    def reject(value):
        raise ValueError("Nonfinite JSON constant: " + value)

    return json.loads(data.decode("utf-8"), object_pairs_hook=pairs, parse_int=integer,
                      parse_float=decimal, parse_constant=reject)


def stamp(info):
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


def regular(path):
    info = path.lstat()
    need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "Single-link regular file required: " + str(path))
    return info


def read_file(path, maximum=None, collect=True):
    """非阻塞、无链接 FD 全读；流式 hash 外部大输入，关闭失败不覆盖主错误。"""
    path = Path(path)
    first = regular(path)
    need(maximum is None or first.st_size <= maximum, "File exceeds byte bound: " + str(path))
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    primary = None
    try:
        need(stamp(os.fstat(fd)) == stamp(first), "Replaced before open")
        digest, total, chunks = hashlib.sha256(), 0, []
        while True:
            block = os.read(fd, min(1 << 20, first.st_size - total + 1))
            if not block:
                break
            total += len(block)
            need(total <= first.st_size, "File grew while reading")
            digest.update(block)
            if collect:
                chunks.append(block)
        need(total == first.st_size, "Truncated input")
        need(stamp(first) == stamp(os.fstat(fd)) == stamp(path.lstat()), "Changed during read")
        return b"".join(chunks), {"bytes": total, "sha256": digest.hexdigest()}
    except BaseException as failure:
        primary = failure
        raise
    finally:
        try:
            os.close(fd)
        except BaseException as failure:
            if primary is None:
                raise
            primary.add_note("reader fd close: " + repr(failure))


def js(path):
    return strict_json(read_file(path, 8 << 20)[0])


def tree(root):
    need(stat.S_ISDIR(root.lstat().st_mode), "Ordinary capture directory required")
    result, files, directories = {str(root): stamp(root.lstat())}, set(), set()
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            directories.add(path.relative_to(root).as_posix())
        else:
            regular(path)
            files.add(path.relative_to(root).as_posix())
        result[str(path)] = stamp(info)
    return result, files, directories


def absolute(value, label):
    need(type(value) is str and Path(value).is_absolute(), label + ": absolute path required")
    return Path(value)


def input_pass(inputs):
    result = {}
    for name, expected in sorted(inputs.items()):
        path = absolute(name, "input")
        need(type(expected) is dict and set(expected) == {"bytes", "sha256"}, "Input identity fields")
        uint(expected["bytes"], "input bytes")
        sha(expected["sha256"])
        # HF snapshot 中显式声明的符号路径允许存在；绑定其链接节点和实际目标，捕获树则不允许。
        link_stamp, resolved = stamp(path.lstat()), path.resolve(strict=True)
        identity = read_file(resolved, collect=False)[1]
        exact(identity, expected, "input identity " + name)
        need(stamp(path.lstat()) == link_stamp and path.resolve(strict=True) == resolved, "Input alias changed")
        result[name] = [str(resolved), list(link_stamp), list(stamp(regular(resolved))), identity]
    return result
