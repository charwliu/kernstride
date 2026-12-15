"""Common filesystem probes for generation tests."""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess

def require_idle():
    """读取实际进程表，在映射/散列模型前拒绝已有模型作业；查询失败也不执行。"""
    processes = subprocess.check_output(["/bin/ps", "-axww", "-o", "pid=,comm="], text=True)
    active = []
    for line in processes.splitlines():
        if not line.strip():
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or not fields[0].isdigit():
            raise RuntimeError("Malformed process table; do not run a model")
        if re.fullmatch(r"engine-(?:compare|generate|qwen-generate|[^/]*-probe)"
                        r"|ks_(?:compare|qwen_generate|[^/]*_probe)"
                        r"|kernstride|probe-long|probe-short6",
                        Path(fields[1]).name):
            active.append(line)
    if active:
        raise RuntimeError("Existing model/probe processes; do not run concurrently: " + repr(active))


def sha(path):
    """流式散列输入；不将完整模型或参考数组载入主机容器。"""
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def snapshot(path):
    """不跟随链接地记录冲突对象及其子项。"""
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(mode):
        return {"type": "symlink", "target": os.readlink(path)}
    if stat.S_ISREG(mode):
        return {"type": "file", "bytes": path.stat().st_size, "sha256": sha(path)}
    if stat.S_ISDIR(mode):
        return {"type": "directory", "children": {p.name: snapshot(p) for p in sorted(path.iterdir())}}
    raise ValueError("Unexpected conflict object type")


def create_object(home, path, kind):
    """只创建本案例的新冲突对象和自己的链接目标；不操作既有用户数据。"""
    if kind == "file":
        with path.open("xb") as target:
            target.write(b"KEEP-existing-object\n")
    elif kind == "directory":
        path.mkdir()
        (path / "marker").write_bytes(b"KEEP-directory-child\n")
    elif kind == "symlink":
        (home / "target").write_bytes(b"KEEP-link-target\n")
        path.symlink_to(home / "target")
    elif kind == "dangling":
        path.symlink_to(home / "missing-target")
    else:
        raise ValueError("Unexpected conflict kind")

def require_assertions():
    """历史完整数值合同使用assert，优化解释器必须在读取捕获前明确拒绝。"""
    if not __debug__:
        raise RuntimeError("Generation validation requires enabled Python assertions")

def require_conflict_snapshot(home, kind, *observations):
    """将案例角色绑定到规定的真实节点、目标和标记，拒绝等值但类型错误的前后记录。"""
    home = Path(home)

    def file(value):
        return {"type": "file", "bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}

    expected = {"target": None, "link_target": None}
    if kind == "file":
        expected["target"] = file(b"KEEP-existing-object\n")
    elif kind == "directory":
        expected["target"] = {"type": "directory", "children": {"marker": file(b"KEEP-directory-child\n")}}
    elif kind == "symlink":
        expected["target"] = {"type": "symlink", "target": str(home / "target")}
        expected["link_target"] = file(b"KEEP-link-target\n")
    elif kind == "dangling":
        expected["target"] = {"type": "symlink", "target": str(home / "missing-target")}
        try:
            (home / "missing-target").lstat()
        except FileNotFoundError:
            pass
        else:
            raise ValueError("Dangling conflict target must remain missing")
    else:
        raise ValueError("Unexpected publication conflict kind")
    if not observations:
        raise ValueError("Missing publication conflict observations")
    canonical = json.dumps(expected, sort_keys=True, allow_nan=False)
    for observed in observations:
        # JSON文字比较同时拒绝bool/int和int/float的Python等值混淆，额外字段也不接受。
        if json.dumps(observed, sort_keys=True, allow_nan=False) != canonical:
            raise ValueError("Publication conflict object differs from its declared role")
