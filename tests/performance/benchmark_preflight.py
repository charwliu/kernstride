"""计时前的有界进程快照与强制启动门；不等同于持续监控或无重叠负载证明。"""
import os
from pathlib import Path
import subprocess


class BusyWorkload(RuntimeError):
    """检查失败先拒绝创建子进程，保留实际进程清单。"""

    def __init__(self, rows):
        super().__init__("Benchmark preflight found active work: " + repr(rows))
        self.rows = rows


def active_rows(text, own_pid):
    """解析ps的pid/CPU/comm；排除实际自身，参数错误失败关闭，不猜测其他进程身份。"""
    rows = []
    seen = set()
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.strip().split(None, 2)
        if len(parts) != 3:
            raise ValueError("Malformed process snapshot")
        pid = int(parts[0])
        cpu = float(parts[1])
        if pid <= 0 or pid in seen or not 0 <= cpu <= 100000:
            raise ValueError("Invalid process identity or CPU value")
        seen.add(pid)
        if pid == own_pid:
            continue
        name = Path(parts[2]).name
        if (name.startswith(("ks_", "engine-", "reference-llama-", "mlx"))
                or name in ("kernstride", "clang", "clang++", "ninja", "metal")
                or ("python" in name.lower() and cpu > 5)):
            rows.append(dict(pid=pid, cpu_percent=cpu, name=name))
    return rows


def snapshot():
    """只取进程名和CPU，不收集参数/环境；ps失败原样传播，禁止继续启动。"""
    text = subprocess.check_output(["/bin/ps", "-axo", "pid=,pcpu=,comm="], text=True)
    return active_rows(text, os.getpid())


def start_checked(command, *, preflight=snapshot, **popen_options):
    """预检异常或busy均不调用Popen；成功才创建原进程，等待/回收仍由原调用者负责。"""
    rows = preflight()
    if rows:
        raise BusyWorkload(rows)
    return subprocess.Popen(command, **popen_options)
