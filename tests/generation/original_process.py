"""验证控制器的原进程等待与主错误保留；不终止或重启模型。"""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import os


def retain_error(primary, failure, label):
    """保留第一个异常对象，后续清理或记录错误仅作为附注。"""
    if primary is None:
        return failure
    if failure is not primary:
        primary.add_note(label + ': ' + repr(failure))
        # 二级异常可能已经收集过等待/清理错误，合并时不能丢掉这些诊断。
        for note in getattr(failure, '__notes__', ()):
            primary.add_note(label + ' detail: ' + note)
    return primary


@contextmanager
def capture_streams(stdout, stderr):
    """按次序打开并分别关闭两个捕获流，开流/正文主异常不被close异常覆盖。"""
    streams, primary = [], None
    try:
        for path in (stdout, stderr):
            streams.append(Path(path).open('xb'))
        yield tuple(streams)
    except BaseException as failure:
        primary = failure
    finally:
        for stream in reversed(streams):
            try:
                stream.close()
            except BaseException as failure:
                primary = retain_error(primary, failure, 'capture stream close')
    if primary is not None:
        raise primary


@dataclass
class WaitResult:
    """只返回实际观察到的原进程终态；无法回收时code保持None。"""
    code: int | None
    error: BaseException | None
    method: str


def wait_original(child, *, timeout=None, on_error=None):
    """Popen.wait异常后由同一父进程直接waitpid；绝不把未知终态填成0。"""
    try:
        code = child.wait() if timeout is None else child.wait(timeout=timeout)
        return WaitResult(code, None, 'popen')
    except BaseException as failure:
        primary = failure
    if on_error is not None:
        try:
            on_error(primary)
        except BaseException as failure:
            primary = retain_error(primary, failure, 'wait observation record')
    # 先重试同一Popen；常见的一次中断仍由原wait取得真实终态。
    try:
        return WaitResult(child.wait(), primary, 'popen')
    except BaseException as failure:
        retain_error(primary, failure, 'original Popen wait retry')
    # wait可能已回收进程后才抛出；使用Popen真实记录，不再次等待一个已不存在的子进程。
    if type(child.returncode) is int:
        return WaitResult(child.returncode, primary, 'popen-recorded')
    while True:
        try:
            pid, status = os.waitpid(child.pid, 0)
            if pid != child.pid or not (os.WIFEXITED(status) or os.WIFSIGNALED(status)):
                raise ChildProcessError('Original process terminal status unavailable')
            code = os.waitstatus_to_exitcode(status)
            child.returncode = code
            return WaitResult(code, primary, 'waitpid')
        except (InterruptedError, KeyboardInterrupt) as failure:
            # 允许重复中断；仍等待同一原进程，不通过kill制造终态。
            if len(getattr(primary, '__notes__', ())) < 8:
                retain_error(primary, failure, 'original waitpid interrupted')
        except BaseException as failure:
            retain_error(primary, failure, 'original waitpid unavailable')
            return WaitResult(None, primary, 'unavailable')
