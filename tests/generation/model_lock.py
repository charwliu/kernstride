"""Serialize real model tests with model_lock.hpp, including standalone scripts."""
import fcntl
import os
import stat
import sys
from contextlib import contextmanager

LOCK = f"/private/tmp/kernstride-real-model-{os.geteuid()}.lock"


def acquire():
    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_nlink != 1:
            raise PermissionError(LOCK)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Waiting for Kernstride real-model test lock: {LOCK}", file=sys.stderr, flush=True)
            fcntl.flock(fd, fcntl.LOCK_EX)
        return fd
    except BaseException:
        os.close(fd)
        raise


_process_fd = None


def hold_for_process():
    """Keep the lock through Python shutdown, including cached ML frameworks."""
    global _process_fd
    if _process_fd is None:
        _process_fd = acquire()


@contextmanager
def model_lock():
    fd = acquire()
    try:
        yield
    finally:
        os.close(fd)


if __name__ == "__main__":
    # Preserve the shell PID, exit status and signal handling across exec.
    fd = acquire()
    os.set_inheritable(fd, True)
    os.environ["KS_MODEL_LOCK_PID"] = str(os.getpid())
    os.execvp(sys.argv[1], sys.argv[1:])
