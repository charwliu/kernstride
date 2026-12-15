"""Verify compiler flags and fixed input digests."""
import hashlib
import os
import shutil
import tempfile
from pathlib import Path
import shlex

WORKSPACE = Path(__file__).resolve().parents[3]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def archive(path, cas):
    """Publish a verified snapshot atomically without replacing an existing object."""
    path, cas = Path(path), Path(cas).resolve()
    cas.mkdir(parents=True, exist_ok=True)
    digest = sha(path)
    snapshot = cas / digest
    if not snapshot.exists():
        with tempfile.NamedTemporaryFile(dir=cas, suffix='.stage') as staged:
            with path.open('rb') as source:
                shutil.copyfileobj(source, staged)
            staged.flush()
            os.fsync(staged.fileno())
            if sha(staged.name) != digest:
                raise ValueError(f'Fixture changed during capture: {path}')
            try:
                os.link(staged.name, snapshot)
            except FileExistsError:
                pass  # Check the winner's bytes below.
            else:
                directory = os.open(cas, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
    if snapshot.is_symlink() or not snapshot.is_file() or sha(snapshot) != digest:
        raise ValueError(f'Invalid existing snapshot: {snapshot}')
    return {'snapshot': str(snapshot), 'bytes': snapshot.stat().st_size, 'sha256': digest}


def build_configuration(cache, units, profile):
    """核对实际编译命令，而非把缓存中的LLVM版本别名误判为不同编译器。"""
    values = dict(line.split('=', 1) for line in cache.splitlines() if '=' in line and not line.startswith(('//', '#')))
    if values.get('KS_LLVM_ROOT:PATH') not in ('/opt/llvm/23.1', '/opt/llvm/23.1.5'):
        raise ValueError('Qwen cached LLVM root is outside the captured installation')
    if (values.get('ENGINE_SANITIZERS:BOOL') != ('ON' if profile == 'asan' else 'OFF')
            or values.get('KS_ENABLE_LIBCXX_EXPERIMENTAL:BOOL') != ('ON' if profile == 'experimental' else 'OFF')
            or not units):
        raise ValueError('Qwen captured build switches differ')
    for unit in units:
        args = shlex.split(unit['command'])
        if (args[0] != '/opt/llvm/23.1.5/bin/clang++' or '-std=c++23' not in args
                or '-nostdinc++' not in args or '-nostdlib++' not in args
                or '/opt/llvm/23.1.5/include/c++/v1' not in args
                or ('-fsanitize=address,undefined' in args) != (profile == 'asan')
                or ('-fexperimental-library' in args) != (profile == 'experimental')):
            raise ValueError('Qwen actual compiler/stdlib/sanitizer command differs')


def bound(path, item):
    """核对实际文件和内容寻址副本，禁止仅凭清单宣称输入未变。"""
    snapshot = Path(item['snapshot'])
    if snapshot.parent != WORKSPACE / '.reference-artifacts/sha256' or snapshot.name != item['sha256']:
        raise ValueError('invalid fixture input CAS identity')
    for file in (Path(path), snapshot):
        if file.stat().st_size != item['bytes'] or sha(file) != item['sha256']:
            raise ValueError('fixture input bound file differs: ' + str(file))
