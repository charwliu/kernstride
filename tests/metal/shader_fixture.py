"""Shared Metal fixture build and loaded-image checks."""
from pathlib import Path
import re
import shlex
import subprocess

WORKSPACE = Path(__file__).resolve().parents[3]
VALIDATION = ['env', 'MTL_DEBUG_LAYER=1', 'MTL_DEBUG_LAYER_ERROR_MODE=assert', 'MTL_SHADER_VALIDATION=1',
              'MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1', 'MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1',
              'MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1']

def run(command, log, stdout=None):
    """保留真实命令、完整输出和退出状态；任何失败终止采集。"""
    with Path(log).open('wb') as err:
        if stdout:
            with Path(stdout).open('wb') as out:
                result = subprocess.run(list(map(str, command)), stdout=out, stderr=err)
        else:
            result = subprocess.run(list(map(str, command)), stdout=err, stderr=err)
    if result.returncode:
        raise ValueError(f'command failed ({result.returncode}); see {log}')
    return {'command': list(map(str, command)), 'returncode': result.returncode}


def shader_dependencies(build):
    text = (build / 'matvec.d').read_text().replace('\\\n', ' ')
    return {Path(p).resolve() for p in shlex.split(text.split(':', 1)[1])}

def file_images(log):
    paths=set()
    for line in log.read_text().splitlines():
        if line.startswith('image='):paths.add(Path(line[6:]).resolve())
        match=re.match(r'dyld\[\d+\]: <[A-Fa-f0-9-]+> (/.+)',line)
        if match:paths.add(Path(match[1]).resolve())
    return {p for p in paths if p.is_file()}
