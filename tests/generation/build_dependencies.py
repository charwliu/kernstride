"""Shared build dependency and digest helpers."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(command, log, cwd=None, stdout=None):
    with ExitStack() as stack:
        stream = stack.enter_context(Path(log).open('w'))
        output = stack.enter_context(Path(stdout).open('wb')) if stdout else stream
        subprocess.run(list(map(str, command)), cwd=cwd, stdout=output, stderr=stream, check=True)


def dependencies(build):
    paths = set()
    for unit in json.loads((build / 'compile_commands.json').read_text()):
        args = shlex.split(unit['command'])
        output = args.index('-o'); del args[output:output + 2]; args.remove('-c')
        text = subprocess.check_output(args + ['-M', '-MT', 'engine'], cwd=unit['directory'], text=True)
        paths.update((Path(unit['directory']) / p).resolve() for p in shlex.split(text.replace('\\\n', ' ').split(':', 1)[1]))
    return paths
