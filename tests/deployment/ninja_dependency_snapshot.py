"""快照指定Ninja目标的编译器依赖输入；不编译、不执行引擎，不宣称完整链接/运行来源。"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess


def need(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, value):
    with Path(path).open('x') as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write('\n')


def parse_deps(text):
    """严格读取Ninja1.13依赖记录；保留路径空格、重复头项及mtime，拒绝重复输出或错误计数。"""
    records, current, paths, declared = {}, None, [], 0
    def finish():
        if current is not None:
            need(len(paths) == declared, 'Exact dependency count including repeated header entries')
            records[current]['paths'] = list(paths)
    for line in text.splitlines():
        if not line:
            continue
        if line.startswith('    '):
            need(current is not None and line[4:] and '\0' not in line, 'Dependency path requires a record')
            paths.append(line[4:])
        else:
            finish()
            match = re.fullmatch(r'(.+): #deps ([0-9]+), deps mtime ([0-9]+) \((VALID|STALE)\)', line)
            need(match is not None, 'Known Ninja dependency record format')
            current, declared = match[1], int(match[2])
            need(current not in records and '\0' not in current and declared > 0, 'Unique nonempty dependency record')
            records[current] = dict(mtime_ns=int(match[3]), status=match[4])
            paths = []
    finish()
    need(records, 'Nonempty compiler dependency database')
    return records


def absolute(build, name):
    need(type(name) is str and name and not any(c in name for c in '\n\r\0'), 'Ordinary single-line input path')
    path = Path(name)
    return path if path.is_absolute() else build / path


def compilation_database(data):
    """编译命令的JSON拒绝重复键和非有限数字，不静默覆盖原命令或输出节点。"""
    def pairs(items):
        result = {}
        for key, value in items:
            need(key not in result, 'Duplicate compilation database key')
            result[key] = value
        return result
    def floating(text):
        value = float(text)
        need(math.isfinite(value), 'Finite compilation database number')
        return value
    def invalid(text):
        raise ValueError('Invalid compilation database constant: ' + text)
    return json.loads(data, object_pairs_hook=pairs, parse_float=floating, parse_constant=invalid)


def select_units(build, inputs, compdb, records):
    """从目标图选择全部.o/.air，对应实际命令和完整动态依赖；不将inputs视为头文件全集。"""
    need(inputs.endswith(b'\0'), 'NUL-terminated unescaped Ninja inputs')
    names = inputs[:-1].decode('utf-8').split('\0')
    need(names and all(names) and len(set(names)) == len(names), 'Unique unescaped input nodes')
    selected = {name for name in names if name.endswith(('.o', '.air'))}
    need(selected and type(compdb) is list, 'Selected compiler output nodes and compilation database')
    units = {}
    for item in compdb:
        need(type(item) is dict, 'Compilation record object')
        output = item.get('output')
        if output not in selected:
            continue
        need(output not in units and output in records, 'Exactly one command and dep record for every compile output')
        need(Path(item['directory']).resolve() == build.resolve(), 'Actual compilation directory')
        record = records[output]
        need(record['status'] == 'VALID', 'Stale compile dependency record cannot attest input coverage')
        need(type(item['command']) is str and item['command'], 'Actual nonempty compiler command')
        source = absolute(build, item['file'])
        deps = [str(absolute(build, name)) for name in record['paths']]
        need(str(source) in deps, 'Actual source must be in compiler dependency record')
        words = shlex.split(item['command'])
        if words and words[0] == 'cd':
            need(len(words) > 3 and Path(words[1]).resolve() == build.resolve() and words[2] == '&&', 'Known custom compile directory prefix')
            words = words[3:]
        else:
            need(words, 'Nonempty compiler argv')
        # Metal规则在实际编译后还有CMake depfile转换；只将第一段认作编译器调用。
        compile_words = words[:words.index('&&')] if '&&' in words else words
        compiler = compile_words[0]
        need(Path(compiler).is_absolute(), 'Absolute actual compiler executable')
        need(compile_words.count('-c') == 1 and compile_words.count('-o') == 1, 'Exactly one actual source compile and output option')
        source_index, output_index = compile_words.index('-c') + 1, compile_words.index('-o') + 1
        need(source_index < len(compile_words) and output_index < len(compile_words), 'Compile source/output option values')
        need(absolute(build, compile_words[source_index]) == source and
             absolute(build, compile_words[output_index]) == absolute(build, output), 'Actual compile source/output vs selected unit')
        units[output] = dict(source=str(source), command=item['command'], compiler=compiler, dependencies=deps,
                             mtime_ns=record['mtime_ns'])
    need(set(units) == selected, 'Every selected object/AIR command and dependency record must be present')
    return units


def identity(path):
    """SDK文件允许既有符号别名；以实际FD核对普通类型、字节和读取期间身份，不等待FIFO。"""
    path = Path(path)
    first = path.stat()
    need(stat.S_ISREG(first.st_mode), 'Ordinary dependency input required: ' + str(path))
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        actual = os.fstat(fd)
        need(stat.S_ISREG(actual.st_mode) and (actual.st_dev, actual.st_ino) == (first.st_dev, first.st_ino), 'Dependency replaced before read')
        digest = hashlib.sha256()
        count = 0
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            count += len(chunk)
            digest.update(chunk)
        last = os.fstat(fd)
        stamp = lambda info: (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        need(stamp(actual) == stamp(last) == stamp(path.stat()) and count == actual.st_size, 'Dependency changed during complete SHA')
        return dict(bytes=count, sha256=digest.hexdigest(), realpath=str(path.resolve()))
    finally:
        os.close(fd)


def query(ninja, build, output, name, args):
    command = [str(ninja), '-C', str(build), '-t', *args]
    save(output / (name + '-command.json'), command)
    with (output / (name + '.stdout')).open('xb') as stdout, (output / (name + '.stderr')).open('xb') as stderr:
        child = subprocess.Popen(command, stdout=stdout, stderr=stderr)
        error = None
        try:
            code = child.wait()
        except BaseException as failure:
            error = failure
            code = child.wait()
    save(output / (name + '-result.json'), dict(pid=child.pid, actual_exit=code, original_Popen_wait=True))
    if error is not None:
        raise error
    need(code == 0, 'Original Ninja query failed: ' + name)
    return (output / (name + '.stdout')).read_bytes()


def snapshot(ninja, build, targets, output, extras):
    build, output = Path(build).resolve(), Path(output).resolve()
    need(targets and len(set(targets)) == len(targets) and all(type(t) is str and t and not t.startswith('-') for t in targets), 'Explicit unique Ninja targets')
    need(not os.path.lexists(output), 'New immutable snapshot output directory only')
    output.mkdir()
    deps = query(ninja, build, output, 'deps', ['deps'])
    inputs = query(ninja, build, output, 'inputs', ['inputs', '-0', '-E', *targets])
    compdb = query(ninja, build, output, 'compdb', ['compdb', '-x'])
    commands = query(ninja, build, output, 'commands', ['commands', *targets])
    units = select_units(build, inputs, compilation_database(compdb), parse_deps(deps.decode('utf-8')))
    command_lines = set(commands.decode('utf-8').splitlines())
    need(all(unit['command'] in command_lines for unit in units.values()), 'Every selected compilation command must occur in target command query')
    for name, unit in units.items():
        node = absolute(build, name)
        need(stat.S_ISREG(node.stat().st_mode) and node.stat().st_mtime_ns == unit['mtime_ns'], 'Actual compiled output mtime must match valid dependency record')
    names = {Path(name) for unit in units.values() for name in [*unit['dependencies'], unit['compiler']]}
    names.update(Path(p).resolve() for p in extras)
    names.update(build / name for name in ['CMakeCache.txt', 'build.ninja', 'CMakeFiles/rules.ninja'])
    names.update([Path(ninja).absolute(), Path(__file__).resolve()])
    before = {str(p):identity(p) for p in sorted(names)}
    # 再查数据库及生成命令，拒绝采样过程中重建/重配置；不将它冒称构建时前后守卫。
    for name, args, expected in [('deps-after', ['deps'], deps), ('commands-after', ['commands', *targets], commands),
                                 ('inputs-after', ['inputs', '-0', '-E', *targets], inputs), ('compdb-after', ['compdb', '-x'], compdb)]:
        need(query(ninja, build, output, name, args) == expected, 'Build graph/command/dependency record changed during snapshot')
    after = {str(p):identity(p) for p in sorted(names)}
    need(before == after, 'All dependency input identities stable through final query')
    for name, unit in units.items():
        node = absolute(build, name)
        need(stat.S_ISREG(node.stat().st_mode) and node.stat().st_mtime_ns == unit['mtime_ns'], 'Actual compiled output changed during snapshot')
    report = dict(schema='ninja-compiler-dependency-snapshot-v1', passed=True, targets=targets,
        compiled_units=units, input_files=before, graph_commands_sha256=hashlib.sha256(commands).hexdigest(),
        inputs_stable_during_snapshot=True, compiler_reported_transitive_inputs_snapshotted=True,
        inputs_guarded_before_actual_rebuild=False, complete_link_or_runtime_dependency_closure=False,
        complete_compiler_toolchain_closure=False,
        actual_model_or_GPU_executed=False)
    save(output / 'SNAPSHOT.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ninja', type=Path, required=True)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--target', action='append', required=True)
    parser.add_argument('--extra-input', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = snapshot(args.ninja, args.build, args.target, args.output, args.extra_input)
    print(json.dumps(dict(passed=True, compiled_units=len(result['compiled_units']), input_files=len(result['input_files']))))
