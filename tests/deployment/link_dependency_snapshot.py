"""只读解析Apple ld依赖记录并冻结找到/未找到的链接输入；不执行链接器或引擎。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import struct

VERSION, INPUT, MISSING, OUTPUT = 0x00, 0x10, 0x11, 0x40


def need(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, value):
    with Path(path).open('x') as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write('\n')


def parse_dependency_info(data, outputs=1):
    """保留重复输入原次序；输出数须由调用方事先明确，不能从未知记录放宽。"""
    need(type(outputs) is int and 1 <= outputs <= 16, 'Bounded explicitly expected output count')
    need(type(data) is bytes and 0 < len(data) <= 16 << 20, 'Bounded nonempty linker dependency bytes')
    position, records = 0, []
    while position < len(data):
        opcode = data[position]
        need(opcode in (VERSION, INPUT, MISSING, OUTPUT), 'Unknown linker dependency opcode')
        end = data.find(b'\0', position + 1)
        need(end > position + 1, 'Nonempty NUL-terminated linker dependency value')
        value = data[position + 1:end].decode('utf-8')
        if opcode != VERSION:
            need(not any(c in value for c in '\n\r'), 'Single-line ordinary linker path')
        records.append(dict(opcode=opcode, value=value))
        position = end + 1
    codes = [row['opcode'] for row in records]
    need(codes[0] == VERSION and codes.count(VERSION) == 1 and codes.count(OUTPUT) == outputs and
         codes[-1] == OUTPUT and INPUT in codes and codes == sorted(codes), 'Version/input/missing/declared-output record structure')
    need(records[0]['value'].startswith('@(#)PROGRAM:ld PROJECT:ld-'), 'Observed Apple linker version record')
    return records


def absolute(cwd, name):
    need(type(name) is str and name and not any(c in name for c in '\0\n\r'), 'Ordinary linker input path')
    path = Path(name)
    return path if path.is_absolute() else Path(cwd) / path


def _full_identity(path, physical):
    """从同一个已检查FD完整散列；可同时保留该FD的设备/inode，避免另一次stat的角色窗口。"""
    path = Path(path)
    first = path.stat()
    need(stat.S_ISREG(first.st_mode) and first.st_size <= 256 << 20, 'Bounded ordinary link input')
    need(path.suffix.lower() not in ('.gguf', '.safetensors'), 'Model payload is not a link input')
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        def stamp(info):
            return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
        current = os.fstat(fd)
        need(stat.S_ISREG(current.st_mode) and stamp(current) == stamp(first), 'Original opened link input')
        realpath = str(path.resolve(strict=True))
        digest, count = hashlib.sha256(), 0
        while True:
            block = os.read(fd, 1 << 20)
            if not block:
                break
            count += len(block)
            need(count <= first.st_size, 'Link input grew during bounded read')
            digest.update(block)
        need(stamp(first) == stamp(os.fstat(fd)) == stamp(path.stat()) and count == first.st_size,
             'Link input changed during full SHA')
        need(str(path.resolve(strict=True)) == realpath, 'Link input alias changed during SHA')
        result = dict(bytes=count, sha256=digest.hexdigest(), realpath=realpath)
        if physical:
            result.update(device=current.st_dev, inode=current.st_ino)
        return result
    finally:
        os.close(fd)


def identity(path):
    """保留原有三个公开身份字段；不在调用者升级后悄悄改变旧快照结构。"""
    return _full_identity(path, False)


def physical_identity(path):
    """同一完整读取的内容身份和物理节点，用于快照中输入/输出角色复验。"""
    return _full_identity(path, True)


def parser_bytes(path, expected, maximum=16 << 20):
    """元数据再次打开也检查实际FD且非阻塞，不在身份核对后使用普通read_bytes重开。"""
    path = Path(path)
    first = path.stat()
    need(stat.S_ISREG(first.st_mode) and first.st_size <= maximum, 'Bounded regular parser metadata before open')
    def stamp(node):
        return node.st_dev, node.st_ino, node.st_size, node.st_mtime_ns, node.st_ctime_ns
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        node = os.fstat(fd)
        need(stat.S_ISREG(node.st_mode) and stamp(node) == stamp(first), 'Original parser metadata FD')
        data = bytearray()
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            data.extend(chunk)
            need(len(data) <= first.st_size, 'Parser metadata grew during bounded read')
        need(stamp(first) == stamp(os.fstat(fd)) == stamp(path.stat()), 'Parser metadata changed during read')
        actual = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), realpath=str(path.resolve(strict=True)))
        need(actual == expected, 'Parser bytes vs original complete identity')
        return bytes(data)
    finally:
        os.close(fd)


def absent(path):
    """负搜索输入须实际不可跟随到对象，记录缺失或悬空别名而非把错误当作空文件。"""
    path = Path(path)
    try:
        path.stat()
    except (FileNotFoundError, NotADirectoryError):
        pass
    else:
        raise ValueError('Previously missing linker candidate now exists: ' + str(path))
    try:
        node = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return dict(exists=False, lexists=False, realpath=str(path.resolve(strict=False)))
    need(stat.S_ISLNK(node.st_mode), 'Only a dangling symbolic alias may have a missing target')
    return dict(exists=False, lexists=True, target=os.readlink(path), realpath=str(path.resolve(strict=False)))


def parse_trace(text, cwd):
    """保留ld -t的文件或archive(member)关系，不提取或执行成员。"""
    rows = []
    for line in text.splitlines():
        if not line:
            continue
        need('\0' not in line and '\r' not in line, 'Ordinary link trace line')
        if line.endswith(')') and '.a(' in line:
            split = line.rfind('.a(') + 2
            member = line[split + 1:-1]
            need(member, 'Nonempty archive member trace')
            rows.append(dict(kind='archive_member', archive=str(absolute(cwd, line[:split])), member=member))
        else:
            rows.append(dict(kind='file', path=str(absolute(cwd, line))))
    need(rows, 'Nonempty actual link trace')
    return rows


def macho_architecture(data):
    """从受完整SHA守卫的实际Mach-O64可执行输出取得精确CPU二元组，不猜测宿主架构。"""
    need(type(data) is bytes and len(data) >= 32 and data[:4] == b'\xcf\xfa\xed\xfe',
         'Observed little-endian Mach-O64 linked executable header')
    cpu, subtype, kind, commands, command_bytes = struct.unpack_from('<IIIII', data, 4)
    need(kind == 2 and command_bytes <= len(data) - 32 and commands <= command_bytes // 8,
         'Bounded executable load-command area')
    return dict(cpu_type=cpu, cpu_subtype=subtype)


def parse_archive(data, architecture):
    """解析普通ar及当前Darwin universal外壳，逐成员散列payload；不提取或执行任何内容。

    支持BSD #1长名及常规短名；薄archive、GNU名表等未验证格式明确拒绝。
    Fat只接受与实际输出CPU二元组唯一精确相同的slice，不猜测兼容子类型或回退。
    """
    need(type(data) is bytes and 8 <= len(data) <= 256 << 20, 'Bounded ordinary archive bytes')
    need(type(architecture) is dict and set(architecture) == {'cpu_type', 'cpu_subtype'} and
         all(type(value) is int and 0 <= value < 1 << 32 for value in architecture.values()),
         'Explicit linked-output architecture')
    start, length, slices = 0, len(data), []
    magic = data[:4]
    if magic in (b'\xca\xfe\xba\xbe', b'\xca\xfe\xba\xbf'):
        count, = struct.unpack_from('>I', data, 4)
        width = 20 if magic[-1] == 0xbe else 32
        table_end = 8 + count * width
        need(0 < count <= 64 and table_end <= len(data), 'Bounded complete universal archive table')
        seen = set()
        for index in range(count):
            offset = 8 + index * width
            if width == 20:
                cpu, subtype, begin, size, alignment = struct.unpack_from('>IIIII', data, offset)
            else:
                cpu, subtype, begin, size, alignment, reserved = struct.unpack_from('>IIQQII', data, offset)
                need(reserved == 0, 'Zero reserved universal64 field')
            need((cpu, subtype) not in seen, 'Unique universal architecture entries')
            seen.add((cpu, subtype))
            need(alignment <= (31 if width == 20 else 63) and begin >= table_end and size >= 8 and
                 begin <= len(data) and size <= len(data) - begin and begin % (1 << alignment) == 0,
                 'Aligned bounded universal archive slice')
            slices.append(dict(cpu_type=cpu, cpu_subtype=subtype, offset=begin, bytes=size, alignment=alignment))
        ranges = sorted((row['offset'], row['offset'] + row['bytes']) for row in slices)
        need(all(left[1] <= right[0] for left, right in zip(ranges, ranges[1:])),
             'Nonoverlapping universal archive slices')
        selected = [row for row in slices if (row['cpu_type'], row['cpu_subtype']) ==
                    (architecture['cpu_type'], architecture['cpu_subtype'])]
        need(len(selected) == 1, 'Exactly one archive slice matches linked-output CPU and subtype')
        start, length = selected[0]['offset'], selected[0]['bytes']
    raw = memoryview(data)[start:start + length]
    need(raw[:8] == b'!<arch>\n', 'Supported regular ar archive, not thin or unknown format')
    position, members = 8, []
    metadata_names = {'__.SYMDEF', '__.SYMDEF SORTED', '__.SYMDEF_64', '__.SYMDEF_64 SORTED'}
    while position < len(raw):
        need(len(members) < 100000 and len(raw) - position >= 60, 'Bounded complete archive member header')
        header = bytes(raw[position:position + 60])
        need(header[58:60] == b'`\n', 'Archive member header terminator')
        size_field = header[48:58].rstrip(b' ')
        need(size_field and all(48 <= value <= 57 for value in size_field), 'Decimal archive member byte count')
        size = int(size_field)
        begin = position + 60
        need(size <= len(raw) - begin, 'Complete bounded archive member storage')
        raw_name = header[:16].rstrip(b' ')
        need(raw_name and not raw_name.startswith(b' ') and b'\0' not in raw_name,
             'Nonempty archive header name')
        name_bytes, name_size = raw_name, 0
        if raw_name.startswith(b'#1/'):
            digits = raw_name[3:]
            need(digits and all(48 <= value <= 57 for value in digits), 'Decimal BSD archive name length')
            name_size = int(digits)
            need(0 < name_size <= min(size, 65535), 'Bounded BSD archive name storage')
            name_bytes = bytes(raw[begin:begin + name_size]).rstrip(b'\0')
        else:
            need(not raw_name.startswith((b'/', b'#')) and b' ' not in raw_name,
                 'Verified short archive name, not GNU name table or unknown extension')
            if name_bytes.endswith(b'/'):
                name_bytes = name_bytes[:-1]
        need(name_bytes and not any(value in name_bytes for value in (b'\0', b'\r', b'\n')),
             'Ordinary complete archive member name')
        name = name_bytes.decode('utf-8')
        payload_offset, payload_bytes = begin + name_size, size - name_size
        members.append(dict(name=name, kind='symbol_table' if name in metadata_names else 'member',
                            header_offset=start + position, header_sha256=hashlib.sha256(header).hexdigest(),
                            stored_bytes=size, name_storage_bytes=name_size,
                            payload_offset=start + payload_offset, payload_bytes=payload_bytes,
                            payload_sha256=hashlib.sha256(raw[payload_offset:payload_offset + payload_bytes]).hexdigest()))
        position = begin + size
        if position % 2:
            need(position < len(raw) and raw[position] == 10, 'Complete newline archive alignment padding')
            position += 1
    need(members and position == len(raw), 'Complete nonempty archive member traversal')
    return dict(container='universal64' if magic == b'\xca\xfe\xba\xbf' else 'universal32' if slices else 'ar',
                architecture=architecture, slices=slices, selected_slice=dict(offset=start, bytes=length), members=members)


def snapshot(dep_info, expected_output, cwd, output, extras, trace=None, extra_outputs=()):
    cwd, dep_info = Path(cwd).resolve(), Path(dep_info).absolute()
    expected_output, output = Path(expected_output).absolute(), Path(output)
    need(not os.path.lexists(output), 'New immutable link snapshot directory only')
    # 不先resolve用户输出，既有悬空符号链接也不能作为一个新目录使用。
    output = output.absolute()
    source_identity = identity(dep_info)
    data = parser_bytes(dep_info, source_identity)
    need(len(data) == source_identity['bytes'] and hashlib.sha256(data).hexdigest() == source_identity['sha256'], 'Parsed dependency bytes vs original full SHA')
    cooutput_paths = [str(Path(p).absolute()) for p in extra_outputs]
    output_paths = [str(expected_output), *cooutput_paths]
    need(len(output_paths) == len(set(output_paths)), 'Distinct explicitly declared linked outputs')
    records = parse_dependency_info(data, len(output_paths))
    found = {str(absolute(cwd, row['value'])) for row in records if row['opcode'] == INPUT}
    missing = {str(absolute(cwd, row['value'])) for row in records if row['opcode'] == MISSING}
    declared_outputs = [str(absolute(cwd, row['value']).resolve()) for row in records if row['opcode'] == OUTPUT]
    expected_outputs = [str(Path(p).resolve()) for p in output_paths]
    need(len(set(declared_outputs)) == len(declared_outputs) and set(declared_outputs) == set(expected_outputs),
         'Actual dependency outputs vs exactly declared primary and cooutputs')
    need(not found & missing and not set(output_paths) & (found | missing),
         'Distinct link inputs/negative candidates/outputs')
    extra = {str(Path(p).absolute()) for p in extras} | {str(Path(__file__).resolve())}
    need(not extra & missing, 'Extra existing input cannot be a missing candidate')
    trace_report = None
    trace_paths = set()
    if trace is not None:
        trace = Path(trace).absolute()
        original_trace = identity(trace)
        trace_data = parser_bytes(trace, original_trace)
        need(len(trace_data) == original_trace['bytes'] and hashlib.sha256(trace_data).hexdigest() == original_trace['sha256'], 'Parsed trace bytes vs original full SHA')
        trace_rows = parse_trace(trace_data.decode('utf-8'), cwd)
        trace_paths = {row['archive'] if row['kind'] == 'archive_member' else row['path'] for row in trace_rows}
        need({str(Path(p).resolve()) for p in trace_paths} <= {str(Path(p).resolve()) for p in found}, 'Every traced file/archive must be a reported found input')
        trace_report = dict(path=str(trace), **original_trace, records=trace_rows)
    files = found | extra | trace_paths
    need(not files & set(output_paths), 'Linked output cannot be a requested input or extra input')
    output_nodes = [Path(p).stat() for p in output_paths]
    need(all(stat.S_ISREG(node.st_mode) for node in output_nodes), 'Ordinary original linked outputs')
    output_inodes = {(node.st_dev, node.st_ino) for node in output_nodes}
    need(len(output_inodes) == len(output_paths) == len(set(expected_outputs)), 'No alias between linked outputs')
    for path in files:
        node = Path(path).stat()
        need(str(Path(path).resolve()) not in expected_outputs and
             (node.st_dev, node.st_ino) not in output_inodes,
             'Linked output cannot alias any positive, extra or traced input')
    before = {name:identity(Path(name)) for name in sorted(files)}
    guarded_reported = {(before[name]['realpath'], before[name]['bytes'], before[name]['sha256']) for name in found}
    need(all((before[path]['realpath'], before[path]['bytes'], before[path]['sha256']) in guarded_reported
             for path in trace_paths),
         'Every traced alias must match a guarded reported input identity')
    negative = {name:absent(Path(name)) for name in sorted(missing)}
    artifact = identity(expected_output)
    cooutputs = {path:identity(path) for path in sorted(cooutput_paths)}
    role_expected = {**before, str(expected_output):artifact, **cooutputs}
    roles_before = {path:physical_identity(path) for path in sorted(role_expected)}
    need(all({key:value[key] for key in ('bytes','sha256','realpath')} == role_expected[path]
             for path,value in roles_before.items()), 'Role FD bytes match original complete identities')
    guarded_outputs = [roles_before[path] for path in output_paths]
    guarded_output_nodes = {(row['device'], row['inode']) for row in guarded_outputs}
    guarded_input_nodes = {(roles_before[path]['device'], roles_before[path]['inode']) for path in files}
    need(len(guarded_output_nodes) == len(output_paths) and not guarded_input_nodes & guarded_output_nodes and
         {row['realpath'] for row in guarded_outputs} == set(expected_outputs),
         'Guarded actual FD roles keep inputs, primary and cooutputs distinct')
    archives, selected_members = {}, []
    archive_paths = ({path for path in found if Path(path).suffix == '.a'} |
                     {row['archive'] for row in trace_rows if row['kind'] == 'archive_member'}) if trace_report else set()
    if archive_paths:
        architecture = macho_architecture(parser_bytes(expected_output, artifact, maximum=256 << 20))
        for path in sorted(archive_paths):
            parsed = parse_archive(parser_bytes(path, before[path], maximum=256 << 20), architecture)
            archives[path] = dict(identity=before[path], **parsed)
        for index, row in enumerate(trace_rows):
            if row['kind'] != 'archive_member':
                continue
            path = row['archive']
            matches = [member for member in archives[path]['members']
                       if member['kind'] == 'member' and member['name'] == row['member']]
            need(len(matches) == 1 and matches[0]['payload_bytes'] > 0,
                 'Traced archive member uniquely matches a nonempty independently parsed payload')
            selected_members.append(dict(trace_record_index=index, archive=path, **matches[0]))
    after = {name:identity(Path(name)) for name in sorted(files)}
    negative_after = {name:absent(Path(name)) for name in sorted(missing)}
    need(before == after and negative == negative_after, 'Found and negative link inputs changed during snapshot')
    need(identity(dep_info) == source_identity and identity(expected_output) == artifact, 'Dependency record or linked artifact changed')
    need({path:identity(path) for path in sorted(cooutput_paths)} == cooutputs, 'Declared cooutputs changed')
    if trace is not None:
        need(identity(trace) == original_trace, 'Original link trace changed during snapshot')
    roles_after = {path:physical_identity(path) for path in sorted(role_expected)}
    need(roles_before == roles_after, 'Guarded actual FD roles changed during snapshot')
    report = dict(schema='apple-ld-reported-input-snapshot-v2', passed=True, cwd=str(cwd),
        dependency_info=dict(path=str(dep_info), **source_identity), records=records, input_files=before,
        negative_inputs=negative, linked_output=dict(path=str(expected_output), **artifact),
        linked_cooutputs=cooutputs,
        guarded_file_roles=dict(before=roles_before, after=roles_after, physical_roles_verified=True),
        linker_version=records[0]['value'], found_records=sum(row['opcode'] == INPUT for row in records),
        explicit_extra_inputs=sorted(extra), input_bytes_stable_during_snapshot=True,
        archive_member_trace=trace_report, archive_member_trace_verified=trace is not None,
        archive_member_payloads=dict(archives=archives, selected_members=selected_members),
        archive_member_payloads_independently_parsed=bool(archives),
        traced_input_aliases=sorted(trace_paths - found),
        inputs_guarded_before_actual_relink=False, complete_linker_toolchain_closure=False,
        runtime_image_or_model_or_GPU_validation=False)
    output.mkdir()
    save(output / 'SNAPSHOT.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency-info', type=Path, required=True)
    parser.add_argument('--expected-output', type=Path, required=True)
    parser.add_argument('--cwd', type=Path, required=True)
    parser.add_argument('--extra-input', type=Path, action='append', default=[])
    parser.add_argument('--extra-output', type=Path, action='append', default=[],
                        help='事先明确的其他ld输出，如链接图；不允许未声明输出或输入/输出别名')
    parser.add_argument('--trace', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = snapshot(args.dependency_info, args.expected_output, args.cwd, args.output, args.extra_input, args.trace,
                      args.extra_output)
    print(json.dumps(dict(passed=True, found_records=result['found_records'],
                         input_files=len(result['input_files']), negative_candidates=len(result['negative_inputs']))))
