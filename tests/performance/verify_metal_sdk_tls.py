"""无模型SDK/TLS最小复现的独立读者，直接核验本轮六个原Popen。

不导入producer，不调用SDK。源/单TU/链接/SDK/双构建及语义原字节
均联接两遍全输入SHA；reader退出0不代表SAN通过。
本探针通过不能关闭Tiny/Qwen真实模型的SAN发布门。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import stat
import sys
import time
import types

HERE = Path(__file__).absolute()
WORKSPACE = Path(os.environ.get('KS_REFERENCE_WORKSPACE') or Path(__file__).resolve().parents[2]).resolve()
BASE = WORKSPACE / '.reference-artifacts'
SOURCE = BASE/'worktrees/engine-metal-sdk-tls-probe'
BUILDS = dict(release=SOURCE/'build-metal-sdk-tls-release-v1', sanitizer=SOURCE/'build-metal-sdk-tls-asan-v1')
REVISION = 'de79d57601e55b5e0725a52a02c49e8d18f7ad21'
CAPTURE = BASE/'gpu-p0-current/metal-sdk-tls-v1'
FINAL_PINS = dict(revision=REVISION, pids=[65892,65897,65900,65903,65917,65929], exits=[0,0,0,0,86,86],
    checker_pid=65876, collector_SHA='9bdf56f103e5ae0a83d4dcb2f233fd04509a92cfbad2200dbb821f9639e63fff',
    tool=dict(session=60454,start_chunk='d6ef45',terminal_chunk='93d95f',actual_exit=1,
              source='parent-reported tool terminal; not independently recovered by reader'),
    build_tool=dict(session=27871,start_chunk='f218d8',terminal_chunk='a5b3cf',actual_exit=0,
              pids=[65100,65400,65416,65420,65732,65777],exits=[0]*6,
              source='parent-reported tool terminal; not independently recovered by reader'))
FORMAL_READY = True
HELPER = SOURCE / 'tests/performance/verify_tiny_chunk_cli.py'
HELPER_SHA = '074e44c46d877c114942d75bf70bf155273daf9149eb0c722a5f4926257ba5bf'
CASES = [(role, count) for role in ('release','sanitizer') for count in (0,1,16)]
ROOT_FILES = {'controller.json','diagnostic-environment.json','inputs-before.json','inputs-after.json',
    'native-artifacts-before.json','native-artifacts-after.json','native-terminals.json',
    'prelaunch-checks.json','semantic-output-identities.json'}
RUNTIME_FILES = ['llvm23-sanitizer-runtime/'+name for name in
    ('libclang_rt.asan_osx_dynamic.dylib','profile.txt','runtime.sha256','imports.txt')]
RUNTIME_ORIGINAL = '/opt/llvm/23.1.5/lib/clang/23/lib/darwin/libclang_rt.asan_osx_dynamic.dylib'
SYMBOLS = ('std::generic_category', '__cxa_throw', '__cxa_current_exception_type',
           '_Unwind_Resume', '__asan_init', '__ubsan_handle_type_mismatch_v1')
PROVIDERS = ('/opt/llvm/23.1.5/lib/c++/libc++.1.0.dylib',
             '/opt/llvm/23.1.5/lib/c++/libc++abi.1.0.dylib',
             '/opt/llvm/23.1.5/lib/unwind/libunwind.1.0.dylib')
SAN_ENV = dict(ASAN_OPTIONS='halt_on_error=1:abort_on_error=0:detect_leaks=1',
               LSAN_OPTIONS='exitcode=86', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1',
               MTL_DEBUG_LAYER='1', MTL_SHADER_VALIDATION='1')
RELEASE_ENV = dict(MTL_DEBUG_LAYER='1', MTL_SHADER_VALIDATION='1')
LIMITS = dict(model=False, shader=False, performance=False, driver_recovery=False,
              full_compile_runtime_closure=False, SDK_objects_destroyed_proven=False,
              TLS_destroyed_proven=False, whole_model_SAN_gate_closed=False,
              host_call_counts_are_SDK_interposition=False)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def exact(actual, expected, message='typed equality'):
    need(type(actual) is type(expected), message+' type')
    if type(expected) is dict:
        need(actual.keys() == expected.keys(), message+' keys')
        for key in expected:
            exact(actual[key], expected[key], message+'/'+key)
    elif type(expected) in (list, tuple):
        need(len(actual) == len(expected), message+' length')
        for left, right in zip(actual, expected, strict=True):
            exact(left, right, message)
    else:
        need(actual == expected, message)


def uint(value, minimum=0):
    need(type(value) is int and minimum <= value < 1 << 64, 'strict unsigned integer')
    return value


def decimal(text):
    need(type(text) is str and re.fullmatch(r'0|[1-9][0-9]*', text), 'canonical decimal')
    return uint(int(text))


def decode(raw):
    """本批stdout记录只有整数；拒绝重复key、float、NaN和bool数值别名。"""
    need(type(raw) is bytes, 'owned JSON bytes')
    def pairs(rows):
        doc = {}
        for key, value in rows:
            need(key not in doc, 'duplicate JSON key')
            doc[key] = value
        return doc
    def bad(text):
        raise ValueError('nonintegral JSON number '+text)
    def integer(text):
        need(text != '-0', 'negative zero')
        return int(text)
    return json.loads(raw.decode('utf-8'), object_pairs_hook=pairs,
                      parse_int=integer, parse_float=bad, parse_constant=bad)


def canonical_path(text):
    need(type(text) is str and text.startswith('/') and '\0' not in text,
         'absolute provider path')
    need(str(Path(text)) == text and '..' not in Path(text).parts,
         'canonical provider spelling')
    return text


def stdout_record(raw, *, pid, submissions):
    """完整64B必须来自每个sdk-tls-bytes行，不以verified_bytes或预期tag代替。"""
    uint(pid, 1); uint(submissions)
    need(submissions in (0, 1, 16), 'declared 0/1/16 submissions')
    need(type(raw) is bytes and raw.endswith(b'\n') and b'\r' not in raw, 'complete stdout lines')
    lines = raw.decode('utf-8').splitlines()
    payloads, json_rows, footers = [], [], []
    for index, line in enumerate(lines):
        if line.startswith('sdk-tls-bytes\t'):
            fields = line.split('\t')
            need(len(fields) == 3, 'exact readback TSV columns')
            exact(decimal(fields[1]), len(payloads), 'sequential readback index')
            need(re.fullmatch('[0-9a-f]{128}', fields[2]) is not None, '64 actual bytes in lowercase hex')
            payload = bytes.fromhex(fields[2])
            exact(payload, bytes([len(payloads)+1])*64, 'all 64 actual fill bytes')
            payloads.append(payload)
        elif line.startswith('{'):
            json_rows.append((index, decode(line.encode())))
        else:
            # 固定Boost.UT 2.3.1的完整成功行；不泛化忽略尾随文字或ANSI。
            match = re.fullmatch(r"(?:\x1b\[32m)?Suite '(global|SDK only blit lifetime)': all tests passed(?:\x1b\[0m)? \(([0-9]+) asserts in ([0-9]+) tests\)", line)
            need(match is not None, 'only fixed successful BoostUT summary lines')
            footers.append((index, match[1], decimal(match[2]), decimal(match[3])))
    exact(len(json_rows), 1, 'one complete probe JSON')
    json_index, doc = json_rows[0]
    exact(len(payloads), submissions, 'one full readback per command')
    need(all(line.startswith('sdk-tls-bytes\t') for line in lines[:submissions]), 'readbacks before summary')
    expected = dict(schema='metal-sdk-tls-probe-v1', pid=pid, submissions=submissions,
                    commits=submissions, waits=submissions, verified_bytes=submissions*64,
                    registry_id=doc.get('registry_id') if type(doc) is dict else None,
                    owned_references_released_before_after=True, model=False, shader=False,
                    engine_core_linked=False, engine_metal_linked=False)
    exact(doc, expected, 'direct new schema')
    uint(doc['registry_id'], 1 if submissions else 0)
    if submissions == 0:
        exact(doc['registry_id'], 0, 'no Device in zero mode')
        exact(footers, [(1, 'global', 0, 0)], 'zero mode has only empty global destructor summary')
        exact(json_index, 0)
    else:
        exact(sorted((name, asserts, tests) for _, name, asserts, tests in footers),
              [('SDK only blit lifetime', 5+6*submissions, 1), ('global', 0, 0)], 'fixed complete suite totals')
        exact(json_index, submissions, 'C stdio manifest precedes buffered Boost cout summaries')
        need(all(index > json_index for index, *_ in footers), 'only fixed suite summaries after JSON')
    return dict(manifest=doc, actual_readback_bytes=sum(map(len, payloads)),
                full_payloads_hex=[row.hex() for row in payloads],
                declared_counts_are_host_calls=True, sdk_object_or_TLS_destruction_proven=False)


def runtime_records(raw, *, pid, submissions, sanitized, runtime=None):
    """两头各六行必须连续、顺序固定；逐command真实SDKstatus4/code0在两phase之间。"""
    uint(pid, 1); uint(submissions)
    need(submissions in (0, 1, 16) and type(sanitized) is bool and type(raw) is bytes, 'typed runtime inputs')
    if sanitized:
        canonical_path(runtime)
        need(Path(runtime).name == 'libclang_rt.asan_osx_dynamic.dylib', 'explicit build-local ASan runtime')
    lines = raw.decode('utf-8', errors='strict').splitlines()
    records, commands, command_lines, sdk = [], [], [], []
    cursor = 0
    while cursor < len(lines):
        line = lines[cursor]
        if line.startswith('sdk-tls-runtime\t'):
            fields = line.split('\t')
            need(len(fields) == 4 and len(records) < 2, 'exact two runtime heads')
            exact(fields[1], ('before', 'after')[len(records)])
            exact(decimal(fields[2]), pid); exact(decimal(fields[3]), 230105)
            symbols = []
            for offset, name in enumerate(SYMBOLS, 1):
                need(cursor+offset < len(lines), 'complete six runtime rows')
                row = lines[cursor+offset].split('\t')
                need(len(row) == 5, 'exact runtime symbol TSV columns')
                exact(row[:3], ['sdk-tls-symbol', name, 'direct' if offset == 1 else 'RTLD_DEFAULT'])
                address, image = row[3:]
                if offset >= 5 and not sanitized:
                    exact([address, image], ['null', 'null'])
                else:
                    need(re.fullmatch('0x[0-9a-fA-F]+', address) is not None and int(address, 16) > 0,
                         'actual nonzero symbol address')
                    canonical_path(image)
                    allowed = {PROVIDERS[0] if offset == 1 else PROVIDERS[2] if offset == 4 else PROVIDERS[1]}
                    if sanitized and offset >= 5:
                        allowed = {runtime}
                    elif sanitized and offset == 2:
                        allowed.add(runtime)
                    need(image in allowed, 'actual private provider/'+name)
                symbols.append(dict(symbol=name, lookup=row[2], address=address, image=image))
            records.append(dict(phase=fields[1], line=cursor, symbols=symbols))
            cursor += 7
            continue
        if line.startswith('sdk-tls-command\t'):
            row = line.split('\t')
            need(len(row) == 4, 'exact command TSV columns')
            exact([decimal(field) for field in row[1:]], [len(commands), 4, 0], 'ordered original SDK status/code')
            commands.append(dict(index=len(commands), status=4, code=0)); command_lines.append(cursor)
        elif line.startswith('sdk-tls-'):
            raise ValueError('orphan or unknown protocol line')
        elif 'Metal API Validation Enabled' in line or 'Metal GPU Validation Enabled' in line:
            match = re.fullmatch(r'.*\[([0-9]+):[0-9]+\] Metal (API Validation Enabled|GPU Validation Enabled)', line)
            need(match is not None and decimal(match[1]) == pid, 'actual validation PID')
            sdk.append(dict(line=cursor, message=match[2]))
        cursor += 1
    exact([row['phase'] for row in records], ['before', 'after'])
    exact(records[0]['line'], 0, 'before runtime starts stderr')
    exact(records[0]['symbols'], records[1]['symbols'], 'stable actual symbol bindings')
    exact(len(commands), submissions, 'exact original SDK commands')
    need(all(records[0]['line']+6 < index < records[1]['line'] for index in command_lines),
         'commands within actual phases')
    need(all(6 < row['line'] < records[1]['line'] for row in sdk), 'validation messages within phases')
    return dict(records=records, commands=commands, actual_validation_messages=sdk,
                API_validation_observed=any(row['message'] == 'API Validation Enabled' for row in sdk),
                GPU_validation_observed=any(row['message'] == 'GPU Validation Enabled' for row in sdk),
                GPU_validation_message_required=False, all_symbol_callsite_bindings_proven=False)


def diagnostics(raw):
    """LSan的AddressSanitizer摘要不算内存访问错误；保留实际默认/未知来源抑制行。"""
    need(type(raw) is bytes, 'owned original stderr')
    text = raw.decode('utf-8')
    blocks = [dict(kind=kind.lower(), bytes=int(size), allocations=int(number)) for kind, size, number in re.findall(
        r'^(Direct|Indirect) leak of ([0-9]+) byte\(s\) in ([0-9]+) object\(s\) allocated from:$', text, re.M)]
    summaries = [dict(bytes=int(size), allocations=int(number)) for size, number in re.findall(
        r'^SUMMARY: (?:AddressSanitizer|LeakSanitizer): ([0-9]+) byte\(s\) leaked in ([0-9]+) allocation\(s\)\.$', text, re.M)]
    if blocks or summaries or 'LeakSanitizer: detected memory leaks' in text:
        need(bool(blocks), 'leak summary has original allocation blocks')
        exact(summaries, [dict(bytes=sum(row['bytes'] for row in blocks),
                              allocations=sum(row['allocations'] for row in blocks))], 'complete leak block totals')
    nonleak = [line for line in text.splitlines() if ('AddressSanitizer:' in line or 'AddressSanitizer:DEADLYSIGNAL' in line)
               and re.fullmatch(r'SUMMARY: AddressSanitizer: [0-9]+ byte\(s\) leaked in [0-9]+ allocation\(s\)\.', line) is None]
    ubsan = [line for line in text.splitlines() if 'runtime error:' in line or 'UndefinedBehaviorSanitizer:' in line]
    fatal = [line for line in text.splitlines() if any(marker in line for marker in
             ('LeakSanitizer has encountered', 'Sanitizer CHECK failed', 'ASan runtime does not come first',
              'incompatible ASan runtimes'))]
    unknown = [line for line in text.splitlines() if 'LeakSanitizer' in line
               and 'LeakSanitizer: detected memory leaks' not in line
               and line not in fatal
               and re.fullmatch(r'SUMMARY: LeakSanitizer: [0-9]+ byte\(s\) leaked in [0-9]+ allocation\(s\)\.', line) is None]
    issues = ([] if not blocks else ['LSan']) + ([] if not nonleak else ['ASan_nonleak'])
    if ubsan: issues.append('UBSan')
    if fatal: issues.append('sanitizer_infrastructure')
    if unknown: issues.append('unclassified_sanitizer_marker')
    suppressions = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line != 'Suppressions used:': continue
        need(index+1 < len(lines) and lines[index+1].split() == ['count', 'bytes', 'template'], 'suppression table header')
        rows = []
        for entry in lines[index+2:]:
            if not entry.strip() or set(entry.strip()) == {'-'}:
                if rows: break
                continue
            match = re.fullmatch(r'\s*([0-9]+)\s+([0-9]+)\s+(\S.*)', entry)
            if match is None: break
            rows.append(dict(count=int(match[1]), bytes=int(match[2]), template=match[3]))
        need(bool(rows), 'complete observed suppression rows'); suppressions.extend(rows)
    return dict(issues=issues, LSan_only=issues == ['LSan'], blocks=blocks, summaries=summaries,
                ASan_nonleak=nonleak, UBSan=ubsan, infrastructure=fatal, unknown_markers=unknown,
                observed_suppression_rows=suppressions, observed_suppression_origin='not established',
                producer_style_broad_markers=[label for label in ('ASan', 'LSan', 'UBSan')
                    if dict(ASan='AddressSanitizer', LSan='LeakSanitizer', UBSan='UndefinedBehaviorSanitizer')[label] in text],
                false_positive_claimed=False)


def review_case(stdout, stderr, *, pid, submissions, sanitized, actual_exit, environment, runtime=None):
    """完整原件可一致而SAN失败；不将reader退出0当作小组件或模型SAN通过。"""
    need(type(actual_exit) is int and -255 <= actual_exit <= 255, 'known original wait exit, not bool/None')
    exact(environment, SAN_ENV if sanitized else RELEASE_ENV, 'exact diagnostic environment subset')
    result = stdout_record(stdout, pid=pid, submissions=submissions)
    result['runtime'] = runtime_records(stderr, pid=pid, submissions=submissions, sanitized=sanitized, runtime=runtime)
    result['diagnostics'] = diagnostics(stderr)
    result.update(actual_exit=actual_exit, evidence_consistent=True,
                  successful_payload_and_status_evidence=True,
                  process_passed=actual_exit == 0,
                  probe_sanitizer_passed=sanitized and actual_exit == 0 and not result['diagnostics']['issues'],
                  whole_model_sanitizer_passed=False, reader_zero_means_SAN_passed=False, limits=LIMITS.copy())
    return result


def link_command(command, *, object_file, sanitized, runtime=None):
    """最终链接命令只允许一个本probe对象；无engine archive/着色器，不以JSON自报替代。"""
    need(type(command) is str and type(sanitized) is bool, 'typed link command')
    args = shlex.split(command)
    exact([arg for arg in args if arg.endswith('.o')], [object_file], 'one actual probe TU object')
    need(not any(re.search(r'^(?:-l|lib)?engine[_-](?:core|metal)(?:\.|$)',Path(arg).name)
                 or arg.endswith(('.a','.metallib','.metal')) for arg in args),
         'no engine archive, shader or extra static library')
    need(not any(arg.startswith('@') or arg in ('&&', ';', '|') for arg in args), 'direct transparent linker command')
    if sanitized:
        canonical_path(runtime)
        need(runtime in args and '-fsanitize=address,undefined' in args and '-fno-sanitize-link-runtime' in args,
             'actual build-local sanitizer link')
    else:
        need(not any('sanitize' in arg for arg in args), 'Release link without sanitizer')
    return dict(actual_single_object=True, engine_core_linked=False, engine_metal_linked=False,
                complete_compile_runtime_closure=False)


def fixed_io():
    """只执行固定独立reader拥有源码，不导入producer或可变pyc。"""
    stamp = lambda s: [s.st_dev,s.st_ino,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
    def parents():
        rows = []
        for path in reversed(HELPER.parents):
            info = path.lstat(); need(stat.S_ISDIR(info.st_mode), 'ordinary helper ancestors')
            rows.append((str(path),info.st_dev,info.st_ino,info.st_mode))
        return rows
    first, ancestry = HELPER.lstat(), parents()
    need(stat.S_ISREG(first.st_mode) and first.st_nlink == 1 and 0 < first.st_size < 1 << 20, 'bounded fixed helper')
    fd = os.open(HELPER,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
    raw, primary = bytearray(), None
    try:
        exact(stamp(os.fstat(fd)),stamp(first))
        while block := os.read(fd,65536):
            raw.extend(block); need(len(raw) <= first.st_size, 'helper grew')
        exact(len(raw),first.st_size); exact(stamp(os.fstat(fd)),stamp(first))
        exact(stamp(HELPER.lstat()),stamp(first)); exact(parents(),ancestry)
        exact(hashlib.sha256(raw).hexdigest(),HELPER_SHA,'fixed independent helper SHA')
    except BaseException as error:
        primary = error
    try: os.close(fd)
    except BaseException as error:
        if primary is None: primary = error
        else:
            try: primary.add_note('secondary helper close: '+repr(error))
            except BaseException: pass
    if primary is not None: raise primary
    helper = types.ModuleType('_owned_sdk_tls_independent_IO'); helper.__file__ = str(HELPER)
    exec(compile(bytes(raw),str(HELPER),'exec'),helper.__dict__)
    return helper,dict(bytes=len(raw),sha256=HELPER_SHA,stamp=stamp(first))


def new_reads(helper, io):
    class Reads(type(helper.new_reads(io))):
        def json(self, path): return decode(self.raw(path))
    return Reads()


def terminals(rows, checks, started):
    """未知终态在输出创建和全输入读取之前拒绝；不把超时当原wait成功。"""
    need(type(rows) is list and type(checks) is list, 'actual original terminal/check lists')
    exact(len(rows),6); exact(len(checks),6)
    last = 0
    for index, ((role,count),row,check) in enumerate(zip(CASES,rows,checks,strict=True)):
        name = role+'-'+str(count)
        need(type(row) is dict, 'typed original terminal')
        start,end = uint(row['start_ns'],1),uint(row['end_ns'],1)
        need(last < start < end < started, 'serial original jobs ended before independent audit')
        exact(row,dict(name=name,command=[str(BUILDS[role]/'engine-metal-sdk-tls-probe'),'--run',str(count)],
            pid=FINAL_PINS['pids'][index],actual_exit=FINAL_PINS['exits'][index],original_Popen_wait=True,
            original_wait_method='popen',start_ns=start,end_ns=end,SDK_validation_requested=True))
        exact(check,dict(name=name,rows=[],checker_pid=FINAL_PINS['checker_pid']))
        last = end


def inventory(reads, capture):
    """根及全部六子目录精确闭集，后续两遍SHA和语义结束再次核对同一目录身份。"""
    names = {role+'-'+str(count) for role,count in CASES}
    exact(reads.files(capture),ROOT_FILES|names,'complete final capture root')
    paths = {str(capture/name) for name in ROOT_FILES}
    for name in names:
        leaves = {'audit.json','command.json','native.json','stdout','stderr'}
        exact(reads.files(capture/name),leaves,'closed native subtree')
        paths.update(str(capture/name/leaf) for leaf in leaves)
    exact(len(paths),39)
    return paths


def compile_contract(rows, source, build, sanitized):
    need(type(rows) is list, 'actual compile DB')
    selected = [row for row in rows if 'engine-metal-sdk-tls-probe.dir' in Path(row['output']).parts]
    exact(len(selected),1,'one actual selected translation unit')
    row = selected[0]; obj = build/'tests/CMakeFiles/engine-metal-sdk-tls-probe.dir/metal/sdk_tls_probe.cpp.o'
    exact(row['directory'],str(build)); exact(row['file'],str(source/'tests/metal/sdk_tls_probe.cpp'))
    exact(row['output'],str(obj)); args = shlex.split(row['command'])
    exact(args[0],'/opt/llvm/23.1.5/bin/clang++')
    for flag in ('--no-default-config','-nostdinc++','-nostdlib++','-std=c++23','-ffp-contract=off',
                 '-fblocks','-DBOOST_UT_DISABLE_MODULE','-O3','-DNDEBUG','-Werror'):
        exact(args.count(flag),1,'actual private flag/'+flag)
    exact([arg for arg in args if arg.startswith('-fsanitize=')],['-fsanitize=address,undefined'] if sanitized else [])
    need(not any(arg.startswith(('@','-fno-sanitize','-fsanitize-ignorelist','-fsanitize-blacklist','-Ofast',
        '-ffast-math','-funsafe-math','-ffinite-math','-fno-signed-zeros','-fapprox-func','-freciprocal-math'))
        or 'KS_TEST_' in arg for arg in args),'no sanitizer exemptions/unsafe flags/observer')
    for path in (source/'tests/vendor/boost-ut/include',build/'dependencies/metal-cpp-nil-safe',
                 Path('/opt/llvm/23.1.5/include/c++/v1')):
        exact(sum(arg == '-isystem' and args[i+1] == str(path) for i,arg in enumerate(args[:-1])),1)
    for flag,wanted in (('-c',row['file']),('-arch','arm64'),('-isysroot',
        '/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.2.sdk')):
        exact(args.count(flag),1); exact(args[args.index(flag)+1],wanted)
    exact(args.count('-o'),1); out = Path(args[args.index('-o')+1]); exact(out if out.is_absolute() else build/out,obj)
    return str(obj)


def build_contract(reads, source, build, sanitized, io):
    V = io.V; cache = reads.raw(build/'CMakeCache.txt').decode().splitlines(); V.compiler_cache(cache)
    values = dict(ENGINE_SANITIZERS='BOOL='+('ON' if sanitized else 'OFF'),CMAKE_BUILD_TYPE='STRING=Release',
        KS_ENABLE_LIBCXX_EXPERIMENTAL='BOOL=OFF',ENGINE_ENABLE_METAL_MATVEC='BOOL=ON',
        ENGINE_ENABLE_MUSE_RUNTIME='BOOL=OFF',CMAKE_HOME_DIRECTORY='INTERNAL='+str(source),
        KS_LLVM_PROFILE='INTERNAL='+V.LLVM_PROFILE,KS_METAL_CPP_ROOT='PATH='+str(V.SDK_INPUT),
        KS_METAL_CPP_COMPATIBILITY='INTERNAL=nil-safe-sharedptr-v2',CMAKE_OSX_ARCHITECTURES='STRING=arm64',
        CMAKE_OSX_DEPLOYMENT_TARGET='STRING=27.0',CMAKE_OSX_SYSROOT=
        'PATH=/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.2.sdk')
    for key,value in values.items(): V.require_cache_line(cache,key+':'+value)
    obj = compile_contract(reads.json(build/'compile_commands.json'),source,build,sanitized)
    ninja = reads.raw(build/'build.ninja').decode(); rules = reads.raw(build/'CMakeFiles/rules.ninja').decode()
    blocks = re.findall(r'^build engine-metal-sdk-tls-probe: [^\n]*\n(?:  [^\n]*\n)*',ninja,re.M)
    exact(len(blocks),1); block = blocks[0]
    dependencies = shlex.split(block.splitlines()[0].split(': ',1)[1])[1:]
    expected_deps = [str(Path(obj).relative_to(build))] + (['|',RUNTIME_FILES[0]] if sanitized else [])
    exact(dependencies,expected_deps,'single object and explicit runtime link dependencies')
    def value(key):
        found = re.findall(r'^  '+key+r' = (.*)$',block,re.M); exact(len(found),1); return found[0]
    flags,libraries = shlex.split(value('LINK_FLAGS')),shlex.split(value('LINK_LIBRARIES'))
    exact([libraries[i+1] for i,arg in enumerate(libraries[:-1]) if arg == '-framework'],
          ['Foundation','CoreFoundation','Metal'])
    runtime = str(build/RUNTIME_FILES[0]) if sanitized else None
    actual_libs = {str(build/arg) if arg == RUNTIME_FILES[0] else arg for arg in libraries if arg.endswith('.dylib')}
    wanted_libs = {'/opt/llvm/23.1.5/lib/c++/libc++.dylib','/opt/llvm/23.1.5/lib/c++/libc++abi.dylib',
                   '/opt/llvm/23.1.5/lib/unwind/libunwind.dylib'} | ({runtime} if sanitized else set())
    exact(actual_libs,wanted_libs,'only exact private C++ and own sanitizer runtime/frameworks')
    arguments = [str(build/arg) if arg == RUNTIME_FILES[0] else arg for arg in flags+libraries]
    link_command(shlex.join(['clang++',obj]+arguments),object_file=obj,sanitized=sanitized,runtime=runtime)
    rule = re.findall(r'^rule CXX_EXECUTABLE_LINKER__engine-metal-sdk-tls-probe_Release\n(?:  [^\n]*\n)*',rules,re.M)
    exact(len(rule),1); need('/opt/llvm/23.1.5/bin/clang++ --no-default-config' in rule[0],'actual private linker rule')
    need(not os.path.lexists(build/'matvec.air') and not os.path.lexists(build/'matvec.metallib'),'no generated shader')
    reads.files(build)
    return obj,dict(single_TU=True,engine_core_linked=False,engine_metal_linked=False,model=False,shader=False)


def producer_case(result):
    """将原始重算结果逐字段核对producer报告，不执行其parser/验收逻辑。"""
    finding = result['diagnostics']; runtime = result['runtime']; doc = result['manifest']
    symbols = {row['phase']:[dict(name=s['symbol'],lookup=s['lookup'],address=s['address'],image=s['image'])
                            for s in row['symbols']] for row in runtime['records']}
    return dict(actual_original_exit=result['actual_exit'],
        sanitizer=dict(issues=finding['issues'],leak_blocks=finding['blocks'],leak_summaries=finding['summaries'],
                       custom_suppressions=False,leak_detection_disabled=False),
        observations=dict(manifest=doc,complete_readback_arrays=doc['submissions'],
                          complete_readback_bytes=result['actual_readback_bytes']),observation_error=None,
        providers=dict(phases=['before','after'],symbols=symbols,
            commands=[[row['index'],row['status'],row['code']] for row in runtime['commands']],
            API_validation_log_count=sum(row['message']=='API Validation Enabled' for row in runtime['actual_validation_messages']),
            GPU_validation_log_count=sum(row['message']=='GPU Validation Enabled' for row in runtime['actual_validation_messages']),
            all_symbol_relocations_proven=False,SDK_background_TLS_destroyed=False),provider_error=None,
        sanitizer_passed=result['actual_exit']==0 and not finding['issues'])


def review_outputs(reads, rows, environments):
    audits, original = {}, {}
    for (role,count),row in zip(CASES,rows,strict=True):
        name = role+'-'+str(count); home = CAPTURE/name
        exact(reads.json(home/'native.json'),row); exact(reads.json(home/'command.json'),row['command'])
        result = review_case(reads.raw(home/'stdout'),reads.raw(home/'stderr'),pid=row['pid'],submissions=count,
            sanitized=role=='sanitizer',actual_exit=row['actual_exit'],environment=environments[role],
            runtime=str(BUILDS[role]/RUNTIME_FILES[0]) if role=='sanitizer' else None)
        sdk = result['runtime']['actual_validation_messages']
        exact(sum(item['message']=='API Validation Enabled' for item in sdk),0 if count==0 else 1)
        need(sum(item['message']=='GPU Validation Enabled' for item in sdk) in ((0,) if count==0 else (0,1)),
             'zero no SDK startup; nonzero blit optional GPU layer startup')
        original[name] = producer_case(result)
        exact(reads.json(home/'audit.json'),original[name],'same-owned original case versus independent raw parse')
        audits[name] = result
    return audits,original


def artifact_guards(reads, table):
    inside = lambda p:any(Path(p).is_relative_to(CAPTURE/(r+'-'+str(n))) for r,n in CASES)
    ancestry = {p:[dev,ino,mode] for p,dev,ino,mode in reads.directories[str(CAPTURE)]['parents']}
    ancestry[str(CAPTURE)] = reads.directories[str(CAPTURE)]['stamp'][:3]
    snap = dict(files={p:i for p,i in table.items() if inside(p)},
        directories={p:dict(stamp=i['stamp'],names=i['names']) for p,i in reads.directories.items() if inside(p)},
        ancestry=ancestry,links={})
    exact(len(snap['files']),30); exact(len(snap['directories']),6)
    for phase in ('before','after'):
        exact(reads.json(CAPTURE/('native-artifacts-'+phase+'.json')),snap,'original complete native snapshot/'+phase)
    semantic = reads.json(CAPTURE/'semantic-output-identities.json')
    exact(set(semantic),{str(CAPTURE/(r+'-'+str(n))/leaf) for r,n in CASES for leaf in ('stdout','stderr')})
    for p,i in semantic.items(): exact(reads.identities[p],i); exact(table[p],i)
    return dict(files=30,bytes=sum(i['bytes'] for i in snap['files'].values()),directories=6,semantic_identities=12)


def controller(doc, contracts, sdk, cases):
    passed = all(row['sanitizer_passed'] for row in cases.values())
    exact(doc,dict(schema='metal-sdk-tls-capture-v1',source=str(SOURCE),revision=REVISION,
        builds={r:str(b) for r,b in BUILDS.items()},contracts=contracts,SDK_provenance=sdk,input_guard=True,
        output_guard=True,evidence_consistent=True,strict_all_cases_SAN_passed=passed,cases=cases,
        primary_error=None,primary_notes=[],independent_review=False,model_SAN_passed=False,
        SDK_false_positive_claimed=False,custom_suppressions=False,leak_detection_disabled=False,performance=False))
    return passed


def audit(options, executed):
    need(FORMAL_READY and FINAL_PINS is not None,'formal disabled until real batch pins')
    exact(str(Path(options.capture).absolute()),str(CAPTURE)); exact(options.revision,REVISION)
    helper,identity = fixed_io(); io = helper.fixed_io(); reads = new_reads(helper,io); started = time.monotonic_ns()
    rows = reads.json(CAPTURE/'native-terminals.json')
    terminals(rows,reads.json(CAPTURE/'prelaunch-checks.json'),started)
    with io.C.output_directory(options.report,(SOURCE,*BUILDS.values(),CAPTURE,HERE.parents[2])) as output:
        full_audit(executed,helper,identity,io,reads,rows,started,output)


def full_audit(executed,helper,helper_identity,io,reads,rows,started,output):
    C,V,T = io.C,io.V,io.T
    fixed = [(HERE,executed),(HELPER,helper_identity),(helper.HELPER,io._owned_identity),
        (io.HELPER,io.HELPER_IDENTITY),(V.HELPER,V.HELPER_IDENTITY),(T.HELPER,T.IO.executed_identity),
        (T.CLI_HELPER,C.executed_identity),(C.HELPER,C.HELPER_IDENTITY)]
    for p,i in fixed:
        reads.raw(p); exact(reads.identities[str(p)],i,'same-owned executed helper/source')
    reads.raw(HERE.with_name('test_metal_sdk_tls.py'))
    captured = inventory(reads,CAPTURE)
    original = reads.json(CAPTURE/'inputs-before.json')
    exact(reads.json(CAPTURE/'inputs-after.json'),original,'all original complete input identities')
    for p,i in original.items(): canonical_path(p); C.identity(i)
    reads.expected = dict(original)
    blobs = C.source_snapshot(SOURCE,REVISION); wanted = set(blobs)|set(PROVIDERS)|{RUNTIME_ORIGINAL}
    need(not any('/deepseek-vl2-tiny-intake/' in p or '/models--' in p or Path(p).suffix in ('.gguf','.safetensors')
                 for p in original),'no model access or model SHA')
    contracts,sdk = {},{}
    for role,build in BUILDS.items():
        with io.sdk_context(SOURCE,build):
            obj,contracts[role] = build_contract(reads,SOURCE,build,role=='sanitizer',io)
            sdk_files = V.sdk_inventory(reads); sdk[role] = V.sdk_contract(reads,original,sdk_files)
            wanted.update(sdk_files)
        wanted.add(obj)
        wanted.update(str(build/n) for n in ('engine-metal-sdk-tls-probe','CMakeCache.txt',
            'compile_commands.json','build.ninja','CMakeFiles/rules.ninja'))
    wanted.update(str(BUILDS['sanitizer']/n) for n in RUNTIME_FILES)
    exact(set(original),wanted,'exact selected source/single objects/build/SDK/runtime input closure scope')
    exact(original[str(SOURCE/'tests/performance/run_metal_sdk_tls.py')]['sha256'],FINAL_PINS['collector_SHA'])
    with io.sdk_context(SOURCE,BUILDS['sanitizer']):
        old = V.PROBE_BUILD
        try:
            V.PROBE_BUILD = BUILDS['sanitizer']; provenance = V.runtime_contract(reads,original)
        finally: V.PROBE_BUILD = old
    environments = reads.json(CAPTURE/'diagnostic-environment.json')
    exact(environments,dict(release=RELEASE_ENV,sanitizer=SAN_ENV))
    expected = dict(original)
    for p,i in reads.identities.items():
        if p in expected: exact(i,expected[p])
        expected[p] = i
    paths = set(expected)|captured; parents = T.full_parent_guards(paths); tables = []
    for phase in ('before','after'):
        current = {}; print('FULL_SHA',phase,'START',len(paths),flush=True)
        for p in sorted(paths):
            i = C.full_identity(p,blobs.get(p))
            if p in expected: exact(i,expected[p],'full bound input/'+p)
            current[p] = i
        io.semantic_snapshot(reads,current); reads.guard(); T.check_parent_guards(parents)
        output.publish('inputs-'+phase+'.json',current); tables.append(current)
        print('FULL_SHA',phase,'PASS',flush=True)
        if phase == 'before':
            reads.expected = current; expected = current
            cases,producer_cases = review_outputs(reads,rows,environments)
            whole = controller(reads.json(CAPTURE/'controller.json'),contracts,sdk,producer_cases)
            native = artifact_guards(reads,current)
    exact(tables[0],tables[1]); io.semantic_snapshot(reads,tables[1])
    exact(inventory(reads,CAPTURE),captured); reads.guard(); T.check_parent_guards(parents)
    controller(reads.json(CAPTURE/'controller.json'),contracts,sdk,producer_cases)
    report = dict(schema='metal-sdk-tls-independent-v1',evidence_consistent=True,
        strict_all_cases_SAN_passed=whole,whole_model_sanitizer_passed=False,reader_exit_zero_means_SAN_passed=False,
        source=str(SOURCE),revision=REVISION,builds={r:str(b) for r,b in BUILDS.items()},capture=str(CAPTURE),
        reader_source=executed,parent_reported_original_tool=FINAL_PINS['tool'],
        parent_reported_build_tool=FINAL_PINS['build_tool'],original_tool_independently_recovered=False,
        original_children=rows,full_inputs=dict(count=len(paths),bytes=sum(i['bytes'] for i in tables[0].values()),passes=2),
        original_input_count=len(original),native_inventory=native,contracts=contracts,SDK_provenance=sdk,
        runtime_provenance=provenance,cases=cases,complete_readback_arrays=sum(n for _,n in CASES),
        complete_readback_bytes=sum(n*64 for _,n in CASES),semantic_reads=reads.identities,
        no_custom_environment_suppressions=True,leak_detection_disabled=False,limits=LIMITS)
    output.publish(output.report.name,T.json_safe(report))
    output.publish('invocation.json',dict(pid=os.getpid(),optimize=sys.flags.optimize,start_ns=started,
        end_ns=time.monotonic_ns(),native_work_launched=False,evidence_consistent=True,strict_all_cases_SAN_passed=whole))
    print('EVIDENCE_CONSISTENT true; STRICT_ALL_CASES_SAN',str(whole).lower(),flush=True)


def cli(executed):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',required=True)
    parser.add_argument('--revision',required=True)
    parser.add_argument('--report',required=True)
    audit(parser.parse_args(),executed)


if __name__ == '__main__':
    helper,_ = fixed_io(); io = helper.fixed_io(); raw,i,_ = io.T.IO.owned(HERE)
    scope = dict(__file__=str(HERE),__name__='_owned_sdk_tls_reader')
    exec(compile(raw,str(HERE),'exec'),scope); scope['cli'](i)
