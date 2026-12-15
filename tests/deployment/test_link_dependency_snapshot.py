"""Apple ld记录的微型CPU反例；不调用链接器、不执行成员或新程序。"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import struct
import tempfile
import unittest
from unittest.mock import patch

import link_dependency_snapshot as link


ARM64 = dict(cpu_type=0x100000c, cpu_subtype=0)
X64 = dict(cpu_type=0x1000007, cpu_subtype=3)


def member(name, payload, extended=True):
    """构造有限微型ar成员，不执行或提取payload。"""
    raw_name = name.encode() if isinstance(name, str) else name
    if extended:
        stored = raw_name + payload
        label = b'#1/' + str(len(raw_name)).encode()
    else:
        stored = payload
        label = raw_name + b'/'
    header = label.ljust(16, b' ') + b'0'.ljust(12) + b'0'.ljust(6) + b'0'.ljust(6) + b'100644'.ljust(8)
    return header + str(len(stored)).encode().ljust(10) + b'`\n' + stored + (b'\n' if len(stored) % 2 else b'')


def archive(*members):
    return b'!<arch>\n' + b''.join(members)


def image(arch=ARM64):
    """只提供架构来源的微型Mach-O头，不是可执行程序。"""
    return struct.pack('<8I', 0xfeedfacf, arch['cpu_type'], arch['cpu_subtype'], 2, 0, 0, 0, 0) + b'CPU fixture'


def universal(rows, wide=False):
    """构造两种fat头，按四字节对齐每个合成slice。"""
    width = 32 if wide else 20
    result = bytearray(8 + len(rows) * width)
    struct.pack_into('>II', result, 0, 0xcafebabf if wide else 0xcafebabe, len(rows))
    for index, (arch, data) in enumerate(rows):
        result.extend(b'\0' * (-len(result) % 4))
        offset = len(result)
        result.extend(data)
        values = [arch['cpu_type'], arch['cpu_subtype'], offset, len(data), 2]
        struct.pack_into('>IIQQII' if wide else '>IIIII', result, 8 + index * width,
                         *(values + [0] if wide else values))
    return bytes(result)


class Controls(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='link-snapshot-cpu-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.object = self.root / 'input file.o'
        self.archive = self.root / '库 archive.a'
        self.alias = self.root / 'library-current.a'
        self.artifact = self.root / 'new output'
        for path in [self.object, self.archive, self.artifact]:
            path.write_bytes(b'ordinary CPU marker; not a compiled artifact')
        self.archive.write_bytes(archive(member('folder/member name.o', b'first binary\0payload'),
                                         member('另一个成员.o', b'\xffsecond payload')))
        self.artifact.write_bytes(image())
        self.alias.symlink_to(self.archive.name)
        self.missing = self.root / 'not found.tbd'
        self.dangling = self.root / 'dangling candidate.tbd'
        self.dangling.symlink_to('absent target.tbd')
        self.dep = self.root / 'linkdeps.dat'
        self.rows = [(0, '@(#)PROGRAM:ld PROJECT:ld-27106.1'), (16, self.object.name), (16, self.object.name),
                     (16, self.archive.name), (16, self.alias.name), (17, self.missing.name),
                     (17, self.dangling.name), (64, self.artifact.name)]
        self.dep.write_bytes(self.binary(self.rows))
        self.trace = self.root / 'trace.stdout'
        self.trace.write_text(self.object.name + '\n' + self.archive.name + '(folder/member name.o)\n' +
                              self.alias.name + '(另一个成员.o)\n')

    @staticmethod
    def binary(rows):
        return b''.join(bytes([opcode]) + value.encode() + b'\0' for opcode, value in rows)

    def run_snapshot(self, name, trace=None, extras=(), cooutputs=()):
        output = self.root / ('evidence-' + name)
        return output, lambda: link.snapshot(self.dep, self.artifact, self.root, output, extras, trace, cooutputs)

    def assert_no_success(self, output):
        self.assertFalse((output / 'SNAPSHOT.json').exists())
        self.assertFalse((output / 'FINAL.json').exists())

    def tearDown(self):
        evidence = os.environ.get('LINK_SNAPSHOT_CPU_EVIDENCE')
        if evidence is None:
            return
        target = Path(evidence) / self._testMethodName
        target.mkdir(parents=True)
        for source in self.root.glob('evidence-*'):
            if source.is_dir():
                shutil.copytree(source, target / source.name)

    def test_binary_opcodes_order_repeated_input_and_path_bytes(self):
        records = link.parse_dependency_info(self.dep.read_bytes())
        self.assertEqual([(row['opcode'], row['value']) for row in records], self.rows)
        self.assertEqual(sum(row['opcode'] == 16 for row in records), 4)
        self.assertEqual(records[3]['value'], '库 archive.a')

    def test_binary_truncation_header_output_and_unknown_opcode_rejected(self):
        valid = self.dep.read_bytes()
        bad = [b'', bytearray(valid), valid[:-1], valid + b'\x10unterminated', b'\x12unknown\0',
               b'\0\0', self.binary(self.rows[1:]), self.binary(self.rows[:-1]),
               self.binary([self.rows[0], self.rows[0], *self.rows[1:]]),
               self.binary([*self.rows, self.rows[-1]]),
               self.binary([self.rows[0], self.rows[5], self.rows[1], self.rows[-1]]),
               self.binary([(0, 'not the observed linker'), *self.rows[1:]]),
               self.binary([self.rows[0], (16, 'bad\npath'), self.rows[-1]]),
               valid.replace(self.object.name.encode(), b'\xff', 1)]
        for data in bad:
            with self.subTest(data=str(data)[:70]), self.assertRaises(ValueError):
                link.parse_dependency_info(data)

    def test_identity_alias_regular_types_and_wrong_opened_FD(self):
        result = link.identity(self.alias)
        self.assertEqual(result, dict(bytes=self.archive.stat().st_size,
                         sha256=hashlib.sha256(self.archive.read_bytes()).hexdigest(), realpath=str(self.archive)))
        fifo = self.root / 'fifo'
        os.mkfifo(fifo)
        model = self.root / 'not-a-model.gguf'
        model.write_bytes(b'tiny marker')
        for path in [fifo, self.root, model]:
            with self.subTest(path=path), patch.object(link.os, 'open') as opened, self.assertRaises(ValueError):
                link.identity(path)
            opened.assert_not_called()
        expected = link.identity(self.object)
        for function in [link.identity, lambda path: link.parser_bytes(path, expected)]:
            fd = os.open(self.archive, os.O_RDONLY)
            with patch.object(link.os, 'open', return_value=fd), self.assertRaises(ValueError):
                function(self.object)
            with self.assertRaises(OSError):
                os.fstat(fd)
        self.assertEqual(link.parser_bytes(self.object, expected), self.object.read_bytes())
        with self.assertRaises(ValueError):
            link.parser_bytes(self.object, {**expected, 'sha256': '0' * 64})
        original, original_read = self.object.read_bytes(), os.read
        for function in [link.identity, lambda path: link.parser_bytes(path, expected)]:
            reads = []
            def growing(fd, count):
                block = original_read(fd, count)
                reads.append(len(block))
                if len(reads) == 1:
                    with self.object.open('ab') as out:
                        out.write(b'growth')
                return block
            try:
                with patch.object(link.os, 'read', side_effect=growing), self.assertRaisesRegex(ValueError, 'grew'):
                    function(self.object)
                self.assertEqual(len(reads), 2)
            finally:
                self.object.write_bytes(original)

    def test_FD_input_write_or_replacement_during_hash_cannot_publish(self):
        original_read = os.read
        for mode in ['write', 'replace']:
            old = self.object.read_bytes()
            inode = self.object.stat().st_ino
            fired = []
            def read(fd, size):
                data = original_read(fd, size)
                if data and not fired and os.fstat(fd).st_ino == inode:
                    fired.append(True)
                    if mode == 'write':
                        self.object.write_bytes(b'changed')
                    else:
                        other = self.root / 'replacement'
                        other.write_bytes(old)
                        other.replace(self.object)
                return data
            output, run = self.run_snapshot('hash-' + mode)
            try:
                with self.subTest(mode=mode), patch.object(link.os, 'read', side_effect=read), self.assertRaises(ValueError):
                    run()
                self.assertTrue(fired)
                self.assert_no_success(output)
            finally:
                self.object.write_bytes(old)

    def test_missing_candidate_dangling_alias_and_error_identity(self):
        value = link.absent(self.missing)
        self.assertIs(value['lexists'], False)
        value = link.absent(self.dangling)
        self.assertIs(value['lexists'], True)
        self.assertEqual(value['target'], 'absent target.tbd')
        for path in [self.object, self.root, self.alias]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                link.absent(path)
        with patch.object(Path, 'stat', side_effect=PermissionError('synthetic permission failure')), self.assertRaises(PermissionError):
            link.absent(self.missing)

    def test_snapshot_full_records_trace_members_and_unassociated_trace(self):
        output, run = self.run_snapshot('plain')
        report = run()
        self.assertTrue(report['passed'])
        self.assertEqual(report['found_records'], 4)
        self.assertEqual(len(report['input_files']), 4)  # 三个词法输入加工具自身。
        self.assertFalse(report['archive_member_trace_verified'])
        self.assertFalse(report['archive_member_payloads_independently_parsed'])
        self.assertFalse(report['inputs_guarded_before_actual_relink'])
        self.assertFalse(report['complete_linker_toolchain_closure'])
        self.assertFalse(report['runtime_image_or_model_or_GPU_validation'])
        output, run = self.run_snapshot('trace', self.trace)
        report = run()
        self.assertTrue(report['archive_member_trace_verified'])
        self.assertTrue(report['archive_member_payloads_independently_parsed'])
        payloads = report['archive_member_payloads']
        self.assertEqual(len(payloads['archives']), 2)
        self.assertEqual([row['payload_sha256'] for row in payloads['selected_members']],
                         [hashlib.sha256(b'first binary\0payload').hexdigest(),
                          hashlib.sha256(b'\xffsecond payload').hexdigest()])
        rows = report['archive_member_trace']['records']
        self.assertEqual([row.get('member') for row in rows], [None, 'folder/member name.o', '另一个成员.o'])
        self.assertFalse((self.root / 'folder/member name.o').exists())
        for text in ['unreported archive.a(member.o)\n', 'unreported file.o\n', self.archive.name + '()\n', 'bad\0path\n']:
            self.trace.write_text(text)
            output, run = self.run_snapshot('bad-trace-' + str(len(list(self.root.glob('evidence-*')))), self.trace)
            with self.subTest(text=text), self.assertRaises(ValueError):
                run()
            self.assert_no_success(output)

    def test_wrong_output_association_and_output_alias_not_an_input(self):
        original = self.dep.read_bytes()
        bad_rows = [[*self.rows[:-1], (64, 'other output')],
                    [self.rows[0], (16, self.artifact.name), self.rows[-1]],
                    [self.rows[0], (16, self.object.name), (17, self.object.name), self.rows[-1]]]
        for i, rows in enumerate(bad_rows):
            self.dep.write_bytes(self.binary(rows))
            output, run = self.run_snapshot('bad-output-' + str(i))
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                run()
            self.assert_no_success(output)
        for kind in ['symlink', 'hardlink']:
            alias = self.root / ('output disguised as input-' + kind + '.o')
            if kind == 'symlink': alias.symlink_to(self.artifact.name)
            else: os.link(self.artifact, alias)
            self.dep.write_bytes(self.binary([self.rows[0], (16, alias.name), self.rows[-1]]))
            output, run = self.run_snapshot('bad-output-alias-' + kind)
            try:
                with self.subTest(alias=kind):
                    with self.assertRaises(ValueError):
                        run()
                    self.assert_no_success(output)
            finally:
                self.dep.write_bytes(original)
                alias.unlink()
        output, run = self.run_snapshot('output-as-extra', extras=[self.artifact])
        with self.assertRaises(ValueError):
            run()
        self.assert_no_success(output)

    def test_changed_positive_negative_output_and_source_records_reject(self):
        original_identity = link.identity
        modes = ['found', 'missing', 'dangling-target', 'dep-info', 'artifact']
        for mode in modes:
            original_object, original_dep = self.object.read_bytes(), self.dep.read_bytes()
            original_artifact = self.artifact.read_bytes()
            artifact_calls, source_calls, fired = [], [], []
            def identity(path):
                result = original_identity(path)
                if Path(path) == self.artifact:
                    artifact_calls.append(True)
                    if len(artifact_calls) == 1:
                        if mode == 'found': self.object.write_bytes(b'changed found bytes')
                        elif mode == 'missing': self.missing.write_bytes(b'new candidate')
                        elif mode == 'dangling-target': (self.root / 'absent target.tbd').write_bytes(b'new alias target')
                        elif mode == 'dep-info': self.dep.write_bytes(original_dep + b'changed')
                        fired.append(True)
                if Path(path) == self.dep:
                    source_calls.append(True)
                    if mode == 'artifact' and len(source_calls) == 2:
                        self.artifact.write_bytes(b'changed linked output')
                return result
            output, run = self.run_snapshot('changed-' + mode)
            try:
                with self.subTest(mode=mode), patch.object(link, 'identity', side_effect=identity), self.assertRaises(ValueError):
                    run()
                self.assert_no_success(output)
            finally:
                self.object.write_bytes(original_object)
                self.dep.write_bytes(original_dep)
                self.artifact.write_bytes(original_artifact)
                for path in [self.missing, self.root / 'absent target.tbd']:
                    if path.exists(): path.unlink()

    def test_binary_or_trace_replaced_with_FIFO_never_reopened_blocking(self):
        original_identity, original_read = link.identity, Path.read_bytes
        for target in [self.dep, self.trace]:
            old = target.read_bytes()
            changed, unsafe = [], []
            def identity(path):
                result = original_identity(path)
                if Path(path) == target and not changed:
                    target.unlink()
                    os.mkfifo(target)
                    changed.append(True)
                return result
            def read(path):
                if Path(path) == target and stat.S_ISFIFO(path.stat().st_mode):
                    unsafe.append(str(path))
                    # 绝不真的打开FIFO；只记录工具试图再次普通阻塞读取的事实。
                    raise ValueError('test prevented an unguarded FIFO read')
                return original_read(path)
            output, run = self.run_snapshot('FIFO-' + target.name, self.trace)
            try:
                with self.subTest(target=target.name), patch.object(link, 'identity', side_effect=identity), \
                     patch.object(Path, 'read_bytes', read), self.assertRaises(ValueError):
                    run()
                self.assert_no_success(output)
                with self.subTest(target=target.name, phase='reopen guard'):
                    self.assertFalse(unsafe, 'Parser attempted a blocking reopen after original identity')
            finally:
                target.unlink()
                target.write_bytes(old)

    def test_archive_BSD_short_names_complete_binary_payloads_and_offsets(self):
        data = archive(member('__.SYMDEF\0\0', b'not a parsed symbol index'),
                       member('folder/空 格.o\0\0', b'\xff\0payload'), member('short.o', b'odd', False))
        report = link.parse_archive(data, ARM64)
        self.assertEqual(report['container'], 'ar')
        self.assertEqual([row['name'] for row in report['members']], ['__.SYMDEF', 'folder/空 格.o', 'short.o'])
        self.assertEqual([row['kind'] for row in report['members']], ['symbol_table', 'member', 'member'])
        for row, payload in zip(report['members'], [b'not a parsed symbol index', b'\xff\0payload', b'odd']):
            self.assertEqual(data[row['payload_offset']:row['payload_offset'] + row['payload_bytes']], payload)
            self.assertEqual(row['payload_sha256'], hashlib.sha256(payload).hexdigest())
        self.assertEqual(report['selected_slice'], dict(offset=0, bytes=len(data)))
        self.assertFalse((self.root / 'folder').exists())

    def test_archive_bad_magic_truncation_name_size_and_padding_rejected(self):
        valid = archive(member('x', b'xy', False))
        long = archive(member('long.o', b'x'))
        bad = [b'', b'!<thin>\n', b'not an archive', valid[:-1], valid + b'x',
               valid[:66] + b'xx' + valid[68:],
               valid[:56] + b'9999999999' + valid[66:],
               valid[:56] + b'-1        ' + valid[66:],
               valid[:56] + b'          ' + valid[66:],
               long[:8] + b'#1/999'.ljust(16) + long[24:],
               long[:8] + b'#1/0'.ljust(16) + long[24:],
               long[:8] + b'#1/x'.ljust(16) + long[24:],
               archive(member(b'a\0b', b'payload')), archive(member(b'\xff', b'payload')),
               archive(member('symbol', b'data', False)).replace(b'symbol/', b'//     ', 1)]
        odd = archive(member('x.o', b'x', False))
        bad += [odd[:-1], odd[:-1] + b'\0']
        for data in bad:
            with self.subTest(data=data[:80]), self.assertRaises(ValueError):
                link.parse_archive(data, ARM64)
        for arch in [None, {}, dict(cpu_type=True, cpu_subtype=0), dict(cpu_type=0, cpu_subtype=-1)]:
            with self.subTest(arch=arch), self.assertRaises(ValueError):
                link.parse_archive(valid, arch)

    def test_universal32_64_select_exact_actual_image_CPU_and_full_payload(self):
        target = archive(member('same.o', b'arm64 payload'))
        other = archive(member('same.o', b'x64 payload'))
        for wide in [False, True]:
            data = universal([(X64, other), (ARM64, target)], wide)
            for arch, payload in [(ARM64, b'arm64 payload'), (X64, b'x64 payload')]:
                with self.subTest(wide=wide, arch=arch):
                    report = link.parse_archive(data, link.macho_architecture(image(arch)))
                    self.assertEqual(report['container'], 'universal64' if wide else 'universal32')
                    row = report['members'][0]
                    self.assertEqual(data[row['payload_offset']:row['payload_offset'] + row['payload_bytes']], payload)
                    self.assertEqual(row['payload_sha256'], hashlib.sha256(payload).hexdigest())
                    self.assertGreaterEqual(row['header_offset'], report['selected_slice']['offset'] + 8)

    def test_universal_bad_table_overlap_alignment_subtype_and_image_rejected(self):
        part = archive(member('same.o', b'payload'))
        valid = universal([(X64, part), (ARM64, part)])
        bad = [valid[:7], valid[:4] + struct.pack('>I', 65) + valid[8:],
               valid[:4] + b'\0' * 4 + valid[8:], universal([(X64, part)]),
               universal([(ARM64, part), (ARM64, part)]), universal([(dict(cpu_type=0x100000c, cpu_subtype=2), part)]),
               universal([(ARM64, b'!<thin>\n')])]
        for offset, value in [(36, 0), (36, 49), (40, 0xffffffff), (44, 0xffffffff)]:
            data = bytearray(valid)
            struct.pack_into('>I', data, offset, value)
            bad.append(bytes(data))
        data = bytearray(valid)
        struct.pack_into('>I', data, 36, struct.unpack_from('>I', data, 16)[0])
        bad.append(bytes(data))
        wide = bytearray(universal([(ARM64, part)], True))
        struct.pack_into('>I', wide, 36, 1)
        bad.append(bytes(wide))
        for data in bad:
            with self.subTest(data=data[:60]), self.assertRaises(ValueError):
                link.parse_archive(data, ARM64)
        for data in [b'', b'ordinary output', image()[:31], image().replace(b'\x02\0\0\0', b'\x01\0\0\0', 1),
                     image()[:16] + struct.pack('<II', 1000, 8) + image()[24:]]:
            with self.subTest(image=data[:32]), self.assertRaises(ValueError):
                link.macho_architecture(data)

    def test_snapshot_missing_duplicate_symbol_or_empty_member_rejects(self):
        original = self.archive.read_bytes()
        cases = [('missing', archive(member('other.o', b'payload')), 'missing.o'),
                 ('duplicate', archive(member('dup.o', b'first'), member('dup.o', b'second')), 'dup.o'),
                 ('symbol', archive(member('__.SYMDEF', b'index bytes')), '__.SYMDEF'),
                 ('empty', archive(member('empty.o', b'')), 'empty.o')]
        try:
            for name, data, selected in cases:
                self.archive.write_bytes(data)
                self.trace.write_text(self.archive.name + '(' + selected + ')\n')
                output, run = self.run_snapshot('bad-member-' + name, self.trace)
                with self.subTest(name=name), self.assertRaises(ValueError):
                    run()
                self.assert_no_success(output)
        finally:
            self.archive.write_bytes(original)

    def test_snapshot_universal_architecture_comes_from_linked_output(self):
        self.archive.write_bytes(universal([(X64, archive(member('same.o', b'x64'))),
                                           (ARM64, archive(member('same.o', b'arm64')))]))
        self.trace.write_text(self.archive.name + '(same.o)\n' + self.archive.name + '(same.o)\n')
        for arch, data in [(ARM64, b'arm64'), (X64, b'x64')]:
            self.artifact.write_bytes(image(arch))
            output, run = self.run_snapshot('CPU-' + str(arch['cpu_type']), self.trace)
            report = run()
            selected = report['archive_member_payloads']['selected_members']
            self.assertEqual(len(selected), 2)
            self.assertEqual([row['trace_record_index'] for row in selected], [0, 1])
            self.assertTrue(all(row['payload_sha256'] == hashlib.sha256(data).hexdigest() for row in selected))

    def test_archive_parser_mutation_and_FIFO_substitution_cannot_publish(self):
        original, parse = self.archive.read_bytes(), link.parse_archive
        def mutate(data, arch):
            result = parse(data, arch)
            self.archive.write_bytes(b'changed after parse')
            return result
        output, run = self.run_snapshot('archive-mutated', self.trace)
        try:
            with patch.object(link, 'parse_archive', side_effect=mutate), self.assertRaises(ValueError):
                run()
            self.assert_no_success(output)
        finally:
            self.archive.write_bytes(original)
        reader, touched = link.parser_bytes, []
        def swap(path, expected, maximum=16 << 20):
            if Path(path) == self.archive and not touched:
                self.archive.unlink()
                os.mkfifo(self.archive)
                touched.append(True)
            return reader(path, expected, maximum)
        output, run = self.run_snapshot('archive-FIFO', self.trace)
        try:
            with patch.object(link, 'parser_bytes', side_effect=swap), self.assertRaises(ValueError):
                run()
            self.assertTrue(touched)
            self.assert_no_success(output)
        finally:
            self.archive.unlink()
            self.archive.write_bytes(original)

    def test_traced_archive_alias_is_itself_guarded_and_never_extracted(self):
        alias = self.root / '仅trace别名.a'
        alias.symlink_to(self.archive.name)
        self.trace.write_text(alias.name + '(folder/member name.o)\n')
        output, run = self.run_snapshot('traced-alias', self.trace)
        report = run()
        self.assertEqual(report['traced_input_aliases'], [str(alias)])
        self.assertIn(str(alias), report['input_files'])
        self.assertFalse((self.root / 'folder').exists())
        parse = link.parse_archive
        other = self.root / 'other archive.a'
        other.write_bytes(self.archive.read_bytes())
        def change_alias(data, arch):
            result = parse(data, arch)
            alias.unlink()
            alias.symlink_to(other.name)
            return result
        output, run = self.run_snapshot('changed-traced-alias', self.trace)
        with patch.object(link, 'parse_archive', side_effect=change_alias), self.assertRaises(ValueError):
            run()
        self.assert_no_success(output)

    def test_traced_alias_reassociation_after_resolve_before_first_identity_rejects(self):
        alias = self.root / 'trace-only.a'
        alias.symlink_to(self.archive.name)
        other = self.root / 'unreported.a'
        other.write_bytes(self.archive.read_bytes())
        self.trace.write_text(alias.name + '(folder/member name.o)\n')
        identity, changed = link.identity, []
        def before_identity(path):
            # 初始resolve关联已通过；首次输入identity尚未读取。B与A字节相同但不在正向记录中。
            if Path(path) not in {self.dep, self.trace} and not changed:
                alias.unlink()
                alias.symlink_to(other.name)
                changed.append(True)
            return identity(path)
        output, run = self.run_snapshot('trace-alias-before-guard', self.trace)
        with patch.object(link, 'identity', side_effect=before_identity), self.assertRaises(ValueError):
            run()
        self.assertTrue(changed)
        self.assert_no_success(output)

    def test_exact_declared_cooutputs_guard_and_output_alias_rejections(self):
        cooutput = self.root / 'link map.txt'
        cooutput.write_text('synthetic map output')
        self.dep.write_bytes(self.binary([*self.rows, (64, cooutput.name)]))
        output, run = self.run_snapshot('declared-cooutput', self.trace, cooutputs=[cooutput])
        report = run()
        self.assertEqual(report['linked_cooutputs'], {str(cooutput): link.identity(cooutput)})
        self.assertEqual(report['linked_output']['path'], str(self.artifact))
        for name, outputs in [('not-declared', []), ('duplicate', [cooutput, cooutput]),
                              ('primary-again', [self.artifact]), ('unreported', [self.object])]:
            output, run = self.run_snapshot('cooutput-' + name, self.trace, cooutputs=outputs)
            with self.subTest(name=name), self.assertRaises(ValueError):
                run()
            self.assert_no_success(output)
        for kind, target in [('symlink', self.artifact), ('hardlink', self.artifact), ('input', self.object)]:
            cooutput.unlink()
            if kind == 'hardlink': os.link(target, cooutput)
            else: cooutput.symlink_to(target.name)
            output, run = self.run_snapshot('cooutput-alias-' + kind, self.trace, cooutputs=[cooutput])
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                run()
            self.assert_no_success(output)
        cooutput.unlink()
        cooutput.write_text('initial map')
        identity, reads = link.identity, []
        def mutate(path):
            result = identity(path)
            if Path(path) == cooutput:
                reads.append(True)
                if len(reads) == 1: cooutput.write_text('changed map')
            return result
        output, run = self.run_snapshot('cooutput-mutated', self.trace, cooutputs=[cooutput])
        with patch.object(link, 'identity', side_effect=mutate), self.assertRaises(ValueError):
            run()
        self.assert_no_success(output)

    def test_cooutput_alias_role_rechecked_at_first_identity_and_after_parsing(self):
        original_identity, parse = link.identity, link.parse_archive
        for timing in ['first-cooutput-identity', 'after-member-parse']:
            for kind in ['symlink', 'hardlink']:
                for role, target in [('input', self.object), ('primary', self.artifact)]:
                    label = timing + '-' + kind + '-' + role
                    cooutput = self.root / ('map-' + label)
                    cooutput.write_bytes(b'original map')
                    self.dep.write_bytes(self.binary([*self.rows, (64, cooutput.name)]))
                    changed = []
                    def redirect():
                        if not changed:
                            cooutput.unlink()
                            if kind == 'symlink': cooutput.symlink_to(target.name)
                            else: os.link(target, cooutput)
                            changed.append(True)
                    def read_identity(path):
                        if Path(path) == cooutput: redirect()
                        return original_identity(path)
                    def read_archive(data, arch):
                        value = parse(data, arch)
                        redirect()
                        return value
                    output, run = self.run_snapshot(label, self.trace, cooutputs=[cooutput])
                    patcher = patch.object(link, 'identity', side_effect=read_identity) if timing.startswith('first') \
                              else patch.object(link, 'parse_archive', side_effect=read_archive)
                    with self.subTest(label=label), patcher, self.assertRaises(ValueError):
                        run()
                    self.assertTrue(changed)
                    self.assert_no_success(output)


if __name__ == '__main__':
    unittest.main()
