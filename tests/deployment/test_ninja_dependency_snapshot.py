"""微型文件和固定Python假Ninja查询回归；不构建、不执行编译器或模型。"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import ninja_dependency_snapshot as snapshot


FAKE = r'''
import json, os, pathlib, sys
root = pathlib.Path(__file__).parent
plan = json.loads((root / 'plan.json').read_text())
args = sys.argv[1:]
if args[:3] != ['-C', plan['build'], '-t']:
    sys.exit(91)
tool = args[3]
allowed = {'deps':['deps'], 'inputs':['inputs','-0','-E','tool'],
           'compdb':['compdb','-x'], 'commands':['commands','tool']}
if tool not in allowed or args[3:] != allowed[tool]:
    sys.exit(92)
state = root / 'query-state.json'
calls = json.loads(state.read_text()) if state.exists() else []
calls.append(tool)
state.write_text(json.dumps(calls))
count = len(calls)
if plan['mode'] == 'nonzero' and count == 2:
    sys.stderr.write('synthetic query failure\n')
    sys.exit(7)
payload = (root / ('payload-' + tool)).read_bytes()
if plan['mode'] == 'change-' + tool and count > 4:
    payload += b'changed'
if plan['mode'] == 'late-input' and count == 8:
    pathlib.Path(plan['header']).write_bytes(b'changed after both early hashes')
if plan['mode'] == 'late-output' and count == 8:
    node = pathlib.Path(plan['output'])
    stamp = node.stat()
    os.utime(node, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 1000000))
sys.stdout.buffer.write(payload)
'''


class Controls(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='ninja-snapshot-cpu-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.build = self.root / 'build with spaces'
        (self.build / 'CMakeFiles').mkdir(parents=True)
        for leaf in ['CMakeCache.txt', 'build.ninja', 'CMakeFiles/rules.ninja']:
            (self.build / leaf).write_bytes(b'synthetic build rule; never executed')
        self.compiler = self.root / 'not a compiler'
        self.compiler.write_bytes(b'ordinary compiler identity marker; never executed')
        self.header = self.root / 'shared header.hpp'
        self.header.write_bytes(b'original tiny header')
        self.sources = [self.root / 'unit source.cpp', self.root / 'shader source.metal']
        self.outputs = ['unit space.o', 'shader.air']
        self.compdb, records = [], []
        for source, output in zip(self.sources, self.outputs):
            source.write_bytes(b'synthetic source')
            node = self.build / output
            node.write_bytes(b'ordinary output marker, not an object or AIR')
            paths = [str(source), str(self.header), str(self.header)]
            records.append(output + ': #deps 3, deps mtime ' + str(node.stat().st_mtime_ns) + ' (VALID)\n' +
                           ''.join('    ' + name + '\n' for name in paths) + '\n')
            command = shlex.join([str(self.compiler), '-c', str(source), '-o', str(node)])
            if output.endswith('.air'):
                command = ('cd ' + shlex.quote(str(self.build)) + ' && ' + command +
                           ' && /synthetic/never-executed-cmake -E cmake_transform_depfile Ninja gcc marker')
            self.compdb.append(dict(directory=str(self.build), file=str(source), output=output, command=command))
        self.deps = ''.join(records)
        self.inputs = ('\0'.join([*self.outputs, str(self.sources[0])]) + '\0').encode()
        self.ninja = self.root / 'fake ninja.py'
        self.ninja.write_text('#!' + sys.executable + '\n' + FAKE)
        self.ninja.chmod(0o700)
        self.plan = dict(build=str(self.build), header=str(self.header), output=str(self.build / self.outputs[0]), mode='stable')
        self.reset()

    def reset(self, mode='stable'):
        self.plan['mode'] = mode
        (self.root / 'plan.json').write_text(json.dumps(self.plan))
        state = self.root / 'query-state.json'
        if state.exists():
            state.unlink()
        payloads = {'deps': self.deps.encode(), 'inputs': self.inputs, 'compdb': json.dumps(self.compdb).encode(),
                    'commands': ('\n'.join(row['command'] for row in self.compdb) + '\n').encode()}
        if mode == 'split-commands':
            payloads['commands'] = payloads['commands'].replace(b' -c ', b' -DSYNTHETIC=1 -c ', 1)
        if mode == 'split-compdb':
            rows = deepcopy(self.compdb)
            rows[0]['command'] += ' -DSYNTHETIC=1'
            payloads['compdb'] = json.dumps(rows).encode()
        for name, payload in payloads.items():
            (self.root / ('payload-' + name)).write_bytes(payload)

    def tearDown(self):
        evidence = os.environ.get('NINJA_SNAPSHOT_CPU_EVIDENCE')
        if evidence is None:
            return
        target = Path(evidence) / self._testMethodName
        target.mkdir(parents=True)
        for home in self.root.glob('evidence-*'):
            shutil.copytree(home, target / home.name)

    def units(self, inputs=None, compdb=None, records=None):
        return snapshot.select_units(self.build, self.inputs if inputs is None else inputs,
                                     self.compdb if compdb is None else compdb,
                                     snapshot.parse_deps(self.deps) if records is None else records)

    def run_snapshot(self, name):
        output = self.root / ('evidence-' + name)
        return output, lambda: snapshot.snapshot(self.ninja, self.build, ['tool'], output, [])

    def assert_no_success(self, output):
        self.assertFalse((output / 'SNAPSHOT.json').exists())
        self.assertFalse((output / 'FINAL.json').exists())

    def test_parse_counts_repeated_headers_spaces_duplicate_output_and_STALE(self):
        parsed = snapshot.parse_deps(self.deps)
        self.assertEqual(parsed[self.outputs[0]]['paths'], [str(self.sources[0]), str(self.header), str(self.header)])
        stale = snapshot.parse_deps(self.deps.replace('(VALID)', '(STALE)', 1))
        self.assertEqual(stale[self.outputs[0]]['status'], 'STALE')
        with self.assertRaises(ValueError):
            self.units(records=stale)
        for text in [self.deps.replace('#deps 3', '#deps 4', 1), self.deps + self.deps, '',
                     '    orphan header.hpp\n', self.deps.replace('(VALID)', '(OTHER)', 1),
                     self.deps.replace(str(self.header), 'bad\0header', 1)]:
            with self.subTest(text=text[:80]), self.assertRaises(ValueError):
                snapshot.parse_deps(text)

    def test_select_all_objects_AIR_compdb_directory_and_source(self):
        units = self.units()
        self.assertEqual(set(units), set(self.outputs))
        self.assertEqual(units['shader.air']['source'], str(self.sources[1]))
        self.assertEqual(units['shader.air']['compiler'], str(self.compiler))
        self.assertEqual(units[self.outputs[0]]['dependencies'].count(str(self.header)), 2)
        for inputs in [self.inputs[:-1], self.inputs + b'\0', self.inputs + self.outputs[0].encode() + b'\0', b'none\0']:
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                self.units(inputs=inputs)
        for rows in [self.compdb[:-1], [*self.compdb, self.compdb[0]]]:
            with self.assertRaises(ValueError):
                self.units(compdb=rows)
        for field, value in [('directory', str(self.root)), ('file', str(self.root / 'unrecorded.cpp')),
                             ('command', ''), ('command', 'relative-compiler -c x.cpp')]:
            rows = deepcopy(self.compdb)
            rows[0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.units(compdb=rows)

    def test_selected_command_source_and_output_must_match_unit(self):
        for words in [[str(self.compiler), '--version'],
                      [str(self.compiler), '-c', str(self.root / 'unrecorded.cpp'), '-o', str(self.build / self.outputs[0])],
                      [str(self.compiler), '-c', str(self.sources[0]), '-o', str(self.build / 'different.o')]]:
            rows = deepcopy(self.compdb)
            rows[0]['command'] = shlex.join(words)
            with self.subTest(command=rows[0]['command']), self.assertRaises(ValueError):
                self.units(compdb=rows)

    def test_compilation_database_strict_JSON(self):
        self.assertEqual(snapshot.compilation_database(json.dumps(self.compdb).encode()), self.compdb)
        for data in [b'[{"output":"a","output":"b"}]', b'[{"value":NaN}]', b'[{"value":Infinity}]',
                     b'[{"value":1e999}]', b'[]trailing']:
            with self.subTest(data=data), self.assertRaises(ValueError):
                snapshot.compilation_database(data)

    def test_identity_refuses_FIFO_directory_and_allows_symbolic_alias_bytes(self):
        fifo = self.root / 'fifo'
        os.mkfifo(fifo)
        alias = self.root / 'header alias.hpp'
        alias.symlink_to(self.header)
        self.assertEqual(snapshot.identity(alias), dict(bytes=self.header.stat().st_size,
                         sha256=hashlib.sha256(self.header.read_bytes()).hexdigest(), realpath=str(self.header)))
        for path in [fifo, self.build]:
            with self.subTest(path=path), patch.object(snapshot.os, 'open') as opened, self.assertRaises(ValueError):
                snapshot.identity(path)
            opened.assert_not_called()

    def test_snapshot_only_queries_and_preserves_duplicate_dependencies(self):
        output, run = self.run_snapshot('stable')
        report = run()
        self.assertTrue(report['passed'])
        self.assertEqual(set(report['compiled_units']), set(self.outputs))
        self.assertEqual(report['compiled_units'][self.outputs[0]]['dependencies'].count(str(self.header)), 2)
        self.assertEqual(sum(key == str(self.header) for key in report['input_files']), 1)
        self.assertFalse(report['inputs_guarded_before_actual_rebuild'])
        self.assertFalse(report['complete_link_or_runtime_dependency_closure'])
        self.assertFalse(report['complete_compiler_toolchain_closure'])
        self.assertFalse(report['actual_model_or_GPU_executed'])
        self.assertEqual(json.loads((self.root / 'query-state.json').read_text()),
                         ['deps', 'inputs', 'compdb', 'commands', 'deps', 'commands', 'inputs', 'compdb'])
        results = [json.loads(path.read_text()) for path in output.glob('*-result.json')]
        self.assertEqual(len(results), 8)
        self.assertEqual(len({row['pid'] for row in results}), 8)
        self.assertTrue(all(row['actual_exit'] == 0 and row['original_Popen_wait'] is True for row in results))

    def test_changed_queries_and_nonzero_cannot_publish_snapshot(self):
        for mode in ['change-deps', 'change-commands', 'change-inputs', 'change-compdb',
                     'split-commands', 'split-compdb', 'nonzero']:
            self.reset(mode)
            output, run = self.run_snapshot(mode)
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                run()
            self.assert_no_success(output)
            if mode == 'nonzero':
                self.assertEqual(json.loads((self.root / 'query-state.json').read_text()), ['deps', 'inputs'])
                self.assertEqual(json.loads((output / 'inputs-result.json').read_text())['actual_exit'], 7)
            if mode.startswith('split-'):
                self.assertEqual(json.loads((self.root / 'query-state.json').read_text()), ['deps', 'inputs', 'compdb', 'commands'])

    def test_input_changed_in_last_query_cannot_publish_snapshot(self):
        for mode in ['late-input', 'late-output']:
            self.reset(mode)
            output, run = self.run_snapshot(mode)
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                run()
            self.assert_no_success(output)

    def test_first_wait_exception_reaps_original_child_then_raises(self):
        original_popen = subprocess.Popen
        children, waits = [], []
        failure = OSError('synthetic first wait failure')

        def popen(*args, **kwargs):
            child = original_popen(*args, **kwargs)
            children.append(child)
            class Proxy:
                pid = child.pid
                def wait(self):
                    waits.append(child.pid)
                    if len(waits) == 1:
                        raise failure
                    return child.wait()
            return Proxy()

        output, run = self.run_snapshot('wait-failure')
        with patch.object(snapshot.subprocess, 'Popen', side_effect=popen), self.assertRaises(OSError) as caught:
            run()
        self.assertIs(caught.exception, failure)
        self.assertEqual(len(children), 1)
        self.assertEqual(waits, [children[0].pid, children[0].pid])
        self.assertEqual(children[0].returncode, 0)
        self.assertEqual(json.loads((output / 'deps-result.json').read_text()),
                         dict(pid=children[0].pid, actual_exit=0, original_Popen_wait=True))
        self.assert_no_success(output)


if __name__ == '__main__':
    unittest.main()
