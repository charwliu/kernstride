#!/usr/bin/env python3
"""在已冻结文本GPU源码上只叠加逐项运算，重新构建三配置并采集完整参考。"""
import argparse
import importlib.util
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from verify_pointwise_v1 import WORKSPACE, VALIDATION, OVERLAYS
from pointwise_reference_v1 import audit as audit_values
from shader_fixture import run, shader_dependencies
from shader_fixture import file_images
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tokenizer'))
from fixture_inventory import archive, bound, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    args = parser.parse_args()
    root, parent = args.output.resolve(), args.parent.resolve()
    root.mkdir(parents=True, exist_ok=False)
    previous = json.loads((parent / 'execution.json').read_text())
    # 只继承系统/工具/实际运行库，组件不借用父构建的整模型数值结论。
    inputs = {name: item for name, item in previous['inputs'].items() if not Path(name).is_relative_to(WORKSPACE)}
    cas = WORKSPACE / '.reference-artifacts/sha256'
    engine = WORKSPACE / 'engine'
    source_parent = parent / 'release/source'
    legacy = parent / 'release/build/matvec.metallib'
    fixture = archive(args.reference.resolve(), cas)
    reference = root / 'reference.bin'
    shutil.copyfile(fixture['snapshot'], reference)
    commands, comparisons, closures = {}, {}, {}

    def bind(path):
        path = Path(path).resolve()
        inputs[str(path)] = archive(path, cas)

    for path in [parent / 'execution.json', source_parent / 'CMakeLists.txt', legacy, reference,
                 Path(__file__), Path(__file__).with_name('verify_pointwise_v1.py'),
                 Path(__file__).with_name('pointwise_reference_v1.py'), Path(__file__).with_name('shader_fixture.py'),
                 engine / 'tests/generation/build_dependencies.py',
                 Path(__file__).resolve().parents[1] / 'tokenizer/fixture_inventory.py']:
        bind(path)
    spec = importlib.util.spec_from_file_location('pointwise_freeze_dependencies', engine / 'tests/generation/build_dependencies.py')
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    overlays = {name: archive(engine / name, cas) for name in sorted(OVERLAYS)}
    cache = (parent / 'release/build/CMakeCache.txt').read_text().splitlines()
    values = {line.split('=', 1)[0].split(':', 1)[0]: line.split('=', 1)[1]
              for line in cache if '=' in line and not line.startswith(('//', '#'))}
    shared = ['-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
              '-DKS_LLVM_ROOT=/opt/llvm/23.1.5', '-DENGINE_ENABLE_METAL_MATVEC=ON']
    for name in ('KS_METAL_CPP_ROOT', 'CMAKE_OSX_SYSROOT', 'ENGINE_METAL_PROJECTION_FIXTURE',
                 'ENGINE_PACKED_K_REFERENCE_FIXTURE', 'ENGINE_PACKED_Q8_REFERENCE_FIXTURE'):
        shared.append('-D' + name + '=' + values[name])
    parent_shader = shader_dependencies(parent / 'release/build')
    for profile in ('release', 'asan', 'experimental'):
        print('Build frozen resident pointwise', profile, flush=True)
        base = root / profile
        base.mkdir()
        source = base / 'source'
        shutil.copytree(source_parent, source)
        for name, item in overlays.items():
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item['snapshot'], target)
        for path in source.rglob('*'):
            if path.is_file():
                bind(path)
        build = base / 'build'
        options = [*shared, '-DENGINE_SANITIZERS=' + ('ON' if profile == 'asan' else 'OFF'),
                   '-DKS_ENABLE_LIBCXX_EXPERIMENTAL=' + ('ON' if profile == 'experimental' else 'OFF')]
        run(['cmake', '-S', source, '-B', build, *options], base / 'configure.log')
        cpp = helper.dependencies(build)
        for path in cpp:
            bind(path)
        run(['cmake', '--build', build, '-j', '4'], base / 'build.log')
        expected_shader = {source / path.relative_to(source_parent) if path.is_relative_to(source_parent) else path
                           for path in parent_shader} | {source / 'src/metal/pointwise.metal'}
        actual_shader = shader_dependencies(build)
        if helper.dependencies(build) != cpp or actual_shader != expected_shader:
            raise ValueError('pointwise actual C++/MSL dependency closure differs')
        for path in actual_shader:
            bind(path)
        for path in [*build.glob('engine-*'), *build.glob('*.a'), build / 'matvec.air', build / 'matvec.metallib']:
            if path.is_file():
                bind(path)
        for name in ('CMakeCache.txt', 'compile_commands.json', 'build.ninja', 'CMakeFiles/rules.ninja', 'CTestTestfile.cmake',
                     'matvec.d', 'metal-matvec-profile.txt', 'metal-matvec-headers.sha256'):
            bind(build / name)
        run(['ctest', '--test-dir', build, '--show-only=json-v1'], base / 'ctest-inventory.json')
        closures[profile] = {'cpp': True, 'msl': True}
    before = {'status': 'METAL_POINTWISE_FROZEN_BUILDS_PREPARED', 'inputs': inputs, 'overlays': overlays,
              'parent_source': str(source_parent), 'legacy_library': str(legacy), 'reference': str(reference),
              'closures': closures, 'whole_model_acceptance': False, 'numeric_tolerance': 'NOT_FROZEN',
              'full_gpu_execution': False, 'performance_acceptance': False, 'empty_environment_rebuild_verified': False}

    def unchanged():
        for path, item in inputs.items():
            bound(path, item)

    unchanged()
    (root / 'execution-before.json').write_text(json.dumps(before, indent=2) + '\n')
    try:
        for profile in closures:
            base = root / profile
            build = base / 'build'
            print('Run frozen resident pointwise', profile, flush=True)
            commands[profile + '/ctest'] = run(['ctest', '--test-dir', build, '--output-on-failure'], base / 'ctest.log')
            binary, library = build / 'engine-metal-pointwise-tests', build / 'matvec.metallib'
            commands[profile + '/unit'] = run([*VALIDATION, binary, library, legacy], base / 'unit.log')
            commands[profile + '/reference'] = run([*VALIDATION, binary, library, '--reference', reference,
                                                   base / 'output.bin'], base / 'reference.log')
            comparisons[profile] = audit_values(reference, base / 'output.bin')
            actual_images = file_images(base / 'unit.log') | file_images(base / 'reference.log')
            if not {str(path) for path in actual_images} <= set(inputs):
                raise ValueError('pointwise late unbound native image')
        unchanged()
        outputs = {str(path.relative_to(root)): archive(path, cas) for profile in closures
                   for path in (root / profile).rglob('*') if path.is_file()
                   and not {'source', 'build'} & set(path.relative_to(root / profile).parts)}
        (root / 'execution.json').write_text(json.dumps({**before, 'commands': commands, 'comparisons': comparisons,
            'outputs': outputs, 'inputs_unchanged_after_execution': True}, indent=2) + '\n')
        print('Resident pointwise three-profile component/reference closure complete', flush=True)
    except BaseException as error:
        (root / 'failure.json').write_text(json.dumps({'error': str(error), 'commands': commands,
                                                     'completed_comparisons': comparisons}, indent=2) + '\n')
        raise


if __name__ == '__main__':
    main()
