#!/usr/bin/env python3
"""编译前隔离并绑定F16完整注意力源码/实际依赖，三配置检查完整原始结果；不代替模型验收。"""
import sys
sys.dont_write_bytecode=True
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

SOURCE=Path(__file__).resolve().parents[2]
WORKSPACE=Path(os.environ.get('KS_REFERENCE_WORKSPACE') or SOURCE).resolve()
sys.path.insert(0,str(SOURCE/'tests/tokenizer'))
from fixture_inventory import archive, build_configuration
from verify_f16_attention_payload_v1 import audit as audit_payload

PROFILES=('release','asan','experimental')
TARGET='engine-metal-f16-attention-tests'
VALIDATION=['env','PYTHONDONTWRITEBYTECODE=1','MTL_DEBUG_LAYER=1','MTL_DEBUG_LAYER_ERROR_MODE=assert','MTL_SHADER_VALIDATION=1',
            'MTL_SHADER_VALIDATION_ENABLE_ERROR_REPORTING=1','MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1','MTL_SHADER_VALIDATION_ABORT_ON_FAULT=1','DYLD_PRINT_LIBRARIES=1']
FIXTURES=('ENGINE_METAL_PROJECTION_FIXTURE','ENGINE_PACKED_K_REFERENCE_FIXTURE','ENGINE_PACKED_Q8_REFERENCE_FIXTURE','ENGINE_ATTENTION_SDK128_REFERENCE_FIXTURE','ENGINE_RECURRENT_REFERENCE_FIXTURE')
OLD=WORKSPACE/'.reference-artifacts/half-dot-development-matrix-v2/release/build/matvec.metallib'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bound(path,item):
    for p in (Path(path),Path(item['snapshot'])):
        if p.stat().st_size!=item['bytes'] or sha(p)!=item['sha256']:raise ValueError('F16 frozen input changed '+str(p))


def files(source):
    out={}
    for name in ('include','src','cmake','tests','tools'):
        for p in (source/name).rglob('*'):
            if '__pycache__' in p.parts:continue
            if p.is_symlink():raise ValueError('F16 frozen source symlink')
            if p.is_file():out[str(p.relative_to(source))]=p
    for name in ('CMakeLists.txt','.clang-format','Doxyfile','docs/api.dox'):
        out[name]=source/name
    return out


def source_tree(source,expected):
    actual=files(source)
    if set(actual)!=set(expected):raise ValueError('F16 frozen exact source inventory')
    for name,p in actual.items():
        bound(p,expected[name])
        if p.stat().st_mode&0o222:raise ValueError('F16 frozen source must be readonly')
    return len(actual)


def dependencies(build,objects=False):
    out=set();count=0
    for unit in json.loads((build/'compile_commands.json').read_text()):
        args=shlex.split(unit['command']);index=args.index('-o');obj=args[index+1]
        if not any(obj.startswith('CMakeFiles/'+name+'.dir/') for name in ('engine_core','engine_metal',TARGET)):continue
        if objects and not (build/obj).is_file():raise ValueError('F16 selected object not compiled')
        count+=1;del args[index:index+2];args.remove('-c')
        text=subprocess.check_output(args+['-M','-MT','engine'],cwd=unit['directory'],text=True)
        out|={(Path(unit['directory'])/p).resolve() for p in shlex.split(text.replace('\\\n',' ').split(':',1)[1])}
    if count!=26:raise ValueError('F16 selected translation-unit count '+str(count))
    return out


def shader_dependencies(build):
    text=(build/'matvec.d').read_text().replace('\\\n',' ')
    return {Path(x).resolve() for x in shlex.split(text.split(':',1)[1])}


def images(log):
    out=set()
    for line in log.read_text().splitlines():
        if line.startswith('image='):out.add(Path(line[6:]).resolve())
        m=re.match(r'dyld\[\d+\]: <[A-Fa-f0-9-]+> (/.+)',line)
        if m:out.add(Path(m[1]).resolve())
    return {p for p in out if p.is_file()}


def run(cmd,log):
    with Path(log).open('wb') as out:r=subprocess.run(list(map(str,cmd)),stdout=out,stderr=out)
    if r.returncode:raise ValueError('F16 frozen command failed '+str(log)+' exit'+str(r.returncode))
    return {'command':list(map(str,cmd)),'returncode':r.returncode}


def native(root,profile,capture=None):
    base=Path(root)/profile;cmd=[*VALIDATION,base/'build'/TARGET,base/'build/matvec.metallib',OLD]
    if capture:cmd.append(base/capture)
    return cmd


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);root=p.parse_args().output.resolve();root.mkdir(parents=True,exist_ok=False)
    cas=WORKSPACE/'.reference-artifacts/sha256';inputs={};commands={};closures={};sources={n:archive(p,cas) for n,p in files(SOURCE).items()}
    def bind(path):
        path=Path(path).resolve();inputs[str(path)]=archive(path,cas)
    def guard():
        for path,item in inputs.items():bound(path,item)
    for name,item in sources.items():bound(SOURCE/name,item);bind(SOURCE/name)
    parent=WORKSPACE/'.reference-artifacts/qwen-gdn-arm-frozen-v1';prior=json.loads((parent/'execution.json').read_text())
    cache=dict(line.split('=',1) for line in (parent/'release/build/CMakeCache.txt').read_text().splitlines() if '=' in line and not line.startswith(('//','#')))
    metal_root=Path(cache['KS_METAL_CPP_ROOT:PATH']).resolve()
    for path,item in prior['inputs'].items():
        p=Path(path)
        if str(p).startswith(('/opt/llvm/','/Applications/','/opt/homebrew/','/usr/','/private/var/run/')) or p.is_relative_to(metal_root):
            bound(p,item);bind(p)
    for path in (Path(sys.executable),Path(shutil.which('cmake')).resolve(),Path(shutil.which('ninja')).resolve(),OLD,
                 WORKSPACE/'.reference-artifacts/half-dot-development-matrix-v2/release/build/matvec.d'):
        bind(path)
    for key in FIXTURES:bind(cache[key+':FILEPATH'])
    for module in list(sys.modules.values()):
        path=getattr(module,'__file__',None)
        if path and Path(path).is_file():bind(path)
    options=['-G','Ninja','-DCMAKE_BUILD_TYPE=Release','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DKS_LLVM_ROOT=/opt/llvm/23.1.5','-DENGINE_ENABLE_METAL_MATVEC=ON']
    for key,kind in [('KS_METAL_CPP_ROOT','PATH'),('CMAKE_OSX_SYSROOT','PATH'),*[(k,'FILEPATH') for k in FIXTURES]]:options.append('-D'+key+'='+cache[key+':'+kind])
    guard()
    commands['source-guards']=run([sys.executable,'-B',SOURCE/'tests/metal/test_f16_attention_frozen_guards_v1.py'],root/'source-guards.json')
    try:
        for profile in PROFILES:
            print('Freeze and build F16 attention',profile,flush=True);base=root/profile;base.mkdir();source=base/'source';build=base/'build'
            for name,item in sources.items():
                target=source/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(item['snapshot'],target);target.chmod(0o444);bind(target)
            source_tree(source,sources);guard()
            commands[profile+'/configure']=run(['cmake','-S',source,'-B',build,*options,'-DENGINE_SANITIZERS='+('ON' if profile=='asan' else 'OFF'),'-DKS_ENABLE_LIBCXX_EXPERIMENTAL='+('ON' if profile=='experimental' else 'OFF')],base/'configure.log')
            build_configuration((build/'CMakeCache.txt').read_text(),json.loads((build/'compile_commands.json').read_text()),profile)
            cpp=dependencies(build)
            parent_source=SOURCE
            msl={source/p.relative_to(parent_source) if p.is_relative_to(parent_source) else p for p in shader_dependencies(OLD.parent)}
            msl.add(source/'src/metal/f16_attention.metal')
            for path in cpp|msl:bind(path)
            guard();source_tree(source,sources)
            commands[profile+'/build']=run(['cmake','--build',build,'-j','6'],base/'build.log')
            if cpp!=dependencies(build,True) or msl!=shader_dependencies(build):raise ValueError('F16 frozen actual dependency drift')
            for path in [*build.glob('engine-*'),*build.glob('*.a'),build/'matvec.air',build/'matvec.metallib']:
                if path.is_file():bind(path)
            for name in ('CMakeCache.txt','compile_commands.json','build.ninja','CMakeFiles/rules.ninja','CTestTestfile.cmake','matvec.d','metal-matvec-profile.txt','metal-matvec-headers.sha256'):bind(build/name)
            commands[profile+'/warmup']=run(native(root,profile),base/'warmup.log')
            for path in images(base/'warmup.log'):bind(path)
            commands[profile+'/inventory']=run(['ctest','--test-dir',build,'--show-only=json-v1'],base/'ctest-inventory.json')
            if len(json.loads((base/'ctest-inventory.json').read_text())['tests'])!=77:raise ValueError('F16 expected77 tests with five inherited references')
            closures[profile]={'cpp':sorted(map(str,cpp)),'msl':sorted(map(str,msl))}
        before={'source_origin':str(SOURCE),'source_files':sources,'inputs':inputs,'commands':commands.copy(),'closures':closures,'python':sys.executable,
                'source_guard_before_compilation':True,'isolated_readonly_source_compilation':True,'auditor_bound_before_matrix':True,
                'whole_model_acceptance':False,'qwen_model_integration':False,'performance_acceptance':False,'complete_qwen_gpu_execution':False}
        guard();(root/'execution-before.json').write_text(json.dumps(before,indent=2)+'\n')
        results={}
        for profile in PROFILES:
            print('Run frozen F1677 CTest and raw capture',profile,flush=True);base=root/profile;build=base/'build'
            commands[profile+'/ctest']=run(['ctest','--test-dir',build,'--output-on-failure'],base/'ctest.log')
            commands[profile+'/native']=run(native(root,profile,'capture'),base/'native.log')
            if not {str(p) for p in images(base/'native.log')}<=set(inputs):raise ValueError('F16 late unbound native image')
            commands[profile+'/integer']=run([sys.executable,'-B',base/'source/tests/metal/verify_f16_attention_payload_v1.py',base/'capture'],base/'integer.json')
            results[profile]=json.loads((base/'integer.json').read_text());guard();source_tree(base/'source',sources)
            print('PASS frozen F16 attention',profile,flush=True)
        reference=root/'release/capture'
        for profile in ('asan','experimental'):
            other=root/profile/'capture'
            for path in reference.rglob('*'):
                if path.is_file() and path.read_bytes()!=(other/path.relative_to(reference)).read_bytes():raise ValueError('F16 three profile complete capture bytes differ')
        commands['release/negative']=run([sys.executable,'-B',root/'release/source/tests/metal/test_f16_attention_payload_v1.py',reference],root/'negative.json')
        guard()
        outputs={str(p.relative_to(root)):archive(p,cas) for p in root.rglob('*') if p.is_file() and not {'source','build'}&set(p.relative_to(root).parts) and p.name not in ('execution-before.json','execution.json')}
        (root/'execution.json').write_text(json.dumps({**before,'execution_before_sha256':sha(root/'execution-before.json'),'commands':commands,'results':results,'outputs':outputs,'inputs_unchanged_after_execution':True,'all_three_complete_captures_identical':True},indent=2)+'\n')
        print('F16 attention frozen three configurations closed; model integration/performance remain open',flush=True)
    except BaseException as error:
        (root/'failure.json').write_text(json.dumps({'error':str(error),'whole_model_acceptance':False},indent=2)+'\n');raise


if __name__=='__main__':main()
