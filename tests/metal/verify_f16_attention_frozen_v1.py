#!/usr/bin/env python3
"""独立重读F16注意力隔离来源、实际C++/MSL依赖、运行映像和三配置完整数值。"""
import argparse
import json
from pathlib import Path
from run_f16_attention_frozen_v1 import (WORKSPACE,PROFILES,TARGET,OLD,source_tree,dependencies,shader_dependencies,images,
                                          native,bound,sha,build_configuration)
from verify_f16_attention_payload_v1 import audit as audit_payload


def load(path):
    from verify_half_fma_payload_v1 import unique
    return json.loads(Path(path).read_text(),object_pairs_hook=unique)


def scope(record):
    for name in ('source_guard_before_compilation','isolated_readonly_source_compilation','auditor_bound_before_matrix'):
        if record.get(name) is not True:raise ValueError('F16 frozen source/guard flags')
    for name in ('whole_model_acceptance','qwen_model_integration','performance_acceptance','complete_qwen_gpu_execution'):
        if record.get(name) is not False:raise ValueError('F16 frozen component scope')


def audit(root):
    root=Path(root).resolve();b=load(root/'execution-before.json');r=load(root/'execution.json');scope(b);scope(r)
    if (root/'failure.json').exists() or r['inputs_unchanged_after_execution'] is not True or r['all_three_complete_captures_identical'] is not True:raise ValueError('F16 frozen failed/incomplete result')
    if r['execution_before_sha256']!=sha(root/'execution-before.json'):raise ValueError('F16 frozen initial execution identity')
    if any(r[k]!=b[k] for k in ('source_origin','source_files','inputs','closures','python')):raise ValueError('F16 frozen initial/final identity')
    for path,item in r['inputs'].items():bound(path,item)
    expected_commands={'source-guards'};counts={};reference=root/'release/capture'
    if r['commands'].get('source-guards')!={'command':list(map(str,[b['python'],'-B',Path(b['source_origin'])/'tests/metal/test_f16_attention_frozen_guards_v1.py'])),'returncode':0}:raise ValueError('F16 frozen exact guard command')
    if load(root/'source-guards.json')!={'scope_negative_cases':28,'source_negative_cases':6,'all_negative_rejected':True}:raise ValueError('F16 frozen source guards result')
    report=audit_payload(reference)
    for profile in PROFILES:
        base=root/profile;source=base/'source';build=base/'build';source_tree(source,b['source_files'])
        build_configuration((build/'CMakeCache.txt').read_text(),load(build/'compile_commands.json'),profile)
        cpp=dependencies(build,True);msl=shader_dependencies(build)
        if b['closures'][profile]!={'cpp':sorted(map(str,cpp)),'msl':sorted(map(str,msl))} or not {str(p) for p in cpp|msl}<=set(b['inputs']):raise ValueError('F16 frozen actual dependency closure')
        units=load(build/'compile_commands.json')
        if not any(u['file']==str(source/'tests/metal/f16_attention.cpp') for u in units):raise ValueError('F16 actual native target missing')
        inventory=load(base/'ctest-inventory.json')['tests'];names={t['name'] for t in inventory}
        if len(names)!=77 or len(inventory)!=77 or not {'metal-f16-attention-unit','metal-half-dot-unit','metal-half-fma-unit','metal-attention-reference','metal-matvec-reference','metal-quantized-reference','metal-delta-reference'}<=names:raise ValueError('F16 frozen77 tests/reference inventory')
        if '100% tests passed out of 77' not in (base/'ctest.log').read_text():raise ValueError('F16 frozen actual77 CTest result')
        commands={'build':['cmake','--build',build,'-j','6'],'warmup':native(root,profile),
                  'inventory':['ctest','--test-dir',build,'--show-only=json-v1'],
                  'ctest':['ctest','--test-dir',build,'--output-on-failure'],'native':native(root,profile,'capture'),
                  'integer':[b['python'],'-B',source/'tests/metal/verify_f16_attention_payload_v1.py',base/'capture']}
        for key,cmd in commands.items():
            key=profile+'/'+key;expected_commands.add(key)
            if r['commands'].get(key)!={'command':list(map(str,cmd)),'returncode':0}:raise ValueError('F16 frozen exact command '+key)
        key=profile+'/configure';expected_commands.add(key);configuration=r['commands'][key]
        if configuration!=b['commands'][key] or configuration['returncode']!=0 or configuration['command'][:5]!=['cmake','-S',str(source),'-B',str(build)]:raise ValueError('F16 frozen configure command')
        for log in (base/'warmup.log',base/'native.log'):
            if not {str(p) for p in images(log)}<=set(b['inputs']):raise ValueError('F16 frozen unbound native image')
            text=log.read_text()
            if not all('runtime '+name+' -> /opt/llvm/23.1.5/' in text for name in ('std::generic_category','__cxa_throw','_Unwind_Resume')):raise ValueError('F16 frozen runtime symbol bindings')
            if not all(s in text for s in ('PASS F16 attention count=4096','PASS F16 attention two unobserved13 passes','PASS Qwen mixed GDN/F16 2+2','PASS F16 attention six submitted numerical faults')):raise ValueError('F16 frozen complete native/protocol coverage')
        if load(base/'integer.json')!=report or r['results'][profile]!=report:raise ValueError('F16 frozen integer report')
        actual={str(p.relative_to(base/'capture')) for p in (base/'capture').rglob('*') if p.is_file()}
        wanted={str(p.relative_to(reference)) for p in reference.rglob('*') if p.is_file()}
        if actual!=wanted or len(actual)!=265:raise ValueError('F16 frozen complete265 files')
        for name in wanted:
            if (base/'capture'/name).read_bytes()!=(reference/name).read_bytes():raise ValueError('F16 frozen complete capture bytes')
        for name in (TARGET,'matvec.metallib','matvec.air'):
            if str((build/name).resolve()) not in b['inputs']:raise ValueError('F16 frozen unbound binary')
        counts[profile]={'frozen_source_files':len(b['source_files']),'compiled_translation_units':26,'cpp_dependencies':len(cpp),'msl_dependencies':len(msl),'ctest_passed':77,'complete_capture_files':265}
    key='release/negative';expected_commands.add(key)
    if r['commands'].get(key)!={'command':list(map(str,[b['python'],'-B',root/'release/source/tests/metal/test_f16_attention_payload_v1.py',reference])),'returncode':0}:raise ValueError('F16 frozen exact negative command')
    negative=load(root/'negative.json')
    if negative!={'fixed_integer_checks':12,'all_eleven_negative_rejected':True,'positive':report}:raise ValueError('F16 frozen negative report')
    if set(r['commands'])!=expected_commands:raise ValueError('F16 frozen command inventory')
    actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and not {'source','build'}&set(p.relative_to(root).parts)
            and p.name not in ('execution-before.json','execution.json','independent-audit-v1.json')}
    if actual!=set(r['outputs']):raise ValueError('F16 frozen final output inventory')
    for name,item in r['outputs'].items():bound(root/name,item)
    for path,item in r['inputs'].items():bound(path,item)
    return {'status':'F16_ATTENTION_THREE_PROFILE_ISOLATED_SOURCE_FULL_INTEGER_BITS_AND_PROTOCOL_VERIFIED','profiles':counts,
            'bound_inputs':len(b['inputs']),'integer_reference':report,'execution_sha256':sha(root/'execution.json'),
            'source_guard_before_compilation':True,'isolated_readonly_source_compilation':True,'runtime_file_images_guarded_before_matrix':True,
            'whole_model_acceptance':False,'qwen_model_integration':False,'complete_qwen_gpu_execution':False,'performance_acceptance':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();print(json.dumps(audit(a.root),indent=2))
