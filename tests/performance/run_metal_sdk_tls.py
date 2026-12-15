"""无模型SDK/TLS诊断：两构建各0/1/16提交，LSan非零仍记失败，不用最小复现放行模型。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import shlex
import stat
from types import ModuleType,SimpleNamespace

WORKSPACE = Path(os.environ.get('KS_REFERENCE_WORKSPACE') or Path(__file__).resolve().parents[2]).resolve()
BASE = WORKSPACE / '.reference-artifacts'
LLVM=Path('/opt/llvm/23.1.5')
BOOT='run_tiny_chunk_sanitizer.py'
BOOT_SHA='50a76f51d1cd7e284c071874353331cde908a606cc0a12f2e8c002460f967e4c'
RUNTIME_LEAF='llvm23-sanitizer-runtime/libclang_rt.asan_osx_dynamic.dylib'
REMOVED=('DYLD_','ASAN_','LSAN_','UBSAN_','MTL_','METAL_','KS_TEST_','ENGINE_FAULT_')
ENV_SAN=dict(ASAN_OPTIONS='halt_on_error=1:abort_on_error=0:detect_leaks=1',LSAN_OPTIONS='exitcode=86',
             UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1',MTL_DEBUG_LAYER='1',MTL_SHADER_VALIDATION='1')


def need(ok,text):
    if not ok:raise RuntimeError(text)


def exact(a,b,text='typed equality'):
    need(type(a) is type(b),text+' type')
    if isinstance(a,dict):
        need(set(a)==set(b),text+' fields')
        for k in a:exact(a[k],b[k],text+'/'+k)
    elif isinstance(a,(list,tuple)):
        need(len(a)==len(b),text+' length')
        for x,y in zip(a,b,strict=True):exact(x,y,text)
    else:need(a==b,text)


def owned_source(p,digest=None):
    """同FD有界引导，拒绝链接、祖先变化、部分读取；关闭次错不替换首错。"""
    def stamp(s):return [s.st_dev,s.st_ino,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns]
    def parents():
        rows=[]
        for q in p.parents:
            s=q.lstat();need(stat.S_ISDIR(s.st_mode),'ordinary source parent');rows.append((str(q),s.st_dev,s.st_ino,s.st_mode))
        return rows
    first=p.lstat();parent=parents();need(stat.S_ISREG(first.st_mode) and first.st_nlink==1 and 0<first.st_size<1<<20,'bounded ordinary source')
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK);raw=bytearray();primary=None
    try:
        exact(stamp(os.fstat(fd)),stamp(first))
        while block:=os.read(fd,65536):raw.extend(block);need(len(raw)<=first.st_size,'source grew')
        need(len(raw)==first.st_size,'complete source');exact(stamp(os.fstat(fd)),stamp(first));exact(stamp(p.lstat()),stamp(first));exact(parents(),parent)
    except BaseException as e:primary=e
    try:os.close(fd)
    except BaseException as e:
        if primary is None:primary=e
        else:
            try:primary.add_note('secondary source close: '+repr(e))
            except BaseException:pass
    if primary is not None:raise primary
    identity=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),stamp=stamp(first));need(digest is None or identity['sha256']==digest,'pinned helper SHA')
    return bytes(raw),identity


def helpers(source):
    p=source/'tests/performance'/BOOT;raw,i=owned_source(p,BOOT_SHA);m=ModuleType('_sdk_tls_support');m.__file__=str(p)
    exec(compile(raw,str(p),'exec'),m.__dict__);P,S,T,bundle,ids=m.helpers(source);ids[str(p)]=i
    return m,P,S,T,bundle,ids


def decode(raw):
    def pairs(rows):
        d={}
        for k,v in rows:need(k not in d,'duplicate JSON key');d[k]=v
        return d
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda c:(_ for _ in ()).throw(ValueError(c)))


class Reads:
    """完整语义读取到末快照的身份联接。"""
    def __init__(self,common):self.common=common;self.ids={}
    def raw(self,p):
        raw,i=self.common.owned(p,True);k=str(p);need(k not in self.ids or self.ids[k]==i,'semantic read changed');self.ids[k]=i;return raw


def compile_contract(source,build,raw,sanitized):
    """唯一TU，不链接任何engine archive；数据来自真实compile DB及Ninja链接块。"""
    rows=decode(raw);selected=[r for r in rows if 'engine-metal-sdk-tls-probe.dir' in Path(r['output']).parts]
    need(len(selected)==1,'single selected TU');r=selected[0];args=shlex.split(r['command']);obj=Path(r['output'])
    exact(r['file'],str(source/'tests/metal/sdk_tls_probe.cpp'));exact(r['directory'],str(build))
    need(obj.is_relative_to(build) and '..' not in obj.parts,'object inside build')
    exact(args[0],str(LLVM/'bin/clang++'))
    for flag in ('--no-default-config','-nostdinc++','-nostdlib++','-std=c++23','-ffp-contract=off','-fblocks','-DBOOST_UT_DISABLE_MODULE','-c','-o'):exact(args.count(flag),1,'compiler option/'+flag)
    exact(args[args.index('-c')+1],r['file']);out=Path(args[args.index('-o')+1]);exact(out if out.is_absolute() else build/out,obj)
    exact('-fsanitize=address,undefined' in args,sanitized,'per-TU sanitizer')
    need(not any(a.startswith(('@','-fno-sanitize','-fsanitize-ignorelist')) or a in ('-ffast-math','-Ofast') for a in args),'no exemptions/unsafe flags')
    need(str(source/'tests/vendor/boost-ut/include') in args and str(build/'dependencies/metal-cpp-nil-safe') in args,'PRIVATE fixed Boost and staged SDK')
    return obj


def link_contract(raw):
    text=raw.decode();match=re.search(r'^build engine-metal-sdk-tls-probe: [^\n]*\n(?:  [^\n]*\n)*',text,re.M)
    need(match is not None,'actual target link rule');block=match.group()
    need('sdk_tls_probe.cpp.o' in block and not re.search(r'engine_core|engine_metal|\.a(?:\s|$)',block),'no engine/static archives in actual link')
    for name in ('Foundation','CoreFoundation','Metal'):need('-framework '+name in block,'actual SDK framework/'+name)
    return dict(single_TU=True,engine_core_linked=False,engine_metal_linked=False,model=False,shader=False)


def providers(raw,pid,build,sanitized):
    """两段实际进程来源TSV；只观察六符号，after仅持有引用已离开作用域。"""
    rows=raw.decode().splitlines();headers=[];symbols={};current=None;commands=[];api=[];gpu=[]
    expected={n:str((LLVM/p).resolve(strict=True)) for n,p in (
        ('std::generic_category','lib/c++/libc++.dylib'),('__cxa_throw','lib/c++/libc++abi.dylib'),
        ('__cxa_current_exception_type','lib/c++/libc++abi.dylib'),('_Unwind_Resume','lib/unwind/libunwind.dylib'))}
    runtime=str(build/RUNTIME_LEAF)
    for line in rows:
        if line.startswith('sdk-tls-runtime\t'):
            fields=line.split('\t');need(len(fields)==4,'runtime header extent');phase=fields[1];need(phase in ('before','after') and phase not in headers,'ordered unique phase')
            exact(int(fields[2]),pid);exact(int(fields[3]),230105);headers.append(phase);current=phase;symbols[phase]=[]
        elif line.startswith('sdk-tls-symbol\t'):
            need(current is not None,'symbol after header');fields=line.split('\t');need(len(fields)==5,'symbol TSV extent')
            name,lookup,address,image=fields[1:];optional=name.startswith(('__asan_','__ubsan_'))
            need(name in set(expected)|{'__asan_init','__ubsan_handle_type_mismatch_v1'},'known symbol')
            exact(lookup,'direct' if name=='std::generic_category' else 'RTLD_DEFAULT')
            if optional and not sanitized:exact((address,image),('null','null'))
            else:
                need(re.fullmatch(r'0x[0-9a-fA-F]+',address) and int(address,16)>0,'nonzero observed address')
                wanted={runtime} if optional else {expected[name]}
                if name=='__cxa_throw' and sanitized:wanted.add(runtime)
                need(image in wanted,'actual provider/'+name)
            symbols[current].append(dict(name=name,lookup=lookup,address=address,image=image))
        elif line.startswith('sdk-tls-command\t'):
            fields=line.split('\t');need(len(fields)==4 and current=='before','command before after marker');commands.append([int(x) for x in fields[1:]])
        else:
            m=re.fullmatch(r'.*engine-metal-sdk-tls-probe\[(\d+):\d+\] Metal (API Validation Enabled|GPU Validation Enabled)',line)
            if m:
                exact(int(m[1]),pid);(api if m[2].startswith('API') else gpu).append(line)
    exact(headers,['before','after'])
    for phase in headers:
        exact(len(symbols[phase]),6);exact({s['name'] for s in symbols[phase]},set(expected)|{'__asan_init','__ubsan_handle_type_mismatch_v1'})
    return dict(phases=headers,symbols=symbols,commands=commands,API_validation_log_count=len(api),GPU_validation_log_count=len(gpu),
                all_symbol_relocations_proven=False,SDK_background_TLS_destroyed=False)


def observations(raw,pid,count):
    """独立复读每份64B十六进制实际载荷，不能只信verified_bytes计数。"""
    lines=raw.splitlines();records=[decode(l) for l in lines if l.startswith(b'{"schema"')];need(len(records)==1,'one actual probe manifest')
    d=records[0];expected=dict(schema='metal-sdk-tls-probe-v1',pid=pid,submissions=count,commits=count,waits=count,verified_bytes=count*64,
        registry_id=d.get('registry_id'),owned_references_released_before_after=True,model=False,shader=False,engine_core_linked=False,engine_metal_linked=False)
    exact(d,expected,'complete original observation');need(type(d['registry_id']) is int and (d['registry_id']==0 if count==0 else d['registry_id']>0),'actual device registry')
    witnesses=[l.split(b'\t') for l in lines if l.startswith(b'sdk-tls-bytes\t')];exact(len(witnesses),count)
    for i,row in enumerate(witnesses):
        need(len(row)==3 and re.fullmatch(rb'[0-9a-f]{128}',row[2]),'full64B encoded witness');exact(int(row[1]),i)
        exact(bytes.fromhex(row[2].decode()),bytes([i+1])*64,'every original byte')
    return dict(manifest=d,complete_readback_arrays=count,complete_readback_bytes=count*64)


def main(executed):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('source','release-build','sanitizer-build','output'):parser.add_argument('--'+key,type=Path,required=True)
    opt=parser.parse_args();source,release,san,root=[getattr(opt,k).absolute() for k in ('source','release_build','sanitizer_build','output')]
    need(Path(__file__).absolute()==source/'tests/performance/run_metal_sdk_tls.py','actually executed source')
    exact(release,source/'build-metal-sdk-tls-release-v1');exact(san,source/'build-metal-sdk-tls-asan-v1')
    for p in (source,release,san,root):need(p.resolve(strict=False)==p and '..' not in p.parts,'canonical paths')
    need(not os.path.lexists(root) and root.parent.is_dir() and not root.is_relative_to(source),'new external root')
    M,P,S,T,bundle,hids=helpers(source);need(not bundle.preflight.snapshot(),'busy before source inputs');revision,paths=S.tracked(source);tracked=set(paths)
    builds={'release':release,'sanitizer':san};parsed={};contracts={};sdk={}
    leaves=('engine-metal-sdk-tls-probe','CMakeCache.txt','compile_commands.json','build.ninja','CMakeFiles/rules.ninja')
    for role,build in builds.items():
        paths.update(build/n for n in leaves);paths.update(S.sdk_inputs(build))
        cache,cid=bundle.common.owned(build/'CMakeCache.txt',True);cmd,mid=bundle.common.owned(build/'compile_commands.json',True);ninja,nid=bundle.common.owned(build/'build.ninja',True)
        for line in ('ENGINE_SANITIZERS:BOOL='+('ON' if role=='sanitizer' else 'OFF'),'CMAKE_BUILD_TYPE:STRING=Release','KS_ENABLE_LIBCXX_EXPERIMENTAL:BOOL=OFF',
                     'ENGINE_ENABLE_METAL_MATVEC:BOOL=ON','ENGINE_ENABLE_MUSE_RUNTIME:BOOL=OFF','CMAKE_HOME_DIRECTORY:INTERNAL='+str(source),'KS_LLVM_PROFILE:INTERNAL='+S.LLVM_PROFILE):need(line in cache.decode().splitlines(),'frozen compiler profile/'+line)
        obj=compile_contract(source,build,cmd,role=='sanitizer');paths.add(obj);contracts[role]=link_contract(ninja)
        parsed.update({str(build/'CMakeCache.txt'):cid,str(build/'compile_commands.json'):mid,str(build/'build.ninja'):nid})
        # 最小宿主没有shader依赖，目标构建不应生成任何air/metallib。
        need(not (build/'matvec.air').exists() and not (build/'matvec.metallib').exists(),'no shader built/loaded')
    paths.update(san/p for p in (RUNTIME_LEAF,'llvm23-sanitizer-runtime/profile.txt','llvm23-sanitizer-runtime/runtime.sha256','llvm23-sanitizer-runtime/imports.txt'))
    paths.add(LLVM/'lib/clang/23/lib/darwin/libclang_rt.asan_osx_dynamic.dylib')
    paths.update((LLVM/p).resolve(strict=True) for p in ('lib/c++/libc++.dylib','lib/c++/libc++abi.dylib','lib/unwind/libunwind.dylib'))
    root.mkdir();before={str(p):bundle.common.owned(p)[1] for p in sorted(paths)};exact(before[str(Path(__file__).absolute())],executed)
    for p,i in dict(hids,**parsed).items():exact(before[p],i,'same-owned helper/compiler input')
    need(not any('/deepseek-vl2-tiny-intake/' in p or '/models--' in p for p in before),'no model input SHA or access')
    rt,rtid=bundle.common.owned(san/'llvm23-sanitizer-runtime/runtime.sha256',True)
    exact(rtid,before[str(san/'llvm23-sanitizer-runtime/runtime.sha256')]);exact(before[str(san/RUNTIME_LEAF)]['sha256'],rt.decode(),'actual build-local sanitizer runtime')
    for role,build in builds.items():sdk[role]=S.sdk_contract(bundle.common,source,build,before)
    bundle.common.save(root/'inputs-before.json',before)
    plain={k:v for k,v in os.environ.items() if not k.startswith(REMOVED)};envs=dict(release=dict(plain,MTL_DEBUG_LAYER='1',MTL_SHADER_VALIDATION='1'),sanitizer=dict(plain,**ENV_SAN))
    bundle.common.save(root/'diagnostic-environment.json',{r:{k:v for k,v in e.items() if k.startswith(REMOVED)} for r,e in envs.items()});resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    rows=[];checks=[];audits={};reads=Reads(bundle.common);holder=SimpleNamespace(active=None);names=[];primary=None;artifacts=None;guard=output_guard=False
    try:
        for role,build in builds.items():
            for count in (0,1,16):
                name=role+'-'+str(count);home=root/name;T.cheap_inputs(before)
                row=M.invoke(bundle,holder,home,[str(build/'engine-metal-sdk-tls-probe'),'--run',str(count)],envs[role],rows,checks);names.append(name)
                stderr=reads.raw(home/'stderr');finding=M.findings(stderr);observed=provider=None;oe=pe=None
                try:observed=observations(reads.raw(home/'stdout'),row['pid'],count)
                except BaseException as e:oe=repr(e)
                try:
                    provider=providers(stderr,row['pid'],build,role=='sanitizer');exact(provider['commands'],[[i,4,0] for i in range(count)],'actual status/code per command')
                    need(provider['API_validation_log_count']==(0 if count==0 else 1),'actual API validation count')
                    need(provider['GPU_validation_log_count'] in ((0,) if count==0 else (0,1)),'record actual GPU layer log, no shader claim')
                except BaseException as e:pe=repr(e);provider=None
                audits[name]=dict(actual_original_exit=row['actual_exit'],sanitizer=finding,observations=observed,observation_error=oe,providers=provider,provider_error=pe,
                    sanitizer_passed=M.case_accepted(row['actual_exit'],finding['issues'],observed is not None,provider is not None))
                bundle.common.save(home/'audit.json',audits[name])
        artifacts=P.native_artifacts(bundle.common,root,names,set(),{'inputs-before.json','diagnostic-environment.json'})
        for p,i in reads.ids.items():exact(artifacts['files'].get(p),i,'semantic original snapshot identity')
        bundle.common.save(root/'native-artifacts-before.json',artifacts);bundle.common.save(root/'semantic-output-identities.json',reads.ids)
    except BaseException as e:primary=e
    try:
        need(holder.active is None,'unknown original terminal: no afterread')
        after={str(p):bundle.common.owned(p)[1] for p in sorted(paths)};bundle.common.save(root/'inputs-after.json',after);exact(after,before,'full input afterguard')
        end_rev,end_paths=S.tracked(source);exact(end_rev,revision);exact(end_paths,tracked);guard=True
        if artifacts is not None:
            current=P.native_artifacts(bundle.common,root,names,set(),{'inputs-before.json','diagnostic-environment.json','inputs-after.json','native-artifacts-before.json','semantic-output-identities.json'});exact(current,artifacts)
            for p,i in reads.ids.items():exact(current['files'].get(p),i,'semantic original final snapshot identity')
            bundle.common.save(root/'native-artifacts-after.json',current);output_guard=True
    except BaseException as e:primary=bundle.process.retain_error(primary,e,'afterguards')
    consistent=primary is None and guard and output_guard and len(audits)==6 and all(a['observation_error'] is None and a['provider_error'] is None for a in audits.values())
    passed=consistent and all(a['sanitizer_passed'] for a in audits.values())
    for label,job in (
        ('terminals',lambda:bundle.common.save(root/'native-terminals.json',rows)),('prelaunch',lambda:bundle.common.save(root/'prelaunch-checks.json',checks)),
        ('controller',lambda:bundle.common.save(root/'controller.json',dict(schema='metal-sdk-tls-capture-v1',source=str(source),revision=revision,builds={k:str(v) for k,v in builds.items()},
            contracts=contracts,SDK_provenance=sdk,input_guard=guard,output_guard=output_guard,evidence_consistent=consistent and primary is None,
            strict_all_cases_SAN_passed=passed and primary is None,cases=audits,primary_error=None if primary is None else repr(primary),
            primary_notes=[] if primary is None else getattr(primary,'__notes__',[]),independent_review=False,model_SAN_passed=False,
            SDK_false_positive_claimed=False,custom_suppressions=False,leak_detection_disabled=False,performance=False)))):
        try:job()
        except BaseException as e:primary=bundle.process.retain_error(primary,e,label)
    if primary is not None:raise primary
    need(consistent,'SDK probe evidence incomplete')
    need(passed,'SDK TLS sanitizer failed; original nonzero exit retained')


if __name__=='__main__':
    p=Path(__file__).absolute();raw,i=owned_source(p);scope=dict(__file__=str(p),__name__='_owned_sdk_tls');exec(compile(raw,str(p),'exec'),scope);scope['main'](i)
