"""最小SDK探针采集器CPU反例，不运行设备、模型或磁盘工具。"""
import copy
import json
from pathlib import Path
from types import ModuleType
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

p=Path(__file__).with_name('run_metal_sdk_tls.py');v=ModuleType('_tls_producer_cpu');v.__file__=str(p)
exec(compile(p.read_bytes(),str(p),'exec'),v.__dict__)


def stdout(count=1):
    d=dict(schema='metal-sdk-tls-probe-v1',pid=7,submissions=count,commits=count,waits=count,verified_bytes=count*64,registry_id=0 if not count else 99,
           owned_references_released_before_after=True,model=False,shader=False,engine_core_linked=False,engine_metal_linked=False)
    return b'\n'.join([f'sdk-tls-bytes\t{i}\t'.encode()+bytes([i+1]).hex().encode()*64 for i in range(count)]+[json.dumps(d,separators=(',',':')).encode()])


def providers(san=False):
    mapping={n:str((v.LLVM/leaf).resolve()) for n,leaf in [('std::generic_category','lib/c++/libc++.dylib'),('__cxa_throw','lib/c++/libc++abi.dylib'),
        ('__cxa_current_exception_type','lib/c++/libc++abi.dylib'),('_Unwind_Resume','lib/unwind/libunwind.dylib')]}
    lines=[]
    for phase in ('before','after'):
        lines.append(f'sdk-tls-runtime\t{phase}\t7\t230105')
        for name in list(mapping)+['__asan_init','__ubsan_handle_type_mismatch_v1']:
            optional=name.startswith(('__asan_','__ubsan_'));address='null' if optional and not san else '0x10'
            image='null' if optional and not san else '/build/'+v.RUNTIME_LEAF if optional else mapping[name]
            lines.append(f'sdk-tls-symbol\t{name}\t'+('direct' if name=='std::generic_category' else 'RTLD_DEFAULT')+f'\t{address}\t{image}')
        if phase=='before':lines.append('sdk-tls-command\t0\t4\t0')
    return ('\n'.join(lines)+'\n').encode()


class Tests(unittest.TestCase):
    def test_all_original_readback_arrays_and_last_byte_are_checked(self):
        for n in (0,1,16):self.assertEqual(v.observations(stdout(n),7,n)['complete_readback_bytes'],n*64)
        for raw in (stdout().replace(b'01'*64,b'01'*63+b'02'),stdout().replace(b'01'*64,b'01'*63),stdout().replace(b'sdk-tls-bytes\t0',b'sdk-tls-bytes\t1')):
            with self.assertRaises(RuntimeError):v.observations(raw,7,1)

    def test_manifest_types_device_and_complete_fields_are_strict(self):
        for old,new in ((b'"commits":1',b'"commits":true'),(b'"registry_id":99',b'"registry_id":0'),(b'"model":false',b'"model":true')):
            with self.assertRaises(RuntimeError):v.observations(stdout().replace(old,new),7,1)
        with self.assertRaises(RuntimeError):v.observations(stdout(),8,1)

    def test_link_rule_must_not_pull_any_engine_or_static_archive(self):
        good=b'build engine-metal-sdk-tls-probe: CXX tests/CMakeFiles/engine-metal-sdk-tls-probe.dir/metal/sdk_tls_probe.cpp.o\n  LINK_LIBRARIES = -framework Foundation -framework CoreFoundation -framework Metal\n\n'
        v.link_contract(good)
        for extra in (b' libengine_core.a',b' libengine_metal.a',b' anything.a'):
            with self.assertRaises(RuntimeError):v.link_contract(good.replace(b' -framework Foundation',extra+b' -framework Foundation'))

    def test_runtime_sources_are_true_phases_and_PID_sensitive(self):
        # This parser test only needs resolvable paths, not an installed historical LLVM.
        with TemporaryDirectory() as root, patch.object(v, 'LLVM', Path(root)):
            for leaf in ('lib/c++/libc++.dylib', 'lib/c++/libc++abi.dylib', 'lib/unwind/libunwind.dylib'):
                file = v.LLVM / leaf
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            v.providers(providers(),7,Path('/build'),False);v.providers(providers(True),7,Path('/build'),True)
            for raw,pid,san in ((providers(),8,False),(providers(),7,True),(providers().replace(b'sdk-tls-runtime\tafter',b'sdk-tls-runtime\tbefore'),7,False),
                                (providers().replace(str((v.LLVM/'lib/c++/libc++.dylib').resolve()).encode(),b'/usr/lib/libc++.1.dylib'),7,False)):
                with self.assertRaises(RuntimeError):v.providers(raw,pid,Path('/build'),san)

    def test_duplicate_json_and_nonfinite_do_not_parse(self):
        for raw in (b'{"a":1,"a":2}',b'{"a":Infinity}'):
            with self.assertRaises((RuntimeError,ValueError)):v.decode(raw)

    def test_case_numbers_and_source_profiles_are_not_coerced(self):
        with self.assertRaises(RuntimeError):v.exact(True,1)
        with self.assertRaises(RuntimeError):v.observations(stdout(0),7,False)
        with self.assertRaises(RuntimeError):v.observations(stdout(16),7,1)


if __name__=='__main__':unittest.main()
