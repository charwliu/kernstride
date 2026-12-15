#!/usr/bin/env python3
"""固定IEEE位边界及私有采集副本反例，防止CPU/GPU同时错改后自证。"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
from verify_half_fma_payload_v1 import audit,half32,fused


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    boundaries=[(0x3c00,0x4000,0x4200,0x4500),(0x3c01,0x3e00,0x8001,0x3e01),
                (0x3c03,0x3e00,1,0x3e05),(0x7bff,0x4000,0xfbff,0x7bff),
                (0x8000,0x3c00,0x8000,0x8000),(0x8000,0xbc00,0x8000,0),
                (1,0x3800,1,2),(0x8001,0x3800,0x8001,0x8002),
                (1,0x3800,0,0),(0x8001,0x3800,0x8000,0x8000)]
    for x,y,z,expected in boundaries:assert fused(x,y,z)[0]==expected
    for bits,expected in [(0x477fe000,0x7bff),(0x477fefff,0x7bff),(0x477ff000,0x7c00),
                          (0x33800000,1),(0x33000000,0),(0x33000001,1)]:assert half32(bits)==expected
    positive=audit(a.root)
    cases=('cpu-gpu-together','input','last-gpu','scope','type','traps','extra','missing','truncated','duplicate-key')
    with tempfile.TemporaryDirectory(prefix='half-fma-payload-') as tmp:
        root=Path(tmp)/'copy';shutil.copytree(a.root,root)
        for case in cases:
            restore={}
            def write(path,raw):
                path=root/path;restore[path]=path.read_bytes() if path.exists() else None
                if raw is None:path.unlink()
                else:path.write_bytes(raw)
            def flip(path,last=False):
                raw=bytearray((root/path).read_bytes());raw[-1 if last else 0]^=1;write(path,raw)
            if case=='cpu-gpu-together':flip('cpu.f32');flip('gpu.f32')
            elif case=='input':flip('a.f32')
            elif case=='last-gpu':flip('gpu.f32',True)
            elif case in ('scope','type','traps'):
                m=json.loads((root/'manifest.json').read_text())
                if case=='scope':m['whole_model_acceptance']=True
                if case=='type':m['values']=1000000.0
                if case=='traps':m['double_rounding_traps']=0
                write('manifest.json',json.dumps(m).encode())
            elif case=='extra':write('extra',b'')
            elif case=='missing':write('c.f32',None)
            elif case=='truncated':write('gpu.f32',b'')
            else:write('manifest.json',(root/'manifest.json').read_bytes().rstrip()[:-1]+b',"values":1000000}')
            try:audit(root)
            except (ValueError,FileNotFoundError):pass
            else:raise ValueError('Half FMA mutation accepted: '+case)
            for path,raw in restore.items():
                if raw is None:path.unlink()
                else:path.write_bytes(raw)
    print(json.dumps({'fixed_integer_boundary_cases':16,'all_ten_negative_rejected':True,'positive':positive},indent=2))


if __name__=='__main__':main()
