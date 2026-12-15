#!/usr/bin/env python3
"""固定点积归约边界及私有副本篡改，防止共同错误或不完整采集自证。"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
from verify_half_dot_payload_v1 import audit,dot,combine,add32


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    for width,expected in ((1,0x3f800000),(31,0x41f80000),(32,0x42000000),(33,0x42040000)):
        assert dot([0x3f800000]*width,[0x3f800000]*width)==expected
    x=[0]*64;y=[0]*64;x[0]=0xb3800000;y[0]=0x3f800000;x[32]=0x3f802000;y[32]=0x3fc00000
    assert dot(x,y)==0x3fc02000
    assert dot([0x80000000]*32,[0x3f800000]*32)==0
    assert dot([0x477fe000],[0x477fe000])==0x4f7fc004
    assert add32(0x3f800000,0x33800000)==0x3f800000
    assert combine((1<<53,0,0),(1,0,0),53)==(1<<52,1,0)
    assert combine(((1<<53)+2,0,0),(1,0,0),53)==((1<<52)+2,1,0)
    positive=audit(a.root)
    cases=('together','input','last-gpu','scope','type','extra','missing','truncated','duplicate-key')
    with tempfile.TemporaryDirectory(prefix='half-dot-payload-') as tmp:
        root=Path(tmp)/'copy';shutil.copytree(a.root,root)
        for case in cases:
            restore={}
            def write(path,raw):
                path=root/path;restore[path]=path.read_bytes() if path.exists() else None
                if raw is None:path.unlink()
                else:path.write_bytes(raw)
            def flip(path,last=False):
                raw=bytearray((root/path).read_bytes());raw[-1 if last else 0]^=1;write(path,raw)
            if case=='together':flip('0/cpu.f32');flip('0/gpu.f32')
            elif case=='input':flip('0/matrix.f32')
            elif case=='last-gpu':flip('23/gpu.f32',True)
            elif case in ('scope','type'):
                m=json.loads((root/'manifest.json').read_text())
                if case=='scope':m['whole_model_acceptance']=True
                else:m['cases']=24.0
                write('manifest.json',json.dumps(m).encode())
            elif case=='extra':write('extra',b'')
            elif case=='missing':write('0/vector.f32',None)
            elif case=='truncated':write('0/gpu.f32',b'')
            else:write('manifest.json',(root/'manifest.json').read_bytes().rstrip()[:-1]+b',"cases":24}')
            try:audit(root)
            except (ValueError,FileNotFoundError):pass
            else:raise ValueError('Half dot mutation accepted: '+case)
            for path,raw in restore.items():
                if raw is None:path.unlink()
                else:path.write_bytes(raw)
    print(json.dumps({'fixed_integer_boundary_cases':10,'all_nine_negative_rejected':True,'positive':positive},indent=2))


if __name__=='__main__':main()
