#!/usr/bin/env python3
"""验证整数开方/除法/53位加法边界，并拒绝真实QKV数组和元数据篡改。"""
import argparse
import json
from pathlib import Path
import shutil
import struct
import tempfile
from verify_gdn_norm_payload_v1 import audit,sqrt_bits,ratio,sum53,normal


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args()
    roots=((0,0),(0x3f800000,0x3f800000),(0x40000000,0x3fb504f3),(0x40800000,0x40000000),
           (1,0x1a3504f3),(0x00800000,0x20000000),(0x7f7fffff,0x5f7fffff))
    divisions=((1,2,0x3f000000),(1,3,0x3eaaaaab),(1,10,0x3dcccccd),(1,1<<149,1),(1,1<<150,0),
               (3,1<<150,2),((1<<24)+1,1<<24,0x3f800000),((1<<24)+3,1<<24,0x3f800002))
    for a,wanted in roots:
        if sqrt_bits(a)!=wanted:raise ValueError('GDN exact sqrt fixed IEEE boundary')
    for a,b,wanted in divisions:
        if ratio(a,b)!=wanted:raise ValueError('GDN exact divide fixed IEEE boundary')
    if sum53(1<<53,1)!=1<<53 or sum53((1<<53)+2,1)!=(1<<53)+4:
        raise ValueError('GDN stepwise 53-bit tie-even boundary')
    try: normal([0]*128,64,1)
    except ValueError: pass
    else: raise ValueError('GDN norm scaled epsilon64 accepted')
    if normal([0]*128,65,1)!=[0]*128 or normal([0]*128,1,0)!=[0]*128:
        raise ValueError('GDN norm epsilon65 or direct epsilon1 rejected')
    positive=audit(args.root)
    cases=('missing','extra','truncated','input-ulp','query-ulp','key-ulp','value-ulp','query-nan',
           'profile','cases','dtype','source','scope','scope-type','native-fp64','extra-key','duplicate-key',
           'symlink','swapped-qkv')
    with tempfile.TemporaryDirectory(prefix='gdn-norm-payload-') as folder:
        for case in cases:
            root=Path(folder)/case;shutil.copytree(args.root,root)
            manifest=root/'manifest.json';j=json.loads(manifest.read_text())
            if case=='missing':(root/'case0-query.f32').unlink()
            elif case=='extra':(root/'unlisted').write_bytes(b'')
            elif case=='truncated':(root/'case0-query.f32').write_bytes(b'')
            elif case.endswith('-ulp') or case=='query-nan':
                path=root/('case0-'+case.split('-')[0]+'.f32');raw=bytearray(path.read_bytes())
                struct.pack_into('<I',raw,len(raw)-4,0x7fc00000 if case=='query-nan' else struct.unpack_from('<I',raw,len(raw)-4)[0]^1)
                path.write_bytes(raw)
            elif case=='duplicate-key':manifest.write_text('{"dtype":"unknown",'+manifest.read_text()[1:])
            elif case=='symlink':
                path=root/'case0-query.f32';path.unlink();path.symlink_to((args.root/path.name).resolve())
            elif case=='swapped-qkv':
                a,b=root/'case0-query.f32',root/'case0-value.f32';av,bv=a.read_bytes(),b.read_bytes();a.write_bytes(bv);b.write_bytes(av)
            else:
                field,v={'profile':('profiles',['unknown']),'cases':('cases',[]),'dtype':('dtype','BF16'),
                    'source':('output_source','CPU'),'scope':('qwen_model_integration',True),
                    'scope-type':('qwen_model_integration',0),'native-fp64':('native_gpu_fp64',True),
                    'extra-key':('unlisted',False)}[case]
                j[field]=v;manifest.write_text(json.dumps(j))
            try:audit(root)
            except (ValueError,FileNotFoundError):pass
            else:raise ValueError('GDN norm accepted mutation: '+case)
            shutil.rmtree(root)
    print(json.dumps({'derived_epsilon_boundary_cases':3,'oracle_ieee_boundary_cases':17,'cases':20,'all_nineteen_negative_rejected':True,'positive':positive},indent=2))


if __name__=='__main__':main()
