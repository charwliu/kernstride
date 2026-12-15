#!/usr/bin/env python3
"""拒绝完整头RMS数组、广播增益、来源/类型/配置篡改，检验原始epsilon和两次舍入。"""
import argparse
import json
from pathlib import Path
import shutil
import struct
import tempfile
from verify_head_norm_payload_v1 import audit, normal, bits


def main():
    p = argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args()
    for mode in (0,1):
        if normal([0]*128,[bits(-1)]*128,1,mode) != [0x80000000]*128:
            raise ValueError('Head RMS original min epsilon / signed gain zero')
        if normal([bits(1)]*128,[bits(2)]*128,bits(3),mode) != [bits(1)]*128:
            raise ValueError('Head RMS mean + original epsilon + broadcast gain')
    positive = audit(args.root)
    cases = ('missing','extra','truncated','input-ulp','gain-ulp','output-ulp','output-nan','profile',
             'cases','dtype','source','scope','scope-type','extra-key','duplicate-key','symlink',
             'swapped-output','integer-shape-type','epsilon-scaled')
    with tempfile.TemporaryDirectory(prefix='head-norm-payload-') as folder:
        for case in cases:
            root=Path(folder)/case;shutil.copytree(args.root,root)
            manifest=root/'manifest.json';j=json.loads(manifest.read_text())
            if case=='missing': (root/'case0-output.f32').unlink()
            elif case=='extra': (root/'unlisted').write_bytes(b'')
            elif case=='truncated': (root/'case0-output.f32').write_bytes(b'')
            elif case.endswith('-ulp') or case=='output-nan':
                path=root/('case0-'+case.split('-')[0]+'.f32');raw=bytearray(path.read_bytes())
                struct.pack_into('<I',raw,len(raw)-4,0x7fc00000 if case=='output-nan' else struct.unpack_from('<I',raw,len(raw)-4)[0]^1)
                path.write_bytes(raw)
            elif case=='duplicate-key': manifest.write_text('{"dtype":"unknown",'+manifest.read_text()[1:])
            elif case=='symlink':
                path=root/'case0-output.f32';path.unlink();path.symlink_to((args.root/path.name).resolve())
            elif case=='swapped-output':
                path=root/'case2-output.f32';path.write_bytes((root/'case3-output.f32').read_bytes())
            elif case=='integer-shape-type': j['cases'][0][0]=True;manifest.write_text(json.dumps(j))
            elif case=='epsilon-scaled': j['cases'][0][2]=bits(1e-6/128);manifest.write_text(json.dumps(j))
            else:
                field,v={'profile':('profiles',['unknown']),'cases':('cases',[]),'dtype':('dtype','BF16'),
                         'source':('output_source','CPU'),'scope':('qwen_model_integration',True),
                         'scope-type':('qwen_model_integration',0),'extra-key':('unlisted',False)}[case]
                j[field]=v;manifest.write_text(json.dumps(j))
            try: audit(root)
            except (ValueError,FileNotFoundError): pass
            else: raise ValueError('Head RMS accepted mutation: '+case)
            shutil.rmtree(root)
    print(json.dumps({'cases':20,'all_nineteen_negative_rejected':True,'formula_boundary_cases':4,'positive':positive},indent=2))


if __name__=='__main__': main()
