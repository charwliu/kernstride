#!/usr/bin/env python3
"""对原始卷积采集执行真实文件及元数据反例，失败必须发生在独立审计中。"""
import argparse
import json
from pathlib import Path
import shutil
import struct
import tempfile
from verify_conv_payload_v1 import audit, add, multiply


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args()
    oracle_cases=[
        (add,0,0x80000000,0),(add,0x80000000,0x80000000,0x80000000),
        (add,1,0x80000001,0),(add,0x3f800000,1,0x3f800000),
        (add,0x3f800000,0x33800000,0x3f800000),(add,0x3f800001,0x33800000,0x3f800002),
        (add,0x7f7fffff,0x7f7fffff,0x7f800000),(add,0xbf800000,0x3f800000,0),
        (multiply,0x00800000,0x3f000000,0x00400000),(multiply,1,0x3f000000,0),
        (multiply,0x80000001,0x3f000000,0x80000000),(multiply,3,0x3f000000,2),
        (multiply,0x7f7fffff,0x40000000,0x7f800000),(multiply,0x80000000,0xbf800000,0)]
    for fn,a,b,wanted in oracle_cases:
        if fn(a,b)!=wanted: raise ValueError('Conv integer oracle fixed IEEE boundary case failed')
    positive=audit(args.root)
    cases=('missing','extra','truncated','input-ulp','kernel-ulp','initial-ulp','raw-ulp','history-ulp','silu-nan',
           'profile','silu-profile','cases','dtype','source','scope','scope-type','extra-key','duplicate-key','symlink')
    with tempfile.TemporaryDirectory(prefix='conv-payload-') as folder:
        for case in cases:
            root=Path(folder)/case;shutil.copytree(args.root,root)
            manifest=root/'manifest.json';j=json.loads(manifest.read_text())
            if case=='missing': (root/'1-1-raw.f32').unlink()
            elif case=='extra': (root/'unlisted').write_bytes(b'')
            elif case=='truncated': (root/'1-1-raw.f32').write_bytes(b'')
            elif case.endswith('-ulp') or case=='silu-nan':
                path=root/('1-1-'+case.split('-')[0]+'.f32');raw=bytearray(path.read_bytes())
                struct.pack_into('<I',raw,len(raw)-4,0x7fc00000 if case=='silu-nan' else struct.unpack_from('<I',raw,len(raw)-4)[0]^1)
                path.write_bytes(raw)
            elif case=='duplicate-key': manifest.write_text('{"profile":"unknown",'+manifest.read_text()[1:])
            elif case=='symlink':
                path=root/'1-1-raw.f32';path.unlink();path.symlink_to((args.root/path.name).resolve())
            else:
                field,v={'profile':('profile','unknown'),'silu-profile':('silu_profile','unknown'),
                    'cases':('cases',[[1,1]]),'dtype':('dtype','BF16'),'source':('output_source','reference'),
                    'scope':('qwen_model_integration',True),'scope-type':('qwen_model_integration',0),
                    'extra-key':('unlisted',False)}[case]
                j[field]=v;manifest.write_text(json.dumps(j))
            try:audit(root)
            except (ValueError,FileNotFoundError):pass
            else:raise ValueError('Conv accepted mutation: '+case)
            shutil.rmtree(root)
    print(json.dumps({'oracle_ieee_boundary_cases':len(oracle_cases),'cases':20,'all_nineteen_negative_rejected':True,'positive':positive},indent=2))


if __name__=='__main__':main()
