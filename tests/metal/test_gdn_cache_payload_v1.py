#!/usr/bin/env python3
"""逐个损坏16个完整缓存/输出数组末项，并拒绝位置、来源、协议与清单篡改。"""
import argparse
import json
from pathlib import Path
import shutil
import struct
import tempfile
from verify_gdn_cache_payload_v1 import audit, expected, fma, bits


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args()
    if fma(bits(1+2**-23),bits(1-2**-23),bits(-1)) != bits(-2**-46):
        raise ValueError('GDN cache oracle FMA fused cancellation')
    if fma(0x80000000,bits(1),0x80000000)!=0x80000000 or fma(0x80000000,bits(1),0)!=0:
        raise ValueError('GDN cache oracle FMA signed zero')
    positive=audit(args.root)
    cases=(*expected(),'missing','extra','truncated','nan','positions','position-type','capacity','protocol',
           'scope','scope-type','source','dtype','duplicate-key','extra-key','symlink','replay-swapped')
    with tempfile.TemporaryDirectory(prefix='gdn-cache-payload-') as folder:
        for case in cases:
            root=Path(folder)/case;shutil.copytree(args.root,root)
            manifest=root/'manifest.json';j=json.loads(manifest.read_text())
            if case.endswith('.f32') or case=='nan':
                path=root/(case if case.endswith('.f32') else 'committed2-state.f32');raw=bytearray(path.read_bytes())
                struct.pack_into('<I',raw,len(raw)-4,0x7fc00000 if case=='nan' else struct.unpack_from('<I',raw,len(raw)-4)[0]^1)
                path.write_bytes(raw)
            elif case=='missing': (root/'prepared0-state.f32').unlink()
            elif case=='extra': (root/'unlisted').write_bytes(b'')
            elif case=='truncated': (root/'projection0.f32').write_bytes(b'')
            elif case=='duplicate-key': manifest.write_text('{"dtype":"unknown",'+manifest.read_text()[1:])
            elif case=='symlink':
                path=root/'reset0-state.f32';path.unlink();path.symlink_to((args.root/path.name).resolve())
            elif case=='replay-swapped': (root/'output-replay.f32').write_bytes((root/'output1.f32').read_bytes())
            else:
                field,v={'positions':('positions',[0,1,1,2,0,1]),'position-type':('positions',[False,0,1,2,0,1]),
                         'capacity':('capacity',4096),'protocol':('protocol','commit-before-output'),
                         'scope':('qwen_model_integration',True),'scope-type':('qwen_model_integration',0),
                         'source':('output_source','CPU'),'dtype':('dtype','BF16'),'extra-key':('unlisted',False)}[case]
                j[field]=v;manifest.write_text(json.dumps(j))
            try: audit(root)
            except (ValueError,FileNotFoundError): pass
            else: raise ValueError('GDN cache accepted mutation: '+case)
            shutil.rmtree(root)
    print(json.dumps({'cases':len(cases)+1,'all_thirty_two_negative_rejected':True,
                      'all_sixteen_array_tails_checked':True,'fma_boundary_cases':3,'positive':positive},indent=2))


if __name__=='__main__': main()
