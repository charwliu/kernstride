#!/usr/bin/env python3
"""拒绝越界/伪造/精确区篡改；允许非精确区界内的1ULP变化，避免偷换为逐位CPU要求。"""
import argparse
import json
from pathlib import Path
import shutil
import struct
import tempfile
from verify_gdn_gates_payload_v1 import audit,CASES
from verify_conv_payload_v1 import bits,value


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args()
    positive=audit(args.root)
    cases=('missing','extra','truncated','alpha-ulp','logits-ulp','bias-ulp','a-ulp','log-positive','log-drift',
           'beta-drift','decay-drift','nonfinite','profile','cases','bounds-widening','scope','duplicate-key','symlink','exact-beta-zero-ulp')
    with tempfile.TemporaryDirectory(prefix='gdn-gates-payload-') as folder:
        for case in cases:
            root=Path(folder)/case;shutil.copytree(args.root,root);manifest=root/'manifest.json';j=json.loads(manifest.read_text())
            if case=='missing':(root/'case0-log.f32').unlink()
            elif case=='extra':(root/'unlisted').write_bytes(b'')
            elif case=='truncated':(root/'case0-beta.f32').write_bytes(b'')
            elif case in ('alpha-ulp','logits-ulp','bias-ulp','a-ulp'):
                path=root/('case0-'+case.split('-')[0]+'.f32');raw=bytearray(path.read_bytes());struct.pack_into('<I',raw,0,struct.unpack_from('<I',raw)[0]^1);path.write_bytes(raw)
            elif case in ('log-positive','log-drift','beta-drift','decay-drift','nonfinite','exact-beta-zero-ulp'):
                part,word={'log-positive':('log',bits(.1)),'log-drift':('log',bits(-1.)),
                    'beta-drift':('beta',bits(.75)),'decay-drift':('decay',bits(.25)),
                    'nonfinite':('log',0x7fc00000),'exact-beta-zero-ulp':('beta',0x3f000001)}[case]
                (root/('case0-'+part+'.f32')).write_bytes(struct.pack('<I',word))
            elif case=='duplicate-key':manifest.write_text('{"profile":"unknown",'+manifest.read_text()[1:])
            elif case=='symlink':
                path=root/'case0-log.f32';path.unlink();path.symlink_to((args.root/path.name).resolve())
            else:
                field,v={'profile':('profile','unknown'),'cases':('cases',[]),'bounds-widening':('bounds_ulpscale',[6400,3200,1600]),
                         'scope':('qwen_model_integration',True)}[case]
                j[field]=v;manifest.write_text(json.dumps(j))
            try:audit(root)
            except (ValueError,FileNotFoundError):pass
            else:raise ValueError('Gates accepted mutation: '+case)
            shutil.rmtree(root)
        root=Path(folder)/'within-bound-positive';shutil.copytree(args.root,root)
        logits=[value(w) for w, in struct.iter_unpack('<I',(root/'case2-logits.f32').read_bytes())]
        selected=next(i for i,x in enumerate(logits) if .25<abs(x)<8)
        path=root/'case2-beta.f32';raw=bytearray(path.read_bytes());struct.pack_into('<I',raw,selected*4,struct.unpack_from('<I',raw,selected*4)[0]^1);path.write_bytes(raw)
        audit(root)
    print(json.dumps({'cases':21,'positive_cases':2,'all_nineteen_negative_rejected':True,
                      'nonexact_region_within_bound_beta_ulp_accepted':True,'positive':positive},indent=2))


if __name__=='__main__':main()
