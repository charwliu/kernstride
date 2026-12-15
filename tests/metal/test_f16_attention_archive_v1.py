#!/usr/bin/env python3
"""验证历史源CAS分类仅放宽列出的原工作树，拒绝编译副本/输出漂移、源CAS错配及损坏。"""
import hashlib
import json
from pathlib import Path
import tempfile
from verify_f16_attention_archive_v1 import archived_bound


def strict(path,item):
    for path in (Path(path),Path(item['snapshot'])):
        raw=path.read_bytes()
        if len(raw)!=item['bytes'] or hashlib.sha256(raw).hexdigest()!=item['sha256']:raise ValueError('Strict source bytes differ')


def reject(fn):
    try:fn()
    except (ValueError,FileNotFoundError):return
    raise ValueError('F16 archive mutation accepted')


def main():
    with tempfile.TemporaryDirectory(prefix='f16-archive-test-') as tmp:
        root=Path(tmp);raw=b'old execution source\n';h=hashlib.sha256(raw).hexdigest();cas=root/h;cas.write_bytes(raw)
        original=root/'original.hpp';compiled=root/'frozen.hpp';output=root/'output.f32'
        for p in (original,compiled,output):p.write_bytes(raw)
        item={'snapshot':str(cas),'bytes':len(raw),'sha256':h};origins={str(original):item}
        original.write_bytes(b'next version\n');archived_bound(original,item,origins,strict)
        original.unlink();archived_bound(original,item,origins,strict)
        compiled.write_bytes(b'bad\n');reject(lambda:archived_bound(compiled,item,origins,strict));compiled.write_bytes(raw)
        output.write_bytes(b'bad\n');reject(lambda:archived_bound(output,item,origins,strict))
        wrong=dict(item);wrong['bytes']+=1;reject(lambda:archived_bound(original,wrong,origins,strict))
        other=root/'wrong-name';other.write_bytes(raw);wrong=dict(item,snapshot=str(other));reject(lambda:archived_bound(original,wrong,{str(original):wrong},strict))
        cas.write_bytes(b'bad\n');reject(lambda:archived_bound(original,item,origins,strict))
        reject(lambda:archived_bound(root/'unlisted.hpp',item,origins,strict))
    print(json.dumps({'listed_original_source_new_version_and_removal_accepted':True,'six_other_mutations_rejected':True}))


if __name__=='__main__':main()
