#!/usr/bin/env python3
"""独立复读冻结设备ID CLI的单词元/双词元prefill、trace词表/40状态及正常零词表回读契约。"""
import argparse,hashlib,json,math,struct
from pathlib import Path

def need(c,m):
    if not c:raise ValueError(m)
def unique(items):
    out={}
    for k,v in items:
        need(k not in out,'duplicate JSON key '+k);out[k]=v
    return out
def load(p):return json.loads(p.read_text(),object_pairs_hook=unique)
def exact(a,b,m):need(json.dumps(a,sort_keys=True)==json.dumps(b,sort_keys=True),m)
def audit(root):
    root=Path(root);names=set();payloads={};cases=[('cpu-single-trace',False,True,1,1,[248045],846),('gpu-single-normal',True,False,1,1,[248045],846),('gpu-single-trace',True,True,1,1,[248045],846),('gpu-single-capacity',True,False,1,2,[248045],846),('cpu-prefix-trace',False,True,2,1,[248045,846],198),('gpu-prefix-normal',True,False,2,1,[248045,846],198),('gpu-prefix-trace',True,True,2,1,[248045,846],198)]
    state_values=0
    for name,gpu,trace,capacity,limit,prompt,chosen in cases:
        p=root/name;m=load(p/'manifest.json');words=len(prompt);reason='max_tokens' if limit==1 else 'context_limit'
        expected={'capacity':capacity,'max_tokens':limit,'prompt_ids':prompt,'selected_ids':[chosen],'emitted_ids':[chosen],'selected_count':1,'consumed_count':words,'trace':trace,'stop_reason':reason,'steps':[{'is_eog':False,'next_position':words,'selected_id':chosen,'step':0,'stop_reason':reason}],'reference_numerical_acceptance':False,'eog_ids':[248044,248046,248063,248064,248065]}
        for k,v in expected.items():exact(m.get(k),v,name+' manifest '+k)
        raw=(p/'output.bytes').read_bytes();text=(p/'output.txt').read_bytes();exact(m['raw_output_bytes'],len(raw),'raw byte count');exact(m['display_output_bytes'],len(text),'display byte count');need(raw.decode('utf-8',errors='replace').encode()==text,'incremental display bytes');need((root/(name+'.stdout')).read_bytes()==text,'exact CLI stdout')
        inventory={'manifest.json','output.bytes','output.txt'}
        if gpu:
            fields={'full_gpu_execution':False,'generation_cpu_argmax':False,'generation_device_selection':True,'device_argmax_host_crosscheck':trace,'state_full_gpu_tensor_graph':True,'state_healthy':True,'state_committed_position':words,'state_cached_parameters':221,'state_cpu_shadow':False,'state_buffer_budget_bytes':32<<30,'resident_token_cached_matrices':2,'resident_token_embeddings':words,'resident_token_head_projections':words,'resident_token_logits_downloads':int(trace),'resident_token_norms':81*words,'resident_token_observer_downloads':0,'resident_token_prepared_tokens':words,'resident_token_residual_adds':80*words,'resident_token_selections':words,'metal_cached_matrices':0}
            for k,v in fields.items():exact(m.get(k),v,name+' counters '+k)
        buffers=[]
        for l in range(40):
            if l%4==3:buffers.extend([(f'kv-k-{l}.f16',words*1024),(f'kv-v-{l}.f16',words*1024)])
            else:buffers.extend([(f'state-r-{l}.f32',8192*3*4),(f'state-s-{l}.f32',32*128*128*4)])
        if trace:
            inventory.add('step-0/result_output.f32');v=(p/'step-0/result_output.f32').read_bytes();need(len(v)==248320*4,'full vocabulary size');scores=struct.unpack('<248320f',v);need(all(math.isfinite(x) for x in scores),'finite full vocabulary');need(max(range(len(scores)),key=scores.__getitem__)==chosen,'independent first max ID')
            for n,size in buffers:
                raw_state=(p/'step-0'/n).read_bytes();need(len(raw_state)==size,'complete state '+n);inventory.add('step-0/'+n)
            if gpu:
                base=root/('cpu-single-trace' if words==1 else 'cpu-prefix-trace')
                for n in inventory-{'manifest.json'}:need((p/n).read_bytes()==(base/n).read_bytes(),name+' CPU raw bits '+n)
                state_values+=30*(8192*3+32*128*128)+10*words*1024
        else:
            base=root/('cpu-single-trace' if words==1 else 'cpu-prefix-trace')
            for n in ['output.bytes','output.txt']:need((p/n).read_bytes()==(base/n).read_bytes(),name+' CPU emitted bytes')
        need({str(x.relative_to(p)) for x in p.rglob('*') if x.is_file()}==inventory,name+' exact raw file inventory')
        names.update(name+'/'+n for n in inventory);names.add(name+'.stdout');payloads[name]=m
    for name,gpu,trace,_,_,_,_ in cases:
        if gpu:need(payloads[name]['consumed_count']==len(payloads[name]['prompt_ids']),'final chosen ID consumed')
    return {'status':'RESIDENT_SELECTED_CLI_SEVEN_NATIVE_CASES_RAW_VERIFIED','native_cases':7,'gpu_cases':5,'diagnostic_full_vocabularies':2,'diagnostic_complete_state_values':state_values,'ordinary_full_vocab_downloads':0,'single_token_id':846,'prefix_next_id':198,'raw_files':len(names),'all_generation_protocols_accepted':False,'long_generation_accepted':False,'independent_whole_model_oracle':False,'files_sha256':{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in sorted(names)}}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('capture',type=Path);a=p.parse_args();print(json.dumps(audit(a.capture),indent=2))
