"""Re-use the independently receiving RAW/RGB processes from the initial student."""
import json
import os
import sys
import time
import cv2
import numpy as np
import torch
from core import HERE,PARENT,PREVIOUS,Stream,Residual
sys.path.insert(0,str(PARENT/'competitors'))
from paths import DESIGN,LEVELS,module,save_json,sha
from assess import model,front,rgb
sys.path.insert(0,str(PREVIOUS))
ipc=module('known_full_payload_pipe_driver',PREVIOUS/'endpoint.py')

def main():
    cv2.setNumThreads(1);torch.set_num_threads(1)
    while not (HERE/'development.json').is_file():time.sleep(1)
    s=json.loads((HERE/'development.json').read_text());m=sorted(DESIGN['folds']['holdout'])[0]
    step=s['step'];kind=s['mode']
    selected=model('train',step,kind);current=model('train',step,'current');temporal=model('train',step,'history')
    records={};causal={}
    for tag in ('candidate','parent','current'):
        net=selected if tag=='candidate' else current
        no_hist=kind=='current' if tag=='candidate' else True
        def factory():return Stream('train',None if tag=='parent' else net,no_hist)
        by={}
        for start in [123,636]:
            p=PARENT/'data/test'/m/f'{start}.npz'
            with np.load(p) as ar:
                ts=ar['centers']
                for l,ms in LEVELS:
                    raw=ar[f'raw_{l}'];base,x=front(raw,ts,'train',l,ms)
                    ref=base if tag=='parent' else rgb(net,x,l,ms,no_hist)
                    by[f'{start}-{l}']=ipc.cycle(p,l,ms,factory(),ref)
                    if start==123 and l==50 and tag=='candidate':
                        perturbed=x.copy();perturbed[...,12:24]=x[...,:12];perturbed[...,28]=0
                        for lab,n,sp in [('candidate',selected,kind=='current'),('current',current,True),('history',temporal,False)]:
                            ca=rgb(n,x,l,ms,sp);cb=rgb(n,perturbed,l,ms,sp)
                            causal[lab]=int(np.sum(ca!=cb))
                        identity=Residual().eval().to(memory_format=torch.channels_last)
                        assert np.array_equal(rgb(identity,x,l,ms),base)
                        # Previous identical image and two possible elapsed times. Both exceed 50ms.
                        u,v=factory(),factory();u.process(raw[0],.1,l,ms);v.process(raw[0],.1,l,ms)
                        assert np.array_equal(u.process(raw[1],.2,l,ms),v.process(raw[1],.6,l,ms))
            print(tag,start,flush=True)
        records[tag]=by
    assert causal['current']==0 and causal['history']>0
    results={}
    for tag,group in records.items():
        events=[e for rs in group.values() for e in rs];warm=[e for e in events if e['frame']>0]
        assert len(events)==72 and max(v['max_lsb'] for v in events)<=1
        results[tag]=dict(total=len(events),warm=len(warm),receipt_p50_p95_p99_ms=np.quantile([v['raw_ready_to_rgb_rx_ms'] for v in warm],[.5,.95,.99]).tolist(),
            cpu_p50_p95_ms=np.quantile([v['process_ms'] for v in warm],[.5,.95]).tolist(),within_100ms_from_source=sum(v['source_due_to_rgb_rx_ms']<=100 for v in events),
            within_33ms_from_raw=sum(v['raw_ready_to_rgb_rx_ms']<=100/3 for v in events),max_lsb=max(v['max_lsb'] for v in events))
    t=results['candidate'];timed=bool(t['receipt_p50_p95_p99_ms'][1]<=100/3 and t['total']==72)
    save_json(HERE/'endpoint.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),mode=s['chosen'],cpus=sorted(os.sched_getaffinity(0)),source_cpu=18,receiver_cpu=23,
        results=results,additional_history_perturbation_changed_values=causal,records=records))
    save_json(HERE/'DECISION.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),candidate=s['chosen'],weights=s['weights'],quality=s['quality_gates'],timing=timed,
        enter_new_windows=bool(s['quality_pass'] and timed),selection=sha(HERE/'development.json'),clocks=sha(HERE/'endpoint.json')))
if __name__=='__main__':main()
