"""Frame-complete receiver repeat on unseen times from both deployed training sides."""
import json
import os
import time
import sys
import cv2
import numpy as np
import torch
from core import HERE,PARENT,Stream
from confirmation import approved,front,rgb,model,DESIGN,LEVELS,save_json
from delivery import ipc

def main():
    frozen=approved();kind,step=frozen['choice'].split('-');step=int(step)
    cv2.setNumThreads(1);torch.set_num_threads(1)
    records={tag:{} for tag in ('candidate','parent','current')}
    for f,test in [('train','holdout'),('holdout','train')]:
        m=sorted(DESIGN['folds'][test])[0]
        for tag in records:
            no_hist=kind=='current' if tag=='candidate' else True
            net=None if tag=='parent' else model(f,step,kind if tag=='candidate' else 'current')
            for start in [135,600]:
                p=HERE/'fresh/raw'/m/f'{start}.npz'
                while not p.is_file():time.sleep(1)
                with np.load(p) as ar:
                    ts=ar['centers']
                    for l,ms in LEVELS:
                        codes=ar[f'raw_{l}'];anchor,x=front(codes,ts,f,l,ms)
                        ref=anchor if tag=='parent' else rgb(net,x,l,ms,no_hist)
                        records[tag][f'{m}-{start}-{l}']=ipc.cycle(p,l,ms,Stream(f,net,no_hist),ref)
                print(f,tag,start,flush=True)
    stats={}
    for tag,group in records.items():
        events=[e for rs in group.values() for e in rs];warm=[e for e in events if e['frame']>0]
        assert len(events)==144 and max(v['max_lsb'] for v in events)<=1
        stats[tag]=dict(total=len(events),warm=len(warm),receipt_p50_p95_p99_ms=np.quantile([v['raw_ready_to_rgb_rx_ms'] for v in warm],[.5,.95,.99]).tolist(),
            cpu_p50_p95_ms=np.quantile([v['process_ms'] for v in warm],[.5,.95]).tolist(),within_100ms_from_source=sum(v['source_due_to_rgb_rx_ms']<=100 for v in events),
            within_33ms_from_raw=sum(v['raw_ready_to_rgb_rx_ms']<=100/3 for v in events),max_lsb=max(v['max_lsb'] for v in events))
    save_json(HERE/'fresh/endpoint.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),mode=frozen['choice'],cpu=sorted(os.sched_getaffinity(0)),source_cpu=18,receiver_cpu=23,results=stats,records=records))
if __name__=='__main__':main()
