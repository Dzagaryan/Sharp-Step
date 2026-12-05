"""Frame-level RAW→RGB wall clocks and actual queue age on the recorded 10 Hz cadence."""
from collections import deque
import json
import os
import queue
import threading
import time
import sys
import cv2
import numpy as np
import torch
from paths import HERE,PARENT,BASE,DESIGN,LEVELS,save_json,five_impl
from camera_score import five_net,bilinear
from bm import spatial,temporal

class FiveHistory:
    """Cache the stage-one result once per incoming picture and tile."""
    def __init__(self,model,bench,l,ms):
        self.model=model;self.bench=bench;self.light=l;self.ms=ms
        self.a=deque(maxlen=3);self.sigma=deque(maxlen=3);self.mid=deque(maxlen=3)

    @torch.inference_mode()
    def process(self,code,stamp):
        raw=bilinear(code[None])[0]
        frame=torch.from_numpy(raw).permute(2,0,1).float()/255
        frame=torch.nn.functional.pad(frame[None],(8,8,8,8),mode='reflect')[0]
        tiles=frame.unfold(1,40,24).unfold(2,40,24).permute(1,2,0,3,4).reshape(144,3,40,40)
        meta=tiles.new_tensor([[self.light,self.ms]]).expand(144,2)
        sigma=self.bench.sigma_map(tiles[:,None],meta)[:,0]
        self.a.append(tiles);self.sigma.append(sigma)
        while len(self.a)<3:self.a.appendleft(tiles);self.sigma.appendleft(sigma)
        x=torch.stack(list(self.a),1);noise=torch.stack(list(self.sigma),1)
        mid=torch.cat([self.model.first(a,b) for a,b in zip(x.split(12),noise.split(12))])
        self.mid.append(mid)
        while len(self.mid)<3:self.mid.appendleft(mid)
        x=torch.stack(list(self.mid),1)
        out=torch.cat([self.model.second(a,b) for a,b in zip(x.split(12),noise.split(12))])
        out=out[:,:,8:32,8:32].reshape(9,16,3,24,24).permute(0,3,1,4,2).reshape(216,384,3)
        return out.mul(255).round().clamp(0,255).to(torch.uint8).contiguous().numpy()

class Classical:
    def __init__(self,setting,l,ms):
        from stream import PastFrames
        name,sigma,t=setting.split('-');self.name=name;self.sigma=float(sigma)
        self.hist=PastFrames() if t=='four' else None;self.l=l;self.ms=ms
    def process(self,code,ts):
        out=spatial(code[None],self.l,self.ms,self.name,self.sigma)[0]
        return self.hist.update(out,self.l*self.ms/8) if self.hist else out

class Compact:
    def __init__(self,l,ms):
        sys.path.insert(0,str(PARENT))
        from raw_camera.runtime import RawCamera
        self.op=RawCamera();self.l=l;self.ms=ms
    def process(self,v,t):return self.op.process(v,t,self.l,self.ms)

def source_clock(cpus):
    with open('/proc/stat') as f:
        out={}
        for line in f:
            a=line.split()
            if a and a[0] in [f'cpu{i}' for i in cpus]:
                v=list(map(int,a[1:]));out[a[0]]=[sum(v[:8]),v[3]+v[4]]
    return out

def drive(op,raw,ts,ref):
    channel=queue.Queue();ref_time=time.monotonic_ns()+50_000_000;log=[]
    def producer():
        os.sched_setaffinity(0,{23})
        for i,v in enumerate(raw):
            due=ref_time+round(1e9*(ts[i]-ts[0]))
            delay=(due-time.monotonic_ns())*1e-9
            if delay>0:time.sleep(delay)
            arrived=time.monotonic_ns();channel.put((i,v,due,arrived))
    feed=threading.Thread(target=producer);feed.start()
    for _ in raw:
        i,v,due,arrived=channel.get()
        start=time.monotonic_ns();rgb=op.process(v,float(ts[i]));done=time.monotonic_ns()
        diff=np.abs(rgb.astype('i2')-ref[i].astype('i2'))
        log.append(dict(j=i,source_jitter_ms=(arrived-due)/1e6,queue_ms=(start-arrived)/1e6,proc_ms=(done-start)/1e6,age_ms=(done-due)/1e6,
            max_lsb=int(diff.max()),different=int((diff!=0).sum())))
    feed.join();return log

def run(tag):
    cv2.setNumThreads(1);torch.set_num_threads(1)
    cfg=HERE/'bm-frozen.json';w=HERE/'weights/train/frozen.json'
    while not cfg.is_file() or (tag=='five' and not w.is_file()):time.sleep(2)
    settings=json.loads(cfg.read_text())['train'];tiler=five_impl()
    net=five_net(tiler,'train') if tag=='five' else None
    if tag=='compact':
        model=Compact(50,20)
    m=sorted(DESIGN['folds']['holdout'])[0]
    rows={};monitored=sorted(os.sched_getaffinity(0));initial_load=source_clock(monitored);begin=time.monotonic()
    for start in [DESIGN['test'][0],DESIGN['test'][-1]]:
        with np.load(PARENT/'data/test'/m/f'{start}.npz') as ar:
            ts=ar['centers']
            for l,ms in LEVELS:
                if tag=='five':
                    raw=ar[f'raw_{l}'];ref=tiler.tiled_sequence(net,bilinear(raw),l,ms,False)
                    op=FiveHistory(net,tiler.bench,l,ms)
                elif tag=='compact':
                    raw=ar[f'raw_{l}'];probe=Compact(l,ms);ref=np.stack([probe.process(a,t) for a,t in zip(raw,ts)])
                    op=Compact(l,ms)
                else:
                    raw=ar[f'raw_{l}'];setting=settings[str(l)][tag];n,s,t=setting.split('-')
                    q=spatial(raw,l,ms,n,float(s));ref=temporal(q,l,ms) if t=='four' else q
                    op=Classical(setting,l,ms)
                run=drive(op,raw,ts,ref);rows[f'{start}-{l}']=run
                print(tag,start,l,'verified',max(r['max_lsb'] for r in run),flush=True)
    total=source_clock(monitored)
    summary={}
    for l,_ in LEVELS:
        group=[q for key,rs in rows.items() if key.endswith('-'+str(l)) for q in rs]
        warm=[x for x in group if x['j']>0]
        summary[l]=dict(warm_full_processing_ms=np.quantile([r['proc_ms'] for r in warm],[.5,.95,.99]).tolist(),
            first_processing_ms=[r['proc_ms'] for r in group if r['j']==0],actual_age_p95_ms=float(np.quantile([r['age_ms'] for r in group],.95)),
            count=len(group),under100ms=sum(r['age_ms']<=100 for r in group),under33ms=sum(r['age_ms']<=100/3 for r in group),
            max_lsb=max(r['max_lsb'] for r in group),changed_fraction=sum(r['different'] for r in group)/(len(group)*216*384*3))
    assert max(g['max_lsb'] for g in summary.values())<=1
    save_json(HERE/'timing'/f'{tag}.json',dict(method=tag,source=m,clock='CLOCK_MONOTONIC, actual FIFO capture replay, no reading or model construction charged',
        cpus=sorted(os.sched_getaffinity(0)),producer=23,torch_threads=1,wall_seconds=time.monotonic()-begin,
        cpu_total_busy={k:1-(v[1]-initial_load[k][1])/(v[0]-initial_load[k][0]) for k,v in total.items()},
        groups=summary,records=rows))
if __name__=='__main__':run(sys.argv[1])
