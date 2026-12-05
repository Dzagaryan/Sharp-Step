"""Access to new images is gated by signed development choice and real receiver clocks."""
import json
import os
import sys
import tarfile
import time
import cv2
import numpy as np
import torch
from core import HERE,PARENT,BASE,PREVIOUS
sys.path.insert(0,str(PARENT/'competitors'))
from paths import DESIGN,MISSIONS,LEVELS,save_json,sha,five_impl
from camera_score import Reference,bilinear,five_net
from assess import model,front,rgb,prev
from bank import source
STARTS=(135,225,249,301,394,466,527,576,600)
def decision():
    d=HERE/'DECISION.json'
    while not d.is_file():time.sleep(1)
    v=json.loads(d.read_text())
    if not v['enter_new_windows']:raise SystemExit('Development gate closed; no new images opened.')
    return v

def freeze():
    d=decision();spec=json.loads((HERE/'development.json').read_text())
    weights={f:{k:sha(HERE/'weights'/f/f'{spec["step"]}-{k}.pt') for k in ('current','history','distilled')} for f in DESIGN['folds']}
    since={n for k in ('train','previous_test','test') for s in DESIGN[k] for n in range(s,s+12)}
    assert not since.intersection(n for s in STARTS for n in range(s,s+12))
    save_json(HERE/'FROZEN.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),choice=d['candidate'],folds=DESIGN['folds'],new_starts=STARTS,
      decision=sha(HERE/'DECISION.json'),weights=weights,scorer=sha(HERE/'confirmation.py'),seed=371426))

def approved():
    decision()
    while not (HERE/'FROZEN.json').is_file():time.sleep(1)
    return json.loads((HERE/'FROZEN.json').read_text())

def capture(lane,lanes):
    fixed=approved();assert fixed['scorer']==sha(HERE/'confirmation.py')
    for m in MISSIONS[lane::lanes]:
        X,Y,sen=source.geometry(m)
        with tarfile.open(source.acq.CACHE/m/'hdr_frames.tar') as arch:
            for start in STARTS:
                dst=HERE/'fresh/raw'/m/f'{start}.npz'
                if dst.is_file():continue
                dst.parent.mkdir(parents=True,exist_ok=True)
                ts=sen['timestamp'][start:start+12]-sen['timestamp'][0]
                ids=np.arange(start,start+12);assert np.max(abs(np.diff(ts)-.1))<.002 and np.all(np.diff(sen['sequence_id'][ids])==1)
                clean=source.signal(arch,start,X,Y);obj=dict(sharp=source.acq.to8(clean*255),centers=ts,ids=ids)
                for l,ms in LEVELS:obj[f'raw_{l}']=source.capture(clean,371426,MISSIONS.index(m),start,l,ms)[0]
                tmp=dst.with_suffix('.tmp.npz');np.savez(tmp,**obj);tmp.replace(dst)
        print('acquired',m,flush=True)

def score(kind,lane,lanes,threads):
    fixed=approved();assert fixed['scorer']==sha(HERE/'confirmation.py')
    # Preserve the input modules' import order, then explicitly set the measurement thread budgets.
    pe=prev.original_evaluator();cv2.setNumThreads(1);torch.set_num_threads(threads)
    if kind=='five':tiler=five_impl()
    else:
        sys.path.insert(0,str(PARENT/'competitors'));from bm import spatial,temporal
    rule=json.loads((PARENT/'competitors/bm-frozen.json').read_text())
    k,st=fixed['choice'].split('-');step=int(st)
    for f,test in [('train','holdout'),('holdout','train')]:
        if kind=='five':deep=five_net(tiler,f)
        else:
            nets={tag:model(f,step,tag) for tag in ('current','history','distilled')}
            for tag in nets:assert sha(HERE/'weights'/f/f'{step}-{tag}.pt')==fixed['weights'][f][tag]
        refs={}
        for m,start in [(m,s) for s in STARTS for m in sorted(DESIGN['folds'][test])][lane::lanes]:
            dst=HERE/'fresh/scores'/kind/m/f'{start}.json'
            if dst.exists():continue
            p=HERE/'fresh/raw'/m/f'{start}.npz'
            while not p.is_file():time.sleep(1)
            if m not in refs:refs[m]=Reference(m,pe.cam)
            ref=refs[m];res={}
            with np.load(p) as ar:
                gt=ar['sharp'];ts=ar['centers'];ro,fb=ref.rotations(ts)
                for l,ms in LEVELS:
                    codes=ar[f'raw_{l}']
                    if kind=='five':outputs={'five':tiler.tiled_sequence(deep,bilinear(codes),l,ms,False)}
                    else:
                        anchor,x=front(codes,ts,f,l,ms);outputs={'anchor':anchor}
                        for tag,net in nets.items():outputs[tag]=rgb(net,x,l,ms,tag=='current')
                        method,sigma,_=rule[f][str(l)]['four'].split('-')
                        outputs['bm4']=temporal(spatial(codes,l,ms,method,float(sigma)),l,ms)
                    res[l]={tag:prev.score(pe.cam,img,gt,ref,ro,fb,start) for tag,img in outputs.items()}
            save_json(dst,dict(mission=m,trained=f,start=start,payload=sha(p),results=res));print(kind,m,start,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    elif sys.argv[1]=='capture':capture(int(sys.argv[2]),int(sys.argv[3]))
    else:score(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
