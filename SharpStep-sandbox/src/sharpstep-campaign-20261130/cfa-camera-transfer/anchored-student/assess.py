"""Fully registered old-window development, exact parent and limited nonlinear correction."""
import sys
import time
import json
import cv2
import numpy as np
import torch
from core import HERE,PARENT,PREVIOUS,Features,Residual
sys.path.insert(0,str(PARENT/'competitors'))
from paths import DESIGN,LEVELS,save_json,module
from camera_score import Reference
sys.path.insert(0,str(PREVIOUS))
prev=module('student_old_evaluator_helpers',PREVIOUS/'development.py')
from linear_ceiling import predict

def model(fold,step,k):
    obj=Residual().eval().to(memory_format=torch.channels_last)
    obj.load_state_dict(torch.load(HERE/'weights'/fold/f'{step}-{k}.pt',map_location='cpu',weights_only=True))
    return obj

def front(raw,ts,fold,l,ms):
    state=Features(fold);seq=[state.frame(v,t,l,ms) for v,t in zip(raw,ts)]
    x=np.stack([f for _,f in seq]);base=np.stack([b for b,_ in seq])
    return base,x

@torch.inference_mode()
def rgb(net,x,l,ms,current=False):
    packed=torch.from_numpy(x).permute(0,3,1,2).contiguous(memory_format=torch.channels_last)
    return prev.outputs(net,packed,l,ms,current)

def run(lane,lanes):
    pe=prev.original_evaluator();cv2.setNumThreads(1);torch.set_num_threads(1)
    identity=Residual().eval().to(memory_format=torch.channels_last)
    for f,test in [('train','holdout'),('holdout','train')]:
        ready=HERE/'weights'/f/'3200.json';reg=HERE/f'linear-{f}.json'
        while not (ready.is_file() and reg.is_file()):time.sleep(1)
        betas=json.loads(reg.read_text())
        modes=('current','history','distilled')
        nets={(k,s):model(f,s,k) for k in modes for s in (1600,3200)}
        for m,start in [(m,s) for s in (123,442,636) for m in sorted(DESIGN['folds'][test])][lane::lanes]:
            out=HERE/'development'/m/f'{start}.json'
            if out.is_file():continue
            ref=Reference(m,pe.cam);result={}
            with np.load(PARENT/'data/test'/m/f'{start}.npz') as ar:
                gt=ar['sharp'];ts=ar['centers'];ro,fb=ref.rotations(ts);match={}
                for l,ms in LEVELS:
                    vals={};base,x=front(ar[f'raw_{l}'],ts,f,l,ms)
                    noop=rgb(identity,x,l,ms);assert np.array_equal(noop,base)
                    vals['anchor']=prev.score(pe.cam,base,gt,ref,ro,fb,start)
                    archived=json.loads((PARENT/'scores'/m/f'{start}.json').read_text())['results'][str(l)]['camera']['quality']['rgb']['db'][0]
                    difference=vals['anchor']['quality']['rgb']['db'][0]-archived;assert abs(difference)<.001
                    match[l]=dict(identity_color_values=int(base.size),max_lsb=0,archived_reference_full_db_difference=difference)
                    for (k,s),net in nets.items():
                        v=rgb(net,x,l,ms,k=='current')
                        vals[f'{k}-{s}']=prev.score(pe.cam,v,gt,ref,ro,fb,start)
                    fit,ceiling=predict(x,gt,betas[str(l)]['beta'])
                    vals['fixed_linear']=prev.score(pe.cam,fit,gt,ref,ro,fb,start)
                    # Oracle is a photometric diagnostic. Do not feed fitted truth to a geometry/online claim.
                    q=pe.cam.metrics(ceiling,gt);q['sse']=float(np.square(ceiling.astype('f4')-gt).sum(dtype='f8'))
                    vals['oracle_tile']=dict(quality=q)
                    result[l]=vals
            save_json(out,dict(mission=m,fold=f,start=start,results=result,identity=match))
            print(m,start,flush=True)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
