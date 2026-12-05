"""Old camera TEST is now development only. No path to new pilot windows here."""
import sys
import time
import json
import cv2
import numpy as np
import torch
from api import HERE,PARENT,BASE,History,Student
sys.path.insert(0,str(PARENT/'competitors'))
from paths import DESIGN,MISSIONS,LEVELS,save_json,sha,module
from camera_score import Reference

STARTS=(123,442,636)
MODES=('spatial','causal','distilled')
def model(fold,step,mode):
    net=Student().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(HERE/'weights'/fold/f'{step}-{mode}.pt',map_location='cpu',weights_only=True))
    return net

def front(raw,ts,l,ms):
    state=History()
    return torch.from_numpy(np.stack([state.update(code,t,l,ms) for code,t in zip(raw,ts)])).permute(0,3,1,2).contiguous(memory_format=torch.channels_last)

@torch.inference_mode()
def outputs(net,packed,l,ms,spatial):
    m=packed.new_tensor([[l,ms]]).expand(len(packed),2)
    pred=torch.cat([net(a,b,spatial) for a,b in zip(packed.split(3),m.split(3))])
    return pred.mul(255).round().clamp(0,255).byte().permute(0,2,3,1).contiguous().numpy()

def original_evaluator():
    sys.path.append(str(BASE.parents[1]/'cache/jeplo-venv/lib/python3.11/site-packages'))
    return module('causal_student_original_optical_geometry',PARENT/'evaluate.py')

def score(cam,rgb,gt,ref,ro,fb,start):
    q=cam.metrics(rgb,gt);q['sse']=float(np.square(rgb.astype('f4')-gt).sum(dtype='f8'))
    return dict(quality=q,pose=cam.pose(rgb,ref.K,ro,fb,start))

def run(lane,lanes):
    pe=original_evaluator()
    cv2.setNumThreads(1);torch.set_num_threads(1)
    folds=DESIGN['folds']
    for step in (1600,2400):
        for f,test in [('train','holdout'),('holdout','train')]:
            while not (HERE/'weights'/f/f'{step}.json').is_file():time.sleep(1)
            nets={k:model(f,step,k) for k in MODES}
            for m,start in [(m,s) for s in STARTS for m in sorted(folds[test])][lane::lanes]:
                dst=HERE/'development'/str(step)/m/f'{start}.json'
                if dst.is_file():continue
                with np.load(PARENT/'data/test'/m/f'{start}.npz') as ar:
                    ts=ar['centers'];gt=ar['sharp'];ref=Reference(m,pe.cam);ro,fb=ref.rotations(ts);result={}
                    for l,ms in LEVELS:
                        packed=front(ar[f'raw_{l}'],ts,l,ms);arm={}
                        for k,net in nets.items():
                            rgb=outputs(net,packed,l,ms,k=='spatial')
                            arm[k]=score(pe.cam,rgb,gt,ref,ro,fb,start)
                        result[l]=arm
                save_json(dst,dict(mission=m,start=start,fold=f,results=result));print(step,m,start,flush=True)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
