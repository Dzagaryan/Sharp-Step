"""Both competitors receive each assigned payload exactly once, in causal order."""
import json
import os
import sys
import time
import cv2
import numpy as np
import torch
from paths import HERE,PARENT,BASE,DESIGN,LEVELS,MISSIONS,module,five_impl,save_json,sha

class Reference:
    def __init__(self,mission,cam):
        self.cam=cam
        attrs,sensor=cam.read(cam.CACHE/mission,'hdr_front',['timestamp'])
        sa,imu=cam.read(cam.CACHE/mission,'stim320_imu',['timestamp','ang_vel'])
        _,body=cam.read(cam.CACHE/mission,'anymal_imu',['timestamp','ang_vel'])
        t0=sensor['timestamp'][0]
        self.ti,self.tb=imu['timestamp']-t0,body['timestamp']-t0
        axes=np.asarray(json.loads((BASE/'anymal-target-at-time/calibration.json').read_text())['body_to_camera'])
        self.driver=body['ang_vel']@axes.T
        self.stim=(cam.frame(attrs)*cam.frame(sa).inv()).apply(imu['ang_vel'])
        self.K=np.array(attrs['camera_info']['K'],dtype=float).reshape(3,3)
        self.K[:2]/=4;self.K[:2,2]-=.375;self.K[0,2]-=48;self.K[1,2]-=52

    def rotations(self,ts):
        def rel(clock,w):
            r=self.cam.attitude(clock,w,ts[[0,-1]])
            return r[0].inv()*r[1]
        return rel(self.ti,self.stim),rel(self.tb,self.driver)

def five_net(tiler,fold):
    net=tiler.bench.FiveFrames(False).eval().to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(HERE/'weights'/fold/'y.pt',map_location='cpu',weights_only=True))
    return net

def bilinear(raw):
    sensor=np.rint((raw.astype('f4')-128)*(255./3840)).clip(0,255).astype('u1')
    return np.stack([cv2.cvtColor(a,cv2.COLOR_BayerRGGB2RGB) for a in sensor])

def run(kind,lane,lanes,threads,help_from_end=False):
    sys.path.append(str(BASE.parents[1]/"cache/jeplo-venv/lib/python3.11/site-packages"))
    # Instantiate the original evaluator before loading the calibration module to avoid archived sys.path collisions.
    pe=module('competitor_camera_parent',PARENT/'evaluate.py')
    cv2.setNumThreads(1);torch.set_num_threads(threads)
    if kind=='five':
        tiler=five_impl()
    else:
        from bm import spatial,temporal
    phases=[('train','holdout'),('holdout','train')]
    if help_from_end:phases.reverse()
    for fold,test in phases:
        ready=HERE/('bm-frozen.json' if kind=='bm' else f'weights/{fold}/frozen.json')
        while not ready.exists():time.sleep(2)
        frozen=json.loads(ready.read_text())
        if kind=='five':net=five_net(tiler,fold)
        jobs=[(m,s) for s in DESIGN['test'] for m in sorted(DESIGN['folds'][test])]
        references={}
        assigned=list(enumerate(jobs))[lane::lanes]
        if help_from_end:assigned.reverse()
        for idx,(m,start) in assigned:
            p=PARENT/'data/test'/m/f'{start}.npz'
            dst=HERE/'scores'/kind/m/f'{start}.json'
            if dst.is_file():continue
            if help_from_end:
                # The original three scorers visit this fold in increasing strided order.
                # Reserve their first three uncompleted windows per lane so no window is computed twice.
                ahead=[(HERE/'scores'/kind/k/f'{s}.json').is_file() for k,s in jobs[idx%3:idx:3]]
                first_fold=[(HERE/'scores'/kind/k/f'{s}.json').is_file() for s in DESIGN['test'] for k in sorted(DESIGN['folds']['holdout'])]
                if ahead.count(False)<3 and (fold=='train' or all(first_fold[idx%3::3])): continue
            if m not in references:references[m]=Reference(m,pe.cam)
            ref=references[m]
            result={}; timing={}
            with np.load(p) as ar:
                gt=ar['sharp'];ts=ar['centers'];rot,fb=ref.rotations(ts)
                for l,ms in LEVELS:
                    raw=ar[f'raw_{l}']
                    t=time.monotonic();outs={};sec={}
                    if kind=='five':
                        outs['camera_five']=tiler.tiled_sequence(net,bilinear(raw),l,ms,False)
                        sec['camera_five']=time.monotonic()-t
                    else:
                        choices=frozen[fold][str(l)]
                        selected=[choices['direct'].split('-'),choices['four'].split('-')]
                        for mode,sigma in dict.fromkeys((n,v) for n,v,_ in selected):
                            t=time.monotonic();rgb=spatial(raw,l,ms,mode,float(sigma));cost=time.monotonic()-t
                            for n,v,stage in selected:
                                if (n,v)!=(mode,sigma):continue
                                t=time.monotonic()
                                outs['camera_bm_'+stage]=temporal(rgb,l,ms) if stage=='four' else rgb
                                sec['camera_bm_'+stage]=cost+time.monotonic()-t
                    result[l]={}
                    for tag,rgb in outs.items():
                        assert rgb.dtype==np.uint8 and rgb.shape==gt.shape
                        q=pe.cam.metrics(rgb,gt);q['sse']=float(np.square(rgb.astype('f4')-gt).sum(dtype='f8'))
                        result[l][tag]=dict(quality=q,pose=pe.cam.pose(rgb,ref.K,rot,fb,start))
                    timing[l]=sec
            save_json(dst,dict(mission=m,trained=fold,start=start,centers=ts.tolist(),sensor=sha(p),
                freeze=sha(ready),results=result,processing_seconds=timing))
            print(kind,m,start,flush=True)

if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),'--help-from-end' in sys.argv[5:])
