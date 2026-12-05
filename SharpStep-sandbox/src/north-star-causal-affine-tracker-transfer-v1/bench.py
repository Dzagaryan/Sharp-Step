from pathlib import Path
import argparse,os
import numpy as np
import cv2
from transfer import D,SOURCE,estimate,rd,wr
def run(cpu,dest):
    os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1);tm={};detail=[]
    for scene in ('natural','board'):
        tm[scene]={}
        for grp in ('own','common'):
            table={}
            for fn in sorted((D/'canonical'/'scores'/scene).glob('*.json')):
                z=rd(fn);q=np.asarray(z['xy0'][grp],dtype='f4').reshape(-1,2)
                if not len(q):continue
                with np.load(SOURCE/'output'/scene/(z['name']+'.npz')) as b:
                    im=b['photon8'];gray=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in im]
                for m in (False,True) if len(detail)%4 else (True,False):
                    from hashlib import sha256
                    x,v,l,tim=estimate(gray,q,m);key='local_affine' if m else 'original_LK'
                    assert sha256(x.tobytes()+v.tobytes()+l.tobytes()).hexdigest()==z['methods']['photon8'][grp][key]['track_hash']
                    rec=dict(scene=scene,group=grp,name=z['name'],n=len(q),mode=key,init=tim[0],update=tim[1:]);detail.append(rec)
                    table.setdefault(key,[]).extend(tim[1:])
            ts=[v for v in detail if v['scene']==scene and v['group']==grp];ns=[v['n'] for v in ts]
            tm[scene][grp]=dict(points=[min(ns),max(ns)],methods={k:dict(p95=float(np.percentile(v,95)),p50=float(np.median(v)),n=len(v)) for k,v in table.items()})
    wr(dest,dict(source='isolated sequential F8+Photon, CPU '+str(cpu),summary=tm,measurements=detail))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest',type=Path);p.add_argument('--cpu',type=int,default=23);v=p.parse_args();run(v.cpu,v.dest)
