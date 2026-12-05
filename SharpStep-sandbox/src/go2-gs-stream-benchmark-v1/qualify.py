"""Matched TRAIN RGB evaluation for the realtime desktop implementations."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
O=Path(__file__).resolve().parent
R=O.parents[1]
sys.path[:0]=[str(R/'control_gs'),str(O.parent/'north-star-motion-dev-v1')]
from stream_restore_gs import FastGSDecoder, ResidualWienerDecoder
from restoration_gs import CORPUS,PREDICTIONS,RUN,rays,load_network,restore_frame
from gs_wiener import inverse

if __name__=='__main__':
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    fast,wiener=FastGSDecoder(),ResidualWienerDecoder()
    net=load_network(RUN/'shared.pt');grid=rays()
    groups={}
    for n in range(9,13):
        k=f'{n:02d}'
        with np.load(CORPUS/'frames'/f'{k}.npz') as a:
            raw=a['blur_20ms']; target=a['target']
        with np.load(PREDICTIONS/f'{k}.npz') as a:poses={m:a[m] for m in ['S_joint','C_joint']}
        cell={}
        for j in np.linspace(2,len(raw)-1,20).round().astype(int):
            pred={'raw':raw[j]}
            for m,p in poses.items():
                pred.update({f'fast/{m}':fast.restore(raw[j],p[j]),f'calibrated_wiener/{m}':wiener.restore(raw[j],p[j]),
                             f'wiener/{m}':inverse(raw[j],p[j]),f'cnn/{m}':restore_frame(raw,j,p[j],grid,net)})
            for arm,img in pred.items():
                err=(img[8:-8,8:-8].astype(np.float32)-target[j,8:-8,8:-8])/255.
                cell.setdefault(arm,[]).append(float(-10*np.log10(np.mean(err**2))))
        groups[k]={c:float(np.mean(s)) for c,s in cell.items()}
        print(k,groups[k],flush=True)
    result={'scope':'Separate TRAIN engineering qualification; 4 independent trajectories, 80 scored centers total. No test/validation quality scores. Calibrated Wiener learned on the entire source TRAIN split including these clips, CNN also trained there; fast specialist alone has these 4 groups held out from fitting. Scores characterize CPU candidates.',
            'per_clip':groups,'mean':{c:float(np.mean([g[c] for g in groups.values()])) for c in cell}}
    (O/'quality.json').write_text(json.dumps(result,indent=2)+'\n')
