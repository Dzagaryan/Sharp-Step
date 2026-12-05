from pathlib import Path
from collections import defaultdict
import json
import cv2,numpy as np
from diagnose import HERE,BASE
cv2.setNumThreads(1)
root=BASE/"odometry-restoration/physical-burst"
plans=json.loads((root/"design.json").read_text())
curve=np.arange(256,dtype='f4')/255
curve=np.where(curve<=.04045,curve/12.92,((curve+.055)/1.055)**2.4)
result={}
for ride,rows in plans.items():
    pairs=defaultdict(list)
    for w in rows:
        path=root/'obs'/ride/f"{w['block']}-{w['window']}.npz"
        with np.load(path) as z:frames=curve[z["rgb"]]
        for j in range(2,len(frames)-2):
            orig=frames[j]
            smooth=cv2.GaussianBlur(orig,(5,5),.7,borderType=cv2.BORDER_REFLECT101)
            for lag in (0,1,2):
                gt=frames[j+lag]
                e=[np.mean((v-gt)**2,dtype=np.float64) for v in (orig,smooth)]
                pairs[lag].append([w['block'],*e])
    out={}
    for lag,obs in pairs.items():
        a=np.array(obs);m=a[:,1:].mean(0)
        byblock={int(g):np.mean(a[a[:,0]==g,1:],0) for g in np.unique(a[:,0])}
        out[str(lag)]=dict(frames=len(a),identity_mse=float(m[0]),smoothed_mse=float(m[1]),
            delta_pooled_psnr_db=(float(10*np.log10(m[0]/m[1])) if m[0]>0 else None),
            smooth_wins=int((a[:,1]>a[:,2]).sum()),ties=int((a[:,1]==a[:,2]).sum()),
            winning_blocks=sum(bool(v[0]>v[1]) for v in byblock.values()),blocks=len(byblock))
    result[ride]=out
(HERE/'ranking.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
