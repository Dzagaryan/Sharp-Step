import json
import tarfile
import cv2
import numpy as np
from inputs import HERE,CACHE,SPEC,inputs,packet,images
from measure import features,select,history,prediction
from pointing_fusion import fuse_recent_flow

cv2.setNumThreads(1)
axes=np.array(json.loads((HERE/'calibration.json').read_text())['body_to_camera'])
sift=cv2.SIFT_create(nfeatures=650)
count=0; maximum=0
for tag in SPEC['holdout']:
    data=inputs(tag)
    with tarfile.open(CACHE/tag/'hdr_frames.tar') as arc:
        # Verify byte-equivalent historical predictor, using only three already-visible images.
        for j in (106,696):
            ids=np.arange(j-2,j+1)
            ts=data['cam'][ids]
            p,d,response=features((ims:=images(arc,ids))[-1],sift)
            p=p[select(p,response)]
            motion=packet(data,ts[-1],ts[-1]+.090,axes)
            cv2.setRNGSeed(31)
            pred=prediction(ims,p,ts,motion)['fusion1']
            cv2.setRNGSeed(31)
            _,vel,_,_=history(ims,p,ts,motion)
            actual=fuse_recent_flow(motion,p,ts[-2],ts[-1],ts[-1]+.100,vel)
            count+=len(p)
            maximum=max(maximum,np.abs(pred-actual).max())
assert maximum<1e-9
print(json.dumps(dict(heldout_historical_windows=8,points=count,max_diff_px=float(maximum)),indent=2))
