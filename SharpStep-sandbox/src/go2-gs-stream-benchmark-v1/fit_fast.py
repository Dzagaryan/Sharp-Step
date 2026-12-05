from pathlib import Path
import sys
import cv2
import numpy as np
from hashlib import sha256
import json

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT/'control_gs'))
from stream_restore_gs import FastGSDecoder
from restoration_gs import CORPUS, PREDICTIONS

cv2.setNumThreads(1)
decoder=FastGSDecoder(np.zeros(3))
gram=np.zeros((3,3))
rhs=np.zeros(3)
paths={}
design=json.loads((CORPUS/'design.json').read_text())
for i in range(1,9):
    key=f'{i:02d}'
    assert design['clips'][i-1]['split']=='train' and design['clips'][i-1]['clip_id']==key
    img=CORPUS/'frames'/f'{key}.npz'; pose=PREDICTIONS/f'{key}.npz'
    paths[key]=[sha256(p.read_bytes()).hexdigest() for p in (img,pose)]
    with np.load(img) as frames, np.load(pose) as p:
        raw,target=frames['blur_20ms'],frames['target']
        for name in ('S_joint','C_joint'):
            poses=p[name]
            for j in range(12,133,20):
                b=decoder.basis(raw[j],poses[j])
                X=np.column_stack([x[4:-4:4,4:-4:4].ravel() for x in b]).astype(np.float64)
                y=(target[j,4:-4:4,4:-4:4].astype(np.float32)-raw[j,4:-4:4,4:-4:4]).ravel()
                gram+=X.T@X
                rhs+=X.T@y
coef=np.linalg.solve(gram+.002*np.diag(gram).mean()*np.eye(3),rhs)
np.save(OUT/'fast-weights.npy',coef)
(OUT/'fast-training.json').write_text(json.dumps({'ids':list(paths),'input_sha256':paths,'coefficients':coef.tolist()},indent=2)+'\n')
print(coef)
