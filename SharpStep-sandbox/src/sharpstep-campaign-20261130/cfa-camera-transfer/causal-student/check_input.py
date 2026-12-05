"""Independent before/after sanity controls on old camera development only."""
import json
import sys
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from api import HERE,PARENT,Student,phases,History,bilinear_kernel
sys.path.insert(0,str(PARENT/'competitors'))
from paths import DESIGN,MISSIONS,LEVELS,save_json

def main():
    cv2.setNumThreads(1);torch.set_num_threads(1)
    rng=np.random.default_rng(9987);mosaic=rng.integers(0,256,(216,384),dtype='u1')
    code=np.rint(128+mosaic*(3840/255)).astype('u2')
    q=phases(code)
    for k in range(4):np.testing.assert_array_equal(q[:,:,k],((code[k//2::2,k%2::2].astype('f4')-128)/3840))
    x=torch.from_numpy(q).permute(2,0,1)[None]
    neutral=F.pixel_shuffle(F.conv2d(F.pad(x,(1,1,1,1),'reflect'),bilinear_kernel()),2)[0].permute(1,2,0).numpy()
    ref=cv2.cvtColor(mosaic,cv2.COLOR_BayerRGGB2RGB)
    err=np.abs(neutral[4:-4,4:-4]*255-ref[4:-4,4:-4])
    assert err.max()<.55
    constant=np.empty((216,384),'u2')
    for k,val in enumerate([2230,1100,1100,321]):constant[k//2::2,k%2::2]=val
    a=phases(constant);x=torch.from_numpy(a).permute(2,0,1)[None]
    flat=F.pixel_shuffle(F.conv2d(F.pad(x,(1,1,1,1),'reflect'),bilinear_kernel()),2)[0].permute(1,2,0).numpy()
    np.testing.assert_allclose(flat.mean((0,1),dtype='f8'),(np.array([2230,1100,321])-128)/3840,atol=1e-6)
    forbidden={n for group in ('train','previous_test','test') for st in DESIGN[group] for n in range(st,st+12)}
    new=[]
    for st in range(100,689):
        if not forbidden.intersection(range(st,st+12)):
            new.append(st);forbidden.update(range(st,st+12))
    assert new==[135,225,249,301,394,466,527,576,600]
    v={}
    for f in ('train','holdout'):
        for step in (1600,2400):
            a=json.loads((HERE/'weights'/f/f'{step}.json').read_text())
            assert a['params']==sum(p.numel() for p in Student().parameters())
            v[f'{f}-{step}']=dict(sha=a['indices'],draws=step*18,params=a['params'],train_seconds=a['wall_s'])
    save_json(HERE/'support.json',dict(learning=v,matched_current_sites=8*12*360*40*40,matched_original_target_channels=8*12*360*40*40*3,
        teacher_labels=8*12*360,raw_phase_map='R,G1,G2,B',fixed_skip_max_error_8bit_interior=float(err.max()),
        future_windows=new,missions=8,training_raw_rate_hz=10,actual_calibrated_current_site_frames=8*12*12*3))
if __name__=='__main__':main()
