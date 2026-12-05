"""Verifies noise suppression on an identified training clip and an analytic noise draw."""
from paths import HERE,MISSIONS,save_json
from bm import block_filter,reconstruct,ev
import numpy as np
import cv2

def main():
    cv2.setNumThreads(1)
    rng=np.random.default_rng(42);clean=np.full((44,60,4),12.,dtype='f4')
    noisy=clean+rng.normal(0,1,clean.shape).astype('f4');out=block_filter(noisy,1.)
    blank=dict(input_mse=float(np.square(noisy-clean).mean()),restored_mse=float(np.square(out-clean).mean()),mean_error=float(np.mean(out-clean)))
    assert blank['restored_mse']<.10*blank['input_mse']
    p=HERE/'development'/MISSIONS[0]/'148.npz';variants={}
    with np.load(p) as a:
        raw=a['raw_50'][:2];gt=a['sharp'][:2]
        r8=ev.to8((raw.astype('f4')-128)*(255./3840));bil=np.stack([cv2.cvtColor(a,cv2.COLOR_BayerRGGB2RGB) for a in r8])
        for name,val in [('bilinear',bil)]+[(f'ff-{s}',ev.bm3d(bil,50,20,s)) for s in [.7,2.,8.,32.]]+[(n,np.stack([reconstruct(x,50,20,n,1.) for x in raw])) for n in ('joint','separate')]:
            variants[name]=dict(mse_to_reference=float(np.square(val.astype('f4')-gt).mean()),mse_change_from_bilinear=float(np.square(val.astype('f4')-bil).mean()))
    save_json(HERE/'bm-sanity.json',dict(analytic=blank,mission=MISSIONS[0],start=148,frames=[0,1],condition='50/20',train=variants))
if __name__=='__main__':main()
