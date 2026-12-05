"""Calibrate endpoint scoring on known translations of analytic textures and real render patches."""
import json
from pathlib import Path
import cv2
import numpy as np
from methods import track,aggregate

HERE=Path(__file__).resolve().parent
TRACK=HERE.parent/'track-confirm'
X,Y=np.meshgrid(np.arange(384,dtype='f4'),np.arange(216,dtype='f4'))


def analytic(seed):
    rng=np.random.default_rng(seed)
    f=rng.uniform(-.113,.113,(18,2))
    angles=rng.uniform(-np.pi,np.pi,len(f))
    amps=rng.uniform(5,11,len(f))
    def frame(dx,dy):
        # All source frequencies are below the 2-D Nyquist limit.
        a=np.full_like(X,128.)
        for (u,v),phase,amp in zip(f,angles,amps):
            a+=amp*np.cos(2*np.pi*((X-dx)*u+(Y-dy)*v)+phase)
        return np.clip(a.round(),0,255).astype('u1')
    return frame


def from_image(img):
    def frame(dx,dy):
        return cv2.remap(img,X-np.float32(dx),Y-np.float32(dy),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
    return frame


def run():
    rows=[]
    for idx,key in enumerate(('01','08','15')):
        with np.load(TRACK/'observations'/f'{key}.npz') as z:
            i=np.flatnonzero(z['frame_ids']==24)[0]
            img=cv2.cvtColor(z['sharp'][i],cv2.COLOR_RGB2GRAY)
        for kind,fun in [('recorded',from_image(img)),('analytic',analytic(61108+idx))]:
            src=fun(0.,0.)
            for v in [(.35,-.20),(1.,.5),(4.,-.75),(8.,1.)]:
                for sign in (-1,1):
                    delta=np.float32(v)*sign
                    motion=np.arange(12,dtype='f4')[:,None]*delta
                    frames=[fun(float(dx),float(dy)) for dx,dy in motion]
                    mask=np.zeros_like(src)
                    mask[9:-9,9:-9]=255
                    corners=cv2.goodFeaturesToTrack(src,maxCorners=96,qualityLevel=.02,minDistance=6,mask=mask)[:,0]
                    known=corners[None]+motion[:,None]
                    within=((known[...,0]>=9)&(known[...,0]<375)&(known[...,1]>=9)&(known[...,1]<207)).all(0)
                    known=known[:,within]
                    # Independent check of the 192-wide convention, zero error and injected .040 native px.
                    initial=known[0].astype('f8')
                    oracle=initial+motion[-1].astype('f8')
                    eps=np.linalg.norm(oracle-known[-1],axis=1).max()
                    assert eps<2e-5
                    injected=np.linalg.norm(oracle+[.040,0]-known[-1],axis=1).mean()/2
                    assert abs(injected-.020)<1.e-5
                    methods={a:aggregate(track(frames,known,a)) for a in ('lk','dis')}
                    rows.append(dict(clip=key,texture=kind,delta=delta.tolist(),n=len(initial),methods=methods,
                                     oracle_max_native=float(eps),injection_px192=float(injected)))
        print('calibrated',key,flush=True)
    (HERE/'translation-results.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
