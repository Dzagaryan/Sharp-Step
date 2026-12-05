"""Blind estimate of the white electron count from linear RGB8 shot/read noise."""
import cv2
import numpy as np

def features(raw):
    # Thinning reduces latency. Mixing all three independent RGB channels preserves channel-specific brightness.
    x=np.asarray(raw,dtype="f4")/255.
    a,b,c,d=x[::2,::2],x[::2,1::2],x[1::2,::2],x[1::2,1::2]
    mean=(a+b+c+d)*.25
    high=np.abs((a-b-c+d)*.5)
    coarse=cv2.blur(mean,(5,5))
    texture=np.abs(coarse-cv2.blur(coarse,(7,7)))
    features=[]
    for low,hi in ((.04,.18),(.18,.34),(.34,.52),(.52,.72),(.72,.91)):
        ok=(coarse>=low)&(coarse<hi)
        if ok.sum()<96:
            ok=(coarse>.05)&(coarse<.90)
        if ok.sum()<96:
            ok=np.ones(coarse.shape,bool)
        sub=texture[ok]
        q=np.quantile(sub,.45)
        keep=ok&(texture<=q)
        mu=max(float(coarse[keep].mean()),1/255)
        hf=high[keep]
        typical=max(float(np.median(hf)/.67448975),1/510)
        var=typical**2
        photons=(mu+np.sqrt(mu*mu+36*var))/(2*var)
        features.extend((np.log(np.clip(photons,8,50000)),mu,float(sub.mean())))
    return np.array(features)

def fit(x,y):
    x=np.asarray(x);y=np.log(y)
    center=x.mean(0);sd=x.std(0).clip(.001)
    z=(x-center)/sd
    # Ridge in log space fixes texture-/quantization-dependent calibration across windows.
    weight=np.linalg.solve(z.T@z+np.eye(z.shape[1])*len(y)*.02,z.T@(y-y.mean()))
    return dict(center=center.tolist(),sd=sd.tolist(),weights=weight.tolist(),intercept=float(y.mean()))

def predict(x,params):
    z=(np.asarray(x)-params["center"])/params["sd"]
    return np.exp(np.clip(params["intercept"]+z@params["weights"],np.log(8),np.log(30000)))
