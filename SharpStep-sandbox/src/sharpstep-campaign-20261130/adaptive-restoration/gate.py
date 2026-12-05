from pathlib import Path
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
H,W,T=216,384,24
def tile_means(v):
    return v.reshape(H//T,T,W//T,T,-1).mean(axis=(1,3),dtype=np.float64)

def features(raw,classic,network):
    raw=raw.astype("f4")/255.;classic=classic.astype("f4")/255.;network=network.astype("f4")/255.
    delta=network-classic
    signals=[classic.mean(2),classic.mean(2)**2,np.abs(delta).mean(2),(delta**2).mean(2),
        np.abs(raw-classic).mean(2),np.abs(raw-network).mean(2),
        np.ptp(classic,axis=2),np.ptp(network,axis=2)]
    for frame in (classic,network,raw):
        gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
        for scale in (.7,2.5):
            smooth=cv2.GaussianBlur(gray,(0,0),scale)
            signals.append(abs(gray-smooth))
    local=tile_means(np.stack(signals,axis=-1)).astype("f4").reshape(-1,len(signals))
    return np.concatenate([local,np.broadcast_to(local.mean(0),(len(local),local.shape[1]))],axis=1)

def objective(classic,network,sharp):
    delta=network.astype("f4")-classic
    den=tile_means(np.mean(delta**2,axis=2))[...,0].ravel()
    dot=tile_means(np.mean((sharp.astype("f4")-classic)*delta,axis=2))[...,0].ravel()
    return dot,den

def mix(classic,network,weight):
    weight=np.asarray(weight,dtype="f4").clip(0,1)
    if weight.ndim:
        weight=np.repeat(np.repeat(weight.reshape(H//T,W//T),T,0),T,1)[:,:,None]
    return np.rint(classic+(network.astype("f4")-classic)*weight).clip(0,255).astype("u1")
