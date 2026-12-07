"""A hard RGB selector with nested, measurable decisions from available camera data."""
import cv2
import numpy as np
import torch

CONDITIONS=("no_commands","no_sensors","no_path")
LEVELS={"constant":1,"image":10,"image_difference":40,"full":120}
SHAPE=(5,2,4,3)
EDGES=np.array((2.,5.,12.,24.))


def observed_texture(image):
    rgb=image.astype("f4")
    luma=rgb@np.array([.2126,.7152,.0722],dtype="f4")
    smooth=cv2.blur(luma,(3,3),borderType=cv2.BORDER_REPLICATE)
    pad=np.pad(smooth,1,mode="edge")
    dx=.5*(pad[1:-1,2:]-pad[1:-1,:-2])
    dy=.5*(pad[2:,1:-1]-pad[:-2,1:-1])
    texture=np.searchsorted(EDGES,np.maximum(np.abs(dx),np.abs(dy)),side="right")
    yy,xx=np.indices(luma.shape)
    h,w=luma.shape
    rim=(np.minimum.reduce([xx,yy,w-1-xx,h-1-yy])<12)
    return 2*texture+rim


def activities(maps,sensors,commands):
    p=maps[:,0] if maps.ndim==5 else maps
    pts=p.new_tensor([(u,v,1.) for v in (0.,107.5,215.) for u in (0.,191.5,383.)]).T
    ray=p@pts
    positions=ray[:,:,:2]/ray[:,:,2:3]
    length=positions.diff(dim=1).norm(dim=2).sum(1).mean(1)
    def rms(stream):return (stream[:,-1]-stream[:,0]).square().mean(1).sqrt()
    return dict(no_path=length,no_sensors=rms(sensors),no_commands=rms(commands))


def bins(visual,off,on,condition,activity):
    delta=np.abs(on.astype("i2")-off.astype("i2")).max(2)
    disagreement=np.searchsorted((.5,1.5,3.5),delta)
    thresholds=(2.,8.) if condition=="no_path" else (.25,1.)
    state=int(np.searchsorted(thresholds,activity,side="right"))
    return (visual*4+disagreement)*3+state


def restore(observed_rgb,off,on,condition,activity,decisions,level="full"):
    cell=bins(observed_texture(observed_rgb),off,on,condition,activity)
    idx=cell//(120//LEVELS[level])
    return np.where(np.asarray(decisions[level],dtype=bool)[idx,None],on,off)


def statistics(off,on,target,cell):
    d=on.astype("i4")-off.astype("i4")
    e=target.astype("i4")-off.astype("i4")
    before=(e*e).sum(2)
    after=((e-d)**2).sum(2)
    reward=before-after
    den=off.size
    counts=np.bincount(cell.ravel(),minlength=120)
    gains=np.bincount(cell.ravel(),weights=reward.ravel(),minlength=120).astype("i8")
    if gains.sum()!=reward.sum() or counts.sum()!=den//3:
        raise ValueError("Cell accounting")
    result=dict(mse_off=before.sum()/den,mse_on=after.sum()/den,energy=(d*d).sum()/den,
                alignment=2*(d*e).sum()/den,fraction_changed=(d!=0).any(2).mean())
    result["oracle_frame"]=min(result["mse_off"],result["mse_on"])
    h,w=cell.shape
    last=result["oracle_frame"]
    for side in (24,8,1):
        block=reward.reshape(h//side,side,w//side,side).sum((1,3))
        risk=result["mse_off"]-block.clip(min=0).sum()/den
        if risk>last+1.e-9 or risk < -1.e-9:raise ValueError("Nested hard-selection risk")
        result["oracle_"+str(side)]=risk;last=risk
    return result,counts,gains


def fit(family_gains):
    """Average each family's per-frame reward before choosing a sign in each cell."""
    decisions={}
    parent=None
    for level,size in LEVELS.items():
        reward=family_gains.reshape(len(family_gains),size,-1).sum(2).mean(0)
        fallback=np.zeros(size,dtype=bool) if parent is None else np.repeat(parent,size//len(parent))
        decision=np.where(reward==0,fallback,reward>0)
        decisions[level]=decision.astype(int).tolist()
        parent=decision
    return decisions
