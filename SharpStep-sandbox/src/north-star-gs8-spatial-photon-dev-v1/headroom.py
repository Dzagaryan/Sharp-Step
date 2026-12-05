"""Recorded physical clean GS8 (subsample-weighted, retained shutter blur) vs prior real RGB."""
import argparse,ctypes,json,sys
from pathlib import Path
import cv2,numpy as np
HERE=Path(__file__).resolve().parent;RUNS=HERE.parent;PRIOR=RUNS/'north-star-variable-light-command-optics-v1';TEMP=RUNS/'north-star-light-switch-temporal-post-v1'
sys.path.insert(0,str(PRIOR));from common import LIVE,read,write,digest,load
old=load('frozen_variable_light',PRIOR/'score.py')
sys.path.insert(0,str(RUNS/'north-star-visual-stop-mixture-v1'));from mixture import MixtureDetector
cv2.setNumThreads(1)
def reference(row,include_clean=True):
    case=LIVE/'cases'/'-'.join(row);past=read(PRIOR/'scores'/('-'.join(row)+'.json'));c=np.asarray(past['centers']);pose,*_=old.motion(case,c);x,r=pose(c)
    s=next(k for k in read(LIVE/'design.json')['clips'] if k['clip_id']==row[0]);world=old.LampWorld(s['scene_seed'],row[-1],s['signal_s'])
    ev=read(case/'acquisition-evidence.json');rec=read(case/'vision/camera.json')['frames']
    kernel=ctypes.CDLL(str(LIVE/'weighted.so')).add_group;kernel.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*9;kernel.restype=None
    sharp=[];clean=[];dep=[]
    for i,ct in enumerate(c):
        world.view.atlas=world.atlas['stop' if row[-1]=='stop' and ct>=s['signal_s'] else 'go'];world.view.paint(x[i],r[i]);sharp.append(old.to_uint8(world.view.linear));dep.append(world.view.depth.copy())
        if include_clean:
            t=ct+old.FRACTIONS*.008;linear,l=old.integrated(world,kernel,s,t,*pose(t));img=old.to_uint8(linear)
            assert digest(linear)==ev['linear_sha256'][i] and digest(img)==rec[i]['clean_sha'];clean.append(img)
    return case,past,c,x,r,np.asarray(sharp),np.asarray(clean),np.asarray(dep)
def score(row,name,images,geom):
    case,p,c,x,r,sharp,_,dep=geom;sy=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in sharp];iy=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in images]
    detector=MixtureDetector();events=[detector(v) for v in images];photos=[old.db(a,b) for a,b in zip(images,sharp,strict=True)];wins=[]
    for f,w in enumerate(p['windows']):
        sl=slice(f,f+12);tr,_,_=old.reference_tracks(sy[f],dep[sl],x[sl],r[sl],max_depth=1.)
        keep=old.follow_tracks(sy[sl],tr,2.)[0][-1] if tr.shape[1] else np.empty(0,bool)
        assert keep.sum()==w['support'];v=None
        if keep.any():
            h,e=old.follow_tracks(iy[sl],tr,2.)
            v=[float(np.clip(np.nan_to_num(e[-1,keep]/2,nan=2),0.,2.).mean(dtype='f8')),float(h[-1,keep].mean())]
        win={name:v}
        for n,mode,post in [('F8+Photon','fixed8','Photon'),('L+Photon','L','Photon'),('S+Photon','S','Photon'),('F8raw','fixed8','raw')]:win[n]=w['scores'][mode][post]
        wins.append(dict(first=f,support=w['support'],scores=win))
    photo={name:photos}
    for n,mode,post in [('F8+Photon','fixed8','Photon'),('L+Photon','L','Photon'),('S+Photon','S','Photon'),('F8raw','fixed8','raw')]:photo[n]=p['photos'][mode][post]
    return dict(row=row,mixed=p['mixed'],light_after=p['after'],windows=wins,photos=photo,sha=[digest(v) for v in images],events=events)
def one(row,out):
    geom=reference(row);write(out/('-'.join(row)+'.json'),score(row,'clean8',geom[-2],geom))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('row',nargs=4);a.add_argument('--out',type=Path,default=HERE/'scores');d=a.parse_args();one(d.row,d.out)
