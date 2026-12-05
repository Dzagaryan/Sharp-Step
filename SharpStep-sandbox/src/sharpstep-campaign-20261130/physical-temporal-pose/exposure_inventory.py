"""Compressed image statistics, without interpreting a DN as photons."""
import json,tarfile
import cv2,numpy as np
from modules import HERE,write
from source_rgb import ride_info
from anymal_pose import CACHE,SPEC,read

def stats(frame):
    y=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY).astype(float)
    # A local-contrast diagnostic on nominally smooth tiles, not a camera noise calibration.
    med=[];diff=[]
    for y0 in range(0,200,16):
        for x0 in range(0,368,16):
            a=y[y0:y0+16,x0:x0+16]
            med.append(np.quantile(a,.9)-np.quantile(a,.1))
            diff.append(float(np.median(np.abs(a[:,1:]-a[:,:-1]))))
    gate=np.asarray(med)<=np.quantile(med,.25)
    return [float(np.median(y)),float(np.mean(y<32)),float(np.median(np.asarray(diff)[gate])),float(np.mean(frame.max(2)-frame.min(2)))]

def main():
    out={}
    for ride in ['calibration','holdout']:
        v=[]
        for p in sorted((HERE/'frames'/ride).glob('*.npz')):
            with np.load(p) as z:v.append(stats(z['L'][3]))
        assert len(v)==42
        out[ride]=dict(n=len(v),quantiles=np.quantile(v,[0,.1,.5,.9,1],axis=0).tolist())
    v=[]
    for tag in SPEC['holdout']:
        ca,_=read(CACHE/tag,'hdr_front',[])
        k=np.array(ca['camera_info']['K']).reshape(3,3);k[:2]/=4;k[:2,2]-=.375
        X,Y=cv2.fisheye.initUndistortRectifyMap(k,np.array(ca['camera_info']['D']),np.eye(3),k,(480,320),cv2.CV_32FC1)
        with tarfile.open(CACHE/tag/'hdr_frames.tar') as tar:
            for j in (106,206,306,406,506,606):
                buf=tar.extractfile(f'hdr_front/{j:06d}.jpeg').read();img=cv2.imdecode(np.frombuffer(buf,'u1'),cv2.IMREAD_COLOR)
                im=cv2.resize(img,(480,320),interpolation=cv2.INTER_AREA)
                v.append(stats(cv2.cvtColor(cv2.remap(im,X[52:268,48:432],Y[52:268,48:432],cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)))
    out['anymal']=dict(n=len(v),quantiles=np.quantile(v,[0,.1,.5,.9,1],axis=0).tolist())
    write(HERE/'exposure-inventory.json',dict(fields=['median_luma_DN','share_below_32_DN','median_adjacent_abs_DN_low_contrast_quartile','mean_RGB_peak_to_peak_DN'],
           quantile_levels=[0,.1,.5,.9,1],groups=out))
if __name__=='__main__':main()
