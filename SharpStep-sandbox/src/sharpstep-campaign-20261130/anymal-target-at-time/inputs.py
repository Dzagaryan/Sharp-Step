import json
from pathlib import Path
import sys
import tarfile
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'physical-task-audit'))
from sensors import CACHE,SPEC,read,frame
from gyro_projection import GyroProjection


def inputs(tag):
    folder=CACHE/tag
    ca,cam=read(folder,'hdr_front',['timestamp','sequence_id'])
    _,body=read(folder,'anymal_imu',['timestamp','ang_vel'])
    sa,stim=read(folder,'stim320_imu',['timestamp','ang_vel'])
    t=cam['timestamp'][0]
    K=np.array(ca['camera_info']['K'],dtype=float).reshape(3,3)
    K[:2]/=4
    K[:2,2]-=.375
    return dict(cam=cam['timestamp']-t,seq=cam['sequence_id'],bt=body['timestamp']-t,bw=body['ang_vel'],
                st=stim['timestamp']-t,sw=(frame(ca)*frame(sa).inv()).apply(stim['ang_vel']),
                K=K,D=np.array(ca['camera_info']['D']))


def average(t,w,grid):
    ids=np.searchsorted(t,grid)
    means=np.zeros((len(grid)-1,3)); good=np.diff(ids)>=5
    for j in np.flatnonzero(good):
        a,b=ids[j:j+2]
        if np.diff(t[a:b]).max()>.008:
            good[j]=False
        else:
            means[j]=np.mean(w[a:b],axis=0)
    return means,good


def calibrate():
    rows=[]; by={}
    for tag in list(SPEC['train'])[:3]:
        inp=inputs(tag)
        grid=np.arange(10,70.001,.02)
        b,bg=average(inp['bt'],inp['bw'],grid)
        s,sg=average(inp['st'],inp['sw'],grid)
        good=bg&sg
        by[tag]=int(good.sum()); rows.extend(zip(b[good],s[good]))
    b,s=np.transpose(rows,(1,0,2))
    keep=np.ones(len(b),bool)
    for _ in range(4):
        rot,_=Rotation.align_vectors(s[keep],b[keep])
        errors=np.linalg.norm(rot.apply(b)-s,axis=1)
        keep=errors<=np.quantile(errors,.9)
    out=dict(body_to_camera=rot.as_matrix().tolist(),samples=by,fit_kept=int(keep.sum()),
             rate_residual_quantiles=np.quantile(errors,[.5,.9,.95]).tolist())
    (HERE/'calibration.json').write_text(json.dumps(out,indent=2)+'\n')


def packet(inp,t0,cut,axes,stim=False):
    t,w=(inp['st'],inp['sw']) if stim else (inp['bt'],inp['bw'])
    a,b=np.searchsorted(t,[t0-.228,cut],side='right')
    return GyroProjection(t[a:b],w[a:b],cut,axes,inp['K'],inp['D'],.0001,(640-1.5)/4)


def images(archive,ids):
    out=[]
    for i in ids:
        buf=archive.extractfile(f'hdr_front/{i:06d}.jpeg').read()
        img=cv2.imdecode(np.frombuffer(buf,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
        out.append(cv2.resize(img,(480,320),interpolation=cv2.INTER_AREA))
    return out


if __name__=='__main__':
    calibrate()
