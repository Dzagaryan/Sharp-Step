from pathlib import Path
import importlib.util
import json
import sys
import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0,str(BASE/'odometry-restoration'))
from clock_fit import shifts,causal_pose,streams,DeadReckoning
sys.path.insert(0,str(BASE/'mosaic-fusion'))
import development as dev
from fast import geometry
spec=importlib.util.spec_from_file_location('sensor_image_bank_cfa',BASE/'cfa-independent/evaluate.py')
iv=importlib.util.module_from_spec(spec);spec.loader.exec_module(iv)

GRID=geometry.GRID
RAYS=geometry.RAYS.astype('f4')
FEATURES=('iso065','iso13','iso24','iso40','visual','visual90','gyro','gyro90','command','legs','oracle')
BASE3=FEATURES[:3]
VARIANTS=dict(identity=(),isotropic=FEATURES[:4],visual=(*BASE3,'visual','visual90','iso40'),
    gyro=(*BASE3,'gyro'),gyro90=(*BASE3,'gyro90'),command=(*BASE3,'command'),legs=(*BASE3,'legs'),
    visual_gyro=(*BASE3,'visual','visual90','gyro'),visual_command=(*BASE3,'visual','visual90','command'),
    visual_legs=(*BASE3,'visual','visual90','legs'),visual_wrong=(*BASE3,'visual','visual90','gyro90'),
    visual_oracle=(*BASE3,'visual','visual90','oracle'))
REG=(.001,.02,.2)
TENSOR=np.arange(7,dtype='f8')/7+.5/7-.5


def pairwise90(offset):
    return np.dstack((-offset[...,1],offset[...,0]))


def residual(rgb,maps):
    blurred=np.zeros_like(rgb)
    for m in maps:
        blurred+=cv2.remap(rgb,m,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return rgb-blurred/len(maps)


def projected(rot,shift,depth):
    rays=cv2.transform(RAYS,np.asarray(rot,dtype='f4'))
    scalar=np.isscalar(depth)
    if np.any(shift):
        rays+=np.asarray(shift,dtype='f4')/(depth if scalar else depth[...,None])
    return np.dstack((191.5-276*rays[:,:,1]/rays[:,:,0].clip(.01),107.5-276*rays[:,:,2]/rays[:,:,0].clip(.01)))


def lookups(p,r,depth,translation=True):
    q=len(p)//2
    return [projected(r[q].T@v,r[q].T@(x-p[q]) if translation else np.zeros(3),depth) for x,v in zip(p,r)]


def unpack(root,case,start,l):
    with np.load(root/'images'/case/f'{start}.npz') as ar:
        code,clock=ar[f'raw_{l}'],ar['centers']
        if 'sharp' in ar:
            labels={k:ar[k] for k in ('sharp','truth','n_all')}
        else:
            with np.load(root/'labels'/case/f'{start}.npz') as lab:
                labels={k:lab[k] for k in ('sharp','truth','n_all')}
    return code,clock,labels


def instruments(root,case):
    key=case['clip_id']
    calibration=json.loads((BASE/'odometry-restoration/fk.json').read_text())
    alignment=json.loads((BASE/'odometry-restoration/clock-selection.json').read_text())
    with np.load(root/'motion'/(key+'.npz')) as z:
        param=np.asarray(calibration['params']); threshold=calibration['threshold_n']
        path,left=shifts(z,param,threshold,alignment['alpha'],alignment['beta'])
        _,cmd,_=streams(z,param,threshold)
        # Integrate the last accepted command translation with the same measured rotational convention.
        command=DeadReckoning(cmd.t,path.w.copy(),cmd.v.copy())
        cmdleft=DeadReckoning(cmd.t,left.w.copy(),cmd.v.copy())
    cam=dev.bank.reference.Renderer(root/'motion'/(key+'.npz'),case['scene_seed'],True)
    dev.bank.reference.area.HERE=root
    dev.bank.reference.area.correct(cam,key)
    cam.call=dev.bank.optics.fast_sharp()
    return path,left,command,cmdleft,cam


def fields(l,ms,code,clock,inst,net):
    path,left,command,cmdleft,cam=inst
    _,aware=iv.stream(iv.to8(iv.corrected(code)),l,ms)
    with torch.inference_mode():
        base=iv.ev.output(net,aware,l,ms,'video')
    guides=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in aware[...,3:6].copy()]
    for j,t in enumerate(clock):
        rgb=base[j].astype('f4')
        stamp=t+TENSOR*ms/1000
        cutoff=t+ms/2000
        p,r=causal_pose(path,left,stamp,cutoff)
        pc,rc=causal_pose(command,cmdleft,stamp,cutoff)
        po,ro=cam.poses(stamp)
        center=len(stamp)//2
        cam.paint(po[center],ro[center])
        depth=cam.depth.copy().clip(.08)
        gyro=lookups(p,r,2.,False)
        if j==0:
            previous=np.zeros_like(GRID)
        else:
            dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            previous=dis.calc(guides[j],guides[j-1],None)*(ms/1000/(clock[j]-clock[j-1]))
        features=[rgb-cv2.GaussianBlur(rgb,(0,0),s,borderType=cv2.BORDER_REPLICATE) for s in (.65,1.3,2.4,4.)]
        for maps in ([GRID+w*previous for w in TENSOR],[GRID+w*pairwise90(previous) for w in TENSOR],
                     gyro,[GRID+pairwise90(m-GRID) for m in gyro],lookups(pc,rc,2.),lookups(p,r,2.),lookups(po,ro,depth)):
            features.append(residual(rgb,maps))
        # Fixed bins only from the actually available current restored colors.
        gray=cv2.cvtColor(base[j],cv2.COLOR_RGB2GRAY).astype('f4')
        avg=cv2.boxFilter(gray,-1,(7,7),borderType=cv2.BORDER_REPLICATE)
        std=np.maximum(cv2.boxFilter(gray*gray,-1,(7,7),borderType=cv2.BORDER_REPLICATE)-avg**2,0.)**.5
        groups=np.digitize(gray,(44.,108.))*3+np.digitize(std,(5.,18.))
        yield base[j],features,groups
