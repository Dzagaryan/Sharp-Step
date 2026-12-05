import argparse
import hashlib
from pathlib import Path
import sys
from time import perf_counter_ns
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent;RUNS=HERE.parent
sys.path.insert(0,str(RUNS/'north-star-original-gs20-restorers-v1'))
from run import (CORPUS,OLD,PREDICTIONS,CameraTrack,finish,geometry,read,save,sha)
from detail import DetailTransfer
import render

def case(key,out):
    assert key in [str(i) for i in range(41,51)]
    spec=read(CORPUS/'clips'/(key+'.json'));assert spec['split']=='validation'
    frames=CORPUS/spec['frames'];motion=CORPUS/spec['motion']
    assert sha(frames)==spec['artifact_sha256'][spec['frames']] and sha(motion)==spec['inputs_sha256'][motion.name]
    with np.load(frames) as z:
        raw,sharp,depth,centers=[z[k] for k in ('blur_20ms','target','depth_z_m','reference_s')]
    with np.load(motion) as z:pose=CameraTrack(z['time_s'],z['camera_position_m'],z['camera_orientation_wxyz'])
    with np.load(PREDICTIONS/(key+'.npz')) as p:
        S,C=p['S_joint'],p['C_joint'];assert np.allclose(p['ready_s'],centers+.010)
    old=read(OLD/'scores'/('corpus-'+key+'.json'))['data']['20']
    ground=geometry(raw,sharp,depth,pose,centers,old)
    ref=render.Renderer(motion,spec['scene_seed'],True)
    t8,w8=render.quadrature(centers,8,48);t20,w20=render.quadrature(centers,20,48);pos,rot=ref.poses(centers)
    control=np.empty_like(raw)
    for i in range(150):
        ref.paint(pos[i],rot[i]);np.testing.assert_array_equal(render.to_uint8(ref.linear.astype('f8')),sharp[i]);np.testing.assert_array_equal(ref.depth,depth[i])
        if i in (0,75,149):np.testing.assert_array_equal(ref.integrate(t20[i],w20)[0],raw[i])
        control[i]=ref.integrate(t8[i],w8)[0]
    photos={};finish('GS8',control,sharp,ground,photos)
    modes=['TemporalR','TemporalS','TemporalC'];z=np.zeros((5,6),'f4')
    arms={m:DetailTransfer() for m in modes}
    timer={m:[] for m in modes};info={m:[] for m in modes};images={m:np.empty_like(raw) for m in modes}
    for i,im in enumerate(raw):
        k=i%3
        for m in modes[k:]+modes[:k]:
            field={'TemporalR':z,'TemporalS':S[i],'TemporalC':C[i]}[m]
            t=perf_counter_ns();img,stats=arms[m].restore(im,centers[i],field);elapsed=(perf_counter_ns()-t)/1e6
            images[m][i]=img;info[m].append(stats);timer[m].append(elapsed)
    for m in modes:finish(m,images[m],sharp,ground,photos)
    archive=RUNS/'north-star-original-gs20-restorers-v1'/'scores'
    for group,keys in [('fast',['raw','Fast0','FastG','FastS']),('net',['RGB3','NetS'])]:
        r=read(archive/group/(key+'.json'))
        for k in keys:photos[k]=r['photos'][k]
        for (_,_,new),ow in zip(ground,r['windows'],strict=True):
            assert new['support']==ow['support'] and new['scores']['raw']==ow['scores']['raw']
            for k in keys:new['scores'][k]=ow['scores'][k]
    result=dict(clip=key,split='validation',seed=spec['seed'],windows=[w for _,_,w in ground],photos=photos,use=info,witness20=[0,75,149])
    save(out/'scores'/(key+'.json'),result)
    save(out/'timing'/(key+'.json'),timer);print(key,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('clip');p.add_argument('--out',type=Path,default=HERE);v=p.parse_args()
    cv2.setNumThreads(1);case(v.clip,v.out)
