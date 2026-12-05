"""Two clocks for the exact same measured pixels and fixed world points from the old S8 path."""
import argparse
from pathlib import Path
import sys,json
import numpy as np
import cv2
from scipy.spatial.transform import Rotation,Slerp

HERE=Path(__file__).resolve().parent
NATIVE=HERE.parent/'north-star-wide-adc-phase-live-dev-v1'
PREVIOUS=HERE.parent/'north-star-wide-adc-servo-optics-v1'
sys.path.insert(0,str(PREVIOUS))
import score_tracks as calibrated
cv2.setNumThreads(1)
read=calibrated.read
fp=calibrated.fp
W,H,F=calibrated.W,calibrated.H,calibrated.F
CENTERS=(np.arange(72)+.5)/30
OFF=(np.arange(24)+.5)/24-.5


def photo(raw,post,sharp):
    def value(arr):
        err=(arr.astype(np.float32)-sharp)**2
        return {k:(10*np.log10(255**2/val.mean(axis=(1,2,3),dtype=np.float64))).tolist() for k,val in [('full',err),('crop8',err[:,8:-8,8:-8])]}
    return dict(raw=value(raw),post=value(post))


def render_times(design,spec,mode,case,clock,raw,post,t,xyz,quat,mt,tar,color):
    p=np.stack([np.interp(clock,t,v) for v in xyz.T],axis=1)
    target=np.stack([np.interp(clock,mt,v) for v in tar.T],axis=1)
    rot=Slerp(t,Rotation.from_quat(quat[:,[1,2,3,0]]))(clock).as_matrix()
    v=calibrated.make_view(design,spec['scene_seed']);v.lens[:2]=F
    np.testing.assert_allclose(v.lens,[F,F,*calibrated.CENTER],atol=1.e-8,rtol=0)
    sharp,depth,ids=[],[],[]
    for pos,rotation,object_xyz,stamp in zip(p,rot,target,clock,strict=True):
        rgb=color(float(stamp))
        v.atlas[2]=rgb
        calibrated.geometry(design,v,object_xyz)
        v.paint(pos,rotation)
        sharp.append(calibrated.render.to_uint8(v.linear))
        depth.append(v.depth.copy());ids.append(v.ids.copy())
    sharp=np.stack(sharp)
    gray={k:np.stack([cv2.cvtColor(y,cv2.COLOR_RGB2GRAY) for y in x]) for k,x in [('sharp',sharp),('raw',raw),('post',post)]}
    geom=dict(pos=p,rot=rot,depth=np.stack(depth),ids=np.stack(ids),gray=gray)
    return geom,photo(raw,post,sharp),dict(sharp=fp(sharp),actual_raw=fp(raw),actual_post=fp(post),pos=fp(p),rot=fp(rot),target=fp(target)),sharp


def render_record(route,kind,arm,basedir):
    import material
    design=read(NATIVE/'design.json')
    spec=next(c for c in design['clips'] if c['clip_id']==route)
    case=basedir/f'{route}-{kind}-{arm}'
    assert (case/'finished.txt').is_file()
    with np.load(case/'physics/trajectory.npz') as p,np.load(case/'physical-target.npz') as m:
        t,xyz,q=p['time_s'],p['camera_position_m'][0],p['camera_orientation_wxyz'][0]
        mt,tar=m['time_s'],m['measured_xyz']
        assert len(t)==497 and len(tar)==len(mt) and t[0]==0 and (mt[0]==0 or abs(mt[0]+.005)<1e-7)
        np.testing.assert_allclose(np.diff(t),.005,atol=1e-8,rtol=0)
        if len(mt)==len(t)+1:np.testing.assert_equal(t,mt[1:])
        else:np.testing.assert_equal(t,mt)
    with np.load(case/'vision/frames.npz') as v:
        raw,post,actual=v['raw'],v['enhanced'],v['centers_s']
        ms=v['ms'];samples=v['subframe_s']
        assert raw.shape==post.shape==(72,H,W,3) and raw.dtype==post.dtype==np.uint8
        np.testing.assert_allclose(samples,actual[:,None]+OFF*ms[:,None]/1000,atol=1e-8,rtol=0)
        phase=0 if arm.endswith('0') else -.0075
        np.testing.assert_allclose(actual,CENTERS+phase,atol=1e-8,rtol=0)
    with np.load(case/'vision/motor-rgb.npz') as m:
        used=m['frame_id'].astype(int);np.testing.assert_equal(post[used],m['rgb'])
        assert np.array_equal(np.unique(used),used)
    color,material_info=material.at(case,design,spec,kind)
    anchors=read(PREVIOUS/'pairs'/f'{route}-S8-C8.json')['windows']
    outputs={};clocks={'own':actual,'common':CENTERS}
    ownsharp=None
    for clock,cc in clocks.items():
        if clock=='common' and phase==0:
            outputs[clock]=outputs['own']
            break
        geom,pf,hashes,sharp=render_times(design,spec,kind,case,cc,raw,post,t,xyz,q,mt,tar,color)
        trials=[]
        for aw in anchors:
            start=aw['first'];world=np.asarray(aw['world_xyz']).reshape(-1,3);ids=np.asarray(aw['ids'])
            assert np.all(ids!=3)
            v=calibrated.track(geom,start,world,ids)
            trials.append(dict(first=start,initial=len(ids),world_hash=fp(world),visible=v['visible'].tolist(),sharp=v['eligible'].tolist(),lost=v['lost'],
                             epe={k:v['errors'][k].tolist() for k in ('raw','post')},retention={k:v['alive'][k].tolist() for k in ('raw','post')}))
        outputs[clock]=dict(photo=pf,hashes=hashes,windows=trials,
                            colors=[list(color(float(t))) for t in cc],target_area=[int(np.count_nonzero(a==3)) for a in geom['ids']])
        if clock=='own':ownsharp=sharp
        else:
            # Descriptive ceiling of a noise-free sharp early camera on the demanded common time.
            diff=(ownsharp.astype('f4')-sharp)**2
            mse=diff.mean(axis=(1,2,3),dtype='f8');outputs[clock]['ideal_own_to_common_mse']=mse.tolist()
        del geom,sharp
    if phase==0:outputs['common']['ideal_own_to_common_mse']=[0.]*72
    return dict(route=route,kind=kind,arm=arm,phase_s=phase,input_centers_s=actual.tolist(),source_ms=ms.tolist(),
              motor_ids=used.tolist(),material=material_info,clocks=outputs)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('route');a.add_argument('kind');a.add_argument('arm');a.add_argument('--cases',type=Path,default=NATIVE/'cases');a.add_argument('--out',required=True,type=Path);q=a.parse_args()
    d=render_record(q.route,q.kind,q.arm,q.cases);q.out.parent.mkdir(parents=True,exist_ok=True);q.out.write_text(json.dumps(d,separators=(',',':'),allow_nan=False)+'\n')
