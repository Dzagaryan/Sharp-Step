"""Independent calibrated 12-frame tracks for the measured moving-world camera."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
PROJECT = RUNS.parent
NATIVE = RUNS / 'north-star-wide-adc-servo-integration-dev-v1'
HISTORY = RUNS / 'north-star-moving-target-anticipation-dev-v1'
sys.path[:0] = [str(RUNS/'north-star-moving-target-deadline-dev-v1'), str(PROJECT), str(PROJECT/'restoration'), str(PROJECT/'control_gs')]
from world import make_view, geometry, render
from evaluate_feature_tracks import follow_tracks
cv2.setNumThreads(1)
W, H = 384, 216
F = 220.8
CENTER = np.array([191.5,107.5])
SCALE = 276/(2*F)
WINDOWS = list(range(0,72,12))


def read(path):
    return json.loads(path.read_text())


def fp(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def load_case(route, arm, historical=False):
    base = HISTORY if historical else NATIVE
    design = read(base/'design.json')
    spec = next(s for s in design['clips'] if s['clip_id']==route)
    case = base/'cases'/f'{route}-{arm}'
    with np.load(case/'physics/trajectory.npz') as body, np.load(case/'physical-target.npz') as obj:
        t=body['time_s']
        np.testing.assert_array_equal(t,obj['time_s'])
        pos=body['camera_position_m'][0]
        quat=body['camera_orientation_wxyz'][0]
        target=obj['measured_xyz']
        assert np.allclose(np.diff(t),.005,rtol=0,atol=1e-8)
    if historical:
        with np.load(case/'images.npz') as z:raw,post=z['raw'],z['enhanced']
        fr=read(case/'branch.json')['frames']
        assert all(fp(a)==row['raw_sha'] and fp(b)==row['enh_sha'] for a,b,row in zip(raw,post,fr,strict=True))
        with np.load(case/'optical-state.npz') as z:
            np.testing.assert_allclose(z['lens'],[*[F]*2,*CENTER],rtol=0,atol=1e-8)
        centers=(np.arange(72)+.5)/30
    else:
        with np.load(case/'vision/frames.npz') as z:
            raw,post,centers=z['raw'],z['enhanced'],z['centers_s']
            ms,ts=z['ms'],z['subframe_s']
            np.testing.assert_allclose(ts,centers[:,None]+((np.arange(24)+.5)/24-.5)*ms[:,None]/1000,atol=1e-8,rtol=0)
        np.testing.assert_allclose(centers,(np.arange(72)+.5)/30,atol=1e-8,rtol=0)
    assert raw.shape==post.shape==(72,H,W,3) and raw.dtype==post.dtype==np.uint8
    rot=Slerp(t,Rotation.from_quat(quat[:,[1,2,3,0]]))(centers).as_matrix()
    interp=lambda v:np.stack([np.interp(centers,t,col) for col in v.T],axis=1)
    xyz,targets=interp(pos),interp(target)
    view=make_view(design,spec['scene_seed']);view.lens[:2]=F
    np.testing.assert_allclose(view.lens,[F,F,*CENTER],rtol=0,atol=1e-8)
    sharp,depth,ids=[],[],[]
    for p,r,tar in zip(xyz,rot,targets,strict=True):
        geometry(design,view,tar)
        view.paint(p,r)
        sharp.append(render.to_uint8(view.linear))
        depth.append(view.depth.copy())
        ids.append(view.ids.copy())
    sharp=np.stack(sharp)
    gray={n:np.stack([cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in seq]) for n,seq in [('sharp',sharp),('raw',raw),('post',post)]}
    photo={}
    for n,seq in [('raw',raw),('post',post)]:
        err=(seq.astype(np.float32)-sharp)**2
        photo[n]={k:(10*np.log10(255**2/e.mean(axis=(1,2,3),dtype=np.float64))).tolist() for k,e in [('full',err),('crop8',err[:,8:-8,8:-8])]}
    return dict(pos=xyz,rot=rot,depth=np.stack(depth),ids=np.stack(ids),gray=gray,photo=photo,
                hash=dict(sharp=fp(sharp),raw=fp(raw),post=fp(post),pos=fp(xyz),rot=fp(rot),target=fp(targets)))


def landmarks(data,start):
    z=data['depth'][start]
    ids=data['ids'][start]
    mask=np.zeros_like(ids);mask[9:-9,9:-9]=255
    mask[(z<=0)|(z>1)|~np.isfinite(z)|(ids==3)|(ids==0)]=0
    features=cv2.goodFeaturesToTrack(data['gray']['sharp'][start],maxCorners=96,qualityLevel=.02,minDistance=6,mask=mask)
    points=features[:,0] if features is not None else np.empty((0,2),np.float32)
    x,y=points.round().astype(int).T
    assert not np.any(ids[y,x]==3)
    camera_xyz=np.column_stack((np.ones(len(x)),(CENTER-points)/F))*z[y,x,None]
    return data['pos'][start]+camera_xyz@data['rot'][start].T,ids[y,x]


def track(data,start,xyz,initial_ids):
    sl=slice(start,start+12)
    local=np.einsum('tnp,tpk->tnk',xyz[None]-data['pos'][sl,None],data['rot'][sl])
    xy=CENTER-F*local[...,1:]/np.maximum(local[...,:1],.1)
    x,y=xy.round().astype(int).transpose(2,0,1)
    inside=(x>=8)&(x<W-8)&(y>=8)&(y<H-8)&(local[...,0]>.1)
    xx,yy=np.clip(x,0,W-1),np.clip(y,0,H-1)
    pixels=(np.arange(start,start+12)[:,None],yy,xx)
    same_id=data['ids'][pixels]==initial_ids
    z_consistent=abs(data['depth'][pixels]-local[...,0])<=.035+.03*local[...,0]
    visible=(inside&same_id&z_consistent).all(0)
    errors={};alive={};n=len(xyz)
    for key,frames in data['gray'].items():
        err,keep=np.full(n,2.),np.zeros(n,bool)
        if visible.any():
            active,residual=follow_tracks(frames[sl],xy[:,visible].astype(np.float32),1/SCALE)
            # LK with no numerical correspondence has NaN; a finite endpoint beyond
            # the retention tolerance remains measurable and is conservatively capped.
            err[visible]=np.clip(np.nan_to_num(residual[-1]*SCALE,nan=2.),0,2.)
            keep[visible]=active[-1]
        errors[key]=err;alive[key]=keep
    lost={}
    for j in range(n):
        failed=np.flatnonzero(~(inside&same_id&z_consistent)[:,j])
        if len(failed):
            i=failed[0];k='field' if not inside[i,j] else ('surface' if not same_id[i,j] else 'depth')
            lost[k]=lost.get(k,0)+1
    assert sum(lost.values())==n-visible.sum()
    return dict(visible=visible,eligible=visible&alive['sharp'],lost=lost,errors=errors,alive=alive)


def stats(values):
    return None if not len(values) else float(np.mean(values))


def score_window(xyz,tags,paths,first):
    tracks={name:track(data,first,xyz,tags) for name,data in paths.items()}
    eligible=np.logical_and.reduce([v['eligible'] for v in tracks.values()])
    joint_visible=np.logical_and.reduce([v['visible'] for v in tracks.values()])
    out=dict(first=first,initial=len(xyz),common_visible=int(joint_visible.sum()),common_sharp=int(eligible.sum()),
             dynamic_anchors=int(np.count_nonzero(tags==3)),world_xyz=xyz.tolist(),ids=tags.tolist(),arms={})
    for name,v in tracks.items():
        modes={}
        for mode in ['raw','post']:
            all_e=np.where(v['eligible'],v['errors'][mode],2.)
            all_r=v['eligible'] & v['alive'][mode]
            included=eligible
            modes[mode]=dict(epe=stats(v['errors'][mode][included]),retention=stats(v['alive'][mode][included]),
                             own_epe=stats(v['errors'][mode][v['eligible']]),own_retention=stats(v['alive'][mode][v['eligible']]),
                             all_epe=stats(all_e),all_retention=stats(all_r))
        out['arms'][name]=dict(geometric=int(v['visible'].sum()),reference=int(v['eligible'].sum()),geometry_loss=v['lost'],
                              visible_mask=v['visible'].astype(int).tolist(),sharp_track_mask=v['eligible'].astype(int).tolist(),scores=modes)
    return out


def score(route,arms,history):
    inputs={arm:load_case(route,arm,history) for arm in arms}
    anchor=arms[0]
    windows=[]
    for i in WINDOWS:
        points,tags=landmarks(inputs[anchor],i)
        windows.append(score_window(points,tags,inputs,i))
    result=dict(route=route,anchor=anchor,windows=windows,photo={},hashes={n:v['hash'] for n,v in inputs.items()})
    for name,d in inputs.items():
        result['photo'][name]={mode:{key:{'first60':stats(vals[:60]),'all72':stats(vals)} for key,vals in pf.items()} for mode,pf in d['photo'].items()}
    for stage,rows in [('primary',windows[:5]),('tail',windows[5:]),('all',windows)]:
        counts=dict(windows=len(rows),initial=sum(w['initial'] for w in rows),geometric=sum(w['common_visible'] for w in rows),sharp=sum(w['common_sharp'] for w in rows),supported=sum(w['common_sharp']>0 for w in rows))
        sums={}
        for name in inputs:
            sums[name]={}
            for mode in ('raw','post'):
                sums[name][mode]={}
                for key,weight in [('epe','common_sharp'),('retention','common_sharp'),('all_epe','initial'),('all_retention','initial')]:
                    useful=[(w['arms'][name]['scores'][mode][key],w[weight]) for w in rows if w[weight]>0]
                    sums[name][mode][key]={'window_mean':stats([v for v,_ in useful]),'point_mean':float(np.average([v for v,_ in useful],weights=[w for _,w in useful])) if useful else None}
        result[stage]=dict(counts=counts,arms=sums)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('route');p.add_argument('arms',nargs='+');p.add_argument('--history',action='store_true');p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();result=score(args.route,args.arms,args.history)
    args.output.parent.mkdir(exist_ok=True,parents=True);args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
