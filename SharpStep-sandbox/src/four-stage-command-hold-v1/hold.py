"""Frozen center-time held-command motion estimate, scored on its source path."""
import json
import importlib.util
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scipy.stats import t as student

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
sys.path.insert(0,str(RUNS/'four-stage-rates-live-v1'))
from pixel_audit import restore
from streams import predict_received
spec=importlib.util.spec_from_file_location('four_stage_native_evaluation',RUNS/'four-stage-rates-live-v1/evaluate.py')
evaluate=importlib.util.module_from_spec(spec);spec.loader.exec_module(evaluate)


def prediction(center,ts,hs,body,targets):
    n=np.searchsorted(hs,center+1e-11,side='right')
    assert n>0 and hs[n-1]<=center+1e-11
    # This internally generated point represents deliberate zero-order hold.
    # No future command value or receipt timestamp is supplied to the estimator.
    held_times=ts[:n]
    if held_times[-1]<center-1e-11:held_times=np.r_[held_times,center]
    inputs={}
    for key,values in [('body',body),('target',targets)]:
        v=values[:n]
        if len(held_times)>n:v=np.vstack([v,v[-1]])
        inputs[key]=(held_times,held_times,v)
    return predict_received('A',center,center,inputs),n


def scores(im,ref):
    def db(a,b):
        return 10*np.log10(255**2*a.size/max(1e-16,cv2.norm(a,b,cv2.NORM_L2SQR)))
    return np.array([db(im,ref),db(im[8:-8,8:-8],ref[8:-8,8:-8])])


def run(src,d,route):
    name=route['clip_id'];case=src/'cases'/f'{name}-A'
    ev=json.loads((case/'events.json').read_text());fr=ev['frames'];acts=ev['acts']
    with np.load(case/'actors.npz') as z:body=z['body_request'];targets=z['joint_target']
    with np.load(case/'wall-clock.npz') as z:epoch=float(z['epoch']);ts=z['time_s'][4*np.arange(len(acts))];wall=z['host_s']-epoch
    h=np.maximum(ts,[a['issued_host']-epoch for a in acts])
    with np.load(case/'vision/frames.npz') as z:raw=z['raw'];enh=z['enhanced']
    with np.load(case/'physical-target.npz') as z:objtime=z['time_s'];target_xyz=z['measured_xyz']
    evaluate.H=src;evaluate.D=d
    data,_=evaluate.load_one(name,'A')
    track=evaluate.track;view=track.make_view(d,route['scene_seed']);view.lens[:2]=d['wide_fx_px']
    data['gray']={k:v for k,v in data['gray'].items() if k in ('sharp','post')}
    data['gray']['held']=data['gray']['post'].copy()
    ids=d['primary_frame_ids'];diff=[];identical=0;twists=0
    for i in ids:
        f=fr[i];c=f['center_s']
        pose,count=prediction(c,ts,h,body,targets)
        assert ts[count-1]<=c+1e-11
        _,out=restore(raw[i],pose,view.lens,f['exposure_ms'],f['white'],d['readout_ms']/1000)
        twists+=np.array_equal(pose,f['post_twist'])
        identical+=np.array_equal(out,enh[i])
        data['gray']['held'][i]=cv2.cvtColor(out,cv2.COLOR_RGB2GRAY)
        xyz=np.array([np.interp(c,objtime,v) for v in target_xyz.T])
        track.geometry(d,view,xyz);view.paint(data['pos'][i],data['rot'][i]);sharp=track.render.to_uint8(view.linear)
        diff.append(scores(out,sharp)-scores(enh[i],sharp))
    windows=[]
    for i in ids[::12]:
        xy,tags=track.landmarks(data,i);r=track.track(data,i,xy,tags);keep=r['eligible']
        if keep.any():
            windows.append(dict(n=int(keep.sum()),epe=float((r['errors']['held'][keep]-r['errors']['post'][keep]).mean()),
                       retention=float((r['alive']['held'][keep].astype(float)-r['alive']['post'][keep]).mean()*100)))
    ds=np.mean(diff,axis=0)
    return dict(source=src.name,name=name,frames=len(ids),same_rgb=int(identical),same_twist=int(twists),
                full_db=float(ds[0]),crop_db=float(ds[1]),windows=windows,
                epe=float(np.mean([w['epe'] for w in windows])) if windows else None,
                retention_pp=float(np.mean([w['retention'] for w in windows])) if windows else None)


def interval(values):
    y=np.array(values);m=y.mean();pad=student.ppf(.975,len(y)-1)*np.std(y,ddof=1)/np.sqrt(len(y))
    return [m,m-pad,m+pad]


def main():
    cv2.setNumThreads(1);out={}
    for srcname in ('four-stage-rates-live-50hz-v1','four-stage-rates-live-slowall-v1'):
        src=RUNS/srcname;d=json.loads((src/'design.json').read_text())
        rows=[run(src,d,route) for route in d['clips']]
        out[srcname]=dict(routes=rows,intervals={k:interval([r[k] for r in rows if r[k] is not None])
                                for k in ['full_db','crop_db','epe','retention_pp']})
        print(srcname,sum(r['same_rgb'] for r in rows),flush=True)
    (HERE/'results.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')


if __name__=='__main__':main()
