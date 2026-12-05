"""Evaluate native motion against true camera velocity, scored RGB and physical actuator receipts."""
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.stats import t
ROOT=Path(__file__).resolve().parent;RUNS=ROOT.parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
orig=load('subframe_score_source',RUNS/'four-stage-subframe-live-v1/score.py')
ev=orig.ev
frozen=load('mlp_weights_abi',RUNS/'four-stage-command-model-v2/models.py')
from gyro import predict_physical_gyro_received
from streams import DIMS,predict_received
ARMS=('A-old','A-MLP','B-gyro','B-stock');IDS=orig.ids;WINS=orig.wins
COMPS=('A-old','B-gyro','B-stock')
q95=ev.p95
def interval(x):
    if not len(x) or any(v is None for v in x):return dict(n=len(x),mean=None,lo=None,hi=None)
    m=float(np.mean(x))
    if len(x)<2:return dict(n=len(x),mean=m,lo=None,hi=None)
    pad=float(t.ppf(.975,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x)));return dict(n=len(x),mean=m,lo=m-pad,hi=m+pad)

def causal(root,route,arm):
    p=root/'cases'/(route+'-'+arm);data=json.loads((p/'events.json').read_text())['frames'];events=json.loads((p/'estimator.json').read_text())
    with np.load(p/'wall-clock.npz') as z:ep=float(z['epoch'])
    model=frozen.CommandModel('mlp30' if arm=='A-MLP' else 'old') if arm.startswith('A-') else None
    with np.load(p/'received.npz') as z:all_src={k:tuple(z[k+s] for s in ('_t','_h','_v')) for k in DIMS if k+'_t' in z}
    assert set(all_src)==({'body','target'} if model else set(DIMS))
    with np.load(p/'physics/trajectory.npz') as z:
        ts=z['time_s'];pos=z['camera_position_m'][0];rot=Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]])
        omega=(rot[:-1].inv()*rot[1:]).as_rotvec();r=rot[:-1]*Rotation.from_rotvec(omega*.5)
        y=np.column_stack([r.inv().apply(np.diff(pos,axis=0))/np.diff(ts)[:,None],omega/np.diff(ts)[:,None]])
        mid=(ts[:-1]+ts[1:])*.5
    rows=[]
    for i,fr in enumerate(data):
        center=fr['center_s'];matches=[v for v in events if abs(v['center']-center)<1e-11]
        assert len(matches)==(1 if i==0 else 2)
        # Canonical native first PRE occurs before physics initialization and has all-zero motion.
        if i==0:assert np.array_equal(fr['pre_twist'],np.zeros(6))
        truth=np.array([np.interp(center,mid,v) for v in y.T])
        for v in matches:
            cut=v['cut'];kind='post' if abs(cut-(fr['raw_host']-ep))<1e-9 else 'pre'
            if kind=='post':assert fr['post_cut_host']==fr['raw_host']
            else:assert abs(cut-(fr['choose_host']-ep))<1e-9
            stream={};packets=fr[kind+'_packets']
            for key,(tm,hs,vals) in all_src.items():
                ix=np.searchsorted(hs,cut,side='right')
                if ix:
                    assert key in packets and np.array_equal([tm[ix-1],hs[ix-1]],packets[key])
                    if key in ('imu','enc','contact'):assert np.max(np.abs(tm[:ix]*50-np.rint(tm[:ix]*50)))<1e-8
                else:assert key not in packets
                stream[key]=(tm[:ix],hs[:ix],vals[:ix])
            if model:pred=model.batch(stream,np.array([cut]),np.array([center]))[0]
            elif arm=='B-stock':pred=predict_received('B',cut,center,stream)
            else:pred=predict_physical_gyro_received('B',cut,center,stream)
            np.testing.assert_array_equal(pred,fr[kind+'_twist'])
            np.testing.assert_array_equal(pred,v['twist'])
            if i in IDS:rows.append(dict(frame=i,stage=kind,pred=pred.tolist(),truth=truth.tolist(),infer_cpu_ms=v['infer_cpu_ns']/1e6,total_cpu_ms=v['total_cpu_ns']/1e6,infer_wall_ms=v['predict_ns']/1e6,total_wall_ms=(v['end']-v['begin'])/1e6))
    score={}
    for kind in ('pre','post'):
        sel=[a for a in rows if a['stage']==kind];assert len(sel)==60
        err=np.array([a['pred'] for a in sel])-np.array([a['truth'] for a in sel])
        for label,part in (('lin_rmse',slice(0,3)),('ang_rmse',slice(3,6))):
            score[kind+'_'+label]=float(np.sqrt(np.mean(np.sum(err[:,part]**2,axis=1))))
        for k in ('infer_cpu_ms','total_cpu_ms','infer_wall_ms','total_wall_ms'):score[kind+'_'+k]=q95([v[k] for v in sel])
    return score,rows

def main(root):
    cv2.setNumThreads(1)
    D=orig.D=ev.D=json.loads((root/'design.json').read_text());orig.H=ev.H=root
    cases={}
    for spec in D['clips']:
        name=spec['clip_id'];images={};arms={}
        for arm in ARMS:
            img,sc=ev.load_one(name,arm);images[arm]=img
            rec=orig.receipts(name,arm);pred,history=causal(root,name,arm)
            m={k:rec[k] for k in ('tail','raw','rgb','motor','used','marker','timely_33','raw_worker_cpu')}
            m.update(pred,full_db=sc['photo']['post']['scene_full'],crop_db=sc['photo']['post']['scene_crop8'],raw_to_rgb=q95([x['lat_rgb']-x['lat_raw'] for x in rec['frames']]))
            arms[arm]=dict(metrics=m,photo=sc['photo'],receipt=rec,timing=sc['timing'],prediction_history=history)
        windows=[];per_pair={k:[] for k in COMPS}
        for w in WINS:
            # Anchor is held fixed at the historical A-old branch for all comparisons.
            xyz,labels=ev.track.landmarks(images['A-old'],w)
            near={}
            tracks={}
            for arm,img in images.items():
                z=((xyz-img['pos'][w])@img['rot'][w])[:,0];near[arm]=(z>=.4)&(z<=1.)
                tracks[arm]=ev.track.track(img,w,xyz,labels)
            def stat(arm,mask):
                tr=tracks[arm]
                return dict(epe=float(tr['errors']['post'][mask].mean()) if mask.any() else None,ret=100*float(tr['alive']['post'][mask].mean()) if mask.any() else None)
            eligible={arm:tracks[arm]['eligible']&near[arm] for arm in ARMS};all_mask=np.logical_and.reduce(list(eligible.values()))
            windows.append(dict(first=int(w),n=int(all_mask.sum()),arms={a:stat(a,all_mask) for a in ARMS}))
            for comp in COMPS:
                cut=eligible['A-MLP']&eligible[comp]
                per_pair[comp].append(dict(first=int(w),n=int(cut.sum()),mlp=stat('A-MLP',cut),comparator=stat(comp,cut)))
        for arm in ARMS:
            for k in ('epe','ret'):
                vals=[w['arms'][arm][k] for w in windows if w['n']];arms[arm]['metrics'][k]=float(np.mean(vals)) if vals else None
        cases[name]=dict(arms=arms,windows=windows,pair_windows=per_pair)
        print(name,flush=True)
    head=next(iter(cases.values()))['arms']['A-old']['metrics']
    summary={a:{k:interval([r['arms'][a]['metrics'][k] for r in cases.values()]) for k in head} for a in ARMS}
    delta={}
    for comp in COMPS:
        delta[comp]={}
        for k in head:
            vals=[]
            for r in cases.values():
                if k in ('epe','ret'):
                    ww=[w for w in r['pair_windows'][comp] if w['n']]
                    diff=np.mean([w['mlp'][k]-w['comparator'][k] for w in ww]) if ww else None
                else:
                    a=r['arms']['A-MLP']['metrics'][k];b=r['arms'][comp]['metrics'][k];diff=a-b if a is not None and b is not None else None
                vals.append(diff)
            delta[comp][k]=interval(vals)
    (root/'results.json').write_text(json.dumps(dict(routes=cases,summary=summary,mlp_minus=delta),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT)
