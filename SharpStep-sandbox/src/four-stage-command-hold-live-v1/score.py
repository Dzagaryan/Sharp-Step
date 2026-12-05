"""Independent causal and optical assessment on actual closed trajectories and receipts."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import numpy as np
import cv2
H=Path(__file__).resolve().parent;RUNS=H.parent
spec=importlib.util.spec_from_file_location('row_eval',RUNS/'four-stage-row-ready-live-v1/score.py')
orig=importlib.util.module_from_spec(spec);spec.loader.exec_module(orig)
D=json.loads((H/'design.json').read_text());orig.H=orig.ev.H=H;orig.D=orig.ev.D=D
ev=orig.ev;ids=orig.ids;wins=orig.wins
def interval(values):
    if len(values)==1:return dict(n=1,mean=values[0],lo=None,hi=None)
    return orig.interval(values)
sys.path[:0]=[str(RUNS/'four-stage-command-hold-v1'),str(RUNS/'four-stage-early-twist-v1')]
from hold import prediction,scores,restore
from streams import DIMS,predict_received
ARMS=('A-now','A-hold','B-prefix')

def audit(route,arm,geometry):
    case=H/'cases'/(route+'-'+arm);log=json.loads((case/'prep-events.json').read_text())
    frames=json.loads((case/'events.json').read_text())['frames'];sp=next(v for v in D['clips'] if v['clip_id']==route)
    with np.load(case/'wall-clock.npz') as z:epoch=float(z['epoch'])
    with np.load(case/'received.npz') as z:
        streams={k:tuple(z[k+n] for n in ('_t','_h','_v')) for k in DIMS if k+'_t' in z}
    mode='B' if arm=='B-prefix' else 'A'
    assert set(streams)==(set(DIMS) if mode=='B' else {'body','target'})
    with np.load(case/'vision/frames.npz') as z:raw=z['raw'];full=z['enhanced']
    with np.load(case/'physical-target.npz') as z:objtime=z['time_s'];obj=z['measured_xyz']
    view=ev.track.make_view(D,sp['scene_seed']);view.lens[:2]=D['wide_fx_px']
    by=[]
    def regular(cut,center):
        avail={}
        for k,(ts,hs,values) in streams.items():
            ok=min(len(ts),np.searchsorted(hs,cut,side='right'))
            if ok:avail[k]=(ts[:ok],hs[:ok],values[:ok])
        return predict_received(mode,cut,center,avail)
    ts,hs,body=streams['body'];q=streams['target'][2]
    geometry['gray']['ordinary']=geometry['gray']['post'].copy()
    for i,(f,rgb) in enumerate(zip(frames,full,strict=True)):
        c=f['center_s'];rw=f['raw_host'];pr=log[str(i)]
        late=regular(rw-epoch,c)
        if mode=='A' and arm=='A-hold':actual,n=prediction(c,ts,hs,body,q)
        else:actual=late
        np.testing.assert_array_equal(actual,f['post_twist'])
        if 'done' in pr:
            assert pr['request']>=epoch+c-1e-8 and pr['tick']>=c-1e-8 and pr['request']<=pr['begin']<=pr['predicted']<=pr['done']
            if arm=='A-hold':
                assert all(ts<=c+1e-10 and ha<=c+1e-10 for ts,ha in pr['packets'].values())
            else:
                assert set(pr['packets'])==set(DIMS) and all(ts>=c-1e-9 and h<=pr['request']-epoch+1e-9 for ts,h in pr['packets'].values())
                np.testing.assert_array_equal(regular(pr['request']-epoch,c),pr['twist'])
            if pr['used']:assert pr['done']<=rw and np.array_equal(pr['twist'],actual)
        _,rebuilt=restore(raw[i],actual,view.lens,8,f['white'],.012)
        np.testing.assert_array_equal(rebuilt,rgb)
        _,ordinary=restore(raw[i],late,view.lens,8,f['white'],.012)
        geometry['gray']['ordinary'][i]=cv2.cvtColor(ordinary,cv2.COLOR_RGB2GRAY)
        if i not in ids:continue
        target=np.array([np.interp(c,objtime,v) for v in obj.T])
        ev.track.geometry(D,view,target);view.paint(geometry['pos'][i],geometry['rot'][i]);sharp=ev.track.render.to_uint8(view.linear)
        db=scores(rgb,sharp)-scores(ordinary,sharp)
        by.append(dict(id=i,used=pr['used'],requested='request' in pr,twist_equal_late=np.array_equal(actual,late),
                       rgb_equal_late=np.array_equal(rgb,ordinary),full_db=db[0],crop_db=db[1],
                       available_ms=(rw-pr['done'])*1000 if 'done' in pr else None,
                       prepare_ms=(pr['done']-pr['begin'])*1000 if 'done' in pr else None,
                       raw_to_estimate_ms=(f['estimated_host']-rw)*1000,raw_to_rgb_ms=(f['ready_host']-rw)*1000))
    single=[]
    for w in wins:
        xyz,labels=ev.track.landmarks(geometry,w)
        depth=((xyz-geometry['pos'][w])@geometry['rot'][w])[:,0];m=depth>=.4
        tr=ev.track.track(geometry,w,xyz[m],labels[m]);sel=tr['eligible']
        if sel.any():
            single.append(dict(epe=float(np.mean(tr['errors']['post'][sel]-tr['errors']['ordinary'][sel])),
                ret=float(100*np.mean(tr['alive']['post'][sel].astype(int)-tr['alive']['ordinary'][sel].astype(int)))))
    geometry['gray'].pop('ordinary')
    return dict(frames=by,windows=single,short=sum(x['used'] for x in by),proposed=sum(x['requested'] for x in by),
                raw_late_same=sum(x['rgb_equal_late'] for x in by),delta_scene=np.mean([x['full_db'] for x in by]),
                delta_crop=np.mean([x['crop_db'] for x in by]),delta_epe=np.mean([s['epe'] for s in single]) if single else None,
                delta_ret=np.mean([s['ret'] for s in single]) if single else None)

def main():
    cv2.setNumThreads(1);case={}
    for spec in D['clips']:
        route=spec['clip_id'];arms={};images={}
        for arm in ARMS:
            images[arm],d=ev.load_one(route,arm);rec=orig.receipts(route,arm)
            ag=audit(route,arm,images[arm])
            m={k:rec[k] for k in ('tail','raw','rgb','motor','used','marker','timely_33')}
            m.update(full_db=d['photo']['post']['scene_full'],crop_db=d['photo']['post']['scene_crop8'],
                     raw_to_rgb_p95=ev.p95([x['raw_to_rgb_ms'] for x in ag['frames']]),
                     native_prepared=ag['short'],ordinary_same=ag['raw_late_same'])
            arms[arm]=dict(metrics=m,optics=d['photo'],timing=d['timing'],receipts=rec,own_late=ag)
        windows=[]
        for w in wins:
            xyz,labels=ev.track.landmarks(images['A-now'],w);near=np.ones(len(xyz),bool)
            for geometry in images.values():
                z=((xyz-geometry['pos'][w])@geometry['rot'][w])[:,0]
                near&=(z>=.4)&(z<=1.)
            xyz,labels=xyz[near],labels[near]
            tracks={arm:ev.track.track(geometry,w,xyz,labels) for arm,geometry in images.items()}
            common=np.logical_and.reduce([tr['eligible'] for tr in tracks.values()])
            row=dict(first=int(w),n=int(common.sum()),initial=len(xyz))
            for arm,tr in tracks.items():
                row[arm]=dict(epe=float(tr['errors']['post'][common].mean()) if common.any() else None,
                              ret=float(tr['alive']['post'][common].mean()*100) if common.any() else None)
            windows.append(row)
        for arm in arms:
            for k in ('epe','ret'):
                valid=[v[arm][k] for v in windows if v['n']]
                arms[arm]['metrics'][k]=np.mean(valid) if valid else None
        case[route]=dict(arms=arms,windows=windows);print(route,flush=True)
    keys=next(iter(case.values()))['arms']['A-now']['metrics']
    summary={arm:{k:interval([v['arms'][arm]['metrics'][k] for v in case.values()]) for k in keys} for arm in ARMS}
    comparisons={}
    for base in ('A-now','B-prefix'):
        deltas={}
        for k in keys:
            vals=[]
            for v in case.values():
                a=v['arms']['A-hold']['metrics'][k];b=v['arms'][base]['metrics'][k]
                vals.append(a-b if a is not None and b is not None else None)
            deltas[k]=interval(vals)
        comparisons['A-hold_minus_'+base]=deltas
    (H/'results.json').write_text(json.dumps(dict(routes=case,summary=summary,comparisons=comparisons),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    if len(sys.argv)>1:
        H=Path(sys.argv[1]).resolve();orig.H=orig.ev.H=H
        D=orig.D=orig.ev.D=json.loads((H/'design.json').read_text())
    main()
