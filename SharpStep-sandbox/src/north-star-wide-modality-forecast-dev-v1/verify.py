"""Independent class/rank scoring, physical bus slicing, source isolation and availability."""
import argparse,ast,csv,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import features as f
H=Path(__file__).resolve().parent
def runs_of(x):
    ans=[]
    for i in sorted(x):
        if ans and ans[-1][-1]==i-1:ans[-1].append(i)
        else:ans.append([i])
    return [[z[0],z[-1]] for z in ans]
def verify(src):
    result=f.read(src/'results.json');preds=f.read(src/'predictions.json');heads=f.read(src/'fitted.json')
    summary={};n=0
    for split,base in [('TRAIN',f.W),('DEV',f.A)]:
        details={}
        for route in sorted({r['route'] for r in preds[split]}):
            rows=[r for r in preds[split] if r['route']==route];path=base/'cases'/(route+'-base')
            with np.load(path/'actors.npz') as a:
                times=a['time_s'];bus=np.column_stack((a['body_request'][:,2],a['joint_target'])).astype(float)
            events=f.read(path/'branch.json')['applied']
            srcbody=np.load(path/'physics/trajectory.npz')
            np.testing.assert_array_equal(srcbody['joint_target_issued_rad'][0,1:],bus[:,1:])
            np.testing.assert_array_equal(srcbody['body_command_m_s_rad_s'][0,1:,2],bus[:,0])
            expected=f.geometry_label(split,route);p=heads['J'];covered=[]
            for r in rows:
                y=any(not expected[j] for j in range(r['i']+6,r['i']+10));assert y==r['y']
                for label in ['J','J_center']:
                    if label not in r['risk']:continue
                    t=times[r['tick']] if label=='J' else r['scheduled'];idx=np.flatnonzero(times<t-1e-8)[-5:];assert len(idx)==5
                    x=np.r_[bus[idx[-1]],np.add.reduce(bus[idx])/5]
                    z=(x-np.array(p['mean']))/np.array(p['scale']);score=np.clip(z,-5.,5.)@p['weights']+p['bias']
                    assert abs(1/(1+np.exp(-score))-r['risk'][label])<1e-12
                    assert r['src']['issued_prior' if label=='J' else 'center_prior']==times[idx[-1]]
                    if label=='J_center':
                        covered.append(times[r['tick']]-t if r['tick'] is not None else None)
                n+=1
            episodes=runs_of([r['i'] for r in rows if r['y'] and 'RSJ' in r['risk']])
            valid=[1000*v for v in covered if v is not None]
            details[route]=dict(overlapping_positive_current_indices=episodes,command_center_to_received_frame_tick_ms={'minimum':min(valid),'median':float(np.median(valid)),'max':max(valid)})
        summary[split]=details
        for mode,z in result['metrics'][split]['common'].items():
            rr=[r for r in preds[split] if 'RSJ'in r['risk'] and mode in r['risk']]
            pos=np.array([r['risk'][mode] for r in rr if r['y']]);neg=np.array([r['risk'][mode] for r in rr if not r['y']]);q=z['pooled']
            auc=((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg))
            ap=np.mean([np.sum(pos>=x)/(np.sum(pos>=x)+np.sum(neg>=x)) for x in pos])
            np.testing.assert_allclose([auc,ap],[q['auc'],q['ap']],atol=1e-13,rtol=0)
    # File-access audit of the actual command function on every cutoff: no visual or telemetry path.
    from unittest.mock import patch
    real=np.load;seen=[]
    def check(path,*args,**kw):
        assert Path(path).name=='actors.npz';seen.append(str(path));return real(path,*args,**kw)
    with patch.object(f.np,'load',check):
        t={i:(i+.5)/30 for i in range(51)}
        for s in f.read(f.A/'design.json')['clips']:assert len(f.commands(f.A/'cases'/(s['clip_id']+'-base'),t))==49
    return dict(frame_rows_verified=n,physical_marker_index_bursts=summary,strict_command_function_actual_read_files=sorted(set(seen)),original_fit_max_error=result['matched_frozen_weights'])
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=H);a=ap.parse_args();(a.out/'verification.json').write_text(json.dumps(verify(a.out),indent=2)+'\n')
