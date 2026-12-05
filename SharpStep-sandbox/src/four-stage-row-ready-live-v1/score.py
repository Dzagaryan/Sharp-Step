"""Use actual motor receipts and matched common world points on the two independent physical branches."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.stats import t
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'four-stage-rates-live-v1'))
import evaluate as ev
ev.H=H
D=ev.D=json.loads((H/'design.json').read_text())
ids=ev.ASSIGNED=np.array(D['primary_frame_ids'])
wins=ev.WINDOWS=ids[::12]
from repeat import invalid

def interval(vals):
    if any(v is None for v in vals):return dict(n=len(vals),mean=None,lo=None,hi=None)
    x=np.asarray(vals);m=float(x.mean());d=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return dict(n=len(x),mean=m,lo=m-d,hi=m+d)

def receipts(route,arm):
    p=H/'cases'/(route+'-'+arm)
    inp=json.loads((p/'events.json').read_text());fr=inp['frames'];acts=inp['acts']
    se={x['selected']:x for x in acts if x['selected'] is not None}
    with np.load(p/'wall-clock.npz') as w:o=float(w['epoch'])
    with np.load(p/'actors.npz') as u:ts=u['time_s'];joint=u['joint_target']
    with np.load(p/'physics'/'trajectory.npz') as z:
        np.testing.assert_array_equal(joint,z['joint_target_issued_rad'][0,1:])
        np.testing.assert_allclose(ts,z['joint_target_applied_s'][1:],atol=1.e-9,rtol=0)
        np.testing.assert_array_equal(joint,z['joint_target_rad'][0,np.searchsorted(z['time_s'],ts+.005-1.e-9)])
    assert joint.shape==(124,12)
    trails=json.loads((p/'row-events.json').read_text()); before=0
    if arm=='B-rows':
        assert len(trails)==72
        for i in range(72):
            log=trails[str(i)];assert len(log)==6
            for mark in log:
                assert mark['source_max']==mark['observed_sim'] and mark['source_max']+1.e-9>=mark['sim_end']>=mark['sample_last']-1.e-9
                assert mark['kick']<=mark['begin']<=mark['render']<=mark['adc']<=fr[i]['raw_host']
                if mark['adc']<=o+fr[i]['last_row_end_s'] and i in ids:before+=1
    for e in fr:
        assert e['exposure_ms']==8 and e['post_cut_host']==e['raw_host'] and not e['timeout']
        for name,(native,host) in e['post_packets'].items():
            if name in ('imu','contact','enc'): assert abs(native*50-round(native*50))<1.e-8
            assert host<=e['raw_host']-o+1.e-8
    clocks=[]
    for i in ids:
        f=fr[i];act=se.get(i);c=o+f['center_s']
        clocks.append(dict(frame=int(i),lat_raw=(f['raw_host']-c)*1000,tail=(f['raw_host']-o-f['last_row_end_s'])*1000,
                        lat_rgb=(f['ready_host']-c)*1000,lat_motor=(act['applied_host']-c)*1000 if act else None,
                        marker=bool(act and act['marker'] is not None),tick=None if not act else act['tick']))
    p95=lambda key:ev.p95([v[key] if v[key] is not None else np.inf for v in clocks])
    return dict(engineering_ok=not invalid(p),tail=p95('tail'),raw=p95('lat_raw'),rgb=p95('lat_rgb'),motor=p95('lat_motor'),
                used=sum(v['tick'] is not None for v in clocks),timely_33=sum(v['lat_motor'] is not None and v['lat_motor']<=1000/30 for v in clocks),
                marker=sum(v['marker'] for v in clocks),adc_tiles_by_close=before,frames=clocks)

def main():
    out={}
    for spec in D['clips']:
        route=spec['clip_id'];arms={};images={}
        for arm in ('B-late','B-rows'):
            images[arm],summary=ev.load_one(route,arm)
            arms[arm]=dict(photo=summary['photo'],timing=summary['timing'],receipt=receipts(route,arm))
        wa=[]
        for first in wins:
            xyz,ids0=ev.track.landmarks(images['B-late'],first)
            depth_ok=np.ones(len(xyz),dtype=bool)
            for d in images.values():
                z=((xyz-d['pos'][first])@d['rot'][first])[:,0]
                depth_ok &= (z>=.4)&(z<=1.)
            xyz,ids0=xyz[depth_ok],ids0[depth_ok]
            tr={arm:ev.track.track(data,first,xyz,ids0) for arm,data in images.items()}
            common=tr['B-late']['eligible'] & tr['B-rows']['eligible']
            row=dict(first=int(first),initial=len(xyz),common=int(common.sum()))
            for arm,tracks in tr.items():
                row[arm]={}
                for stage in ('raw','warp','post'):
                    row[arm][stage]=dict(epe=float(tracks['errors'][stage][common].mean()) if common.any() else None,
                                         ret=100*float(tracks['alive'][stage][common].mean()) if common.any() else None)
            wa.append(row)
        for arm in arms:
            ok=[w for w in wa if w['common']>0]
            metrics={k:arms[arm]['receipt'][k] for k in ('tail','raw','rgb','motor','used','marker','timely_33')}
            for stage in ('raw','warp','post'):
                for k in ('scene_full','scene_crop8'):
                    metrics[stage+'_'+k]=arms[arm]['photo'][stage][k]
            for k in ('epe','ret'):metrics[k]=float(np.mean([w[arm]['post'][k] for w in ok])) if ok else None
            arms[arm]['metrics']=metrics
        out[route]=dict(arms=arms,windows=wa)
    metrics=next(iter(out.values()))['arms']['B-late']['metrics']
    summary={arm:{k:interval([v['arms'][arm]['metrics'][k] for v in out.values()]) for k in metrics} for arm in ('B-late','B-rows')}
    deltas={}
    for k in metrics:
        diff=[]
        for row in out.values():
            a=row['arms']['B-late']['metrics'][k];b=row['arms']['B-rows']['metrics'][k]
            diff.append(None if a is None or b is None else b-a)
        deltas[k]=interval(diff)
    report=dict(routes=out,summary=summary,rows_minus_late=deltas)
    (H/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(deltas,indent=1))

if __name__=='__main__':main()
