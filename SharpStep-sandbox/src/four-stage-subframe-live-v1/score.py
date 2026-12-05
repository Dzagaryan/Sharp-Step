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
    if len(vals)==1:return dict(n=1,mean=vals[0],lo=None,hi=None)
    if any(v is None for v in vals):return dict(n=len(vals),mean=None,lo=None,hi=None)
    x=np.asarray(vals);m=float(x.mean());d=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return dict(n=len(x),mean=m,lo=m-d,hi=m+d)

def receipts(route,arm):
    p=H/'cases'/(route+'-'+arm)
    inp=json.loads((p/'events.json').read_text());fr=inp['frames'];acts=inp['acts']
    se={x['selected']:x for x in acts if x['selected'] is not None}
    with np.load(p/'wall-clock.npz') as w:o=float(w['epoch']);tt=w['time_s'];host=w['host_s']
    spec=next(r for r in D['clips'] if r['clip_id']==route)
    ctr=np.array([f['center_s'] for f in fr])
    np.testing.assert_allclose(ctr,(np.arange(72)+.5)/30+.005,rtol=0,atol=1e-11)
    stamps=np.interp(ctr,tt,host);rtf=(tt[-1]-tt[0])/(host[-1]-host[0]);debt=(host-o-tt)*1000
    period=ev.p95(np.diff(stamps)*1000);fps=71/(stamps[-1]-stamps[0])
    work=json.loads((p/'work.json').read_text())
    worker=[work['frames'][str(i)]['worker'] for i in ids]
    dispatch=[work['frames'][str(i)]['main_dispatch'] for i in ids]
    pre=[work['frames'][str(i)]['pre'] for i in ids]
    with np.load(p/'actors.npz') as u:ts=u['time_s'];joint=u['joint_target']
    with np.load(p/'physics'/'trajectory.npz') as z:
        np.testing.assert_array_equal(joint,z['joint_target_issued_rad'][0,1:])
        np.testing.assert_allclose(ts,z['joint_target_applied_s'][1:],atol=1.e-9,rtol=0)
        np.testing.assert_array_equal(joint,z['joint_target_rad'][0,np.searchsorted(z['time_s'],ts+.005-1.e-9)])
    assert joint.shape==(124,12)
    trails=json.loads((p/'row-events.json').read_text()); before=0
    if arm in ('B-rows','B-partial'):
        assert len(trails)==72
        for i in range(72):
            log=trails[str(i)];assert len(log)==6
            for mark in log:
                assert mark['source_max']==mark['observed_sim'] and mark['source_max']+1.e-9>=mark['sim_end']>=mark['sample_last']-1.e-9
                assert mark['kick']<=mark['begin']<=mark['render']<=mark['adc']<=fr[i]['raw_host']
                if mark['adc']<=o+fr[i]['last_row_end_s'] and i in ids:before+=1
    if arm=='B-partial':
        taps=json.loads((p/'tap-events.json').read_text())
        with np.load(p/'vision'/'frames.npz') as az:stamps2=az['subframe_s']
        for i in range(72):
            visited=[];past=stamps2[i].ravel()
            groups=taps[str(i)]
            for job in groups:
                assert job['last']<=job['tick']+1.e-10 and job['kick']<=job['begin']<=job['finish']<=fr[i]['raw_host']
                nt=round(job['tick']*200);expected=np.ceil((past-1.e-11)*200).astype(int)
                lane=(np.arange(len(past))//8//36)%3
                candidates=[np.flatnonzero((expected==nt)&(lane==j)) for j in range(3)]
                import hashlib
                match=[v for v in candidates if len(v) and hashlib.sha256(v).hexdigest()==job['indices_sha']]
                assert len(match)==1 and len(match[0])==job['n']
                visited.extend(match[0].tolist())
            assert sorted(visited)==list(range(216*8))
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
    used=sum(v['tick'] is not None for v in clocks)
    gate=bool(used>=57 and rtf>=.98 and fps>=29.4 and ev.p95(debt)<=10 and debt[-1]<=20 and period<=45)
    return dict(engineering_ok=gate,rtf=rtf,fps=fps,period95=period,tick_debt95=ev.p95(debt),end_debt=debt[-1],
                raw_worker_cpu=float(np.mean(worker)),raw_dispatch_cpu=float(np.mean(dispatch)),prepare_cpu=float(np.mean(pre)),
                raw_worker_cpu95=ev.p95(worker),full_process_cpu=work['process_during_physics_s'],
                tail=p95('tail'),raw=p95('lat_raw'),rgb=p95('lat_rgb'),motor=p95('lat_motor'),
                used=sum(v['tick'] is not None for v in clocks),timely_33=sum(v['lat_motor'] is not None and v['lat_motor']<=1000/30 for v in clocks),
                marker=sum(v['marker'] for v in clocks),adc_tiles_by_close=before,frames=clocks)

def main():
    out={}
    for spec in D['clips']:
        route=spec['clip_id'];arms={};images={}
        for arm in ('B-rows','B-partial'):
            images[arm],summary=ev.load_one(route,arm)
            arms[arm]=dict(photo=summary['photo'],timing=summary['timing'],receipt=receipts(route,arm))
        wa=[]
        for first in wins:
            xyz,ids0=ev.track.landmarks(images['B-rows'],first)
            depth_ok=np.ones(len(xyz),dtype=bool)
            for d in images.values():
                z=((xyz-d['pos'][first])@d['rot'][first])[:,0]
                depth_ok &= (z>=.4)&(z<=1.)
            xyz,ids0=xyz[depth_ok],ids0[depth_ok]
            tr={arm:ev.track.track(data,first,xyz,ids0) for arm,data in images.items()}
            common=tr['B-rows']['eligible'] & tr['B-partial']['eligible']
            row=dict(first=int(first),initial=len(xyz),common=int(common.sum()))
            for arm,tracks in tr.items():
                row[arm]={}
                for stage in ('raw','warp','post'):
                    row[arm][stage]=dict(epe=float(tracks['errors'][stage][common].mean()) if common.any() else None,
                                         ret=100*float(tracks['alive'][stage][common].mean()) if common.any() else None)
            wa.append(row)
        for arm in arms:
            ok=[w for w in wa if w['common']>0]
            metrics={k:arms[arm]['receipt'][k] for k in ('tail','raw','rgb','motor','used','marker','timely_33','raw_worker_cpu','raw_dispatch_cpu','prepare_cpu','raw_worker_cpu95','full_process_cpu')}
            for stage in ('raw','warp','post'):
                for k in ('scene_full','scene_crop8'):
                    metrics[stage+'_'+k]=arms[arm]['photo'][stage][k]
            for k in ('epe','ret'):metrics[k]=float(np.mean([w[arm]['post'][k] for w in ok])) if ok else None
            arms[arm]['metrics']=metrics
        out[route]=dict(arms=arms,windows=wa)
    metrics=next(iter(out.values()))['arms']['B-rows']['metrics']
    summary={arm:{k:interval([v['arms'][arm]['metrics'][k] for v in out.values()]) for k in metrics} for arm in ('B-rows','B-partial')}
    deltas={}
    for k in metrics:
        diff=[]
        for row in out.values():
            a=row['arms']['B-rows']['metrics'][k];b=row['arms']['B-partial']['metrics'][k]
            diff.append(None if a is None or b is None else b-a)
        deltas[k]=interval(diff)
    report=dict(routes=out,summary=summary,partial_minus_rows=deltas)
    (H/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(deltas,indent=1))

if __name__=='__main__':
    if len(sys.argv)>1:
        H=Path(sys.argv[1]).resolve();ev.H=H;D=ev.D=json.loads((H/'design.json').read_text())
    main()
