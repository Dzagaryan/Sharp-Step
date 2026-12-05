"""Counterfactual availability under a common pre-announced camera phase on recorded host clocks only."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
ARMS=('motion_c-photon_c','motion_s-photon_s','fixed8-photon')
# 10 2/3 ms puts the first GS8 closing at native tick 10 ms and opening at 2 ms.
GEOMETRIC_ADVANCE=(.5/30-0.006)*1000
ADVANCES=(0.,2.,4.,6.,8.,10.,GEOMETRIC_ADVANCE,12.,(.5/30-.004)*1000)
PHYS=.005

def read(p):return json.loads(p.read_text())

def prepare(arm):
    records=[]
    for src in sorted((ROOT/'photon-tiles-parallel').glob(f'*-{arm}')):
        cam=read(src/'vision/controller.json');wall=read(src/'vision/wall-clock.json');prog=read(src/'vision/photon-stages.json')
        native,host=np.array(wall['ticks']).T;epoch=wall['epoch_monotonic_s']
        logged={round(row['used_s'],4):w['host_used_s'] for row,w in zip(cam['rows'],wall['frames']) if row['used_s'] is not None}
        with np.load(src/'physics/trajectory.npz') as z:motor=z['joint_target_applied_s'];motor=motor[(motor>=0)&(motor<=.235)]
        cases=[]
        for i in range(6):
            c=(i+.5)/30;s=prog['frames'][i];p=prog['plans'][str(i)];w=wall['frames'][i];rr=cam['rows'][i]
            assert p['exposure_ms']==8 and 'geometry_cost_ms' not in p and p['selection'] in ('startup-fixed','fixed')
            cases.append(dict(frame=i,center=c,quality_label=p['selection'],oldready=s['wall_target_ready']-epoch,real_used=w['host_used_s'],native_used=rr['used_s']))
        records.append((src.name.split('-')[0],native,host,logged,motor,cases))
    assert len(records)==12
    return records

def closure(c):return np.ceil((c+.004)/PHYS-1e-10)*PHYS

def evaluate(records,advance,mode,clock='host',freshness_cap_ms=None):
    d=advance/1e3; result=[]
    original_age=.023333333333333336
    for clip,nat,host,logged,mot,frames in records:
        h=lambda t:float(np.interp(t,nat,host))
        arms={'conservative':-1,'optimistic':-1}
        for f in frames:
            i=f['frame'];c=f['center'];new=c-d;deadline_native=c+original_age
            assert new-.004>=-1e-9
            deadline=deadline_native if clock=='host' else h(deadline_native)
            if freshness_cap_ms is not None:deadline=min(deadline,h(new)+freshness_cap_ms/1000.)
            if mode=='native_bracket':ready=h(closure(new))+(f['oldready']-h(closure(c)))
            else:ready=max(h(closure(new)),f['oldready']+h(new)-h(c))
            r=dict(clip=clip,frame=i,deadline_external_ms=deadline*1000,new_center_native_ms=new*1000,new_center_observed_ms=h(new)*1000,
                   first_closed_pose_native_ms=closure(new)*1000,predicted_detection_ms=ready*1000,
                   detection_age_ms=(ready-h(new))*1000,detected_by_external=ready<=deadline+1e-10)
            # Earliest nonconflicting motor clock per frame. Independent 30fps exposures remain distinct.
            for variant in arms:
                first=None
                for k,t in enumerate(mot):
                    if k<=arms[variant]:continue
                    t=round(float(t),4);start=h(t);end=h(t+PHYS)
                    # Physical application occurs after the causal state tick and before the next.
                    exact=logged.get(t);lo=start if exact is None else exact;hi=end if exact is None else exact
                    # Latch time is not logged. Before native update is definitely ready, at actual application is the most generous possible case.
                    if variant=='conservative':admitted=(ready<=start+1e-10 and hi<=deadline+1e-10)
                    else:admitted=(ready<=hi+1e-10 and max(ready,lo)<=deadline+1e-10)
                    if admitted:
                        first=(k,t,lo,hi);break
                if first is None:r[variant]=None;continue
                k,t,lo,hi=first;arms[variant]=k
                r[variant]=dict(used_tick_ms=t*1000,recorded_if_known=round(t,4) in logged,
                                image_age_lower_ms=(max(ready,lo)-h(new))*1000,image_age_upper_ms=(min(hi,deadline)-h(new))*1000)
            result.append(r)
    def summarize(key):
        v=[r[key] for r in result if r[key] is not None]
        def group_frames(ids):return sum(r[key] is not None for r in result if r['frame'] in ids)
        return dict(count=len(v),frame0=group_frames([0]),frame3=group_frames([3]),by_frame=[group_frames([i]) for i in range(6)],
                    conditional_image_age_p95_lower_ms=float(np.percentile([x['image_age_lower_ms'] for x in v],95)) if v else None,
                    conditional_image_age_p95_upper_ms=float(np.percentile([x['image_age_upper_ms'] for x in v],95)) if v else None,
                    conditional_new_age_over_old_23_33_lower=sum(x['image_age_lower_ms']>original_age*1000+1e-6 for x in v),
                    conditional_new_age_over_old_23_33_upper=sum(x['image_age_upper_ms']>original_age*1000+1e-6 for x in v))
    return dict(detected_by_external=sum(r['detected_by_external'] for r in result),conservative=summarize('conservative'),optimistic=summarize('optimistic')),result

def actual(records):
    a=[];delays=[]
    for _,nat,host,logged,motor,frames in records:
        for f in frames:
            c=f['center'];D=c+.023333333333333336;used=f['real_used'];n=f['native_used'];i=f['frame'];h=lambda x:float(np.interp(x,nat,host));
            a.append((i,f['oldready']<=D+1e-10,n is not None and n<=D+1e-10,used is not None and used<=D+1e-10,used is not None and used<=h(D)+1e-10))
            if i in (0,3) and used is not None and n is not None and abs(n-D)<1e-10:delays.append((used-D)*1000)
    a=np.array(a,dtype=int)
    return dict(n=len(a),detected=int(a[:,1].sum()),native=int(a[:,2].sum()),external=int(a[:,3].sum()),mapped_external=int(a[:,4].sum()),
                external_by_frame=[int(a[a[:,0]==i,3].sum()) for i in range(6)],
                motor_native_equals_D_host_overrun_for_0_3_ms=[float(np.min(delays)),float(np.median(delays)),float(np.max(delays))])

if __name__=='__main__':
    scores={};chosen={};selected=GEOMETRIC_ADVANCE
    for arm in ARMS:
        records=prepare(arm);scores[arm]={'actual':actual(records),'common_advance_ms':{}};chosen[arm]={}
        for a in ADVANCES:
            key=f'{a:.4f}';scores[arm]['common_advance_ms'][key]={}
            for mode in ('native_bracket','continuous'):
                metrics,rows=evaluate(records,a,mode)
                fresh,_=evaluate(records,a,mode,freshness_cap_ms=23.333333333333336)
                metrics['joint_with_illustrative_old_freshness_limit']={k:fresh[k]['count'] for k in ('conservative','optimistic')}
                scores[arm]['common_advance_ms'][key][mode]=metrics
                if abs(a-selected)<1e-8:chosen[arm][mode]=rows
        scores[arm]['matched_simclock_secondary']=evaluate(records,selected,'native_bracket','mapped')[0]
    out=dict(method='offline conditional envelopes only; motor slots real, ext deadline immutable. Control latch unavailable, missing host application times bounded by bracketing native physical events.',
             chosen_from_native_grid_ms=selected,first_frame_complete_post_onset_max_advance_ms=ADVANCES[-1],arms=scores,prespecified_phase_rows=chosen)
    (ROOT/'maneuver-phase-frontier.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for arm,v in scores.items():
        print(arm,v['actual'])
        for a in (0.,6.,8.,GEOMETRIC_ADVANCE,ADVANCES[-1]):
            rows=v['common_advance_ms'][f'{a:.4f}']; print(round(a,2),{m:(o['conservative']['count'],o['optimistic']['count']) for m,o in rows.items()})
