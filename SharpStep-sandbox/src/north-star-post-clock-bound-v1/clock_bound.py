"""Causality floor and a frozen-host pixel availability replay, across 120 traced cases."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
SETS={'previous':RUNS/'north-star-window-live-v1','command':RUNS/'north-star-window-command-live-v1'}
MODES=('actual','schedule_floor','raw_floor','linear_floor','raw_fixed','linear_fixed','raw_grace','linear_grace')
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=1,allow_nan=False)+'\n')
def sha(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()

def fixed_slots(stamps,native_close,nt,enter,leave):
    # One camera finisher, ordered queue. A packet may be drained only after its optical close.
    slots=np.full(len(stamps),-1,int);start=0
    for j,(cut,poll_s) in enumerate(zip(leave,nt)):
        while start<len(slots) and native_close[start]<=poll_s+1e-9 and stamps[start]<=cut:
            slots[start]=j;start+=1
    return slots

def first_scheduled(stamps,closes,t):
    return np.maximum(stamps,t[np.searchsorted(t,closes-1e-9)])  # used only for simulated clock data

def grace_replay(stamps,native_close,new_slots,published,old_slots,raw_ack,nt,enter,leave,grace,epoch):
    out=np.full(len(stamps),np.nan);next_old=0;next_new=0
    # Let earlier pixels recover just the actually observed wait within the same poll.
    # No time is accumulated from former control ticks. Retain the measured post-poll actor tail.
    for j in range(len(raw_ack)):
        def waiting(times,front):
            if not grace[j] or front>=len(times) or native_close[front]>nt[j]+1e-9:
                return 0.
            return min(grace[j],max(0.,times[front]-enter[j]))
        w_factual=waiting(published,next_old); w_new=waiting(stamps,next_new)
        saved=max(0.,w_factual-w_new)
        ids=np.flatnonzero(new_slots==j)
        if len(ids):
            candidate=raw_ack[j]-saved
            # Preserve observed time from returning poll to the native 12D write.
            candidate=max(epoch+nt[j],candidate,stamps[ids].max()+max(0.,raw_ack[j]-leave[j]))
            out[ids]=candidate
        next_old+=int(np.sum(old_slots==j));next_new+=len(ids)
    return out

def one(tag,root,assignment):
    route,branch,arm,stim=assignment
    case=root/'cases'/'-'.join(assignment)
    cam=read(case/'vision/camera.json');rows=cam['frames'];polls=read(case/'vision/poll-events.json')['ticks']
    wall=read(case/'wall-clock.json');epoch=wall['epoch_monotonic_s']
    ctrl=read(case/'controller.json')
    with np.load(case/'actual-actions.npz') as a:
        tick=a['applied_s'];ack=a['applied_host_monotonic_s'];actors=a['raw_actor_12'];target=a['processed_joint_targets_12']
    with np.load(case/'wall-clock.npz') as a:
        t=a['native_time_s'];host=a['observed_host_monotonic_s']
    assert len(rows)==102 and len(polls)==len(tick)+1 and actors.shape==target.shape==(len(tick),12)
    assert np.min(host-epoch-t)>-1e-7
    nt=np.array([p['native_s'] for p in polls[:-1]])
    enter=np.array([p['enter_wall_s'] for p in polls[:-1]]);leave=np.array([p['exit_wall_s'] for p in polls[:-1]])
    np.testing.assert_allclose(nt,tick,atol=1e-8,rtol=0)
    assert np.all(ack>=leave) and np.all(enter+1e-7>=epoch+tick)
    f=np.arange(102);center=(f+.5)/30;scheduled=epoch+center;observed=np.interp(center,t,host)
    ms=np.array([r['exposure_ms'] for r in rows]);closes=np.array([r['complete_native_s'] for r in rows])
    np.testing.assert_allclose(closes,np.ceil(200*(center+ms/2000)-1e-8)/200,rtol=0,atol=1.e-8)
    lower_tick=np.searchsorted(tick,closes-1e-9);native_floor=epoch+tick[lower_tick]
    raw,lin,pb,pa=tuple(np.array([r[k] for r in rows]) for k in ['raw_ready_wall_monotonic_s','linear_ready_wall_monotonic_s','publish_before_wall_s','publish_after_wall_s'])
    assert np.all(lin<=raw) and np.all(raw<=pb) and np.all(pb<=pa)
    actual_slots=np.full(102,-1,int);stop_frame=None;grace=np.zeros(len(tick))
    for ts,dt in cam['grace_calls']:
        j=round(ts*50)
        if j<len(grace):grace[j]=dt/1000.
    for j,p in enumerate(polls):
        for i in p['consumed_ids']:
            assert actual_slots[i]<0 and j<len(nt) and j>=lower_tick[i]
            actual_slots[i]=j;r=rows[i]
            assert r['frame_id']==i and abs(r['ack_wall_s']-ack[j])<1e-8 and abs(r['ack_native_s']-nt[j])<1e-8
            assert r['ack_actor_sha256']==sha(actors[j]) and r['enhanced_sha']==r['consumer_rgb_sha256']
            assert pb[i]<=r['poll_wall_s']<=leave[j]<=ack[j] and r['poll_enter_wall_s']==enter[j] and r['poll_exit_wall_s']==leave[j]
            if r['first_stop_action']:stop_frame=i
    assert np.all(actual_slots>=0) and not polls[-1]['consumed_ids']
    if stop_frame is not None:
        stop=ctrl['actual_stop_write'];j=actual_slots[stop_frame]
        assert stop['frame_id']==stop_frame and stop['actor_sha256']==sha(actors[j]) and stop['joint_sha256']==sha(target[j])
    observed_ack=ack[actual_slots]; assert np.all(observed_ack+1e-8>=native_floor)
    before= fixed_slots(pb,closes,nt,enter,leave); after=fixed_slots(pa,closes,nt,enter,leave)
    assert np.all(before>=0) and np.all(after>=0)
    # The Future becomes visible within the recorded bracket. This requirement
    # detects whether using the entire observed poll interval overestimates availability.
    mismatch_before=np.flatnonzero(before!=actual_slots)
    mismatch_after=np.flatnonzero(after!=actual_slots)
    b_after=grace_replay(pa,closes,after,pa,after,ack,nt,enter,leave,grace,epoch)
    replay_exact=int(np.sum(np.abs(b_after-observed_ack)<1e-7))
    times=dict(actual=observed_ack,schedule_floor=native_floor,raw_floor=np.maximum(raw,native_floor),linear_floor=np.maximum(lin,native_floor))
    scenarios={}
    for name,st in [('raw',raw),('linear',lin)]:
        sel=fixed_slots(st,closes,nt,enter,leave)
        assert np.all(sel>=0) and np.all(sel<=actual_slots)
        times[name+'_fixed']=ack[sel]
        times[name+'_grace']=grace_replay(st,closes,sel,pa,after,ack,nt,enter,leave,grace,epoch)
        assert np.all(times[name+'_grace']+1e-7>=np.maximum(st,native_floor))
        scenarios[name]=dict(moved=int(np.sum(sel<actual_slots)),earlier_by_slots=(actual_slots-sel).tolist(),
            sim_slot_s=tick[sel].tolist(),candidate_tick_before_actual=(sel<actual_slots).tolist())
    phases=f%3
    return dict(set=tag,case=case.name,route=route,branch=branch,arm=arm,stim=stim,n=len(f),
        measured_age_ms={k:(1000*(v-scheduled)).tolist() for k,v in times.items()},
        observed_center_ages_ms={k:(1000*(v-observed)).tolist() for k,v in times.items()},shutters_ms=ms.tolist(),
        first_stop_frame=stop_frame,actual_publish_before_mismatch=mismatch_before.tolist(),actual_publish_after_mismatch=mismatch_after.tolist(),
        calibrated_replay_exact=replay_exact,scenarios=scenarios,actual_slots=actual_slots.tolist(),first_native_slots=lower_tick.tolist(),
        grace={'calls':int((grace>0).sum()),'longer_than_nominal_three_ms':int((grace>.003).sum()),'max_ms':1000*float(grace.max())},
        stages_rel_to_scheduled_center_ms={'linear':(1000*(lin-scheduled)).tolist(),'raw':(1000*(raw-scheduled)).tolist(),'publish':(1000*(pa-scheduled)).tolist()})

def quantile95(values):
    return float(np.percentile(values, 95, method='inverted_cdf'))


def summary(group):
    out={}
    for typ in ('measured_age_ms','observed_center_ages_ms'):
        z={}
        for k in MODES:
            v=np.asarray([c[typ][k] for c in group])
            arr=v.ravel()
            z[k]=dict(p95=quantile95(arr),interpolated_p95=float(np.percentile(arr,95)),mean=float(arr.mean()),within_period=int((arr<=1000/30).sum()),
                phases=[quantile95(v[:,j::3]) for j in range(3)])
        out[typ]=z
    out['assigned']=sum(c['n'] for c in group)
    out['rgba_prechecks']=sum(c['calibrated_replay_exact'] for c in group)
    out['raw_moved']=sum(c['scenarios']['raw']['moved'] for c in group)
    out['linear_moved']=sum(c['scenarios']['linear']['moved'] for c in group)
    out['first_stop_actual']=sum(c['first_stop_frame'] is not None for c in group)
    out['first_stop_replay']={k:sum(c['scenarios'][k]['candidate_tick_before_actual'][c['first_stop_frame']] for c in group if c['first_stop_frame'] is not None) for k in ('raw','linear')}
    return out

def aggregate():
    cases=[read(p) for p in sorted((ROOT/'cases').glob('*.json'))];assert len(cases)==120
    groups={}
    for key in SETS:
        chosen=[c for c in cases if c['set']==key]
        groups[key]={}
        for arm in sorted({c['arm'] for c in chosen}):
            sg=[c for c in chosen if c['arm']==arm]
            groups[key][arm]={label:summary([c for c in sg if c['stim']==label]) for label in ('stop','go') if any(c['stim']==label for c in sg)}
    for key, arms in groups.items():
        published = read(SETS[key] / 'result.json')['arms']
        for arm, data in arms.items():
            measured = data['stop']['measured_age_ms']['actual']['p95']
            official = published[arm]['p95_scheduled_ms']
            np.testing.assert_allclose(measured, official, rtol=0, atol=1e-6)
            data['stop']['published_scheduled_p95_ms'] = official
    qa=dict(cases=len(cases),all_scheduled=sum(c['n'] for c in cases),actual_published_before_mismatches=sum(len(c['actual_publish_before_mismatch']) for c in cases),
        actual_published_after_mismatches=sum(len(c['actual_publish_after_mismatch']) for c in cases),
        calibrated_factual_replay_exact=sum(c['calibrated_replay_exact'] for c in cases))
    write(ROOT/'results.json',dict(qa=qa,groups=groups))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',choices=('previous','command','aggregate'));k=parser.parse_args().run
    if k=='aggregate':aggregate()
    else:
        (ROOT/'cases').mkdir(exist_ok=True)
        for assignment in read(SETS[k]/'design.json')['order']:
            result=one(k,SETS[k],assignment);write(ROOT/'cases'/(k+'-'+result['case']+'.json'),result)
