"""Переоценка вмешательств тормоза, маркированного первым RGB, и план мощности."""
from collections import Counter,defaultdict
from math import ceil
from scipy.stats import beta,binom
import json

import numpy as np
from audit import folder, fp, read, ROOT, write_csv


def state(p,event,horizon):
    with np.load(p/'body-truth.npz') as w:
        t=w['time_s']
        pos=w['root_pos_w']
        stamps=np.r_[event,t[(t>event)&(t<event+horizon)],event+horizon]
        cost=float(np.max(np.interp(stamps,t,pos[:,0]))-np.interp(event,t,pos[:,0]))
        fingerprints=[fp(w[key]) for key in ('root_pos_w','root_quat_wxyz','lin_vel_w')]
    with np.load(p/'actual-actions.npz') as w:
        fingerprints += [fp(w[key]) for key in ('raw_actor_12','processed_joint_targets_12','command_body_3')]
    return cost,fingerprints


def calibrate(p,d,s,branch):
    rows=[]
    for dose in d['calibration_doses_ms']:
        run=p/'clock'/f"{s['clip_id']}-{branch}-{dose}"
        doc=read(run/'clock.json')
        event=s['signal_s']
        tick=None if dose=='omit' else ceil(event*50-1e-8)+dose//20
        assert doc['brake_tick']==tick
        with np.load(run/'actual-actions.npz') as z:
            commands=z['command_body_3']
            if tick is None:
                assert not doc['actual_markers'] and np.all(commands[:,0]>.1)
            else:
                assert doc['actual_markers'][0]['sha']==fp(z['raw_actor_12'][tick])
                assert commands[tick-1,0]>.1 and np.all(commands[tick:]==0)
        excursion,hashes=state(run,event,d['horizon_s'])
        rows.append(dict(dose=dose,tick=tick,excursion=excursion,hashes=hashes))
    crossing=next((i for i,r in enumerate(rows[:-1]) if r['excursion']-rows[0]['excursion']>d['tolerance_m']+1e-9),None)
    last=rows[crossing-1 if crossing is not None else -2]['tick']
    first=None if crossing is None else rows[crossing]['tick']
    raw=rows[-1]['excursion']-rows[0]['excursion']
    return rows,last,first,raw>d['tolerance_m']+1e-9


def evaluate(tag):
    p=folder(tag)
    d=read(p/'design.json')
    ds={s['clip_id']:s for s in d['clips']}
    oc=[]
    for rid,branch in d['assignments']:
        s=ds[rid];event=s['signal_s']
        doses,last_safe,first_unsafe,positive=calibrate(p,d,s,branch)
        for arm in d['arms']:
            for stimulus in ('stop','go'):
                run=p/'cases'/f'{rid}-{branch}-{arm}-{stimulus}'
                cam=read(run/'vision/camera.json')['frames']
                assert len(cam)==102
                c=read(run/'controller.json')
                delivered=0
                with np.load(run/'actual-actions.npz') as a:
                    t=a['applied_s']; actions=a['raw_actor_12'];target=a['processed_joint_targets_12'];cmd=a['command_body_3']
                    for i,r in enumerate(cam):
                        assert r['frame_id']==i
                        if r['ack_native_s'] is None:continue
                        k=round(r['ack_native_s']*50)
                        assert abs(t[k]-r['ack_native_s'])<1e-8 and abs(a['applied_host_monotonic_s'][k]-r['ack_wall_s'])<1e-8
                        assert fp(actions[k])==r['ack_actor_sha256'] and r['consumer_rgb_sha256']==r['enhanced_sha']
                        delivered+=1
                    app=c['actual_stop_write']
                    frame=tick=None
                    if app:
                        frame,tick=app['frame_id'],round(app['native_s']*50)
                        assert fp(actions[tick])==app['actor_sha256'] and fp(target[tick])==app['joint_sha256']
                        assert cam[frame]['first_stop_action'] and cam[frame]['decision']=='stop' and cam[frame]['ack_native_s']==t[tick]
                        assert cmd[tick-1,0]>.1 and np.all(cmd[tick:]==0)
                    else:assert np.all(cmd[:,0]>.1)
                ex,h=state(run,event,d['horizon_s'])
                twin=next((v for v in doses if v['tick']==tick),None)
                eq=twin is not None and twin['hashes']==h and abs(ex-twin['excursion'])<1e-7
                wrong=sum(v['decision']=='stop' and (stimulus=='go' or v['close_s']<=event) for v in cam)
                if stimulus=='go':out='GO_correct' if frame is None and not wrong else 'GO_false'
                elif frame is None:out='STOP_missed'
                elif not positive or not eq or wrong:out='STOP_unresolved'
                elif tick<=last_safe:out='STOP_timely'
                elif first_unsafe is not None and tick>=first_unsafe:out='STOP_late'
                else:out='STOP_unresolved'
                oc.append(dict(archive=tag,route=rid,branch=branch,camera=arm,stimulus=stimulus,frames=len(cam),acks=delivered,
                        stop_frame=frame,actual_tick=tick,calibrated_doses=len(doses),last_safe_tick=last_safe,
                        first_unsafe_tick=first_unsafe,right_censored=first_unsafe is None,positive=bool(positive),matched_twin=eq,
                        excess_cm=100*(ex-doses[0]['excursion']),outcome=out))
    return oc


def plan():
    rows=[]
    for alpha in (.05,.025,.05/8):
        for misses in (0,1,2,3):
            n=misses+1
            while beta.ppf(alpha,n-misses,misses+1)<.95:n+=1
            rows.append(dict(alpha=alpha,fail_or_unknown=misses,min_n=n,lower=float(beta.ppf(alpha,n-misses,misses+1))))
    return rows


if __name__=='__main__':
    res=[]
    for key in ('chroma-exact-confirm','light-switch-live'):
        res.extend(evaluate(key))
    write_csv('stop-events.csv',res)
    write_csv('sample-size.csv',plan())
    groups=defaultdict(Counter)
    for r in res:
        g=groups[r['archive']+'/'+r['camera']]
        g.update({r['outcome']:1,'frames':r['frames'],'motor_acks':r['acks']})
    (ROOT/'stop-events.json').write_text(json.dumps(groups,indent=2)+'\n')
