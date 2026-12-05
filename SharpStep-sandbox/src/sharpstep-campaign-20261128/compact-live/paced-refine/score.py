"""Verify every First/Revise write and score the actual source seen by the sink."""
import json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from measure import read,dump,q,mean,mpsnr,sha,mse,ServoVision,filter_rgb
sys.path.insert(0,str(HERE.parent.parent/'student-restoration/portable'))
from scorer import Scorer,causal_fields
def rank(x):
    v=np.sort(x)[int(np.ceil(.95*len(x)))-1];return float(v) if np.isfinite(v) else None
def signals(x):
    return [float(np.mean(x)),float(np.sum(x))]
def score(d,net):
    a=read(d/'actor.json');s=read(d/'sink.json');pub=read(d/'publisher.json')
    mode=a['mode'];route=a['route'];policy=a['policy'];epoch=a['epoch']
    src=HERE.parent/'runs'/route/'Photon/vision'
    with np.load(src/'frames.npz') as z:raw,ref,boxes=[z[k] for k in ('raw','target','box_center_x')]
    with np.load(src/'camera-imu.npz') as z:ts,rates=z['measured_s'],z['imu_flu']
    assert sha(raw)==pub['source_sha256']
    with np.load(d/'selected.npz') as z:sel=z['ids'].astype('i8');opt=z['rgb']
    centers=(np.arange(len(raw))+.5)/30;closes=centers+.010
    n=len(centers)
    base=np.stack([filter_rgb(x,1000,20) for x in raw]);enh=base.copy();enh[sel]=opt
    orig=mse(base,ref);optical=mse(enh,ref);g=mpsnr(optical)-mpsnr(orig)
    starts={z['tick']:z for z in a['first_use']};rev={z['tick']:z for z in a['revisions']};held={z['tick']:z for z in a['holds']}
    assert set(sel)=={z['i'] for z in starts.values() if z['source']!='Photon'}|{z['i'] for z in rev.values()}
    assert len(set(z['i'] for z in rev.values()))==len(rev) and not (set(rev)&set(starts))
    assert policy=='Revise' or not rev
    assert np.all(np.diff([v[2] for v in a['imu']])>=0)
    np.testing.assert_array_equal(np.array([v[1] for v in a['imu']]),rates[:len(a['imu']),:3])
    for i in sel:
        key='candidate' if mode=='Gyro' else 'rgb'
        guide=np.zeros((2,216,384),'u1')
        if mode=='Gyro':
            nr=a['guide'][str(i)]['n']
            assert a['imu'][nr-1][2]<=epoch+round(closes[i]*1e9)
            guide=causal_fields(ts[:nr],rates[:nr],[centers[i]])[0][0]
        np.testing.assert_array_equal(net.predict(raw[i],guide,(key,))[key],enh[i])
    us0=np.array([ServoVision.find_box(x) for x in base])
    us1=np.array([ServoVision.find_box(x) for x in enh])
    yaw=lambda u:float(np.clip(-2.4*(u-250.)/276.,-.7,.7))
    first_age=np.full(n,np.inf);last_src={};first_src={};ontime_last={};state_i=-1;state_arm=0
    all_ages=[];all_gain=[];errs=[];paired_err=[];chosen_m=[];photon_m=[];out=[];changed=0;writejit=[];repeat_ages=[];first_rg=[];early=0
    for k,i,arm,w,r,y in s:
        tick=a['scheduled_ticks_ns'][k];assert w>=tick and r>=w;writejit.append((w-tick)/1e6)
        if i<0:
            assert state_i<0
            continue
        age=(r-epoch)/1e6-centers[i]*1000
        if k in starts:
            z=starts[k];assert z['i']==i and i>state_i
            state_i=i;state_arm={'Photon':0,'RGB':1,'Gyro':2}[z['source']]
            first_age[i]=age;first_src[i]=state_arm;first_rg.append(age)
        elif k in rev:
            z=rev[k];assert z['i']==i==state_i and state_arm==0
            h=held[k];assert h['optional_buffer_received'] and not h['newer_source_due'] and h['age_s']<=1/30
            state_arm={'RGB':1,'Gyro':2}[z['source']]
            repeat_ages.append(age)
        else:assert i==state_i
        assert state_arm==arm
        img=enh[i] if arm else base[i]
        if k in starts or k in rev:
            z=(starts if k in starts else rev)[k];assert sha(img)==z['selected_sha256']
        if arm:
            assert a['worker'][str(i)]['received_ns']<=((rev.get(k) or starts.get(k) or {}).get('actor_poll_ns',w))
        assert abs(y-yaw(us1[i] if arm else us0[i]))<1e-7
        last_src[i]=arm
        if age<=1000/30:ontime_last[i]=arm
        latest=np.flatnonzero(closes<=(tick-epoch)/1e9+1e-9)
        if not len(latest):
            early+=1
            continue
        oracle=yaw(boxes[latest[-1]])
        all_ages.append(age);all_gain.append(float(g[i]) if arm else 0.)
        errs.append(abs(y-oracle));paired_err.append(abs(yaw(us0[i])-oracle));changed+=abs(y-yaw(us0[i]))>1e-6
        chosen_m.append(optical[i] if arm else orig[i]);photon_m.append(orig[i])
        out.append([k,i,int(arm),age,float(errs[-1]),float(paired_err[-1]),float(all_gain[-1])])
    def byframe(policies):
        ids=list(policies)
        if not ids:return dict(n=0)
        m=np.array([optical[i] if policies[i] else orig[i] for i in ids])
        return dict(n=len(ids),enhanced=sum(bool(policies[i]) for i in ids),mean_db=float((mpsnr(m)-mpsnr(orig[ids])).mean()),
                    pooled_db=float(-10*np.log10(m.sum()/orig[ids].sum())),chosen_mse_sum=float(m.sum()),photon_mse_sum=float(orig[ids].sum()))
    eligible={h['i'] for h in held.values() if not h['prior_arm'] and not h['newer_source_due'] and h['age_s']<=1/30}
    ready={h['i'] for h in held.values() if not h['prior_arm'] and not h['newer_source_due'] and h['age_s']<=1/30 and h['optional_buffer_received']}
    late={h['i'] for h in held.values() if not h['prior_arm'] and not h['newer_source_due'] and h['age_s']>1/30 and h['optional_buffer_received']}
    return dict(route=route,mode=mode,policy=policy,assigned=n,n_50hz_writes=len(s),first=byframe(first_src),last=byframe(last_src),
        last_timely=byframe(ontime_last),first_actual_ontime=int(np.sum(first_age<=1000/30)),revised=len(rev),revised_actual_ontime=int(sum(v<=1000/30 for v in repeat_ages)),
        first_absolute_p95_ms=rank(first_age),first_age_ms=[float(v) if np.isfinite(v) else None for v in first_age],
        revised_actual_age_p95_ms=q(repeat_ages),ready_revisions=len(ready),possible_revisions_without_cost=len(eligible),
        later_ready_unapplied_ids=len(late),revisions_beyond_deadline=int(sum(v>1000/30 for v in repeat_ages)),selected_reproduced=len(sel),
        total_tick_gain_mean_db=float(np.mean(all_gain)),total_tick_gain_pooled_db=float(-10*np.log10(sum(chosen_m)/sum(photon_m))),
        scored_yaw_ticks=len(errs),yaw_mae_all_ticks=float(np.mean(errs)),yaw_mae_paired_photon_same_ids=float(np.mean(paired_err)),
        tick_age_p95_ms=q(all_ages),write_jitter_p95_ms=q(writejit),changed_yaw_vs_same_ids=int(changed),
        n_start_before_first_closed=early,trace=out)
if __name__=='__main__':
    net=Scorer(threads=2)
    for p in sorted((HERE/'runs').glob('*/*/*/actor.json')):
        dest=p.parent/'metrics.json'
        if dest.exists():continue
        dump(dest,score(p.parent,net))
