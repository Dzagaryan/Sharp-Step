import json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from measure import read,dump,q,mean,mpsnr,sha,mse,ServoVision,filter_rgb
sys.path.insert(0,str(HERE.parent.parent/'student-restoration/portable'))
from scorer import Scorer,causal_fields
def rank(a):
    v=float(np.sort(a)[int(np.ceil(.95*len(a)))-1]);return None if not np.isfinite(v) else v
def elapsed(s,t):return (s-t)/1e6
def optical(ids,m0,m1):
    ar=np.asarray(ids,dtype='i8')
    if not len(ar):return dict(n=0,delta_mean_db=None,delta_pooled_db=None,chosen_mse_sum=0.,photon_mse_sum=0.)
    a,b=m0[ar],m1[ar]
    return dict(n=len(ar),delta_mean_db=float((mpsnr(a)-mpsnr(b)).mean()),delta_pooled_db=float(mpsnr(a.mean())-mpsnr(b.mean())),
                chosen_mse_sum=float(a.sum()),photon_mse_sum=float(b.sum()))
def score(d,net):
    a=read(d/'actor.json');sink=read(d/'sink.json');pub=read(d/'publisher.json')
    mode=a['mode'];route=a['route'];src=HERE.parent/'runs'/route/'Photon/vision';ep=a['epoch']
    with np.load(src/'frames.npz') as z:raw,ref,boxes=[z[k] for k in ('raw','target','box_center_x')]
    with np.load(src/'camera-imu.npz') as z:tt,rates=z['measured_s'],z['imu_flu']
    with np.load(d/'selected.npz') as z:sel=z['ids'].astype('i8');optional=z['rgb']
    assert sha(raw)==pub['source_sha256']
    total=len(raw);centers=(np.arange(total)+.5)/30;closes=centers+.010
    baseline=np.stack([filter_rgb(im,1000,20) for im in raw])
    actual=baseline.copy();actual[sel]=optional
    m0=mse(actual,ref);m1=mse(baseline,ref)
    raw_pub={v[0]:v for v in pub['raw']};observed=np.asarray([r[2] for r in a['imu']],dtype='i8')
    np.testing.assert_array_equal([r[0] for r in a['imu']],tt[:len(observed)])
    np.testing.assert_array_equal([r[1] for r in a['imu']],rates[:len(observed),:3])
    assert np.all(np.diff(observed)>=0) and np.all([r[2]>=r[3]>=ep+round(r[0]*1e9) for r in a['imu']])
    onset=[];release=[];service=[];delays=[];written=[];clock=[];fresh=[];timely=[];held=0;err=[];errbase=[];age=[];writes=[];streamdelta=[]
    first={row['tick']:row for row in a['first_use']};frames={row['i']:row for row in a['first_use']}
    assert set(sel)=={row['i'] for row in a['first_use'] if row['source']!='Photon'}
    assert set(a['raw'])=={str(i) for i in range(total)}
    last=-1
    for tick,idx,srcidx,write,receive,y in sink:
        assert tick==len(writes) and write>=a['scheduled_ticks_ns'][tick] and receive>=write
        written.append(elapsed(write,a['scheduled_ticks_ns'][tick]))
        delays.append(elapsed(receive,write))
        if idx>=0:
            if idx!=last:
                assert idx>last and idx==first[tick]['i']
                fresh.append(idx);lat=elapsed(receive,ep+round(centers[idx]*1e9))
                clock.append((idx,lat))
                if lat<=1000/30:timely.append(idx)
            else:held+=1
            last=idx
            source=['Photon','RGB','Gyro'][srcidx]
            assert source==frames[idx]['source']
            assert frames[idx]['selected_sha256']==sha(actual[idx])
            u=ServoVision.find_box(actual[idx]);u0=ServoVision.find_box(baseline[idx])
            assert abs(y-float(np.clip(-2.4*(u-250)/276.,-.7,.7)))<1e-7
            newest=np.flatnonzero(closes<=(a['scheduled_ticks_ns'][tick]-ep)/1e9+1e-9)
            assert len(newest)>0
            oracle=float(np.clip(-2.4*(boxes[newest[-1]]-250)/276.,-.7,.7))
            ybase=float(np.clip(-2.4*(u0-250)/276.,-.7,.7))
            err.append(abs(y-oracle));errbase.append(abs(ybase-oracle))
            age.append(elapsed(receive,ep+round(centers[idx]*1e9)))
            streamdelta.append(float(mpsnr(m0[idx])-mpsnr(m1[idx])))
        writes.append((tick,idx,srcidx,write,receive,y))
    assert [r[0] for r in sink]==list(range(len(a['scheduled_ticks_ns'])))
    early=[];exact=0;worker=[];slack=[]
    for i in range(total):
        raw_info=a['raw'][str(i)];p=raw_pub[i]
        assert p[1]==ep+round(closes[i]*1e9) and p[1]<=p[2]<=p[3]==raw_info['published_ns']<=raw_info['received_ns']
        release.append(elapsed(raw_info['received_ns'],p[1]))
        service.append(elapsed(raw_info['foreground_end_ns'],raw_info['foreground_start_ns']))
        guide=a['guide'].get(str(i))
        if guide:
            n=guide['n'];assert n>=2 and tt[n-1]==guide['last_s'] and observed[n-1]<=p[1]
            early.append((closes[i]-guide['last_s'])*1000)
        w=a['worker'][str(i)]
        if 'worker_done_ns' in w:worker.append(elapsed(w['worker_done_ns'],w['worker_start_ns']))
        if i in frames:slack.append(elapsed(frames[i]['actor_poll_ns'],raw_info['received_ns']))
        if i in sel:
            assert w['worker_done_ns']<=w['received_ns']<=frames[i]['actor_poll_ns']
            cond=np.zeros((2,216,384),'u1')
            if mode=='Gyro':
                n=guide['n'];field,nvalid=causal_fields(tt[:n],rates[:n],[centers[i]])
                assert n==nvalid[0];cond=field[0]
            key='candidate' if mode=='Gyro' else 'rgb'
            pred=net.predict(raw[i],cond,(key,))[key]
            np.testing.assert_array_equal(pred,actual[i]);exact+=1
    ages=np.full(total,np.inf)
    for i,lat in clock:ages[i]=lat
    final=optical([fresh[-1]],m0,m1) if fresh else None
    return dict(route=route,mode=mode,block=a['block'],assigned=total,applied=len(fresh),ontime=len(timely),selected=len(sel),sel_reproduced_exact=exact,
                p95_ms=rank(ages),p50_fresh_ms=q(ages[np.isfinite(ages)],.5),raw_jitter_p95_ms=q(release),foreground_p95_ms=q(service),
                write_jitter_p95_ms=q(written),sink_ipc_p95_ms=q(delays),worker_p50_ms=q(worker,.5),worker_p95_ms=q(worker),
                gyro_age_at_close_p95_ms=q(early),raw_to_act_arbitration_p50_ms=q(slack,.5),n_ticks=len(sink),holds_after_start=held,
                held_and_fresh_age_p95_ms=q(age),applied_optics=optical(fresh,m0,m1),timely_optics=optical(timely,m0,m1),
                selected_optics=optical(sel.tolist(),m0,m1),last_actually_used_frame=final,last_id=fresh[-1] if fresh else None,
                host_command_mae_to_latest_closed_yaw_rad_s=mean(err),same_applied_frames_photon_mae_to_latest_closed_rad_s=mean(errbase),
                repeated_last_image_mean_psnr_delta=mean(streamdelta),fresh_ages_ms=[v if np.isfinite(v) else None for v in ages],
                processor_cpu_s=a['processor_cpu_s'],source_sha256=pub['source_sha256'])
if __name__=='__main__':
    net=Scorer(threads=2)
    for f in sorted((HERE/'runs').glob('*/*/*/actor.json')):
        dest=f.parent/'metrics.json'
        if dest.exists():continue
        dump(dest,score(f.parent,net))
