"""Нативный причинный срок в общем часовом домене и на одинаковой угловой шкале."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scipy.stats import beta

ROOT=Path(__file__).resolve().parent;RUNS=ROOT.parent;ANT=RUNS/'north-star-moving-target-anticipation-dev-v1'
sys.path[:0]=[str(ANT),str(RUNS/'north-star-moving-target-deadline-dev-v1')]
from policy import History,marker,probability
from world import make_view,geometry,render
from visual_servo import ServoVision
sys.path.insert(0,str(RUNS/'north-star-wall-clock-v1'))
from tile_noise import TileNoise
D=json.loads((ROOT/'design.json').read_text());ARMS=('base','lag1','lag2','omit')
read=lambda p:json.loads(p.read_text())
def fp(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def nps(p):
    with np.load(p) as z:return {k:z[k] for k in z}
def wr(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def audit_nominal(s):
    p=ROOT/'cases'/(s['clip_id']+'-base');q=ANT/'cases'/(s['clip_id']+'-S')
    counts={}
    for name in ('actors.npz','physics/trajectory.npz','images.npz','physical-target.npz','optical-state.npz'):
        with np.load(p/name) as a,np.load(q/name) as b:
            assert a.files==b.files
            for k in a.files:np.testing.assert_array_equal(a[k],b[k])
            counts[name]=len(a.files)
    a,b=read(p/'branch.json'),read(q/'branch.json')
    for log in (a,b):
        for r in log['applied']:
            del r['issued_host'],r['applied_host']
    assert a==b and read(p/'policy-logs.json')==read(q/'policy-logs.json')
    assert read(p/'target-witness.json')==read(q/'target-witness.json')
    return counts


def load(s,arm):
    rid=s['clip_id'];f=s['probe'];path=ROOT/'cases'/(rid+'-'+arm);assert (path/'end.txt').exists()
    z=read(path/'branch.json');pl=read(path/'policy-logs.json')
    a=nps(path/'actors.npz');ph=nps(path/'physics/trajectory.npz');obj=nps(path/'physical-target.npz')
    t=ph['time_s'];at=a['time_s'];mt=z['applied'];frames=z['frames']
    np.testing.assert_array_equal(t,obj['time_s']);np.testing.assert_array_equal(ph['joint_target_issued_rad'][0,1:],a['joint_target'])
    np.testing.assert_array_equal(ph['body_command_m_s_rad_s'][0,1:],a['body_request']);np.testing.assert_allclose(at,np.arange(120)/50,rtol=0,atol=1e-8)
    im=nps(path/'images.npz');assert len(mt)==120 and len(pl)==121 and len(frames)==72
    clk=math.ceil((((f+.5)/30)+.010)*50-1e-8);kprobe=None;sup=None;latest=-1;sel={};h=History(commands=False)
    weights=nps(ANT/'weights-S.npz');last=-1000;triggers=[]
    for j,tt in enumerate(t):
        imu=ph['imu'][0,j];joint=ph['joints'][0,j]
        h.telemetry(tt,imu[:3],imu[3:],joint[:12],joint[12:],ph['contacts_n'][0,j])
        if j%4 or j//4>=120:continue
        k=j//4;r=mt[k];current=pl[k];assert r['tick']==k==current['tick'] and fp(a['raw_actor'][k])==r['actor_sha']
        assert r['issued_host']<=r['applied_host'] and abs(r['actual_sim_s']-at[k])<1e-8
        available=[]
        for i in range(72):
            if i==f and arm=='omit':continue
            slot=math.ceil(((i+.5)/30+.010)*50-1e-8)
            if i==f:slot+=dict(lag1=1,lag2=2).get(arm,0)
            if slot==k:available.append(i)
        observed=max((i for i in available if i>latest),default=None)
        assert available==r['released'] and observed==r['selected']==current['frame'] and [i for i in available if i!=observed]==r['older']
        if f in r['older']:sup=k
        risk=None;trig=False
        if observed is not None:
            latest=observed;sel[observed]=k
            if observed==f:kprobe=k
            assert frames[observed]['complete_s']<=at[k]+1e-8
            obs=marker(im['enhanced'][observed])
            assert (None if obs is None else obs[0])==r['u']
            assert current['marker']==(list(obs) if obs is not None else None)
            vv=h.features(k/50,obs)
            if vv is not None:
                np.testing.assert_allclose(current['features'],vv[0],rtol=1e-5,atol=2e-5)
                risk=probability(weights,vv[0]);assert abs(risk-current['risk'])<1e-5
                trig=risk>=.5 and k>=last+30
                if trig:last=k;triggers.append(observed)
            if obs is not None:
                normal=np.clip(-2.4*((obs[0]-191.5)/220.8-D['angular_reference_tangent']),-.7,.7)
                assert abs(normal-r['observed_yaw'])<1e-8
        assert trig==current['trigger'] and (risk is None)==(current['risk'] is None)
        active=k<last+15;assert active==r['anticipatory']==current['active']
        val=.25*r['observed_yaw']-.525 if active else r['observed_yaw']
        assert abs(val-r['actual_yaw'])<1e-7
    view=make_view(D,s['scene_seed']);view.lens[:2]=220.8
    pos=ph['camera_position_m'][0];xyz=obj['measured_xyz'];rot=Slerp(t,Rotation.from_quat(ph['camera_orientation_wxyz'][0][:,[1,2,3,0]]))
    interp=lambda ts,v:np.stack([np.interp(ts,t,col) for col in v.T],axis=1)
    truth=[]
    noise=TileNoise(s['scene_seed'],1000,'serial',pin=False)
    try:
        for i,fr in enumerate(frames):
            assert fp(im['raw'][i])==fr['raw_sha'] and fp(im['enhanced'][i])==fr['enh_sha']
            if i<f or i>f+9:continue
            c=(i+.5)/30;ms=fr['exposure_ms']
            if i in (f,f+9):
                ts=c+((np.arange(24)+.5)/24-.5)*(ms/1000)
                x=interp(ts,xyz);assert fp(x)==fr['target_samples_sha'];total=np.zeros((216,384,3),'f8')
                for pp,rr,m in zip(interp(ts,pos),rot(ts).as_matrix(),x,strict=True):
                    geometry(D,view,m);view.paint(pp,rr);total+=view.linear
                noise.prepare(i,ms);raw=noise.acquire(total/24,i,ms)
                assert fp(raw)==fr['raw_sha'] and fp(render.to_uint8(total/24))==fr['linear_sha']
            geometry(D,view,interp([c],xyz)[0]);view.paint(interp([c],pos)[0],rot([c]).as_matrix()[0])
            px=np.where(view.ids==3)[1];truth.append(dict(area=len(px),x=float(px.mean()) if len(px) else None))
    finally:noise.close()
    u=ServoVision.find_box(im['enhanced'][f]);w=truth[0]
    correct=u is not None and w['area']>=25 and abs(w['x']-u)<=16
    return dict(a=a,ph=ph,obj=obj,frames=frames,truth=truth,ingress=sel,used=kprobe,sup=sup,clock=clk,correct=correct,detected_x=u,triggers=triggers)


def condition(ref,z,s,arm,rows):
    p=s['probe'];c=(p+.5)/30;k0=ref['clock']
    prefix=ref['ph']['time_s']<=k0/50+1e-8
    for k in ('camera_position_m','camera_orientation_wxyz','imu','joints','contacts_n'):np.testing.assert_array_equal(ref['ph'][k][0,prefix],z['ph'][k][0,prefix])
    for k in ('raw_actor','joint_target','body_request'):np.testing.assert_array_equal(z['a'][k][:k0],ref['a'][k][:k0])
    for k in ref['obj']:np.testing.assert_array_equal(ref['obj'][k],z['obj'][k])
    for i in range(p+1):
        for k in ('raw_sha','enh_sha','target_samples_sha','linear_sha'):assert ref['frames'][i][k]==z['frames'][i][k]
    errs=[];angles=[];first=None
    for j,(a,b) in enumerate(zip(ref['truth'],z['truth'],strict=True)):
        ok=min(a['area'],b['area'])>=25
        delta=abs(a['x']-b['x']) if ok else None
        deg=float(abs(np.degrees(np.arctan((a['x']-191.5)/220.8)-np.arctan((b['x']-191.5)/220.8)))) if ok else None
        if ok:
            errs.append(delta);angles.append(deg)
            if delta*1.25>4 and first is None:first=p+j
        rows.append(dict(route=s['clip_id'],probe=p,arm=arm,frame=p+j,ref_area=a['area'],test_area=b['area'],ref_x=a['x'],test_x=b['x'],delta_wide_px=delta,delta_original_px=delta*1.25 if ok else None,delta_deg=deg))
    peak=max(errs,default=None);use=z['used'];admit='withheld' if arm=='omit' else 'superseded' if z['sup'] is not None else 'correct' if use is not None and z['correct'] else 'unknown'
    start=np.searchsorted(z['a']['time_s'],c-1e-9);end=np.searchsorted(z['a']['time_s'],c+.3+1e-9)
    a=z['a']['raw_actor'][start:end];b=ref['a']['raw_actor'][start:end];changed=np.flatnonzero(np.any(a!=b,axis=1))+start
    ids=[(t,i) for i,t in z['ingress'].items() if i>p]
    first_next=min(ids,default=(None,None))
    return dict(requested_slot=None if arm=='omit' else k0+dict(base=0,lag1=1,lag2=2)[arm],actual_tick=use,
         motor_age_ms=None if use is None else 1000*(use/50-c),admit=admit,superseded_tick=z['sup'],first_newer=first_next,source_correct=z['correct'],
         support=len(errs),peak_wide_px=peak,peak_original_px=None if peak is None else 1.25*peak,peak_deg=max(angles,default=None),
         first_supported_breach=first,decision=('pass' if peak<=3.2 else 'fail') if len(errs)==10 else 'unknown',
         actual_12d_changed_ticks=changed.tolist(),peak_actor_delta=float(abs(a-b).max()),triggers=z['triggers'])


def envelope(n_y,n_f,n_u):
    n=n_y+n_f+n_u
    return dict(confirmed=n_y,failed=n_f,unknown=n_u,n=n,finite_bounds=[n_y/n,1-n_f/n],
                iid_95=[0 if not n_y else beta.ppf(.025,n_y,n-n_y+1),1 if not n_f else beta.ppf(.975,n-n_f+1,n_f)])


def main():
    res={};centers=[];labels=[];checks={}
    for s in D['clips']:
        rid=s['clip_id'];checks[rid]=audit_nominal(s)
        ref=load(s,'base');conds={}
        for arm in ARMS:
            z=ref if arm=='base' else load(s,arm)
            conds[arm]=condition(ref,z,s,arm,centers)
        base=conds['base'];omit=conds['omit'];last=first=None;kind='unknown'
        if all(v['support']==10 for v in conds.values()) and base['admit']=='correct' and base['decision']=='pass' and omit['decision']=='fail':
            for v in [conds[a] for a in ('base','lag1','lag2')]:
                if v['decision']=='pass' and v['admit']=='correct':last=v['actual_tick']
                elif v['decision']=='fail' and last is not None and v['requested_slot']==last+1:
                    kind='direct' if v['admit']=='correct' else 'operational_supersession'
                    first=v['requested_slot'];break
                else:break
        for arm,v in conds.items():
            def label(op):
                if v['admit'] in ('withheld','superseded'):return 'unused'
                if v['admit']!='correct' or kind=='unknown' or (kind=='operational_supersession' and not op):return 'unknown'
                if v['actual_tick']<=last:return 'timely'
                if v['actual_tick']>=first:return 'late_applied'
                return 'unknown'
            labels.append(dict(route=rid,frame=s['probe'],arm=arm,kind=kind,strict=label(False),operational=label(True),**{k:v[k] for k in ('admit','support','decision','motor_age_ms','peak_original_px','requested_slot','actual_tick')}))
        res[rid]=dict(frame=s['probe'],kind=kind,last_safe=last,first_unsafe=first,conditions=conds)
    wr(ROOT/'centers.csv',centers);wr(ROOT/'assignments.csv',labels)
    bounds={}
    for arm in ARMS:
        for mode in ('strict','operational'):
            cnt=Counter(v[mode] for v in labels if v['arm']==arm)
            no=cnt['unused']+cnt['late_applied']
            bounds[arm+'/'+mode]=dict(categories=cnt,**envelope(cnt['timely'],no,cnt['unknown']))
    (ROOT/'results.json').write_text(json.dumps(dict(probes=res,bounds=bounds,native_nominal_verified=checks),indent=2,default=np.generic.item,allow_nan=False)+'\n')

if __name__=='__main__':main()
