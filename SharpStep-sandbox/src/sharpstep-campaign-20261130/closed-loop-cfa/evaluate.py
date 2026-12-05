"""Independent geometric evaluation of native trajectories and identity of applied 12D packets."""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from design import D,dump

def load(p):return json.loads(Path(p).read_text())
def csvout(p,rows):
    with p.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def route(path,case,arm):
    v=path/'vision'
    audit=load(v/'audit.json');logs=audit['writes'];images=audit['images']
    st=audit['status'];ph=path/'physics/trajectory.npz'
    with np.load(v/'observations.npz') as a, np.load(v/'targets.npz') as lab:
        t=a['clocks'];p=a['position'];q=a['orientation'];world=lab['world'];p0=a['origin'];R0=a['origin_rot'];targets=lab['center']
    rot=Rotation.from_quat(q[:,[1,2,3,0]])
    r=rot.as_matrix()
    d=case['depth'];side=case['target_amplitude']*(np.sin(2*np.pi*case['frequency']*t+case['phase'])-np.sin(case['phase']))-d*np.tan(case['bearing'])
    goal=p0+d*R0[:,0]+side[:,None]*R0[:,1]
    np.testing.assert_allclose(goal,world,rtol=0,atol=2e-6)
    body=p-np.einsum('tij,j->ti',r,[.15,0,.15])
    direction=R0[:,1].copy();direction[2]=0.;direction/=np.linalg.norm(direction)
    vcam=rot.inv().apply(world-p);xy=-138*vcam[:,1:]/vcam[:,:1]
    s=case['packet']['start'];s0=round((s-.1)*50);s1=round((s+.7)*50)
    ticks=np.arange(s0,s1+1);ix=ticks*4;present=ix<len(t)
    err=np.full(len(ix),96.);fov=np.zeros(len(ix),bool)
    sel=ix[present];fov[present]=(vcam[sel,0]>0)&(np.abs(xy[sel,0])<=95.5)&(np.abs(xy[sel,1])<=53.5)
    err[fov]=np.abs(xy[ix[fov],0])
    travel=float(np.sign(case['packet']['vy'])*(body[ix[-1]]-body[round(s*200)])@direction) if present.all() else 0.
    bytick={round(e['t']*50):e for e in logs}
    assert len(bytick)==len(logs)
    if st=='complete':
        with np.load(ph) as phy:
            np.testing.assert_array_equal(t,phy['time_s']);np.testing.assert_array_equal(p,phy['camera_position_m'][0]);np.testing.assert_array_equal(q,phy['camera_orientation_wxyz'][0])
            at=phy['joint_target_issued_s'];np.testing.assert_array_equal(at,phy['joint_target_applied_s'])
            joints=phy['joint_target_issued_rad'][0];command=phy['body_command_m_s_rad_s'][0]
            for k,e in bytick.items():
                j=np.argmin(abs(at-e['t']));assert abs(at[j]-e['t'])<1e-8
                assert hashlib.sha256(joints[j].astype('<f4').tobytes()).hexdigest()==e['hash']
                assert abs(float(command[j,2])-e['u'])<1e-5
                assert abs(float(command[j,1])-e['vy'])<1e-5
        assert load(path/'physics/metadata.json')['provenance']['policy_sha256']=='f15732c603c581c623edd7c0227b4f41b1d1916a15a748f96d8d4de071fb9570'
    wire={e['kind']:e for e in audit['wire']};assert all(k in wire for k in ('issued','motor','observer'))
    assert len({e['hex'] for e in wire.values()})==1 and json.loads(bytes.fromhex(wire['motor']['hex']))==case['packet']
    rec=[bytick[k] for k in ticks if k in bytick]
    for e in logs:
        assert e.get('latest_gyro') is None or e['latest_gyro']<=e['t']+1e-10
        assert e['ready'] is None or e['ready']<=e['t']+1e-10
        if e['frame']>=0:assert abs(images[e['frame']]['ready']-e['ready'])<1e-8
    centers=np.asarray([h['center'] for h in images]);cr=Slerp(t,rot)(centers)
    positions=np.column_stack([np.interp(centers,t,p[:,i]) for i in range(3)])
    offs=case['target_amplitude']*(np.sin(2*np.pi*case['frequency']*centers+case['phase'])-np.sin(case['phase']))-d*np.tan(case['bearing'])
    rr=cr.inv().apply(p0+d*R0[:,0]+offs[:,None]*R0[:,1]-positions)
    computed=np.array([95.5,53.5])-138*rr[:,1:]/rr[:,:1]
    np.testing.assert_allclose(computed,targets,rtol=0,atol=5e-4)
    loc=[min(96.,abs(h['xy'][0]-h['truth'][0])) if h['ok'] else 96. for h in images]
    cond=[abs(h['measured'][0]-h['truth'][0]) for h in images if h['raw_detection']]
    ages=[(e['t']-e['center'])*1000 for e in rec if e['frame']>=0]
    ids=[e['frame'] for e in logs];frame_age=[(next(e['t'] for e in logs if e['frame']==f)-h['center'])*1000 if f in ids else np.inf for f,h in enumerate(images)]
    return dict(case=case['clip_id'],surface=case['surface'],arm=arm,n=len(ticks),complete=int(st=='complete'),captures=len(images),writes=len(logs),scored_writes=len(rec),
        err=float(err.mean()),p95=float(np.quantile(err,.95)),band=float((err<=8).mean()),visible=float(fov.mean()),travel=travel,detect=float(np.mean([h['raw_detection'] for h in images])),
        local_with_penalty=float(np.mean(loc)),local_conditioned=float(np.mean(cond)) if cond else None,
        active=float(np.mean([e['frame']>=0 for e in rec])),age_used_ms=float(np.mean(ages)) if ages else None,
        fresh=float(np.mean(np.array(frame_age)<=1e3/30+1e-7)),cost95_ms=float(np.quantile([h['cost_ms'] for h in images],.95)),
        controller95_ms=float(np.quantile([e['policy_ms'] for e in logs],.95)),ipc95_ms=float(np.quantile([e['ipc_ms'] for e in logs],.95)),
        target_lateral_range_m=float(np.ptp(side)),early_packet_ms=1000*(s-wire['observer']['t'])),(err,fov)

def run(stage,matched=False):
    folder=D/stage;s=load(folder/'design.json');arms=list(s['arms'])
    if matched:arms+=['tiny-matched']
    rows=[];ticks=[]
    for c in s['clips']:
        for m in arms:
            stat,(err,vis)=route(folder/'runs'/c['clip_id']/m,c,m)
            rows.append(stat)
            for i,(e,v) in enumerate(zip(err,vis)):ticks.append(dict(case=c['clip_id'],arm=m,k=i,error=float(e),visible=int(v)))
    cols=['err','p95','band','visible','travel','detect','local_with_penalty','local_conditioned','active','age_used_ms','fresh','cost95_ms','controller95_ms','ipc95_ms']
    group={k:{col:float(np.mean([r[col] for r in rows if r['arm']==k and r[col] is not None])) for col in cols} for k in arms}
    by={(r['case'],r['arm']):r for r in rows}
    draws=np.random.default_rng(864912).integers(len(s['clips']),size=(12000,len(s['clips'])))
    def diff(a,b):
        x=np.array([by[c['clip_id'],b]['err']-by[c['clip_id'],a]['err'] for c in s['clips']])
        lo,hi=np.quantile(x[draws].mean(1),[.025,.975])
        tr=group[a]['travel']/max(group[b]['travel'],1e-5);dv=group[a]['visible']-group[b]['visible']
        passed=bool(x.mean()>=.2 and (x>0).sum()>=np.ceil(len(x)*2/3) and tr>=.90 and dv>=-.02)
        return dict(reduction=float(x.mean()),ci95=[float(lo),float(hi)],wins=int((x>0).sum()),progress_ratio=float(tr),visibility_delta=float(dv),values=x.tolist(),gate=passed)
    if stage=='dev':
        best=min(['mhc','wiener'],key=lambda m:group[m]['err'])
        a=diff('tiny',best);b=diff('tiny-plan',best);c=diff('tiny-plan','mhc-plan');d=diff('tiny-plan','tiny');oracle=diff('oracle','mhc')
        passed=bool(a['gate'] or (b['gate'] and c['gate'] and d['reduction']>=.1))
        testarms=list(dict.fromkeys([best,'mhc','tiny','mhc-plan','tiny-plan','oracle']))
        dump(D/'gate.json',{'pass':passed,'conventional':best,'tiny_vs_best':a,'tiny_plan_vs_best':b,'tiny_plan_vs_mhc_plan':c,'tiny_plan_vs_tiny':d,'oracle_vs_mhc':oracle,'test_arms':testarms})
    fx={a:{b:diff(a,b) for b in arms if a!=b} for a in arms}
    csvout(folder/'scores.csv',rows);csvout(folder/'ticks.csv',ticks);dump(folder/'table.json',group);dump(folder/'effects.json',fx)
if __name__=='__main__':run(sys.argv[1],len(sys.argv)>2)
