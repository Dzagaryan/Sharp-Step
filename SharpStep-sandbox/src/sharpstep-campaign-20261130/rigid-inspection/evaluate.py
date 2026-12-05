from setup import *
from scipy.stats import t as student
from scipy.spatial.transform import Rotation
from collections import defaultdict
import hashlib,csv,sys
def csvout(path,rows):
    with open(path,'w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def score(folder,case,arm):
    path=folder/'runs'/case['clip_id']/arm;z=np.load(path/'vision/observations.npz');log=read(path/'vision/audit.json')
    t=z['clocks'];p=z['position'];rot=Rotation.from_quat(z['orientation'][:,[1,2,3,0]]).as_matrix();body=p-np.einsum('tij,j->ti',rot,[.15,0,.15]);obj=z['world_target']
    none=np.s_[0:0];by={round(x['t']*50):x for x in log['writes']};assert len(by)==len(log['writes'])
    if log['status']=='complete':
        ph=np.load(path/'physics/trajectory.npz');np.testing.assert_equal(t,ph['time_s']);np.testing.assert_equal(p,ph['camera_position_m'][0])
        route=read(path/'physics/metadata.json');assert route['provenance']['policy_sha256']=='f15732c603c581c623edd7c0227b4f41b1d1916a15a748f96d8d4de071fb9570'
        jj=ph['joint_target_issued_s'];jj12=ph['joint_target_issued_rad'][0]
        for k,r in by.items():
            pos=np.argmin(abs(jj-r['t']));assert abs(jj[pos]-r['t'])<1e-8 and hashlib.sha256(jj12[pos].astype('<f4').tobytes()).hexdigest()==r['hash']
            assert r.get('latest_gyro') is None or r['latest_gyro']<=r['t']+1e-10
            assert r['ready'] is None or r['ready']<=r['t']+1e-10
        assert np.allclose(jj,ph['joint_target_applied_s'])
    sig={v['kind']:v for v in log['wire']};assert sorted(sig)==['issued','motor','observer'];assert len({v['hex'] for v in sig.values()})==1
    assert json.loads(bytes.fromhex(sig['motor']['hex']))==case['packet']
    onset=case['packet']['start'];s0=round((onset-.12)*50);s1=round((onset+.74)*50);ticks=[];ax=z['origin_rot'][:,0];side=np.array([-ax[1],ax[0],0.]);side/=np.linalg.norm(side)
    used=[];target=case['packet']['vy'];progress=[]
    for k in range(s0,s1+1):
        tt=k/50;ix=int(round(tt*200));vis=False;e=96.;dx=dy=None;travel=None
        if ix<len(t):
            assert abs(t[ix]-tt)<1e-9
            rr=rot[ix].T@(obj-p[ix]);dx=float(-138*rr[1]/rr[0]);dy=float(-138*rr[2]/rr[0])
            vis=bool(rr[0]>0 and abs(dx)<=95.5 and abs(dy)<=53.5);e=abs(dx) if vis else 96.
            travel=float(np.sign(target)*(body[ix]-body[min(round(onset*200),len(body)-1)])@side);progress.append(travel)
        r=by.get(k)
        if r:
            assert abs(r['vy']-goalrate(case['packet'],tt))<1e-6
            used.append(r)
        ticks.append(dict(k=k,t=tt,err=e,dx=dx,dy=dy,visible=vis,in_band=vis and e<=8,receipt=bool(r),detected=bool(r and r['frame']>=0),travel=travel))
    er=np.array([v['err'] for v in ticks]);vis=np.array([v['visible'] for v in ticks])
    stat=dict(error=float(er.mean()),p95=float(np.quantile(er,.95)),end200=float(er[-10:].mean()),visible=float(vis.mean()),
        band=float(np.mean([v['in_band'] for v in ticks])),progress=progress[-1] if len(progress)==len(ticks) else 0.,received=len(used),n=len(ticks),
        fraction_detection=np.mean([v['detected'] for v in ticks]),sat=float(np.mean([abs(v['u'])>.6999 for v in used])) if used else 0.,
        policy95=float(np.percentile([v['policy_ms'] for v in used],95)) if used else 0.,ipc95=float(np.percentile([v['ipc_ms'] for v in used],95)) if used else 0.,
        notice_ms=(onset-sig['observer']['t'])*1000,complete=int(log['status']=='complete'))
    return stat,ticks
def pairs(a,b,bank):
    v={}
    for lab in ['error','p95','end200','visible','band','progress']:
        xx=np.array([b[lab]-a[lab] if lab in ('error','p95','end200') else a[lab]-b[lab] for a,b in zip(bank[a],bank[b])])
        half=student.ppf(.975,len(xx)-1)*xx.std(ddof=1)/np.sqrt(len(xx))
        v[lab]=dict(mean=xx.mean(),lo=xx.mean()-half,hi=xx.mean()+half,positive=int((xx>1e-9).sum()),n=len(xx))
    return v
def run(split):
    folder=D/split;spec=read(folder/'design.json');rows=[];tickrows=[]
    for c in spec['clips']:
        for m in spec['arms']:
            st,ticks=score(folder,c,m);rows.append(dict(family=c['family'],clip=c['clip_id'],surface=c['surface'],branch=c['branch'],arm=m,**st))
            tickrows.extend(dict(clip=c['clip_id'],arm=m,**t) for t in ticks)
    csvout(folder/'routes.csv',rows);csvout(folder/'ticks.csv',tickrows)
    fam=defaultdict(list);bank=defaultdict(list)
    for r in rows:fam[r['arm'],r['family']].append(r)
    keys=list(st)
    for (m,f),vs in sorted(fam.items()):bank[m].append({k:np.mean([v[k] for v in vs]) for k in keys})
    means={m:{k:np.mean([r[k] for r in vv]) for k in keys} for m,vv in bank.items()}
    csvout(folder/'table.csv',[dict(arm=m,**v) for m,v in means.items()])
    if split=='dev':
        best=min(['visual72','visual144','gyro72','gyro144','feed'],key=lambda x:means[x]['error'])
        gc=means[best]['error']-means['plan']['error'];gm=means['mpc']['error']-means['plan']['error']
        vis=means['plan']['visible']-means[best]['visible'];ratio=means['plan']['progress']/max(means[best]['progress'],1e-8)
        min_travel=min(r['progress'] for r in rows if r['arm']=='plan')
        passed=gc>=.50 and gm>=.20 and vis>=-.02 and ratio>=.90 and min_travel>0
        strongest_raw=min(['visual72','visual144'],key=lambda x:means[x]['error'])
        strongest_gyro=min(['gyro72','gyro144'],key=lambda x:means[x]['error'])
        arms=list(dict.fromkeys([strongest_raw,strongest_gyro,best,'feedplan','mpc','plan','wrong']))
        write(D/'gate.json',dict(**{'pass':bool(passed)},best=best,arms=arms,gain_simple=gc,gain_announcement=gm,visibility_delta=vis,movement_ratio=ratio,min_signed_plan_travel_m=min_travel))
    fx={m:pairs('plan',m,bank) for m in spec['arms']};write(folder/'effects.json',fx)
if __name__=='__main__':
    from policy import goalrate
    run(sys.argv[1])
