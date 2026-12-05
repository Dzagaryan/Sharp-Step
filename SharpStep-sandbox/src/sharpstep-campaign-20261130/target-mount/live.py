from experiment import *
from fast_solver import optimize_fast,LAG
from wire import Link
import hashlib
def data_at(scene,center,cut):
    c=scene.c;data=c.data;ts=data['time_s'];ix=np.searchsorted(ts,cut+1e-12,side='right')
    ds={k:a[:ix] for k,a in data.items() if k in ('time_s','imu','joints','contacts_n')}
    ft=motion.features(ds,np.array([center]),np.array([cut]),'fast')
    base,response,gain=scene.head
    return ds['time_s'],ds['imu'][:,:3],motion.sensor(ft,base,gain)[0],ft,response

def live(scene,link,mode,which,dep_ratio=1.,timed=True,paired_schedule=None):
    s=scene;q=np.zeros((len(s.t),2));v=np.zeros_like(q);u=np.zeros_like(q)
    tsys=[];misses=[];elig=[];last=np.zeros((8,2));previous=0
    blank=np.zeros(8,np.bool_);empty=np.zeros((8,2))
    for i,prepared in enumerate(s.ready):
        cut,center,depth=prepared[:3];hist=prepared[5]
        start=time.perf_counter_ns()
        j=round((cut-s.t[0])/.001);old=np.zeros((LAG,2))
        if j:old[:]=u[j-LAG:j]
        phase=(center-cut)*1000
        if mode=='fixed':
            cmds=empty
        elif mode=='oracle':
            cmds=optimize_fast(s.truth[j:j+41],q[j],v[j],old,phase,blank,empty)
        else:
            ts,gyro,path,ft,response=data_at(s,center,cut)
            src=(cut,center,depth*dep_ratio,ts,gyro,hist,path,mode)
            req=s.packets[which] if which!='none' else None
            delivery=req is not None and req['sim_s']<=cut+1e-12
            mask=cut+np.arange(8)*.005+LAG*.001<s.apply-1e-12 if delivery else np.ones(8,np.bool_)
            delta=None
            if delivery and not mask.all():
                xp=motion.plan_features(np.array([center]),np.array([cut]),ft[2],req)
                delta=motion.evaluate_head(xp,response)[0]
            if delta is not None and np.any(delta):
                target=command_target(*src,apply=s.apply,correction=delta)
                prefix=empty
                if mask.any():
                    target0=command_target(*src)
                    prefix=optimize_fast(target0,q[j],v[j],old,phase,blank,empty)
                cmds=optimize_fast(target,q[j],v[j],old,phase,mask,prefix)
            else:
                target=command_target(*src);cmds=optimize_fast(target,q[j],v[j],old,phase,blank,empty)
        # Exact transmitted quantization and true receiver clock.
        cmds=cmds.astype(np.float32).astype(float)
        ms=link.send(start,i,{'fixed':0,'oracle':1,'gyro':2,'mean':3}[mode],cut,cmds)
        exceeded=(ms>5.) if timed else False
        if paired_schedule is not None:exceeded=paired_schedule[i]
        if mode=='fixed':exceeded=False
        tsys.append(ms);misses.append(bool(exceeded));elig.append(cut)
        if not exceeded:last=cmds;previous=j
        stop=round((s.cuts[i+1]-s.t[0])/.001) if i+1<len(s.cuts) else len(s.t)-1
        for k in range(j,stop):
            u[k]=last[min((k-previous)//5,7)]
            q[k+1],v[k+1]=advance(q[k],v[k],u[k-LAG] if k>=LAG else np.zeros(2))
    return q,v,tsys,misses

def gather(lane,n,split):
    use=DEV if split=='dev' else HOLD
    if split=='test':assert read(HERE/'live-gate.json')['pass']
    heads=motion.load_heads()['fast','pre'];link=Link()
    blank=np.zeros((8,2));optimize_fast(np.zeros((41,2)),np.zeros(2),np.zeros(2),np.zeros((15,2)),20.,np.zeros(8,np.bool_),blank)
    link.send(time.perf_counter_ns(),0,1,0.,blank)
    try:
        for k,(sp,peers) in enumerate(cases(use)):
            if k%n!=lane:continue
            dst=HERE/('live-'+split)/f"{sp['clip_id']}.json"
            if dst.exists():continue
            c=Case(use,sp,peers);sib=[motion.packet(use/'physical'/p['clip_id']) for p in peers if p!=sp]
            c.apackets={'correct':c.pkt,'late':dict(c.pkt,sim_s=10.),**{'wrong'+str(i+1):dict(c.pkt,packet=p['packet']) for i,p in enumerate(sib)}}
            rows=[];ang={}
            for depth in (1.,.35,3.):
                s=Scene(c,depth);s.head=heads
                schedules={}
                primary=['mean','correct','gyro','oracle','fixed']
                if k%2:primary[0:2]=['correct','mean']
                for label in primary+['late','wrong1','wrong2','common_base','common_plan','under','over','idealclock_base','idealclock_plan','oracle_clock']:
                    if depth!=1. and label not in ('mean','correct','fixed','oracle'):continue
                    mode=label if label in ('gyro','oracle','fixed') else 'mean'
                    if label=='oracle_clock':mode='oracle'
                    which=label if label in ('correct','wrong1','wrong2','late') else 'correct' if label in ('common_plan','under','over','idealclock_plan') else 'none'
                    paired=schedules['mean'] if label=='late' else None
                    if label.startswith('common_'):paired=np.logical_or(schedules['mean'],schedules['correct'])
                    timed=not label.startswith('idealclock') and label!='oracle_clock'
                    ratio=.75 if label=='under' else 1.25 if label=='over' else 1.
                    q,v,ts,miss=live(s,link,mode,which,ratio,timed,paired)
                    schedules[label]=miss
                    rows.append(dict(depth=depth,label=label,ms=ts,miss=miss,frames=s.evaluate(q,v),
                        max_speed=float(np.degrees(abs(v).max())),max_acc=float(np.degrees(abs(np.diff(v,axis=0)).max())/.001),
                        max_angle=float(np.degrees(abs(q).max()))))
                    if depth==1.:ang[label]=q
                if depth==1.:
                    assert np.array_equal(ang['late'],ang['mean'])
                    assert np.abs(ang['common_base'][s.t<=s.apply+1e-10]-ang['common_plan'][s.t<=s.apply+1e-10]).max()<1e-10
                    ap=HERE/('angles-'+split);ap.mkdir(exist_ok=True)
                    np.savez_compressed(ap/(sp['clip_id']+'.npz'),t=s.t,p0=s.p0,r0=s.r0,centers=s.centers,**ang)
            write(dst,dict(family=sp['family'],branch=sp['branch'],seed=sp['seed'],clip=sp['clip_id'],rows=rows))
            print(sp['clip_id'],flush=True)
    finally:link.close()
if __name__=='__main__':gather(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
