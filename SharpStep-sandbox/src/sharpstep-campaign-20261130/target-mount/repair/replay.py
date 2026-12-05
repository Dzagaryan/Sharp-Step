from pathlib import Path
import sys,os,time,multiprocessing as mp
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from live import *
from compiled import *
from render import Stage,measure
def burn(cpu,flag,ready):
    os.sched_setaffinity(0,{cpu});ready.set();a=1.
    while not flag.is_set():
        for _ in range(16000):a=(.323+a)*.777
class Local:
    def __init__(self,lane):
        cp=24+lane*2;os.sched_setaffinity(0,{cp,cp+1});self.link=Link();os.sched_setaffinity(self.link.proc.pid,{cp+1})
        os.sched_setaffinity(0,{cp});self.cpu=cp
    def load(self,yes):
        if not yes:return None
        ctx=mp.get_context('fork');flag=ctx.Event();ready=ctx.Event();pr=ctx.Process(target=burn,args=(self.cpu,flag,ready));pr.start();ready.wait()
        return flag,pr
    def stopload(self,l):
        if l:l[0].set();l[1].join()
def snapshot(scene,i,which,ratio):
    cut,center,dep=scene.ready[i][:3];hist=scene.ready[i][5]
    req=scene.packets.get(which);body=scene.c.data;t=body['time_s'];ix=np.searchsorted(t,cut+1e-12,side='right')
    if req is None:payload=(1e9,1e9,1e9,0.)
    else:
        p=req['packet'];payload=(req['sim_s'],p['apply_sim_s'],p['end_sim_s'],p['yaw_rad_s'])
    return head_and_ray(t[:ix],body['imu'][:ix],body['joints'][:ix],body['contacts_n'][:ix],cut,center,dep*ratio,
             np.array([a for a,_ in hist]),np.stack([b for _,b in hist]),*scene.params,*payload)
def run_arm(scene,link,label,which,ratio=1.,schedule=None):
    s=scene;q=np.zeros((len(s.t),2));v=np.zeros_like(q);u=np.zeros_like(q)
    tsys=[];misses=[];last=np.zeros((8,2));previous=0;blank=np.zeros(8,np.bool_);empty=np.zeros((8,2))
    for i,prepared in enumerate(s.ready):
        cut,center=prepared[:2];start=time.perf_counter_ns()
        j=round((cut-s.t[0])/.001);old=np.zeros((LAG,2))
        if j:old[:]=u[j-LAG:j]
        phase=(center-cut)*1000
        if label=='oracle':cmds=optimize_fast(s.truth[j:j+41],q[j],v[j],old,phase,blank,empty)
        elif label=='fixed':cmds=empty
        else:
            base,dx,omega,ray,vis=snapshot(s,i,which,ratio)
            if label=='gyro':
                # Raw gyro/visual control bypasses the forecast along all 40 ms.
                target=horizon(base,dx,omega,ray,vis,cut,center+1.,s.apply)
                cmds=optimize_fast(target,q[j],v[j],old,phase,blank,empty)
            else:
                target=horizon(base,dx,omega,ray,vis,cut,center,s.apply)
                if np.any(dx):
                    mask=cut+np.arange(8)*.005+LAG*.001<s.apply-1e-12
                else:mask=blank
                prefix=empty
                if mask.any() and not mask.all():
                    target0=horizon(base,dx*0.,omega,ray,vis,cut,center,s.apply)
                    prefix=optimize_fast(target0,q[j],v[j],old,phase,blank,empty)
                if mask.all():
                    target=horizon(base,dx*0.,omega,ray,vis,cut,center,s.apply);mask=blank
                cmds=optimize_fast(target,q[j],v[j],old,phase,mask,prefix)
        cmds=cmds.astype(np.float32).astype(float);ms=link.send(start,i,3,cut,cmds)
        exceeded=ms>5. if schedule is None else schedule[i]
        if label=='fixed':exceeded=False
        tsys.append(ms);misses.append(int(exceeded))
        if not exceeded:last=cmds;previous=j
        stop=round((s.cuts[i+1]-s.t[0])/.001) if i+1<len(s.cuts) else len(s.t)-1
        for k in range(j,stop):
            u[k]=last[min((k-previous)//5,7)]
            q[k+1],v[k+1]=advance(q[k],v[k],u[k-LAG] if k>=LAG else np.zeros(2))
    return q,v,tsys,misses
def setup(src,sp,peers):
    c=Case(src,sp,peers);sib=[motion.packet(src/'physical'/p['clip_id']) for p in peers if p!=sp]
    c.apackets={'correct':c.pkt,'late':dict(c.pkt,sim_s=10.),**{'wrong'+str(i+1):dict(c.pkt,packet=p['packet']) for i,p in enumerate(sib)}}
    return c
def parity(lane,n):
    out=[]
    for k,(sp,peers) in enumerate(cases(DEV)):
        if k%n!=lane:continue
        c=setup(DEV,sp,peers);s=Scene(c,1);s.params=parameters(motion.load_heads()['fast','pre'])
        for i,z in enumerate(s.ready):
            cut,center,dep,ts,gyro,hist,path,diff=z
            for w in ['none','correct','wrong1','wrong2','late']:
                b,d,omega,ray,vel=snapshot(s,i,w,1.)
                delta=np.zeros_like(path) if w=='none' else diff[w]
                want=command_target(cut,center,dep,ts,gyro,hist,path,'mean',s.apply,delta)
                got=horizon(b,d,omega,ray,vel,cut,center,s.apply)
                inp=np.r_[path[0],path[-1]];dp=np.r_[delta[0],delta[-1]]
                out.append([abs(b-inp).max(),abs(d-dp).max(),abs(want-got).max()])
    mm=np.max(out,axis=0);assert np.max(mm)<1e-6,mm
    write(D/f'parity-{lane}.json',dict(n=len(out),max=mm.tolist()))
def collect(lane,n,split):
    src=HOLD if split=='opened' else D/'confirm'
    if split=='confirm':assert read(D/'gate.json')['pass']
    local=Local(lane);pars=parameters(motion.load_heads()['fast','pre']);order=0
    try:
        for k,(sp,peers) in enumerate(cases(src)):
            if k%n!=lane:continue
            dst=D/split/'out'/(sp['clip_id']+'.json')
            if dst.exists():continue
            c=setup(src,sp,peers);rows=[];ang={}
            for depth in (1.,.35,3.):
                s=Scene(c,depth);s.params=pars
                if order==0:
                    run_arm(s,local.link,'base','none');run_arm(s,local.link,'plan','correct');order=1
                for load in ('dedicated','contended'):
                    if load=='contended' and depth!=1.:continue
                    active=local.load(load=='contended')
                    try:
                        labels=['base','plan'] if k%2==0 else ['plan','base']
                        if depth==1.:labels+=['late','wrong1','wrong2','gyro','fixed','oracle','common_base','common_plan','under_base','under_plan','over_base','over_plan']
                        schedules={}
                        for label in labels:
                            w='correct' if label in ('plan','common_plan','under_plan','over_plan') else label if label in ('late','wrong1','wrong2') else 'none'
                            ratio=.75 if label.startswith('under') else 1.25 if label.startswith('over') else 1.
                            sched=schedules['base'] if label=='late' else (np.logical_or(schedules['base'],schedules['plan']) if label.startswith('common') else None)
                            q,v,ts,miss=run_arm(s,local.link,label,w,ratio,sched)
                            schedules[label]=miss
                            rows.append(dict(depth=depth,load=load,label=label,ms=ts,miss=miss,frames=s.evaluate(q,v)))
                            if depth==1.:ang[load+'_'+label]=q
                        if depth==1.:
                            assert np.array_equal(ang[load+'_late'],ang[load+'_base'])
                            mask=s.t<=s.apply+1e-10
                            assert np.max(abs(ang[load+'_common_plan'][mask]-ang[load+'_common_base'][mask]))<1e-10
                    finally:local.stopload(active)
                if depth==1.:
                    ap=D/split/'angles';ap.mkdir(exist_ok=True,parents=True)
                    np.savez_compressed(ap/(sp['clip_id']+'.npz'),t=s.t,p0=s.p0,r0=s.r0,centers=s.centers,**ang)
            write(dst,dict(family=sp['family'],clip=sp['clip_id'],seed=sp['seed'],branch=sp['branch'],rows=rows))
            print(sp['clip_id'],flush=True)
    finally:local.link.close()
if __name__=='__main__':
    lane,n=int(sys.argv[1]),int(sys.argv[2])
    if sys.argv[3]=='parity':parity(lane,n)
    else:collect(lane,n,sys.argv[3])
