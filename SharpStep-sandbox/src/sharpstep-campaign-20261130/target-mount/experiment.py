from pathlib import Path
import sys,time,csv
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'optical-mount'))
from development import Case,DEV,HOLD,cases,motion,read,write,mount_matrix,savecsv
from exact_field import exact
from optics import project,scores,FOCAL
from controller import *
from collections import Counter
import json

class Scene:
    def __init__(self,c,depth):
        self.c=c;self.depth=depth;self.centers=np.r_[c.centers[0]-np.arange(2,0,-1)/30,c.centers]
        self.cuts=motion.cutoffs(self.centers,'pre')
        self.p0,self.r0=c.native(np.array(c.centers[0]-5/30));self.obj=self.p0+depth*self.r0[:,0]
        self.t=self.cuts[0]+np.arange(round((self.cuts[-1]-self.cuts[0])/.001)+41)*.001
        self.ready=[];base,response,gain=motion.load_heads()['fast','pre'];self.apply=c.pkt['packet']['apply_sim_s']
        timestamps=c.data['time_s'];gyro=c.data['imu'][:,:3]
        for center,cut in zip(self.centers,self.cuts):
            # Mask all future telemetry before feature extraction, independently on every decision.
            mask=timestamps<=cut+1e-12
            ds={k:a[mask] for k,a in c.data.items() if k in ('time_s','imu','joints','contacts_n')}
            feat=motion.features(ds,np.array([center]),np.array([cut]),'fast')
            path=motion.sensor(feat,base,gain)[0]
            paths={}
            for typ,pkt in self.packets.items():
                xp=motion.plan_features(np.array([center]),np.array([cut]),feat[2],pkt)
                paths[typ]=motion.evaluate_head(xp,response)[0]
            latest=center-1/30
            if latest+.011>cut+1e-12:latest-=1/30
            tb=np.array([latest-1/30,latest]);x,r=c.native(tb)
            # Exact delivered directions; magnitude/depth of the true current ray are discarded.
            rays=np.einsum('tji,tj->ti',r,self.obj-x);rays/=rays[:,:1]
            assert min(tb)>=c.centers[0]-5/30-1e-9
            self.ready.append((cut,center,depth,timestamps[mask],gyro[mask],list(zip(tb,rays)),path,paths))
        self.ps,self.ro=c.native(self.t)
        self.truth=angles(np.einsum('tji,tj->ti',self.ro,self.obj-self.ps))
        self.g=scores(c,self.centers);self.g.update(pr=self.p0,rr=self.r0)
    @property
    def packets(self):return self.c.apackets
    def run(self,mode,which,weight=0.):
        q=np.zeros((len(self.t),2));v=np.zeros_like(q);u=np.zeros_like(q);stats=Counter();elapsed=[]
        for i,(cut,center,depth,ts,gyro,hist,path,diff) in enumerate(self.ready):
            j=round((cut-self.t[0])/.001);old=np.zeros((10,2))
            if j:old[:]=u[j-10:j]
            if mode=='fixed':
                cmds=np.zeros((K,2));st=['disabled']*2
            elif mode=='oracle':
                cmds,st=optimize(cut,center,self.truth[j:j+41],q[j],v[j],old)
            else:
                start=time.perf_counter()
                source=(cut,center,depth,ts,gyro,hist,path,mode)
                tgt=command_target(*source);delta=diff[which]*weight
                mask=cut+np.arange(K)*.005+LAG*.001<self.apply-1e-12
                if np.any(delta) and not mask.all():
                    plan=command_target(*source,apply=self.apply,correction=delta)
                    lock=None
                    if mask.any():
                        raw,_=optimize(cut,center,tgt,q[j],v[j],old);lock=(mask,raw)
                    cmds,st=optimize(cut,center,plan,q[j],v[j],old,lock)
                else:cmds,st=optimize(cut,center,tgt,q[j],v[j],old)
                elapsed.append((time.perf_counter()-start)*1000)
            stats.update(st)
            stop=round((self.cuts[i+1]-self.t[0])/.001) if i+1<len(self.cuts) else len(self.t)-1
            for k in range(j,stop):
                u[k]=cmds[(k-j)//5]
                applied=u[k-LAG] if k>=LAG else np.zeros(2)
                q[k+1],v[k+1]=advance(q[k],v[k],applied)
        return q,v,stats,elapsed
    def evaluate(self,q,v):
        c=self.c;g=self.g
        # exact_field expects its input object's angle-interpolation grid only.
        class Grid:pass
        grid=Grid();grid.t=self.t
        area,_,_=exact(grid,g,q,self.depth)
        r=g['r']@mount_matrix(g['times'],self.t,q)
        ray=np.einsum('ftji,ftj->fti',r,self.obj-g['p']);uv=project(ray);mean=uv.mean(1)
        rms=np.sqrt(((uv-mean[:,None])**2).sum(-1).mean(1))
        vis=((np.abs(uv)<=[95.5,53.5]).all(2)&(ray[...,0]>0)).all(1)
        return [dict(frame=f-2,rms=rms[f],offset=float(np.linalg.norm(mean[f])),fov=area[f],visible=int(vis[f]),
                    close_before=bool(g['cs'][f]+.01<=self.apply+1e-12)) for f in range(6)]
    def row(self,mode,which,weight,label):
        q,v,st,t=self.run(mode,which,weight)
        out=dict(label=label,depth=self.depth,mode=mode,weight=weight,stats=dict(st),ms=t,frames=self.evaluate(q,v),
                 max_speed=float(np.degrees(abs(v).max())),max_acc=float(np.degrees(abs(np.diff(v,axis=0)).max())/.001),
                 max_angle=float(np.degrees(abs(q).max())))
        return out,q

def run(lane,n,split):
    src=DEV if split=='dev' else HOLD
    if split=='test':
        policy=read(HERE/'gate.json')
        assert policy['pass']
    for k,(sp,peers) in enumerate(cases(src)):
        if k%n!=lane:continue
        dst=HERE/split/f"{sp['clip_id']}.json"
        if dst.exists():continue
        c=Case(src,sp,peers);sib=[motion.packet(src/'physical'/s['clip_id']) for s in peers if s['clip_id']!=sp['clip_id']]
        c.apackets={'correct':c.pkt,'late':dict(c.pkt,sim_s=10.),**{'wrong'+str(i+1):dict(c.pkt,packet=p['packet']) for i,p in enumerate(sib)}}
        rows=[];checks=[]
        for depth in (1.,.35,3.):
            s=Scene(c,depth)
            for m in ['gyro','mean','curve','oracle','fixed']:
                if split=='test' and m not in {policy['base'],policy['mode'],'gyro','oracle','fixed'}:continue
                row,base=s.row(m,'late',0.,m);rows.append(row)
                if m not in ('mean','curve'):continue
                for weight in (.25,.5,1.):
                    if split=='test' and (weight!=policy['gain'] or m!=policy['mode']):continue
                    r,q=s.row(m,'correct',weight,m+str(weight));rows.append(r)
                    mask=s.t<=s.apply+1e-10
                    assert np.abs(q[mask]-base[mask]).max()<3e-7
                    if depth==1.:checks.append(float(np.abs(q[mask]-base[mask]).max()))
                for w in ('late','wrong1','wrong2'):
                    gain=(1. if split=='dev' else policy['gain'])
                    r,q=s.row(m,w,gain,m+w);rows.append(r)
                    if w=='late':assert np.array_equal(q,base)
            # Unconstrained two-axis boresight can follow the known target with zero within-exposure variance.
            q=s.truth;v=np.gradient(q,.001,axis=0);fr=s.evaluate(q,v)
            rows.append(dict(label='unlimited',depth=depth,mode='unlimited',weight=0,stats={},ms=[],frames=fr,
                             max_speed=float(np.degrees(abs(v).max())),max_acc=float(np.degrees(abs(np.diff(v,axis=0)).max())/.001),
                             max_angle=float(np.degrees(abs(q).max()))))
        write(dst,dict(family=sp['family'],clip=sp['clip_id'],surface=sp['surface'],branch=sp['branch'],rows=rows,
                       receipt=c.pkt['sim_s'],apply=s.apply,pre_motion_max=checks))
        print(sp['clip_id'],flush=True)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
