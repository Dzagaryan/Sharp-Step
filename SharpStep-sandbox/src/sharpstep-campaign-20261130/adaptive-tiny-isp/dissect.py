"""Decompose original optical loss on identical closed-loop photons and registered regions."""
from shared import *
import sys,os,hashlib
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.transform import Rotation,Slerp
from models import Runtime,cells
from generate import cam,prior,ledger
def work(args):
    j,core=args;os.sched_setaffinity(0,{core});prior.base.scene.cv2.setNumThreads(1)
    c=read(BASE/'closed-loop-cfa/dev/design.json')['clips'][j];path=BASE/'closed-loop-cfa/dev/runs'/c['clip_id']/'mhc'
    with np.load(path/'physics/trajectory.npz') as ar:
        t=ar['time_s'];p=ar['camera_position_m'][0];q=ar['camera_orientation_wxyz'][0]
    rot=Rotation.from_quat(q[:,[1,2,3,0]]);init=cam.Stage(prior.base.scene,p[0].copy(),rot[0].as_matrix(),c)
    marks=read(path/'vision/input-hashes.json');log=read(path/'vision/audit.json');rt=Runtime()
    bins={};oracle=[]
    for f,im in enumerate(log['images']):
        center=im['center'];tt=center+(np.arange(48)+.5-24)*.020/48
        nx=np.searchsorted(t,tt[-1]-1e-10);sl=slice(max(0,nx-11),nx+1);so=Slerp(t[sl],rot[sl]);pp=np.column_stack([np.interp(tt,t,w) for w in p.T])
        buf=np.zeros((216,384,3),'f4')
        for s,pt,rr in zip(tt,pp,so(tt).as_matrix()):buf+=init.draw(s,pt,rr)
        raw=cam.sensor(buf/48,c['seed'],f);assert hashlib.sha256(raw).hexdigest()==marks[f]
        pt=np.array([np.interp(center,t,v) for v in p.T]);R=so(center).as_matrix();gt=init.draw(center,pt,R)*255
        area=ledger(init,pt,R,center);lum=gt.mean(2);ch=(abs(gt[:,:,0]-gt[:,:,1])+abs(gt[:,:,2]-gt[:,:,1]))/(lum+20)
        code=rt.features(raw);strength=np.repeat(np.repeat(code%8,2,0),2,1)
        w=rt.output(raw,'wiener').astype('f4');a=rt.output(raw,'old').astype('f4');re=rt.output(raw,'refit').astype('f4')
        ew=((w-gt)**2).mean(2);ea=((a-gt)**2).mean(2);er=((re-gt)**2).mean(2)
        for k,masks in {'area':[(v,area==i) for i,v in enumerate(['background','object','print'])],
               'light':[('<55',lum<55),('55-125',(lum>=55)&(lum<125)),('125+',lum>=125)],
               'chroma':[('low',ch<.24),('mid',(ch>=.24)&(ch<.65)),('high',ch>=.65)],
               'texture':[('noise-level',strength<=1),('weak', (strength>=2)&(strength<=3)),('strong',strength>=4)],
               'overall':[('all',np.ones_like(area,bool))]}.items():
            for n,m in masks:
                rec=bins.setdefault(k+'/'+n,np.zeros(4));rec+=np.array([np.sum(m),ew[m].sum(dtype='f8'),ea[m].sum(dtype='f8'),er[m].sum(dtype='f8')])
        diff=cells(a-w);r=cells(gt-w);al=np.clip((r*diff).sum(2)/np.maximum(.00001,(diff*diff).sum(2)),0,1)
        db=lambda e:float(10*np.log10(65025/e))
        oracle.append([db(ew.mean()),db(ea.mean()),max(db(ew.mean()),db(ea.mean())),db(np.mean((r-al[:,:,None]*diff)**2))])
    rt.close();return {k:v.tolist() for k,v in bins.items()},oracle
if __name__=='__main__':
    cs=[int(x) for x in sys.argv[1:]]
    with ProcessPoolExecutor(len(cs)) as pool:out=list(pool.map(work,[(i,cs[i%len(cs)]) for i in range(6)]))
    total={k:np.sum([r[0][k] for r in out],axis=0) for k in out[0][0]}
    n,w,a,_=total['overall/all'];z={}
    for k,v in total.items():
        cnt,vw,va,vr=v
        z[k]=dict(pixel_share=float(cnt/n),excess_mse_share=float((va-vw)/(a-w)),tiny_vs_w_db=float(10*np.log10(vw/va)),refit_vs_w_db=float(10*np.log10(vw/vr)))
    write(D/'root-cause.json',dict(groups=z,oracle_mean_db=dict(zip(('wiener','tiny','truth_frame','truth_cell_mix'),np.mean(np.concatenate([r[1] for r in out]),axis=0).tolist())),frames=300))
