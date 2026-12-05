from pathlib import Path
import sys,time
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'repair'))
from replay import *
from tracker import localize
from render import FOCAL
from collections import defaultdict
D=Path(__file__).resolve().parent
def pixel_to_body(xy,R):
    ray=R@np.array([1.,(95.5-xy[0])/FOCAL,(53.5-xy[1])/FOCAL])
    return ray/ray[0]
def trial(scene,local,srcseed,method,ideal_on_accept=False):
    s=scene;q=np.zeros((len(s.t),2));v=np.zeros_like(q);u=np.zeros_like(q);blank=np.zeros(8,np.bool_);empty=np.zeros((8,2))
    tsys=[];misses=[];inputs=[];detections=[];history=[];last=empty.copy();lastj=0;last_image=-6;budget=5.;supply=[]
    stage=Stage(s.p0,s.r0,srcseed)
    template=np.ascontiguousarray(stage.textures[1][20:36,30:46]);assert template.shape==(16,16,3)
    for i,prepared in enumerate(s.ready):
        cut,center=prepared[:2];j=round((cut-s.t[0])/.001)
        # Render only images whose last photon arrived before this scheduling instant.
        while True:
            ic=last_image+1;at=s.c.centers[0]+ic/30
            if at+.011>cut+1e-12:break
            last_image=ic
            # All angles used by aperture samples and encoder at center have already been executed.
            assert at+.010<=s.t[j]+1e-10
            img,_,uv=stage.observation(s.c,s.t,q,np.array([at]),.020)
            rng=np.random.default_rng(np.random.SeedSequence([srcseed,ic+100,912]))
            noisy=((np.rint(rng.poisson(200*img[0])+rng.normal(0.,3.,img[0].shape)+64).clip(0,4095)-64)/200).astype(np.float32)
            ok,xy,b1,b2,ms=localize(noisy,template)
            R=mount_matrix(np.array([at]),s.t,q)[0];ray=pixel_to_body(xy,R)
            pc,rc=s.c.native(np.array(at));truth=rc.T@(s.obj-pc);truth=truth/truth[0]
            rr=R.T@truth;px=np.array([95.5,53.5])-FOCAL*rr[1:]/rr[0]
            seen=int(0<=px[0]<=191 and 0<=px[1]<=107 and rr[0]>0);err=float(np.linalg.norm(xy-px))
            # Only the named diagnostic substitutes the exact ray at an already accepted observation.
            if ok:history.append((at+.011+ms/1000,at,truth if ideal_on_accept else ray))
            detections.append(dict(image=ic,seen=seen,accepted=int(ok),error=err,ms=ms,best=b1,second=b2))
        h=[(tm,b) for ready,tm,b in history if ready<=cut+1e-12 and tm>=cut-.100-1e-12]
        start=time.perf_counter_ns();old=np.zeros((LAG,2))
        if j:old[:]=u[j-LAG:j]
        has=len(h)>=2
        if has:
            # At boot and upon rejection the operational stream has no shortcut through scene truth.
            t=s.c.data['time_s'];ix=np.searchsorted(t,cut+1e-12,side='right');body=s.c.data
            req=s.c.pkt if method=='plan' else None;cp=req['packet'] if req else {}
            receipt=req['sim_s'] if req else 1e9;apply=cp.get('apply_sim_s',1e9);end=cp.get('end_sim_s',1e9);yaw=cp.get('yaw_rad_s',0.)
            base,dx,omega,ray,vis=head_and_ray(t[:ix],body['imu'][:ix],body['joints'][:ix],body['contacts_n'][:ix],cut,center,1.,
                    np.array([a for a,_ in h[-2:]]),np.stack([b for _,b in h[-2:]]),*s.params,receipt,apply,end,yaw)
            target=horizon(base,dx,omega,ray,vis,cut,center,s.apply)
            mask=(cut+np.arange(8)*.005+LAG*.001<s.apply-1e-12) if np.any(dx) else blank;prefix=empty
            if mask.any() and not mask.all():
                target0=horizon(base,dx*0.,omega,ray,vis,cut,center,s.apply);prefix=optimize_fast(target0,q[j],v[j],old,(center-cut)*1000,blank,empty)
            if mask.all():target=horizon(base,dx*0.,omega,ray,vis,cut,center,s.apply);mask=blank
            cmds=optimize_fast(target,q[j],v[j],old,(center-cut)*1000,mask,prefix).astype(np.float32).astype(float)
            ms=local.link.send(start,i,3,cut,cmds);lost=ms>budget
            if not lost:last=cmds;lastj=j
        else:ms=None;lost=False
        supply.append((cut-h[-1][0])*1000 if has else None);inputs.append(has);misses.append(int(lost));tsys.append(ms)
        stop=round((s.cuts[i+1]-s.t[0])/.001) if i+1<len(s.cuts) else len(s.t)-1
        for k in range(j,stop):
            u[k]=last[min((k-lastj)//5,7)]
            q[k+1],v[k+1]=advance(q[k],v[k],u[k-LAG] if k>=LAG else np.zeros(2))
    img,ref,uv=stage.observation(s.c,s.t,q,s.centers[2:],.020);rgbs=[]
    for i,(b,r,xx) in enumerate(zip(img,ref,uv)):
        for vv in measure(b,r,xx,200,np.random.default_rng(srcseed+1009*i)):rgbs.append(dict(frame=i,**vv))
    return dict(method=method,ideal=ideal_on_accept,ms=tsys,miss=misses,eligible=inputs,age=supply,detections=detections,frames=s.evaluate(q,v),images=rgbs)
def run(lane,n,split):
    ds=HOLD if split=='opened' else D.parent/'repair/confirm'
    if split=='confirm':assert read(D/'opened.json')['gate']
    pars=parameters(motion.load_heads()['fast','pre']);local=Local(int(os.environ.get("TARGET_MOUNT_CPU_PAIR",str(lane))))
    try:
        for k,(sp,peers) in enumerate(cases(ds)):
            if k%n!=lane:continue
            dst=D/split/(sp['clip_id']+'.json')
            if dst.exists():continue
            c=setup(ds,sp,peers);s=Scene(c,1.);s.params=pars
            if not k//n:run_arm(s,local.link,'base','none');run_arm(s,local.link,'plan','correct')
            rows=[]
            for ideal in [False,True]:
                for m in (['base','plan'] if k%2==0 else ['plan','base']):rows.append(trial(s,local,sp['scene_seed'],m,ideal))
            write(dst,dict(family=sp['family'],clip=sp['clip_id'],rows=rows));print(sp['clip_id'],flush=True)
    finally:local.link.close()
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
