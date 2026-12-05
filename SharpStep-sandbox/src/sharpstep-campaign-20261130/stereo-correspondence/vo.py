import os,sys,time
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from rigstudy import HERE,BASE,PRIOR,SOURCE,IMAGES,FLU_FROM_OPTICAL,reference,read,write,design,initialize
from frontend import grid,track,solve,combine,merger,timer,meter
from fusion import measured_rotation

POLICIES=('direct','chain','rescue','merge')
SUPPORT_IMAGES=('20-motion','20-bm3d_four')
def id_(image,domain,tracker,policy):return '/'.join((image,domain,tracker,policy))
def methods():
    results={id_(image,d,'lk',p) for image in IMAGES for d in ('orb','grid') for p in POLICIES}
    for image in SUPPORT_IMAGES:
        results.update(id_(image,'orb',m,'direct') for m in ('support','support_matched','lk_matched'))
    return sorted(results)

def inspect(p,name):
    keys=('ok','reason','tracks','inliers','occupancy','median_reproj')
    return {k:p[k] for k in keys if k in p}

def run_image(images,rights,direct_set):
    options={tuple(t[1:]) for t in direct_set};est={};timing={};inter={}
    orb=[];cost=[]
    for j in (0,5):
        t=timer();orb.append(initialize(images[j],rights[int(j!=0)]));cost.append(timer()-t)
    for domain in ('orb','grid'):
        requested={r[1:] for r in options if r[0]==domain}
        if not requested:continue
        if domain=='grid':
            anchor=[];costs=[]
            for k,j in enumerate((0,5)):
                t=timer();anchor.append(grid(images[j],rights[k],orb[k]));costs.append(timer()-t+cost[k])
        else:anchor,costs=orb,cost
        x,u=anchor[0];y,v=anchor[1]
        history,tm=track(images,u,'lk');end=history[-1]
        t=timer();original=solve(x,end);pnp=timer()-t
        direct_ms=costs[0]+tm['init_ms']+sum(tm['update_ms'])+pnp
        def add(method,q,how,milliseconds,updates):
            est[domain+'/'+method]=dict(**meter(q),source=how,total_ms=float(milliseconds),updates=updates)
        if ('lk','direct') in requested:add('lk/direct',original,'direct',direct_ms,tm['update_ms'])
        if any(r[1]!='direct' for r in requested):
            t=timer();a=solve(x,history[5]);mid_pnp=timer()-t
            midtrace,tm1=track(images[5:],v,'lk')
            t=timer();b=solve(y,midtrace[-1]);chain=combine(a,b);bpnp=timer()-t
            t=timer();merge=merger(x,u,end,y,midtrace[-1],a);mpnp=timer()-t
            cost2=direct_ms+costs[1]+mid_pnp+tm1['init_ms']+sum(tm1['update_ms'])+bpnp
            for pol in ('chain','rescue','merge'):
                if ('lk',pol) not in requested:continue
                priority={'chain':[(chain,'chain'),(original,'direct')], 'rescue':[(original,'direct'),(chain,'chain')], 'merge':[(merge,'merge'),(original,'direct'),(chain,'chain')]}[pol]
                res,how=next(((s,n) for s,n in priority if s['ok']),(original,'failed'))
                add('lk/'+pol,res,how,cost2+(mpnp if pol=='merge' else 0),tm['update_ms'])
            inter[domain]={'start':len(x),'mid':len(y),'start_to_end':inspect(original,''),'start_to_mid':inspect(a,''),'mid_to_end':inspect(b,''),'joint':inspect(merge,'')}
        if any(r[0].startswith('support') or r[0]=='lk_matched' for r in requested):
            sh,stm=track(images,u,'support');se=sh[-1]
            t=timer();sr=solve(x,se);sms=timer()-t
            if ('support','direct') in requested:add('support/direct',sr,'support',costs[0]+stm['init_ms']+sum(stm['update_ms'])+sms,stm['update_ms'])
            ok=end[1]&se[1]
            if ('support_matched','direct') in requested:add('support_matched/direct',solve(x,(se[0],ok)),'intersection',0.,[])
            if ('lk_matched','direct') in requested:add('lk_matched/direct',solve(x,(end[0],ok)),'intersection',0.,[])
            inter['support']={'start':len(x),'lk_end':int(end[1].sum()),'support_end':int(se[1].sum()),'shared_end':int(ok.sum()),'final':inspect(sr,'')}
    return est,inter

def run_window(stage,key,start,request,sensors):
    source=HERE/'observations'/stage/key
    truth=read(source/f'{start}-reference.json');out={};audit={}
    with np.load(source/f'{start}.npz') as z:
        cs=z['centers']
        for im in IMAGES:
            req=[v.split('/') for v in request if v.startswith(im+'/')]
            if not req:continue
            estimates,internal=run_image(z[im],z[im+'_right'],req)
            out.update({im+'/'+k:v for k,v in estimates.items()});audit[im]=internal
    assert set(out)==set(request),(set(request)-set(out),set(out)-set(request))
    ts,arrival,g=sensors;use=arrival<=cs[-1]+1e-10
    step=measured_rotation(ts[use],g[use],cs[0],cs[-1],cs[-1])
    backup=dict(ok=True,orientation=Rotation.from_matrix(FLU_FROM_OPTICAL.T@step@FLU_FROM_OPTICAL).as_rotvec(),translation=[0.,0.,0.])
    def err(obs):
        rotation=(Rotation.from_rotvec(truth['rot']).inv()*Rotation.from_rotvec(obs['orientation'])).magnitude()
        return [float(np.rad2deg(rotation)),float(1000*np.linalg.norm(np.asarray(obs['translation'])-truth['trans']))]
    inertial=err(backup)
    for k,v in out.items():
        v['errors']=err(v) if v['ok'] else None
        if stage=='dev' and k.endswith('/orb/lk/direct'):
            image=k.split('/')[0];prior=read(PRIOR/'records/dev'/key/f'{start}-50.json')['methods']
            if image in prior:
                old=prior[image]['own'];assert old['ok']==v['ok']
                if v['ok']:np.testing.assert_allclose(v['errors'],[old['orientation_deg'],old['translation_mm']],atol=1e-8,rtol=0)
    return dict(clip=key,start=start,truth=truth,backup=inertial,est=out,audit=audit)
def lane(job):
    i,stage=job
    os.sched_setaffinity(0,{(10,12,14)[i]});cv2.setNumThreads(1)
    req=methods() if stage=='dev' else read(HERE/'frozen.json')['methods']
    for spec in design(stage)[i::3]:
        key=spec['clip_id'];src=HERE/'observations'/stage/key;dest=HERE/'scores'/stage/key
        while not (src/'complete.json').is_file():time.sleep(.5)
        wins=read(src/'complete.json')['windows']
        if wins:
            with np.load(SOURCE[stage]/'motion'/f'{key}.npz') as z:sensors=reference.sensors(z)
        for start in wins:
            f=dest/f'{start}.json'
            if not f.exists():write(f,run_window(stage,key,start,req,sensors))
        write(dest/'complete.json',dict(clip=key,windows=wins));print(stage,key,flush=True)
if __name__=='__main__':
    arg=sys.argv[1]
    with ProcessPoolExecutor(3) as pool:list(pool.map(lane,[(i,arg) for i in range(3)]))
