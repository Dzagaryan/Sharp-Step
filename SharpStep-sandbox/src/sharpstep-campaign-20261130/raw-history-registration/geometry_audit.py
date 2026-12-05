from concurrent.futures import ProcessPoolExecutor
import os,json,argparse
from geometry_measured import *
raw.D=D
def measure(a,truth):
    err=np.asarray(a,dtype='f4')-truth['sharp'];met=fx.iv.ev.previous.measure_trajectories([cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in a],truth['truth'],int(truth['n_all']))['standard']['all']
    return dict(db=float(np.mean(10*np.log10(255**2/(err*err).mean((1,2,3))))),epe=met['epe'],ret=met['ret'])
def linkage(root,key,s,inst,net):
    code,ts,lab=fx.unpack(root,key,s,50);lin=fx.iv.corrected(code);_,aw=fx.iv.stream(raw.to8(lin),50,20)
    guide=aw[...,3:6].copy()
    with raw.torch.inference_mode():base=fx.iv.ev.output(net,aw,50,20,'video')
    path,left,cmd,cleft,cam,sens=inst
    p,r=cam.poses(ts);blur=[];dep=[]
    for j,t in enumerate(ts):
        samp=t+raw.SAMPLE*.020;sp,sr=cam.poses(samp);g=[]
        for i,(pt,rr) in enumerate(zip(sp,sr)):
            cam.paint(pt,rr);depth=cam.depth.copy().clip(.08)
            if i==len(sp)//2:dep.append(depth)
            g.append(fx.projected(r[j].T@rr,r[j].T@(pt-p[j]),depth))
        blur.append(np.array(g,'f4'))
    ordinary=raw.visual_maps(guide,'gyro',ts,sens,20);optimal={};vis={}
    for i,j in ordinary:optimal[i,j],vis[i,j]=raw.project(p,r,dep,i,j)
    res={};cost={}
    # Both historical cells are re-derived with exactly the original C++ operations.
    for name,maps,occ in [('dis',ordinary,None),('true',optimal,vis)]:
        out2=[];out9=[]
        for j,x0 in enumerate(base):
            n=list(range(max(0,j-3),j+1));mv=[raw.Map(W,H,None if k==j else maps[k,j],blur[k]) for k in n]
            w=np.stack([raw.weighted(j,k,guide,code,maps,20,50,occ) for k in n])
            d=raw.solve(mv,x0,lin[n],w);out2.append(raw.to8(x0+.6*d[0]));out9.append(raw.to8(x0+d[2]))
            for m in mv:m.close()
        res[name+'2']=measure(np.stack(out2),lab);res[name+'9']=measure(np.stack(out9),lab)
    ref=raw.rd(B/'raw-exposure-inverse/test'/key/f'{s}.json')['result']
    for a,b in [('dis9','four/oracle'),('true2','four/bothoracle')]:
        for f in ('db','epe','ret'):assert abs(res[a][f]-ref[b][f])<5e-6,(a,b,f,res[a][f],ref[b][f])
    return res
def depth_audit(src,key,s,inst):
    code,ts,lab=fx.unpack(src,key,s,50);_,aw=fx.iv.stream(raw.to8(fx.iv.corrected(code)),50,20);guide=aw[...,3:6].copy();gray=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in guide]
    path,left,com,cl,cam,_=inst;p,r=cam.poses(ts)
    ep=[];er=[];dep=[]
    for j,t in enumerate(ts):
        m,o=fx.causal_pose(path,left,np.asarray([t]),t+.010);ep.append(m[0]);er.append(o[0]);cam.paint(p[j],r[j]);dep.append(cam.depth.copy().clip(.08))
    pose=(np.stack(ep),np.stack(er));inv,conf=depth_sweep(gray,pose)
    truth=1./np.stack(dep);epi=np.stack(inv);valid=np.stack(conf)>.5
    def ave(a,mask):return float(np.mean(a[mask])) if mask.any() else None
    ref=(np.linalg.norm(np.diff(p,axis=0),axis=1));meas=np.linalg.norm(np.diff(pose[0],axis=0),axis=1)
    return dict(real_baseline_mm=float(1000*ref.mean()),mean_baseline_mm=float(1000*meas.mean()),near_fraction=float(np.mean(truth>.5)),conf_fraction=float(valid.mean()),
     error_inv=float(np.mean(abs(epi-truth))),fixed4_error=float(np.mean(abs(.25-truth))),highconf_error=ave(abs(epi-truth),valid),near_error=ave(abs(epi-truth),truth>.5),
     near_fixed_error=ave(abs(.25-truth),truth>.5))
def work(args):
    groups,stage,c=args;os.sched_setaffinity(0,{c});cv2.setNumThreads(1);raw.torch.set_num_threads(1)
    src=B/('mosaic-fusion/confirm' if stage=='decompose45' else 'cfa-independent')
    net=fx.iv.load_small()['cfa'] if stage=='decompose45' else None
    for case in groups:
        key=case['clip_id'];inst=raw.make_inst(src,case)
        for s in (38,98):
            target=D/stage/key/f'{s}.json'
            if target.is_file():continue
            val=linkage(src,key,s,inst,net) if stage=='decompose45' else depth_audit(src,key,s,inst)
            raw.wr(target,val)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['decompose45','val-depth']);arg=a.parse_args();stage=arg.stage
    s=B/('mosaic-fusion/confirm' if stage=='decompose45' else 'cfa-independent')
    cases=raw.rd(s/'design.json')['clips'];cases=cases if stage=='decompose45' else cases[20:]
    cores=(1,3,5,7,30,31)
    import multiprocessing as mp
    lanes=mp.Queue()
    for c in cores:lanes.put(c)
    def pin_worker():os.sched_setaffinity(0,{lanes.get()})
    def each(pair):work(([pair[0]],pair[1],next(iter(os.sched_getaffinity(0)))))
    with ProcessPoolExecutor(6,initializer=pin_worker) as pool:list(pool.map(each,[(c,stage) for c in cases]))

