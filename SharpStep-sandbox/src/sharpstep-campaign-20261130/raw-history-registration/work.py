"""Frozen raw-MAP operator with independently varied historical correspondences."""
from concurrent.futures import ProcessPoolExecutor
import argparse,os,json
from geometry_measured import *
raw.D=D
READ=raw.rd;WRITE=raw.wr
METHODS=['dis','half','half-local','half-direct','half-direct-local','fixed4','sweep','sweep-mask','sweep-half','sweep-half-mask','sweep-dis-mask','dis-visible','half-visible']
ORACLES=[f'p{p}d{d}v{v}' for p in (0,1) for d in (0,1) for v in (0,1)]
APPLY=METHODS+ORACLES
def fields(inst,ts):
    path,left,command,cleft,cam,_=inst;m=[];dep=[];p,r=cam.poses(ts);mp=[];mr=[]
    for j,t in enumerate(ts):
        samp=t+raw.SAMPLE*.020;cut=t+.010
        x,y=fx.causal_pose(command,cleft,samp,cut);m.append(np.asarray(fx.lookups(x,y,2.),'f4'))
        a,b=fx.causal_pose(path,left,np.asarray([t]),cut);mp.append(a[0]);mr.append(b[0])
        cam.paint(p[j],r[j]);dep.append(cam.depth.copy().clip(.08))
    return m,(np.stack(mp),np.stack(mr)),(p,r),dep
def apply(base,linear,rawcodes,guide,maps,occ,bmaps):
    """Fixed λ=3 one-step Majorize-Minimize update, x0 + A' w(y-Ax0)/(A'w+3)."""
    out=[]
    for j,b in enumerate(base):
        x=b.astype('f4');rhs=np.zeros_like(x);den=np.zeros_like(x)
        for k in range(max(0,j-3),j+1):
            mat=raw.Map(W,H,None if k==j else maps[k,j],bmaps[k]);w=raw.weighted(j,k,guide,rawcodes,maps,20,50)
            if k!=j and occ is not None:w=w*occ[k,j]
            err=w*(linear[k]-mat.forward(x))
            rhs+=mat.transpose(err);den+=mat.transpose(w);mat.close()
        out.append(raw.to8(x+rhs/(3.+den)))
    return np.stack(out)
def met(res,lab):
    mse=np.square(res.astype('f4')-lab['sharp']).mean((1,2,3))
    mt=fx.iv.ev.previous.measure_trajectories([cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in res],lab['truth'],int(lab['n_all']))['standard']['all']
    return dict(db=float(np.mean(10*np.log10(255**2/mse))),mse=float(np.mean(mse)),epe=mt['epe'],ret=mt['ret'])
def window(src,key,s,inst,net,post,stage):
    l,ms=50,20;code,ts,lab=fx.unpack(src,key,s,l);lin=fx.iv.corrected(code);r8=raw.to8(lin)
    _,aware=fx.iv.stream(r8,l,ms);guide=aware[...,3:6].copy();gray=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in guide]
    with raw.torch.inference_mode():base=fx.iv.ev.output(net,aware,l,ms,'video')
    bt,est,oracle,dep=fields(inst,ts);tim={}
    pairs=[p for j in range(len(ts)) for k in range(max(0,j-3),j) for p in [(k,j),(j,k)]]
    tic=time.perf_counter();inv,conf=depth_sweep(gray,est);tim['depth_sweep_ms_frame']=1000*(time.perf_counter()-tic)/len(ts)
    truth={};truevis={}
    for i,j in pairs:truth[i,j],truevis[i,j]=raw.project(*oracle,dep,i,j)
    def proj(pose,invds):return {(i,j):project_coords(pose,i,j,invds[i])[0] for i,j in pairs}
    trueinv=[1./z for z in dep];fixed=proj(est,[.25]*len(ts))
    t0=time.perf_counter();epi=proj(est,inv);tim['project_sweep_ms_frame']=(time.perf_counter()-t0)*1000/len(ts)
    first=old_priors(inst[-1],ts)
    tic=time.perf_counter();dis=adjacent(gray,first,'dis');tim['dis_maps_ms_frame']=(time.perf_counter()-tic)*1000/len(ts)
    tic=time.perf_counter();half=adjacent(gray,first,'half');tim['half_maps_ms_frame']=(time.perf_counter()-tic)*1000/len(ts)
    # A direct bidirectional old-to-current half-scale application needs nonadjacent rotation priors.
    rot=proj(est,[0.]*len(ts));tic=time.perf_counter();hd=direct(gray,rot,'half');tim['half_direct_ms_frame']=(time.perf_counter()-tic)*1000/len(ts)
    tic=time.perf_counter();sh=direct(gray,epi,'half');tim['sweep_half_ms_frame']=(time.perf_counter()-tic)*1000/len(ts)
    tic=time.perf_counter();sd=direct(gray,epi,'dis');tim['sweep_dis_ms_frame']=(time.perf_counter()-tic)*1000/len(ts)
    def masks(m,depth=False,local=True):
        oc={}
        for i,j in pairs:
            w=local_mask(m,i,j,gray) if local else np.ones((H,W),'f4')
            if depth:w*=depth_visibility(m,est,inv,conf,i,j)
            oc[i,j]=w
        return oc
    cases={'dis':(dis,None),'half':(half,None),'half-direct':(hd,None),'fixed4':(fixed,None),'sweep':(epi,None),
         'half-local':(half,masks(half)),'half-direct-local':(hd,masks(hd)),
         'sweep-mask':(epi,masks(epi,True)),'sweep-half':(sh,None),'sweep-half-mask':(sh,masks(sh,True)),
         'sweep-dis-mask':(sd,masks(sd,True)),'dis-visible':(dis,truevis),'half-visible':(half,truevis)}
    for pi,pose in enumerate((est,oracle)):
        for di,iv in enumerate((inv,trueinv)):
            m=epi if (pi,di)==(0,0) else (truth if (pi,di)==(1,1) else proj(pose,iv))
            for vi in (0,1):cases[f'p{pi}d{di}v{vi}']=(m,truevis if vi else None)
    cc=raw.corrections(base,r8,aware[...,:3].copy(),guide,dis,None,l,ms)
    photos={'base':base,'rgb-past':raw.to8(base+cc['interpolated']*.25),'raw-past':raw.to8(base+cc['samples_past']*.25),**raw.light_posts(base,guide,ts,ms,post)}
    result={k:met(d,lab) for k,d in photos.items()};del cc,photos
    stats={}
    for mode,(m,oc) in cases.items():
        tic=time.perf_counter();im=apply(base,lin,code,guide,m,oc,bt)
        tim[mode+'_inverse_ms_frame']=1000*(time.perf_counter()-tic)/len(ts)
        result[mode]=met(im,lab)
        ge=[];near=[];occ_frac=[];nocc=[];reject_occ=[];reject_good=[]
        for i,j in pairs:
            # Backprojection uses the old image as source; only those maps enter this diagnostic.
            if i>=j:continue
            vis=truevis[i,j].astype(bool);g=np.linalg.norm(m[i,j]-truth[i,j],axis=2)
            ge.append(g[vis].mean());nm=vis&(dep[i]<2)
            if np.any(nm):near.append(g[nm].mean())
            if oc is not None:
                low=oc[i,j]<.5;occ_frac.append(low.mean());nocc.append((~vis).mean())
                if np.any(~vis):reject_occ.append(low[~vis].mean())
                reject_good.append(low[vis].mean())
        stats[mode]=[float(np.mean(z)) if z else None for z in (ge,near,occ_frac,nocc,reject_occ,reject_good)]
    reference=READ(B/'raw-exposure-inverse'/('dev' if stage=='dev' else 'val')/key/f'{s}.json')
    if stage=='val':
        assert abs(reference['result']['four/command']['db']-result['dis']['db'])<.0002,(key,s,result['dis'],reference['result']['four/command'])
        assert abs(reference['result']['four/command']['epe']-result['dis']['epe'])<.015
    return dict(result=result,alignment=stats,timing_ms=tim,anchors=int(lab['n_all']),depth_confident_fraction=float(np.mean(np.asarray(conf)>.5)))
def job(args):
    groups,stage,core=args;os.sched_setaffinity(0,{core});cv2.setNumThreads(1);raw.torch.set_num_threads(1)
    src=B/'cfa-independent';net=fx.iv.load_small()['cfa'];post=raw.post_weights()
    for c in groups:
        key=c['clip_id'];inst=raw.make_inst(src,c)
        for s in (38,98):
            target=D/stage/key/f'{s}.json'
            if target.is_file():continue
            tic=time.perf_counter();out=window(src,key,s,inst,net,post,stage);out['seconds']=time.perf_counter()-tic;WRITE(target,out);print(key,s,out['seconds'],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['dev','val']);ap.add_argument('--ids',nargs='*',type=int);a=ap.parse_args();cpus=(1,3,5,7,30,31);ids=range(1,21) if a.stage=='dev' else range(21,31)
    if a.stage=='val':assert (D/'selection.json').is_file()
    if a.ids:assert set(a.ids)<=set(ids);ids=a.ids
    cases=[s for s in READ(B/'cfa-independent/design.json')['clips'] if int(s['clip_id']) in ids]
    with ProcessPoolExecutor(len(cpus)) as pool:list(pool.map(job,[(cases[k::len(cpus)],a.stage,core) for k,core in enumerate(cpus)]))
