"""Restoration of actual distinct physical acquisitions with a common proxy and causal cutoff."""
from acquire import *
from time import perf_counter_ns
sys.path.insert(0,str(P.parent/'physical-reserve'))
from candidates import pm,shape,Camera,Sensor
import torch
def perturb(im,dose,frame,ride):
    rng=np.random.default_rng(128253+frame*8731+(0 if ride=='short' else 120256021))
    signal=rng.poisson(dose*im.astype('f4')/255.)+rng.normal(0,3,size=im.shape)
    return pm.byte(255/dose*signal)
def flow(cam,pose,j,k,how,gray):
    init=None if how=='visual' else cam.map(pose,j,k,4.,True)
    if how=='gyro':return init
    return pm.dis(gray[j],gray[k],init)
def merge(raw,packet,doses,cam,pose,how,preview):
    frames=[];times=[];weights=[]
    for group in packet:
        t=perf_counter_ns();j=group[-1];past=group[:-1];total=raw[j].astype('f4');ww=np.ones(total.shape[:2],'f4')
        for k in past:
            if how=='static':
                total+=raw[k];ww+=1;continue
            mp=flow(cam,pose,j,k,how,preview);back=flow(cam,pose,k,j,how,preview) if how!='gyro' else None
            if back is None:fb=pm.inside(mp).astype('f4')
            else:fb=pm.inside(mp)*np.exp(-.5*(np.linalg.norm(mp+pm.warp(back-pm.GRID,mp)-pm.GRID,axis=2)/1.25)**2)
            # Confidence uses low-variance guidance. Preserve raw bytes (one interpolation of each past read).
            now=preview[j];before=pm.warp(preview[k],mp)
            residual=cv2.blur(cv2.absdiff(now,before).astype('f4'),(5,5))
            sigma=255*np.sqrt(now.astype('f4')/(255*doses[j])+9/doses[j]**2)
            w=fb*np.exp(-.5*(residual/(3+sigma))**2)
            total+=w[...,None]*pm.warp(raw[k],mp);ww+=w
        frames.append(pm.byte(total/ww[...,None]));times.append((perf_counter_ns()-t)/1e6);weights.append(float(ww.mean()))
    return np.stack(frames),np.array(times),weights
def full_video(raw,cam,pose,guide,dose,bank):
    # Recover all 12 30-Hz outputs using the same fixed causal four-frame temporal head.
    t=perf_counter_ns();ph=np.array(pm.photo(raw,dose,8));gray=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in ph]
    history=np.array(pm.produce(ph,dose,lambda j,k:flow(cam,pose,j,k,'gdis',gray))[0])
    x=np.concatenate((raw,ph,history,guide),axis=3)
    pred=pm.nn.output(bank,x,dose,8)['motion'];return pred,ph,(perf_counter_ns()-t)/1e6/len(ph)
def score(out,target):
    sq=((out[4:].astype('f4')-target[4:])**2).mean(-1)
    gray=np.stack([cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in target[4:]])
    bins={'all':np.ones(gray.shape,bool),'dark':gray<=32,'bright':gray>=192}
    rows={}
    for k,m in bins.items():
        n=m.sum((1,2));s=np.sum(sq*m,(1,2),dtype='f8')
        rows[k]=dict(pixels=n.tolist(),sse=s.tolist())
    return rows
def trial(ride,w,d,rig,bank,prior):
    key=f"{w['block']}-{w['window']}";out=P/'scores'/ride/(key+'.json')
    if out.exists():return
    f=P/'obs'/ride/(key+'.npz')
    with np.load(f) as z:L=z['rgb'];ts=z['ts'];ids=z['ids']
    packet=[np.asarray(q)-ids[0] for q in w['packets']];end=np.array([q[-1] for q in packet]);target=L[end]
    shape(*L.shape[1:3]);cam=Camera(rig['K'],rig['fB']);sensor=Sensor(d,rig,ts,prior);pose=sensor.query(ts);p30=tuple(a[end] for a in pose)
    _,r0=sensor.query(ts[end]-.008);g=np.stack([np.rint(np.clip(128+12*(cam.transform(a.T@b,[0,0,0],4.)-pm.GRID),0,255)).astype('u1') for a,b in zip(r0,p30[1])])
    res={};cost={};coverage={}
    for dose in (200,50):
        base=np.stack([perturb(L[j],dose,ids[j],ride) for j in end]);v,ph,t=full_video(base,cam,p30,g,dose,bank)
        for k,a in [('single',base),('photon',ph),('video',v)]:
            label=f'{dose}-{k}';res[label]=score(a,target);cost[label]=t if k=='video' else None
        protocols=['equal','extra'] if dose==200 else ['equal']
        for variant in protocols:
            doses=np.concatenate([np.full(len(q),dose/len(q) if variant=='equal' else dose) for q in packet])
            allraw=np.stack([perturb(im,l,idx,ride) for im,l,idx in zip(L,doses,ids)])
            # A causal 5×5 low-pass used only to estimate registration; share it across all registered arms.
            ti=perf_counter_ns();preview=[cv2.GaussianBlur(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),(5,5),1.) for x in allraw]
            tc=(perf_counter_ns()-ti)/1e6/len(end)
            for how in ('static','gyro','visual','gdis'):
                merged,times,support=merge(allraw,packet,doses,cam,pose,how,preview)
                # Equivalent signal label for the shared frozen postprocessor; variable n for extra reads approximated by its mean.
                level=dose if variant=='equal' else dose*len(ids)/len(end)
                a,ph,t=full_video(merged,cam,p30,g,level,bank)
                label=f'{dose}-{variant}-{how}';res[label]=score(a,target);res[label+'-photo']=score(ph,target)
                cost[label]=dict(common_video_ms=float(t),prepare_guidance_ms=0 if how=='static' else tc,
                                per_output_merge_ms=times.tolist());coverage[label]=support
    io.write(out,dict(results=res,cost=cost,weights=coverage,frames=len(ids),endpoints=end.tolist(),latest_age_ms=(1000*(w['deadlines']-ts[end])).tolist(),read_span_ms=[float(1000*(ts[q[-1]]-ts[q[0]])) for q in packet]))
def run(args):
    i,ride=args;io.bind(i);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    bank=pm.nn.weights(841135,['motion']);prior=io.read(OLD/'prior.json');d,rig=io.info(ride)
    import time
    for w in io.read(P/'design.json')[ride][i::4]:
        f=P/'obs'/ride/f"{w['block']}-{w['window']}.npz"
        while not f.exists():time.sleep(.4)
        trial(ride,w,d,rig,bank,prior);print(ride,w['block'],w['window'],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as q:list(q.map(run,[(i,sys.argv[1]) for i in range(4)]))
