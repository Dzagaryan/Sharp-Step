from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paced import *
from integrated_report import contrast
S=P/'single-exposure'
def plan():
    d,r=io.info('long');t=d['left_t'];old={i for w in io.read(P/'design.json')['long'] for q in w['packets'] for i in q}
    prev={i for w in io.read(OLD/'design.json')['long'] for i in w['left']}
    prior=io.read(io.BASE/'physical-target-at-time/design.json')['holdout']['windows'];tg={i for w in prior for i in w['left']}
    rows=[];nid=set();anchor=set()
    for b,a in enumerate((92,165,245,306,410,536,665,790)):
        ticks=t[0]+a+.317+np.arange(-1,12)/30
        ix=np.searchsorted(t,ticks,'right')-1;qs=[list(range(u+1,v+1)) for u,v in zip(ix[:-1],ix[1:])]
        rows.append(dict(block=b,window=0,deadlines=ticks[1:].tolist(),packets=qs));nid|=set(i for q in qs for i in q);anchor|={q[-1] for q in qs[4:]}
    assert not old&nid and not prev&nid
    io.write(S/'assignments.json',rows);io.write(S/'overlap.json',dict(previous_burst=len(old&nid),previous_stereo=len(prev&nid),prior_target_inputs=len(tg&nid),prior_target_endpoints=len(tg&anchor),inputs=len(nid),endpoints=len(anchor)))
def feature(w,d,r,prior):
    from physical_prior import rate
    ts=np.array(w['deadlines'])-1/30;out=[]
    for t in ts:
        ok=(d['imu_t']<=t)&(d['imu_t']>=t-.04);ang=np.sqrt(np.mean(np.sum(d['gyro'][ok]**2,axis=1)))
        speed=np.linalg.norm(rate(d,d['imu_t'][ok],prior),axis=1).mean()
        out.append(float(r['K'][0,0]*.025*(ang+speed/3)))
    return np.array(out)
def train():
    rows=[];d,r=io.info('short');prior=io.read(OLD/'prior.json')
    for w in io.read(P/'design.json')['short']:
        a=io.read(P/'integrated-windows'/'short'/f"{w['block']}-{w['window']}.json")['results']
        err=[np.asarray(a['200-'+k]['all']['sse']) for k in ('short','integrate_gyro')]
        rows.append((w['block'],feature(w,d,r,prior)[4:],err))
    trial={}
    for h in (0,.5,1,1.5,2,3,4,6,9,16,1e9):
        g=[]
        for b in range(6):
            v=[10*np.log10(e[0]/np.where(f>=h,e[0],e[1])) for k,f,e in rows if k==b];g.append(np.mean(v))
        trial[h]=np.mean(g)
    best=max(trial,key=trial.get);io.write(S/'frozen.json',dict(cutoff_px=best,threshold_selection=trial,windows=12,stage='short only'))
def lane_capture(i):
    io.bind(i);d,r=io.info('long')
    for w in io.read(S/'assignments.json')[i::4]:
        path=S/'new-obs'/f"{w['block']}.npz";ids=np.concatenate(w['packets'])
        if path.exists():continue
        L=io.grab(io.CACHE/'long/img_left.mp4',ids,r,0);path.parent.mkdir(exist_ok=True)
        tmp=path.with_suffix('.tmp.npz');np.savez(tmp,rgb=L,ts=d['left_t'][ids],ids=ids);tmp.replace(path)
if __name__=='__main__' and sys.argv[1]=='prepare':
    import multiprocessing
    cv2.setNumThreads(1);plan();train()
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as q:list(q.map(lane_capture,range(4)))
def evaluate(ride,w,group,d,r,bank,prior):
    key=f"{w['block']}-{w['window']}";out=S/'outputs'/group/(key+'.json')
    if out.exists():return
    f=S/'new-obs'/f"{w['block']}.npz" if group=='fresh' else P/'obs'/ride/(key+'.npz')
    with np.load(f) as z:L=z['rgb'];ts=z['ts'];ids=z['ids']
    pack=[np.asarray(q)-ids[0] for q in w['packets']];end=np.array([q[-1] for q in pack]);target=L[end]
    shape(*L.shape[1:3]);cam=Camera(r['K'],r['fB']);sens=Sensor(d,r,ts,prior);pose=sens.query(ts);p30=tuple(a[end] for a in pose)
    _,r0=sens.query(ts[end]-.008);g=np.stack([np.rint(np.clip(128+12*(cam.transform(a.T@b,[0,0,0],4.)-pm.GRID),0,255)).astype('u1') for a,b in zip(r0,p30[1])])
    _,rc=sens.query([np.mean(ts[q]) for q in pack]);mp=[cam.transform(a.T@b,[0,0,0],4.) for a,b in zip(rc,p30[1])]
    long=np.stack([perturb(L[q].mean(0,dtype='f4'),200,ids[q[-1]],ride) for q in pack]);lo=np.array([pm.warp(im,m) for im,m in zip(long,mp)]);short=np.stack([perturb(L[q[-1]],200/len(q),ids[q[-1]],ride) for q in pack])
    fvec=feature(w,d,r,prior);sel=fvec>=io.read(S/'frozen.json')['cutoff_px']
    outputs={};dt=[]
    for arm in ('adaptive','long_gyro','long','short'):
        op=OnlineVideo(cam,p30,g,bank);ims=[]
        for j,q in enumerate(pack):
            isshort=arm=='short' or (arm=='adaptive' and sel[j]);raw=short[j] if isshort else long[j] if arm=='long' else lo[j]
            level=200/len(q) if isshort else 200;ims.append(op.run(raw,j,level))
        outputs[arm]=score(np.stack(ims),target)
    if group=='fresh':
        doses=np.concatenate([np.full(len(q),200/len(q)) for q in pack]);raw=np.stack([perturb(im,l,idx,ride) for im,l,idx in zip(L,doses,ids)])
        gray=[cv2.GaussianBlur(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),(5,5),1.) for a in raw]
        for how in ('gdis','visual'):
            merged,_,_=merge(raw,pack,doses,cam,pose,how,gray);a,_,_=full_video(merged,cam,p30,g,200,bank);outputs[how]=score(a,target)
    else:
        d0=io.read(P/'scores'/ride/(key+'.json'))['results']
        for k,m in [('gdis','200-equal-gdis'),('visual','200-equal-visual')]:outputs[k]=d0[m]
    io.write(out,dict(results=outputs,selected_short=sel.tolist(),causal_predicted_px=fvec.tolist()))
def lane_eval(args):
    i,ride,group=args;io.bind(i);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    d,r=io.info(ride);bank=pm.nn.weights(841135,['motion']);prior=io.read(OLD/'prior.json')
    plan=io.read(S/'assignments.json') if group=='fresh' else io.read(P/'design.json')[ride]
    for w in plan[i::4]:evaluate(ride,w,group,d,r,bank,prior)
def summarize(group):
    rows=[];n=0;fr=0
    for f in sorted((S/'outputs'/group).glob('*json')):
        d=io.read(f);rows.append((int(f.stem.split('-')[0]),d['results']));n+=sum(d['selected_short'][4:]);fr+=8
    refs={k:[k] for k in ('short','long','long_gyro','adaptive','visual')};refs['best_static_per_frame']=['short','long','long_gyro'];refs['best_with_adaptive']=['short','long','long_gyro','adaptive']
    out={k:{m:contrast(rows,'gdis',a,m) for m in ('all','dark','bright')} for k,a in refs.items()}
    io.write(S/(group+'.json'),dict(n=fr,selected_short=n,contrasts=out))
    print(group,n,fr,[(k,np.round(v['all']['delta'],3).tolist()) for k,v in out.items()],flush=True)
if __name__=='__main__' and sys.argv[1]=='evaluate':
    for ride,group in [('short','train'),('long','reopened'),('long','fresh')]:
        with ProcessPoolExecutor(4) as q:list(q.map(lane_eval,[(i,ride,group) for i in range(4)]))
        summarize(group)
