from concurrent.futures import ProcessPoolExecutor
from scene import *
read=rd
def nonzero():
    rows=[read(D/'dev'/f'{i:04d}'/f'{j}.json') for i in range(1,21) for j in (38,98)]
    return {m:int(1+np.argmax(np.mean([q['curves']['one/'+m][1:] for q in rows],axis=0))) for m in MODES}
def run(args):
    groups,core=args;os.sched_setaffinity(0,{core});cv2.setNumThreads(1);torch.set_num_threads(1)
    net=fx.iv.load_small()['cfa'];root=BASE/'cfa-independent';idx=nonzero()
    for case in groups:
        key=case['clip_id'];inst=make_inst(root,case)
        for start in (38,98):
            target=D/'conditional'/key/f'{start}.json'
            if target.is_file():continue
            raw,ts,lab=fx.unpack(root,key,start,50);linear=fx.iv.corrected(raw);_,aw=fx.iv.stream(to8(linear),50,20)
            guide=aw[...,3:6].copy()
            with torch.inference_mode():base=fx.iv.ev.output(net,aw,50,20,'video')
            blur,*_=fields(inst,ts,20,guide);out={m:[] for m in MODES}
            for j,(im,gt8) in enumerate(zip(base,lab['sharp'])):
                x0=np.ascontiguousarray(im,'f4');err=x0-gt8
                mse=float(np.mean(err*err,dtype=np.float64));ww=weighted(j,j,guide,raw,{},20,50)[None]
                for m in MODES:
                    mat=Map(384,216,blur=blur[m][j]);d=solve([mat],x0,linear[j:j+1],ww);mat.close()
                    fwd=np.mean(d*d,axis=(1,2,3),dtype=np.float64);dot=np.mean(d*err[None],axis=(1,2,3),dtype=np.float64)
                    a=np.clip(-dot/np.maximum(fwd,1e-10),0,1);m2=mse+2*a*dot+a*a*fwd
                    best=int(np.argmin(m2));oracle_gain=float(10*np.log10(mse/m2[best]))
                    ix=idx[m]-1
                    pred=to8(x0+d[ix//3]*SCALES[ix%3]);emp=float(10*np.log10(mse/np.mean((pred.astype('f4')-gt8)**2,dtype=np.float64)))
                    out[m].append([emp,oracle_gain,float(a[best])])
            wr(target,{m:np.mean(v,axis=0).tolist() for m,v in out.items()})
if __name__=='__main__':
    cpus=(1,3,5,7,30,31);cases=rd(BASE/'cfa-independent/design.json')['clips'][20:30]
    with ProcessPoolExecutor(len(cpus)) as pool:list(pool.map(run,[(cases[i::len(cpus)],c) for i,c in enumerate(cpus)]))
    def ci(a):
        boot=np.random.default_rng(411027).integers(0,len(a),(24000,len(a)));return [float(np.mean(a)),*np.quantile(a[boot].mean(1),[.025,.975]).tolist(),int(np.sum(a>0))]
    rr=[[rd(D/'conditional'/f'{i:04d}'/f'{j}.json') for j in (38,98)] for i in range(21,31)]
    va={m:np.array([np.mean([w[m] for w in r],axis=0) for r in rr]) for m in MODES}
    wr(D/'conditional-summary.json',dict(mean={k:v.mean(0).tolist() for k,v in va.items()},nonzero_dev_choice=nonzero(),oracle_upper_improvement=ci(va['oracle'][:,1]),oracle_nonzero_to_visual_nonzero=ci(va['oracle'][:,0]-va['visual'][:,0])))
