from windows import *
from landmarks import stereo,choose,cycle,rigid,backward
from time import perf_counter
def prep_cached(now,old,past_stereo,rig):
    z=stereo(now,rig);probe,donor=choose(z);X=np.array([z['xyz'][i] for i in probe],'f8').reshape(-1,3)
    uv=z['x'][probe].astype('f8');motion=rigid(z,past_stereo,cycle(z,past_stereo),donor,rig['K'][0]);last,ok=backward(now[0],old,uv)
    return dict(uv=uv,xyz=X,probes=probe,old=last,good=ok,motion=motion)
def one(p,w,rig,d,e,m):
    t=w['t'][2];T=w['clock'];cut=T-.0025;b=visual_context(p,w,rig,d,cut);K=rig['K'][0]
    if m=='hold':return b['uv']
    if m=='cv':return b['uv']+b['flow']*.05/b['dt']
    f=feats(d,np.array([T]));angle=exact(d,np.array([t]),50,cut)[0];co=e.selection['50']['coeff']
    if m=='angular_sensor':return optic(b,K,angle+predict(e.ang[50,'sensor'],designmat(f,'sensor'))[0],50,*co)
    a=m[5:];fv={**f,'x':np.column_stack([f['x'],b['visual'][None]])}
    return optic(b,K,angle,50,*co,corr=predict(e.direct[50,a],designmat(fv,a))[0])
def main():
    os.sched_setaffinity(0,{22});cv2.setNumThreads(1)
    ws=[w for w in read(HERE/'design.json')['windows'] if w['split']=='test'];f=read(HERE/'FROZEN.json');r=f['radius'];cor=f['baseline'];d,_=source_data();_,rig=rigdata();arch=archive();engine=models()[0]
    sel=[]
    for b in range(12):
        z=[w for w in ws if w['block']==b]
        sel += [z[i] for i in (0,len(z)//2,-1)]
    timings={};errmax=0.;alltimes=[];cores=os.sched_getaffinity(0)
    for k,w in enumerate([sel[0]]+sel):
        im=images(w,arch);past_stereo=stereo(im[1],rig)
        t0=perf_counter();p=prep_cached(im[2],im[1][0],past_stereo,rig);common=1000*(perf_counter()-t0);A={}
        methods=list(dict.fromkeys([cor,'base_sensor','base_current']))
        for idx in np.random.default_rng(k+123).permutation(len(methods)):
            h=methods[idx];t0=perf_counter();A[h]=one(p,w,rig,d,engine,h);cost=1000*(perf_counter()-t0)
            if k:timings.setdefault('early_'+h,[]).append(common+cost)
        with np.load(HERE/'records/test'/f"{w['j']}.npz") as z:
            for a,x in A.items():
                if len(x):errmax=max(errmax,float(abs(x-z['init_'+a]).max()))
        methods=[('ncc_current',r,'base_current'),('ncc_sensor',r,cor),('ncc_wide',12,cor),('lk_any',None,None),('lk_init',None,cor)]
        one_window={}
        for rep in range(3):
            for idx in np.random.default_rng(1400+k*3+rep).permutation(len(methods)):
                name,rad,m=methods[idx];a,b=im[2][0],im[3][0];uv=p['uv'];t0=perf_counter()
                if rad is None:lk(a,b,uv,A[m] if m else None)
                else:ncc(a,b,uv,A[m],rad)
                ms=1000*(perf_counter()-t0);one_window.setdefault(name,[]).append(ms)
        if k:
            for name,val in one_window.items():timings.setdefault(name,[]).append(float(np.median(val)))
            alltimes.append(dict(j=w['j'],n=len(p['uv']),common_ms=common,load=os.getloadavg()[0]))
    assert errmax<2e-6
    for name,pred in [('ncc_current','base_current'),('ncc_sensor',cor),('ncc_wide',cor),('lk_init',cor)]:
        timings['after_50_'+name]=(np.maximum(0,np.array(timings['early_'+pred])-50)+timings[name]).tolist()
    vals={k:dict(p50=float(np.median(v)),p95=float(np.quantile(v,.95)),n=len(v),over50=int(np.sum(np.array(v)>50))) for k,v in timings.items()}
    write(HERE/'timing.json',dict(raw_ms=timings,summary_ms=vals,windows=alltimes,core=sorted(cores),threads=1,max_forecast_discrepancy_px480=errmax))
if __name__=='__main__':main()
