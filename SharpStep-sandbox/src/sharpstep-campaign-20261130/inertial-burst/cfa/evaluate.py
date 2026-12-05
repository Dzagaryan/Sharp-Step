from pathlib import Path
import sys,time
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from transport import *
from rawmerge import rawmerge
from live_summary import interval
from collections import defaultdict
DEVNUM=(0,1,2,18,19,20)
def obs_full(im,dose,read_noise,seed):
    rng=np.random.default_rng(seed)
    return np.rint(rng.poisson(dose*im)+rng.normal(0.,read_noise,im.shape)+64).clip(0,4095).astype(np.uint16)
def data_components(ref,im,xy):
    coords=np.round(xy).astype(int);valid=(coords[:,:,0]>=0)&(coords[:,:,0]<W)&(coords[:,:,1]>=0)&(coords[:,:,1]<H)
    iy=coords[:,:,1][valid];ix=coords[:,:,0][valid]
    return [psnr(ref,im),psnr(ref[iy,ix],im[iy,ix]) if len(ix) else None]
def run(lane,n,split):
    choices=read(D/'choices.json') if split=='test' else None
    rawmerge(np.zeros((1,8,8),np.uint16),np.zeros((1,8,8,2),np.float32),.5,50.)
    for k,(sp,peers) in enumerate(cases(HOLD)):
        if k%n!=lane or (k//3 in DEVNUM)!=(split=='dev'):continue
        dst=D/split/(sp['clip_id']+'.json')
        if dst.exists():continue
        c=Case(HOLD,sp,peers);p,r=c.native(np.array(c.centers[0]-5/30));stage=Stage(p,r,sp['scene_seed'])
        imgs,refs,uv=stage.observation(c,None,None,c.centers,.020);q=stage.observation(c,None,None,(c.centers[:,None]+(np.arange(4)-1.5)*.005).ravel(),.005)[0].reshape(4,4,H,W,3);rows=[]
        for i,ct in enumerate(c.centers):
            t=c.data['time_s'];mask=(t<=ct+.010+1e-12)&(t>=ct-.04)
            for dose in [40,200,1000]:
                for seed in range(2):
                    for noise in [3.,3.8]:
                        args=[sp['scene_seed'],i,dose,seed]
                        af=obs_full(imgs[i],dose,noise,np.random.SeedSequence(args+[1]));bf=obs_full(q[i],dose/4,noise,np.random.SeedSequence(args+[2]))
                        for shape in ('rgb','cfa'):
                            if shape=='cfa':
                                au=mosaic(af);bu=np.stack([mosaic(im) for im in bf]);a=decode(au,dose);b=np.stack([decode(im,dose/4) for im in bu])
                            else:a=(af.astype(np.float32)-64)/dose;b=(bf.astype(np.float32)-64)/(dose/4)
                            for m in ['single','imu','fast']:
                                tic=time.perf_counter_ns()
                                maps=[FRA] if m=='single' else measured(t[mask],c.data['imu'][mask,:3],ct) if m=='imu' else warp_mid(b,'fast')
                                mapping=(time.perf_counter_ns()-tic)*1e-6
                                base=a if m=='single' else combine(b,maps)[0]
                                raw_variants=['std']
                                if shape=='cfa' and noise==3.8:
                                    if choices is None:raw_variants+=['r05','r08','r11']
                                    else:raw_variants=list(dict.fromkeys(['std',choices[f'{dose}/{m}'][0]]))
                                for model in raw_variants:
                                    beg=time.perf_counter_ns()
                                    if model=='std':im=base
                                    else:
                                        im=rawmerge(au[None] if m=='single' else bu,np.stack(maps),
                                            {'r05':.5,'r08':.8,'r11':1.1}[model],dose if m=='single' else dose/4.)
                                        ok=np.any([valid(z) for z in maps],axis=0);im[~ok]=base[~ok]
                                    cost=(time.perf_counter_ns()-beg)*1e-6+mapping
                                    if choices is None and shape=='cfa' and noise==3.8:tags=DENOISE
                                    else:
                                        old=read(D.parent/'gate.json')['denoise'][str(dose)][m]
                                        tags=list(dict.fromkeys([old,choices[f'{dose}/{m}'][1]])) if choices is not None and shape=='cfa' and noise==3.8 else [old]
                                    for dn in tags:
                                        rgb=finish(im,dn,dose);v=data_components(refs[i],rgb,uv[i])
                                        rows.append([i,dose,seed,noise,shape,m,model,dn,*v,cost])
        write(dst,dict(family=sp['family'],clip=sp['clip_id'],rows=rows));print(sp['clip_id'],flush=True)
def summary(split):
    files=sorted((D/split).glob('*.json'));assert len(files)==(18 if split=='dev' else 90)
    fam=defaultdict(list);lat=defaultdict(list)
    for f in files:
        r=read(f)
        for i,dose,seed,noise,fmt,m,algo,dn,ps,roi,ms in r['rows']:
            k=dose,noise,fmt,m,algo,dn;fam[k,r['family']].append([ps,roi]);lat[k].append(ms)
    groups=defaultdict(list)
    for (k,f),v in sorted(fam.items()):groups[k].append(np.nanmean(np.array(v,dtype=float),axis=0))
    if split=='dev':
        best={}
        for d in (40,200,1000):
            for m in ('single','imu','fast'):
                ks=[k for k in groups if k[:4]==(d,3.8,'cfa',m)]
                win=max(ks,key=lambda k:np.mean(np.array(groups[k])[:,0]));best[f'{d}/{m}']=win[4:]
        write(D/'choices.json',best)
    choices=read(D/'choices.json');old=read(D.parent/'gate.json')['denoise'];rows=[];fx=[]
    for val in (False,True):
        for d in (40,200,1000):
            for noise in (3.,3.8):
                for fmt in ('rgb','cfa'):
                    if val and (noise!=3.8 or fmt!='cfa'):continue
                    aa={}
                    for m in ('single','imu','fast'):
                        model,dn=choices[f'{d}/{m}'] if val else ('std',old[str(d)][m])
                        key=(d,noise,fmt,m,model,dn);aa[m]=np.array(groups[key]);rows.append(dict(dose=d,read=noise,format=fmt,tuned=int(val),method=m,model=model,denoise=dn,
                            full=np.mean(aa[m][:,0]),target=np.mean(aa[m][:,1]),map_merge95=np.percentile(lat[key],95)))
                    for m in ('imu','fast'):
                        for base in ('single','fast'):
                            for j,metric in enumerate(['full','target']):
                                fx.append(dict(dose=d,read=noise,format=fmt,tuned=int(val),method=m,base=base,metric=metric,**interval(aa[m][:,j]-aa[base][:,j])))
    savecsv(D/(split+'-table.csv'),rows);savecsv(D/(split+'-effects.csv'),fx)
if __name__=='__main__':
    if len(sys.argv)>2:run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
    else:summary(sys.argv[1])
