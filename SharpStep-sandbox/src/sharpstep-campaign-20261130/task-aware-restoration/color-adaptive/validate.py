from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib,os,sys,json,time
import cv2
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent
from portable import filter_rgb,restore_color,from_photon,restore_rgb,preserve_photon_luminance
sys.path.insert(0,str(HERE.parent/'color-natural'))
from wave import wavelet
# Load only development scene utilities, not a previous candidate.
from measure import as8,target
sys.path.insert(0,str(HERE.parent/'color-confirm'))
from color import nlm,chroma_nlm
CORES=(10,12,14);BUDGETS=(625,1250,2500,5000,10000,20000)
def get_targets(group,src):
    if group=='photographs':
        im=cv2.imread(src,cv2.IMREAD_COLOR);yield target(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));return
    hdr=cv2.cvtColor(cv2.imread(src,cv2.IMREAD_ANYCOLOR|cv2.IMREAD_ANYDEPTH),cv2.COLOR_BGR2RGB)
    assert hdr.ndim==3 and hdr.dtype=='f4' and np.isfinite(hdr).all()
    h,w=hdr.shape[:2];lum=hdr@np.array([.2126,.7152,.0722],'f4');scale=.8/np.quantile(lum[lum>0],.9)
    yy,xx=np.indices((216,384),'f4');f=192/np.tan(np.deg2rad(37.5));x=(xx-191.5)/f;y=(107.5-yy)/f
    elevation=np.arctan2(y,np.sqrt(x*x+1));v=(.5-elevation/np.pi)*h-.5
    for angle in (0.,90.,180.,270.):
        theta=np.arctan2(x,1.)+np.deg2rad(angle)
        u=((theta/(2*np.pi)+.5)*w-.5)%w
        view=cv2.remap(hdr,u.astype('f4'),v.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        yield as8(view*scale)
def pred(x,b):
    p=filter_rgb(x,b*8/20,20);wr=wavelet(x);wp=wavelet(p);n=nlm(x)
    return dict(noisy=x,photon=p,fixed=restore_color(p),adaptive=from_photon(p,b),
                light_only=from_photon(p,b,False),bilateral=cv2.bilateralFilter(p,7,12.,1.6,borderType=cv2.BORDER_REFLECT_101),
                wave_raw=wr,wave_photon=wp,wave_exact=preserve_photon_luminance(wp,p),nlm_raw=n,nlm_ab_exact=chroma_nlm(p))
def process(group,tag,path,idx):
    rows=[]
    for view,y in enumerate(get_targets(group,path)):
        intensity=y.astype('f8')/255
        for b in BUDGETS:
            for rep in range(4):
                rng=np.random.default_rng([11984923,idx,view,b,rep])
                x=as8((rng.poisson(intensity*b)+rng.normal(0,3,intensity.shape))/b)
                m=pred(x,b);p=m['photon'];a=m['adaptive'];np.testing.assert_array_equal(cv2.cvtColor(p,cv2.COLOR_RGB2GRAY),cv2.cvtColor(a,cv2.COLOR_RGB2GRAY))
                if b>=10000:np.testing.assert_array_equal(p,a)
                vals={}
                for k,z in m.items():
                    err=np.square(z.astype('i4')-y);vals[k]=dict(psnr=float(10*np.log10(65025/max(1e-12,err.mean()))),
                       crop8=float(10*np.log10(65025/max(1e-12,err[8:-8,8:-8].mean()))),sse=int(err.sum(dtype='i8')))
                rows.append(dict(view=view,budget=b,rep=rep,target_sha=hashlib.sha256(y.tobytes()).hexdigest(),
                     changed=float(np.any(p!=a,axis=2).mean()),methods=vals))
    (HERE/'rows'/f'{tag}.json').write_text(json.dumps(rows,indent=1)+'\n');print(tag,flush=True)
def go(ix):
    os.sched_setaffinity(0,{CORES[ix]});cv2.setNumThreads(1)
    design=json.loads((HERE/'design.json').read_text());sources=[(g,k,v) for g in ('hdr','photographs') for k,v in design[g].items()]
    for idx in range(ix,len(sources),3):process(*sources[idx],idx)
def ci(vals,alpha=.05):
    x=np.array(vals);m=float(x.mean());p=float(x.std(ddof=1)*t.ppf(1-alpha/2,len(x)-1)/np.sqrt(len(x)))
    return dict(mean=m,lo=m-p,hi=m+p,positive=int((x>0).sum()),n=len(x))
def analyze():
    design=json.loads((HERE/'design.json').read_text());out={}
    for group in ('hdr','photographs'):
        out[group]={}
        for b in BUDGETS:
            by={}
            for name in design[group]:
                allrows=json.loads((HERE/'rows'/f'{name}.json').read_text());rows=[r for r in allrows if r['budget']==b]
                assert len(rows)==(16 if group=='hdr' else 4)
                methods=rows[0]['methods'];v={}
                for k in methods:
                    v[k]={q:float(np.mean([r['methods'][k][q] for r in rows])) for q in ('psnr','crop8')}
                    v[k]['pooled']=float(10*np.log10(65025*216*384*3*len(rows)/sum(r['methods'][k]['sse'] for r in rows)))
                v['changed']=float(np.mean([r['changed'] for r in rows]));by[name]=v
            compare={m:{q:ci([v['adaptive'][q]-v[m][q] for v in by.values()]) for q in ('psnr','crop8','pooled')} for m in methods if m!='adaptive'}
            local=ci([v['adaptive']['psnr']-v['light_only']['psnr'] for v in by.values()],.025)
            out[group][b]=dict(candidate_minus=compare,local_vs_budget_adjusted=local,sources=by)
    (HERE/'results.json').write_text(json.dumps(out,indent=1)+'\n')
def benchmark():
    os.sched_setaffinity(0,{14});cv2.setNumThreads(1)
    rng=np.random.default_rng(173619);shape=(216,384,3)
    ims=[]
    for k in range(41,51):
        with np.load(HERE.parent/'landmark-policy/images'/f'{k}-38.npz') as z:ims.extend(z['noisy'][::2])
    clocks={};budgets=(625,2500,10000)
    for b in budgets:
        for x in ims[:6]:restore_rgb(x,b*8/20,20)
    for b in budgets:
        timing=[]
        for j in rng.permutation(len(ims)):
            tick=time.perf_counter_ns();out=restore_rgb(ims[j],b*8/20,20);timing.append((time.perf_counter_ns()-tick)/1e6)
            assert out.shape==shape
        clocks[b]=dict(p50=float(np.percentile(timing,50)),p95=float(np.percentile(timing,95)),ms=timing,n=len(timing))
    (HERE/'cpu.json').write_text(json.dumps(clocks,indent=1)+'\n')
if __name__=='__main__':
    assert (HERE/'FROZEN.json').is_file()
    if sys.argv[1]=='run':
        with ProcessPoolExecutor(3) as p:list(p.map(go,range(3)))
    elif sys.argv[1]=='assess':analyze()
    else:benchmark()
