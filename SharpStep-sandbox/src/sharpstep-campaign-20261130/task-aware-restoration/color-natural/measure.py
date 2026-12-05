import hashlib,json,os,sys,tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
import matplotlib
from skimage import data
from scipy.stats import t
from wave import wavelet,check
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'color-confirm'))
from portable import restore_color,filter_rgb
from portable.preserve_photon_luminance import preserve_photon_luminance
ROOT=HERE.parents[3]
CACHE=ROOT/'cache/grandtour-exposure'
CAMS=sorted(p.parent.name for p in CACHE.glob('*/hdr_frames.tar'))
PHOTOS=('astronaut','chelsea','coffee','rocket','hubble_deep_field','retina','immunohistochemistry','grace_hopper')
BUDGETS=(625,2500,10000);CORES=(10,12,14)
u=np.arange(256,dtype='f8')/255
LINEAR=np.where(u<=.04045,u/12.92,((u+.055)/1.055)**2.4)
def as8(x):return np.rint(np.clip(x,0,1)*255).astype('u1')
def target(x):
    h,w=x.shape[:2]
    if h*16>w*9:
        nh=w*9//16;top=(h-nh)//2;x=x[top:top+nh]
    else:
        nw=h*16//9;left=(w-nw)//2;x=x[:,left:left+nw]
    return as8(cv2.resize(LINEAR[x],(384,216),interpolation=cv2.INTER_AREA))
def methods(x,budget):
    p=filter_rgb(x,budget*8./20.,20.)
    q=wavelet(p)
    return dict(noisy=x,photon=p,bilateral=cv2.bilateralFilter(p,7,12.,1.6,borderType=cv2.BORDER_REFLECT_101),
                proposed=restore_color(p),wave_raw=wavelet(x),wave_photon=q,
                wave_photon_exact=preserve_photon_luminance(q,p),
                median_photon_exact=preserve_photon_luminance(cv2.medianBlur(p,3),p))
def images(tag):
    if tag in PHOTOS:
        if tag=='grace_hopper':
            p=Path(matplotlib.get_data_path())/'sample_data/grace_hopper.jpg';x=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
        else:x=getattr(data,tag)()
        yield 0,x
    else:
        with tarfile.open(CACHE/tag/'hdr_frames.tar') as f:
            for i in (139,239,339,439,539,639):
                payload=np.frombuffer(f.extractfile(f'hdr_front/{i:06}.jpeg').read(),'u1')
                yield i,cv2.cvtColor(cv2.imdecode(payload,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
def mse_psnr(e,mask=None):
    arr=e if mask is None else e[mask]
    if not arr.size:return None
    return float(10*np.log10(65025/max(1e-12,arr.mean())))
def run_one(tag):
    index=(*PHOTOS,*CAMS).index(tag);rows=[]
    for fid,im in images(tag):
        clean=target(im);ray=clean.astype('f8')/255
        grade=cv2.cvtColor(clean,cv2.COLOR_RGB2GRAY).astype('f4');gx=cv2.Sobel(grade,-1,1,0,scale=.125);gy=cv2.Sobel(grade,-1,0,1,scale=.125)
        textured=np.hypot(gx,gy)>=12
        chroma=clean.max(axis=2).astype('i2')-clean.min(axis=2)>=16
        for b in BUDGETS:
            for j in range(4):
                rng=np.random.default_rng([43811517,index,fid,b,j])
                noisy=as8((rng.poisson(ray*b)+rng.normal(0,3,ray.shape))/b)
                pred=methods(noisy,b);vals={}
                np.testing.assert_array_equal(cv2.cvtColor(pred['proposed'],cv2.COLOR_RGB2GRAY),cv2.cvtColor(pred['photon'],cv2.COLOR_RGB2GRAY))
                for k,v in pred.items():
                    err=np.square(v.astype('i4')-clean)
                    vals[k]=dict(psnr=mse_psnr(err),crop=mse_psnr(err[8:-8,8:-8]),sse=int(err.sum(dtype='i8')),
                                 texture=mse_psnr(err,textured),chroma=mse_psnr(err,chroma))
                rows.append(dict(frame=fid,budget=b,noise=j,sharp_sha=hashlib.sha256(clean.tobytes()).hexdigest(),methods=vals))
    (HERE/'rows'/f'{tag}.json').write_text(json.dumps(rows,indent=1)+'\n')
    print(tag,flush=True)
def stereo():
    l,r,d=data.stereo_motorcycle();h,w=d.shape
    left,right=as8(LINEAR[l]),as8(LINEAR[r]);y,x=np.indices(d.shape,dtype='f4');xr=x-np.where(np.isfinite(d),d,0)
    finite=np.isfinite(d)&(xr>=1)&(xr<w-2)
    filled=np.where(np.isfinite(d),d,1e4).astype('f4');kernel=np.ones((3,3),'u1')
    stable=finite&((cv2.dilate(filled,kernel)-cv2.erode(filled,kernel))<=1.)
    outputs=methods(left,2500);summary={}
    for maskname,mask in [('all',finite),('stable',stable)]:
        summary[maskname]={}
        for mode,flag in [('nearest',cv2.INTER_NEAREST),('bilinear',cv2.INTER_LINEAR)]:
            other=cv2.remap(right,xr,y,flag)
            summary[maskname][mode]=dict(n=int(mask.sum()),psnr={k:mse_psnr(np.square(v.astype('i4')-other),mask) for k,v in outputs.items()})
    (HERE/'stereo.json').write_text(json.dumps(summary,indent=1)+'\n')
def ci(x):
    x=np.asarray(x);mu=float(x.mean());d=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return dict(mean=mu,lo=mu-d,hi=mu+d,positive=int((x>0).sum()),n=len(x))
def assess():
    sources={g:json.loads((HERE/'rows'/f'{g}.json').read_text()) for g in (*PHOTOS,*CAMS)}
    result={}
    for group,keys in [('photographs',PHOTOS),('real_robot_scenes',CAMS)]:
        out={}
        for b in BUDGETS:
            scene={};image_fraction={}
            for k in keys:
                rr=[r for r in sources[k] if r['budget']==b];meth=rr[0]['methods']
                scene[k]={m:{q:float(np.mean([r['methods'][m][q] for r in rr if r['methods'][m][q] is not None])) for q in ('psnr','crop','texture','chroma')} for m in meth}
                for m in meth:
                    scene[k][m]['pooled']=float(10*np.log10(65025*len(rr)*216*384*3/sum(r['methods'][m]['sse'] for r in rr)))
                image_fraction[k]=float(np.mean([r['methods']['proposed']['psnr']>r['methods']['photon']['psnr'] for r in rr]))
            compare={m:{q:ci([s['proposed'][q]-s[m][q] for s in scene.values()]) for q in ('psnr','crop','pooled','texture','chroma')} for m in meth if m!='proposed'}
            out[b]=dict(candidate_minus=compare,scenes=scene,positive_replication_fraction=image_fraction)
        result[group]=out
    (HERE/'results.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
def lane(j):
    os.sched_setaffinity(0,{CORES[j]});cv2.setNumThreads(1)
    for g in [*PHOTOS,*CAMS][j::3]:run_one(g)
if __name__=='__main__':
    check()
    if sys.argv[1]=='run':
        with ProcessPoolExecutor(3) as p:list(p.map(lane,range(3)))
    elif sys.argv[1]=='stereo':stereo()
    else:assess()
