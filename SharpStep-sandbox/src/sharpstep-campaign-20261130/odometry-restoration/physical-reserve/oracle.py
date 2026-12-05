"""Quadratic losses suffice to cross-fit a convex oracle on a different physical-noise realization."""
from pathlib import Path
import numpy as np,cv2,sys,time,json,os
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent
OLD=P.parent/'physical-transfer';sys.path.insert(0,str(OLD))
import physical_io as io
SCALES=('window','frame',32,16,8)
def stats(a,y):
    # Per-pixel channel-summed SSE at gyro reference, slopes for two residuals and Gram matrix.
    x=a.astype('f4');err=x[0]-y;u=x[1]-x[0];v=x[2]-x[0]
    dot=lambda a,b:np.einsum('thwc,thwc->thw',a,b)
    return np.stack((dot(err,err),dot(err,u),dot(err,v),dot(u,u),dot(u,v),dot(v,v),np.ones(err.shape[:-1],'f4')),axis=3)
def pool(s,scale):
    if scale=='window':return s.sum((0,1,2),keepdims=True,dtype='f8')
    if scale=='frame':return s.sum((1,2),keepdims=True,dtype='f8')
    return np.add.reduceat(np.add.reduceat(s,np.arange(0,s.shape[1],scale),axis=1,dtype='f8'),np.arange(0,s.shape[2],scale),axis=2,dtype='f8')
def loss(s,w):
    a,b=w[...,0],w[...,1];base,au,av,uu,uv,vv,n=np.moveaxis(s,-1,0)
    return np.maximum(base+2*(au*a+av*b)+a*a*uu+2*a*b*uv+b*b*vv,1e-10)
def weights(s,hard=False):
    base,au,av,uu,uv,vv,n=np.moveaxis(s,-1,0);zero=np.zeros_like(base)
    if hard:
        ok=np.argmin(np.stack((base,base+2*au+uu,base+2*av+vv)) ,axis=0)
        return np.stack((ok==1,ok==2),axis=-1).astype('f4')
    wa=np.clip(-au/np.maximum(uu,1e-9),0,1);wb=np.clip(-av/np.maximum(vv,1e-9),0,1)
    wc=np.clip(-(av-au+uv-uu)/np.maximum(uu+vv-2*uv,1e-9),0,1)
    det=uu*vv-uv*uv;z=np.maximum(det,1e-9)
    u=(uv*av-vv*au)/z;v=(uv*au-uu*av)/z
    vals=np.stack((np.stack((wa,zero),-1),np.stack((zero,wb),-1),np.stack((1-wc,wc),-1),np.stack((u,v),-1)),axis=0)
    ls=np.stack([loss(s,w) for w in vals]);ls[-1]=np.where((det<=1e-9)|(u<0)|(v<0)|(u+v>1),np.inf,ls[-1])
    idx=np.argmin(ls,axis=0);return np.take_along_axis(vals,idx[None,...,None],axis=0)[0].astype('f4')
def measures(full,w,scale):
    # A window oracle uses one coefficient broadcast to 12 separate frame denominators.
    q=full[...,0];n=full[...,-1];actual=loss(full,w)
    summed=lambda x:x.sum((1,2))
    clean=summed(q);chosen=summed(np.where(n>0,actual,0));valid=summed(n)>0
    if not valid.any():return dict(db=None,sse=0.,base=0.,n=0,frames=0,above=0,regions=0,regions_above=0)
    gain=10*np.log10(np.maximum(clean[valid],1e-9)/np.maximum(chosen[valid],1e-9))
    tile=(n>=16);good=tile&(10*np.log10(np.maximum(q,1e-9)/np.maximum(actual,1e-9))>.20)
    return dict(db=gain.mean(),sse=chosen[valid].sum(),base=clean[valid].sum(),n=summed(n)[valid].sum(),
                frames=int(valid.sum()),above=int((gain>.20).sum()),regions=int(tile.sum()),regions_above=int(good.sum()))
def masks(z):
    inv=z['clean_inverse100'];seen=z['right_visible'];near1=seen&(inv>100);near3=seen&(inv>100/3)
    # This is a conservative recognisable appearance, not an external depth annotation.
    ims=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in z['proxy']];t,h,w=near1.shape
    y,x=np.indices((h,w),dtype='f4');grid=np.stack((x,y),axis=2);new=np.zeros_like(near1);components=0
    for j in range(1,t-1):
        m=[]
        for k in (j-1,j+1):
            flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST).calc(ims[j],ims[k],None)
            m.append(cv2.remap(near1[k].astype('u1'),grid+flow,None,cv2.INTER_NEAREST)>0)
        mask=near1[j]&~m[0]&m[1];num,lab,stat,_=cv2.connectedComponentsWithStats(mask.astype('u1'))
        if num>1:
            ok=np.where(stat[1:,cv2.CC_STAT_AREA]>=16)[0]+1;new[j]=np.isin(lab,ok);components+=len(ok)
    return dict(all=np.ones_like(seen),visible=seen,rejected=~seen,near1=near1,near3=near3,new_near1=new),components
def scan(path,phase):
    view=path.parent.name;ride=path.parent.parent.name;dest=P/phase/ride/view/(path.stem+'.json')
    if dest.exists():return
    with np.load(path) as z:arr=[stats(z[f'p{i}'],z['proxy']) for i in (0,1)];reg,comp=masks(z)
    osizes={k:int(m.sum()) for k,m in reg.items()};results={}
    for scale in SCALES:
        # For a single global best apply same across all frames of this one window.
        pick=scale;measure='frame' if scale=='window' else scale
        unmasked=[pool(a,pick) for a in arr];wa=[weights(x) for x in unmasked];ha=[weights(x,True) for x in unmasked]
        key=str(scale);r={};results[key]=r
        for region,mask in reg.items():
            moment=[pool(a*mask[...,None],measure) for a in arr] if region!='all' else [pool(a,measure) for a in arr]
            inside=moment if pick!='window' else [v.sum(0,keepdims=True) for v in moment]
            loc=[weights(v) for v in inside];hard=[weights(v,True) for v in inside]
            choices={'same':[measures(moment[i],loc[i],scale) for i in (0,1)],
                     'cross':[measures(moment[i],loc[1-i],scale) for i in (0,1)],
                     'hard_cross':[measures(moment[i],hard[1-i],scale) for i in (0,1)]}
            if region in ('visible','rejected','near1','near3'):
                choices['cross_all_training']=[measures(moment[i],wa[1-i],scale) for i in (0,1)]
            r[region]=choices
    io.write(dest,dict(pixels=osizes,new_components=comp,results=results,global_sufficient=[pool(a,'window').ravel().tolist() for a in arr]))
def lane(i):
    io.bind(i)
    for view in ('central','full'):
        for ride in ('short','long'):
            for w in io.read(OLD/'design.json')[ride][i::4]:
                path=P/'cache'/ride/view/f"{w['block']}-{w['window']}.npz"
                while not path.exists():time.sleep(.4)
                scan(path,'scores')
            print(i,ride,view,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as workers:list(workers.map(lane,range(4)))
