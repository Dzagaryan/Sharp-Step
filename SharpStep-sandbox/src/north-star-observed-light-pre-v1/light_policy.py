"""Observable noise measurement and stateful PRE. Only the chosen past exposure supplies an observation."""
import numpy as np

def observe(raw,ms):
    # Non-overlapping green channel 8×8 tiles. Within-tile quadrant means use
    # a distinct, low-pass projection from the signed 2×2 diagonal residual.
    g=raw[:,:,1].astype('f4')
    h,w=g.shape;tiles=g.reshape(h//8,8,w//8,8).transpose(0,2,1,3)
    y=tiles.mean(axis=(2,3))
    quad=tiles.reshape(h//8,w//8,2,4,2,4).mean(axis=(3,5))
    edge=quad.max(axis=(2,3))-quad.min(axis=(2,3))
    allowed=(y>=15)&(y<=235)
    if np.count_nonzero(allowed)<8:allowed=np.ones_like(allowed)
    flat=allowed&(edge<=np.quantile(edge[allowed],.25))
    f=tiles[flat];mean=y[flat]
    detail=(f[:,::2,::2]-f[:,1::2,::2]-f[:,::2,1::2]+f[:,1::2,1::2])*.5
    norm=(detail/np.sqrt(mean.clip(8)[:,None,None])).ravel()
    sig=float(np.median(np.abs(norm-np.median(norm))))/.67448975
    m=float(np.median(mean));v=max(1.e-4,sig*sig*m-1/12)
    ratio=2*v/(m+np.sqrt(m*m+36*v))
    return float(np.log(np.clip(255*8/(ms*max(1.e-9,ratio)),5.,1.e6))),float(g.mean())

def fit(samples):
    # Each record has one sample per historical shutter, fixed TRAIN frames only.
    edges=np.quantile([r[0] for r in samples],[.25,.5,.75])
    base=np.zeros((4,3,2),'f8');motion=np.zeros((4,2,3,2),'f8');oracle=np.zeros((4,3,2),'f8')
    for light,q,bits,label,delta in samples:
        k=int(np.searchsorted(edges,light));target=[delta,*label]
        for j,y in enumerate(target):
            if y is None:continue
            wt=1/(24 if j==0 else 2)
            for v in (base[k,j],oracle[q,j]):v+=wt*np.array([y,1.])
            for b in bits:motion[k,int(b),j]+=wt/3*np.array([y,1.])
    def avg(v):
        prior=v.sum(axis=0);glob=prior[:,0]/np.maximum(prior[:,1],1e-12)
        return np.divide(v[:,:,0],v[:,:,1],out=np.broadcast_to(glob,v[:,:,0].shape).copy(),where=v[:,:,1]>0)
    l=avg(base);o=avg(oracle)
    # Pseudocount is four windows for EPE, four times twelve frames for each PSNR.
    mass=np.array([4,48,48])
    v=(motion[:,:,:,0]+l[:,None,:]*mass)/(motion[:,:,:,1]+mass)
    return dict(edges=edges.tolist(),L=l.tolist(),conditional=v.tolist(),oracle=o.tolist(),counts=base[:,:,1].tolist())

def choose(y):return 8 if y[0]>0 and y[1]>=-.1 and y[2]>=-.1 else 20

class Policy:
    def __init__(self,model):
        self.edges=np.asarray(model['edges']);self.l=model['L'];self.cond=model['conditional'];self.history=[]
    def prepare(self,i,center,bit=None):
        if i<2:return 20,None
        j,estimate,ms,ready=self.history[i-2]
        assert j==i-2 and ready<=center-.02+1e-12
        b=int(np.searchsorted(self.edges,estimate))
        y=self.l[b] if bit is None else self.cond[b][int(bit)]
        return choose(y),[j,ms,estimate,ready,b]
    def accept(self,i,center,ms,seen):
        assert i==len(self.history)
        ready=np.ceil((center+ms/2000)*200-1e-10)/200+.005
        self.history.append((i,seen,ms,float(ready)))
