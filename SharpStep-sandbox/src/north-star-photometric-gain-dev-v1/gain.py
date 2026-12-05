"""Only history in prepare. Electron counts and simulator illumination enter the converter, never a working decision."""
import numpy as np
class Controller:
    def __init__(self,device,shutter,target,frozen,model):
        self.device=device;self.shutter=shutter;self.target=target;self.history=[];self.head=frozen.Policy(model)
    def prepare(self,i,center):
        lock=float(np.floor((center-.020)*200+1e-8)/200)
        ms,shutter_trace=self.head.prepare(i,center) if self.shutter=='L' else (8,None)
        white=None;source=None
        if i>=2:
            source=self.history[i-2];assert source['id']==i-2 and source['ready']<=lock+1e-8
        if self.device=='fixed':white=1000.
        elif self.device=='auto':
            q=1000.
            if source is not None:
                rat=float(np.clip(source['q90']/self.target,.25,4))
                if source['saturated_g']>=.10:rat=4.
                elif source['black_g']>=.90:rat=.25
                q=float(np.clip(source['white']*8/source['ms']*rat,32,8192))
            white=min(16383.,q*ms/8)
        return ms,white,dict(lock=lock,common_source=None if source is None else source['id'],shutter_trace=shutter_trace,shutter_changed=self.shutter=='L')
    def accept(self,i,c,ms,white,log,raw):
        self.head.accept(i,c,ms,log)
        g=raw[:,:,1];hist=np.bincount(g.ravel(),minlength=256);cs=hist.cumsum()
        # np.quantile default linear interpolation at .90 including rare fractional ranks.
        p=.90*(g.size-1);lo=int(p);qlo=np.searchsorted(cs,lo,side='right');qhi=np.searchsorted(cs,min(g.size-1,lo+1),side='right')
        q90=float(qlo+(p-lo)*(qhi-qlo))
        row=dict(id=i,white=None if self.device=='ideal' else white,ms=ms,estimate=float(np.exp(log)),q90=q90,saturated_g=float(hist[-1]/g.size),black_g=float(hist[:3].sum()/g.size),ready=self.head.history[-1][3])
        self.history.append(row);return row
def sensor_counts(linear,seed,i,ms,levels):
    dose=float(levels.mean())*ms/8
    shot=np.empty(linear.shape,'i8');read=np.empty_like(linear)
    for tile in range(6):
        sl=slice(tile*36,(tile+1)*36);key=[289612,seed,i,40175391,ms,tile]
        read[sl]=np.random.default_rng(np.random.SeedSequence([*key,0])).normal(0,3,linear[sl].shape)
        shot[sl]=np.random.default_rng(np.random.SeedSequence([*key,1])).poisson(dose*linear[sl])
    return shot,read,dose
def convert(shot,read,dose,white):
    if white is None:
        v=shot+read;white=dose
    else:
        v=np.clip(np.minimum(shot,16383)+read,0.,16383.)
    return np.rint(np.clip(v/white,0.,1.)*255).astype('u1')
