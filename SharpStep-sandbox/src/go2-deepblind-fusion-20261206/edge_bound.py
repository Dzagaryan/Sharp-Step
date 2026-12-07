"""Certify a ceiling for any signed coefficients shared by known pixel classes, including final clipping and rounding."""
import numpy as np
import torch
import torch.nn.functional as F
from choice_cohorts import EVENTS,mapping
from convergence_validation import compare
from data import read
from edge_groups import GROUPS,sharpsolve
from edge_study import Dataset,ROOT,RECIPES
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE,save_json,write_rows

EPS=.501


def knees(lo,hi,y):
    a=(y-EPS).clamp_min(0);b=(y+EPS).clamp_max(255)
    left=lo.clamp_max(0)
    lt=left+(left.square()-2*a*left).sqrt()
    right=(hi-255).clamp_min(0)
    rt=255+right-(right.square()+2*(255-b)*right).sqrt()
    return a,b,lt,rt


def envelope(x,limits):
    a,b,lt,rt=limits
    c=x.clamp(min=lt,max=rt)
    left=(a-c).clamp_min(0);right=(c-b).clamp_min(0)
    deriv=2*(right-left)
    return left.square()+right.square()+deriv*(x-c),deriv


def verify_scalar():
    rng=np.random.default_rng(59126)
    n=200000
    lo=torch.from_numpy(rng.uniform(-350,230,n));hi=lo+torch.from_numpy(rng.uniform(1,600,n))
    y=torch.from_numpy(rng.integers(0,256,n)).double()
    x=lo+(hi-lo)*torch.from_numpy(rng.random(n));z=lo+(hi-lo)*torch.from_numpy(rng.random(n))
    lim=knees(lo,hi,y);v,g=envelope(x,lim);other,_=envelope(z,lim)
    exact=(z.clamp(0,255).round()-y).square()
    if (v+g*(z-x)>other+1e-8).any() or (other>exact+1e-8).any():raise ValueError('Scalar supporting inequality')
    return n


def bound(batch,img,grouped):
    a=img['anchor'].double();y=img['truth'].double();d=img['residuals'].double()*255
    zeros=torch.zeros_like(a);smallest=d.amin(1);largest=d.amax(1)
    lo=a+torch.minimum(zeros,torch.minimum(-2*largest,3*smallest))
    hi=a+torch.maximum(zeros,torch.maximum(-2*smallest,3*largest))
    lim=knees(lo,hi,y)
    b,_,h,w=a.shape
    coeff=sharpsolve(batch,grouped).double()
    if grouped:
        groups=img['groups'].long()
        mask=F.one_hot(groups,GROUPS).permute(0,3,1,2).reshape(b,GROUPS,-1).double()
    else:
        coeff=coeff[:,:1];groups=torch.zeros_like(img['groups'],dtype=torch.long)
        mask=torch.ones(b,1,h*w,device=a.device,dtype=torch.float64)
    # Compute the curvature using the actual float32 vertices promoted to float64.
    # These are the vertices used by the final working render.
    best=torch.zeros(b,mask.shape[1],device=a.device,dtype=torch.float64)
    vertices=torch.cat((torch.zeros(1,4,device=a.device),-2*torch.eye(4,device=a.device),3*torch.eye(4,device=a.device))).double()
    gram=batch['gram'].double()
    if not grouped:gram=gram.sum(1,keepdim=True)
    for step in range(13):
        onpixels=coeff.gather(1,groups.flatten(1)[:,:,None].expand(-1,-1,4)).transpose(1,2).reshape(b,4,h,w)
        x=a+(onpixels[:,:,None]*d).sum(1)
        val,deriv=envelope(x,lim)
        f=(mask@val.mean(1).reshape(b,-1,1))[:,:,0]/(h*w)
        contributions=(deriv[:,None]*d).mean(2).flatten(2).transpose(1,2)
        grad=(mask@contributions)/(h*w)
        v=vertices[(grad@vertices.T).argmin(2)]
        direction=v-coeff
        improvement=-(grad*direction).sum(2)
        best=torch.maximum(best,f-improvement.clamp_min(0)-1.e-8)
        if step==12:break
        curve=(direction*(gram@direction[:,:,:,None])[:,:,:,0]).sum(2).clamp_min(1.e-16)
        rate=(improvement/(2*curve)).clamp(0,1)
        coeff+=rate[:,:,None]*direction
    return best.sum(1).tolist()


@torch.inference_mode()
def main():
    configure();n=verify_scalar()
    lock={str(p.relative_to(HERE)):digest(p) for p in (HERE/'edge_bound.py',ROOT/'bound-protocol.txt',ROOT/'oracle-gains.csv')}
    record=ROOT/'bound-registration.json'
    if record.is_file() and read(record)!=lock:raise ValueError('Refined bound protocol changed')
    save_json(record,lock)
    val=Dataset('validation')
    previous={k:mapping(rows(ROOT/'oracle'/(k+'.csv')),'mse') for k in RECIPES}
    out=[]
    for start in range(0,len(val.meta),3):
        sl=slice(start,min(start+3,len(val.meta)));meta=val.meta[sl]
        batch=val.packet(sl,'cuda',('gram','target'))
        img=val.packet(sl,'cuda',('anchor','residuals','truth','groups'))
        base=(img['anchor'].double()-img['truth']).square().mean((1,2,3)).tolist()
        estimates={k:bound(batch,img,k=='edge_coeff') for k in RECIPES}
        for i,r in enumerate(meta):
            key=(r['family'],r['route'],r['frame'])
            if any(estimates[k][i]>previous[k][key]+1.e-8 for k in RECIPES):raise ValueError(('Invalid feasible ordering',key))
            out.append(dict(family=key[0],route=key[1],frame=key[2],anchor_mse=base[i],**{k:v[i] for k,v in estimates.items()}))
        if start%180==0:print(start+len(meta),flush=True)
    groups={(r['route'],r['frame']):r for r in rows(HERE/'groups/maneuvers-development.csv')}
    effects=[]
    for cohort in ('strong',*EVENTS):
        sub=[r for r in out if int(groups[r['route'],r['frame']][cohort])]
        for recipe in RECIPES:
            effects.append(dict(cohort=cohort,recipe=recipe,**compare(mapping(sub,'anchor_mse'),mapping(sub,recipe))))
    write_rows(ROOT/'bound-frames.csv',out);write_rows(ROOT/'bound-gains.csv',effects)
    save_json(ROOT/'bound-check.json',dict(random_scalar_checks=n,frames=len(out),all_lower_than_known_feasible=True,
                                          protects_rgb8_rounding_and_float=True,iterations_per_model=12))


if __name__=='__main__':main()
