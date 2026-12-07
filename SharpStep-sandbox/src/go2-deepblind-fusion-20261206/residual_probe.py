"""Estimate recoverable RGB residual within a small explicit image-correction basis."""
import collections
import numpy as np
import torch
import torch.nn.functional as F
from study_data import HERE,PREVIOUS,Inputs,save_json,write_rows
from screen import configure
from fit_study import build_model
from models import field
from physics_model import wiener_image

@torch.inference_mode()
def collect(split,net):
    data=Inputs(split);rows=[];descriptors=[];grams=[];rhs=[];errors=[]
    for n in range(0,len(data.hard),4):
        keys=data.hard[n:n+4]
        args,ref=data.batch([(i,j,0,0) for i,j in keys],"full")
        x,xy,p,s,c=args
        y=net(x,xy,p,torch.zeros_like(s),torch.zeros_like(c),torch.zeros_like(c[:,:,:12])).clamp(0,1)
        inc=field(p,xy,*x.shape[-2:])
        correction=wiener_image(x,inc,x.new_tensor(.045))-y
        smooth=F.avg_pool2d(y,3,1,1,count_include_pad=False)
        wide=F.avg_pool2d(y,7,1,3,count_include_pad=False)
        dx=F.pad(y[:,:,:,2:]-y[:,:,:,:-2],(1,1,0,0),mode="replicate")*.5
        dy=F.pad(y[:,:,2:]-y[:,:,:-2],(0,0,1,1),mode="replicate")*.5
        basis=torch.stack((x-y,y-smooth,smooth-wide,dx,dy,correction),1).flatten(2)*255
        err=(ref-y).flatten(1)*255
        size=err.shape[1]
        grams.extend((basis@basis.transpose(1,2)/size).cpu().numpy())
        rhs.extend(((basis@err[:,:,None])/size).squeeze(2).cpu().numpy())
        errors.extend(err.square().mean(1).cpu().numpy())
        for u,(i,j) in enumerate(keys):
            route=data.routes[i]
            rows.append((route.r["family"],route.r["key"],route.r["ids"][j]))
            visual=torch.cat((x[u].mean((1,2)),x[u].std((1,2)),(x[u]-y[u]).abs().mean((1,2)),
                              inc[u].mean((1,2)),inc[u].std((1,2))))
            descriptors.append([visual.cpu().numpy(),c[u].cpu().numpy().reshape(-1),s[u].cpu().numpy().reshape(-1)])
    return rows,np.asarray(grams,dtype="f8"),np.asarray(rhs,dtype="f8"),np.asarray(errors,dtype="f8"),descriptors

def main():
    configure()
    net=build_model("consistency").cuda().eval()
    src=PREVIOUS/"fits/consistency-B-642501/best.pt"
    net.load_state_dict(torch.load(src,weights_only=True,map_location="cpu"))
    _,G,H,E,X=collect("train",net)
    ids,g,h,e,x=collect("validation",net)
    fam=collections.defaultdict(list);out=[]
    for j,key in enumerate(ids):fam[key[0]].append(j)
    def summary(v):return float(np.mean([np.mean(v[idx]) for idx in fam.values()]))
    rows=[]
    for name,blocks in (("RGB_and_path",[0]),("plus_direct_commands",[0,1]),("plus_direct_sensors",[0,2]),("all",[0,1,2])):
        # Per-modality principal directions chosen only on training, retaining 12 per block.
        pieces=[]; eval_pieces=[]
        for block in blocks:
            z=np.stack([f[block] for f in X]).astype("f8");zv=np.stack([f[block] for f in x]).astype("f8")
            mean=z.mean(0);sd=z.std(0).clip(.01)
            train=((z-mean)/sd).clip(-8,8); val=((zv-mean)/sd).clip(-8,8)
            _,_,vt=np.linalg.svd(train,full_matrices=False)
            pieces.append(train@vt[:12].T);eval_pieces.append(val@vt[:12].T)
        train=np.column_stack([np.ones(len(X)),*pieces]);val=np.column_stack([np.ones(len(x)),*eval_pieces])
        d=train.shape[1];m=H.shape[1]
        normal=np.einsum("ni,nj,nkl->ikjl",train,train,G,optimize=True).reshape(d*m,d*m)
        target=np.einsum("ni,nk->ik",train,H).ravel()
        ridge=len(train)*np.eye(d*m)*2
        w=np.linalg.solve(normal+ridge,target).reshape(d,m)
        coef=(val@w).clip(-2,2)
        mse=e-2*(coef*h).sum(1)+np.einsum("ni,nij,nj->n",coef,g,coef)
        for (f,r,j),v in zip(ids,mse):rows.append(dict(family=f,route=r,frame=j,condition=name,mse=float(v)))
        out.append(dict(model=name,validation_mse=summary(mse)))
    coef=np.linalg.solve(g+np.eye(g.shape[-1])*1e-6,h[:,:,None])[:,:,0]
    best=e-2*(coef*h).sum(1)+np.einsum("ni,nij,nj->n",coef,g,coef)
    out.extend([dict(model="base",validation_mse=summary(e)),dict(model="oracle_coefficients",validation_mse=summary(best))])
    save_json(HERE/"diagnostics/residual-probe.json",dict(train=len(X),validation=len(x),basis=["RGB minus restored","highpass 3","band 3 through 7","horizontal derivative","vertical derivative","regularized inverse minus restored"],metric="unrounded unclipped RGB8 quadratic risk, diagnostic",results=out))
    write_rows(HERE/"diagnostics/residual-probe-frames.csv",rows)
    print(out)
if __name__=="__main__":main()
