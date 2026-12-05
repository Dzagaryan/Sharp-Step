"""Grouped cross-fitting of mask-aware pose predictors with two translation priors."""
from envrun import ROOT, OLD
import numpy as np
import torch
from data import read, baseline
from trajectory import group, network

METHODS=("feature","nominal")
def nominal(c):
    # Five issued body twists from exposure start to close. Relative pose at center.
    v=c[:,[4,3,2,1,0],:3]
    vel=(v[:,1:]+v[:,:-1])*.5
    yaw=np.pad(np.cumsum(.005*vel[:,:,2],axis=1),((0,0),(1,0)))
    angle=(yaw[:,1:]+yaw[:,:-1])*.5-yaw[:,2:3]
    co,si=np.cos(angle),np.sin(angle)
    xy=.005*np.stack((co*vel[:,:,0]-si*vel[:,:,1],si*vel[:,:,0]+co*vel[:,:,1]),-1)
    xy=np.pad(np.cumsum(xy,axis=1),((0,0),(1,0),(0,0)))
    return xy-xy[:,2:3]

def parameters(rows,method,fold):
    xs=[];cs=[];ys=[];gs=[]
    for r in rows:
        if fold>=0 and group(r)==fold:continue
        with np.load(OLD/"dataset"/r["key"]/"features.npz") as f:
            xs.append(f["s"]);cs.append(f["c"]);ys.append(f["truth"]);gs.append(f["gyro"])
    s,c,y,g=map(np.concatenate,(xs,cs,ys,gs))
    p={k:torch.from_numpy(v) for k,v in dict(sm=s.mean(0),sd=s.std(0).clip(.0001),cm=c.mean(0),cd=c.std(0).clip(.0001)).items()}
    S=((torch.from_numpy(s)-p["sm"])/p["sd"]).clamp(-8,8).flatten(1)
    C=((torch.from_numpy(c)-p["cm"])/p["cd"]).clamp(-8,8)
    base=torch.from_numpy(y-g);delta=torch.from_numpy(nominal(c))
    p["scale"]=base.std(0).clamp_min(.00005)
    torch.manual_seed(71005+fold)
    model=network(S.shape[1]+C[0].numel()+3)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0008)
    for _ in range(800):
        idx=torch.randint(len(S),(96,))
        available=(torch.rand(96,3)>.2).float()
        available[torch.rand(96)<.38]=0
        mask=torch.repeat_interleave(available,torch.tensor([4,13,4]),dim=1)
        inp=torch.cat((S[idx],(C[idx]*mask[:,None,:]).flatten(1),available),dim=1)
        target=base[idx].clone()
        if method=="nominal":target[:,:,:2]-=delta[idx]*available[:,None,:1]
        loss=(model(inp).view(-1,5,6)-target/p["scale"]).square().mean()
        optimizer.zero_grad();loss.backward();optimizer.step()
    p["weights"]=model.state_dict()
    return p

class Predictor:
    def __init__(self,method,fold):
        self.method=method
        self.p=p=torch.load(ROOT/"predictors"/f"{method}_{fold}.pt",weights_only=True)
        self.model=network(p["sm"].numel()+p["cm"].numel()+3)
        self.model.load_state_dict(p["weights"])
    @torch.inference_mode()
    def __call__(self,s,c,gyro,flags):
        p=self.p
        flags=torch.tensor(flags,dtype=torch.float32).view(1,3).expand(len(s),3)
        mask=torch.repeat_interleave(flags,torch.tensor([4,13,4]),dim=1)
        S=((torch.from_numpy(s)-p["sm"])/p["sd"]).clamp(-8,8)
        C=((torch.from_numpy(c)-p["cm"])/p["cd"]).clamp(-8,8)
        inp=torch.cat((S.flatten(1),(C*mask[:,None,:]).flatten(1),flags),dim=1)
        out=(self.model(inp).reshape(-1,5,6)*p["scale"]).numpy()+gyro
        if self.method=="nominal":out[:,:,:2]+=nominal(c)*flags[:,None,:1].numpy()
        out[:,2]=0
        return out

if __name__=="__main__":
    torch.set_num_threads(2)
    folder=ROOT/"predictors";folder.mkdir(exist_ok=True)
    rows=[r for r in read(OLD/"routes.json") if r["split"]=="train"]
    for method in METHODS:
        for fold in (-1,0,1,2):
            dest=folder/f"{method}_{fold}.pt"
            if dest.exists():continue
            torch.save(parameters(rows,method,fold),dest.with_suffix(".tmp"));dest.with_suffix(".tmp").replace(dest)
            print(method,fold,flush=True)
