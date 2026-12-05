"""One fixed trajectory network supports genuinely missing commands; both network weights held fixed."""
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from data import HERE,STORE,read,dump
from trajectory import tensors,network
from pipeline import Recording,Pipeline
from clearance import pixels
from author_scores import score
PATH=HERE/"predictors/shared-mask.pt"

def train():
    if PATH.exists():return
    xs=[];ys=[]
    for r in read(HERE/"routes.json"):
        if r["split"]!="train":continue
        with np.load(STORE/r["key"]/"features.npz") as f:
            xs.append(tensors(f,"C"));ys.append((f["truth"]-f["gyro"]).reshape(-1,30));ns=tensors(f,"S").shape[1]
    x=np.concatenate(xs);y=np.concatenate(ys)
    mu=x.mean(0);sd=x.std(0).clip(1e-4);ym=y.mean(0);yd=y.std(0).clip(.00005)
    X=torch.from_numpy(np.clip((x-mu)/sd,-8,8)).cuda();Y=torch.from_numpy((y-ym)/yd).cuda()
    torch.manual_seed(641205);net=network(x.shape[1]).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0008)
    for _ in range(520):
        ix=torch.randint(0,len(X),(128,),device="cuda");inputs=X[ix].clone()
        inputs[:,ns:]*=(torch.rand(128,1,device="cuda")>=.5)
        loss=(net(inputs)-Y[ix]).square().mean();opt.zero_grad();loss.backward();opt.step()
    pack={k:torch.from_numpy(v) for k,v in dict(mu=mu,sd=sd,ym=ym,yd=yd).items()}
    pack.update(ns=ns,state=net.cpu().state_dict());torch.save(pack,PATH.with_suffix(".tmp"));PATH.with_suffix(".tmp").replace(PATH)

class MaskPredictor:
    def __init__(self):
        self.p=torch.load(PATH,map_location="cpu",weights_only=True);self.net=network(len(self.p["mu"]))
        self.net.load_state_dict(self.p["state"]);self.net.eval()
    @torch.inference_mode()
    def __call__(self,obs,commands):
        p=self.p;n=p["ns"]
        x=torch.zeros(1,len(p["mu"]));s=torch.from_numpy(tensors(obs,"S"))
        x[:,:n]=((s-p["mu"][:n])/p["sd"][:n]).clamp(-8,8)
        if commands:
            c=torch.from_numpy(obs["c"].reshape(1,-1));x[:,n:]=((c-p["mu"][n:])/p["sd"][n:]).clamp(-8,8)
        rel=(self.net(x)*p["yd"]+p["ym"]).numpy().reshape(5,6)+obs["gyro"][0]
        rel[2]=0
        return rel

def factorial():
    select=read(HERE/"selection.json");net=MaskPredictor();outdir=HERE/"fixed-scores";outdir.mkdir(exist_ok=True)
    for name in ("blind-a4-w16","gyro-a4-w16","naf-a4-w16","SharpStep"):
        if (outdir/(name+".json")).exists():continue
        m=Pipeline(name);records=[]
        with ThreadPoolExecutor(4) as pool:
            for r in read(HERE/"routes.json"):
                if r["split"]!="test":continue
                folder=pixels(r);x=np.load(folder/"raw.npy",mmap_mode="r");y=np.load(folder/"sharp.npy",mmap_mode="r")
                path=Path(r["motion"]);rec=Recording(path,path.parents[1]/"wire.json",True)
                futures=[]
                for j,i in enumerate(r["ids"]):
                    center=(i+.5)/30
                    for a in (0,1):
                        pose=net(rec.frame(center,bool(a),True),bool(a))
                        for b in (0,1):
                            v,_=m.restore(x[j],rec,center,direct=bool(b),diagnostic_pose=pose)
                            meta=dict(key=r["key"],kind=r["kind"],family=r["family"],frame=i,P=a,D=b)
                            futures.append((meta,pool.submit(score,v,y[j])))
                records.extend(dict(meta,**work.result()) for meta,work in futures)
        dump(outdir/(name+".json"),dict(model=name,predictor=str(PATH),records=records))
        print(name,len(records),flush=True)

def summarize():
    from analyze import contrast,write
    results=[];all_frames=[]
    for path in sorted((HERE/"fixed-scores").glob("*.json")):
        v=read(path);r=v["records"]; families=sorted({x["family"] for x in r})
        assert len(r)==2304 and len(families)==12
        all_frames.extend(dict(method=v["model"],**x) for x in r)
        rng=np.random.default_rng(641206);trial=rng.integers(len(families),size=(20000,len(families)))
        for section in ("all","ordinary","turn"):
            mats={}
            for a,b in ((0,0),(1,0),(0,1),(1,1)):
                mats[a,b]=np.array([[np.mean([x[t] for x in r if x["P"]==a and x["D"]==b and x["family"]==f and (section=="all" or x["kind"]==section)]) for t in ("mse","psnr","ssim")] for f in families])
            for comp,a,b in [("P|D0",(1,0),(0,0)),("P|D1",(1,1),(0,1)),("D|P0",(0,1),(0,0)),("D|P1",(1,1),(1,0)),("PD",(1,1),(0,0))]:
                results.append(dict(method=v["model"],section=section,**contrast(comp,mats[a],mats[b],trial)))
    write("fixed-weights-commands.csv",results);write("fixed-weights-frames.csv",all_frames)
if __name__=="__main__":
    torch.set_num_threads(2);train();factorial();summarize()
