"""Measure whether a forced RGB ambiguity teaches sensor use on real held-out development frames."""
import argparse
import csv
from copy import copy
import numpy as np
import torch

from ambiguous_exposures import ROOT, SPLITS
from development_inputs import DevelopmentInputs
from extended_data import GeometryInputs
from optical_fusion import OpticalFusion
from optical_screen import trial2
from screen import configure, SEEDS, SIDE, BATCH, archive_state, score
from study_data import HERE, ARMS, save_json, write_rows
from convergence_validation import compare, load_frames, PAIRS
from data import read

SEED=SEEDS[0]

class AmbiguousInputs(DevelopmentInputs):
    def __init__(self, split):
        super().__init__(split)
        dest=ROOT/split
        self.meta=read(dest/"complete.json")
        self.ids=np.load(dest/"indices.npy")
        self.images=[np.load(dest/(name+".npy"),mmap_mode="r") for name in ("observation","target_a","target_b")]
        with (dest/"pairs.csv").open() as f:self.records=list(csv.DictReader(f))
        if len(self.records)!=len(self.ids) or len(self.records)!=self.meta["pairs"]:raise ValueError(dest)
        for row,(i,j,n,k,u,v,x,y) in zip(self.records,self.ids):
            for route,tag in ((i,"motion_a"),(n,"motion_b"),(u,"texture")):
                if self.routes[route].r["key"]!=row[tag]:raise ValueError((route,tag,row))
            if int(row["x"])!=x or int(row["y"])!=y:raise ValueError(row)
    def sample(self,rng,size,side):
        if rng.random()>=1/3:return super().sample(rng,size,side)
        if side!=SIDE or size%2:raise ValueError((side,size))
        return self.pair_keys(rng.integers(len(self.ids),size=size//2))
    def pair_keys(self,indices):
        return [(-1-int(p),branch,*self.ids[p,-2:]) for p in indices for branch in (0,1)]
    def batch(self,picks,arm,side=None,device="cuda",dropout=None):
        if picks[0][0]>=0:return super().batch(picks,arm,side,device,dropout)
        if side!=SIDE:raise ValueError(side)
        physical=[];observations=[];targets=[]
        for code,branch,x,y in picks:
            p=-1-code
            i,j,n,k,_,_,xx,yy=self.ids[p]
            if (xx,yy)!=(x,y) or branch not in (0,1):raise ValueError((p,branch,x,y))
            physical.append((i,j,x,y) if branch==0 else (n,k,x,y))
            observations.append(self.images[0][p]);targets.append(self.images[1+branch][p])
        args,_=super().batch(physical,arm,side,device,dropout)
        def rgb(arr):
            return torch.as_tensor(np.stack(arr),device=device).permute(0,3,1,2).float().div_(255)
        return (rgb(observations),*args[1:]),rgb(targets)

def fit():
    train=AmbiguousInputs("train");validation=GeometryInputs("validation");init=archive_state()
    for arm in ARMS:trial2("usr",arm,SEED,train,validation,init,role=ROOT)

def swap(values,indices):
    return [v.reshape(-1,2,*v.shape[1:]).flip(1).reshape_as(v) if n in indices else v for n,v in enumerate(values)]

def load_model(folder,arm):
    weights=folder/"fits"/f"usr-{arm}-{SEED}"/"best.pt"
    net=OpticalFusion("usr").cuda().eval()
    net.load_state_dict(torch.load(weights,weights_only=True,map_location="cpu"))
    return net

@torch.inference_mode()
def paired_models(d,folder):
    summary=[];tag=folder.name
    for arm in ARMS:
        net=load_model(folder,arm)
        modes={"correct":()}
        if arm=="full":modes.update(exchange_all=(2,3,4),exchange_path=(2,),exchange_sensors=(3,),exchange_commands=(4,))
        out=[]
        for start in range(0,len(d.ids),3):
            idx=list(range(start,min(start+3,len(d.ids))))
            args,ref=d.batch(d.pair_keys(idx),arm,SIDE)
            for k in (0,1):torch.testing.assert_close(args[k][::2],args[k][1::2],atol=0,rtol=0)
            tar=ref.mul(255).round()
            mid=(tar[::2]+tar[1::2])/2;contrast=(tar[::2]-tar[1::2])/2
            def avg(x):return x.double().square().mean((1,2,3))
            floor=avg(contrast)
            for mode,axes in modes.items():
                pred=net(*swap(args,axes)).clamp(0,1).mul(255).round()
                mu=(pred[::2]+pred[1::2])/2;diff=(pred[::2]-pred[1::2])/2
                if arm=="rgb" and torch.count_nonzero(diff):raise ValueError("RGB recovered a contrast at identical input")
                common=avg(mu-mid);errdiff=avg(diff-contrast);total=(avg(pred[::2]-tar[::2])+avg(pred[1::2]-tar[1::2]))/2
                torch.testing.assert_close(total,common+errdiff,atol=1e-8,rtol=0)
                for pos,p in enumerate(idx):
                    if abs(floor[pos].item()-float(d.records[p]["rgb_floor_mse"]))>1e-8:raise ValueError(p)
                    out.append(dict(pair=p,triple=d.records[p]["triple"],mode=mode,mse=total[pos].item(),
                                    common_mse=common[pos].item(),contrast_mse=errdiff[pos].item(),floor_mse=floor[pos].item()))
        write_rows(ROOT/"diagnostic"/tag/(arm+".csv"),out)
        for mode in modes:
            for triple in ("0","1","all"):
                subset=[r for r in out if r["mode"]==mode and (triple=="all" or r["triple"]==triple)]
                means={k:float(np.mean([r[k] for r in subset])) for k in ("mse","common_mse","contrast_mse","floor_mse")}
                summary.append(dict(training=tag,arm=arm,mode=mode,triple=triple,pairs=len(subset),**means,
                                    contrast_recovered_pct=100*(1-means["contrast_mse"]/means["floor_mse"])))
        del net
    write_rows(ROOT/(tag+"-pair-summary.csv"),summary)

def evaluate():
    val=AmbiguousInputs("development_validation");natural=copy(val);natural.hard=val.new_hard
    paired_models(val,ROOT)
    rows=[]
    for split in ("historical","maneuvers"):
        scores={}
        for arm in ARMS:
            dest=ROOT/"fits"/f"usr-{arm}-{SEED}"
            metric=dest/"validation.csv" if split=="historical" else ROOT/"maneuver-validation"/(arm+".csv")
            if not metric.is_file():write_rows(metric,score(load_model(ROOT,arm),natural,arm))
            scores[arm]=load_frames(metric)
            old=(HERE/"calibration/fits"/dest.name/"validation.csv" if split=="historical" else HERE/"calibration/maneuver-validation"/f"calibration-usr-{arm}.csv")
            rows.append(dict(split=split,training_base="natural",training_new="ambiguity",base=arm,arm=arm,**compare(load_frames(old),scores[arm])))
        for a,b in PAIRS:rows.append(dict(split=split,training_base="ambiguity",training_new="ambiguity",base=a,arm=b,**compare(scores[a],scores[b])))
    write_rows(ROOT/"validation-gains.csv",rows)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("natural","train","evaluate","all"));stage=p.parse_args().stage
    configure()
    if stage in ("all","natural"):paired_models(AmbiguousInputs("development_validation"),HERE/"calibration")
    if stage in ("all","train"):fit()
    if stage in ("all","evaluate"):evaluate()
    if stage=="all":
        from followup_jobs import publish
        publish()
