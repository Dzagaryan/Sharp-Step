"""Train a single restorer for independently absent command paths and command groups."""
from hashlib import blake2b
from itertools import product
import numpy as np
import torch
from study_data import HERE,Inputs,FLAGS,predictor,motion_maps,save_json
from screen import configure,SEEDS,archive_state,trial
from command_path import enable
from selection import digest
from data import read

ROOT=HERE/"mixed-switches"
MASKS=list(product((0,1),repeat=3))
def groups(draw):
    if draw<.4:return 0
    if draw<.8:return 7
    return 1+min(5,int((draw-.8)*30))
class CommandSwitches(Inputs):
    def __init__(self,seed):
        super().__init__("train");self.seed=seed;self.maps={0:self.paths}
        for idx,flags in enumerate(MASKS[1:],1):
            self.maps[idx]=[motion_maps(predictor("feature",r.fold)(r.s,r.c,r.g,flags),False) for r in self.routes]
        self.direct=[np.repeat(np.asarray(mask,dtype="f4"),[4,13,4]) for mask in MASKS]
    def batch(self,picks,arm,side=None,device="cuda",dropout=None):
        args,ref=super().batch(picks,arm,side,device,dropout)
        x,xy,p,s,c=args
        masks=[];paths=[]
        for n,(i,j,u,v) in enumerate(picks):
            sig=np.asarray([self.seed,i,j,u,v],dtype="<i8").tobytes()
            d=np.frombuffer(blake2b(sig,digest_size=8).digest(),dtype="<u4")/2**32
            pose,direct=map(groups,d)
            paths.append(self.maps[pose][i][j] if dropout is None or dropout[n][0] else None)
            masks.append(self.direct[direct])
        geometry=p.clone()
        active=[k for k,g in enumerate(paths) if g is not None]
        if active:geometry[active]=torch.as_tensor(np.stack([paths[k] for k in active]),device=device)
        c=c*torch.as_tensor(np.stack(masks),device=device)[:,None]
        return (x,xy,geometry,s,c),ref

def run():
    configure();arch=read(HERE/"freeze.json")["selected"]["full"]
    val=enable(Inputs("validation"));init=archive_state();weights={}
    for seed in SEEDS:
        train=CommandSwitches(seed)
        trial(arch,"full",seed,train,val,init,ROOT)
        f=ROOT/"fits"/f"{arch}-full-{seed}"/"best.pt";weights[str(f.relative_to(HERE))]=digest(f)
        del train
    lock=dict(arch=arch,weights=weights,seeds=SEEDS,cohort="prospective-2",protocol=digest(ROOT/"protocol.txt"),
              training=digest(HERE/"switch_training.py"),evaluation=digest(HERE/"switch_test.py"))
    path=ROOT/"freeze.json"
    if path.exists() and read(path)!=lock:raise ValueError("Mixed-switch freeze changed")
    save_json(path,lock)
if __name__=="__main__":run()
