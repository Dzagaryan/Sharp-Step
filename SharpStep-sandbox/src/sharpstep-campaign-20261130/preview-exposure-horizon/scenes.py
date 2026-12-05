"""Calibration-only shutter constants and the distribution of branch-dependent return."""
import json
import numpy as np
from score import HERE,measure

def read(group):
    return np.stack([np.load(p)["db"] for p in sorted((HERE/"captures"/group).glob("*.npz"))])

def main():
    dev,transfer=read("dev"),read("transfer")
    output={}
    draw=np.random.default_rng(114870).integers(36,size=(16000,36))
    for i,light in enumerate((50,200,1000)):
        records=[]
        for k in range(4):
            fixed=int(dev[:,k,:,:,i,:,0].mean((0,1,3)).argmax())
            gains=[];value=[]
            for row in transfer[:,k,:,:,i]:
                base=[]
                for a,b in (([0,1],[2,3]),([2,3],[0,1])):
                    pick=int(np.take(row,a,axis=2)[:,:,:,0].mean((0,2)).argmax())
                    v=np.take(row,b,axis=2).mean((0,2))
                    base.append(v[pick]-v[fixed])
                gains.append(np.mean(base,0))
                value.append(measure(row)[0])
            x=np.stack(gains)
            records.append(dict(fixed_ms=[4,8,12,20][fixed],common_over_fixed=x.mean(0).tolist(),
                ci=np.quantile(x[draw].mean(1),[.025,.975],axis=0).T.tolist(),
                world_count_branch_gain_over_point2=int((np.array(value)>.2).sum()),worlds=len(value),
                branch_gain_quartiles=np.quantile(value,[.25,.5,.75]).tolist()))
        output[light]=records
    (HERE/"scene-effects.json").write_text(json.dumps(output,indent=1)+"\n")

if __name__=="__main__":
    main()
