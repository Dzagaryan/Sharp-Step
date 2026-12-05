from pathlib import Path
import json
import numpy as np
H=Path(__file__).resolve().parent
from score import stats,write
def main():
    groups={}
    for p in sorted((H/'dev').glob('early-motor-*-*/receiver.npz')):
        fam=p.parent.name.rsplit('-',1)[0]
        with np.load(p) as z:
            db=-10*np.log10(z['fused']); correct=100*z['track'][...,0].mean(-1);e=-z['track'][...,2].mean(-1)
        groups.setdefault(fam,[]).append(np.stack([db[...,0],db[...,1],correct,e],-1))
    out={}
    for subset,sl in [('dynamic',[1,2,3]),('uniform',[0]),('window',[1]),('shadow',[2]),('flicker',[3])]:
        vals=[]
        for f,c in groups.items():
            a=np.stack(c)[:,sl];b=a.mean(0).max(axis=(1,2)).mean(0);v=a.max(axis=(2,3)).mean(axis=(0,1))
            vals.append(v-b)
        out[subset]={k:stats(np.array(vals)[:,j]) for j,k in enumerate(('fused_full_db','fused_local_db','tracker_correct_pp','tracker_error_px192'))}
    write(H/'dev/receiver-bound.json',out)
if __name__=='__main__':main()
