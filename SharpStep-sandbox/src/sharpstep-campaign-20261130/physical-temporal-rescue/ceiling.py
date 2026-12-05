"""Evaluation-only oracle bounds. The operating gate never sees these labels."""
import json
import numpy as np
from register import HERE,write

def main():
    out={}
    def useful(a,truth):
        e=a['errors']['0.0']
        return a['ok'] and e<=2 and e<truth and (truth<1 or e<a['inverse'])
    for stage in ['calibration','holdout','anymal']:
        rs=[json.loads(p.read_text()) for p in (HERE/'results'/stage).glob('*/*.json')]
        noise={};u=[];unique=[];errors=[]
        for z in rs:
            group=z['src'] if stage=='anymal' else z['b']
            base=z['raw']['errors']['0.0'];delta=0;old=base;new=base
            if not z['raw']['ok']:
                a=z['non_neural']['result'];b=z['neural']['result']
                old=min(base,a['errors']['0.0']) if a['ok'] else base
                new=min(old,b['errors']['0.0']) if b['ok'] else old
                delta=old-new
                if delta>0:u.append([z['src'],z['b'],z['i'],delta])
                if useful(b,base) and not useful(a,base):unique.append([z['src'],z['b'],z['i']])
            noise.setdefault(group,[]).append(delta);errors.append([old,new])
        v=np.array([np.mean(z) for z in noise.values()])
        boot=np.random.default_rng(4129).integers(0,len(v),(10000,len(v)))
        out[stage]=dict(n=len(rs),unique_useful=unique,any_continuous_gain=u,
            oracle_marginal_mean_deg=float(v.mean()),descriptive_ci=np.quantile(v[boot].mean(1),[.025,.975]).tolist(),
            before_after_oracle_mean=np.mean(errors,axis=0).tolist())
    write(HERE/'ceiling.json',out)
if __name__=='__main__':main()
