"""Use only windows where all four oracle substitutions give a valid geometric solution."""
from pathlib import Path
import json
import numpy as np

here=Path(__file__).resolve().parent
rows=[json.loads(x.read_text()) for x in sorted((here/'mechanism').glob('*.json'))]
out={}
for m in ('sharp','20-single','20-motion'):
    world=[];matched=0
    for r in rows:
        vals=[]
        for w in r.values():
            c=w[m]['cells']
            if all(v['ok'] for v in c.values()):
                vals.append([[c[key]['orientation_deg'],c[key]['translation_mm']] for key in ('measured','depth','endpoint','both')])
        matched+=len(vals)
        if vals:world.append(np.mean(vals,axis=0))
    w=np.array(world)
    boot=np.random.default_rng(68417).multinomial(len(w),[1/len(w)]*len(w),20000)/len(w)
    delta=w[:,0,None]-w
    out[m]=dict(worlds=len(w),windows=matched,absolute=w.mean(0).tolist(),mean_gains=delta.mean(0).tolist(),
       ci=np.quantile((boot@delta.reshape(len(w),-1)).reshape(-1,4,2),[.025,.975],axis=0).tolist())
(here/'mechanism-paired.json').write_text(json.dumps(out,indent=1)+'\n')
