from pathlib import Path
import hashlib
import json
import numpy as np
from data import HERE,group
from evaluate import build

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
r=json.loads((HERE/'dev/results.json').read_text())
assert r['10']['summary']['half']['mean']>=.1 and r['10']['summary']['paired_gain']['mean']>0
train=group('dev')
selection={};archive={}
for h in (4,10):
    k=str(h)
    sel=r[k]['selection']
    d={key:sel[key] for key in ('base','privileged','residual')}
    selection[k]=d
    m=build(train,h,[d['base'],d['privileged'],'v'],[d['residual']])
    for name,p in [('common',m[0].get(d['base'])),('residual',m[1][d['residual']])]:
        if p is None:continue
        archive[k+'_'+name+'_weights']=p[0];archive[k+'_'+name+'_intercept']=p[1]
out=HERE/'weights.npz'
np.savez(out,**archive)
selection['sha256']={name:sha(HERE/name) for name in ('weights.npz','data.py','evaluate.py','native.py','PROTOCOL.md','dev/results.json')}
(HERE/'frozen.json').write_text(json.dumps(selection,indent=2)+'\n')
