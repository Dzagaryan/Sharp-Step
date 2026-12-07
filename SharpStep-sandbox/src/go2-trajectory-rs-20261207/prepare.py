"""Audit native recordings, then make per-route mmap-friendly copies before fitting."""
import json,hashlib
from pathlib import Path
import numpy as np
from acquire import HERE,BRANCHES,design,STEPS,DEC
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def main():
    root=HERE/'routes';root.mkdir(exist_ok=True)
    records=[];hashes={};prefix=[]
    for branch in BRANCHES:
        path=HERE/'native'/f'{branch}.npz'
        hashes[branch]=digest(path)
        with np.load(path) as z:
            obs=z['obs'];actions=z['action'];events=json.loads(str(z['events']));clock=z['clock']
            assert obs.shape==(7000,36,59) and actions.shape==(350,36,27)
            assert np.allclose(np.diff(clock[:,2]),.001,atol=1.e-6)
            for f in design():
                i=f['id'];key=f'{i:02}-{branch}';d=root/key;d.mkdir(exist_ok=True)
                a=obs[:,i].copy();c=actions[:,i].copy()
                assert np.max(np.abs(np.linalg.norm(a[:,3:7],axis=1)-1))<2e-6
                rec=next(e for e in events if e['family']==i)
                assert rec['received']==f['onset']-60 and rec['apply']==f['onset']
                key0=root/f"{i:02}-keep"
                if branch!='keep':
                    b=np.load(key0/'obs.npy',mmap_mode='r')
                    ca=np.load(key0/'action.npy',mmap_mode='r')
                    pre=f['onset']; s=a[:pre,:]; t=b[:pre,:]
                    # Last pre-branch camera sample is at the fork instant before any action takes effect.
                    prefix.append(dict(key=key,equal=bool(np.array_equal(s,t)),max_camera_metres=float(np.max(abs(s[:,:3]-t[:,:3]))),equal_actions=bool(np.array_equal(c[:pre//DEC],ca[:pre//DEC]))))
                    if branch=='push':assert np.array_equal(c[:,:3],ca[:,:3])
                np.save(d/'obs.npy',a);np.save(d/'action.npy',c)
                records.append(dict(**f,branch=branch,key=key,packet=rec,phase=int(np.random.default_rng(f['seed']+256).integers(50))))
    (HERE/'routes.json').write_text(json.dumps(records,indent=1))
    (HERE/'audit.json').write_text(json.dumps(dict(source_hash=hashes,prefix=prefix,source_digest=digest(HERE/'acquire.py'),policy_digest=digest(HERE.parents[1]/'assets/go2-rough/policy.pt'),clock='1ms checks passed'),indent=1))
    print(len(records),'routes. Identical fork prefixes',sum(r['equal'] for r in prefix),'/',len(prefix))
if __name__=='__main__':main()
